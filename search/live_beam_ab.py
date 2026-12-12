"""Paired live FOOL A10 games with deterministic-prefix turn beam at selected bosses and Elites."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, fields
from functools import partial
import json
import math
from pathlib import Path
import socket
import tempfile
import time

import numpy as np
import torch
from spire import exit_teacher as et
from spire.actor import EpisodeJob, parse_lineup
from spire.gym import SeedStream
from spire.proto import Frame
from spire.schema import ActionCol, G, Kind, Result, Verb

from turn_beam_probe import (
    DETERMINISTIC_STOPS, TARGETS, _trace_greedy_turn, beam_expand_turn, confirm_best_vs_greedy,
    first_diff_index, is_stochastic_transition,
    make_context, score_finalists_next_turn,
)

HERE = Path(__file__).resolve().parent
DEFAULT_PANEL = HERE / "panels/live_ab200.json"
DEV_PANEL = HERE.parent / "runs/FOOL-a10-dev1000.json"
DEFAULT_STREAM = 1530565063241930783
DEFAULT_TARGETS = ("act1_boss", "act2_boss", "boss_b")
ELITE_TARGETS = {"act1_elite": 0, "act2_elite": 1, "act3_elite": 2}
ALL_TARGETS = (*TARGETS.keys(), *ELITE_TARGETS.keys())
BOSS_NAMES = {key: name for name, key in TARGETS.items()}
ELITE_NAMES = {act: name for name, act in ELITE_TARGETS.items()}


def make_panel(n_seeds: int, seed_stream_init: int, exclude_panels: Sequence[Path] = ()) -> dict:
    stream = SeedStream(seed_stream_init)
    used = set()
    disjoint_from = []
    for path in (DEV_PANEL, *exclude_panels):
        panel = json.loads(path.read_text())
        used.update(panel["seeds"] if "seeds" in panel else (case["seed"] for case in panel["cases"]))
        disjoint_from.append(path.stem)
    cases = []
    while len(cases) < n_seeds:
        seed = et.make_scout_seed(stream)
        if seed not in used:
            cases.append({"idx": len(cases), "seed": seed})
            used.add(seed)
    # Preserve the byte-for-byte rebuild of the published v1 panel.
    original_panel = not exclude_panels and (n_seeds, seed_stream_init) == (200, DEFAULT_STREAM)
    return {
        "name": f"FOOL-live-beam-ab-{n_seeds}", "character": "FOOL", "ascension": 10,
        "source": "private_fresh_stream", "disjoint_from": disjoint_from[0] if original_panel else disjoint_from,
        "cases": cases,
    }


def boss_target(frame: Frame, boss_room: int) -> str | None:
    g = frame.gvals
    if g[G.IN_COMBAT] == 1 and g[G.ROOM_TYPE] == boss_room:
        return BOSS_NAMES.get((g[G.ACT_INDEX], g[G.BOSSES_WON]))
    return None


def fight_target(frame: Frame, boss_room: int, elite_room: int) -> str | None:
    g = frame.gvals
    if g[G.IN_COMBAT] != 1:
        return None
    if g[G.ROOM_TYPE] == boss_room:
        return BOSS_NAMES.get((g[G.ACT_INDEX], g[G.BOSSES_WON]))
    if g[G.ROOM_TYPE] == elite_room:
        return ELITE_NAMES.get(g[G.ACT_INDEX])
    return None


@dataclass
class TurnBeamController:
    """Live prefix and search budget for one turn of one target fight."""
    max_searches_per_turn: int = 1
    dpwin_thresh: float = 0.05
    pending_seq: list[int] = field(default_factory=list, init=False)
    pending_round: int = field(default=-1, init=False)
    pending_target: str | None = field(default=None, init=False)
    pending_combats_won: int = field(default=-1, init=False)
    searches_in_round: int = field(default=0, init=False)
    saw_stoch_since_search: bool = field(default=False, init=False)
    prefix_aborts: int = field(default=0, init=False)

    def observe(self, frame: Frame, target: str | None, prev_frame: Frame | None, prev_verb: int) -> None:
        if not frame.gvals[G.IN_COMBAT]:
            target = None
        turn = int(frame.gvals[G.COMBAT_ROUND]) if target else -1
        combats = int(frame.gvals[G.COMBATS_WON]) if target else -1
        if (target, combats, turn) != (self.pending_target, self.pending_combats_won, self.pending_round):
            self.pending_target, self.pending_combats_won, self.pending_round = target, combats, turn
            self.pending_seq.clear()
            self.searches_in_round = 0
            self.saw_stoch_since_search = False
        elif target and self.searches_in_round and not self.saw_stoch_since_search and prev_frame is not None:
            self.saw_stoch_since_search, _ = is_stochastic_transition(prev_frame, prev_verb, frame)

    def should_search(self, frame: Frame) -> bool:
        """Eligibility before inference. The live pwin gate is applied after inference."""
        if not (
            self.pending_target is not None and not self.pending_seq and frame.kind == Kind.COMBAT
            and frame.n_actions >= 2 and self.searches_in_round < self.max_searches_per_turn
            and (self.searches_in_round == 0 or self.saw_stoch_since_search)
        ):
            return False
        actions = getattr(frame, "actions", None)
        if actions is None or len(actions) != frame.n_actions:
            return True
        return sum(1 for action in actions if action[ActionCol.VERB] != int(Verb.DISCARD_POTION)) >= 2

    def start_search(self) -> None:
        self.searches_in_round += 1
        self.saw_stoch_since_search = False

    def accept(self, best: dict, dpwin: float, *, confirmed: bool | None = None) -> bool:
        passes = dpwin >= self.dpwin_thresh if confirmed is None else confirmed
        if not best["is_greedy"] and passes and best["seq"]:
            self.pending_seq = list(best["seq"])
            return True
        return False

    def next_action(self, frame: Frame, greedy: int, bans: Collection[int], logits: np.ndarray) -> int:
        if self.pending_seq:
            forced = self.pending_seq.pop(0)
            if 0 <= forced < frame.n_actions and forced not in bans and np.isfinite(logits[forced]):
                return forced
            self.pending_seq.clear()
            self.prefix_aborts += 1
        return greedy


def _hp_fraction(frame: Frame) -> float | None:
    hp, max_hp = et._seat0_hp_max(frame)
    return round(hp / max_hp, 4) if max_hp > 0 else None


@dataclass
class TargetFights:
    entry_hp: dict[str, float | None] = field(default_factory=dict)
    exit_hp: dict[str, float] = field(default_factory=dict)
    won: dict[str, bool] = field(default_factory=dict)
    active: str | None = None
    start_combats: int = 0
    fights: list[dict] = field(default_factory=list)

    def observe(self, frame: Frame, target: str | None) -> None:
        combats = int(frame.gvals[G.COMBATS_WON])
        if self.active and (frame.is_terminal or not frame.gvals[G.IN_COMBAT] or combats > self.start_combats):
            won = not frame.is_terminal or frame.result == Result.WIN or combats > self.start_combats
            hp = _hp_fraction(frame) if won else 0.0
            if hp is None and won and self.active == "boss_b":
                hp = 1.0
            self.fights[-1].update(won=won, exit_hp=hp)
            self.won[self.active] = won
            if hp is not None:
                self.exit_hp[self.active] = hp
            self.active = None
        if target is not None and self.active is None:
            self.active, self.start_combats = target, combats
            hp = _hp_fraction(frame)
            self.fights.append(dict(target=target, combats_won=combats, entry_hp=hp, exit_hp=None, won=None))
            self.entry_hp[target] = hp
            self.exit_hp.pop(target, None)
            self.won.pop(target, None)


@dataclass(frozen=True)
class BeamV3Options:
    max_finalists: int = 6
    leaf_turns: int = 1
    confirm_worlds: int = 0
    confirm_scope: str = "stoch_only"
    confirm_trigger: float = 0.05
    confirm_dpwin: float = 0.05
    confirm_t: float = 1.5
    confirm_leaf_turns: int = 0
    wide_targets: tuple[str, ...] = ()
    wide_pwin_hi: float = 0.0
    wide_width: int = 6
    wide_branch_k: int = 4
    wide_max_depth: int = 10
    wide_max_finalists: int = 8

    @classmethod
    def from_args(cls, args) -> BeamV3Options | None:
        # Preserve v1/v2 programmatic callers and their three-item search callbacks.
        supplied = {f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)}
        return cls(**supplied) if supplied else None


def _search_turn(frame, pre_player, bans, logits, sample, greedy, head, *,
                 ctx, host, worlds, listener, sock_path, tags, args, options=None, wide_used=False):
    turn = int(frame.gvals[G.COMBAT_ROUND])
    if options is None:
        options = BeamV3Options.from_args(args)
    if wide_used:
        width, branch_k = options.wide_width, options.wide_branch_k
        max_depth, max_finalists = options.wide_max_depth, options.wide_max_finalists
    else:
        width, branch_k, max_depth = args.width, args.branch_k, args.max_depth
        max_finalists = options.max_finalists if options else 6
    expansion_world = worlds.next()
    greedy_full, greedy_det = _trace_greedy_turn(
        ctx, host, frame, pre_player, expansion_world, turn, 10, listener, sock_path, tags, max_depth,
    )
    finalists = beam_expand_turn(
        ctx, host, frame, pre_player, set(bans), logits, sample, greedy, head, greedy_full, greedy_det,
        expansion_world, turn, 10, listener, sock_path, tags,
        width=width, branch_k=branch_k, max_depth=max_depth, max_finalists=max_finalists,
    )
    scored = score_finalists_next_turn(
        ctx, host, frame, pre_player, finalists, [worlds.next() for _ in range(args.k_leaf_worlds)],
        turn, 10, listener, sock_path, tags, **({"leaf_turns": options.leaf_turns} if options else {}),
    )
    baseline = next(r for r in scored if r["is_greedy"])
    best = max(scored, key=lambda r: (r["mean_pwin"], r["is_greedy"]))
    return greedy_full, baseline, best, wide_used


@dataclass
class BeamArm:
    controller: TurnBeamController
    search: Callable
    pwin_lo: float
    pwin_hi: float
    target_pwin_hi: dict[str, float] | None = field(default=None, kw_only=True)
    turns_searched: int = 0
    searches_by_target: Counter = field(default_factory=Counter)
    overrides: list[dict] = field(default_factory=list)
    abort_events: list[dict] = field(default_factory=list)
    beam_total_s: float = 0.0
    searches_by_idx: Counter = field(default_factory=Counter, init=False)
    options: BeamV3Options | None = field(default=None, kw_only=True)
    confirm: Callable | None = field(default=None, kw_only=True)
    confirm_calls: int = field(default=0, init=False)
    confirm_rejected: int = field(default=0, init=False)
    confirm_total_s: float = field(default=0.0, init=False)
    wide_searches: int = field(default=0, init=False)

    def _confirm_override(self, frame, pre_player, baseline, best, dpwin) -> tuple[bool | None, dict | None]:
        """None delegates to the stage-one margin. A required but untriggered confirmation fails closed."""
        opt = self.options
        if not opt or not opt.confirm_worlds or best["is_greedy"] or not best["seq"]:
            return None, None
        if opt.confirm_scope == "stoch_only" and best["stop_reason"] in DETERMINISTIC_STOPS:
            return None, None
        if dpwin < opt.confirm_trigger:
            return False, None
        self.confirm_calls += 1
        start = time.monotonic()
        try:
            result = self.confirm(frame, pre_player, baseline, best)
        finally:
            self.confirm_total_s += time.monotonic() - start
        accepted = result["dpwin"] >= opt.confirm_dpwin and result["t"] >= opt.confirm_t
        self.confirm_rejected += int(not accepted)
        return accepted, result

    def choose(self, frame, pre_player, bans, logits, sample, greedy, head, step) -> int:
        ctl = self.controller
        cur_pwin = float(head["pwin"])
        hi = self.target_pwin_hi.get(ctl.pending_target, self.pwin_hi) if self.target_pwin_hi else self.pwin_hi
        if pre_player is not None and self.pwin_lo < cur_pwin < hi:
            ctl.start_search()
            self.turns_searched += int(ctl.searches_in_round == 1)
            self.searches_by_target[ctl.pending_target] += 1
            self.searches_by_idx[str(ctl.searches_in_round)] += 1
            event = {"target": ctl.pending_target, "turn": ctl.pending_round, "search_idx": ctl.searches_in_round,
                     "step": step, "cur_pwin": round(cur_pwin, 5)}
            start = time.monotonic()
            try:
                inputs = (frame, pre_player, bans, logits, sample, greedy, head)
                if self.options is None:  # v1/v2 search callbacks return three items
                    greedy_seq, baseline, best = self.search(*inputs)[:3]
                else:
                    opt = self.options
                    wide_used = bool(ctl.pending_target in opt.wide_targets and cur_pwin < opt.wide_pwin_hi)
                    self.wide_searches += int(wide_used)
                    greedy_seq, baseline, best, event["wide_used"] = self.search(*inputs, wide_used=wide_used)
                dpwin = best["mean_pwin"] - baseline["mean_pwin"]
                confirmed, confirm = self._confirm_override(frame, pre_player, baseline, best, dpwin)
            except et._ChildAbortedError as exc:
                self.abort_events.append({**event, "error": str(exc)})
                return greedy
            finally:
                elapsed = time.monotonic() - start
                self.beam_total_s += elapsed
            if ctl.accept(best, dpwin, confirmed=confirmed):
                seq = best["seq"]
                self.overrides.append({
                    **event, "dpwin": round(dpwin, 5), "dval": round(best["mean_value"] - baseline["mean_value"], 5),
                    "greedy_leaf_pwin": round(baseline["mean_pwin"], 5), "beam_leaf_pwin": round(best["mean_pwin"], 5),
                    "beam_seq_len": len(seq), "greedy_seq_len": len(greedy_seq),
                    "first_diff_idx": first_diff_index(seq, greedy_seq), "best_stop_reason": best["stop_reason"],
                    "beam_s": round(elapsed, 4),
                    **({"confirm": confirm} if confirm is not None else {}),
                })
        return ctl.next_action(frame, greedy, bans, logits)

    def metrics(self) -> dict:
        return {
            "turns_searched": self.turns_searched, "searches_by_target": dict(self.searches_by_target),
            "searches_by_idx": dict(self.searches_by_idx),
            "overrides_count": len(self.overrides), "prefix_aborts": self.controller.prefix_aborts,
            "aborts": len(self.abort_events), "beam_total_s": round(self.beam_total_s, 4),
            "overrides": self.overrides, "abort_events": self.abort_events,
            "confirm_calls": self.confirm_calls, "confirm_rejected": self.confirm_rejected,
            "confirm_total_s": round(self.confirm_total_s, 4), "wide_searches": self.wide_searches,
        }


def run_episode(ctx, host, job: EpisodeJob, targets: Sequence[str], beam: BeamArm | None = None) -> dict:
    start = time.monotonic()
    frame = host.reset_with(job.reset_cmd(ctx.flags, et.MAX_DECISIONS))
    player = et.Player(ctx)
    fights = TargetFights()
    boss_room = ctx.room_names.index("Boss")
    elite_room = ctx.room_names.index("Elite")
    last = None
    prev_verb = steps = 0
    while frame.is_obs:
        target = fight_target(frame, boss_room, elite_room)
        if target not in targets:
            target = None
        fights.observe(frame, target)
        pre_player = None
        if beam:
            beam.controller.observe(frame, target, last, prev_verb)
            if beam.controller.should_search(frame):
                # decide_with_heads observes this frame and mutates the player's history and cycle bans.
                pre_player = player.fork()
        actions, logits, samples, heads = et.decide_with_heads(ctx, [(frame, player)])
        action = actions[0]
        if beam:
            action = beam.choose(frame, pre_player, player.cycle.active_bans, logits[0], samples[0],
                                 action, heads[0], steps)
            if target:
                prev_verb = int(frame.actions[action, ActionCol.VERB])
        player.record(frame, samples[0], action)
        last, frame = frame, host.step(action)
        steps += 1

    if not frame.is_terminal or frame.result not in (Result.WIN, Result.LOSS):
        raise RuntimeError(f"{job.seed}: expected terminal WIN/LOSS, got {frame}")
    fights.observe(frame, None)
    if beam:
        beam.controller.observe(frame, None, last, prev_verb)
    # Location from the final decision; cumulative wins from the terminal frame (as in spire.actor).
    location = last if last is not None else frame
    g = location.gvals
    act = int(g[G.ACT_INDEX]) + 1
    room = ctx.room_names[g[G.ROOM_TYPE]]
    win = frame.result == Result.WIN
    death_stage = "won" if win else fight_target(location, boss_room, elite_room) or f"act{act}_{room.lower()}"
    return {
        "win": win, "act": act, "floor": int(g[G.TOTAL_FLOOR]), "bosses_won": int(frame.gvals[G.BOSSES_WON]),
        "room": room, "death_stage": death_stage, "decisions": steps, "seconds": round(time.monotonic() - start, 4),
        "target_entry_hp": fights.entry_hp, "target_exit_hp": fights.exit_hp, "target_won": fights.won,
        "target_fights": fights.fights,
        **(beam.metrics() if beam else {}),
    }


def run_pair(ctx, host, case, listener, sock_path, tags, args) -> dict:
    idx, seed = case["idx"], case["seed"]
    job = EpisodeJob(parse_lineup("FOOL", ctx.tok.vocab), "FOOL", 10, seed, seed)
    greedy = run_episode(ctx, host, job, args.targets)
    worlds = SeedStream(7301947 + idx * 4999)
    options = BeamV3Options.from_args(args)
    search = partial(_search_turn, ctx=ctx, host=host, worlds=worlds, listener=listener, sock_path=sock_path,
                     tags=tags, args=args, options=options)

    def confirm(frame, pre_player, baseline, best):
        seeds = [worlds.next() for _ in range(options.confirm_worlds)]
        return confirm_best_vs_greedy(
            ctx, host, frame, pre_player, baseline, best, seeds, int(frame.gvals[G.COMBAT_ROUND]), 10,
            listener, sock_path, tags, leaf_turns=options.confirm_leaf_turns or options.leaf_turns,
        )

    ctl = TurnBeamController(args.max_searches_per_turn, args.dpwin_thresh)
    target_pwin_hi = getattr(args, "target_pwin_hi", {})
    arm = BeamArm(ctl, search, args.pwin_lo, args.pwin_hi, target_pwin_hi=target_pwin_hi,
                  options=options, confirm=confirm)
    beam = run_episode(ctx, host, job, args.targets, arm)
    mismatch = beam["overrides_count"] == 0 and (greedy["win"], greedy["decisions"]) != (beam["win"], beam["decisions"])
    return {"idx": idx, "seed": seed, "targets": args.targets, "pwin_lo": args.pwin_lo, "pwin_hi": args.pwin_hi,
            "target_pwin_hi": target_pwin_hi, "max_searches_per_turn": args.max_searches_per_turn,
            **(asdict(options) if options else {}),
            "greedy": greedy, "beam": beam,
            "zero_override_mismatch": mismatch}


def exact_mcnemar_p(rescued: int, hurt: int) -> float:
    n = rescued + hurt
    tail = sum(math.comb(n, k) for k in range(min(rescued, hurt) + 1))
    return min(1.0, (2 * tail) / (1 << n))


def _search_counts_by_idx(beam: dict) -> dict[str, int]:
    if "searches_by_idx" in beam:
        return beam["searches_by_idx"]
    # V1 counted first searches exactly. Override and abort events can also identify retries.
    counts = Counter(str(event.get("search_idx", 1))
                     for events in (beam["overrides"], beam.get("abort_events", ())) for event in events)
    if "turns_searched" in beam:
        counts["1"] = beam["turns_searched"]
    unattributed = sum(beam["searches_by_target"].values()) - sum(counts.values())
    if unattributed > 0:
        counts["unknown"] = unattributed
    return counts


def _both_won_hp_deltas(g: dict, b: dict, target: str) -> Iterator[float]:
    if target in ELITE_TARGETS and "target_fights" in g and "target_fights" in b:
        def won_exits(arm):
            return {f["combats_won"]: f["exit_hp"] for f in arm["target_fights"]
                    if f["target"] == target and f["won"] and f["exit_hp"] is not None}

        greedy, beam = won_exits(g), won_exits(b)
        for combats in greedy.keys() & beam.keys():
            yield 100 * (beam[combats] - greedy[combats])
    elif g["target_won"].get(target) and b["target_won"].get(target):
        g_hp, b_hp = g["target_exit_hp"].get(target), b["target_exit_hp"].get(target)
        if g_hp is not None and b_hp is not None:
            yield 100 * (b_hp - g_hp)


def summarize_ab(records: Sequence[dict], targets: Sequence[str] | None = None, *,
                 include_search_idx: bool = True) -> dict:
    """Count a target as reached by either arm. Target rescue/harm uses run outcomes among overrides there.

    Search counts and search time include aborted attempts. turns_searched in the raw records counts
    distinct turns within target fights, even when the controller searches again after a reveal.
    Set include_search_idx=False to reproduce the archived v1 summary, which predates that breakdown.
    """
    n = len(records)
    if targets is None:
        targets = list(dict.fromkeys(t for r in records for t in r["targets"])) if n else DEFAULT_TARGETS
    by_target = {t: dict(pairs_reached=0, pairs_searched=0, pairs_overridden=0, total_overrides=0,
                         rescued=0, hurt=0) for t in targets}
    by_search_idx = {}
    hp_deltas: dict[str, list[float]] = {t: [] for t in targets}
    stages: dict[str, dict] = {}
    greedy_wins = beam_wins = rescued = hurt = overridden = overridden_rescued = overridden_hurt = 0
    total_searches = total_overrides = total_aborts = total_prefix_aborts = mismatches = 0
    greedy_s = beam_s = search_s = 0.0
    confirm_calls = confirm_rejected = wide_searches = 0
    for pair in records:
        g, b = pair["greedy"], pair["beam"]
        rescue, harm = b["win"] and not g["win"], g["win"] and not b["win"]
        greedy_wins += g["win"]
        beam_wins += b["win"]
        rescued += rescue
        hurt += harm
        if b["overrides_count"]:
            overridden += 1
            overridden_rescued += rescue
            overridden_hurt += harm
        mismatches += pair["zero_override_mismatch"]
        stage = stages.setdefault(g["death_stage"], dict(pairs=0, rescued=0, hurt=0))
        stage["pairs"] += 1
        stage["rescued"] += rescue
        stage["hurt"] += harm
        overrides = Counter(event["target"] for event in b["overrides"])
        for t in targets:
            row = by_target[t]
            row["pairs_reached"] += t in g["target_entry_hp"] or t in b["target_entry_hp"]
            row["pairs_searched"] += b["searches_by_target"].get(t, 0) > 0
            if overrides[t]:
                row["pairs_overridden"] += 1
                row["total_overrides"] += overrides[t]
                row["rescued"] += rescue
                row["hurt"] += harm
            hp_deltas[t].extend(_both_won_hp_deltas(g, b, t))
        searches = _search_counts_by_idx(b)
        idx_overrides = Counter(str(event.get("search_idx", 1)) for event in b["overrides"])
        for idx in searches.keys() | idx_overrides.keys():
            if not (searches.get(idx) or idx_overrides[idx]):
                continue
            row = by_search_idx.setdefault(idx, dict(total_searches=0, total_overrides=0, pairs_overridden=0,
                                                     rescued=0, hurt=0, only_this_idx_pairs=0,
                                                     only_this_idx_rescued=0, only_this_idx_hurt=0))
            row["total_searches"] += searches.get(idx, 0)
            if idx_overrides[idx]:
                row["total_overrides"] += idx_overrides[idx]
                row["pairs_overridden"] += 1
                row["rescued"] += rescue
                row["hurt"] += harm
                if len(idx_overrides) == 1:
                    row["only_this_idx_pairs"] += 1
                    row["only_this_idx_rescued"] += rescue
                    row["only_this_idx_hurt"] += harm
        total_searches += sum(b["searches_by_target"].values())
        total_overrides += b["overrides_count"]
        total_aborts += b["aborts"]
        total_prefix_aborts += b["prefix_aborts"]
        greedy_s += g["seconds"]
        beam_s += b["seconds"]
        search_s += b["beam_total_s"]
        confirm_calls += b.get("confirm_calls", 0)
        confirm_rejected += b.get("confirm_rejected", 0)
        wide_searches += b.get("wide_searches", 0)

    for t, deltas in hp_deltas.items():
        by_target[t]["both_won_exit_hp_delta_pp"] = sum(deltas) / len(deltas) if deltas else None
    net = rescued - hurt
    lift = 100 * net / n if n else None
    # Sample SE of the paired differences in {-1, 0, 1}, converted to percentage points.
    se = 100 * math.sqrt((n * (rescued + hurt) - net**2) / (n**2 * (n - 1))) if n > 1 else None
    ci = [lift - 1.96 * se, lift + 1.96 * se] if se is not None else [None, None]
    indices = sorted(by_search_idx, key=lambda idx: int(idx) if idx.isdigit() else math.inf)
    return {
        "n_pairs": n, "greedy_wins": greedy_wins, "beam_wins": beam_wins,
        "greedy_wr_pct": 100 * greedy_wins / n if n else None, "beam_wr_pct": 100 * beam_wins / n if n else None,
        "lift_pp": lift, "paired_se_pp": se, "paired_ci95_pp": ci, "mcnemar_p": exact_mcnemar_p(rescued, hurt),
        "rescued": rescued, "hurt": hurt, "both_win": greedy_wins - hurt, "both_loss": n - greedy_wins - rescued,
        "zero_override_pairs": n - overridden, "zero_override_mismatches": mismatches, "overridden_pairs": overridden,
        "overridden_rescued": overridden_rescued, "overridden_hurt": overridden_hurt,
        "by_target": by_target,
        **({"by_search_idx": {idx: by_search_idx[idx] for idx in indices}} if include_search_idx else {}),
        "by_greedy_death_stage": stages,
        "timing": {
            "mean_greedy_s": greedy_s / n if n else None, "mean_beam_s": beam_s / n if n else None,
            "mean_beam_overhead_s": (beam_s - greedy_s) / n if n else None,
            "mean_beam_s_per_search": search_s / total_searches if total_searches else None,
            "total_searches": total_searches, "total_overrides": total_overrides, "total_aborts": total_aborts,
            "total_prefix_aborts": total_prefix_aborts,
            **({"confirm_calls": confirm_calls, "confirm_rejected": confirm_rejected} if confirm_calls else {}),
            **({"wide_searches": wide_searches} if wide_searches else {}),
        },
    }


def format_summary(s: dict) -> str:
    lift = "n/a" if s["lift_pp"] is None else f"{s['lift_pp']:+.2f}pp"
    rates = f" ({s['greedy_wr_pct']:.1f}% -> {s['beam_wr_pct']:.1f}%)" if s["n_pairs"] else ""
    se = "n/a" if s["paired_se_pp"] is None else f"{s['paired_se_pp']:.2f}pp"
    lo, hi = s["paired_ci95_pp"]
    ci = "n/a" if lo is None else f"[{lo:+.2f}, {hi:+.2f}]pp"
    t = s["timing"]
    extra = f" | confirm calls {t['confirm_calls']}, rejected {t['confirm_rejected']}" if t.get("confirm_calls") else ""
    if t.get("wide_searches"):
        extra += f" | wide searches {t['wide_searches']}"
    return (f"{s['n_pairs']} pairs | wins {s['greedy_wins']} -> {s['beam_wins']}{rates} "
            f"| rescued +{s['rescued']} / hurt -{s['hurt']}, lift {lift}, SE {se}, 95% CI {ci}, McNemar p={s['mcnemar_p']:.4g}"
            f" | zero-override mismatches {s['zero_override_mismatches']}/{s['zero_override_pairs']}"
            f" | searches {t['total_searches']}, overrides {t['total_overrides']}, aborts {t['total_aborts']}, "
            f"prefix aborts {t['total_prefix_aborts']}{extra}")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", prefix=path.stem + "-", suffix=".tmp", dir=path.parent,
                                     encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _completed(path: Path, seed: str) -> bool:
    if not path.exists():
        return False
    if json.loads(path.read_text())["seed"] != seed:
        raise ValueError(f"{path} does not match panel seed {seed}")
    return True


@contextmanager
def claim_case(dest: Path, seed: str, shard: int, claim: bool) -> Iterator[bool]:
    if _completed(dest, seed):
        yield False
        return
    if not claim:
        yield True
        return
    path = dest.with_suffix(".claim")
    try:
        f = path.open("x")
    except FileExistsError:
        yield False
        return
    try:
        with f:
            f.write(f"{shard}\n")
        # A worker could have finished and released its claim since the first read.
        yield not _completed(dest, seed)
    finally:
        path.unlink()


def run_panel(args: argparse.Namespace) -> None:
    panel = json.loads(args.panel.read_text())
    if (panel["character"], panel["ascension"]) != ("FOOL", 10):
        raise ValueError("Expected a FOOL A10 panel")
    cases = panel["cases"][:args.limit]
    if len({c["idx"] for c in cases}) != len(cases) or len({c["seed"] for c in cases}) != len(cases):
        raise ValueError("Duplicate panel case index or seed")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    tags = [0]
    host = None
    with ExitStack() as stack:
        for case in cases:
            idx = case["idx"]
            if not args.claim and idx % args.shards != args.shard:
                continue
            dest = args.out / f"pair-{idx:03d}.json"
            with claim_case(dest, case["seed"], args.shard, args.claim) as assigned:
                if not assigned:
                    continue
                if host is None:
                    ctx = make_context(et.real_host_spec(args.host_config), Path(args.checkpoint), args.out,
                                       max_graphs=args.max_graphs, use_graphs=not args.no_graphs)
                    stack.callback(ctx.policy.close)
                    scratch = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp"))
                    sock_path = str(Path(scratch) / "ab.sock")
                    listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                    listener.bind(sock_path)
                    listener.listen(64)
                    host = et.make_search_host(ctx, args.out / "logs", f"beam-ab-{args.shard}of{args.shards}")
                    stack.callback(host.close)
                pair = run_pair(ctx, host, case, listener, sock_path, tags, args)
                write_json(dest, pair)
                g, b = pair["greedy"], pair["beam"]
                print(f"pair {idx:03d} {case['seed']} wins {int(g['win'])}->{int(b['win'])} "
                      f"overrides={b['overrides_count']} aborts={b['aborts']} "
                      f"mismatch={int(pair['zero_override_mismatch'])} {g['seconds'] + b['seconds']:.1f}s", flush=True)


def _parse_target_pwin_hi(spec: str, pwin_lo: float) -> dict[str, float]:
    bounds = {}
    if spec.strip():
        for entry in spec.split(","):
            target, _, value = entry.partition("=")
            target = target.strip()
            if target not in ALL_TARGETS or target in bounds:
                raise ValueError(f"expected distinct target names from {', '.join(ALL_TARGETS)}, got {target!r}")
            try:
                hi = float(value)
            except ValueError:
                raise ValueError(f"expected target=number, got {entry!r}") from None
            if not pwin_lo < hi <= 1.0:
                raise ValueError(f"expected {pwin_lo} < {target} upper bound <= 1, got {hi}")
            bounds[target] = hi
    return bounds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("make_panel", "run", "summarize"), required=True)
    ap.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--seed-stream-init", type=lambda s: int(s, 0), default=DEFAULT_STREAM)
    ap.add_argument("--exclude-panel", type=Path, action="append", default=[],
                    help="exclude seeds from this panel when making a panel (repeatable)")
    ap.add_argument("--checkpoint", default="../checkpoints/FOOL-s44fr4-h15-v255133-ema.pt")
    ap.add_argument("--host-config", default="configs/hosts/colab_search.toml")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--dpwin-thresh", type=float, default=0.05)
    ap.add_argument("--pwin-lo", type=float, default=0.05)
    ap.add_argument("--pwin-hi", type=float, default=0.96)
    ap.add_argument("--target-pwin-hi", default="", help="comma-separated target=pwin_hi overrides")
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--branch-k", type=int, default=3)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--max-finalists", type=int, default=BeamV3Options.max_finalists)
    ap.add_argument("--leaf-turns", type=int, default=BeamV3Options.leaf_turns)
    ap.add_argument("--confirm-worlds", type=int, default=BeamV3Options.confirm_worlds)
    ap.add_argument("--confirm-scope", choices=("stoch_only", "all"), default=BeamV3Options.confirm_scope)
    ap.add_argument("--confirm-trigger", type=float, default=BeamV3Options.confirm_trigger)
    ap.add_argument("--confirm-dpwin", type=float, default=BeamV3Options.confirm_dpwin)
    ap.add_argument("--confirm-t", type=float, default=BeamV3Options.confirm_t)
    ap.add_argument("--confirm-leaf-turns", type=int, default=BeamV3Options.confirm_leaf_turns,
                    help="0 uses --leaf-turns")
    ap.add_argument("--wide-targets", default="", help="comma-separated targets eligible for wider search")
    ap.add_argument("--wide-pwin-hi", type=float, default=BeamV3Options.wide_pwin_hi)
    ap.add_argument("--wide-width", type=int, default=BeamV3Options.wide_width)
    ap.add_argument("--wide-branch-k", type=int, default=BeamV3Options.wide_branch_k)
    ap.add_argument("--wide-max-depth", type=int, default=BeamV3Options.wide_max_depth)
    ap.add_argument("--wide-max-finalists", type=int, default=BeamV3Options.wide_max_finalists)
    ap.add_argument("--k-leaf-worlds", type=int, default=6)
    ap.add_argument("--max-searches-per-turn", type=int, default=1)
    ap.add_argument("--max-graphs", type=int, default=1 << 20)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--claim", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, help="use the first N panel cases across all workers")
    args = ap.parse_args(argv)
    try:
        args.target_pwin_hi = _parse_target_pwin_hi(args.target_pwin_hi, args.pwin_lo)
    except ValueError as exc:
        ap.error(f"--target-pwin-hi: {exc}")
    if args.mode == "make_panel":
        if args.n_seeds < 1:
            ap.error("--n-seeds must be positive")
        path = args.out or DEFAULT_PANEL
        write_json(path, make_panel(args.n_seeds, args.seed_stream_init, args.exclude_panel))
        print(f"Wrote {args.n_seeds} unique seeds to {path}")
        return 0
    if args.out is None:
        ap.error("--out is required for run and summarize")
    args.targets = tuple(t.strip() for t in args.targets.split(","))
    args.wide_targets = tuple(t.strip() for t in args.wide_targets.split(",")) if args.wide_targets.strip() else ()
    if not set(args.wide_targets).issubset(ALL_TARGETS) or len(set(args.wide_targets)) != len(args.wide_targets):
        ap.error(f"--wide-targets must be distinct names from {', '.join(ALL_TARGETS)}")
    if not set(args.targets).issubset(ALL_TARGETS) or len(set(args.targets)) != len(args.targets):
        ap.error(f"--targets must be distinct names from {', '.join(ALL_TARGETS)}")
    if args.mode == "summarize":
        records = [json.loads(p.read_text()) for p in sorted(args.out.rglob("pair-*.json"))]
        summary = summarize_ab(records, None if records else args.targets)
        write_json(args.out / "ab_summary.json", summary)
        print(format_summary(summary))
        for target, row in summary["by_target"].items():
            delta = row["both_won_exit_hp_delta_pp"]
            hp = "n/a" if delta is None else f"{delta:+.2f}pp"
            print(f"  {target} | reached {row['pairs_reached']}, searched {row['pairs_searched']}, "
                  f"overridden {row['pairs_overridden']}, rescued +{row['rescued']} / hurt -{row['hurt']}, "
                  f"both-won exit HP delta {hp}")
        for idx, row in summary["by_search_idx"].items():
            print(f"  search_idx {idx} | searches {row['total_searches']}, overrides {row['total_overrides']} "
                  f"in {row['pairs_overridden']} pairs, rescued +{row['rescued']} / hurt -{row['hurt']} | "
                  f"only this index {row['only_this_idx_pairs']} pairs, "
                  f"rescued +{row['only_this_idx_rescued']} / hurt -{row['only_this_idx_hurt']}")
        return 0
    if not 0 <= args.shard < args.shards or (args.limit is not None and args.limit < 0):
        ap.error("expected 0 <= shard < shards and a nonnegative limit")
    if not 0 <= args.pwin_lo < args.pwin_hi <= 1 or not 0 <= args.dpwin_thresh <= 1:
        ap.error("expected 0 <= pwin-lo < pwin-hi <= 1 and dpwin-thresh in [0, 1]")
    if min(args.width, args.branch_k, args.max_depth, args.k_leaf_worlds, args.max_searches_per_turn) < 1:
        ap.error("search sizes and max-searches-per-turn must be positive")
    if min(args.max_finalists, args.leaf_turns, args.wide_width, args.wide_branch_k, args.wide_max_depth,
           args.wide_max_finalists) < 1 or min(args.confirm_worlds, args.confirm_leaf_turns) < 0:
        ap.error("expected positive search sizes and nonnegative confirm sizes")
    if not all(0 <= x <= 1 for x in (args.wide_pwin_hi, args.confirm_trigger, args.confirm_dpwin)):
        ap.error("expected wide-pwin-hi, confirm-trigger and confirm-dpwin in [0, 1]")
    if not math.isfinite(args.confirm_t):
        ap.error("--confirm-t must be finite")
    run_panel(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
