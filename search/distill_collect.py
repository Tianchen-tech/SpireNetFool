"""Collect training data for distilling the turn beam into the FOOL network: live A10 games on fresh seeds.

    python distill_collect.py --mode run --panel PANEL --out DIR [--anchor-rate 0.02] [--with-greedy]
                              [live_beam_ab.py run arguments: beam settings, --claim --shard K --shards N, ...]

Every game is played once with the turn beam on (the beam settings are live_beam_ab.py's; colab/distill/start_collect.py
fixes Beam v3's), and three kinds of decisions are saved as ExIt records in the author's format (spire.exit_buffer: model
input, legal mask, target action, search statistics):

* ``corrections``: the beam's executed plan differs from the network's own choice. Target = the beam's action;
  gain = the plan's 1-turn dpwin; gain_s2 / t_stat = its 2-turn confirmation, when it had one. Only the first
  departure of a plan (meta ``first_diff``) has search scores for both actions (cand_scores).
* ``agreements``: the beam searched here, or executed a plan step equal to the network's choice. Target = the
  network's action (meta ``search`` tells whether the search's best was the network's own line or failed the gate).
* ``anchors``: a random sample (``--anchor-rate``) of all other decisions. Target = the network's action.

Records go to DIR/shards/<kind>/shard-game-<idx:06d>.pt. DIR/pair-<idx:03d>.json, written last, has the game's outcome,
the beam counters, the shard paths and one line of metadata per record (in decision order; the i-th line of a kind is
the i-th record of that kind's shard), so supervise.py, ab_worker.py and health.py work unchanged, and a game is either
complete or played again. Read the records back with load_games. Nothing here changes how the beam plays.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from functools import partial
import json
from pathlib import Path
import random
import socket
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

import live_beam_ab as ab
from spire import exit_teacher as et
from spire.exit_buffer import ExitRecord, load_exit_shard, save_exit_shard
from spire.schema import ActionCol, G, Verb
from spire.tokenize import Sample

KINDS = ("corrections", "agreements", "anchors")


def action_probs(logits: np.ndarray) -> np.ndarray:
    """Softmax over the finite logits (illegal and cycle-banned actions are -inf in the live logits)."""
    x = np.asarray(logits, dtype=np.float64)
    ok = np.isfinite(x)
    p = np.zeros(len(x))
    if ok.any():
        e = np.exp(x[ok] - x[ok].max())
        p[ok] = e / e.sum()
    return p


def copy_sample(s: Sample) -> Sample:
    """Detach a sample from the encoded batch it is a view of. The cycle bans the network saw are in ``history``."""
    return Sample(s.types.copy(), s.raw.copy(), s.rel.copy(), s.edges.copy(), s.cond.copy(), tuple(s.counts),
                  s.history.copy())


def verb_name(frame: Any, action: int) -> str:
    actions = getattr(frame, "actions", None)
    if actions is None or action >= len(actions):
        return "?"
    v = int(actions[action, ActionCol.VERB])
    try:
        return Verb(v).name
    except ValueError:
        return str(v)


@dataclass
class RecordingArm(ab.BeamArm):
    """BeamArm that also keeps, per decision, what the beam taught (see the module docstring). Playing is unchanged."""

    anchor_rate: float = field(default=0.0, kw_only=True)
    rng: random.Random = field(default_factory=random.Random, kw_only=True)
    version: int = field(default=0, kw_only=True)
    records: dict[str, list[ExitRecord]] = field(default_factory=lambda: {k: [] for k in KINDS}, init=False)
    meta: list[dict[str, Any]] = field(default_factory=list, init=False)
    _plan: dict[str, Any] | None = field(default=None, init=False)
    _plan_pos: int = field(default=-1, init=False)
    _last_search: tuple | None = field(default=None, init=False)
    _last_confirm: dict | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        search, confirm = self.search, self.confirm

        def recording_search(*a, **kw):
            self._last_search = search(*a, **kw)
            return self._last_search

        def recording_confirm(*a, **kw):
            self._last_confirm = confirm(*a, **kw)
            return self._last_confirm

        self.search = recording_search
        if confirm is not None:
            self.confirm = recording_confirm

    def choose(self, frame, pre_player, bans, logits, sample, greedy, head, step) -> int:
        ctl = self.controller
        pending = bool(ctl.pending_seq)  # a plan accepted at an earlier decision of this turn is running
        n_over, n_abort, n_prefix = len(self.overrides), len(self.abort_events), ctl.prefix_aborts
        n_search = sum(self.searches_by_target.values())
        self._last_search = self._last_confirm = None
        action = super().choose(frame, pre_player, bans, logits, sample, greedy, head, step)
        dropped = ctl.prefix_aborts > n_prefix  # the plan's next step was illegal here: the plan was given up
        searched = (sum(self.searches_by_target.values()) > n_search and len(self.abort_events) == n_abort
                    and not dropped)
        if dropped:
            from_plan = False
        elif len(self.overrides) > n_over:  # accepted here: the action is the first step of a new plan
            self._plan, self._plan_pos = self.overrides[-1], 0
            from_plan = True
        elif pending:
            self._plan_pos += 1
            from_plan = True
        else:
            from_plan = False
        if action != greedy:
            assert from_plan, "the beam only departs from the network inside an accepted plan"
            kind = "corrections"
        elif from_plan or searched:
            kind = "agreements"
        elif self.anchor_rate > 0 and self.rng.random() < self.anchor_rate:
            kind = "anchors"
        else:
            return action
        self._record(kind, frame, logits, sample, greedy, action, head, step, from_plan, searched)
        return action

    def _search_meta(self) -> dict[str, Any]:
        greedy_seq, baseline, best = self._last_search[:3]
        out = {"dpwin": round(best["mean_pwin"] - baseline["mean_pwin"], 5), "best_is_greedy": bool(best["is_greedy"]),
               "best_len": len(best["seq"]), "greedy_len": len(greedy_seq)}
        if self._last_confirm is not None:
            out.update(confirm_dpwin=self._last_confirm["dpwin"], confirm_t=self._last_confirm["t"])
        return out

    def _record(self, kind, frame, logits, sample, greedy, action, head, step, from_plan, searched) -> None:
        p = action_probs(logits)
        target = action if kind == "corrections" else greedy
        plan = self._plan if from_plan else None
        first_diff = bool(plan and kind == "corrections" and self._plan_pos == plan["first_diff_idx"])
        confirm = (plan or {}).get("confirm") or {}
        gain = float(plan["dpwin"]) if kind == "corrections" else 0.0
        stage = self.controller.pending_target or "none"
        rows = (int(greedy), int(action)) if action != greedy else (int(greedy),)
        self.records[kind].append(ExitRecord(
            sample=copy_sample(sample), target_action=int(target), legal_mask=np.isfinite(logits), cand_rows=rows,
            greedy_action=int(greedy), gain=gain,
            gain_s2=float(confirm["dpwin"]) if kind == "corrections" and confirm else gain,
            t_stat=float(confirm["t"]) if kind == "corrections" and confirm else 0.0,
            dv_after=float(plan["dval"]) if kind == "corrections" else 0.0,
            p_old=float(p[target]), p_group_old=float(p[target]), teacher_version=int(self.version), stage=stage,
            verb=verb_name(frame, target), char="FOOL", ascension=10, ts=time.time(),
            cand_scores=(float(plan["greedy_leaf_pwin"]), float(plan["beam_leaf_pwin"])) if first_diff else (),
            cand_p_old=tuple(float(p[r]) for r in rows),
        ))
        self.meta.append({
            "kind": kind, "step": int(step), "target": stage, "turn": int(frame.gvals[G.COMBAT_ROUND]),
            "action": int(action), "greedy": int(greedy), "n_actions": int(frame.n_actions),
            "n_legal": int(np.isfinite(logits).sum()), "verb": verb_name(frame, target),
            "p_action": round(float(p[action]), 5), "p_greedy": round(float(p[greedy]), 5),
            "cur_pwin": round(float(head["pwin"]), 5) if head and "pwin" in head else None,
            "plan_pos": self._plan_pos if from_plan else None, "first_diff": first_diff,
            **({"plan": {"k1_dpwin": plan["dpwin"], "dval": plan["dval"], "turn": plan["turn"],
                         "search_idx": plan["search_idx"], "first_diff_idx": plan["first_diff_idx"],
                         "seq_len": plan["beam_seq_len"], "stop": plan["best_stop_reason"],
                         **({"confirm_dpwin": confirm["dpwin"], "confirm_t": confirm["t"]} if confirm else {})}}
               if plan else {}),
            **({"search": self._search_meta()} if searched and self._last_search is not None else {}),
        })


def run_game(ctx, host, case, listener, sock_path, tags, args, extra) -> dict:
    """One beam game (live_beam_ab.run_pair's beam arm, same world stream), plus its greedy twin if asked."""
    idx, seed = case["idx"], case["seed"]
    job = ab.EpisodeJob(ab.parse_lineup("FOOL", ctx.tok.vocab), "FOOL", 10, seed, seed)
    greedy = ab.run_episode(ctx, host, job, args.targets) if extra.with_greedy else None
    worlds = ab.SeedStream(7301947 + idx * 4999)
    options = ab.BeamV3Options.from_args(args)
    search = partial(ab._search_turn, ctx=ctx, host=host, worlds=worlds, listener=listener, sock_path=sock_path,
                     tags=tags, args=args, options=options)

    def confirm(frame, pre_player, baseline, best):
        seeds = [worlds.next() for _ in range(options.confirm_worlds)]
        return ab.confirm_best_vs_greedy(
            ctx, host, frame, pre_player, baseline, best, seeds, int(frame.gvals[G.COMBAT_ROUND]), 10,
            listener, sock_path, tags, leaf_turns=options.confirm_leaf_turns or options.leaf_turns,
        )

    ctl = ab.TurnBeamController(args.max_searches_per_turn, args.dpwin_thresh)
    arm = RecordingArm(ctl, search, args.pwin_lo, args.pwin_hi, target_pwin_hi=getattr(args, "target_pwin_hi", {}),
                       options=options, confirm=confirm, anchor_rate=extra.anchor_rate,
                       rng=random.Random(f"distill-anchors/{seed}"), version=int(ctx.version))
    beam = ab.run_episode(ctx, host, job, args.targets, arm)
    for old in args.out.glob(f"shards/*/shard-game-{idx:06d}.pt"):  # left by an attempt that died before its record
        old.unlink()
    shards = {}
    for kind in KINDS:
        if arm.records[kind]:
            path = save_exit_shard(args.out / "shards" / kind, "game", idx, arm.records[kind], max_shards=0,
                                   vocab_hash=int(ctx.vocab_hash), catalog_hash=int(ctx.catalog_hash))
            shards[kind] = str(path.relative_to(args.out))
    mismatch = bool(greedy and beam["overrides_count"] == 0
                    and (greedy["win"], greedy["decisions"]) != (beam["win"], beam["decisions"]))
    return {
        "idx": idx, "seed": seed, "targets": list(args.targets), "pwin_lo": args.pwin_lo, "pwin_hi": args.pwin_hi,
        "target_pwin_hi": getattr(args, "target_pwin_hi", {}), "max_searches_per_turn": args.max_searches_per_turn,
        **(asdict(options) if options else {}), "anchor_rate": extra.anchor_rate,
        "vocab_hash": int(ctx.vocab_hash), "catalog_hash": int(ctx.catalog_hash), "version": int(ctx.version),
        "greedy": greedy, "beam": beam, "zero_override_mismatch": mismatch,
        "counts": {k: len(arm.records[k]) for k in KINDS}, "shards": shards, "records": arm.meta,
    }


def load_games(out: Path, expected_vocab_hash: int | None = None) -> list[dict]:
    """Every finished game of a collection directory, with ``game["data"][kind]`` = [(meta, ExitRecord), ...]."""
    games = []
    for path in sorted(Path(out).glob("pair-*.json")):
        game = json.loads(path.read_text())
        by_kind = {k: [m for m in game["records"] if m["kind"] == k] for k in KINDS}
        game["data"] = {}
        for kind in KINDS:
            shard = game["shards"].get(kind)
            recs = load_exit_shard(Path(out) / shard, expected_vocab_hash=expected_vocab_hash) if shard else []
            if len(recs) != len(by_kind[kind]):
                raise ValueError(f"{path.name}: {len(recs)} {kind} records for {len(by_kind[kind])} lines of metadata")
            for m, r in zip(by_kind[kind], recs):
                if (r.target_action, r.greedy_action) != ((m["action"] if kind == "corrections" else m["greedy"]),
                                                          m["greedy"]):
                    raise ValueError(f"{path.name}: {kind} step {m['step']} does not match its record")
            game["data"][kind] = list(zip(by_kind[kind], recs))
        games.append(game)
    return games


def run_collect_panel(args: argparse.Namespace, extra: argparse.Namespace) -> None:
    """live_beam_ab.run_panel with run_game in place of run_pair (same claims, so ab_worker.py's restarts apply)."""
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
            with ab.claim_case(dest, case["seed"], args.shard, args.claim) as assigned:
                if not assigned:
                    continue
                if host is None:
                    ctx = ab.make_context(et.real_host_spec(args.host_config), Path(args.checkpoint), args.out,
                                          max_graphs=args.max_graphs, use_graphs=not args.no_graphs)
                    stack.callback(ctx.policy.close)
                    scratch = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp"))
                    sock_path = str(Path(scratch) / "ab.sock")
                    listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                    listener.bind(sock_path)
                    listener.listen(64)
                    host = et.make_search_host(ctx, args.out / "logs", f"distill-{args.shard}of{args.shards}")
                    stack.callback(host.close)
                game = run_game(ctx, host, case, listener, sock_path, tags, args, extra)
                ab.write_json(dest, game)
                b, n = game["beam"], game["counts"]
                print(f"game {idx:03d} {case['seed']} win={int(b['win'])} overrides={b['overrides_count']} "
                      f"corrections={n['corrections']} agreements={n['agreements']} anchors={n['anchors']} "
                      f"aborts={b['aborts']} {b['seconds'] + (game['greedy'] or {}).get('seconds', 0):.1f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--anchor-rate", type=float, default=0.02, help="share of the other decisions kept as anchors")
    ap.add_argument("--with-greedy", action="store_true", help="also play each seed without search first (paired)")
    extra, rest = ap.parse_known_args(argv)
    if not 0.0 <= extra.anchor_rate <= 1.0:
        ap.error("--anchor-rate must be in [0, 1]")
    if "--mode" not in rest or rest[rest.index("--mode") + 1:rest.index("--mode") + 2] != ["run"]:
        ap.error("only --mode run is supported (make panels and summaries with live_beam_ab.py)")
    original = ab.run_panel
    ab.run_panel = partial(run_collect_panel, extra=extra)  # live_beam_ab.main checks the beam arguments, then runs this
    try:
        return ab.main(rest)
    finally:
        ab.run_panel = original


if __name__ == "__main__":
    sys.exit(main())
