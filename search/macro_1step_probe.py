"""Fast diagnostic probes on Fool A10:
1) --mode late_oracle: true real-seed Oracle upper bound on floor 44..47 card rewards (24 dev1000 losses).
2) --mode macro_1step: fair-play deterministic 1-step P(win|s') / V(s') macro lookahead paired A/B across Acts 1-3.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import socket
import tempfile
import time
from typing import Any

import numpy as np
import torch
from spire import exit_teacher as et
from spire.actor import BatchShape, EpisodeJob, TorchPolicy, parse_lineup
from spire.gym import SeedStream, same_obs
from spire.habit_eval import extract_card_reward_offers
from spire.proto import Frame, encode_step, parse_frame
from spire.schema import ActionCol, CardCol, CardSelectSub, G, Kind, OptionCol, OptionKind, Result, Table, Verb

MACRO_1STEP_KINDS = frozenset({Kind.CARD_REWARD, Kind.REST, Kind.SHOP, Kind.CARD_SELECT})
MACRO_1STEP_SELECT_SUBS = frozenset({
    CardSelectSub.DECK_UPGRADE,
    CardSelectSub.DECK_TRANSFORM,
    CardSelectSub.DECK_ENCHANT,
})


def keep_captured_shapes(policy: TorchPolicy, need: BatchShape) -> BatchShape:
    key = (need.batch, need.tokens)
    shape = policy._caps.get(key)
    if shape is None or not shape.fits(need):
        shape = need if shape is None else BatchShape(*(max(a, b) for a, b in zip(shape.astuple(), need.astuple())))
        policy._caps[key] = shape
        policy._staging.setdefault(shape, [])
    return shape


def make_context(spec: Any, checkpoint: Path, out: Path, *, require_search: bool) -> et.TeacherCtx:
    if require_search and ("--search" not in spec.command or "--allow-debug-options" in spec.command):
        raise ValueError("Expected public search host")
    net, tok, version, extra = et.load_policy_net(
        checkpoint, device="cuda", weights="ema", vocab_path=spec.vocab, catalog_path=spec.catalog
    )
    assert version == 255133 and extra["actor_reset_flags"] == 134216475
    ratings = "configs/removal-ratings.json"
    tok.config = replace(
        tok.config, commit_select=True, removal_rule=True, removal_ratings=ratings, rules_mode="free"
    )
    net.rules_mode = "free"
    policy = TorchPolicy(
        net, tok, mode="greedy", seed=0, version=version,
        use_graphs=True, max_graphs=1 << 20, include_pwin=True,
    )
    policy._grow_shape = keep_captured_shapes.__get__(policy)
    return et.TeacherCtx(
        tok, net, policy, et.GameLogger(tok.vocab, out, {}), spec, extra["actor_reset_flags"],
        et.load_rule(tok.vocab, ratings), tok.vocab.hash, extra["catalog_hash"], version,
        tuple(tok.vocab["enum:RoomType"].entries), torch.device("cuda"),
    )


def reward_rows(frame: Frame, vocab: Any, bans: set[int], scores: np.ndarray) -> dict[int, str]:
    """Map legal pick/skip action rows at CARD_REWARD to card name or SKIP."""
    result: dict[int, str] = {}
    skip_id = vocab["card_reward_alt"].index["SKIP"]
    for i, action in enumerate(frame.actions):
        if i in bans or not np.isfinite(scores[i]):
            continue
        verb = int(action[ActionCol.VERB])
        table, row = int(action[ActionCol.SRC_TABLE]), int(action[ActionCol.SRC_ROW])
        if verb == int(Verb.PICK_OFFER_CARD) and table == int(Table.CARDS):
            c = frame.table(Table.CARDS)[row]
            result[i] = vocab["card"].entries[int(c[CardCol.CARD_ID])]
        elif verb == int(Verb.SKIP):
            result[i] = "SKIP"
        elif verb == int(Verb.CHOOSE_OPTION) and table == int(Table.OPTIONS):
            op = frame.table(Table.OPTIONS)[row]
            if int(op[OptionCol.KIND]) == int(OptionKind.CARD_REWARD_ALT) and int(op[OptionCol.KEY_ID]) == skip_id:
                result[i] = "SKIP"
    return result


def play_suffix_tracked(ctx: et.TeacherCtx, host: Any, frame: Frame, player: et.Player) -> dict[str, Any]:
    """Play greedily to terminal and track final floor, bosses_won, and boss entry HP."""
    steps = 0
    boss_room_id = ctx.room_names.index("Boss")
    boss_hp: list[float] = []
    seen_boss_keys: set[tuple[int, int]] = set()
    last_floor = 0
    last_bosses = 0
    while frame.is_obs:
        g = frame.gvals
        last_floor = int(g[G.TOTAL_FLOOR])
        last_bosses = int(g[G.BOSSES_WON])
        if int(g[G.IN_COMBAT]) and int(g[G.ROOM_TYPE]) == boss_room_id:
            bk = (int(g[G.ACT_INDEX]), last_bosses)
            if bk not in seen_boss_keys:
                seen_boss_keys.add(bk)
                hp, mhp = et._seat0_hp_max(frame)
                if mhp > 0:
                    boss_hp.append(round(hp / mhp, 4))
        actions, _, samples = et.decide(ctx, [(frame, player)])
        player.record(frame, samples[0], actions[0])
        frame = host.step(actions[0])
        steps += 1
        if steps >= et.MAX_DECISIONS:
            raise ValueError("Incomplete suffix: MAX_DECISIONS")
    if not frame.is_terminal or frame.result not in (Result.WIN, Result.LOSS):
        raise ValueError(f"Incomplete terminal frame: {frame.result}")
    return {
        "win": bool(frame.result == Result.WIN),
        "steps": steps,
        "floor": last_floor,
        "bosses_won": last_bosses + (1 if frame.result == Result.WIN else 0),
        "boss_hp": boss_hp,
    }


# --------------------------------------------------------------------------- Mode 1: Late-Reward True Oracle


def run_late_oracle_case(ctx: et.TeacherCtx, host: Any, case: dict[str, Any]) -> dict[str, Any]:
    seed = case["seed"]
    job = EpisodeJob(parse_lineup("FOOL", ctx.tok.vocab), "FOOL", 10, seed, seed)
    reset_cmd = job.reset_cmd(ctx.flags, et.MAX_DECISIONS)
    f = host.reset_with(reset_cmd)
    player = et.Player(ctx)
    prefix_actions: list[int] = []
    offer_info: dict[str, Any] | None = None
    saved_sig: tuple[int, np.ndarray, np.ndarray] | None = None
    saved_pre: et.Player | None = None
    t0 = time.monotonic()

    while f.is_obs:
        floor = int(f.gvals[G.TOTAL_FLOOR])
        eligible = (
            offer_info is None
            and f.kind == Kind.CARD_REWARD
            and int(f.gvals[G.ACT_INDEX]) == 2
            and 44 <= floor <= 47
        )
        offers = extract_card_reward_offers(f, ctx.tok.vocab["card"].entries) if eligible else []
        pre = player.fork() if len(set(offers)) >= 2 else None
        actions, logits, samples, heads = et.decide_with_heads(ctx, [(f, player)])
        greedy = actions[0]
        if pre is not None:
            scores = logits[0]
            labels = reward_rows(f, ctx.tok.vocab, set(player.cycle.active_bans), scores)
            # Deduplicate duplicate card names, always keeping greedy row for its label
            by_label: dict[str, int] = {}
            if greedy in labels:
                by_label[labels[greedy]] = greedy
            for row, lbl in labels.items():
                if lbl not in by_label:
                    by_label[lbl] = row
            offer_info = {
                "floor": floor,
                "step": len(prefix_actions),
                "offers": offers,
                "pwin_at_offer": round(heads[0]["pwin"], 4),
                "value_at_offer": round(heads[0]["value"], 4),
                "greedy_row": greedy,
                "greedy_label": labels.get(greedy, f"ROW_{greedy}"),
                "by_label": by_label,
            }
            saved_sig = (int(f.step_id), tuple(int(x) for x in f.gvals), np.array(f.actions, copy=True))
            saved_pre = pre.fork()
        if offer_info is None:
            prefix_actions.append(greedy)
        player.record(f, samples[0], greedy)
        f = host.step(greedy)
        if len(prefix_actions) >= et.MAX_DECISIONS:
            raise ValueError("Decision cap")

    assert f.is_terminal and f.result in (Result.WIN, Result.LOSS)
    greedy_win = bool(f.result == Result.WIN)
    if offer_info is None or saved_sig is None or saved_pre is None:
        return {
            "seed": seed,
            "reached": False,
            "greedy_win": greedy_win,
            "seconds": round(time.monotonic() - t0, 2),
        }

    saved_step_id, saved_gvals, saved_actions = saved_sig
    choices_out: dict[str, dict[str, Any]] = {
        offer_info["greedy_label"]: {"row": offer_info["greedy_row"], "win": greedy_win, "is_greedy": True}
    }
    for lbl, row in offer_info["by_label"].items():
        if row == offer_info["greedy_row"]:
            continue
        # Fast deterministic C# prefix replay (zero GPU calls!)
        fr = host.reset_with(reset_cmd)
        for a in prefix_actions:
            assert fr.is_obs
            fr = host.step(a)
        assert (
            fr.is_obs
            and int(fr.step_id) == saved_step_id
            and tuple(int(x) for x in fr.gvals) == saved_gvals
            and np.array_equal(fr.actions, saved_actions)
        ), f"{seed}: prefix replay diverged"
        alt_player = saved_pre.fork()
        # Observe & record alternative at offer frame
        alt_acts, _, alt_samples = et.decide(ctx, [(fr, alt_player)])
        assert alt_acts[0] == offer_info["greedy_row"]
        alt_player.record(fr, alt_samples[0], row)
        res = play_suffix_tracked(ctx, host, host.step(row), alt_player)
        choices_out[lbl] = {"row": row, "win": res["win"], "floor": res["floor"], "is_greedy": False}

    any_alt_wins = any(v["win"] and not v["is_greedy"] for v in choices_out.values())
    return {
        "seed": seed,
        "reached": True,
        "floor": offer_info["floor"],
        "offers": offer_info["offers"],
        "pwin_at_offer": offer_info["pwin_at_offer"],
        "value_at_offer": offer_info["value_at_offer"],
        "greedy_label": offer_info["greedy_label"],
        "greedy_win": greedy_win,
        "any_alt_wins": any_alt_wins,
        "choices": choices_out,
        "seconds": round(time.monotonic() - t0, 2),
    }


def run_late_oracle_mode(args: argparse.Namespace) -> None:
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    cases = panel["cases"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ctx = make_context(
        et.real_host_spec(args.host_config), Path(args.checkpoint), out, require_search=False
    )
    host = et.make_search_host(ctx, out / "logs", "oracle")
    results: list[dict[str, Any]] = []
    try:
        for idx, case in enumerate(cases):
            dest = out / f"oracle-{idx:02}.json"
            if dest.exists():
                rec = json.loads(dest.read_text(encoding="utf-8"))
                assert rec["seed"] == case["seed"]
            else:
                rec = run_late_oracle_case(ctx, host, case)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp.replace(dest)
            results.append(rec)
            print(
                f"oracle {idx:02}/{len(cases)} {case['seed']} reached={rec['reached']} "
                f"greedy_win={rec['greedy_win']} any_alt_wins={rec.get('any_alt_wins')} {rec['seconds']}s",
                flush=True,
            )
    finally:
        host.close()
        ctx.policy.close()

    reached = [r for r in results if r["reached"]]
    greedy_losses = [r for r in reached if not r["greedy_win"]]
    rescued_oracle = [r for r in greedy_losses if r["any_alt_wins"]]
    summary = {
        "n_cases": len(results),
        "reached": len(reached),
        "greedy_losses": len(greedy_losses),
        "oracle_rescued": len(rescued_oracle),
        "oracle_rescue_rate_among_losses": round(len(rescued_oracle) / max(1, len(greedy_losses)), 4),
        "implied_full_dev1000_ceiling_pp": round(80.0 * len(rescued_oracle) / max(1, len(greedy_losses)) / 10.0, 2),
        "rescued_details": [
            {
                "seed": r["seed"],
                "floor": r["floor"],
                "greedy": r["greedy_label"],
                "winning_alts": [k for k, v in r["choices"].items() if v["win"] and not v["is_greedy"]],
                "pwin_at_offer": r["pwin_at_offer"],
            }
            for r in rescued_oracle
        ],
    }
    (out / "oracle_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("ORACLE_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


# --------------------------------------------------------------------------- Mode 2: Deterministic 1-Step Macro Lookahead


def is_macro_1step_eligible(frame: Frame) -> bool:
    if not frame.is_obs or int(frame.gvals[G.IN_COMBAT]) != 0 or frame.n_actions < 2:
        return False
    kind = Kind(int(frame.gvals[G.KIND]))
    if kind not in MACRO_1STEP_KINDS:
        return False
    if kind == Kind.CARD_SELECT:
        sub = int(frame.gvals[G.KIND_SUB])
        if sub not in MACRO_1STEP_SELECT_SUBS:
            return False
        if int(frame.gvals[G.SEL_COUNT]) >= int(frame.gvals[G.SEL_MAX]):
            return False
    return True


def select_1step_candidates(
    ctx: et.TeacherCtx, frame: Frame, scores: np.ndarray, bans: set[int], greedy: int, max_k: int = 6
) -> tuple[list[int], float]:
    """Return deduplicated candidate action rows (always starting with greedy) and greedy_prob."""
    reps, greedy_gp, _, _, _ = et.legal_action_stats(ctx, frame, scores, bans, greedy)
    kind = Kind(int(frame.gvals[G.KIND]))
    # Exclude DISCARD_POTION and CANCEL from macro candidates (unless greedy itself is one)
    filtered = [
        r for r in reps
        if r["is_greedy"] or r["verb"] not in (int(Verb.DISCARD_POTION), int(Verb.CANCEL))
    ]
    if kind == Kind.REST:
        # Only probe REST when there are >=2 non-PROCEED choices (e.g. HEAL vs SMITH)
        non_proceed = [r for r in filtered if r["verb"] != int(Verb.PROCEED)]
        if len(non_proceed) < 2:
            return [], greedy_gp
        filtered = non_proceed
    if len(filtered) < 2:
        return [], greedy_gp

    chosen: list[int] = [greedy]
    seen: set[int] = {greedy}
    # Always reserve SKIP / PROCEED (LEAVE) if legal
    skip_rows: set[int] = set()
    if kind == Kind.CARD_REWARD:
        rrows = reward_rows(frame, ctx.tok.vocab, bans, scores)
        skip_rows = {row for row, lbl in rrows.items() if lbl == "SKIP"}
    for r in filtered:
        if r["row"] in seen:
            continue
        if r["verb"] in (int(Verb.SKIP), int(Verb.PROCEED)) or r["row"] in skip_rows:
            chosen.append(r["row"])
            seen.add(r["row"])
    others = sorted(
        (r for r in filtered if r["row"] not in seen),
        key=lambda r: (-r["group_prob"], -r["logit"], r["row"]),
    )
    for r in others:
        if len(chosen) >= max_k:
            break
        chosen.append(r["row"])
        seen.add(r["row"])
    return chosen, float(greedy_gp)


def eval_1step_candidates(
    ctx: et.TeacherCtx,
    host: Any,
    frame: Frame,
    pre_player: et.Player,
    cand_rows: list[int],
    worlds: SeedStream,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
) -> dict[int, dict[str, Any]] | None:
    """Fork 1 child per candidate (shared CRN seed), take 1 action + resolve immediate CARD_SELECT subprompt, evaluate heads."""
    w_seed = worlds.next()
    tag_box[0] += 1
    got = et.fork_macro_kids(host, frame, [w_seed] * len(cand_rows), tag_box[0], listener, sock_path)
    if got is None:
        return None

    parent_kind = Kind(int(frame.gvals[G.KIND]))
    batch: list[dict[str, Any]] = []
    for row, (s, pid, first) in zip(cand_rows, got):
        batch.append({
            "sock": s,
            "pid": pid,
            "frame": parse_frame(first),
            "player": pre_player.fork(),
            "cand_row": row,
            "steps": 0,
        })

    eval_items: list[tuple[dict[str, Any], Frame, et.Player]] = []
    out: dict[int, dict[str, Any]] = {}
    try:
        while batch:
            acts, _, samples = et.decide(ctx, [(e["frame"], e["player"]) for e in batch])
            for i, e in enumerate(batch):
                fr = e["frame"]
                a = e["cand_row"] if e["steps"] == 0 else acts[i]
                e["player"].record(fr, samples[i], a)
                try:
                    e["sock"].sendall(encode_step(fr.step_id, a))
                except (EOFError, TimeoutError, OSError) as exc:
                    raise et._ChildAbortedError(f"1step child {e['pid']} send error: {exc}") from exc
                e["steps"] += 1

            nxt_batch: list[dict[str, Any]] = []
            for e in batch:
                try:
                    raw = et._recv_msg(e["sock"])
                except (EOFError, TimeoutError, OSError) as exc:
                    raise et._ChildAbortedError(f"1step child {e['pid']} recv error: {exc}") from exc
                fr = parse_frame(raw)
                if fr.is_terminal:
                    e["sock"].close()
                    won = 1.0 if fr.result == Result.WIN else 0.0
                    out[e["cand_row"]] = {"pwin": won, "value": won, "eval_kind": "TERMINAL", "steps": e["steps"]}
                    continue
                if not fr.is_obs:
                    e["sock"].close()
                    raise et._ChildAbortedError(f"1step child {e['pid']} non-obs: {fr.msg_type}")

                fr_kind = Kind(int(fr.gvals[G.KIND]))
                in_combat = int(fr.gvals[G.IN_COMBAT]) != 0
                # Advance through immediate sub-prompts (e.g. REST->SMITH->DECK_UPGRADE->CONFIRM, or single-PROCEED REST)
                need_more = False
                if (not in_combat) and e["steps"] < 6:
                    if fr_kind in (Kind.CARD_SELECT, Kind.CONFIRM):
                        need_more = True
                    elif (
                        parent_kind == Kind.REST
                        and fr_kind == Kind.REST
                        and fr.n_actions == 1
                        and int(fr.actions[0, ActionCol.VERB]) == int(Verb.PROCEED)
                    ):
                        need_more = True
                if need_more:
                    e["frame"] = fr
                    nxt_batch.append(e)
                else:
                    e["sock"].close()
                    eval_items.append((e, fr, e["player"]))
            batch = nxt_batch
    finally:
        for e in batch:
            e["sock"].close()

    if eval_items:
        heads = et.eval_heads_batch(ctx, [(fr, pl) for _, fr, pl in eval_items])
        for (e, fr, _), vh in zip(eval_items, heads):
            out[e["cand_row"]] = {
                "pwin": float(vh["pwin"]),
                "value": float(vh["value"]),
                "eval_kind": Kind(int(fr.gvals[G.KIND])).name,
                "steps": e["steps"],
            }
    return out


def choose_1step_action(
    evals: dict[int, dict[str, Any]], greedy: int, *, score_key: str = "pwin", margin: float = 0.005
) -> tuple[int, dict[str, Any]]:
    """Select best candidate by score_key if beating greedy by >= margin."""
    g_pwin = evals[greedy]["pwin"]
    g_val = evals[greedy]["value"]
    best_pwin_row = max(evals, key=lambda r: (evals[r]["pwin"], r == greedy))
    best_val_row = max(evals, key=lambda r: (evals[r]["value"], r == greedy))
    best_row = best_pwin_row if score_key == "pwin" else best_val_row
    gain = evals[best_row][score_key] - evals[greedy][score_key]
    chosen = best_row if (best_row != greedy and gain >= margin) else greedy
    meta = {
        "best_pwin_row": best_pwin_row,
        "best_val_row": best_val_row,
        "greedy_pwin": round(g_pwin, 5),
        "best_pwin": round(evals[best_pwin_row]["pwin"], 5),
        "dpwin": round(evals[best_pwin_row]["pwin"] - g_pwin, 5),
        "greedy_val": round(g_val, 5),
        "best_val": round(evals[best_val_row]["value"], 5),
        "dval": round(evals[best_val_row]["value"] - g_val, 5),
        "chosen": chosen,
        "eval_kinds": sorted({v["eval_kind"] for v in evals.values()}),
    }
    return chosen, meta


def play_on_suffix_1step(
    ctx: et.TeacherCtx,
    host: Any,
    frame: Frame,
    player: et.Player,
    worlds: SeedStream,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
    probes: list[dict[str, Any]],
    stats: Counter,
    *,
    score_key: str,
    margin: float,
    shop_override_cap: int = 3,
) -> dict[str, Any]:
    steps = 0
    boss_room_id = ctx.room_names.index("Boss")
    boss_hp: list[float] = []
    seen_boss_keys: set[tuple[int, int]] = set()
    shop_overrides: Counter = Counter()
    last_floor = 0
    last_bosses = 0
    while frame.is_obs:
        g = frame.gvals
        last_floor = int(g[G.TOTAL_FLOOR])
        last_bosses = int(g[G.BOSSES_WON])
        if int(g[G.IN_COMBAT]) and int(g[G.ROOM_TYPE]) == boss_room_id:
            bk = (int(g[G.ACT_INDEX]), last_bosses)
            if bk not in seen_boss_keys:
                seen_boss_keys.add(bk)
                hp, mhp = et._seat0_hp_max(frame)
                if mhp > 0:
                    boss_hp.append(round(hp / mhp, 4))
        eligible = is_macro_1step_eligible(frame)
        pre = player.fork() if eligible else None
        actions, logits, samples = et.decide(ctx, [(frame, player)])
        greedy = chosen = actions[0]
        if pre is not None:
            kname = Kind(int(g[G.KIND])).name
            if not (kname == "SHOP" and shop_overrides[last_floor] >= shop_override_cap):
                cands, greedy_gp = select_1step_candidates(
                    ctx, frame, logits[0], set(player.cycle.active_bans), greedy
                )
                if len(cands) >= 2:
                    try:
                        evals = eval_1step_candidates(ctx, host, frame, pre, cands, worlds, listener, sock_path, tag_box)
                    except et._ChildAbortedError:
                        stats["child_aborts"] += 1
                        evals = None
                    if evals is None:
                        stats["fork_refused"] += 1
                    else:
                        chosen, meta = choose_1step_action(evals, greedy, score_key=score_key, margin=margin)
                        stats["probes"] += 1
                        if chosen != greedy:
                            stats["overrides"] += 1
                            if kname == "SHOP":
                                shop_overrides[last_floor] += 1
                        probes.append({
                            "act": int(g[G.ACT_INDEX]),
                            "floor": last_floor,
                            "kind": kname,
                            "n_cands": len(cands),
                            "greedy": greedy,
                            "greedy_gp": round(greedy_gp, 4),
                            **meta,
                        })
        player.record(frame, samples[0], chosen)
        frame = host.step(chosen)
        steps += 1
        if steps >= et.MAX_DECISIONS:
            raise ValueError("on_suffix MAX_DECISIONS")
    if not frame.is_terminal or frame.result not in (Result.WIN, Result.LOSS):
        raise ValueError(f"Incomplete on_suffix terminal: {frame.result}")
    return {
        "win": bool(frame.result == Result.WIN),
        "steps": steps,
        "floor": last_floor,
        "bosses_won": last_bosses + (1 if frame.result == Result.WIN else 0),
        "boss_hp": boss_hp,
    }


def play_pair_1step(
    ctx: et.TeacherCtx,
    hosts: list[Any],
    case: dict[str, Any],
    worlds: SeedStream,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
    *,
    score_key: str,
    margin: float,
) -> dict[str, Any]:
    seed = case["seed"]
    job = EpisodeJob(parse_lineup("FOOL", ctx.tok.vocab), "FOOL", 10, seed, seed)
    cmd = job.reset_cmd(ctx.flags, et.MAX_DECISIONS)
    f, g = [h.reset_with(cmd) for h in hosts]
    player = et.Player(ctx)
    probes: list[dict[str, Any]] = []
    stats: Counter = Counter()
    shared_boss_hp: list[float] = []
    seen_boss_keys: set[tuple[int, int]] = set()
    boss_room_id = ctx.room_names.index("Boss")
    steps = 0
    started = time.monotonic()
    last_floor = 0
    last_bosses = 0

    while f.is_obs:
        if not g.is_obs or not same_obs(f.payload, g.payload):
            # Rare host-level non-determinism on shared prefix: finish both arms independently and flag for audit
            alt_player = player.fork()
            off_res = play_suffix_tracked(ctx, hosts[0], f, player)
            on_res = (
                play_on_suffix_1step(
                    ctx, hosts[1], g, alt_player, worlds, listener, sock_path, tag_box,
                    probes, stats, score_key=score_key, margin=margin,
                )
                if g.is_obs
                else {"win": bool(g.result == Result.WIN), "steps": 0, "floor": last_floor, "bosses_won": last_bosses, "boss_hp": []}
            )
            return {
                "seed": seed,
                "dev1000_win": case.get("dev1000_win"),
                "off": off_res["win"],
                "on": on_res["win"],
                "off_floor": off_res["floor"],
                "on_floor": on_res["floor"],
                "off_bosses": off_res["bosses_won"],
                "on_bosses": on_res["bosses_won"],
                "off_boss_hp": shared_boss_hp + off_res["boss_hp"],
                "on_boss_hp": shared_boss_hp + on_res["boss_hp"],
                "shared_steps": steps,
                "prefix_diverged_step": steps,
                "probes_count": int(stats["probes"]),
                "overrides_count": int(stats["overrides"]),
                "fork_refused": int(stats["fork_refused"]),
                "child_aborts": int(stats["child_aborts"]),
                "probes": probes,
                "seconds": round(time.monotonic() - started, 2),
            }
        gv = f.gvals
        last_floor = int(gv[G.TOTAL_FLOOR])
        last_bosses = int(gv[G.BOSSES_WON])
        if int(gv[G.IN_COMBAT]) and int(gv[G.ROOM_TYPE]) == boss_room_id:
            bk = (int(gv[G.ACT_INDEX]), last_bosses)
            if bk not in seen_boss_keys:
                seen_boss_keys.add(bk)
                hp, mhp = et._seat0_hp_max(f)
                if mhp > 0:
                    shared_boss_hp.append(round(hp / mhp, 4))
        eligible = is_macro_1step_eligible(f)
        pre = player.fork() if eligible else None
        actions, logits, samples = et.decide(ctx, [(f, player)])
        greedy = chosen = actions[0]
        if pre is not None:
            kname = Kind(int(gv[G.KIND])).name
            cands, greedy_gp = select_1step_candidates(
                ctx, f, logits[0], set(player.cycle.active_bans), greedy
            )
            if len(cands) >= 2:
                try:
                    evals = eval_1step_candidates(ctx, hosts[1], g, pre, cands, worlds, listener, sock_path, tag_box)
                except et._ChildAbortedError:
                    stats["child_aborts"] += 1
                    evals = None
                if evals is None:
                    stats["fork_refused"] += 1
                else:
                    chosen, meta = choose_1step_action(evals, greedy, score_key=score_key, margin=margin)
                    stats["probes"] += 1
                    if chosen != greedy:
                        stats["overrides"] += 1
                    probes.append({
                        "act": int(gv[G.ACT_INDEX]),
                        "floor": last_floor,
                        "kind": kname,
                        "n_cands": len(cands),
                        "greedy": greedy,
                        "greedy_gp": round(greedy_gp, 4),
                        **meta,
                    })
        player.record(f, samples[0], greedy)
        steps += 1
        if chosen != greedy:
            alt_player = pre.fork()
            r_acts, _, r_samps = et.decide(ctx, [(g, alt_player)])
            assert r_acts[0] == greedy
            alt_player.record(g, r_samps[0], chosen)
            off_res = play_suffix_tracked(ctx, hosts[0], hosts[0].step(greedy), player)
            on_res = play_on_suffix_1step(
                ctx, hosts[1], hosts[1].step(chosen), alt_player, worlds, listener, sock_path, tag_box,
                probes, stats, score_key=score_key, margin=margin,
            )
            off_boss_hp = shared_boss_hp + off_res["boss_hp"]
            on_boss_hp = shared_boss_hp + on_res["boss_hp"]
            return {
                "seed": seed,
                "dev1000_win": case.get("dev1000_win"),
                "off": off_res["win"],
                "on": on_res["win"],
                "off_floor": off_res["floor"],
                "on_floor": on_res["floor"],
                "off_bosses": off_res["bosses_won"],
                "on_bosses": on_res["bosses_won"],
                "off_boss_hp": off_boss_hp,
                "on_boss_hp": on_boss_hp,
                "shared_steps": steps,
                "probes_count": int(stats["probes"]),
                "overrides_count": int(stats["overrides"]),
                "fork_refused": int(stats["fork_refused"]),
                "child_aborts": int(stats["child_aborts"]),
                "probes": probes,
                "seconds": round(time.monotonic() - started, 2),
            }
        f = hosts[0].step(greedy)
        g = hosts[1].step(greedy)
        if steps >= et.MAX_DECISIONS:
            raise ValueError("Root decision cap")

    assert f.is_terminal and g.is_terminal and f.result == g.result and f.result in (Result.WIN, Result.LOSS)
    won = bool(f.result == Result.WIN)
    return {
        "seed": seed,
        "dev1000_win": case.get("dev1000_win"),
        "off": won,
        "on": won,
        "off_floor": last_floor,
        "on_floor": last_floor,
        "off_bosses": last_bosses + int(won),
        "on_bosses": last_bosses + int(won),
        "off_boss_hp": shared_boss_hp,
        "on_boss_hp": shared_boss_hp,
        "shared_steps": steps,
        "probes_count": int(stats["probes"]),
        "overrides_count": int(stats["overrides"]),
        "fork_refused": int(stats["fork_refused"]),
        "child_aborts": int(stats["child_aborts"]),
        "probes": probes,
        "seconds": round(time.monotonic() - started, 2),
    }


def summarize_macro_1step(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    off_w = sum(r["off"] for r in records)
    on_w = sum(r["on"] for r in records)
    rescued = sum(r["on"] and not r["off"] for r in records)
    hurt = sum(r["off"] and not r["on"] for r in records)
    disc = rescued + hurt
    p_mcnemar = 1.0 if disc == 0 else min(1.0, 2.0 * sum(comb(disc, i) for i in range(min(rescued, hurt) + 1)) / (2 ** disc))
    by_kind: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        for pr in r.get("probes", []):
            k = pr["kind"]
            by_kind[k]["probed"] += 1
            if pr["best_pwin_row"] != pr["greedy"]:
                by_kind[k]["pwin_disagrees"] += 1
            if pr["best_val_row"] != pr["greedy"]:
                by_kind[k]["val_disagrees"] += 1
            if pr["chosen"] != pr["greedy"]:
                by_kind[k]["overridden"] += 1
            if pr["dpwin"] >= 0.01:
                by_kind[k]["dpwin_ge_001"] += 1
            if pr["dpwin"] >= 0.02:
                by_kind[k]["dpwin_ge_002"] += 1
    return {
        "n": n,
        "off_wins": off_w,
        "on_wins": on_w,
        "lift_pp": round(100.0 * (on_w - off_w) / max(1, n), 2),
        "rescued": rescued,
        "hurt": hurt,
        "mcnemar_exact": round(p_mcnemar, 4),
        "rescued_seeds": [r["seed"] for r in records if r["on"] and not r["off"]],
        "hurt_seeds": [r["seed"] for r in records if r["off"] and not r["on"]],
        "mean_seconds": round(sum(r["seconds"] for r in records) / max(1, n), 2),
        "total_probes": sum(r["probes_count"] for r in records),
        "total_overrides": sum(r["overrides_count"] for r in records),
        "total_fork_refused": sum(r["fork_refused"] for r in records),
        "total_child_aborts": sum(r["child_aborts"] for r in records),
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
    }


def run_macro_1step_mode(args: argparse.Namespace) -> None:
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    all_cases = panel["cases"]
    cases = all_cases[args.shard :: args.shards]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "mode": "macro_1step",
        "score_key": args.score_key,
        "margin": args.margin,
        "panel_sha256": sha256(args.panel.read_bytes()).hexdigest(),
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "shard": args.shard,
        "shards": args.shards,
    }
    meta = out / "protocol.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("Existing output belongs to a different protocol")
    meta.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    torch.set_num_threads(1)
    ctx = make_context(
        et.real_host_spec(args.host_config), Path(args.checkpoint), out, require_search=True
    )
    tags = [0]
    hosts = []
    try:
        with tempfile.TemporaryDirectory(dir="/tmp") as scratch, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            sock = str(Path(scratch) / "m1.sock")
            listener.bind(sock)
            listener.listen(32)
            for name in ("off", "on"):
                hosts.append(et.make_search_host(ctx, out / "logs", name))
            for j, case in enumerate(cases):
                idx = args.shard + j * args.shards
                dest = out / f"pair-{idx:02}.json"
                if dest.exists():
                    assert json.loads(dest.read_text(encoding="utf-8"))["seed"] == case["seed"]
                    continue
                worlds = SeedStream(8471923 + idx * 2903)
                rec = play_pair_1step(
                    ctx, hosts, case, worlds, listener, sock, tags,
                    score_key=args.score_key, margin=args.margin,
                )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp.replace(dest)
                print(
                    f"m1 {idx:02}/{len(all_cases)} {case['seed']} off={int(rec['off'])} on={int(rec['on'])} "
                    f"probes={rec['probes_count']} ov={rec['overrides_count']} {rec['seconds']}s",
                    flush=True,
                )
    finally:
        for h in hosts:
            h.close()
        ctx.policy.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("late_oracle", "macro_1step", "summarize_1step"), required=True)
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", default="../checkpoints/FOOL-s44fr4-h15-v255133-ema.pt")
    ap.add_argument("--host-config", default="configs/hosts/colab_search.toml")
    ap.add_argument("--score-key", choices=("pwin", "value"), default="pwin")
    ap.add_argument("--margin", type=float, default=0.005)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args(argv)

    if args.mode == "late_oracle":
        assert args.panel is not None
        run_late_oracle_mode(args)
    elif args.mode == "macro_1step":
        assert args.panel is not None and 0 <= args.shard < args.shards
        run_macro_1step_mode(args)
    elif args.mode == "summarize_1step":
        files = sorted(args.out.rglob("pair-*.json"))
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        summary = summarize_macro_1step(recs)
        (args.out / "macro_1step_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("MACRO_1STEP_SUMMARY " + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
