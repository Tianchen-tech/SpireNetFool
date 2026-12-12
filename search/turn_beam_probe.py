"""Turn-level deterministic-prefix Beam Search ranking & verification probe for Fool A10 Act-3 Boss B.

Stage 1 scientific test:
1. Replay each seed along the unmodified greedy policy into Act-3 Boss B.
2. On every active-risk Boss-B turn (0.05 < pwin < 0.96), run root-fork (depth=1) turn-level
   Beam Search (width=4, branch=3, max_depth=8), stopping single-world expansion whenever an
   action reveals hidden info (draw/reshuffle/card-gen/Discover) so Beam never peeks at draws.
3. Score all finalists (including the pure Greedy baseline) on K=6 fresh shared worlds at the
   exact same phase: start of next turn (post-enemy resolution, COMBAT_ROUND > start_round)
   using mean pwin(s_next_turn), with exact lethal=1.0 and death=0.0.
4. Whenever Beam prefers a different sequence by >= verify_margin, verify 3 arms on M=16
   completely independent fresh worlds to Boss-B terminal win/loss:
     - greedy: unmodified greedy policy from turn start
     - first_step: force only Beam's action[0], then greedy
     - det_prefix: force Beam's entire deterministic prefix, then greedy

Other boss fights (--target act1_boss / act2_boss / boss_a, added 2026-12-08): same search and scoring, but a
fight won inside the beam's turn is ranked by the value of the post-fight state (not as a win), and verification
forks GAME-mode children (--verify-horizon game) that play the rest of the run greedily to its terminal win/loss,
because winning a non-final fight does not decide the run. --target boss_b with the default options is unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
import tempfile
import time
from typing import Any

import numpy as np
import torch
from spire import exit_teacher as et
from spire.actor import BatchShape, EpisodeJob, TorchPolicy, parse_lineup
from spire.gym import (
    FIGHT_ABORTED,
    FIGHT_WON,
    MSG_FIGHT_END,
    SeedStream,
    msg_type,
    parse_fight_end,
)
from spire.proto import Frame, encode_step, parse_frame
from spire.schema import ActionCol, CardSelectSub, G, Kind, Result, SeatCol, Table, Verb

# Target boss fights: (ACT_INDEX (0-based), BOSSES_WON when the fight starts). A10 act 3 has two bosses.
TARGETS: dict[str, tuple[int, int]] = {
    "act1_boss": (0, 0),
    "act2_boss": (1, 1),
    "boss_a": (2, 2),
    "boss_b": (2, 3),
}
# Offsets of the private world-seed streams per target (boss_b keeps the streams of the 2026-12-07 rank audit).
STREAM_SALT: dict[str, int] = {"boss_b": 0, "boss_a": 1_000_003, "act1_boss": 2_000_029, "act2_boss": 3_000_017}
ARMS = ("greedy", "first_step", "det_prefix")
# Stop reasons of beam leaves that end the fight inside the turn (ranked first among finalists)
FIGHT_ENDING = ("lethal", "fight_won")
DETERMINISTIC_STOPS = ("end_turn", "fight_won", "lethal")


def keep_captured_shapes(policy: TorchPolicy, need: BatchShape) -> BatchShape:
    key = (need.batch, need.tokens)
    shape = policy._caps.get(key)
    if shape is None or not shape.fits(need):
        shape = need if shape is None else BatchShape(*(max(a, b) for a, b in zip(shape.astuple(), need.astuple())))
        policy._caps[key] = shape
        policy._staging.setdefault(shape, [])
    return shape


def make_context(
    spec: Any, checkpoint: Path, out: Path, max_graphs: int = 1 << 20, use_graphs: bool = True
) -> et.TeacherCtx:
    if "--search" not in spec.command or "--allow-debug-options" in spec.command:
        raise ValueError("Expected public --search host without debug options")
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
        use_graphs=use_graphs, max_graphs=max_graphs, include_pwin=True,
    )
    # Never drop a superseded shape's graphs: port/fixups.patch does, and that crashes search with an illegal memory
    # access. All graphs share one memory pool (GraphRunner.pool), and LRU eviction (finite max_graphs) crashed the
    # same way on 2026-12-08, so keep max_graphs unbounded with graphs, or run eager (use_graphs=False).
    policy._grow_shape = keep_captured_shapes.__get__(policy)
    return et.TeacherCtx(
        tok, net, policy, et.GameLogger(tok.vocab, out, {}), spec, extra["actor_reset_flags"],
        et.load_rule(tok.vocab, ratings), tok.vocab.hash, extra["catalog_hash"], version,
        tuple(tok.vocab["enum:RoomType"].entries), torch.device("cuda"),
    )


def _pile_snapshot(frame: Frame) -> tuple[int, int, int, int, int, int]:
    """Return (hand, draw, discard, exhaust, cards_drawn_turn, n_potions)."""
    seats = frame.table(Table.SEATS)
    if seats is None or len(seats) == 0:
        return (0, 0, 0, 0, 0, 0)
    s0 = seats[0]
    pots = frame.table(Table.POTIONS)
    n_pots = 0 if pots is None else int(len(pots))
    return (
        int(s0[SeatCol.HAND_COUNT]),
        int(s0[SeatCol.DRAW_COUNT]),
        int(s0[SeatCol.DISCARD_COUNT]),
        int(s0[SeatCol.EXHAUST_COUNT]),
        int(s0[SeatCol.CARDS_DRAWN_TURN]),
        n_pots,
    )


def is_stochastic_transition(prev_f: Frame, prev_verb: int, next_f: Frame) -> tuple[bool, str]:
    """Conservative detector for actions that reveal hidden draw/RNG info inside a turn."""
    if next_f.kind == Kind.CARD_SELECT and int(next_f.gvals[G.KIND_SUB]) == int(CardSelectSub.CHOOSE_A_CARD):
        return True, "choose_a_card"
    ph, pd, pdis, pex, pdr, ppot = _pile_snapshot(prev_f)
    nh, nd, ndis, nex, ndr, npot = _pile_snapshot(next_f)
    if ndr > pdr:
        return True, "card_drawn"
    if nd != pd:
        return True, "draw_pile_changed"
    if (nh + nd + ndis + nex) > (ph + pd + pdis + pex):
        return True, "card_generated"
    if npot > ppot:
        return True, "potion_generated"
    return False, ""


def _recv_child_reply(sock: socket.socket, pid: int, ascension: int) -> tuple[str, float | None, Frame | None]:
    """Parse one step reply from a PRACTICE_FLAGS fight child.

    Returns:
      ("WIN", 1.0, None)
      ("LOSS", 0.0, None)
      ("OBS", None, frame)
      ("POST_FIGHT_OBS", None, final_frame)
    """
    try:
        raw = et._recv_msg(sock)
    except (EOFError, TimeoutError, OSError) as exc:
        raise et._ChildAbortedError(f"combat child {pid} recv error: {exc}") from exc
    mt = msg_type(raw)
    if mt == MSG_FIGHT_END:
        fe = parse_fight_end(raw)
        try:
            final_fr = parse_frame(et._recv_msg(sock))
        except (EOFError, TimeoutError, OSError) as exc:
            raise et._ChildAbortedError(f"combat child {pid} post-fight recv error: {exc}") from exc
        if fe.outcome == FIGHT_ABORTED:
            raise et._ChildAbortedError(f"combat child {pid} returned FIGHT_ABORTED")
        if fe.outcome != FIGHT_WON:
            return "LOSS", 0.0, None
        if final_fr.is_terminal:
            if final_fr.result not in (Result.WIN, Result.LOSS):
                raise et._ChildAbortedError(f"combat child {pid} non-WL terminal: {final_fr.result}")
            won = bool(final_fr.result == Result.WIN)
            return ("WIN" if won else "LOSS"), (1.0 if won else 0.0), None
        if et._is_final_boss_win_obs(final_fr, ascension):
            return "WIN", 1.0, None
        if not final_fr.is_obs:
            raise et._ChildAbortedError(f"combat child {pid} non-obs post-fight: {final_fr.msg_type}")
        return "POST_FIGHT_OBS", None, final_fr

    fr = parse_frame(raw)
    if fr.is_terminal:
        if fr.result not in (Result.WIN, Result.LOSS):
            raise et._ChildAbortedError(f"combat child {pid} non-WL terminal: {fr.result}")
        won = bool(fr.result == Result.WIN)
        return ("WIN" if won else "LOSS"), (1.0 if won else 0.0), None
    if not fr.is_obs:
        raise et._ChildAbortedError(f"combat child {pid} non-obs msg={fr.msg_type}")
    return "OBS", None, fr


def _trace_greedy_turn(
    ctx: et.TeacherCtx,
    host: Any,
    root_frame: Frame,
    root_player: et.Player,
    w_exp: int,
    start_round: int,
    ascension: int,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
    max_depth: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Trace greedy's action sequence in start_round on seed w_exp: (full_seq, det_prefix)."""
    tag_box[0] += 1
    got = et.fork_fight_kids(host, root_frame, [w_exp], tag_box[0], listener, sock_path)
    sock, pid, first = got[0]
    fr = parse_frame(first)
    pl = root_player.fork()
    full_seq: list[int] = []
    det_seq: list[int] = []
    hit_stoch = False
    try:
        for _ in range(max_depth + 4):
            acts, _, samps = et.decide(ctx, [(fr, pl)])
            a = acts[0]
            verb = int(fr.actions[a, ActionCol.VERB]) if 0 <= a < fr.n_actions else 0
            pl.record(fr, samps[0], a)
            full_seq.append(a)
            if not hit_stoch:
                det_seq.append(a)
            try:
                sock.sendall(encode_step(fr.step_id, a))
            except (EOFError, TimeoutError, OSError) as exc:
                raise et._ChildAbortedError(f"greedy trace {pid} send error: {exc}") from exc
            status, _, nxt = _recv_child_reply(sock, pid, ascension)
            if status != "OBS" or nxt is None:
                break
            if int(nxt.gvals[G.IN_COMBAT]) == 0 or int(nxt.gvals[G.COMBAT_ROUND]) > start_round:
                break
            if not hit_stoch:
                stoch, _ = is_stochastic_transition(fr, verb, nxt)
                if stoch:
                    hit_stoch = True
            fr = nxt
    finally:
        sock.close()
    return tuple(full_seq), tuple(det_seq)


def _select_branch_actions(
    ctx: et.TeacherCtx, frame: Frame, scores: np.ndarray, bans: set[int], greedy: int, branch_k: int
) -> list[int]:
    """Top-branch_k canonical legal actions (excluding DISCARD_POTION), always starting with greedy."""
    reps, _, _, _, _ = et.legal_action_stats(ctx, frame, scores, bans, greedy)
    filtered = [r for r in reps if r["is_greedy"] or r["verb"] != int(Verb.DISCARD_POTION)]
    ordered = sorted(filtered, key=lambda r: (not r["is_greedy"], -r["group_prob"], -r["logit"], r["row"]))
    return [r["row"] for r in ordered[:branch_k]]


def _advance_player(pre_player: et.Player, frame: Frame, sample: Any, action: int) -> et.Player:
    """Return a clean (post-record, forkable) Player after observing frame and recording action."""
    pl = pre_player.fork()
    if pl.history is not None:
        pl.history.observe(frame)
    pl.cycle.observe(frame, sample)
    pl.record(frame, sample, action)
    return pl


def beam_expand_turn(
    ctx: et.TeacherCtx,
    host: Any,
    root_frame: Frame,
    root_pre_player: et.Player,
    root_bans: set[int],
    root_logits: np.ndarray,
    root_sample: Any,
    root_greedy: int,
    root_head: dict[str, float],
    greedy_full: tuple[int, ...],
    greedy_det_prefix: tuple[int, ...],
    w_exp: int,
    start_round: int,
    ascension: int,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
    *,
    width: int = 4,
    branch_k: int = 3,
    max_depth: int = 8,
    max_finalists: int = 6,
) -> list[dict[str, Any]]:
    """Root-fork (depth=1) deterministic-prefix beam search within one combat turn."""
    root_node = {
        "seq": (),
        "frame": root_frame,
        "pre_player": root_pre_player.fork(),
        "bans": set(root_bans),
        "sample": root_sample,
        "logits": root_logits,
        "greedy": root_greedy,
        "pwin": float(root_head["pwin"]),
        "value": float(root_head["value"]),
    }
    frontier: list[dict[str, Any]] = [root_node]
    completed: dict[tuple[int, ...], dict[str, Any]] = {}
    seen_seqs: set[tuple[int, ...]] = {()}

    for depth in range(max_depth):
        if not frontier:
            break
        expansions: list[tuple[dict[str, Any], int, tuple[int, ...]]] = []
        for node in frontier:
            cands = _select_branch_actions(ctx, node["frame"], node["logits"], node["bans"], node["greedy"], branch_k)
            for a in cands:
                seq = node["seq"] + (a,)
                if seq not in seen_seqs:
                    seen_seqs.add(seq)
                    expansions.append((node, a, seq))
        if not expansions:
            break

        next_candidates: list[dict[str, Any]] = []
        # Process expansions in chunks of <= CHUNK_FORK via root fork (depth=1!)
        for lo in range(0, len(expansions), et.CHUNK_FORK):
            chunk = expansions[lo : lo + et.CHUNK_FORK]
            tag_box[0] += 1
            got = et.fork_fight_kids(host, root_frame, [w_exp] * len(chunk), tag_box[0], listener, sock_path)
            try:
                for (parent_node, new_act, seq), (sock, pid, first) in zip(chunk, got):
                    try:
                        fr = parse_frame(first)
                        # Fast C# replay of seq (zero GPU calls!)
                        prev_fr = fr
                        prev_verb = 0
                        status = "OBS"
                        for a in seq:
                            prev_fr = fr
                            prev_verb = int(fr.actions[a, ActionCol.VERB]) if 0 <= a < fr.n_actions else 0
                            sock.sendall(encode_step(fr.step_id, a))
                            status, _, nxt = _recv_child_reply(sock, pid, ascension)
                            if status != "OBS" or nxt is None:
                                fr = nxt
                                break
                            fr = nxt
                    except (EOFError, TimeoutError, OSError) as exc:
                        raise et._ChildAbortedError(f"beam expand {pid} io error: {exc}") from exc
                    finally:
                        sock.close()

                    if status == "WIN":
                        completed[seq] = {"seq": seq, "stop_reason": "lethal", "exp_pwin": 1.0, "exp_val": 1.0}
                        continue
                    if status == "LOSS":
                        completed[seq] = {"seq": seq, "stop_reason": "death", "exp_pwin": 0.0, "exp_val": 0.0}
                        continue
                    if status == "POST_FIGHT_OBS" and fr is not None:
                        # A non-final fight won inside this turn: rank it by the value of the post-fight state.
                        completed[seq] = {
                            "seq": seq, "stop_reason": "fight_won", "eval_frame": fr,
                            "eval_player": _advance_player(
                                parent_node["pre_player"], parent_node["frame"], parent_node["sample"], new_act
                            ),
                        }
                        continue
                    if status != "OBS" or fr is None:
                        completed[seq] = {"seq": seq, "stop_reason": status.lower(), "exp_pwin": 0.5, "exp_val": 0.5}
                        continue

                    child_pre = _advance_player(parent_node["pre_player"], parent_node["frame"], parent_node["sample"], new_act)

                    # Check turn boundary or stochastic reveal
                    if int(fr.gvals[G.IN_COMBAT]) == 0 or int(fr.gvals[G.COMBAT_ROUND]) > start_round:
                        completed[seq] = {
                            "seq": seq, "stop_reason": "end_turn",
                            "eval_frame": fr, "eval_player": child_pre,
                        }
                        continue
                    stoch, sreason = is_stochastic_transition(prev_fr, prev_verb, fr)
                    if stoch:
                        completed[seq] = {
                            "seq": seq, "stop_reason": f"stoch:{sreason}",
                            "eval_frame": fr, "eval_player": child_pre,
                        }
                        continue
                    if depth + 1 >= max_depth:
                        completed[seq] = {
                            "seq": seq, "stop_reason": "max_depth",
                            "eval_frame": fr, "eval_player": child_pre,
                        }
                        continue
                    next_candidates.append({"seq": seq, "frame": fr, "pre_player": child_pre})
            finally:
                for sock, _, _ in got:
                    sock.close()

        if not next_candidates:
            frontier = []
            break

        # One batched forward pass using scratch forks so pre_player stays forkable!
        scratch_players = [c["pre_player"].fork() for c in next_candidates]
        acts, logits_list, samps, heads = et.decide_with_heads(
            ctx, [(c["frame"], sp) for c, sp in zip(next_candidates, scratch_players)]
        )
        for c, sp_pl, a, lg, sp, hd in zip(next_candidates, scratch_players, acts, logits_list, samps, heads):
            c["greedy"] = a
            c["logits"] = lg
            c["sample"] = sp
            c["bans"] = set(sp_pl.cycle.active_bans)
            c["pwin"] = float(hd["pwin"])
            c["value"] = float(hd["value"])

        # Prune to top-width by pwin, always preserving any exact prefix of greedy_det_prefix!
        next_candidates.sort(key=lambda c: (-c["pwin"], c["seq"]))
        kept = next_candidates[:width]
        kept_seqs = {c["seq"] for c in kept}
        for c in next_candidates[width:]:
            if greedy_det_prefix[: len(c["seq"])] == c["seq"] and c["seq"] not in kept_seqs:
                if len(kept) >= width:
                    kept[-1] = c
                else:
                    kept.append(c)
                break
        frontier = kept

    # Score completed items that still need expansion-world ranking (to pick top finalists for K-world scoring)
    need_exp_eval = [item for item in completed.values() if "exp_pwin" not in item and "eval_frame" in item]
    if need_exp_eval:
        heads = et.eval_heads_batch(ctx, [(it["eval_frame"], it["eval_player"]) for it in need_exp_eval])
        for it, hd in zip(need_exp_eval, heads):
            it["exp_pwin"] = float(hd["pwin"])
            it["exp_val"] = float(hd["value"])

    # Assemble finalists: always GREEDY () + top distinct non-greedy candidates (lethal prioritized!)
    finalists: list[dict[str, Any]] = [{"seq": (), "is_greedy": True, "stop_reason": "greedy_baseline", "exp_pwin": root_head["pwin"]}]
    non_greedy = [
        {
            "seq": it["seq"],
            "is_greedy": False,
            "stop_reason": it["stop_reason"],
            "exp_pwin": float(it.get("exp_pwin", 0.0)),
        }
        for it in completed.values()
        if it["seq"] and greedy_full[: len(it["seq"])] != it["seq"] and it["seq"] != greedy_det_prefix
    ]
    non_greedy.sort(key=lambda x: (x["stop_reason"] not in FIGHT_ENDING, -x["exp_pwin"], len(x["seq"]), x["seq"]))
    for it in non_greedy:
        if len(finalists) >= max_finalists:
            break
        finalists.append(it)
    return finalists


def score_finalists_next_turn(
    ctx: et.TeacherCtx,
    host: Any,
    root_frame: Frame,
    root_player_pre: et.Player,
    finalists: list[dict[str, Any]],
    scoring_seeds: list[int],
    start_round: int,
    ascension: int,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
    max_turn_steps: int | None = None,
    *,
    leaf_turns: int = 1,
) -> list[dict[str, Any]]:
    """Score each prefix followed by greedy play on shared worlds at the same round boundary."""
    if leaf_turns < 1:
        raise ValueError("leaf_turns must be positive")
    end_round = start_round + leaf_turns
    if max_turn_steps is None:
        max_turn_steps = 24 * leaf_turns
    k_worlds = len(scoring_seeds)
    jobs = [(ci, wi) for ci in range(len(finalists)) for wi in range(k_worlds)]
    per_cand: dict[int, list[dict[str, Any]]] = {ci: [] for ci in range(len(finalists))}

    for lo in range(0, len(jobs), et.CHUNK_FORK):
        chunk = jobs[lo : lo + et.CHUNK_FORK]
        tag_box[0] += 1
        got = et.fork_fight_kids(host, root_frame, [scoring_seeds[wi] for _, wi in chunk], tag_box[0], listener, sock_path)
        batch: list[dict[str, Any]] = []
        for (ci, wi), (sock, pid, first) in zip(chunk, got):
            batch.append({
                "sock": sock,
                "pid": pid,
                "frame": parse_frame(first),
                "player": root_player_pre.fork(),
                "ci": ci,
                "wi": wi,
                "seq": finalists[ci]["seq"],
                "step": 0,
            })

        need_heads: list[tuple[dict[str, Any], Frame, et.Player]] = []
        try:
            while batch:
                acts, logits_list, samples = et.decide(ctx, [(e["frame"], e["player"]) for e in batch])
                for i, e in enumerate(batch):
                    fr = e["frame"]
                    bans = e["player"].cycle.active_bans
                    a = acts[i]
                    # A prefix belongs to its original turn even if this world advances early.
                    if e["step"] < len(e["seq"]) and int(fr.gvals[G.COMBAT_ROUND]) == start_round:
                        forced = e["seq"][e["step"]]
                        if 0 <= forced < fr.n_actions and forced not in bans and np.isfinite(logits_list[i][forced]):
                            a = forced
                    e["player"].record(fr, samples[i], a)
                    try:
                        e["sock"].sendall(encode_step(fr.step_id, a))
                    except (EOFError, TimeoutError, OSError) as exc:
                        raise et._ChildAbortedError(f"leaf score {e['pid']} send error: {exc}") from exc
                    e["step"] += 1

                nxt_batch: list[dict[str, Any]] = []
                for e in batch:
                    status, term_score, fr = _recv_child_reply(e["sock"], e["pid"], ascension)
                    if status in ("WIN", "LOSS"):
                        e["sock"].close()
                        per_cand[e["ci"]].append({
                            "wi": e["wi"], "status": status,
                            "pwin": float(term_score), "value": float(term_score),
                            "hp_frac": 1.0 if status == "WIN" else 0.0,
                        })
                    elif status == "POST_FIGHT_OBS" and fr is not None:
                        e["sock"].close()
                        need_heads.append((e, fr, e["player"]))
                    elif status == "OBS" and fr is not None:
                        if (
                            int(fr.gvals[G.IN_COMBAT]) == 0
                            or int(fr.gvals[G.COMBAT_ROUND]) >= end_round
                            or e["step"] >= max_turn_steps
                        ):
                            e["sock"].close()
                            e["leaf_status"] = "NEXT_TURN" if int(fr.gvals[G.COMBAT_ROUND]) >= end_round else "CAP"
                            need_heads.append((e, fr, e["player"]))
                        else:
                            e["frame"] = fr
                            nxt_batch.append(e)
                    else:
                        e["sock"].close()
                        raise et._ChildAbortedError(f"leaf score {e['pid']} unexpected status={status}")
                batch = nxt_batch
        finally:
            for e in batch:
                e["sock"].close()

        if need_heads:
            heads = et.eval_heads_batch(ctx, [(fr, pl) for _, fr, pl in need_heads])
            for (e, fr, _), hd in zip(need_heads, heads):
                hp, mhp = et._seat0_hp_max(fr)
                per_cand[e["ci"]].append({
                    "wi": e["wi"],
                    "status": e.get("leaf_status", "POST_FIGHT_OBS"),
                    "pwin": float(hd["pwin"]),
                    "value": float(hd["value"]),
                    "hp_frac": (hp / mhp) if mhp > 0 else 0.0,
                })

    scored: list[dict[str, Any]] = []
    for ci, cand in enumerate(finalists):
        items = sorted(per_cand[ci], key=lambda x: x["wi"])
        assert len(items) == k_worlds
        pwins = [x["pwin"] for x in items]
        vals = [x["value"] for x in items]
        hps = [x["hp_frac"] for x in items]
        scored.append({
            **cand,
            "mean_pwin": float(np.mean(pwins)),
            "mean_value": float(np.mean(vals)),
            "mean_hp_frac": float(np.mean(hps)),
            "pwins": [round(x, 4) for x in pwins],
            "leaf_statuses": dict(Counter(x["status"] for x in items)),
        })
    return scored


def paired_diff_stats(beam_pwins: Sequence[float], greedy_pwins: Sequence[float]) -> dict[str, Any]:
    diffs = [float(b) - float(g) for b, g in zip(beam_pwins, greedy_pwins)]
    mean, se, t = _mean_se_t(diffs)
    if se <= 1e-12:
        t = 99.0 if mean > 1e-9 else -99.0 if mean < -1e-9 else 0.0
    pos, tie, neg = _btw(diffs)
    return dict(mean=mean, se=se, t=max(-99.0, min(99.0, t)), pos=pos, tie=tie, neg=neg, n=len(diffs))


def confirm_best_vs_greedy(
    ctx, host, root_frame, root_player_pre, greedy_cand, best_cand, confirm_seeds, start_round,
    ascension, listener, sock_path, tag_box, *, leaf_turns: int = 1,
) -> dict[str, Any]:
    start = time.monotonic()
    greedy, best = score_finalists_next_turn(
        ctx, host, root_frame, root_player_pre, [greedy_cand, best_cand], confirm_seeds, start_round,
        ascension, listener, sock_path, tag_box, leaf_turns=leaf_turns,
    )
    st = paired_diff_stats(best["pwins"], greedy["pwins"])
    return {
        "k": len(confirm_seeds), "leaf_turns": leaf_turns,
        "greedy_pwin": round(greedy["mean_pwin"], 5), "beam_pwin": round(best["mean_pwin"], 5),
        "dpwin": round(st["mean"], 5), "dval": round(best["mean_value"] - greedy["mean_value"], 5),
        "se": round(st["se"], 5), "t": round(st["t"], 3), "pos_tie_neg": [st["pos"], st["tie"], st["neg"]],
        "greedy_leaf_statuses": greedy["leaf_statuses"], "beam_leaf_statuses": best["leaf_statuses"],
        "confirm_s": round(time.monotonic() - start, 3),
    }


def verify_sequences_terminal(
    ctx: et.TeacherCtx,
    host: Any,
    root_frame: Frame,
    root_player_pre: et.Player,
    arm_seqs: dict[str, tuple[int, ...]],
    verify_seeds: list[int],
    ascension: int,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
    max_child_steps: int = 240,
) -> dict[str, list[float]]:
    """Run each named action-prefix arm on the EXACT SAME M independent seeds to Boss-B terminal win/loss."""
    # Deduplicate identical sequences so we never waste rollouts
    unique_seqs: list[tuple[int, ...]] = list(dict.fromkeys(arm_seqs.values()))
    m_worlds = len(verify_seeds)
    jobs = [(si, wi) for si in range(len(unique_seqs)) for wi in range(m_worlds)]
    per_seq: dict[int, list[tuple[int, float]]] = {si: [] for si in range(len(unique_seqs))}

    for lo in range(0, len(jobs), et.CHUNK_FORK):
        chunk = jobs[lo : lo + et.CHUNK_FORK]
        tag_box[0] += 1
        got = et.fork_fight_kids(host, root_frame, [verify_seeds[wi] for _, wi in chunk], tag_box[0], listener, sock_path)
        batch: list[dict[str, Any]] = []
        for (si, wi), (sock, pid, first) in zip(chunk, got):
            batch.append({
                "sock": sock,
                "pid": pid,
                "frame": parse_frame(first),
                "player": root_player_pre.fork(),
                "si": si,
                "wi": wi,
                "seq": unique_seqs[si],
                "step": 0,
            })

        try:
            while batch:
                acts, logits_list, samples = et.decide(ctx, [(e["frame"], e["player"]) for e in batch])
                for i, e in enumerate(batch):
                    fr = e["frame"]
                    bans = e["player"].cycle.active_bans
                    a = acts[i]
                    if e["step"] < len(e["seq"]):
                        forced = e["seq"][e["step"]]
                        if 0 <= forced < fr.n_actions and forced not in bans and np.isfinite(logits_list[i][forced]):
                            a = forced
                    e["player"].record(fr, samples[i], a)
                    try:
                        e["sock"].sendall(encode_step(fr.step_id, a))
                    except (EOFError, TimeoutError, OSError) as exc:
                        raise et._ChildAbortedError(f"verify {e['pid']} send error: {exc}") from exc
                    e["step"] += 1

                nxt_batch: list[dict[str, Any]] = []
                for e in batch:
                    status, term_score, fr = _recv_child_reply(e["sock"], e["pid"], ascension)
                    if status in ("WIN", "LOSS"):
                        e["sock"].close()
                        per_seq[e["si"]].append((e["wi"], float(term_score)))
                    elif status == "OBS" and fr is not None:
                        if e["step"] >= max_child_steps:
                            e["sock"].close()
                            raise et._ChildAbortedError(f"verify {e['pid']} exceeded max_child_steps={max_child_steps}")
                        e["frame"] = fr
                        nxt_batch.append(e)
                    else:
                        e["sock"].close()
                        raise et._ChildAbortedError(f"verify {e['pid']} unexpected non-terminal status={status}")
                batch = nxt_batch
        finally:
            for e in batch:
                e["sock"].close()

    by_seq = {
        unique_seqs[si]: [score for _, score in sorted(per_seq[si], key=lambda x: x[0])]
        for si in range(len(unique_seqs))
    }
    return {name: list(by_seq[seq]) for name, seq in arm_seqs.items()}


def _recv_game_frame(sock: socket.socket, pid: int) -> Frame:
    """Next frame of a GAME-mode child (skips a FIGHT_END notice, should the host send one)."""
    try:
        raw = et._recv_msg(sock)
        if msg_type(raw) == MSG_FIGHT_END:
            if parse_fight_end(raw).outcome == FIGHT_ABORTED:
                raise et._ChildAbortedError(f"game child {pid} returned FIGHT_ABORTED")
            raw = et._recv_msg(sock)
    except (EOFError, TimeoutError, OSError) as exc:
        raise et._ChildAbortedError(f"game child {pid} recv error: {exc}") from exc
    return parse_frame(raw)


def verify_sequences_game(
    ctx: et.TeacherCtx,
    host: Any,
    root_frame: Frame,
    root_player_pre: et.Player,
    arm_seqs: dict[str, tuple[int, ...]],
    verify_seeds: list[int],
    ascension: int,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
    max_child_steps: int = 3000,
    chunk: int = et.CHUNK_FORK,
) -> tuple[dict[str, list[float]], dict[str, list[tuple[int, float]]]]:
    """Like verify_sequences_terminal, but GAME-mode children play the rest of the run to its terminal win/loss.

    Returns (run outcomes per arm, per-arm (won the root's fight, HP fraction right after it) per world).
    """
    start_combats = int(root_frame.gvals[G.COMBATS_WON])
    unique_seqs: list[tuple[int, ...]] = list(dict.fromkeys(arm_seqs.values()))
    m_worlds = len(verify_seeds)
    jobs = [(si, wi) for si in range(len(unique_seqs)) for wi in range(m_worlds)]
    per_seq: dict[int, list[tuple[int, float, int, float]]] = {si: [] for si in range(len(unique_seqs))}

    for lo in range(0, len(jobs), chunk):
        part = jobs[lo : lo + chunk]
        tag_box[0] += 1
        got = et.fork_macro_kids(host, root_frame, [verify_seeds[wi] for _, wi in part], tag_box[0], listener, sock_path)
        if got is None:
            raise et._ChildAbortedError("host refused the GAME-mode fork (ERROR 4) at this combat decision")
        batch: list[dict[str, Any]] = []
        for (si, wi), (sock, pid, first) in zip(part, got):
            batch.append({
                "sock": sock,
                "pid": pid,
                "frame": parse_frame(first),
                "player": root_player_pre.fork(),
                "si": si,
                "wi": wi,
                "seq": unique_seqs[si],
                "step": 0,
                "fight": None,  # (won the root's fight, HP fraction right after it), once it is over
            })

        try:
            while batch:
                acts, logits_list, samples = et.decide(ctx, [(e["frame"], e["player"]) for e in batch])
                for i, e in enumerate(batch):
                    fr = e["frame"]
                    bans = e["player"].cycle.active_bans
                    a = acts[i]
                    if e["step"] < len(e["seq"]):
                        forced = e["seq"][e["step"]]
                        if 0 <= forced < fr.n_actions and forced not in bans and np.isfinite(logits_list[i][forced]):
                            a = forced
                    e["player"].record(fr, samples[i], a)
                    try:
                        e["sock"].sendall(encode_step(fr.step_id, a))
                    except (EOFError, TimeoutError, OSError) as exc:
                        raise et._ChildAbortedError(f"game verify {e['pid']} send error: {exc}") from exc
                    e["step"] += 1

                nxt_batch: list[dict[str, Any]] = []
                for e in batch:
                    fr = _recv_game_frame(e["sock"], e["pid"])
                    if fr.is_terminal:
                        e["sock"].close()
                        if fr.result not in (Result.WIN, Result.LOSS):
                            raise et._ChildAbortedError(f"game verify {e['pid']} non-WL terminal: {fr.result}")
                        won = 1.0 if fr.result == Result.WIN else 0.0
                        fw, fhp = e["fight"] if e["fight"] is not None else (int(won), 0.0)
                        per_seq[e["si"]].append((e["wi"], won, fw, fhp))
                    elif et._is_final_boss_win_obs(fr, ascension):
                        e["sock"].close()
                        fw, fhp = e["fight"] if e["fight"] is not None else (1, 0.0)
                        per_seq[e["si"]].append((e["wi"], 1.0, fw, fhp))
                    elif not fr.is_obs:
                        e["sock"].close()
                        raise et._ChildAbortedError(f"game verify {e['pid']} non-obs msg={fr.msg_type}")
                    elif e["step"] >= max_child_steps:
                        e["sock"].close()
                        raise et._ChildAbortedError(f"game verify {e['pid']} exceeded max_child_steps={max_child_steps}")
                    else:
                        if e["fight"] is None and (
                            int(fr.gvals[G.IN_COMBAT]) == 0 or int(fr.gvals[G.COMBATS_WON]) > start_combats
                        ):
                            hp, mhp = et._seat0_hp_max(fr)
                            e["fight"] = (1, round(hp / mhp, 4) if mhp > 0 else 0.0)
                        e["frame"] = fr
                        nxt_batch.append(e)
                batch = nxt_batch
        finally:
            for e in batch:
                e["sock"].close()

    by_seq = {unique_seqs[si]: sorted(per_seq[si], key=lambda x: x[0]) for si in range(len(unique_seqs))}
    for si in range(len(unique_seqs)):
        assert [x[0] for x in by_seq[unique_seqs[si]]] == list(range(m_worlds))
    outcomes = {name: [x[1] for x in by_seq[seq]] for name, seq in arm_seqs.items()}
    fights = {name: [(x[2], x[3]) for x in by_seq[seq]] for name, seq in arm_seqs.items()}
    return outcomes, fights


def first_diff_index(seq_a: tuple[int, ...], seq_b: tuple[int, ...]) -> int:
    for i, (x, y) in enumerate(zip(seq_a, seq_b)):
        if x != y:
            return i
    return min(len(seq_a), len(seq_b))


def run_seed_rank_audit(
    ctx: et.TeacherCtx,
    host: Any,
    case: dict[str, Any],
    search_worlds: SeedStream,
    verify_worlds: SeedStream,
    listener: socket.socket,
    sock_path: str,
    tag_box: list[int],
    *,
    width: int,
    branch_k: int,
    max_depth: int,
    k_leaf_worlds: int,
    m_verify_worlds: int,
    verify_margin: float,
    pwin_lo: float = 0.05,
    pwin_hi: float = 0.96,
    target: str = "boss_b",
    verify_horizon: str = "fight",
    verify_arms: tuple[str, ...] = ARMS,
    max_verify_steps: int = 240,
    verify_chunk: int = et.CHUNK_FORK,
    max_finalists: int = 6,
    leaf_turns: int = 1,
    confirm_worlds: int = 0,
    confirm_trigger: float = 0.04,
    confirm_leaf_turns: int = 0,
) -> dict[str, Any]:
    seed = case["seed"]
    job = EpisodeJob(parse_lineup("FOOL", ctx.tok.vocab), "FOOL", 10, seed, seed)
    f = host.reset_with(job.reset_cmd(ctx.flags, et.MAX_DECISIONS))
    player = et.Player(ctx)
    boss_room_id = ctx.room_names.index("Boss")
    target_act, target_bosses_won = TARGETS[target]
    assert verify_arms[0] == "greedy" and set(verify_arms) <= set(ARMS), verify_arms
    searched_rounds: set[int] = set()
    turns_log: list[dict[str, Any]] = []
    aborts = 0
    boss_b_entry_hp: float | None = None  # entry HP / pwin of the target fight (named after the first target)
    boss_b_entry_pwin: float | None = None
    steps = 0
    t_start = time.monotonic()

    while f.is_obs:
        g = f.gvals
        in_boss_b = (  # in the target boss fight
            int(g[G.IN_COMBAT]) == 1
            and int(g[G.ACT_INDEX]) == target_act
            and int(g[G.BOSSES_WON]) == target_bosses_won
            and int(g[G.ROOM_TYPE]) == boss_room_id
        )
        cround = int(g[G.COMBAT_ROUND]) if in_boss_b else 0
        need_probe = in_boss_b and f.kind == Kind.COMBAT and cround not in searched_rounds

        pre_player = player.fork() if need_probe else None
        actions, logits, samples, heads = et.decide_with_heads(ctx, [(f, player)])
        greedy = actions[0]
        cur_pwin = float(heads[0]["pwin"])

        if in_boss_b and boss_b_entry_hp is None:
            hp, mhp = et._seat0_hp_max(f)
            boss_b_entry_hp = round(hp / mhp, 4) if mhp > 0 else 0.0
            boss_b_entry_pwin = round(cur_pwin, 4)

        if need_probe and pre_player is not None:
            searched_rounds.add(cround)
            if pwin_lo < cur_pwin < pwin_hi and f.n_actions >= 2:
                t_beam = time.monotonic()
                try:
                    w_exp = search_worlds.next()
                    greedy_full, greedy_det = _trace_greedy_turn(
                        ctx, host, f, pre_player, w_exp, cround, 10, listener, sock_path, tag_box, max_depth
                    )
                    finalists = beam_expand_turn(
                        ctx, host, f, pre_player, set(player.cycle.active_bans),
                        logits[0], samples[0], greedy, heads[0],
                        greedy_full, greedy_det, w_exp, cround, 10, listener, sock_path, tag_box,
                        width=width, branch_k=branch_k, max_depth=max_depth, max_finalists=max_finalists,
                    )
                    scoring_seeds = [search_worlds.next() for _ in range(k_leaf_worlds)]
                    scored = score_finalists_next_turn(
                        ctx, host, f, pre_player, finalists, scoring_seeds, cround, 10, listener, sock_path, tag_box,
                        leaf_turns=leaf_turns,
                    )
                    beam_s = round(time.monotonic() - t_beam, 3)

                    greedy_rec = next(c for c in scored if c["is_greedy"])
                    best_rec = max(scored, key=lambda c: (c["mean_pwin"], c["is_greedy"]))
                    dpwin = float(best_rec["mean_pwin"] - greedy_rec["mean_pwin"])
                    dval = float(best_rec["mean_value"] - greedy_rec["mean_value"])
                    best_seq = tuple(best_rec["seq"])
                    k1 = paired_diff_stats(best_rec["pwins"], greedy_rec["pwins"])
                    diff_idx = -1 if best_rec["is_greedy"] else first_diff_index(best_seq, greedy_full)

                    trec: dict[str, Any] = {
                        "turn": cround,
                        "step": steps,
                        "cur_pwin": round(cur_pwin, 4),
                        "n_finalists": len(scored),
                        "beam_chosen_differs": bool(not best_rec["is_greedy"]),
                        "first_diff_idx": diff_idx,
                        "best_stop_reason": best_rec["stop_reason"],
                        "greedy_seq_len": len(greedy_full),
                        "beam_seq_len": len(best_seq),
                        "greedy_leaf_pwin": round(greedy_rec["mean_pwin"], 5),
                        "beam_leaf_pwin": round(best_rec["mean_pwin"], 5),
                        "dpwin": round(dpwin, 5),
                        "k1_se": round(k1["se"], 5), "k1_t": round(k1["t"], 3),
                        "k1_pos_tie_neg": [k1["pos"], k1["tie"], k1["neg"]],
                        "dval": round(dval, 5),
                        "greedy_leaf_statuses": greedy_rec["leaf_statuses"],
                        "beam_leaf_statuses": best_rec["leaf_statuses"],
                        "greedy_leaf_hp": round(greedy_rec["mean_hp_frac"], 4),
                        "beam_leaf_hp": round(best_rec["mean_hp_frac"], 4),
                        "beam_s": beam_s,
                    }

                    alternative = not best_rec["is_greedy"] and len(best_seq) >= 1
                    if confirm_worlds > 0 and alternative and dpwin >= confirm_trigger:
                        confirm_seeds = [search_worlds.next() for _ in range(confirm_worlds)]
                        trec["confirm"] = confirm_best_vs_greedy(
                            ctx, host, f, pre_player, greedy_rec, best_rec, confirm_seeds, cround, 10,
                            listener, sock_path, tag_box, leaf_turns=confirm_leaf_turns or leaf_turns,
                        )

                    if alternative and dpwin >= verify_margin:
                        t_ver = time.monotonic()
                        v_seeds = [verify_worlds.next() for _ in range(m_verify_worlds)]
                        all_arms = {
                            "greedy": (),
                            "first_step": (best_seq[0],),
                            "det_prefix": best_seq,
                        }
                        arms = {name: all_arms[name] for name in verify_arms}
                        fights: dict[str, list[tuple[int, float]]] | None = None
                        if verify_horizon == "game":
                            vres, fights = verify_sequences_game(
                                ctx, host, f, pre_player, arms, v_seeds, 10, listener, sock_path, tag_box,
                                max_child_steps=max_verify_steps, chunk=verify_chunk,
                            )
                        else:
                            vres = verify_sequences_terminal(
                                ctx, host, f, pre_player, arms, v_seeds, 10, listener, sock_path, tag_box,
                                max_child_steps=max_verify_steps,
                            )
                        wr = {name: float(np.mean(vres[name])) for name in verify_arms}
                        trec["verify"] = {"m": m_verify_worlds}
                        if verify_horizon != "fight":
                            trec["verify"]["horizon"] = verify_horizon
                        for name in verify_arms:
                            trec["verify"][f"{name}_wr"] = round(wr[name], 4)
                        for name in verify_arms[1:]:
                            trec["verify"][f"lift_{name}"] = round(wr[name] - wr["greedy"], 4)
                        for name in verify_arms:
                            trec["verify"][f"{name}_outcomes"] = [int(x) for x in vres[name]]
                        if fights is not None:  # the target fight itself: won it, HP fraction right after it
                            for name in verify_arms:
                                trec["verify"][f"{name}_fight_won"] = [int(fw) for fw, _ in fights[name]]
                                trec["verify"][f"{name}_fight_hp"] = [hp for _, hp in fights[name]]
                        trec["verify"]["verify_s"] = round(time.monotonic() - t_ver, 3)
                    turns_log.append(trec)
                    v = trec.get("verify")
                    print(f"  {seed} turn {cround} pwin {cur_pwin:.3f} dpwin {dpwin:+.4f} beam {beam_s:.1f}s"
                          + (f" | verify det {v['lift_det_prefix']:+.3f} ({v['verify_s']:.0f}s)" if v else ""), flush=True)
                except et._ChildAbortedError as exc:
                    aborts += 1
                    turns_log.append({"turn": cround, "step": steps, "cur_pwin": round(cur_pwin, 4), "aborted": str(exc)})
                    print(f"  {seed} turn {cround} ABORTED: {exc}", flush=True)

        player.record(f, samples[0], greedy)
        f = host.step(greedy)
        steps += 1
        if steps >= et.MAX_DECISIONS:
            raise ValueError("Decision cap reached")

    assert f.is_terminal and f.result in (Result.WIN, Result.LOSS)
    if target == "boss_b":  # the original record layout
        entry = {
            "reached_boss_b": boss_b_entry_hp is not None,
            "boss_b_entry_hp": boss_b_entry_hp,
            "boss_b_entry_pwin": boss_b_entry_pwin,
        }
    else:
        entry = {
            "target": target, "verify_horizon": verify_horizon, "verify_arms": list(verify_arms),
            "reached_target": boss_b_entry_hp is not None,
            "target_entry_hp": boss_b_entry_hp,
            "target_entry_pwin": boss_b_entry_pwin,
        }
    return {
        "seed": seed,
        "stratum": case.get("stratum"),
        "dev1000_win": case.get("dev1000_win"),
        "greedy_win": bool(f.result == Result.WIN),
        **entry,
        "turns_searched": len([t for t in turns_log if "aborted" not in t]),
        "turns_verified": len([t for t in turns_log if "verify" in t]),
        "aborts": aborts,
        "turns": turns_log,
        "seconds": round(time.monotonic() - t_start, 2),
    }


def _mean_se_t(x: list[float]) -> tuple[float, float, float]:
    n = len(x)
    m = float(np.mean(x)) if n else 0.0
    se = float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return m, se, (m / se if se > 1e-12 else 0.0)


def _btw(x: list[float]) -> list[int]:
    return [sum(v > 0 for v in x), sum(v == 0 for v in x), sum(v < 0 for v in x)]


def _agg_verify(turns: list[dict[str, Any]]) -> dict[str, Any]:
    if not turns:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": len(turns),
        "mean_dpwin": round(float(np.mean([t["dpwin"] for t in turns])), 4),
        "mean_greedy_wr": round(float(np.mean([t["verify"]["greedy_wr"] for t in turns])), 4),
    }
    for arm, short in (("det_prefix", "det"), ("first_step", "first")):
        lifts = [t["verify"][f"lift_{arm}"] for t in turns if f"lift_{arm}" in t["verify"]]
        if not lifts:
            continue
        m, se, tt = _mean_se_t(lifts)
        out[f"{arm}_lift_pp"] = round(100.0 * m, 2)
        out[f"{arm}_se_pp"] = round(100.0 * se, 2)
        out[f"{arm}_t"] = round(tt, 2)
        out[f"{short}_better_tie_worse"] = _btw(lifts)
    out["mean_beam_s"] = round(float(np.mean([t["beam_s"] for t in turns])), 3)
    out["mean_verify_s"] = round(float(np.mean([t["verify"]["verify_s"] for t in turns])), 3)
    # Seed-clustered det_prefix lift: one mean per seed, then mean / SE over seeds (turns of a seed are correlated)
    per_seed: dict[Any, list[float]] = defaultdict(list)
    for t in turns:
        per_seed[t.get("seed")].append(t["verify"]["lift_det_prefix"])
    seed_means = [float(np.mean(v)) for v in per_seed.values()]
    m, se, tt = _mean_se_t(seed_means)
    out["seeds"] = len(seed_means)
    out["det_prefix_seed_lift_pp"] = round(100.0 * m, 2)
    out["det_prefix_seed_se_pp"] = round(100.0 * se, 2)
    out["det_prefix_seed_t"] = round(tt, 2)
    out["seeds_better_tie_worse"] = _btw(seed_means)
    # Whole-game verification also records the target fight itself (won it; HP fraction right after it, 0 if lost)
    if all("det_prefix_fight_won" in t["verify"] for t in turns):
        for key, label in (("fight_won", "fight_won"), ("fight_hp", "fight_hp")):
            d = [float(np.mean(t["verify"][f"det_prefix_{key}"]) - np.mean(t["verify"][f"greedy_{key}"])) for t in turns]
            m, se, tt = _mean_se_t(d)
            out[f"det_prefix_{label}_lift_pp"] = round(100.0 * m, 2)
            out[f"det_prefix_{label}_se_pp"] = round(100.0 * se, 2)
            out[f"det_prefix_{label}_t"] = round(tt, 2)
        out["mean_greedy_fight_won"] = round(float(np.mean([np.mean(t["verify"]["greedy_fight_won"]) for t in turns])), 4)
    return out


# Decision rule fixed on 2026-12-08, before the Boss-A and act-1 audits ran: a fight type joins the beam if, over
# verified turns with dpwin >= 0.05, the seed-clustered det_prefix lift is > 0 with t >= 2, and the win stratum shows
# no clear harm (its seed-clustered lift is not < 0 with t <= -2).
RULE_DPWIN = 0.05
RULE_T = 2.0


def decision_rule(verified: list[dict[str, Any]]) -> dict[str, Any]:
    sel = [t for t in verified if t["dpwin"] >= RULE_DPWIN]
    overall = _agg_verify(sel)
    strata = {s: _agg_verify([t for t in sel if t.get("stratum") == s]) for s in sorted({str(t.get("stratum")) for t in sel})}
    lift_ok = overall["n"] > 0 and overall["det_prefix_seed_lift_pp"] > 0 and overall["det_prefix_seed_t"] >= RULE_T
    win = strata.get("win_lowhp", {"n": 0})
    harm = win["n"] > 0 and win["det_prefix_seed_lift_pp"] < 0 and win["det_prefix_seed_t"] <= -RULE_T
    return {
        "rule": f"dpwin >= {RULE_DPWIN}: seed-clustered det_prefix lift > 0 with t >= {RULE_T}, "
        f"and win stratum not < 0 with t <= -{RULE_T}",
        "overall": overall,
        "by_stratum": strata,
        "lift_ok": bool(lift_ok),
        "win_stratum_clear_harm": bool(harm),
        "include": bool(lift_ok and not harm),
    }


def summarize_rank_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    all_turns = [
        {**t, "seed": r["seed"], "stratum": r.get("stratum")}
        for r in records
        for t in r.get("turns", [])
        if "aborted" not in t
    ]
    verified = [t for t in all_turns if "verify" in t]

    # Bucket by dpwin
    dp_buckets = {
        "[0.002,0.01)": [t for t in verified if 0.002 <= t["dpwin"] < 0.01],
        "[0.01,0.03)": [t for t in verified if 0.01 <= t["dpwin"] < 0.03],
        "[0.03,0.10)": [t for t in verified if 0.03 <= t["dpwin"] < 0.10],
        ">=0.10": [t for t in verified if t["dpwin"] >= 0.10],
    }
    by_stratum = {
        s: [t for t in verified if t.get("stratum") == s]
        for s in sorted({str(r.get("stratum")) for r in records})
    }
    by_diff = {
        "step0_differs": [t for t in verified if t["first_diff_idx"] == 0],
        "later_step_differs": [t for t in verified if t["first_diff_idx"] >= 1],
    }
    by_leaf = {
        "both_next_turn_only": [
            t for t in verified
            if set(t["greedy_leaf_statuses"]) == {"NEXT_TURN"} and set(t["beam_leaf_statuses"]) == {"NEXT_TURN"}
        ],
        "beam_has_win_or_avoids_loss": [
            t for t in verified
            if ("WIN" in t["beam_leaf_statuses"] and t["beam_leaf_statuses"].get("WIN", 0) > t["greedy_leaf_statuses"].get("WIN", 0))
            or ("LOSS" in t["greedy_leaf_statuses"] and t["greedy_leaf_statuses"].get("LOSS", 0) > t["beam_leaf_statuses"].get("LOSS", 0))
        ],
    }
    corr = None
    if len(verified) >= 3:
        x = np.array([t["dpwin"] for t in verified], dtype=np.float64)
        y = np.array([t["verify"]["lift_det_prefix"] for t in verified], dtype=np.float64)
        if np.std(x) > 1e-12 and np.std(y) > 1e-12:
            corr = round(float(np.corrcoef(x, y)[0, 1]), 4)

    target = next((r["target"] for r in records if "target" in r), "boss_b")
    reached = "reached_boss_b" if target == "boss_b" else "reached_target"
    summary = {
        "target": target,
        "n_seeds": len(records),
        reached: sum(bool(r[reached]) for r in records),
        "parity_vs_dev1000": sum(r["greedy_win"] == r["dev1000_win"] for r in records),
        "total_turns_searched": len(all_turns),
        "total_turns_beam_differs": sum(t["beam_chosen_differs"] for t in all_turns),
        "total_turns_verified": len(verified),
        "total_aborts": sum(r["aborts"] for r in records),
        "mean_beam_s_per_turn": round(float(np.mean([t["beam_s"] for t in all_turns])), 3) if all_turns else 0.0,
        "mean_seconds_per_seed": round(float(np.mean([r["seconds"] for r in records])), 2) if records else 0.0,
        "pearson_dpwin_vs_true_lift": corr,
        "verified_overall": _agg_verify(verified),
        "verified_by_dpwin": {k: _agg_verify(v) for k, v in dp_buckets.items()},
        "verified_by_stratum": {k: _agg_verify(v) for k, v in by_stratum.items()},
        "verified_by_diff_point": {k: _agg_verify(v) for k, v in by_diff.items()},
        "verified_by_leaf_type": {k: _agg_verify(v) for k, v in by_leaf.items()},
        "decision_rule": decision_rule(verified),
    }
    if any("confirm" in t for t in verified):
        buckets: dict[str, list] = {
            key: [] for key in ("confirm_dpwin>=0.05", "confirm_rejected_dpwin<0.05",
                                "confirm_dpwin>=0.05_t>=1.5", "confirm_rejected_t",
                                "end_turn_or_confirm_t>=1.5", "rejected_by_stoch_confirm_gate")
        }
        for turn in verified:
            passed = False
            if "confirm" in turn:
                margin_ok = turn["confirm"]["dpwin"] >= 0.05
                passed = margin_ok and turn["confirm"]["t"] >= 1.5
                buckets["confirm_dpwin>=0.05" if margin_ok else "confirm_rejected_dpwin<0.05"].append(turn)
                buckets["confirm_dpwin>=0.05_t>=1.5" if passed else "confirm_rejected_t"].append(turn)
            bypass = turn.get("best_stop_reason") in DETERMINISTIC_STOPS and turn["dpwin"] >= 0.05
            buckets["end_turn_or_confirm_t>=1.5" if bypass or passed else "rejected_by_stoch_confirm_gate"].append(turn)
        summary["verified_by_confirm"] = {k: _agg_verify(v) for k, v in buckets.items()}
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("rank_audit", "summarize"), required=True)
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", default="../checkpoints/FOOL-s44fr4-h15-v255133-ema.pt")
    ap.add_argument("--host-config", default="configs/hosts/colab_search.toml")
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--branch-k", type=int, default=3)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--max-finalists", type=int, default=6)
    ap.add_argument("--leaf-turns", type=int, default=1)
    ap.add_argument("--confirm-worlds", type=int, default=0)
    ap.add_argument("--confirm-trigger", type=float, default=0.04)
    ap.add_argument("--confirm-leaf-turns", type=int, default=0, help="0 uses --leaf-turns")
    ap.add_argument("--k-leaf-worlds", type=int, default=6)
    ap.add_argument("--m-verify-worlds", type=int, default=16)
    ap.add_argument("--verify-margin", type=float, default=0.002)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--target", choices=tuple(TARGETS), default="boss_b", help="boss fight to search in")
    ap.add_argument("--verify-horizon", choices=("fight", "game"), default=None,
                    help="fight: FIGHT-mode children (only right for the run's last fight); game: GAME-mode children "
                    "play the run to its end (default: fight for boss_b, else game)")
    ap.add_argument("--verify-arms", default=",".join(ARMS), help="comma list, greedy first")
    ap.add_argument("--max-verify-steps", type=int, default=None, help="per child (default 240 fight / 3000 game)")
    ap.add_argument("--max-graphs", type=int, default=1 << 20,
                    help="CUDA graphs kept; any eviction crashed (shared memory pool): keep the default")
    ap.add_argument("--no-graphs", action="store_true", help="eager inference (no CUDA graphs; bounded GPU memory)")
    ap.add_argument("--verify-chunk", type=int, default=et.CHUNK_FORK,
                    help="GAME-mode verify children forked and stepped together (all arms x worlds: 48)")
    ap.add_argument("--claim", action="store_true",
                    help="workers sharing --out take the next unclaimed seed (seed-XX.claim) instead of a fixed "
                    "shard slice; --shard then only names the worker. Delete stale .claim files before a rerun.")
    args = ap.parse_args(argv)
    if min(args.max_finalists, args.leaf_turns) < 1 or min(args.confirm_worlds, args.confirm_leaf_turns) < 0:
        ap.error("expected positive finalist and leaf sizes and nonnegative confirm sizes")
    if not 0 <= args.confirm_trigger <= 1:
        ap.error("--confirm-trigger must be in [0, 1]")
    horizon = args.verify_horizon or ("fight" if args.target == "boss_b" else "game")
    if args.target != "boss_b" and horizon != "game":
        ap.error("only the run's last fight (boss_b) can be verified in fight mode")
    verify_arms = tuple(a.strip() for a in args.verify_arms.split(",") if a.strip())
    if not verify_arms or verify_arms[0] != "greedy" or len(verify_arms) < 2 or not set(verify_arms) <= set(ARMS) \
            or len(set(verify_arms)) != len(verify_arms) or "det_prefix" not in verify_arms:
        ap.error(f"--verify-arms must start with greedy and include det_prefix, from {ARMS}")
    max_verify_steps = args.max_verify_steps or (240 if horizon == "fight" else 3000)
    if not 1 <= args.verify_chunk <= 64:  # the listener's backlog is 64
        ap.error("--verify-chunk must be in 1..64")

    if args.mode == "summarize":
        files = sorted(args.out.rglob("seed-*.json"))
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        summary = summarize_rank_audit(recs)
        (args.out / "rank_audit_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("RANK_AUDIT_SUMMARY " + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    assert args.panel is not None and 0 <= args.shard < args.shards
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    if panel.get("target", "boss_b") != args.target:
        ap.error(f"panel {panel.get('name')} is for target {panel.get('target', 'boss_b')}, not {args.target}")
    all_cases = panel["cases"]
    order = list(range(len(all_cases))) if args.claim else list(range(args.shard, len(all_cases), args.shards))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    (out / f"argv-shard{args.shard}of{args.shards}.json").write_text(
        json.dumps({**vars(args), "panel": str(args.panel), "out": str(out), "verify_horizon": horizon,
                    "verify_arms": list(verify_arms), "max_verify_steps": max_verify_steps,
                    "panel_name": panel.get("name")}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ctx = make_context(et.real_host_spec(args.host_config), Path(args.checkpoint), out, max_graphs=args.max_graphs,
                       use_graphs=not args.no_graphs)
    tags = [0]
    host = None
    try:
        with tempfile.TemporaryDirectory(dir="/tmp") as scratch, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            sock = str(Path(scratch) / "tb.sock")
            listener.bind(sock)
            listener.listen(64)
            host = et.make_search_host(  # one host log per shard (shards may share --out)
                ctx, out / "logs", "beam" if args.shards == 1 else f"beam-{args.shard}of{args.shards}"
            )
            for idx in order:
                case = all_cases[idx]
                dest = out / f"seed-{idx:02}.json"
                if dest.exists():
                    assert json.loads(dest.read_text(encoding="utf-8"))["seed"] == case["seed"]
                    continue
                if args.claim:
                    try:
                        fd = os.open(out / f"seed-{idx:02}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    except FileExistsError:
                        continue
                    os.write(fd, f"{args.shard}\n".encode())
                    os.close(fd)
                # Disjoint private seed streams for beam search vs independent verification (salted per target)
                salt = STREAM_SALT[args.target]
                search_worlds = SeedStream(5109271 + salt + idx * 3571)
                verify_worlds = SeedStream(9917311 + salt + idx * 7919)
                rec = run_seed_rank_audit(
                    ctx, host, case, search_worlds, verify_worlds, listener, sock, tags,
                    width=args.width, branch_k=args.branch_k, max_depth=args.max_depth,
                    max_finalists=args.max_finalists, leaf_turns=args.leaf_turns, confirm_worlds=args.confirm_worlds,
                    confirm_trigger=args.confirm_trigger, confirm_leaf_turns=args.confirm_leaf_turns,
                    k_leaf_worlds=args.k_leaf_worlds, m_verify_worlds=args.m_verify_worlds,
                    verify_margin=args.verify_margin, target=args.target, verify_horizon=horizon,
                    verify_arms=verify_arms, max_verify_steps=max_verify_steps, verify_chunk=args.verify_chunk,
                )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp.replace(dest)
                v_lifts = [t["verify"]["lift_det_prefix"] for t in rec["turns"] if "verify" in t]
                mlift = f"{100*np.mean(v_lifts):+.1f}pp" if v_lifts else "n/a"
                print(
                    f"beam {idx:02}/{len(all_cases)} {case['seed']}({case.get('stratum')}) "
                    f"win={int(rec['greedy_win'])} turns={rec['turns_searched']} ver={rec['turns_verified']} "
                    f"aborts={rec['aborts']} lift={mlift} {rec['seconds']}s",
                    flush=True,
                )
    finally:
        if host is not None:
            host.close()
        ctx.policy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
