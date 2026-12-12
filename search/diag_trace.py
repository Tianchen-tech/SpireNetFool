"""Full-trajectory pwin/value cliff attribution and calibration on dev1000 (16-env CUDA graph speed)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import dataclasses
import gzip
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

import numpy as np
import torch

from spire.actor import BatchShape, EpisodeJob, PolicyOut, TorchPolicy
from spire.evalpanel import evaluate, load_panel, load_policy_net
from spire.host import real_host_spec
from spire.proto import Frame
from spire.schema import ActionCol, CreatureCol, CreatureKind, G, Kind, MsgType, Result, SeatCol, Table, Verb
from spire.tokenize import EncodedBatch, Sample, Tokenizer
from spire.train import HostSection, make_hosts

_MSG_OBS = int(MsgType.OBS)


def keep_captured_shapes(policy: TorchPolicy, need: BatchShape) -> BatchShape:
    """Never drop superseded CUDA graphs (avoids torch 2.14 illegal memory access)."""
    key = (need.batch, need.tokens)
    shape = policy._caps.get(key)
    if shape is None or not shape.fits(need):
        shape = need if shape is None else BatchShape(*(max(a, b) for a, b in zip(shape.astuple(), need.astuple())))
        policy._caps[key] = shape
        policy._staging.setdefault(shape, [])
    return shape


def _sigmoid_f64(x: float) -> float:
    z = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(-z))


def _seat0_stats(frame: Frame) -> tuple[int, int, int, int]:
    """Return (hp, max_hp, gold, deck_count) for seat 0."""
    seats = frame.table(Table.SEATS)
    if seats is not None and len(seats) > 0:
        s0 = seats[0]
        return (
            int(s0[SeatCol.HP]),
            int(s0[SeatCol.MAX_HP]),
            int(s0[SeatCol.GOLD]),
            int(s0[SeatCol.DECK_COUNT]),
        )
    creatures = frame.table(Table.CREATURES)
    if creatures is not None and len(creatures) > 0:
        for row in creatures:
            if int(row[CreatureCol.KIND]) == int(CreatureKind.PLAYER):
                return int(row[CreatureCol.HP]), int(row[CreatureCol.MAX_HP]), 0, 0
    return 0, 0, 0, 0


def _top2_probs(logits_row: np.ndarray) -> tuple[float, float, int]:
    """Return (top1_prob, top2_prob, n_legal) from one action-logits slice."""
    finite = logits_row[np.isfinite(logits_row)]
    n_legal = int(finite.size)
    if n_legal == 0:
        return 0.0, 0.0, 0
    if n_legal == 1:
        return 1.0, 0.0, 1
    m = float(np.max(finite))
    ex = np.exp(finite.astype(np.float64) - m)
    probs = ex / float(np.sum(ex))
    part = np.partition(probs, -2)
    return float(part[-1]), float(part[-2]), n_legal


class TraceRecorder:
    """Zero-patch observer attached via thin Host/Tokenizer/Policy proxies."""

    def __init__(self, out_jsonl: Path) -> None:
        self.out_jsonl = out_jsonl
        self._fh = out_jsonl.open("w", encoding="utf-8", buffering=1)
        self._frame_to_env: dict[int, int] = {}
        self._env_last_fid: dict[int, int] = {}
        self._active: dict[int, dict[str, Any]] = {}
        self._cur_frames: list[Frame] = []
        self._cur_env_ids: list[int] = []
        self.completed: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        self._fh.close()

    def on_job(self, env_id: int, job: EpisodeJob | None) -> None:
        if job is None:
            self._active.pop(env_id, None)
            return
        self._active[env_id] = {
            "seed": str(job.seed),
            "seed_id": int(job.seed_id),
            "steps": [],
            "boss_start_hp": [],
            "last_combat_key": None,
        }

    def tag_frame(self, frame: Frame, env_id: int) -> None:
        old_fid = self._env_last_fid.get(env_id)
        if old_fid is not None and self._frame_to_env.get(old_fid) == env_id:
            del self._frame_to_env[old_fid]
        fid = id(frame)
        self._env_last_fid[env_id] = fid
        self._frame_to_env[fid] = env_id

    def register_encoded(self, ordered_frames: list[Frame]) -> None:
        eids: list[int] = []
        for f in ordered_frames:
            eid = self._frame_to_env.pop(id(f), -1)
            assert eid >= 0, "untagged frame reached TraceRecorder.register_encoded"
            eids.append(eid)
        self._cur_frames = ordered_frames
        self._cur_env_ids = eids

    def slice_context(self, lo: int, hi: int) -> tuple[list[Frame], list[int]]:
        return self._cur_frames[lo:hi], self._cur_env_ids[lo:hi]

    def record_batch(self, frames: list[Frame], env_ids: list[int], out: PolicyOut) -> None:
        assert out.pwin_logit is not None and out.logits is not None
        for k, (f, eid) in enumerate(zip(frames, env_ids)):
            ep = self._active.get(eid)
            if ep is None:
                continue
            g = f.gvals
            hp, max_hp, gold, deck = _seat0_stats(f)
            act = int(g[G.ACT_INDEX])
            floor = int(g[G.TOTAL_FLOOR])
            room_id = int(g[G.ROOM_TYPE])
            kind = int(g[G.KIND])
            kind_sub = int(g[G.KIND_SUB])
            in_combat = int(g[G.IN_COMBAT])
            cround = int(g[G.COMBAT_ROUND]) if in_combat else 0
            bosses_won = int(g[G.BOSSES_WON])
            pwin = _sigmoid_f64(float(out.pwin_logit[k]))
            val = float(out.value[k])
            ent = float(out.entropy[k]) if out.entropy is not None else 0.0
            scores = out.logits[k, : f.n_actions]
            top1, top2, n_legal = _top2_probs(scores)
            act_row = int(out.actions[k])
            verb = int(f.actions[act_row, ActionCol.VERB]) if 0 <= act_row < f.n_actions else 0
            # Compact step tuple:
            # [step_idx, act, floor, room_id, kind, kind_sub, in_combat, combat_round,
            #  bosses_won, hp, max_hp, gold, deck, pwin, value, entropy, top1, top2, n_legal, verb]
            ep["steps"].append([
                len(ep["steps"]), act, floor, room_id, kind, kind_sub, in_combat, cround,
                bosses_won, hp, max_hp, gold, deck,
                round(pwin, 5), round(val, 5), round(ent, 4),
                round(top1, 4), round(top2, 4), n_legal, verb,
            ])

    def on_terminal(self, env_id: int, frame: Frame) -> None:
        ep = self._active.pop(env_id, None)
        if ep is None:
            return
        if frame.result not in (Result.WIN, Result.LOSS):
            return
        win = bool(frame.result == Result.WIN)
        rec = {
            "seed": ep["seed"],
            "seed_id": ep["seed_id"],
            "win": win,
            "steps": ep["steps"],
        }
        self.completed[ep["seed"]] = rec
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


class _TraceHostProxy:
    def __init__(self, host: Any, env_id: int, tracer: TraceRecorder) -> None:
        self._host = host
        self._env_id = env_id
        self._tracer = tracer

    def receive(self, item: Any) -> Frame:
        f = self._host.receive(item)
        if f.msg_type == _MSG_OBS:
            self._tracer.tag_frame(f, self._env_id)
        elif f.is_terminal:
            self._tracer.on_terminal(self._env_id, f)
        return f

    def deliver(self, item: Any) -> Frame:
        f = self._host.deliver(item)
        if f.msg_type == _MSG_OBS:
            self._tracer.tag_frame(f, self._env_id)
        elif f.is_terminal:
            self._tracer.on_terminal(self._env_id, f)
        return f

    def __getattr__(self, name: str) -> Any:
        return getattr(self._host, name)


class _TraceTokenizerProxy:
    def __init__(self, tok: Tokenizer, tracer: TraceRecorder) -> None:
        self._tok = tok
        self._tracer = tracer

    def encode_batch(self, frames: Sequence[Frame], *, sort: bool = False) -> EncodedBatch:
        enc = self._tok.encode_batch(frames, sort=sort)
        ordered = [frames[int(i)] for i in enc.order.tolist()] if enc.order is not None else list(frames)
        self._tracer.register_encoded(ordered)
        return enc

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)


class _TracePolicyWrapper:
    def __init__(self, base: TorchPolicy, tracer: TraceRecorder) -> None:
        self._base = base
        self._tracer = tracer

    def launch_encoded(
        self,
        enc: EncodedBatch,
        lo: int,
        hi: int,
        n_actions: np.ndarray,
        rng: np.random.Generator | None = None,
        greedy_rows: np.ndarray | None = None,
        crit: np.ndarray | None = None,
    ) -> tuple[Any, list[Frame], list[int]]:
        frames, eids = self._tracer.slice_context(lo, hi)
        h = self._base.launch_encoded(enc, lo, hi, n_actions, rng=rng, greedy_rows=greedy_rows, crit=crit)
        return (h, frames, eids)

    def launch(self, samples: Sequence[Sample], n_actions: np.ndarray, **kw: Any) -> tuple[Any, None, None]:
        return (self._base.launch(samples, n_actions, **kw), None, None)

    def done(self, handle: tuple[Any, Any, Any]) -> bool:
        return self._base.done(handle[0])

    def finish(self, handle: tuple[Any, list[Frame] | None, list[int] | None]) -> PolicyOut:
        h, frames, eids = handle
        out = self._base.finish(h)
        if frames is not None and eids is not None:
            self._tracer.record_batch(frames, eids, out)
        return out

    def close(self) -> None:
        self._base.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


# --------------------------------------------------------------------------- offline summary & attribution


def _weighted_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float | None:
    pos = y == 1
    neg = y == 0
    if not np.any(pos) or not np.any(neg):
        return None
    order = np.argsort(p, kind="mergesort")
    p_s, y_s, w_s = p[order], y[order], w[order]
    # Handle ties with mid-rank weighted Mann-Whitney U
    n = len(p_s)
    cum_neg = 0.0
    num = 0.0
    tot_pos = float(np.sum(w_s[y_s == 1]))
    tot_neg = float(np.sum(w_s[y_s == 0]))
    i = 0
    while i < n:
        j = i + 1
        while j < n and p_s[j] == p_s[i]:
            j += 1
        g_pos = float(np.sum(w_s[i:j][y_s[i:j] == 1]))
        g_neg = float(np.sum(w_s[i:j][y_s[i:j] == 0]))
        num += g_pos * (cum_neg + 0.5 * g_neg)
        cum_neg += g_neg
        i = j
    return float(num / (tot_pos * tot_neg)) if tot_pos > 0 and tot_neg > 0 else None


def _weighted_cal_metrics(items: list[tuple[float, int, float]], n_bins: int = 10) -> dict[str, Any]:
    """Compute weighted mean_pwin, true_wr, brier, ece, auc from [(pwin, y, weight), ...]."""
    if not items:
        return {"n": 0}
    p = np.array([x[0] for x in items], dtype=np.float64)
    y = np.array([x[1] for x in items], dtype=np.float64)
    w = np.array([x[2] for x in items], dtype=np.float64)
    w_sum = float(np.sum(w))
    brier = float(np.sum(w * (p - y) ** 2) / w_sum)
    mean_p = float(np.sum(w * p) / w_sum)
    true_wr = float(np.sum(w * y) / w_sum)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            wb = float(np.sum(w[mask]))
            pb = float(np.sum(w[mask] * p[mask]) / wb)
            yb = float(np.sum(w[mask] * y[mask]) / wb)
            ece += (wb / w_sum) * abs(pb - yb)
    auc = _weighted_auc(y.astype(np.int64), p, w)
    return {
        "n": len(items),
        "mean_pwin": round(mean_p, 4),
        "true_wr": round(true_wr, 4),
        "bias_pwin_minus_wr": round(mean_p - true_wr, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "auc": None if auc is None else round(auc, 4),
    }


def _stage_bucket(act: int, room_name: str, bosses_won: int, in_combat: int) -> str:
    if act == 0:
        return "act1_boss" if room_name == "Boss" and in_combat else "act1_preboss"
    if act == 1:
        return "act2_boss" if room_name == "Boss" and in_combat else "act2_preboss"
    if room_name == "Boss" and in_combat:
        return "act3_boss_a" if bosses_won == 2 else "act3_boss_b"
    return "act3_preboss"


def summarize_traces(
    traces: list[dict[str, Any]],
    episodes_by_seed: dict[str, dict[str, Any]],
    room_names: Sequence[str],
    panel_meta: dict[str, Any],
) -> dict[str, Any]:
    kind_names = {int(k): k.name for k in Kind}
    dev_win_map: dict[str, bool] = panel_meta.get("dev1000_win", {})
    n_loss_panel = max(1, int(panel_meta.get("n_losses_dev1000", 166)))
    n_win_panel = max(1, int(panel_meta.get("n_wins_dev1000", 134)))
    pop_loss = float(panel_meta.get("pop_losses_dev1000", 166))
    pop_win = float(panel_meta.get("pop_wins_dev1000", 834))
    w_loss = pop_loss / n_loss_panel
    w_win = pop_win / n_win_panel

    parity = Counter()
    cal_points: dict[str, list[tuple[float, int, float]]] = defaultdict(list)

    # Loss Δpwin attribution
    loss_attr_stage: dict[str, float] = defaultdict(float)
    loss_attr_kind: dict[str, float] = defaultdict(float)
    loss_attr_stage_kind: dict[str, float] = defaultdict(float)
    loss_attr_by_death_stage: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    loss_terminal_surprise: list[float] = []
    loss_max_turn_drop: list[float] = []
    loss_max_nonterm_step_drop: list[float] = []
    fatal_fight_entry: dict[str, list[float]] = defaultdict(list)
    fatal_enemy_entry: dict[str, list[float]] = defaultdict(list)

    # Uncertainty profile at active risk (0.15 < pwin < 0.85)
    unc_total_w = 0.0
    unc_steps_p70: dict[str, float] = defaultdict(float)
    unc_steps_p55: dict[str, float] = defaultdict(float)
    unc_steps_all: dict[str, float] = defaultdict(float)

    n_losses_actual = 0
    for rec in traces:
        seed = rec["seed"]
        steps = rec["steps"]
        if not steps:
            continue
        win = bool(rec["win"])
        y = 1 if win else 0
        dev_w = dev_win_map.get(seed)
        if dev_w is not None:
            if dev_w == win:
                parity["exact_match"] += 1
            elif win and not dev_w:
                parity["flipped_loss_to_win"] += 1
            else:
                parity["flipped_win_to_loss"] += 1
            w = w_win if dev_w else w_loss
        else:
            w = 1.0
        unc_total_w += w

        ep_meta = episodes_by_seed.get(seed, {})
        enemies = " + ".join(ep_meta.get("enemies") or []) or "UNKNOWN"

        # Milestones for calibration (first step hitting each checkpoint)
        seen_milestones: set[str] = set()
        for s in steps:
            _, act, floor, room_id, kind, _, in_combat, _, bosses_won, _, _, _, _, pwin, _, _, top1, _, _, _ = s
            rname = room_names[room_id] if 0 <= room_id < len(room_names) else f"R{room_id}"
            kname = kind_names.get(kind, f"K{kind}")
            if "act1_start" not in seen_milestones:
                seen_milestones.add("act1_start")
                cal_points["act1_start"].append((pwin, y, w))
            if act == 1 and "act2_start" not in seen_milestones:
                seen_milestones.add("act2_start")
                cal_points["act2_start"].append((pwin, y, w))
            if act == 2 and "act3_start" not in seen_milestones:
                seen_milestones.add("act3_start")
                cal_points["act3_start"].append((pwin, y, w))
            if in_combat and rname == "Boss":
                if act == 0 and "act1_boss_door" not in seen_milestones:
                    seen_milestones.add("act1_boss_door")
                    cal_points["act1_boss_door"].append((pwin, y, w))
                elif act == 1 and "act2_boss_door" not in seen_milestones:
                    seen_milestones.add("act2_boss_door")
                    cal_points["act2_boss_door"].append((pwin, y, w))
                elif act == 2 and bosses_won == 2 and "act3_boss_a_door" not in seen_milestones:
                    seen_milestones.add("act3_boss_a_door")
                    cal_points["act3_boss_a_door"].append((pwin, y, w))
                elif act == 2 and bosses_won == 3 and "act3_boss_b_door" not in seen_milestones:
                    seen_milestones.add("act3_boss_b_door")
                    cal_points["act3_boss_b_door"].append((pwin, y, w))
            if 0.15 < pwin < 0.85:
                st = _stage_bucket(act, rname, bosses_won, in_combat)
                key = f"{st}:{kname}"
                unc_steps_all[key] += w
                if top1 < 0.70:
                    unc_steps_p70[key] += w
                if top1 < 0.55:
                    unc_steps_p55[key] += w

        # Subsample per-kind calibration points (every 5th combat step, every macro step) to keep fast
        for idx, s in enumerate(steps):
            _, _, _, _, kind, _, in_combat, _, _, _, _, _, _, pwin, *_ = s
            kname = kind_names.get(kind, f"K{kind}")
            if not in_combat or (idx % 5 == 0):
                cal_points[f"kind:{kname}"].append((pwin, y, w))

        if win:
            continue

        n_losses_actual += 1
        last = steps[-1]
        death_rname = room_names[last[3]] if 0 <= last[3] < len(room_names) else f"R{last[3]}"
        death_stage = _stage_bucket(last[1], death_rname, last[8], last[6])

        # Find entry pwin of the fatal combat (contiguous trailing block with same floor & in_combat==1)
        fatal_floor = last[2]
        fatal_bosses = last[8]
        entry_idx = len(steps) - 1
        while entry_idx > 0:
            prev = steps[entry_idx - 1]
            if prev[6] == 1 and prev[2] == fatal_floor and prev[8] == fatal_bosses:
                entry_idx -= 1
            else:
                break
        entry_pwin = steps[entry_idx][13]
        fatal_fight_entry[death_stage].append(entry_pwin)
        fatal_enemy_entry[f"A{last[1]+1}:{death_rname}:{enemies}"].append(entry_pwin)

        # Exact telescoping Δpwin attribution: sum(Δpwin) = 0.0 - pwin[0]
        worst_step_drop = 0.0
        turn_deltas: dict[tuple[int, int, int], float] = defaultdict(float)
        for i, s in enumerate(steps):
            p_cur = s[13]
            p_nxt = steps[i + 1][13] if i + 1 < len(steps) else 0.0
            dp = p_nxt - p_cur
            act, floor, room_id, kind, in_combat, cround, bosses_won = s[1], s[2], s[3], s[4], s[6], s[7], s[8]
            rname = room_names[room_id] if 0 <= room_id < len(room_names) else f"R{room_id}"
            kname = kind_names.get(kind, f"K{kind}")
            st = _stage_bucket(act, rname, bosses_won, in_combat)
            loss_attr_stage[st] += dp
            loss_attr_kind[kname] += dp
            loss_attr_stage_kind[f"{st}:{kname}"] += dp
            loss_attr_by_death_stage[death_stage][st] += dp
            if i + 1 < len(steps):
                if dp < worst_step_drop:
                    worst_step_drop = dp
            else:
                loss_terminal_surprise.append(-dp)  # pwin right before death
            if in_combat:
                turn_deltas[(floor, bosses_won, cround)] += dp
        loss_max_nonterm_step_drop.append(worst_step_drop)
        loss_max_turn_drop.append(min(turn_deltas.values()) if turn_deltas else 0.0)

    def _mean_dict(d: dict[str, float], denom: int) -> dict[str, float]:
        if denom <= 0:
            return {}
        return {k: round(v / denom, 4) for k, v in sorted(d.items(), key=lambda kv: kv[1])}

    top_unc = sorted(unc_steps_p70.items(), key=lambda kv: -kv[1])[:20]
    unc_summary = {
        k: {
            "steps_per_run_active": round(unc_steps_all[k] / max(1e-9, unc_total_w), 2),
            "top1_lt_070_per_run": round(unc_steps_p70[k] / max(1e-9, unc_total_w), 2),
            "top1_lt_055_per_run": round(unc_steps_p55[k] / max(1e-9, unc_total_w), 2),
        }
        for k, _ in top_unc
    }

    fatal_enemy_summary = {
        k: {"n": len(vs), "mean_entry_pwin": round(sum(vs) / len(vs), 4),
            "ge_050": sum(x >= 0.5 for x in vs), "ge_075": sum(x >= 0.75 for x in vs)}
        for k, vs in sorted(fatal_enemy_entry.items(), key=lambda kv: -len(kv[1]))[:20]
    }
    fatal_stage_summary = {
        k: {"n": len(vs), "mean_entry_pwin": round(sum(vs) / len(vs), 4),
            "ge_050": sum(x >= 0.5 for x in vs), "ge_075": sum(x >= 0.75 for x in vs)}
        for k, vs in sorted(fatal_fight_entry.items())
    }

    return {
        "n_traces": len(traces),
        "n_losses_actual": n_losses_actual,
        "parity_vs_dev1000": dict(parity),
        "calibration_weighted": {k: _weighted_cal_metrics(v) for k, v in sorted(cal_points.items())},
        "loss_mean_dpwin_by_stage": _mean_dict(loss_attr_stage, n_losses_actual),
        "loss_mean_dpwin_by_kind": _mean_dict(loss_attr_kind, n_losses_actual),
        "loss_mean_dpwin_by_stage_kind": dict(list(_mean_dict(loss_attr_stage_kind, n_losses_actual).items())[:20]),
        "loss_mean_dpwin_by_death_stage": {
            ds: _mean_dict(m, len(fatal_fight_entry[ds])) for ds, m in sorted(loss_attr_by_death_stage.items())
        },
        "loss_cliffs": {
            "mean_terminal_pwin_before_death": round(sum(loss_terminal_surprise) / max(1, len(loss_terminal_surprise)), 4),
            "frac_turn_drop_ge_020": round(sum(x <= -0.20 for x in loss_max_turn_drop) / max(1, len(loss_max_turn_drop)), 4),
            "frac_turn_drop_ge_035": round(sum(x <= -0.35 for x in loss_max_turn_drop) / max(1, len(loss_max_turn_drop)), 4),
            "frac_nonterm_step_drop_ge_015": round(sum(x <= -0.15 for x in loss_max_nonterm_step_drop) / max(1, len(loss_max_nonterm_step_drop)), 4),
            "median_worst_turn_drop": round(float(np.median(loss_max_turn_drop)), 4) if loss_max_turn_drop else 0.0,
        },
        "fatal_fight_entry_pwin_by_stage": fatal_stage_summary,
        "fatal_fight_entry_pwin_top_enemies": fatal_enemy_summary,
        "uncertainty_profile_weighted": unc_summary,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", default="../checkpoints/FOOL-s44fr4-h15-v255133-ema.pt")
    ap.add_argument("--host-config", default="configs/hosts/colab.toml")
    ap.add_argument("--removal-rule", default="configs/removal-ratings.json")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--round-budget-s", type=float, default=3600.0)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    panel_meta = json.loads(args.panel.read_text(encoding="utf-8"))
    panel = load_panel(args.panel)
    torch.set_num_threads(2)

    spec = real_host_spec(args.host_config)
    net, tok, version, extra = load_policy_net(
        args.checkpoint, device=args.device, weights="ema", vocab_path=spec.vocab, catalog_path=spec.catalog
    )
    assert version == 255133 and extra["actor_reset_flags"] == 134216475
    tok.config = dataclasses.replace(
        tok.config,
        commit_select=True,
        removal_rule=True,
        removal_ratings=args.removal_rule,
        rules_mode="free",
    )
    net.rules_mode = "free"

    use_graphs = args.device != "cpu"
    base_policy = TorchPolicy(
        net, tok, mode="greedy", seed=0, version=version,
        use_graphs=use_graphs, max_graphs=1 << 20, include_pwin=True,
    )
    base_policy._grow_shape = keep_captured_shapes.__get__(base_policy)

    traces_path = args.out / "traces.jsonl"
    tracer = TraceRecorder(traces_path)
    hosts = make_hosts(
        HostSection(real=True, real_config=args.host_config, transport="stdio", priority="below_normal", max_restarts=0),
        args.envs, seed=0, log_dir=args.out / "host-logs", name="diag",
        expected_hashes=(tok.vocab.hash, int(extra["catalog_hash"])),
    )
    wrapped_hosts = [_TraceHostProxy(h, i, tracer) for i, h in enumerate(hosts)]
    wrapped_tok = _TraceTokenizerProxy(tok, tracer)
    wrapped_policy = _TracePolicyWrapper(base_policy, tracer)

    t0 = time.monotonic()
    try:
        result, _ = evaluate(
            panel, wrapped_policy, wrapped_tok, wrapped_hosts,
            tag=f"v{version}-diag-trace",
            policy_info={"checkpoint": args.checkpoint, "version": version, "mode": "greedy", "diag_trace": True},
            out_dir=args.out, hosts_info=args.host_config, max_batch=args.envs,
            round_budget_s=args.round_budget_s,
            on_job=tracer.on_job,
            reset_flags=int(extra["actor_reset_flags"]),
        )
    finally:
        tracer.close()
        wrapped_policy.close()
        for h in hosts:
            h.close()

    elapsed = round(time.monotonic() - t0, 1)
    if (args.out / "host-logs").exists() and not result.partial:
        shutil.rmtree(args.out / "host-logs", ignore_errors=True)

    episodes_by_seed = {ep["seed"]: ep for ep in result.episodes}
    room_names = tuple(tok.vocab["enum:RoomType"].entries)
    summary = summarize_traces(list(tracer.completed.values()), episodes_by_seed, room_names, panel_meta)
    summary["elapsed_s"] = elapsed
    summary["partial"] = bool(result.partial)
    summary["decisions"] = int(result.decisions)
    (args.out / "trace_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Compress full traces to save Drive space
    gz_path = args.out / "traces.jsonl.gz"
    with traces_path.open("rb") as src, gzip.open(gz_path, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst)
    traces_path.unlink()

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
