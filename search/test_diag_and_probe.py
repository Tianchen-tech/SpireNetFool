"""Unit tests for diag_trace and macro_1step_probe against the local patched SpireNet tree."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build/search-check/py"))
sys.path.insert(0, str(ROOT / "search"))

import diag_trace as dt
import macro_1step_probe as m1
from spire.schema import ActionCol, CardSelectSub, G, Kind, Result, Verb


def test_weighted_calibration_and_attribution():
    room_names = ["None", "Monster", "Elite", "Boss", "Shop", "RestSite"]
    # Construct 1 losing trace and 1 winning trace
    # step format: [step, act, floor, room_id, kind, kind_sub, in_combat, cround,
    #               bosses_won, hp, max_hp, gold, deck, pwin, val, ent, top1, top2, n_legal, verb]
    loss_steps = [
        [0, 0, 1, 1, int(Kind.MAP), 0, 0, 0, 0, 77, 77, 99, 10, 0.80, 0.7, 0.4, 0.8, 0.2, 2, int(Verb.TRAVEL)],
        [1, 0, 17, 3, int(Kind.COMBAT), 0, 1, 1, 0, 50, 77, 120, 18, 0.60, 0.5, 0.6, 0.6, 0.3, 4, int(Verb.PLAY_CARD)],
        [2, 0, 17, 3, int(Kind.COMBAT), 0, 1, 2, 0, 20, 77, 120, 18, 0.25, 0.1, 0.7, 0.5, 0.4, 4, int(Verb.PLAY_CARD)],
    ]
    win_steps = [
        [0, 0, 1, 1, int(Kind.MAP), 0, 0, 0, 0, 77, 77, 99, 10, 0.90, 0.9, 0.2, 0.9, 0.1, 2, int(Verb.TRAVEL)],
        [1, 0, 17, 3, int(Kind.COMBAT), 0, 1, 1, 0, 70, 77, 120, 18, 0.92, 0.9, 0.2, 0.9, 0.1, 4, int(Verb.PLAY_CARD)],
    ]
    traces = [
        {"seed": "LOSS1", "seed_id": 0, "win": False, "steps": loss_steps},
        {"seed": "WIN1", "seed_id": 1, "win": True, "steps": win_steps},
    ]
    panel_meta = {
        "n_losses_dev1000": 1,
        "n_wins_dev1000": 1,
        "pop_losses_dev1000": 166,
        "pop_wins_dev1000": 834,
        "dev1000_win": {"LOSS1": False, "WIN1": True},
    }
    eps = {"LOSS1": {"enemies": ["VANTOM"]}, "WIN1": {"enemies": []}}
    summary = dt.summarize_traces(traces, eps, room_names, panel_meta)
    assert summary["parity_vs_dev1000"] == {"exact_match": 2}
    # Check exact telescoping sum of Δpwin on LOSS1: 0.0 - 0.80 = -0.80
    total_dp = sum(summary["loss_mean_dpwin_by_stage"].values())
    assert abs(total_dp - (-0.80)) < 1e-3
    assert summary["calibration_weighted"]["act1_start"]["auc"] == 1.0
    assert abs(summary["calibration_weighted"]["act1_start"]["true_wr"] - 0.834) < 1e-4
    assert summary["fatal_fight_entry_pwin_by_stage"]["act1_boss"]["mean_entry_pwin"] == 0.6


def test_macro_1step_eligibility_and_choice():
    def mk_frame(kind, sub=0, in_combat=0, n_act=3, sel_cnt=0, sel_max=1):
        gv = np.zeros(64, dtype=np.int64)
        gv[int(G.KIND)] = int(kind)
        gv[int(G.KIND_SUB)] = int(sub)
        gv[int(G.IN_COMBAT)] = in_combat
        gv[int(G.SEL_COUNT)] = sel_cnt
        gv[int(G.SEL_MAX)] = sel_max
        return SimpleNamespace(is_obs=True, gvals=gv, n_actions=n_act)

    assert m1.is_macro_1step_eligible(mk_frame(Kind.CARD_REWARD))
    assert m1.is_macro_1step_eligible(mk_frame(Kind.REST))
    assert m1.is_macro_1step_eligible(mk_frame(Kind.SHOP))
    assert m1.is_macro_1step_eligible(mk_frame(Kind.CARD_SELECT, CardSelectSub.DECK_UPGRADE, sel_cnt=0, sel_max=1))
    assert not m1.is_macro_1step_eligible(mk_frame(Kind.CARD_SELECT, CardSelectSub.DECK_UPGRADE, sel_cnt=1, sel_max=1))
    assert not m1.is_macro_1step_eligible(mk_frame(Kind.CARD_SELECT, CardSelectSub.DECK_REMOVAL))
    assert not m1.is_macro_1step_eligible(mk_frame(Kind.MAP))
    assert not m1.is_macro_1step_eligible(mk_frame(Kind.COMBAT, in_combat=1))

    evals = {
        0: {"pwin": 0.700, "value": 0.60, "eval_kind": "MAP", "steps": 1},
        1: {"pwin": 0.703, "value": 0.62, "eval_kind": "MAP", "steps": 1},
        2: {"pwin": 0.720, "value": 0.65, "eval_kind": "MAP", "steps": 1},
    }
    chosen, meta = m1.choose_1step_action(evals, greedy=0, score_key="pwin", margin=0.005)
    assert chosen == 2 and abs(meta["dpwin"] - 0.020) < 1e-6
    chosen_strict, _ = m1.choose_1step_action(evals, greedy=0, score_key="pwin", margin=0.03)
    assert chosen_strict == 0


def test_generated_panels_disjoint_integrity():
    pdir = ROOT / "search/panels"
    t300 = json.loads((pdir / "diag_trace300.json").read_text())
    assert len(t300["seeds"]) == len(set(t300["seeds"])) == 300
    assert t300["n_losses_dev1000"] == 166 and t300["n_wins_dev1000"] == 134
    p160 = json.loads((pdir / "plan_ab160.json").read_text())
    assert len(p160["seeds"]) == len(set(p160["seeds"])) == 160
    o24 = json.loads((pdir / "late_oracle24.json").read_text())
    assert len(o24["cases"]) == 24
    m64 = json.loads((pdir / "macro_1step64.json").read_text())
    assert len(m64["cases"]) == 64
