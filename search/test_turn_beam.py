"""Unit tests for turn_beam_probe.py against local SpireNet tree."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build/search-check/py"))
sys.path.insert(0, str(ROOT / "search"))

import turn_beam_probe as tb
from spire.schema import CardSelectSub, G, Kind, SeatCol, Table, Verb


def _mk_frame(hand=5, draw=10, discard=3, exhaust=0, drawn=0, pots=1, kind=Kind.COMBAT, sub=0):
    seats = np.zeros((1, 32), dtype=np.int64)
    seats[0, int(SeatCol.HAND_COUNT)] = hand
    seats[0, int(SeatCol.DRAW_COUNT)] = draw
    seats[0, int(SeatCol.DISCARD_COUNT)] = discard
    seats[0, int(SeatCol.EXHAUST_COUNT)] = exhaust
    seats[0, int(SeatCol.CARDS_DRAWN_TURN)] = drawn
    pots_arr = np.zeros((pots, 4), dtype=np.int64)
    gv = np.zeros(64, dtype=np.int64)
    gv[int(G.KIND)] = int(kind)
    gv[int(G.KIND_SUB)] = int(sub)

    class _F:
        def __init__(self):
            self.kind = kind
            self.gvals = tuple(int(x) for x in gv)

        def table(self, t):
            if t == Table.SEATS:
                return seats
            if t == Table.POTIONS:
                return pots_arr
            return None

    return _F()


def test_stochastic_transition_detector():
    f0 = _mk_frame(hand=5, draw=10, discard=3, exhaust=0, drawn=0, pots=1)
    # Normal deterministic card play (hand 5->4, discard 3->4, draw stays 10)
    f_det = _mk_frame(hand=4, draw=10, discard=4, exhaust=0, drawn=0, pots=1)
    assert tb.is_stochastic_transition(f0, int(Verb.PLAY_CARD), f_det) == (False, "")

    # Draw card (cards_drawn_turn increases)
    f_draw = _mk_frame(hand=5, draw=9, discard=4, exhaust=0, drawn=1, pots=1)
    assert tb.is_stochastic_transition(f0, int(Verb.PLAY_CARD), f_draw)[0] is True

    # Card generated (total cards increased)
    f_gen = _mk_frame(hand=6, draw=10, discard=4, exhaust=0, drawn=0, pots=1)
    assert tb.is_stochastic_transition(f0, int(Verb.PLAY_CARD), f_gen) == (True, "card_generated")

    # Discover / CHOOSE_A_CARD
    f_disc = _mk_frame(hand=4, draw=10, discard=4, exhaust=0, drawn=0, pots=1,
                       kind=Kind.CARD_SELECT, sub=CardSelectSub.CHOOSE_A_CARD)
    assert tb.is_stochastic_transition(f0, int(Verb.PLAY_CARD), f_disc) == (True, "choose_a_card")

    # Hand discard select (deterministic!)
    f_hdisc = _mk_frame(hand=4, draw=10, discard=4, exhaust=0, drawn=0, pots=1,
                        kind=Kind.CARD_SELECT, sub=CardSelectSub.HAND_DISCARD)
    assert tb.is_stochastic_transition(f0, int(Verb.PLAY_CARD), f_hdisc) == (False, "")


def test_first_diff_and_summary_aggregation():
    assert tb.first_diff_index((2, 3, 1), (2, 4, 1)) == 1
    assert tb.first_diff_index((5, 3), (2, 3)) == 0

    recs = [
        {
            "seed": "S1", "stratum": "loss", "dev1000_win": False, "greedy_win": False,
            "reached_boss_b": True, "aborts": 0, "seconds": 12.0,
            "turns": [
                {
                    "turn": 1, "beam_chosen_differs": True, "first_diff_idx": 0, "dpwin": 0.05, "beam_s": 0.4,
                    "greedy_leaf_statuses": {"NEXT_TURN": 6}, "beam_leaf_statuses": {"NEXT_TURN": 6},
                    "verify": {"greedy_wr": 0.25, "first_step_wr": 0.375, "det_prefix_wr": 0.50,
                               "lift_first_step": 0.125, "lift_det_prefix": 0.25, "verify_s": 2.0},
                },
                {
                    "turn": 2, "beam_chosen_differs": True, "first_diff_idx": 1, "dpwin": 0.02, "beam_s": 0.3,
                    "greedy_leaf_statuses": {"NEXT_TURN": 6}, "beam_leaf_statuses": {"WIN": 6},
                    "verify": {"greedy_wr": 0.50, "first_step_wr": 0.50, "det_prefix_wr": 0.75,
                               "lift_first_step": 0.0, "lift_det_prefix": 0.25, "verify_s": 1.8},
                },
            ],
        }
    ]
    summ = tb.summarize_rank_audit(recs)
    assert summ["total_turns_verified"] == 2
    assert summ["verified_overall"]["det_prefix_lift_pp"] == 25.0
    assert summ["verified_overall"]["first_step_lift_pp"] == 6.25
    assert summ["verified_by_diff_point"]["step0_differs"]["n"] == 1
    assert summ["verified_by_diff_point"]["later_step_differs"]["n"] == 1
    assert summ["verified_by_leaf_type"]["both_next_turn_only"]["n"] == 1
    assert summ["verified_by_leaf_type"]["beam_has_win_or_avoids_loss"]["n"] == 1


def test_boss_b_rank40_panel():
    p = json.loads((ROOT / "search/panels/boss_b_rank40.json").read_text())
    assert len(p["cases"]) == 40
    assert sum(c["stratum"] == "loss" for c in p["cases"]) == 20
    assert sum(c["stratum"] == "win_lowhp" for c in p["cases"]) == 20


def _game_turn(seed, stratum, dpwin, greedy, det, g_fight, d_fight):
    """A verified turn of a whole-game (GAME-mode) audit with arms greedy + det_prefix only."""
    gw, dw = float(np.mean(greedy)), float(np.mean(det))
    return {
        "seed": seed, "stratum": stratum, "turn": 1, "beam_chosen_differs": True, "first_diff_idx": 0,
        "dpwin": dpwin, "beam_s": 1.0,
        "greedy_leaf_statuses": {"NEXT_TURN": 6}, "beam_leaf_statuses": {"NEXT_TURN": 6},
        "verify": {
            "m": len(greedy), "horizon": "game", "greedy_wr": gw, "det_prefix_wr": dw,
            "lift_det_prefix": round(dw - gw, 4), "greedy_outcomes": greedy, "det_prefix_outcomes": det,
            "greedy_fight_won": g_fight, "greedy_fight_hp": [0.5 * x for x in g_fight],
            "det_prefix_fight_won": d_fight, "det_prefix_fight_hp": [0.5 * x for x in d_fight],
            "verify_s": 30.0,
        },
    }


def test_game_horizon_summary_without_first_step_arm():
    recs = []
    for i in range(4):  # 4 seeds whose turns all gain 2 of 4 worlds, fights won 1 more of 4
        t = _game_turn(f"L{i}", "loss", 0.08 + 0.01 * i, [0, 0, 1, 0], [1, 1, 1, 0], [0, 1, 1, 0], [1, 1, 1, 0])
        recs.append({"seed": f"L{i}", "stratum": "loss", "dev1000_win": False, "greedy_win": False,
                     "target": "act1_boss", "reached_target": True, "aborts": 0, "seconds": 10.0, "turns": [t]})
    t_small = _game_turn("W0", "win_lowhp", 0.01, [1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1])
    recs.append({"seed": "W0", "stratum": "win_lowhp", "dev1000_win": True, "greedy_win": True,
                 "target": "act1_boss", "reached_target": True, "aborts": 0, "seconds": 10.0, "turns": [t_small]})
    summ = tb.summarize_rank_audit(recs)
    assert summ["target"] == "act1_boss" and summ["reached_target"] == 5
    ov = summ["verified_overall"]
    assert ov["n"] == 5 and "first_step_lift_pp" not in ov and ov["seeds"] == 5
    assert ov["det_prefix_fight_won_lift_pp"] == 20.0  # (4 * 25 + 0) / 5
    dr = summ["decision_rule"]
    assert dr["overall"]["n"] == 4 and dr["overall"]["seeds"] == 4  # the dpwin 0.01 turn is outside the rule
    assert dr["overall"]["det_prefix_seed_lift_pp"] == 50.0
    assert dr["lift_ok"] is False  # identical per-seed lifts: SE 0, so t is reported as 0 (no evidence claimed)
    assert dr["include"] is False and dr["win_stratum_clear_harm"] is False


def test_decision_rule_include_and_harm():
    lifts = [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 1, 0]]  # det arm; greedy loses everywhere
    turns = [_game_turn(f"L{i}", "loss", 0.1, [0, 0, 0, 0], d, [0] * 4, [1] * 4) for i, d in enumerate(lifts)]
    dr = tb.decision_rule(turns)
    assert dr["overall"]["det_prefix_seed_t"] >= 2.0 and dr["include"] is True
    harm = [_game_turn(f"W{i}", "win_lowhp", 0.1, [1, 1, 1, 1], d, [1] * 4, [1] * 4)
            for i, d in enumerate([[0, 0, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 1, 0, 1]])]
    dr2 = tb.decision_rule(turns + harm)
    assert dr2["win_stratum_clear_harm"] is True and dr2["include"] is False


def test_rank_panels_rebuild_and_targets():
    import make_rank_panels as mp

    rows = [json.loads(x) for x in mp.GAMES.read_text().splitlines() if x.strip()]
    built = mp.build(rows)
    for fname, panel in built.items():
        assert json.loads((ROOT / "search/panels" / fname).read_text()) == panel, fname
    a = built["boss_a_rank40.json"]
    assert a["target"] == "boss_a" and sum(c["dev1000_lost_at"] == "boss_a" for c in a["cases"]) == 15
    a1 = built["act1_rank40.json"]
    assert all(c["dev1000_lost_at"] == "act1_boss" for c in a1["cases"] if c["stratum"] == "loss")
    assert all(c["dev1000_win"] and c["dev1000_target_hp"] < 0.75 for c in a1["cases"] if c["stratum"] == "win_lowhp")
    assert set(tb.TARGETS) == set(mp.BOSS_INDEX) and len(set(tb.STREAM_SALT.values())) == len(tb.STREAM_SALT)


def test_cli_rejects_fight_horizon_for_non_final_boss(tmp_path):
    import pytest

    for extra in (["--target", "act1_boss", "--verify-horizon", "fight"], ["--verify-arms", "det_prefix,greedy"],
                  ["--verify-arms", "greedy,first_step"]):
        with pytest.raises(SystemExit) as exc:
            tb.main(["--mode", "rank_audit", "--out", str(tmp_path), "--panel", "x.json", *extra])
        assert exc.value.code == 2


def test_cli_rejects_panel_of_another_target(tmp_path):
    import pytest

    with pytest.raises(SystemExit) as exc:
        tb.main(["--mode", "rank_audit", "--out", str(tmp_path), "--target", "boss_a",
                 "--panel", str(ROOT / "search/panels/act1_rank40.json")])
    assert exc.value.code == 2


def test_verify_game_boss_a_win_followed_directly_by_boss_b_loss(monkeypatch):
    from spire.schema import Result

    def combat(combats, bosses):
        f = _mk_frame()
        g = list(f.gvals)
        g[G.IN_COMBAT], g[G.COMBATS_WON], g[G.BOSSES_WON] = 1, combats, bosses
        f.gvals, f.step_id, f.is_obs, f.is_terminal = tuple(g), 0, True, False
        return f

    boss_a, boss_b = combat(20, 2), combat(21, 3)
    boss_b.table(Table.SEATS)[0, [SeatCol.HP, SeatCol.MAX_HP]] = [23, 71]
    replies = iter((boss_b, SimpleNamespace(is_terminal=True, result=Result.LOSS)))
    sock = SimpleNamespace(sendall=lambda _: None, close=lambda: None)
    player = SimpleNamespace(cycle=SimpleNamespace(active_bans=()), record=lambda *_: None)
    monkeypatch.setattr(tb.et, "fork_macro_kids", lambda *_: [(sock, 1, boss_a)])
    monkeypatch.setattr(tb, "parse_frame", lambda f: f)
    monkeypatch.setattr(tb, "_recv_game_frame", lambda *_: next(replies))
    monkeypatch.setattr(tb.et, "decide", lambda *_: ([0], [np.zeros(1)], [None]))
    outcomes, fights = tb.verify_sequences_game(
        None, None, boss_a, SimpleNamespace(fork=lambda: player), {"greedy": ()}, [123], 10, None, "", [0],
    )
    assert outcomes == {"greedy": [0.0]}
    assert fights == {"greedy": [(1, round(23 / 71, 4))]}


def test_paired_diff_stats_uses_paired_sample_error():
    stats = tb.paired_diff_stats([0.75, 0.5, 0.5], [0.25, 0.5, 0.75])
    diffs = [0.5, 0.0, -0.25]
    se = np.std(diffs, ddof=1) / math.sqrt(3)
    assert stats == pytest.approx(dict(mean=1/12, se=se, t=(1/12)/se, pos=1, tie=1, neg=1, n=3))


@pytest.mark.parametrize(("diffs", "t"), [
    ([0.5] * 16, 99.0), ([-0.5] * 16, -99.0), ([0.0] * 16, 0.0), ([1e-10], 0.0), ([], 0.0),
    ([0.5, 0.50001], 99.0), ([-0.5, -0.50001], -99.0),
])
def test_paired_diff_stats_finite_bounds(diffs, t):
    stats = tb.paired_diff_stats(diffs, [0.0] * len(diffs))
    assert stats["t"] == t and all(map(math.isfinite, stats.values()))
    json.dumps(stats, allow_nan=False)


def test_two_turn_leaf_boundaries_and_terminal_replies(monkeypatch):
    from collections import Counter
    from unittest.mock import MagicMock

    def obs(turn, in_combat=1):
        f = _mk_frame()
        g = list(f.gvals)
        g[G.IN_COMBAT], g[G.COMBAT_ROUND] = in_combat, turn
        f.gvals, f.n_actions, f.step_id = tuple(g), 2, 0
        return f

    root = obs(5)
    steps = Counter()
    socks = [MagicMock() for _ in range(6)]
    def reply(sock, pid, ascension):
        steps[pid] += 1
        if pid == 0:
            return "OBS", None, obs(5 + steps[pid])
        if pid == 1:
            return "WIN", 1.0, None
        if pid == 2:
            return "LOSS", 0.0, None
        if pid == 3:
            return "POST_FIGHT_OBS", None, obs(5, in_combat=0)
        if pid == 4:
            return "OBS", None, obs(5, in_combat=0)
        return "OBS", None, root

    monkeypatch.setattr(tb.et, "fork_fight_kids",
                        lambda h, f, seeds, *_: [(socks[seed], seed, root) for seed in seeds])
    monkeypatch.setattr(tb, "parse_frame", lambda f: f)
    monkeypatch.setattr(tb, "_recv_child_reply", reply)
    monkeypatch.setattr(tb.et, "decide", lambda c, items: ([0]*len(items), [np.zeros(2)]*len(items), [None]*len(items)))
    monkeypatch.setattr(tb.et, "eval_heads_batch", lambda c, items: [
        {"pwin": fr.gvals[G.COMBAT_ROUND] / 10, "value": 0.3} for fr, _ in items])
    leaf, = tb.score_finalists_next_turn(None, None, root, MagicMock(), [{"seq": (1, 1)}],
                                         list(range(6)), 5, 10, None, "", [0], leaf_turns=2)
    assert steps == {0: 2, 1: 1, 2: 1, 3: 1, 4: 1, 5: 48}
    assert [c.args[0] for c in socks[0].sendall.call_args_list] == [tb.encode_step(0, 1), tb.encode_step(0, 0)]
    assert leaf["leaf_statuses"] == {"NEXT_TURN": 1, "WIN": 1, "LOSS": 1, "POST_FIGHT_OBS": 1, "CAP": 2}
    assert leaf["pwins"] == [0.7, 1.0, 0.0, 0.5, 0.5, 0.5]
    for sock in socks:
        sock.close.assert_called_once()


@pytest.mark.parametrize(("k2_delta", "leaf_override"), [(0.125, 0), (-0.125, 1)])
def test_rank_audit_verifies_both_confirm_outcomes(monkeypatch, k2_delta, leaf_override):
    from unittest.mock import MagicMock
    from spire.schema import Result

    root = _mk_frame()
    g = list(root.gvals)
    g[G.IN_COMBAT], g[G.ROOM_TYPE], g[G.ACT_INDEX], g[G.BOSSES_WON], g[G.COMBAT_ROUND] = 1, 0, 2, 3, 4
    root.gvals, root.is_obs, root.n_actions = tuple(g), True, 2
    host, ctx = MagicMock(), MagicMock(room_names=["Boss"], flags=0)
    host.reset_with.return_value = root
    host.step.return_value = SimpleNamespace(is_obs=False, is_terminal=True, result=Result.LOSS)
    monkeypatch.setattr(tb, "parse_lineup", lambda *_: (2,))
    monkeypatch.setattr(tb.et, "Player", MagicMock())
    monkeypatch.setattr(tb.et, "decide_with_heads", lambda *_: ([0], [None], [None], [{"pwin": 0.5}]))
    trace = MagicMock(return_value=((0,), (0,)))
    greedy = {"is_greedy": True, "seq": (), "stop_reason": "greedy_baseline"}
    best = {"is_greedy": False, "seq": (1,), "stop_reason": "stoch:card_drawn"}
    other = {"is_greedy": False, "seq": (2,), "stop_reason": "end_turn"}
    expand = MagicMock(return_value=[greedy, other, best])
    monkeypatch.setattr(tb, "_trace_greedy_turn", trace)
    monkeypatch.setattr(tb, "beam_expand_turn", expand)
    batches = []
    def score(c, h, f, pre, candidates, seeds, *args, leaf_turns):
        batches.append(([x["seq"] for x in candidates], seeds, leaf_turns))
        delta = 0.25 if len(batches) == 1 else k2_delta
        rows = []
        for cand in candidates:
            p = 0.5 + (delta if cand["seq"] == (1,) else 0)
            rows.append(dict(cand, pwins=[p]*len(seeds), mean_pwin=p, mean_value=p, mean_hp_frac=0.5,
                             leaf_statuses={"NEXT_TURN": len(seeds)}))
        return rows
    monkeypatch.setattr(tb, "score_finalists_next_turn", score)
    verify = MagicMock(return_value={arm: [0]*16 for arm in tb.ARMS})
    monkeypatch.setattr(tb, "verify_sequences_terminal", verify)

    rec = tb.run_seed_rank_audit(ctx, host, {"seed": "ABC123DEF456"}, tb.SeedStream(5109271),
                                 tb.SeedStream(9917311), None, "", [0], width=6, branch_k=4, max_depth=10,
                                 max_finalists=8, k_leaf_worlds=6, m_verify_worlds=16, verify_margin=0.05,
                                 leaf_turns=2, confirm_worlds=16, confirm_leaf_turns=leaf_override)
    assert expand.call_args.kwargs == dict(width=6, branch_k=4, max_depth=10, max_finalists=8)
    assert rec["turns_verified"] == 1 and rec["aborts"] == 0
    turn, = rec["turns"]
    assert turn["k1_se"] == 0 and turn["k1_t"] == 99 and turn["k1_pos_tie_neg"] == [6, 0, 0]
    k1, k2 = batches
    assert k1[0] == [(), (2,), (1,)] and k1[2] == 2
    assert k2[0] == [(), (1,)] and k2[2] == (leaf_override or 2)
    assert [len(k1[1]), len(k2[1]), len(verify.call_args.args[5])] == [6, 16, 16]
    assert len(set([trace.call_args.args[4], *k1[1], *k2[1], *verify.call_args.args[5]])) == 39
    conf = turn["confirm"]
    assert conf == dict(k=16, leaf_turns=leaf_override or 2, greedy_pwin=0.5, beam_pwin=0.5+k2_delta,
                        dpwin=k2_delta, dval=k2_delta, se=0.0, t=99 if k2_delta > 0 else -99,
                        pos_tie_neg=[16, 0, 0] if k2_delta > 0 else [0, 0, 16],
                        greedy_leaf_statuses={"NEXT_TURN": 16}, beam_leaf_statuses={"NEXT_TURN": 16},
                        confirm_s=conf["confirm_s"])
    assert conf["confirm_s"] >= 0


def test_verified_by_confirm_buckets():
    base = _game_turn("A", "loss", 0.05, [0, 0], [1, 0], [0, 0], [1, 1])
    record = dict(seed="A", stratum="loss", greedy_win=False, dev1000_win=False,
                  reached_boss_b=True, aborts=0, seconds=1, turns=[base])
    assert "verified_by_confirm" not in tb.summarize_rank_audit([record])
    record["turns"] = [
        dict(base, best_stop_reason="stoch:card_drawn", confirm=dict(dpwin=0.05, t=1.5)),
        dict(base, best_stop_reason="stoch:card_drawn", confirm=dict(dpwin=0.06, t=1.499)),
        dict(base, best_stop_reason="end_turn", confirm=dict(dpwin=0.04999, t=99)),
        dict(base, best_stop_reason="stoch:choose_a_card", confirm=dict(dpwin=-0.1, t=-2)),
        dict(base, best_stop_reason="fight_won"),
        dict(base, best_stop_reason="lethal", dpwin=0.04999),
    ]
    buckets = tb.summarize_rank_audit([record])["verified_by_confirm"]
    assert {key: row["n"] for key, row in buckets.items()} == {
        "confirm_dpwin>=0.05": 2, "confirm_rejected_dpwin<0.05": 2,
        "confirm_dpwin>=0.05_t>=1.5": 1, "confirm_rejected_t": 3,
        "end_turn_or_confirm_t>=1.5": 3, "rejected_by_stoch_confirm_gate": 3,
    }
    assert all(row["det_prefix_lift_pp"] == 50 for row in buckets.values())
