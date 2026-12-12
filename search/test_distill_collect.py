"""Collection-mode tests: a scripted beam game records corrections, agreements and anchors in ExIt shards."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "search"), str(ROOT / "build/search-check/py")]

import distill_collect as dc
import live_beam_ab as ab
from spire.schema import CardSelectSub, Kind, Result
from spire.tokenize import Sample
from test_live_beam_ab import frame

V3 = dict(max_finalists=6, leaf_turns=1, confirm_worlds=16, confirm_scope="all", confirm_trigger=0.05,
          confirm_dpwin=0.05, confirm_t=1.5, confirm_leaf_turns=2, wide_targets=(), wide_pwin_hi=0.0, wide_width=6,
          wide_branch_k=4, wide_max_depth=10, wide_max_finalists=8)


def fake_sample(n_actions, tag, width=4):
    counts = (3, 1, 0, n_actions)
    n = sum(counts)
    raw = np.full((n, width), tag, dtype=np.int16)
    return Sample(np.arange(n, dtype=np.int8), raw, np.full((n, 3), -1, np.int16), np.zeros((0, 3), np.int16),
                  np.array([10, 1, 5, 0, 0, 0], np.int16), counts)


def play(monkeypatch, tmp_path, scenario, anchor_rate=1.0):
    """The three-decision boss_a game of test_live_beam_ab, played once with a recording beam."""
    root = frame()
    select = frame(Kind.CARD_SELECT, sub=CardSelectSub.HAND_DISCARD)
    boss_b = frame(boss="boss_b", hp=44)
    trajectory = []

    class Host:
        def reset_with(self, cmd):
            trajectory.clear()
            return frame(boss="act2_boss", room=2)

        def step(self, action):
            trajectory.append(action)
            if len(trajectory) <= 3:
                return (root, select, boss_b)[len(trajectory) - 1]
            return frame(boss="boss_b", result=Result.WIN if trajectory[2] == 2 else Result.LOSS)

    class Player:
        def __init__(self, ctx):
            self.cycle = SimpleNamespace(active_bans=())

        def record(self, frame, sample, action):
            pass

        def fork(self):
            return self

    ctx = SimpleNamespace(tok=SimpleNamespace(vocab=None), flags=0, room_names=("Unknown", "Boss", "Elite"),
                          version=255133, vocab_hash=11, catalog_hash=22)
    decisions = []

    def decide(c, items):
        f, _ = items[0]
        logits = np.zeros(f.n_actions)
        if scenario == "illegal_prefix" and f.kind == Kind.CARD_SELECT:
            logits[2] = -np.inf
        decisions.append(f)
        return [0], [logits], [fake_sample(f.n_actions, len(decisions))], [{"pwin": 0.5, "value": 0.1}]

    def trace(*a):
        if scenario == "abort":
            raise ab.et._ChildAbortedError("child timed out")
        return (0, 0), (0, 0)

    def score(*a, **kw):
        return [{"is_greedy": True, "mean_pwin": 0.50, "mean_value": 0.5, "seq": ()},
                {"is_greedy": False, "mean_pwin": 0.75, "mean_value": 0.6, "seq": (0, 2), "stop_reason": "end_turn"}]

    def confirm(*a, **kw):
        dpwin = 0.01 if scenario == "confirm_rejected" else 0.2
        return {"k": 16, "leaf_turns": 2, "dpwin": dpwin, "dval": 0.05, "se": 0.05, "t": 3.0}

    monkeypatch.setattr(ab.et, "Player", Player)
    monkeypatch.setattr(ab.et, "decide_with_heads", decide)
    monkeypatch.setattr(ab, "parse_lineup", lambda *_: (2,))
    monkeypatch.setattr(ab, "_trace_greedy_turn", trace)
    monkeypatch.setattr(ab, "beam_expand_turn", lambda *a, **kw: [])
    monkeypatch.setattr(ab, "score_finalists_next_turn", score)
    monkeypatch.setattr(ab, "confirm_best_vs_greedy", confirm)
    args = SimpleNamespace(targets=("boss_a",), dpwin_thresh=0.05, pwin_lo=0.05, pwin_hi=0.96, target_pwin_hi={},
                           width=4, branch_k=3, max_depth=8, k_leaf_worlds=6, max_searches_per_turn=2, out=tmp_path,
                           **V3)
    extra = SimpleNamespace(with_greedy=False, anchor_rate=anchor_rate)
    game = dc.run_game(ctx, Host(), {"idx": 7, "seed": "ABC123DEF456"}, None, "", [0], args, extra)
    ab.write_json(tmp_path / "pair-007.json", game)
    return game, list(trajectory)


@pytest.mark.parametrize("scenario", ["override", "confirm_rejected", "abort", "illegal_prefix"])
def test_recording_arm_labels_each_decision(monkeypatch, tmp_path, scenario):
    game, trajectory = play(monkeypatch, tmp_path, scenario)
    kinds = [m["kind"] for m in game["records"]]
    steps = [m["step"] for m in game["records"]]
    assert steps == [0, 1, 2, 3]  # anchor rate 1: every decision is recorded once
    if scenario == "override":
        assert trajectory == [0, 0, 2, 0] and game["beam"]["win"]
        assert kinds == ["anchors", "agreements", "corrections", "anchors"]
        agree, corr = game["records"][1], game["records"][2]
        assert agree["plan_pos"] == 0 and agree["search"]["dpwin"] == 0.25 and agree["search"]["confirm_t"] == 3.0
        assert corr["plan_pos"] == 1 and corr["first_diff"] and corr["action"] == 2 and corr["greedy"] == 0
        assert corr["plan"]["k1_dpwin"] == 0.25 and corr["plan"]["confirm_dpwin"] == 0.2
        assert "search" not in corr
    elif scenario == "confirm_rejected":
        assert trajectory == [0, 0, 0, 0] and game["beam"]["overrides_count"] == 0
        assert kinds == ["anchors", "agreements", "anchors", "anchors"]
        search = game["records"][1]["search"]
        assert not search["best_is_greedy"] and search["confirm_dpwin"] == 0.01
    elif scenario == "abort":
        assert kinds == ["anchors"] * 4 and game["beam"]["aborts"] == 1
    else:  # the plan's second step is banned at the select: the plan is dropped there, nothing is a correction
        assert trajectory == [0, 0, 0, 0] and game["beam"]["prefix_aborts"] == 1
        assert kinds == ["anchors", "agreements", "anchors", "anchors"]
        assert game["records"][1]["plan_pos"] == 0
    assert game["counts"] == {k: kinds.count(k) for k in dc.KINDS}

    loaded, = dc.load_games(tmp_path, 11)
    assert loaded["seed"] == "ABC123DEF456"
    for kind in dc.KINDS:
        for meta, rec in loaded["data"][kind]:
            assert rec.sample.raw[0, 0] == meta["step"] + 1  # each record holds its own decision's input
            assert rec.char == "FOOL" and rec.teacher_version == 255133 and rec.stage in ("boss_a", "none")
            assert rec.legal_mask.tolist() == [True, True, not (scenario == "illegal_prefix" and meta["step"] == 2)]
            if kind == "corrections":
                assert (rec.target_action, rec.greedy_action, rec.cand_rows) == (2, 0, (0, 2))
                assert (rec.gain, rec.gain_s2, rec.t_stat, rec.dv_after) == (0.25, 0.2, 3.0, 0.1)
                assert rec.cand_scores == (0.5, 0.75) and rec.cand_p_old == pytest.approx((1 / 3, 1 / 3))
                assert rec.p_old == pytest.approx(1 / 3) and rec.verb == "PLAY_CARD"
            else:
                assert rec.target_action == rec.greedy_action == 0
                assert (rec.gain, rec.gain_s2, rec.t_stat, rec.cand_scores) == (0.0, 0.0, 0.0, ())


def test_no_anchors_at_rate_zero_and_stale_shards_are_replaced(monkeypatch, tmp_path):
    stale = tmp_path / "shards/anchors/shard-game-000007.pt"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"left by a killed attempt")
    game, _ = play(monkeypatch, tmp_path, "override", anchor_rate=0.0)
    assert [m["kind"] for m in game["records"]] == ["agreements", "corrections"]
    assert not stale.exists() and set(game["shards"]) == {"agreements", "corrections"}
    loaded, = dc.load_games(tmp_path)
    assert [len(loaded["data"][k]) for k in dc.KINDS] == [1, 1, 0]


def test_load_games_rejects_records_that_do_not_match_their_metadata(monkeypatch, tmp_path):
    play(monkeypatch, tmp_path, "override")
    path = tmp_path / "pair-007.json"
    original = json.loads(path.read_text())
    game = json.loads(path.read_text())
    next(m for m in game["records"] if m["kind"] == "corrections")["action"] = 1
    path.write_text(json.dumps(game))
    with pytest.raises(ValueError, match="does not match"):
        dc.load_games(tmp_path)
    original["records"] = [m for m in original["records"] if m["kind"] != "agreements"]
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="records for"):
        dc.load_games(tmp_path)


def test_cli_runs_only_the_run_mode_with_beam_argument_checks(monkeypatch, tmp_path):
    seen, original = {}, ab.run_panel
    monkeypatch.setattr(dc, "run_collect_panel", lambda args, extra: seen.update(args=args, extra=extra))
    assert dc.main(["--mode", "run", "--out", str(tmp_path), "--anchor-rate", "0.05", "--targets", "boss_b"]) == 0
    assert seen["extra"].anchor_rate == 0.05 and seen["args"].targets == ("boss_b",)
    assert ab.run_panel is original
    for argv in (["--mode", "summarize", "--out", str(tmp_path)], ["--mode", "run", "--anchor-rate", "2"],
                 ["--mode", "run", "--out", str(tmp_path), "--targets", "nope"]):
        with pytest.raises(SystemExit):
            dc.main(argv)


def test_stats_summarize_a_collection(monkeypatch, tmp_path):
    import distill_stats
    play(monkeypatch, tmp_path, "override")
    s = distill_stats.summarize([tmp_path])
    assert (s["games"], s["wins"], s["overrides"], s["confirm_calls"]) == (1, 1, 1, 1)
    assert s["records"] == {"anchors": 2, "agreements": 1, "corrections": 1}
    c = s["corrections"]
    assert c["by_fight"] == {"boss_a": 1} and c["first_diff"] == 1 and c["plan_pos"] == {1: 1}
    assert c["with_confirm"] == 1 and c["games_with_any"] == 1 and s["shard_mb_per_game"] > 0
