"""Paired runner tests using public-frame fixtures and a scripted, resettable root host."""
import json
from math import comb
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "search"), str(ROOT / "build/search-check/py")]

import live_beam_ab as ab
from spire.schema import ActionCol, CardSelectSub, G, Kind, Result, SeatCol, Table, Verb


def frame(kind=Kind.COMBAT, *, turn=1, boss="boss_a", room=1, in_combat=1, hp=75, drawn=0, combats=None,
          sub=0, result=None, n_actions=3):
    act, bosses = ab.TARGETS[boss]
    g = np.zeros(64, dtype=int)
    g[[G.KIND, G.KIND_SUB, G.IN_COMBAT, G.COMBAT_ROUND, G.ROOM_TYPE]] = [kind, sub, in_combat, turn, room]
    g[[G.ACT_INDEX, G.BOSSES_WON, G.COMBATS_WON, G.TOTAL_FLOOR]] = [
        act, bosses, 10 + bosses if combats is None else combats, 48]
    seats = np.zeros((1, 32), dtype=int)
    seats[0, [SeatCol.HP, SeatCol.MAX_HP, SeatCol.CARDS_DRAWN_TURN]] = [hp, 100, drawn]
    acts = np.zeros((n_actions, len(ActionCol)), dtype=int)
    acts[:, ActionCol.VERB] = Verb.PLAY_CARD
    return SimpleNamespace(gvals=tuple(map(int, g)), kind=kind, n_actions=n_actions, actions=acts,
                           table=lambda t: seats if t == Table.SEATS else None,
                           is_obs=result is None, is_terminal=result is not None, result=result)


def entered(max_searches=1):
    ctl = ab.TurnBeamController(max_searches_per_turn=max_searches)
    root = frame()
    ctl.observe(root, "boss_a", None, 0)
    assert ctl.should_search(root)
    ctl.start_search()
    return ctl, root


@pytest.mark.parametrize(("room", "act", "bosses", "in_combat", "expected"), [
    ("Elite", 0, 0, 1, "act1_elite"), ("Elite", 1, 1, 1, "act2_elite"), ("Elite", 2, 2, 1, "act3_elite"),
    ("Boss", 0, 0, 1, "act1_boss"), ("Boss", 1, 1, 1, "act2_boss"),
    ("Boss", 2, 2, 1, "boss_a"), ("Boss", 2, 3, 1, "boss_b"),
    ("Monster", 0, 0, 1, None), ("RestSite", 0, 0, 1, None),
    ("Boss", 2, 2, 0, None), ("Elite", 0, 0, 0, None), ("Boss", 1, 0, 1, None),
])
def test_fight_target(room, act, bosses, in_combat, expected):
    rooms = ("Monster", "Elite", "RestSite", "Boss")
    f = SimpleNamespace(gvals={G.ROOM_TYPE: rooms.index(room), G.ACT_INDEX: act,
                               G.BOSSES_WON: bosses, G.IN_COMBAT: in_combat})
    assert ab.fight_target(f, rooms.index("Boss"), rooms.index("Elite")) == expected


def test_same_act_elites_have_independent_prefixes_budgets_and_hp():
    target = "act1_elite"
    first = frame(boss="act1_boss", room=2, combats=3, hp=80)
    second = frame(boss="act1_boss", room=2, combats=4, hp=47)
    ctl = ab.TurnBeamController()
    ctl.observe(first, target, None, 0)
    ctl.start_search()
    assert ctl.accept({"is_greedy": False, "seq": (1,)}, 0.2)
    ctl.observe(second, target, first, Verb.PLAY_CARD)
    assert ctl.pending_combats_won == 4 and not ctl.pending_seq and not ctl.saw_stoch_since_search
    assert ctl.searches_in_round == 0 and ctl.should_search(second)

    fights = ab.TargetFights()
    fights.observe(first, target)
    fights.observe(first, target)
    fights.observe(second, target)
    fights.observe(frame(boss="act1_boss", room=2, combats=4, result=Result.LOSS), None)
    assert fights.fights == [
        dict(target=target, combats_won=3, entry_hp=0.8, exit_hp=0.47, won=True),
        dict(target=target, combats_won=4, entry_hp=0.47, exit_hp=0.0, won=False),
    ]
    assert (fights.entry_hp, fights.exit_hp, fights.won) == ({target: 0.47}, {target: 0.0}, {target: False})


@pytest.mark.parametrize(("verbs", "allowed"), [
    ([Verb.END_TURN, Verb.DISCARD_POTION], False),
    ([Verb.END_TURN, Verb.PLAY_CARD, Verb.DISCARD_POTION], True),
])
def test_meaningful_actions_required_even_after_draw(verbs, allowed):
    ctl, root = entered(max_searches=2)
    draw = frame(drawn=1, n_actions=len(verbs))
    draw.actions[:, ActionCol.VERB] = verbs
    ctl.observe(draw, "boss_a", root, Verb.PLAY_CARD)
    assert ctl.saw_stoch_since_search
    assert ctl.should_search(draw) is allowed
    draw.actions = draw.actions[:0]
    assert ctl.should_search(draw)
    del draw.actions
    assert ctl.should_search(draw)
    draw.n_actions = 1
    assert not ctl.should_search(draw)


@pytest.mark.parametrize(("target", "pwin", "allowed"), [
    ("act1_elite", 0.71, True), ("act1_elite", 0.72, False), ("act1_elite", 0.05, False),
    ("boss_b", 0.95, True), ("boss_b", 0.96, False),
    ("act2_elite", 0.79, True), ("act2_elite", 0.80, False),
])
def test_target_gate_counts_first_and_mid_turn_searches(target, pwin, allowed):
    ctl = ab.TurnBeamController(max_searches_per_turn=2)
    baseline = dict(is_greedy=True, mean_pwin=0.5)
    arm = ab.BeamArm(ctl, lambda *_: ((), baseline, baseline), 0.05, 0.80,
                     target_pwin_hi={"act1_elite": 0.72, "boss_b": 0.96})
    root, draw = frame(), frame(drawn=1)
    ctl.observe(root, target, None, 0)
    for step, f in enumerate([root, draw]):
        if step:
            ctl.observe(f, target, root, Verb.PLAY_CARD)
        assert ctl.should_search(f)
        assert arm.choose(f, object(), (), np.zeros(3), None, 0, {"pwin": pwin}, step) == 0
    metrics = arm.metrics()
    assert metrics["turns_searched"] == int(allowed)
    assert metrics["searches_by_target"] == ({target: 2} if allowed else {})
    assert metrics["searches_by_idx"] == ({"1": 1, "2": 1} if allowed else {})


@pytest.mark.parametrize("spec", [
    "unknown=0.9", "act1_elite=0.72,act1_elite=0.8", "act1_elite", "act1_elite=not-a-number",
    "act1_elite=0.49", "act1_elite=0.50", "act1_elite=1.01", "act1_elite=nan", "boss_b=inf",
])
def test_cli_rejects_invalid_target_pwin_hi(tmp_path, capsys, spec):
    with pytest.raises(SystemExit) as error:
        ab.main(["--mode", "run", "--out", str(tmp_path), "--limit", "0",
                 "--pwin-lo", "0.5", "--target-pwin-hi", spec])
    assert error.value.code == 2 and "--target-pwin-hi" in capsys.readouterr().err


def test_cli_target_subset_and_threshold_map(tmp_path, monkeypatch):
    parsed = []
    monkeypatch.setattr(ab, "run_panel", parsed.append)
    args = ["--mode", "run", "--out", str(tmp_path)]
    assert ab.main(args) == 0
    assert parsed[0].targets == ("act1_boss", "act2_boss", "boss_b")
    assert parsed[0].target_pwin_hi == {} and parsed[0].max_searches_per_turn == 1
    assert ab.main([*args, "--targets", ",".join(ab.ALL_TARGETS),
                    "--target-pwin-hi", "act1_elite=0.72, boss_b=1.0"]) == 0
    assert parsed[1].targets == ab.ALL_TARGETS and len(parsed[1].targets) == 7
    assert parsed[1].target_pwin_hi == {"act1_elite": 0.72, "boss_b": 1.0}
    for invalid in ("act1_elite,act1_elite", "act4_elite"):
        with pytest.raises(SystemExit):
            ab.main([*args, "--targets", invalid])


def test_prefix_executes_on_combat_and_deterministic_card_select():
    ctl, root = entered()
    assert ctl.accept({"is_greedy": False, "seq": (1, 2, 1)}, 0.05)
    logits = np.zeros(3)
    assert ctl.next_action(root, 0, (), logits) == 1
    select = frame(Kind.CARD_SELECT, sub=CardSelectSub.HAND_DISCARD)
    ctl.observe(select, "boss_a", root, Verb.PLAY_CARD)
    assert not ctl.should_search(select)
    assert not ctl.saw_stoch_since_search
    assert ctl.next_action(select, 0, (), logits) == 2
    ctl.observe(root, "boss_a", select, Verb.PLAY_CARD)
    assert ctl.next_action(root, 0, (), logits) == 1
    assert ctl.pending_seq == [] and ctl.prefix_aborts == 0


@pytest.mark.parametrize(("new_frame", "target"), [
    (frame(turn=2), "boss_a"), (frame(in_combat=0), None), (frame(boss="boss_b"), "boss_b"),
])
def test_turn_or_fight_boundary_discards_prefix_and_budget(new_frame, target):
    ctl, root = entered()
    ctl.accept({"is_greedy": False, "seq": (2, 1)}, 0.1)
    ctl.observe(new_frame, target, root, Verb.PLAY_CARD)
    assert ctl.pending_seq == [] and ctl.searches_in_round == 0
    assert ctl.pending_target == target and not ctl.saw_stoch_since_search
    assert ctl.should_search(new_frame) == (target is not None)
    assert ctl.next_action(new_frame, 0, (), np.zeros(3)) == 0


@pytest.mark.parametrize(("forced", "bans", "logits"), [
    (-1, (), [0, 0, 0]), (3, (), [0, 0, 0]), (1, (1,), [0, 0, 0]),
    (2, (), [0, 0, float("-inf")]), (1, (), [0, float("nan"), 0]),
])
def test_illegal_prefix_aborts_and_returns_greedy(forced, bans, logits):
    ctl, root = entered()
    ctl.accept({"is_greedy": False, "seq": (2, forced, 1)}, 0.2)
    ctl.next_action(root, 0, (), np.zeros(3))
    assert ctl.next_action(root, 0, bans, np.array(logits)) == 0
    assert ctl.prefix_aborts == 1 and not ctl.pending_seq
    assert not ctl.should_search(root)


@pytest.mark.parametrize("budget", [1, 2])
def test_search_budget_requires_a_new_reveal_in_same_turn(budget):
    ctl, root = entered(budget)
    deterministic = frame()
    ctl.observe(deterministic, "boss_a", root, Verb.PLAY_CARD)
    assert not ctl.saw_stoch_since_search and not ctl.should_search(deterministic)
    reveal = frame(Kind.CARD_SELECT, sub=CardSelectSub.CHOOSE_A_CARD)
    ctl.observe(reveal, "boss_a", deterministic, Verb.PLAY_CARD)
    assert ctl.saw_stoch_since_search and not ctl.should_search(reveal)
    ctl.observe(root, "boss_a", reveal, Verb.PLAY_CARD)
    assert ctl.should_search(root) == (budget == 2)
    if budget == 2:
        ctl.start_search()
        assert not ctl.saw_stoch_since_search
        draw = frame(drawn=1)
        ctl.observe(draw, "boss_a", root, Verb.PLAY_CARD)
        assert ctl.saw_stoch_since_search and not ctl.should_search(draw)


@pytest.mark.parametrize(("best", "dpwin"), [
    ({"seq": (1,), "is_greedy": True}, 0.1),
    ({"seq": (1,), "is_greedy": False}, 0.04999),
    ({"seq": (), "is_greedy": False}, 0.1),
])
def test_override_gates(best, dpwin):
    ctl, _ = entered()
    assert not ctl.accept(best, dpwin) and not ctl.pending_seq


@pytest.mark.parametrize(("a", "b", "p"), [
    (0, 0, 1.0), (10, 2, 2 * (1 + 12 + 66) / 4096), (6, 8, 2 * sum(comb(14, k) for k in range(7)) / 2**14),
])
def test_exact_mcnemar_p(a, b, p):
    assert ab.exact_mcnemar_p(a, b) == ab.exact_mcnemar_p(b, a) == p


def test_live_panel_and_reproducible_rebuild(tmp_path):
    dest = tmp_path / "panel.json"
    assert ab.main(["--mode", "make_panel", "--out", str(dest)]) == 0
    assert dest.read_bytes() == ab.DEFAULT_PANEL.read_bytes()
    panel = json.loads(dest.read_text())
    cases = panel.pop("cases")
    assert panel == {"name": "FOOL-live-beam-ab-200", "character": "FOOL", "ascension": 10,
                     "source": "private_fresh_stream", "disjoint_from": "FOOL-a10-dev1000"}
    assert [c["idx"] for c in cases] == list(range(200))
    seeds = {c["seed"] for c in cases}
    assert len(seeds) == 200 and all(re.fullmatch("[A-Z0-9]{12}", s) for s in seeds)
    assert seeds.isdisjoint(json.loads(ab.DEV_PANEL.read_text())["seeds"])


def test_panel_skips_dev_and_duplicate_seeds(monkeypatch):
    dev_seed = json.loads(ab.DEV_PANEL.read_text())["seeds"][0]
    candidates = iter((dev_seed, "A" * 12, "A" * 12, "B" * 12))
    monkeypatch.setattr(ab.et, "make_scout_seed", lambda _: next(candidates))
    assert [c["seed"] for c in ab.make_panel(2, 42)["cases"]] == ["A" * 12, "B" * 12]


def test_v2_panel_matches_rebuild_and_is_disjoint(tmp_path):
    dest = tmp_path / "panel.json"
    assert ab.main(["--mode", "make_panel", "--out", str(dest), "--n-seeds", "200",
                    "--seed-stream-init", "0x9C4E27A183B506D9", "--exclude-panel", str(ab.DEFAULT_PANEL)]) == 0
    assert dest.read_bytes() == ab.DEFAULT_PANEL.with_name("live_ab200_v2.json").read_bytes()
    panel = json.loads(dest.read_text())
    assert panel["disjoint_from"] == ["FOOL-a10-dev1000", "live_ab200"]
    assert [c["idx"] for c in panel["cases"]] == list(range(200))
    seeds = {c["seed"] for c in panel["cases"]}
    assert len(seeds) == 200 and all(re.fullmatch("[A-Z0-9]{12}", s) for s in seeds)
    assert seeds.isdisjoint(json.loads(ab.DEV_PANEL.read_text())["seeds"])
    assert seeds.isdisjoint(c["seed"] for c in json.loads(ab.DEFAULT_PANEL.read_text())["cases"])


def test_repeatable_exclude_panel_filters_seeds_and_cases(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("seeds.json", "cases.json", "out.json")]
    seed_panel, case_panel, out = paths
    ab.write_json(seed_panel, {"seeds": ["A" * 12]})
    ab.write_json(case_panel, {"cases": [{"seed": "B" * 12}]})
    candidates = iter([json.loads(ab.DEV_PANEL.read_text())["seeds"][0], "A" * 12, "B" * 12, "C" * 12])
    monkeypatch.setattr(ab.et, "make_scout_seed", lambda _: next(candidates))
    assert ab.main(["--mode", "make_panel", "--n-seeds", "1", "--out", str(out),
                    "--exclude-panel", str(seed_panel), "--exclude-panel", str(case_panel)]) == 0
    panel = json.loads(out.read_text())
    assert panel["cases"] == [{"idx": 0, "seed": "C" * 12}]
    assert panel["disjoint_from"] == ["FOOL-a10-dev1000", "seeds", "cases"]


def test_target_exit_hp_at_both_boss_boundaries():
    fights = ab.TargetFights()
    fights.observe(frame(hp=80), "boss_a")
    fights.observe(frame(boss="boss_b", hp=36), "boss_b")
    fights.observe(frame(boss="boss_b", hp=17, result=Result.WIN), None)
    assert fights.entry_hp == {"boss_a": 0.80, "boss_b": 0.36}
    assert fights.exit_hp == {"boss_a": 0.36, "boss_b": 0.17}
    assert fights.won == {"boss_a": True, "boss_b": True}

    fights = ab.TargetFights()
    fights.observe(frame(boss="act1_boss"), "act1_boss")
    fights.observe(frame(boss="act1_boss", in_combat=0, hp=54), None)
    fights.observe(frame(boss="act2_boss"), "act2_boss")
    fights.observe(frame(boss="act2_boss", result=Result.LOSS, in_combat=0, hp=0), None)
    assert fights.exit_hp == {"act1_boss": 0.54, "act2_boss": 0.0}
    assert fights.won == {"act1_boss": True, "act2_boss": False}


@pytest.mark.parametrize("scenario", ["override", "below_margin", "abort", "pwin_lo", "pwin_hi", "one_action"])
def test_paired_episodes_use_one_host_and_independent_player_histories(monkeypatch, scenario):
    seed = "ABC123DEF456"
    resets, trajectories, players, world_ids = [], [], [], []
    root = frame(n_actions=1 if scenario == "one_action" else 3)
    select = frame(Kind.CARD_SELECT, sub=CardSelectSub.HAND_DISCARD)
    boss_b = frame(boss="boss_b", hp=44)

    class Host:
        def reset_with(self, cmd):
            resets.append(cmd)
            trajectories.append([])
            return frame(boss="act2_boss", room=2)

        def step(self, action):
            actions = trajectories[-1]
            actions.append(action)
            if len(actions) <= 3:
                return (root, select, boss_b)[len(actions) - 1]
            return frame(boss="boss_b", result=Result.WIN if actions[2] == 2 else Result.LOSS)

    class Player:
        def __init__(self, ctx):
            self.cycle = SimpleNamespace(active_bans=())
            self.observed = self.recorded = 0
            players.append(self)

        def record(self, frame, sample, action):
            self.recorded += 1
            assert self.recorded == self.observed

        def fork(self):
            return SimpleNamespace(observed=self.observed, recorded=self.recorded)

    ctx = SimpleNamespace(tok=SimpleNamespace(vocab=None), flags=0, room_names=("Unknown", "Boss", "Elite"))
    host = Host()

    def decide(c, items):
        assert c is ctx and len(items) == 1
        f, p = items[0]
        p.observed += 1
        pwin = {"pwin_lo": 0.05, "pwin_hi": 0.96}.get(scenario, 0.50)
        return [0], [np.zeros(f.n_actions)], [None], [{"pwin": pwin}]

    def trace(c, h, f, pre, world, turn, asc, listener, path, tags, depth):
        assert c is ctx and h is host and f is root and pre.observed == pre.recorded == 1
        world_ids.append(world)
        if scenario == "abort":
            raise ab.et._ChildAbortedError("child timed out")
        return (0, 0), (0, 0)

    def score(c, h, f, pre, finalists, worlds, turn, asc, listener, path, tags):
        world_ids.extend(worlds)
        return [{"is_greedy": True, "mean_pwin": 0.50, "mean_value": 0.5, "seq": ()},
                {"is_greedy": False, "mean_pwin": 0.54 if scenario == "below_margin" else 0.75,
                 "mean_value": 0.6, "seq": (0, 2), "stop_reason": "end_turn"}]

    monkeypatch.setattr(ab.et, "Player", Player)
    monkeypatch.setattr(ab.et, "decide_with_heads", decide)
    monkeypatch.setattr(ab, "parse_lineup", lambda *_: (2,))
    monkeypatch.setattr(ab, "_trace_greedy_turn", trace)
    monkeypatch.setattr(ab, "beam_expand_turn", lambda *a, **kw: [])
    monkeypatch.setattr(ab, "score_finalists_next_turn", score)
    args = SimpleNamespace(targets=("boss_a",), dpwin_thresh=0.05, pwin_lo=0.05, pwin_hi=0.96,
                           width=4, branch_k=3, max_depth=8, k_leaf_worlds=6, max_searches_per_turn=1)
    pair = ab.run_pair(ctx, host, {"idx": 7, "seed": seed}, None, "", [0], args)
    assert len(resets) == 2 and resets[0] == resets[1]
    assert len(players) == 2 and all(p.recorded == 4 for p in players)
    assert trajectories[0] == [0, 0, 0, 0]
    g, b = pair["greedy"], pair["beam"]
    assert not pair["zero_override_mismatch"]
    assert g["death_stage"] == "boss_b" and g["act"] == 3 and g["room"] == "Boss"
    assert g["decisions"] == b["decisions"] == 4
    assert g["target_exit_hp"] == b["target_exit_hp"] == {"boss_a": 0.44}
    expected_searches = int(scenario in ("override", "below_margin", "abort"))
    assert pair["target_pwin_hi"] == {} and pair["max_searches_per_turn"] == 1
    assert g["target_fights"] == b["target_fights"] == [
        dict(target="boss_a", combats_won=12, entry_hp=0.75, exit_hp=0.44, won=True)]
    assert b["searches_by_idx"] == ({"1": 1} if expected_searches else {})
    assert b["turns_searched"] == expected_searches
    assert b["searches_by_target"] == ({"boss_a": 1} if expected_searches else {})
    stream = ab.SeedStream(7301947 + 7 * 4999)
    n_worlds = 1 if scenario == "abort" else 7 * expected_searches
    assert world_ids == [stream.next() for _ in range(n_worlds)]
    if scenario == "override":
        assert trajectories[1] == [0, 0, 2, 0] and b["death_stage"] == "won"
        assert b["overrides_count"] == 1
        event, = b["overrides"]
        assert event == dict(target="boss_a", turn=1, step=1, search_idx=1, cur_pwin=0.5, dpwin=0.25,
                             dval=0.1, greedy_leaf_pwin=0.5, beam_leaf_pwin=0.75, beam_seq_len=2,
                             greedy_seq_len=2, first_diff_idx=1, best_stop_reason="end_turn", beam_s=event["beam_s"])
        assert 0 <= event["beam_s"] <= b["beam_total_s"]
    else:
        assert trajectories[0] == trajectories[1] and b["overrides_count"] == 0
    assert b["aborts"] == len(b["abort_events"]) == int(scenario == "abort")
    if b["aborts"]:
        assert b["abort_events"][0]["error"] == "child timed out"


def test_summary_of_paired_outcomes_and_cli(tmp_path, capsys):
    def arm(win, stage, exit_hp, seconds):
        reached = exit_hp is not None
        target_won = reached and exit_hp > 0
        return {"win": win, "death_stage": stage, "seconds": seconds,
                "target_entry_hp": {"boss_a": 0.7} if reached else {},
                "target_won": {"boss_a": target_won} if reached else {},
                "target_exit_hp": {"boss_a": exit_hp} if reached else {}}

    specs = [
        (False, True, "boss_b", 0.2, 0.5, 2),
        (True, False, "won", 0.4, 0.0, 1),
        (False, True, "act2_monster", None, 0.9, 0),
        (True, True, "won", 0.5, 0.4, 1),
        (False, False, "act1_elite", None, None, 0),
    ]
    pairs = []
    for i, (gw, bw, stage, g_hp, b_hp, overrides) in enumerate(specs):
        greedy = arm(gw, stage, g_hp, 10)
        beam = arm(bw, "won" if bw else "boss_a", b_hp, 15)
        searches = overrides + int(i == 2)
        beam.update(overrides_count=overrides, overrides=[{"target": "boss_a"}] * overrides,
                    searches_by_target={"boss_a": searches}, aborts=int(i == 2),
                    prefix_aborts=int(i == 1), beam_total_s=searches * 2)
        pair = {"idx": i, "targets": ["boss_a", "act1_boss"], "beam": beam, "greedy": greedy,
                "zero_override_mismatch": not overrides and gw != bw}
        pairs.append(pair)
        ab.write_json(tmp_path / f"pair-{i:03d}.json", pair)
    s = ab.summarize_ab(pairs)
    assert ab.main(["--mode", "summarize", "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "ab_summary.json").read_text()) == s
    assert "wins 2 -> 3" in capsys.readouterr().out
    assert (s["n_pairs"], s["rescued"], s["hurt"], s["both_win"], s["both_loss"]) == (5, 2, 1, 1, 1)
    assert (s["greedy_wr_pct"], s["beam_wr_pct"], s["lift_pp"]) == (40, 60, 20)
    se = np.std([100, -100, 100, 0, 0], ddof=1) / np.sqrt(5)
    assert s["paired_se_pp"] == pytest.approx(se)
    assert s["paired_ci95_pp"] == pytest.approx([20 - 1.96 * se, 20 + 1.96 * se])
    assert (s["zero_override_pairs"], s["zero_override_mismatches"]) == (2, 1)
    assert (s["overridden_pairs"], s["overridden_rescued"], s["overridden_hurt"]) == (3, 1, 1)
    assert s["by_target"]["boss_a"] == dict(pairs_reached=4, pairs_searched=4, pairs_overridden=3, total_overrides=4,
                                           rescued=1, hurt=1, both_won_exit_hp_delta_pp=pytest.approx(10))
    assert s["by_target"]["act1_boss"]["both_won_exit_hp_delta_pp"] is None
    assert s["by_greedy_death_stage"]["won"] == dict(pairs=2, rescued=0, hurt=1)
    assert s["by_greedy_death_stage"]["boss_b"] == dict(pairs=1, rescued=1, hurt=0)
    assert s["timing"] == dict(mean_greedy_s=10, mean_beam_s=15, mean_beam_overhead_s=5, mean_beam_s_per_search=2,
                               total_searches=5, total_overrides=4, total_aborts=1, total_prefix_aborts=1)
    assert ab.summarize_ab([])["paired_ci95_pp"] == [None, None]
    assert ab.summarize_ab(pairs[:1])["paired_se_pp"] is None


def summary_pair(greedy_win, beam_win, searches, override_indices, target="act1_elite"):
    def arm(win):
        return dict(win=win, death_stage="won" if win else target, seconds=1, target_entry_hp={target: 0.8},
                    target_won={target: True}, target_exit_hp={target: 0.5})

    greedy, beam = arm(greedy_win), arm(beam_win)
    beam.update(searches_by_idx=searches, searches_by_target={target: sum(searches.values())},
                turns_searched=searches.get("1", 0), overrides_count=len(override_indices),
                overrides=[dict(target=target, search_idx=idx) for idx in override_indices],
                aborts=0, prefix_aborts=0, beam_total_s=0)
    return dict(greedy=greedy, beam=beam, targets=[target], zero_override_mismatch=False)


def test_summary_by_search_idx_separates_mixed_and_exclusive_pairs(tmp_path, capsys):
    legacy = summary_pair(True, False, {"1": 2}, [1])
    del legacy["beam"]["searches_by_idx"]
    pairs = [
        summary_pair(False, True, {"1": 3, "2": 2}, [2, 2]),
        summary_pair(True, False, {"1": 1, "2": 1}, [2]),
        summary_pair(False, True, {"1": 2, "2": 1}, [1, 2]),
        legacy,
        summary_pair(True, True, {"1": 1, "2": 1, "3": 1}, []),
    ]
    for i, pair in enumerate(pairs):
        ab.write_json(tmp_path / f"pair-{i}.json", pair)
    assert ab.main(["--mode", "summarize", "--out", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert output.index("act1_elite") < output.index("search_idx 1") < output.index("search_idx 2")
    rows = json.loads((tmp_path / "ab_summary.json").read_text())["by_search_idx"]
    assert rows == {
        "1": dict(total_searches=9, total_overrides=2, pairs_overridden=2, rescued=1, hurt=1,
                  only_this_idx_pairs=1, only_this_idx_rescued=0, only_this_idx_hurt=1),
        "2": dict(total_searches=5, total_overrides=4, pairs_overridden=3, rescued=2, hurt=1,
                  only_this_idx_pairs=2, only_this_idx_rescued=1, only_this_idx_hurt=1),
        "3": dict(total_searches=1, total_overrides=0, pairs_overridden=0, rescued=0, hurt=0,
                  only_this_idx_pairs=0, only_this_idx_rescued=0, only_this_idx_hurt=0),
    }


def test_summary_matches_elite_exit_hp_by_fight_across_runs():
    def fight(combats, hp, won=True, target="act1_elite"):
        return dict(target=target, combats_won=combats, entry_hp=0.8, exit_hp=hp, won=won)

    pair = summary_pair(False, True, {"1": 1}, [1])
    pair["greedy"]["target_fights"] = [fight(3, 0.5), fight(4, 0.3), fight(9, 0), fight(10, 0.5),
                                       fight(11, 0.8), fight(12, 0.4)]
    pair["beam"]["target_fights"] = [fight(4, 0.6), fight(3, 0.4), fight(9, 0, won=False), fight(10, None),
                                     fight(11, 0.1, target="act2_elite"), fight(13, 0.1)]
    single = summary_pair(True, True, {}, [])
    single["greedy"]["target_fights"] = [fight(5, 0.5)]
    single["beam"]["target_fights"] = [fight(5, 0.9)]
    # Three matched wins across two pairs, with deltas of -10, +30 and +40 pp.
    row = ab.summarize_ab([pair, single])["by_target"]["act1_elite"]
    assert row["both_won_exit_hp_delta_pp"] == pytest.approx(20)
    single["beam"]["target_fights"] = [fight(6, 0.9)]
    assert ab.summarize_ab([single])["by_target"]["act1_elite"]["both_won_exit_hp_delta_pp"] is None


def test_summarize_original_live_ab200_records():
    directory = ROOT / "runs/live_ab200"
    paths = sorted(directory.glob("pair-*.json"))
    if not paths:
        pytest.skip("archived live_ab200 pairs unavailable")
    summary = ab.summarize_ab([json.loads(p.read_text()) for p in paths])
    assert list(summary["by_search_idx"]) == ["1"]
    first = summary["by_search_idx"]["1"]
    assert first["total_searches"] == summary["timing"]["total_searches"]
    assert first["total_overrides"] == summary["timing"]["total_overrides"]
    assert first["only_this_idx_pairs"] == summary["overridden_pairs"]
    if len(paths) == 200:
        assert (summary["greedy_wins"], summary["beam_wins"], summary["rescued"], summary["hurt"]) == (164, 170, 8, 2)
        saved = directory / "ab_summary.json"
        if saved.is_file():
            previous = json.loads(saved.read_text())
            assert {key: summary[key] for key in previous} == previous


def test_exclusive_claim_release_and_existing_seed_validation(tmp_path):
    dest = tmp_path / "pair-007.json"
    with ab.claim_case(dest, "ABC", 0, True) as first:
        assert first
        with ab.claim_case(dest, "ABC", 1, True) as second:
            assert not second
        ab.write_json(dest, {"seed": "ABC"})
    assert list(tmp_path.iterdir()) == [dest]
    for claim in (False, True):
        with ab.claim_case(dest, "ABC", 1, claim) as again:
            assert not again
        with pytest.raises(ValueError, match="seed DEF"), ab.claim_case(dest, "DEF", 1, claim):
            pass


def test_run_resumes_completed_shard_with_global_limit(tmp_path):
    cases = json.loads(ab.DEFAULT_PANEL.read_text())["cases"]
    args = ["--mode", "run", "--out", str(tmp_path), "--shard", "1", "--shards", "2", "--limit", "2"]
    ab.write_json(tmp_path / "pair-001.json", {"seed": cases[1]["seed"]})
    assert ab.main(args) == 0
    assert len(list(tmp_path.iterdir())) == 1
    ab.write_json(tmp_path / "pair-000.json", {"seed": "WRONG"})
    with pytest.raises(ValueError, match="does not match panel seed"):
        ab.main([*args, "--claim"])


@pytest.mark.parametrize("enable_elites", [False, True])
def test_run_cli_publishes_and_resumes_two_pairs(tmp_path, monkeypatch, enable_elites):
    from unittest.mock import MagicMock

    cases = json.loads(ab.DEFAULT_PANEL.read_text())["cases"][:2]
    elite = frame(boss="act1_boss", room=2)
    terminal = frame(boss="act1_boss", room=2, in_combat=0, result=Result.LOSS, hp=0)
    host = MagicMock()
    host.reset_with.return_value = elite
    # The final beam episode takes one extra decision with zero overrides.
    host.step.side_effect = [terminal, terminal, terminal, elite, terminal]
    ctx = SimpleNamespace(tok=SimpleNamespace(vocab=None), flags=0, room_names=("None", "Boss", "Elite"),
                          policy=MagicMock())
    context_factory = MagicMock(return_value=ctx)
    host_factory = MagicMock(return_value=host)
    monkeypatch.setattr(ab, "make_context", context_factory)
    monkeypatch.setattr(ab.et, "real_host_spec", lambda _: None)
    monkeypatch.setattr(ab.et, "make_search_host", host_factory)
    monkeypatch.setattr(ab.socket, "socket", MagicMock())
    monkeypatch.setattr(ab, "parse_lineup", lambda *_: (2,))
    monkeypatch.setattr(ab.et, "Player", lambda _: SimpleNamespace(cycle=SimpleNamespace(active_bans=()),
                                                                  record=lambda *_: None, fork=object))
    monkeypatch.setattr(ab.et, "decide_with_heads", lambda *_: ([0], [np.zeros(3)], [None], [{"pwin": 0.5}]))
    args = ["--mode", "run", "--limit", "2", "--claim", "--shard", "1", "--shards", "6",
            "--no-graphs", "--out", str(tmp_path)]
    if enable_elites:
        args += ["--targets", "act1_elite", "--target-pwin-hi", "act1_elite=0.5", "--max-searches-per-turn", "2"]
    assert ab.main(args) == ab.main(args) == 0
    files = sorted(tmp_path.iterdir())
    assert [f.name for f in files] == ["pair-000.json", "pair-001.json"]
    pairs = [json.loads(f.read_text()) for f in files]
    assert [p["seed"] for p in pairs] == [c["seed"] for c in cases]
    assert [p["zero_override_mismatch"] for p in pairs] == [False, True]
    assert all(p["greedy"]["death_stage"] == "act1_elite" for p in pairs)
    for pair in pairs:
        assert pair["target_pwin_hi"] == ({"act1_elite": 0.5} if enable_elites else {})
        assert pair["max_searches_per_turn"] == (2 if enable_elites else 1)
        expected = [dict(target="act1_elite", combats_won=10, entry_hp=0.75, exit_hp=0.0, won=False)]
        assert pair["greedy"]["target_fights"] == pair["beam"]["target_fights"] == (expected if enable_elites else [])
    assert host.reset_with.call_count == 4
    context_factory.assert_called_once()
    assert context_factory.call_args.kwargs == {"max_graphs": 1 << 20, "use_graphs": False}
    host_factory.assert_called_once()
    host.close.assert_called_once()
    ctx.policy.close.assert_called_once()
    assert ab.main(["--mode", "summarize", "--out", str(tmp_path)]) == 0
    s = json.loads((tmp_path / "ab_summary.json").read_text())
    assert (s["n_pairs"], s["zero_override_pairs"], s["zero_override_mismatches"]) == (2, 2, 1)


@pytest.mark.parametrize(("scope", "stop", "stage1", "k2_dpwin", "k2_t", "calls", "accept"), [
    ("stoch_only", "end_turn", 0.05, 0.0, 0, 0, True),
    ("stoch_only", "fight_won", 0.05, 0.0, 0, 0, True),
    ("stoch_only", "lethal", 0.05, 0.0, 0, 0, True),
    ("stoch_only", "end_turn", 0.04, 0.50, 99, 0, False),
    ("stoch_only", "stoch:choose_a_card", 0.04, 0.05, 1.5, 1, True),
    ("stoch_only", "stoch:card_drawn", 0.20, 0.04999, 99, 1, False),
    ("stoch_only", "stoch:choose_a_card", 0.20, 0.05, 1.499, 1, False),
    ("stoch_only", "stoch:card_drawn", 0.03999, 0.50, 99, 0, False),
    ("stoch_only", "max_depth", 0.04, 0.05, 99, 1, True),
    ("all", "end_turn", 0.20, 0.01, 99, 1, False),
    ("all", "fight_won", 0.04, 0.05, 1.5, 1, True),
])
def test_live_confirmation_gate(scope, stop, stage1, k2_dpwin, k2_t, calls, accept):
    from unittest.mock import Mock

    root, pre = frame(), object()
    baseline = dict(is_greedy=True, seq=(), mean_pwin=0.0, mean_value=0.1)
    best = dict(is_greedy=False, seq=(1,), stop_reason=stop, mean_pwin=stage1, mean_value=0.2)
    result = dict(dpwin=k2_dpwin, t=k2_t, confirm_s=0.2)
    confirm = Mock(return_value=result)
    opt = ab.BeamV3Options(confirm_worlds=16, confirm_scope=scope, confirm_trigger=0.04)
    arm = ab.BeamArm(ab.TurnBeamController(), Mock(return_value=((0,), baseline, best, False)),
                     0.05, 0.96, options=opt, confirm=confirm)
    arm.controller.observe(root, "boss_a", None, 0)
    assert arm.choose(root, pre, (), np.zeros(3), None, 0, {"pwin": 0.5}, 0) == int(accept)
    stats = arm.metrics()
    assert stats["confirm_calls"] == confirm.call_count == calls
    assert stats["confirm_rejected"] == int(calls and not accept)
    assert stats["overrides_count"] == int(accept) and stats["aborts"] == 0
    if calls:
        confirm.assert_called_once_with(root, pre, baseline, best)
    if accept:
        event, = stats["overrides"]
        assert event["wide_used"] is False and event["dpwin"] == stage1
        assert event.get("confirm") == (result if calls else None)


@pytest.mark.parametrize(("seq", "is_greedy", "pwin", "aborts"), [
    ((1,), False, 0.06, 0),  # Above the v2 margin but below the configured trigger.
    ((), False, 0.25, 0), ((1,), True, 0.25, 0), ((1,), False, 0.25, 1),
])
def test_required_confirmation_falls_back_to_greedy(seq, is_greedy, pwin, aborts):
    from unittest.mock import Mock

    opt = ab.BeamV3Options(confirm_worlds=16, confirm_scope="all", confirm_trigger=0.1)
    confirm = Mock(side_effect=ab.et._ChildAbortedError("confirm child timed out"))
    best = dict(seq=seq, is_greedy=is_greedy, stop_reason="end_turn", mean_pwin=pwin)
    arm = ab.BeamArm(ab.TurnBeamController(), Mock(return_value=((0,), {"mean_pwin": 0.0}, best, False)),
                     0.05, 0.96, options=opt, confirm=confirm)
    root = frame()
    arm.controller.observe(root, "boss_a", None, 0)
    assert arm.choose(root, object(), (), np.zeros(3), None, 0, {"pwin": 0.5}, 0) == 0
    metrics = arm.metrics()
    assert metrics["confirm_calls"] == confirm.call_count == metrics["aborts"] == aborts
    assert metrics["confirm_rejected"] == metrics["overrides_count"] == 0 and not arm.controller.pending_seq


@pytest.mark.parametrize(("wide_targets", "hi", "pwin", "wide"), [
    ("boss_a,boss_b", 0.6, 0.5999, True), ("boss_a", 0.6, 0.6, False),
    ("boss_b", 0.6, 0.2, False), ("", 0.6, 0.2, False), ("boss_a", 0.0, 0.2, False),
])
def test_live_search_uses_selected_width_and_disjoint_worlds(monkeypatch, tmp_path, wide_targets, hi, pwin, wide):
    from unittest.mock import MagicMock

    # Exercise the CLI and a full pair down to the rollout boundary.
    parsed = []
    monkeypatch.setattr(ab, "run_panel", parsed.append)
    assert ab.main(["--mode", "run", "--out", str(tmp_path), "--targets", "boss_a", "--leaf-turns", "2",
                    "--confirm-worlds", "16", "--confirm-dpwin", "0.06", "--confirm-t", "2",
                    "--confirm-scope", "all", "--wide-targets", wide_targets, "--wide-pwin-hi", str(hi),
                    "--confirm-leaf-turns", "1" if wide else "0"]) == 0
    args, = parsed
    ctx = SimpleNamespace(tok=SimpleNamespace(vocab=None), flags=0, room_names=("None", "Boss", "Elite"))
    host = MagicMock()
    root = frame()
    host.reset_with.return_value = root
    host.step.return_value = frame(result=Result.WIN)
    monkeypatch.setattr(ab, "parse_lineup", lambda *_: (2,))
    monkeypatch.setattr(ab.et, "Player", MagicMock())
    monkeypatch.setattr(ab.et, "decide_with_heads", lambda *_: ([0], [np.zeros(3)], [None], [{"pwin": pwin}]))
    trace = MagicMock(return_value=((0,), (0,)))
    expand = MagicMock(return_value=[dict(seq=()), dict(seq=(1,))])
    baseline = dict(seq=(), is_greedy=True, mean_pwin=0.5, mean_value=0.5)
    best = dict(seq=(1,), is_greedy=False, mean_pwin=0.625, mean_value=0.75, stop_reason="end_turn")
    score = MagicMock(return_value=[baseline, best])
    confirm = MagicMock(return_value=dict(dpwin=0.06, t=2.0, confirm_s=0.3))
    for name, func in [("_trace_greedy_turn", trace), ("beam_expand_turn", expand),
                       ("score_finalists_next_turn", score), ("confirm_best_vs_greedy", confirm)]:
        monkeypatch.setattr(ab, name, func)
    pair = ab.run_pair(ctx, host, {"idx": 5, "seed": "ABC123DEF456"}, None, "", [0], args)
    assert [c.args[0] for c in host.step.call_args_list] == [0, 1]
    assert expand.call_args.kwargs == (dict(width=6, branch_k=4, max_depth=10, max_finalists=8) if wide
                                       else dict(width=4, branch_k=3, max_depth=8, max_finalists=6))
    assert trace.call_args.args[-1] == expand.call_args.kwargs["max_depth"]
    assert score.call_args.kwargs == {"leaf_turns": 2}
    assert confirm.call_args.kwargs == {"leaf_turns": 1 if wide else 2}
    assert confirm.call_args.args[4:6] == (baseline, best)
    seeds = [trace.call_args.args[4], *score.call_args.args[5], *confirm.call_args.args[6]]
    stream = ab.SeedStream(7301947 + 5 * 4999)
    assert seeds == [stream.next() for _ in range(23)] and len(set(seeds)) == 23
    assert {k: pair[k] for k in ("leaf_turns", "confirm_worlds", "confirm_scope", "confirm_dpwin",
                                 "confirm_t", "wide_targets", "wide_pwin_hi")} == dict(
        leaf_turns=2, confirm_worlds=16, confirm_scope="all", confirm_dpwin=0.06,
        confirm_t=2, wide_targets=args.wide_targets, wide_pwin_hi=hi)
    beam = pair["beam"]
    assert beam["wide_searches"] == int(wide) and beam["overrides"][0]["wide_used"] is wide
    assert beam["confirm_calls"] == 1 and beam["confirm_rejected"] == 0 and beam["confirm_total_s"] >= 0
    assert beam["overrides"][0]["confirm"] == confirm.return_value


def test_new_summary_metrics_across_mixed_records():
    legacy = summary_pair(False, True, {"1": 1}, [1])
    new = summary_pair(True, True, {"1": 3}, [1])
    new["beam"].update(confirm_calls=3, confirm_rejected=2, wide_searches=1)
    s = ab.summarize_ab([legacy, new])
    assert (s["timing"]["confirm_calls"], s["timing"]["confirm_rejected"], s["timing"]["wide_searches"]) == (3, 2, 1)
    assert "confirm calls 3, rejected 2 | wide searches 1" in ab.format_summary(s)
    assert "confirm" not in ab.format_summary(ab.summarize_ab([legacy]))


@pytest.mark.parametrize(("run", "include_search_idx"), [("live_ab200", False), ("live_ab200_v2", True)])
def test_archived_ab_summaries_byte_for_byte(run, include_search_idx):
    directory = ROOT / "runs" / run
    records = [json.loads(p.read_text()) for p in sorted(directory.glob("pair-*.json"))]
    assert len(records) == 200
    summary = ab.summarize_ab(records, include_search_idx=include_search_idx)
    assert (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode() == (directory / "ab_summary.json").read_bytes()
