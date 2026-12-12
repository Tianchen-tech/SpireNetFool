"""Unit checks for the final-boss intervention; run against the patched SpireNet tree."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from spire import final_boss_search as search


def make_search():
    obj = search.FinalBossSearch.__new__(search.FinalBossSearch)
    obj.boss = 9
    obj.gates = {}
    obj.emit = Mock()
    return obj


def frame(stage=3, turn=1):
    G = search.G
    return SimpleNamespace(gvals={G.IN_COMBAT: 1, G.ACT_INDEX: 2, G.BOSSES_WON: stage,
                                 G.ROOM_TYPE: 9, G.COMBAT_ROUND: turn, G.KIND: search.Kind.COMBAT},
                           n_actions=3, step_id=70)


def test_entry_threshold_stays_fixed_and_resets(monkeypatch):
    obj = make_search()
    env = SimpleNamespace(env_id=0, job=SimpleNamespace(seed="pilot"))
    hp = [75, 100]
    monkeypatch.setattr(search.et, "_seat0_hp_max", lambda _: hp)
    assert not obj.snapshot_needed(env, frame(stage=2))
    assert not obj.snapshot_needed(env, frame())
    hp[0] = 25
    assert not obj.snapshot_needed(env, frame(turn=2))
    obj.reset(0)
    assert obj.snapshot_needed(env, frame())
    hp[0] = 90
    assert obj.snapshot_needed(env, frame(turn=2))
    obj.gates[0][1].update([1, 2])
    assert not obj.snapshot_needed(env, frame(turn=3))


@pytest.mark.parametrize("confirmation,expected", [([0, 0, 0, 0], 0), ([1, 0, 1, 0], 1)])
def test_matched_worlds_and_independent_confirmation(monkeypatch, confirmation, expected):
    obj = make_search()
    host = Mock()
    obj.hosts = [host]
    obj.ctx, obj.listener, obj.path, obj.tag = None, None, "", [0]
    obj.worlds = search.SeedStream(9)
    obj.gates[0] = (True, set())
    env = SimpleNamespace(job=SimpleNamespace(seed="pilot"), env_id=0, cycle=SimpleNamespace(active_bans=()),
                          _pre_cyc=Mock(), _pre_hist=None)
    monkeypatch.setattr(search.et, "legal_action_stats", lambda *a: ([], 0.6, False, False, None))
    monkeypatch.setattr(search.et, "select_candidates", lambda *a: [{"row": k} for k in (0, 1, 2)])
    worlds = []
    def sample(ctx, h, f, player, rows, seeds, *args, **kwargs):
        worlds.append(seeds)
        values = [[0, 0, 0], [1, 1, 0], [1, 0, 0]] if len(worlds) == 1 else [[0]*4, confirmation]
        return {r: [{"score": v} for v in values[i]] for i, r in enumerate(rows)}
    monkeypatch.setattr(search.et, "eval_candidates_on_seeds", sample)
    assert obj.choose(env, frame(), [1, 0, -1], 0) == expected
    assert len(worlds) == 2 and len(set(worlds[0]+worlds[1])) == 7
    assert obj.gates[0][1] == {1}
    assert host.route.call_args.args == (host._sink,)
