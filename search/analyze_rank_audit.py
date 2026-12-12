"""Read a turn-beam rank audit (seed-*.json from turn_beam_probe.py) and print what decides it.

* the pre-registered decision rule (turns with dpwin >= 0.05: seed-clustered det_prefix lift > 0 with t >= 2, no
  clear harm in the win stratum), plus the same statistic at other dpwin thresholds;
* for whole-game (GAME-mode) verification also the target fight itself: fight won, HP right after it;
* a rough whole-game worth per 1000 dev games: the det_prefix lift of each seed's first verified turn with
  dpwin >= 0.05 (later turns of a seed are not independent of it), averaged per stratum (for Boss A per sub-stratum:
  lost at Boss A / lost at Boss B), times how many dev1000 games that stratum stands for. Games outside the sampled
  strata count as 0, which is optimistic where the beam could harm them.

Usage: python search/analyze_rank_audit.py RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import statistics as st
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "runs/dev1000/a20261206-180957/p0of1/games.jsonl"
BOSS_INDEX = {"act1_boss": 0, "act2_boss": 1, "boss_a": 2, "boss_b": 3}


def _lost_at(r: dict[str, Any]) -> str | None:
    if r["win"] or r["room"] != "Boss":
        return None
    return {1: "act1_boss", 2: "act2_boss", 3: "boss_a", 4: "boss_b"}[len(r["boss_start_team_hp"])]


def _mst(x: list[float]) -> tuple[float, float, float]:
    if not x:
        return float("nan"), float("nan"), float("nan")
    m = st.mean(x)
    if len(x) < 2:
        return m, float("nan"), float("nan")
    se = st.stdev(x) / math.sqrt(len(x))
    return m, se, (m / se if se > 0 else float("nan"))


def _row(label: str, turns: list[dict[str, Any]]) -> str:
    if not turns:
        return f"{label:>12}: n=0"
    d = [t["verify"]["lift_det_prefix"] for t in turns]
    per_seed: dict[str, list[float]] = defaultdict(list)
    for t in turns:
        per_seed[t["seed"]].append(t["verify"]["lift_det_prefix"])
    sm = [st.mean(v) for v in per_seed.values()]
    m, se, tt = _mst(d)
    cm, cse, ct = _mst(sm)
    s = (f"{label:>12}: n={len(d):3d} seeds={len(sm):2d} | det {100*m:+6.2f}pp t {tt:+5.2f} | seed-clustered "
         f"{100*cm:+6.2f}pp se {100*cse:5.2f} t {ct:+5.2f} seeds +/0/- {sum(x > 0 for x in sm)}/"
         f"{sum(x == 0 for x in sm)}/{sum(x < 0 for x in sm)}")
    f = [t["verify"]["lift_first_step"] for t in turns if "lift_first_step" in t["verify"]]
    if f:
        fm, _, ft = _mst(f)
        s += f" | first_step {100*fm:+6.2f}pp t {ft:+5.2f}"
    if all("det_prefix_fight_won" in t["verify"] for t in turns):
        fw = [st.mean(t["verify"]["det_prefix_fight_won"]) - st.mean(t["verify"]["greedy_fight_won"]) for t in turns]
        hp = [st.mean(t["verify"]["det_prefix_fight_hp"]) - st.mean(t["verify"]["greedy_fight_hp"]) for t in turns]
        wm, _, wt = _mst(fw)
        hm, _, ht = _mst(hp)
        s += f" | fight won {100*wm:+5.2f}pp t {wt:+5.2f}, HP after {100*hm:+5.2f}pp t {ht:+5.2f}"
    return s


def analyze(run: Path, rows: list[dict[str, Any]]) -> None:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run.glob("seed-*.json"))]
    if not recs:
        print(f"{run}: no seed files")
        return
    target = recs[0].get("target", "boss_b")
    reached = "reached_boss_b" if target == "boss_b" else "reached_target"
    by_seed = {r["seed"]: r for r in rows}
    turns = [dict(t, seed=r["seed"], stratum=r["stratum"]) for r in recs for t in r["turns"] if "aborted" not in t]
    ver = [t for t in turns if "verify" in t]
    secs = [r["seconds"] for r in recs]
    vs = [t["verify"]["verify_s"] for t in ver]
    print(f"=== {run.name}: target {target}, seeds {len(recs)}, reached {sum(bool(r[reached]) for r in recs)}, "
          f"parity with dev1000 {sum(r['greedy_win'] == r['dev1000_win'] for r in recs)}/{len(recs)}, "
          f"searched turns {len(turns)}, beam differs {sum(t['beam_chosen_differs'] for t in turns)}, verified "
          f"{len(ver)}, aborts {sum(r['aborts'] for r in recs)}")
    print(f"    time: {st.mean(secs):.0f} s per seed (max {max(secs):.0f}), verify {st.mean(vs) if vs else 0:.0f} s per "
          f"verified turn, greedy win rate on verify worlds {st.mean(t['verify']['greedy_wr'] for t in ver) if ver else 0:.3f}")
    for th in (0.002, 0.02, 0.05, 0.10):
        print(_row(f">={th}", [t for t in ver if t["dpwin"] >= th]))
    print(_row("<0.05", [t for t in ver if t["dpwin"] < 0.05]))
    for s in ("loss", "win_lowhp"):
        print(_row(f"{s} >=0.05", [t for t in ver if t["dpwin"] >= 0.05 and t["stratum"] == s]))
    if target == "boss_a":
        for la in ("boss_a", "boss_b"):
            sel = [t for t in ver if t["dpwin"] >= 0.05 and _lost_at(by_seed[t["seed"]]) == la]
            print(_row(f"lost@{la[-1].upper()}", sel))
    if len(ver) >= 3:
        x = [t["dpwin"] for t in ver]
        y = [t["verify"]["lift_det_prefix"] for t in ver]
        if st.pstdev(x) > 0 and st.pstdev(y) > 0:
            print(f"    pearson(dpwin, verified det lift) = {st.correlation(x, y):+.3f}")

    # Rule (pre-registered)
    sel = [t for t in ver if t["dpwin"] >= 0.05]
    per_seed: dict[str, list[float]] = defaultdict(list)
    for t in sel:
        per_seed[t["seed"]].append(t["verify"]["lift_det_prefix"])
    cm, _, ct = _mst([st.mean(v) for v in per_seed.values()])
    win_sm = [st.mean(v) for k, v in per_seed.items() if by_seed[k]["win"]]
    wm, _, wt = _mst(win_sm)
    ok = bool(sel) and cm > 0 and ct >= 2
    harm = bool(win_sm) and wm < 0 and wt <= -2
    print(f"    RULE: seed-clustered lift {100*cm:+.2f}pp t {ct:+.2f} -> lift_ok={ok}; win stratum {100*wm:+.2f}pp "
          f"t {wt:+.2f} -> clear harm={harm}; INCLUDE={ok and not harm}")

    # Whole-game worth (rough)
    idx = BOSS_INDEX[target]
    reach = [r for r in rows if len(r["boss_start_team_hp"]) > idx]
    pops: dict[str, int] = {}
    first: dict[str, list[float]] = defaultdict(list)
    win_cut = 0.80 if target == "boss_a" else 0.75
    for r in recs:
        g = by_seed[r["seed"]]
        key = r["stratum"] if target != "boss_a" or r["stratum"] != "loss" else f"loss@{_lost_at(g)}"
        trig = [t for t in r["turns"] if "verify" in t and t["dpwin"] >= 0.05]
        first[key].append(trig[0]["verify"]["lift_det_prefix"] if trig else 0.0)
    for key in first:
        if key == "win_lowhp":
            pops[key] = sum(r["win"] and r["boss_start_team_hp"][idx] < win_cut for r in reach)
        elif key.startswith("loss@"):
            pops[key] = sum(_lost_at(r) == key[5:] for r in rows)
        else:
            pops[key] = sum(_lost_at(r) == target for r in rows)
    total = 0.0
    parts = []
    for key, v in sorted(first.items()):
        m = st.mean(v)
        total += pops[key] * m
        parts.append(f"{key}: {len(v)} seeds, first-trigger lift {100*m:+.1f}pp x {pops[key]} games")
    print("    worth: " + "; ".join(parts) + f" -> {total:+.1f} wins per 1000 games ({total/10:+.2f} pp; "
          f"other games that reach the fight counted as 0)")


def main() -> int:
    rows = [json.loads(x) for x in GAMES.read_text(encoding="utf-8").splitlines() if x.strip()]
    for arg in sys.argv[1:]:
        analyze(Path(arg), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
