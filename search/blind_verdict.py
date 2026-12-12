"""Judge the Beam v2 blind run by the rule fixed before it started (README, 2026-12-10).

    python search/blind_verdict.py runs/blind1000 [more directories, if several machines shared the panel]

Pass = paired lift of at least +2 pp and two-sided exact McNemar p < 0.05, over the whole 1000-seed panel. Prints no win
counts while pairs are missing, unless every missing pair failed three times (listed in failures.jsonl).
"""
from collections import Counter
import json
from math import comb, sqrt
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CONFIG = {
    "targets": ["act1_elite", "act1_boss", "act2_elite", "act2_boss", "act3_elite", "boss_b"],
    "pwin_lo": 0.05, "pwin_hi": 0.96,
    "target_pwin_hi": {"act1_elite": 0.72, "act1_boss": 0.82, "act2_elite": 0.78, "act2_boss": 0.9,
                       "act3_elite": 0.82, "boss_b": 0.96},
    "max_searches_per_turn": 2,
}


def mcnemar_p(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def main(dirs):
    cases = json.loads((ROOT / "panels" / "blind1000.json").read_text())["cases"]
    failed = Counter()
    for f in (d / "failures.jsonl" for d in dirs):
        if f.exists():
            failed.update(json.loads(x)["seed"] for x in f.read_text().splitlines() if x.strip())
    records, missing, skipped, bad = [], [], [], []
    for c in cases:
        paths = [f for f in (d / f"pair-{c['idx']:03d}.json" for d in dirs) if f.exists()]
        if paths:
            r = json.loads(paths[0].read_text())
            if (r["idx"], r["seed"]) != (c["idx"], c["seed"]) or any(r[k] != v for k, v in CONFIG.items()):
                bad.append(c["idx"])
            records.append(r)
        else:
            (skipped if failed[c["seed"]] >= 3 else missing).append(c["idx"])
    print(f"records {len(records)} of {len(cases)}, missing {len(missing)}, skipped after 3 failures {skipped or 0}, "
          f"wrong seed or settings {bad or 0}")
    if missing or bad:
        print("No verdict: the panel is not complete.", "Missing:", missing[:20], "..." if len(missing) > 20 else "")
        return 1

    n = len(records)
    g = [bool(r["greedy"]["win"]) for r in records]
    b = [bool(r["beam"]["win"]) for r in records]
    rescued, hurt = sum(y > x for x, y in zip(g, b)), sum(x > y for x, y in zip(g, b))
    lift = (rescued - hurt) / n
    se = sqrt((rescued + hurt) / n - lift ** 2) / sqrt(n)
    p = mcnemar_p(rescued, hurt)
    print(f"greedy {sum(g)}/{n} = {sum(g) / n:.1%}, beam {sum(b)}/{n} = {sum(b) / n:.1%}")
    print(f"rescued {rescued}, hurt {hurt}, lift {lift * 100:+.2f} pp, 95% CI {100 * (lift - 1.96 * se):+.2f} to "
          f"{100 * (lift + 1.96 * se):+.2f}, exact McNemar p = {p:.4g}")
    print("VERDICT:", "PASS" if lift >= 0.02 and p < 0.05 else "FAIL", "(rule: lift >= +2 pp and p < 0.05)")

    print("\nBy the first overridden fight (each pair counted once):")
    first = Counter()
    for r, x, y in zip(records, g, b):
        o = r["beam"]["overrides"]
        key = o[0]["target"] if o else "no override"
        first[key, "pairs"] += 1
        first[key, "rescued"] += y > x
        first[key, "hurt"] += x > y
    for key in [*CONFIG["targets"], "no override"]:
        print(f"  {key:12} {first[key, 'pairs']:4} pairs  +{first[key, 'rescued']} / -{first[key, 'hurt']}")
    beams = [r["beam"] for r in records]
    print(f"turns searched {sum(x['turns_searched'] for x in beams)}, overrides {sum(x['overrides_count'] for x in beams)} "
          f"in {sum(x['overrides_count'] > 0 for x in beams)} pairs, aborts {sum(x['aborts'] for x in beams)}, "
          f"prefix aborts {sum(x['prefix_aborts'] for x in beams)}, "
          f"mismatch without override {sum(r['zero_override_mismatch'] for r in records)}")
    print("death stage greedy", dict(Counter(r["greedy"]["death_stage"] for r in records).most_common()))
    print("death stage beam  ", dict(Counter(r["beam"]["death_stage"] for r in records).most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main([Path(a) for a in sys.argv[1:]]))
