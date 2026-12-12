"""Audit the largest combat-turn drop in recorded P(win), separately for winners and losers."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median


def audit(path):
    groups = defaultdict(list)
    seen = set()
    with gzip.open(path, "rt") as src:
        for line in src:
            run = json.loads(line)
            if run["seed"] in seen:
                raise ValueError("Duplicate seed")
            seen.add(run["seed"])
            steps = run["steps"]
            turns = defaultdict(list)
            for i, step in enumerate(steps):
                if not step[6]:
                    continue
                successor = steps[i+1] if i+1 < len(steps) else None
                next_p = successor[13] if successor else float(run["win"])
                floor, bosses, round_id = step[2], step[8], step[7]
                boundary = (not successor or not successor[6] or successor[2] != floor or successor[7] != round_id)
                turns[floor,bosses,round_id].append((next_p-step[13], step[19], step[3], boundary, step[1]+1))
            worst = min(turns.values(), key=lambda actions: sum(a[0] for a in actions))
            delta, verb, room, boundary, act = min(worst, key=lambda a: a[0])
            groups["wins" if run["win"] else "losses"].append((sum(a[0] for a in worst),verb,room,boundary,act))
    report = {}
    for key, records in groups.items():
        cliffs = [r for r in records if r[0] <= -.20]
        report[key] = {"runs":len(records),"cliffs":len(cliffs), "median_worst_delta":median(r[0] for r in records),
                       "largest_step_ends_turn_or_fight":sum(r[3] for r in cliffs),
                       "boss":sum(r[2]==5 for r in cliffs),"elite":sum(r[2]==4 for r in cliffs),
                       "monster":sum(r[2]==3 for r in cliffs),
                       "largest_step_verb":dict(Counter(r[1] for r in cliffs))}
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces",type=Path)
    print(json.dumps(audit(parser.parse_args().traces),indent=2))
