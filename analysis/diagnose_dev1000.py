"""Diagnose the completed Fool development panel. Run from the project root."""
import json
from collections import Counter
from math import comb
from pathlib import Path
from statistics import median


def load_panel():
    run = Path("runs/dev1000")
    expected = json.loads(Path("runs/FOOL-a10-dev1000.json").read_text())["seeds"]
    detail = {}
    episodes = {}
    for pattern, dest in (("games.jsonl", detail), ("*.episodes.jsonl", episodes)):
        for path in sorted(run.rglob(pattern)):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                assert row["seed"] not in dest, f"Duplicate seed in {path}"
                dest[row["seed"]] = row
    assert len(expected) == len(set(expected)) == 1000
    assert set(expected) == detail.keys() == episodes.keys()
    for seed in expected:
        row, ep = detail[seed], episodes[seed]
        assert row["lineup"] == ep["lineup"] == "FOOL" and row["ascension"] == ep["ascension"] == 10
        assert row["result"] == ep["result"] in {"win", "loss"}
        assert row["win"] == (ep["result"] == "win")
        assert row["floor"] == ep["floor"] and row["decisions"] == ep["decisions"]
        assert row["bosses_won"] == ep["bosses_won"]
        hp = row["boss_start_team_hp"]
        assert len(hp) == row["counts"].get("combats:Boss", 0) and all(0 <= h <= 1 for h in hp)
        assert len(hp) == row["bosses_won"] + int(row["room"] == "Boss" and not row["win"])
        assert row["act3_door_reached"] == (len(hp) >= 3)
        if row["act3_door_reached"]:
            assert row["act3_door_deck_size"] == len(row["act3_door_deck"])
    return [detail[seed] for seed in expected]


def outcomes(rows):
    return {"reached": len(rows), "run_losses": sum(not row["win"] for row in rows)}


def hp_bands(rows):
    return {label: outcomes([r for r in rows if lo <= r["boss_start_team_hp"][3] < hi])
            for label, lo, hi in (("<50%", 0, 0.5), ("50–<75%", 0.5, 0.75), ("75–100%", 0.75, 1.01))}


def fisher_exact(n, losses, present, losses_present):
    # Two-sided Fisher test. All table probabilities share the same denominator.
    weights = {x: comb(losses, x) * comb(n-losses, present-x)
               for x in range(max(0, present-(n-losses)), min(present, losses)+1)}
    return sum(w for w in weights.values() if w <= weights[losses_present]) / sum(weights.values())


def cards_at_door(rows):
    held = Counter(card for row in rows for card in set(row["act3_door_deck"]))
    n, losses = len(rows), sum(not row["win"] for row in rows)
    checks = []
    for card, total in held.items():
        if min(total, n-total) < 100:
            continue
        lost = sum(not row["win"] and card in row["act3_door_deck"] for row in rows)
        checks.append((fisher_exact(n, losses, total, lost), card, total, lost))
    checks.sort()
    m = len(checks)
    passing = max([0] + [i for i, (p, *_) in enumerate(checks, 1) if p <= 0.05*i/m])
    hits = []
    for p, card, total, lost in checks[:passing]:
        offered = [r for r in rows if any(e["floor"] < 48 and card in e["cards"] for e in r["card_reward_offers"])]
        picked = [r for r in offered if any(e["floor"] < 48 and e["picked"] == card for e in r["card_reward_offers"])]
        hits.append({"card": card, "p": p, "held": [lost,total], "absent": [losses-lost,n-total],
                     "runs_offered_before_floor48": len(offered), "runs_picked_when_offered": len(picked)})
    return {"cards_tested": m, "BH_5pct_hits": hits}


def diagnose(rows):
    door = [r for r in rows if r["act3_door_reached"]]
    final = [r for r in door if len(r["boss_start_team_hp"]) == 4]
    defeated = [r for r in rows if r["room"] == "Boss" and not r["win"]]
    stages = []
    for i in range(4):
        entered = [r for r in rows if len(r["boss_start_team_hp"]) > i]
        stages.append({"entered": len(entered), "died_here": sum(r["bosses_won"] == i for r in entered)})
    medians = {}
    for win, label in ((True, "won_final"), (False, "lost_final")):
        group = [r for r in final if r["win"] == win]
        hp = [r["boss_start_team_hp"] for r in group]
        medians[label] = {"hp_before_A": median(h[2] for h in hp), "hp_before_B": median(h[3] for h in hp),
                          "within_run_hp_drop": median(h[2]-h[3] for h in hp),
                          "deck_at_A": median(r["act3_door_deck_size"] for r in group)}
    return {"full_panel": outcomes(rows), "bosses_in_order": stages,
            "final_entry_hp": hp_bands(final), "medians": medians,
            "final_hp_by_original_panel_half": [hp_bands([r for r in group if len(r["boss_start_team_hp"]) == 4])
                                                for group in (rows[:500], rows[500:])],
            "started_A_at_least_75_then_B_below_50": outcomes([r for r in final
                    if r["boss_start_team_hp"][2] >= 0.75 and r["boss_start_team_hp"][3] < 0.50]),
            "potions_held_at_end_boss_deaths": dict(Counter(r["potions_held_at_end"] for r in defeated)),
            "act3_door_card_screen": cards_at_door(door)}


if __name__ == "__main__":
    print(json.dumps(diagnose(load_panel()), ensure_ascii=False, indent=2))
