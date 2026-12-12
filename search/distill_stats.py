"""Summarize distillation collections from their game records alone (no shards needed):

    python distill_stats.py DIR [DIR ...]

Games, wins, time per game, beam counters, records per kind, corrections by fight, plan position and confirmation, and
the shard size per game when the shards are there.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import statistics
import sys


def summarize(dirs: list[Path]) -> dict:
    games = [json.loads(p.read_text()) for d in dirs for p in sorted(Path(d).glob("pair-*.json"))]
    if not games:
        raise ValueError("no games")
    beams = [g["beam"] for g in games]
    records = [m for g in games for m in g["records"]]
    corr = [m for m in records if m["kind"] == "corrections"]
    shard_bytes = sum(f.stat().st_size for d in dirs for f in Path(d).glob("shards/*/*.pt"))
    seconds = [b["seconds"] for b in beams]
    return {
        "games": len(games), "wins": sum(b["win"] for b in beams),
        "seconds_per_game": {"mean": round(statistics.mean(seconds), 1), "max": round(max(seconds), 1)},
        "decisions_per_game": round(statistics.mean(b["decisions"] for b in beams), 1),
        "searches": sum(sum(b["searches_by_target"].values()) for b in beams),
        "overrides": sum(b["overrides_count"] for b in beams),
        "confirm_calls": sum(b.get("confirm_calls", 0) for b in beams),
        "confirm_rejected": sum(b.get("confirm_rejected", 0) for b in beams),
        "prefix_aborts": sum(b["prefix_aborts"] for b in beams), "aborts": sum(b["aborts"] for b in beams),
        "records": dict(Counter(m["kind"] for m in records)),
        "corrections": {
            "by_fight": dict(Counter(m["target"] for m in corr).most_common()),
            "first_diff": sum(bool(m["first_diff"]) for m in corr),
            "plan_pos": dict(sorted(Counter(m["plan_pos"] for m in corr).items())),
            "with_confirm": sum("confirm_dpwin" in m.get("plan", {}) for m in corr),
            "games_with_any": sum(any(m["kind"] == "corrections" for m in g["records"]) for g in games),
            "p_beam_action_median": round(statistics.median(m["p_action"] for m in corr), 4) if corr else None,
            "verbs": dict(Counter(m["verb"] for m in corr).most_common()),
        },
        "shard_mb_per_game": round(shard_bytes / 2 ** 20 / len(games), 2) if shard_bytes else None,
    }


if __name__ == "__main__":
    print(json.dumps(summarize([Path(a) for a in sys.argv[1:]]), indent=2))
