"""Check SpireNetFool results against the pinned development seed panel; list the seeds still to play.

    python3 -I audit_fool_panel.py <archive.tar.gz | results dir> <FOOL-a10-dev1000.json> [--first N]
        [--expect-argv argv.json] [--remaining <out panel.json>]

A shard is one habit_eval ``--out`` directory: ``<shard>/summary.json`` + ``<shard>/<panel>/<tag>.episodes.jsonl``
(habit_eval appends every finished game to the log as it ends; ``summary.json`` is written when the run ends).

- A finished shard (has ``summary.json``) must carry the expected evaluation settings and agree with its log.
- A shard without ``summary.json`` is a run whose runtime was lost. Its finished games count only with
  ``--expect-argv``: the habit_eval arguments the run script stored in ``argv.json`` next to the shard (all but
  ``--panel`` / ``--out``) must equal that list. A torn last line (the copy caught a write) is skipped.
- Games that ended in a host or protocol failure (or were cut off by a shutdown) are not counted: their seeds are
  played again by the next run. A game stopped at a decision/turn cap is final and is reported as an error.
- The same seed finished in two runs is accepted once if both records agree (a greedy game replays identically),
  and is an error otherwise.

Without ``--remaining`` every seed of the panel (or its first N) must be finished exactly once; prints the summary.
With ``--remaining`` writes a panel of the seeds not finished yet (in panel order; no file if none) and prints counts;
a results directory that does not exist yet or holds no logs means nothing is finished.
"""
import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path, PurePosixPath
import tarfile

REQUIRED_INFO = {"version": 255133, "mode": "greedy", "weights": "ema", "habit": "baseline",
                 "rules_mode": "free", "reset_flags": 134216475, "plan_fixed": 0, "commit_select": True}
FINISHED = ("win", "loss")
CAPPED = ("decision_cap", "turn_cap", "truncated", "pile_cap")  # final, but the evaluation must not have any
SAME_GAME = ("result", "floor", "act", "room", "decisions")


def read_source(source):
    """{relative POSIX path: bytes} of every file under a results directory or in a .tar.gz archive (macOS
    AppleDouble ``._*`` companions, which a Mac's tar adds, are skipped)."""
    source = Path(source)
    if source.is_dir():
        files = {PurePosixPath(p.relative_to(source).as_posix()): p.read_bytes()
                 for p in sorted(source.rglob("*")) if p.is_file()}
    else:
        with tarfile.open(source, "r:gz") as tar:
            files = {PurePosixPath(m.name): tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    return {n: data for n, data in files.items() if not n.name.startswith("._")}


def parse_log(name, data, finished):
    """Rows of an episode log; a torn last line is tolerated only in the log of an interrupted run."""
    lines = data.decode("utf-8").split("\n")
    rows, torn = [], 0
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if finished or i != len(lines) - 1:
                raise ValueError(f"Unreadable line {i + 1} in {name}")
            torn = 1
    return rows, torn


def collect(files, expect_argv):
    """Counted rows of every shard plus bookkeeping."""
    logs = sorted(n for n in files if n.name.endswith(".episodes.jsonl"))
    shards = {}
    for name in logs:
        shard = name.parent.parent
        if shard in shards:
            raise ValueError(f"Two episode logs in one shard: {shard}")
        shards[shard] = name
    orphans = [n for n in files if n.name == "summary.json" and n.parent not in shards]
    if orphans:
        raise ValueError(f"Shard summaries without an episode log: {[str(n) for n in orphans]}")
    rows = []
    stats = Counter(dict.fromkeys(("finished_shards", "partial_shards", "interrupted_shards", "not_counted",
                                   "torn_lines"), 0))
    for shard, name in sorted(shards.items()):
        summary_name = shard / "summary.json"
        finished = summary_name in files
        episodes, torn = parse_log(name, files[name], finished)
        stats["torn_lines"] += torn
        argv_name = shard.parent / "argv.json"
        if argv_name in files and expect_argv is not None and json.loads(files[argv_name]) != expect_argv:
            raise ValueError(f"{shard}: habit_eval arguments differ from --expect-argv")
        if finished:
            summary = json.loads(files[summary_name])
            if any(summary["info"].get(k) != v for k, v in REQUIRED_INFO.items()):
                raise ValueError(f"Unexpected evaluation settings in {shard}")
            played = [r for r in episodes if r["result"] != "shutdown"]
            totals = summary["summary"]["all"]
            failures = Counter(r["result"] for r in played if r["result"] not in FINISHED)
            if (len(played) != summary["games"] or totals["n"] != len(played)
                    or totals["wins"] != sum(r["result"] == "win" for r in played)
                    or dict(failures) != totals["failures"]
                    or summary["games_at_cap"] != sum(r["result"] == "decision_cap" for r in played)):
                raise ValueError(f"Summary disagrees with the episode log in {shard}")
            stats["finished_shards"] += 1
            stats["partial_shards"] += bool(summary["partial"])
        else:
            if expect_argv is None or argv_name not in files:
                raise ValueError(f"{shard} has no summary.json (interrupted run): needs its argv.json and "
                                 "--expect-argv")
            stats["interrupted_shards"] += 1
        for r in episodes:
            if r["result"] in FINISHED or r["result"] in CAPPED:
                rows.append(r)
            else:
                stats["not_counted"] += 1  # host/protocol failure or shutdown: the seed is played again
    return rows, stats


def merge(rows, seeds):
    """One row per seed; checks character, difficulty, model version and that every seed belongs to the panel."""
    allowed = set(seeds)
    by_seed, dupes = {}, 0
    for r in rows:
        if (r["seed"] not in allowed or r["lineup"] != "FOOL" or r["ascension"] != 10
                or r["version_first"] != 255133 or r["version_last"] != 255133):
            raise ValueError(f"Unexpected seed, character, difficulty or model version: {r['seed']}")
        old = by_seed.get(r["seed"])
        if old is None:
            by_seed[r["seed"]] = r
        elif all(old.get(k) == r.get(k) for k in SAME_GAME):
            dupes += 1
        else:
            raise ValueError(f"Seed {r['seed']} finished twice with different results")
    return by_seed, dupes


def wilson(wins, n, z=1.959963984540054):
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [center - half, center + half]


def audit(source, panel, count=1000, expect_argv=None, remaining=None):
    seeds = panel["seeds"]
    if len(seeds) != 1000 or len(set(seeds)) != 1000 or not 1 <= count <= 1000:
        raise ValueError("Expected a 1,000-seed development panel and a valid prefix length")
    expected = seeds[:count]
    files = read_source(source) if Path(source).exists() or remaining is None else {}
    rows, stats = collect(files, expect_argv)
    if remaining is None and not rows:
        raise ValueError("Missing episode logs")
    by_seed, dupes = merge(rows, expected)
    bookkeeping = {"duplicates_identical": dupes, **stats}
    if remaining is not None:
        todo = [s for s in expected if s not in by_seed]
        if todo:
            name = Path(remaining).stem
            Path(remaining).write_text(json.dumps(dict(panel, name=name, seeds=todo), indent=1))
        return {"done": len(by_seed), "remaining": len(todo), **bookkeeping}
    if len(by_seed) != count:
        raise ValueError(f"{count - len(by_seed)} of {count} seeds have no finished game")
    capped = sorted(s for s, r in by_seed.items() if r["result"] in CAPPED)
    if capped:
        raise ValueError(f"Games stopped at a cap (not a win or a loss): {capped}")
    games = [by_seed[s] for s in expected]
    losses = [r for r in games if r["result"] == "loss"]
    wins = count - len(losses)
    return {"games": count, "wins": wins, "losses": len(losses), "win_rate": wins / count,
            "wilson95": wilson(wins, count),
            "losses_by_act": dict(sorted(Counter(r["act"] + 1 for r in losses).items())),
            "losses_by_room": dict(Counter(r["room"] for r in losses).most_common()),
            "enemies_at_defeat": dict(Counter(" + ".join(sorted(r.get("enemies") or [])) or "(unknown)"
                                              for r in losses).most_common()),
            "mean_floor": sum(r["floor"] for r in games) / count,
            "decisions": sum(r["decisions"] for r in games),
            **bookkeeping}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="results directory or .tar.gz archive")
    parser.add_argument("panel", type=Path, help="pinned FOOL-a10-dev1000.json")
    parser.add_argument("--first", type=int, default=1000, help="only the panel's first N seeds (smoke tests)")
    parser.add_argument("--expect-argv", type=Path, help="argv.json of the habit_eval arguments every run must use")
    parser.add_argument("--remaining", type=Path, help="write a panel of the seeds not finished yet")
    args = parser.parse_args()
    expect = json.loads(args.expect_argv.read_text()) if args.expect_argv else None
    print(json.dumps(audit(args.source, json.loads(args.panel.read_text()), args.first, expect, args.remaining),
                     ensure_ascii=False, indent=2))
