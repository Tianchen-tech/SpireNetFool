"""Build the 40-seed panels of the turn-beam rank audits from the dev1000 per-game results.

Each panel takes 40 games of the dev1000 greedy run, losses and wins, each ordered by SHA256('beam-rank-v1/' + seed),
and alternates them (loss, win, loss, ...); normally 20 + 20. boss_b_rank40.json (built by GPT/Gemini on 2026-12-07)
follows this rule and is rebuilt here as a check. Added 2026-12-08:

* boss_a_rank40: losses = all 15 games lost at act-3 Boss A + the first 5 lost at Boss B (Boss A's HP carries
  into Boss B); wins = won games that entered Boss A below 80% HP (only 15 entered below 75%).
* act1_rank40: losses = games lost at the act-1 boss (39); wins = won games that entered it below 75% HP.

Added 2026-12-09:

* act2_rank40: losses = all 15 games lost at the act-2 boss; wins = the first 25 won games that entered it below
  75% HP. Pairs alternate while the losses last; the last 10 cases are wins.

Usage: python search/make_rank_panels.py [--check]   (--check: only compare with the files on disk)
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "runs/dev1000/a20261206-180957/p0of1/games.jsonl"
PANELS = ROOT / "search/panels"
# index of each boss fight in games.jsonl's boss_start_team_hp (entry HP fraction per boss fight reached)
BOSS_INDEX = {"act1_boss": 0, "act2_boss": 1, "boss_a": 2, "boss_b": 3}


def _key(seed: str) -> str:
    return sha256(("beam-rank-v1/" + seed).encode()).hexdigest()


def _lost_at(r: dict[str, Any]) -> str | None:
    """The boss fight a lost game ended in (None for a win or a loss outside a boss fight)."""
    if r["win"] or r["room"] != "Boss":
        return None
    return {1: "act1_boss", 2: "act2_boss", 3: "boss_a", 4: "boss_b"}[len(r["boss_start_team_hp"])]


def _case(r: dict[str, Any], stratum: str, target: str) -> dict[str, Any]:
    hp = round(r["boss_start_team_hp"][BOSS_INDEX[target]], 4)
    if target == "boss_b":  # the 2026-12-07 layout
        return {"seed": r["seed"], "stratum": stratum, "dev1000_win": r["win"], "dev1000_boss_b_hp": hp,
                "dev1000_enemies": None if r["win"] else r["enemies"]}
    return {"seed": r["seed"], "stratum": stratum, "dev1000_win": r["win"], "dev1000_target_hp": hp,
            "dev1000_lost_at": _lost_at(r), "dev1000_enemies": None if r["win"] else r["enemies"]}


def _panel(name: str, target: str, sampling: str, losses: list[dict[str, Any]], wins: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(losses) + len(wins) == 40 and len(losses) <= len(wins), (name, len(losses), len(wins))
    cases = [c for pair in zip(losses, wins) for c in (_case(pair[0], "loss", target), _case(pair[1], "win_lowhp", target))]
    cases += [_case(r, "win_lowhp", target) for r in wins[len(losses):]]
    assert len({c["seed"] for c in cases}) == 40
    head = {"name": name, "character": "FOOL", "ascension": 10, "source": "FOOL-a10-dev1000", "sampling": sampling}
    if target != "boss_b":
        head["target"] = target
    return {**head, "cases": cases}


def build(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_key = sorted(rows, key=lambda r: _key(r["seed"]))
    won = [r for r in by_key if r["win"]]
    out: dict[str, dict[str, Any]] = {}

    out["boss_b_rank40.json"] = _panel(
        "FOOL-boss-b-beam-rank-40", "boss_b",
        "20 Boss-B losses + 20 Boss-B wins with entry_hp < 0.75, interleaved by SHA256('beam-rank-v1/' + seed)",
        [r for r in by_key if _lost_at(r) == "boss_b"][:20],
        [r for r in won if r["boss_start_team_hp"][3] < 0.75][:20],
    )
    lost_a = [r for r in by_key if _lost_at(r) == "boss_a"]
    lost_b = [r for r in by_key if _lost_at(r) == "boss_b"]
    assert len(lost_a) == 15, len(lost_a)
    losses_a = sorted(lost_a + lost_b[:5], key=lambda r: _key(r["seed"]))
    out["boss_a_rank40.json"] = _panel(
        "FOOL-boss-a-beam-rank-40", "boss_a",
        "losses: all 15 games lost at act-3 Boss A + the first 5 lost at Boss B; wins: won games with Boss-A "
        "entry_hp < 0.80; each ordered by SHA256('beam-rank-v1/' + seed), 20 + 20 alternating",
        losses_a,
        [r for r in won if r["boss_start_team_hp"][2] < 0.80][:20],
    )
    out["act1_rank40.json"] = _panel(
        "FOOL-act1-boss-beam-rank-40", "act1_boss",
        "losses: games lost at the act-1 boss; wins: won games with act-1 boss entry_hp < 0.75; each ordered by "
        "SHA256('beam-rank-v1/' + seed), first 20 + 20 alternating",
        [r for r in by_key if _lost_at(r) == "act1_boss"][:20],
        [r for r in won if r["boss_start_team_hp"][0] < 0.75][:20],
    )
    lost_2 = [r for r in by_key if _lost_at(r) == "act2_boss"]
    assert len(lost_2) == 15, len(lost_2)
    out["act2_rank40.json"] = _panel(
        "FOOL-act2-boss-beam-rank-40", "act2_boss",
        "losses: all 15 games lost at the act-2 boss; wins: won games with act-2 boss entry_hp < 0.75; each ordered "
        "by SHA256('beam-rank-v1/' + seed), 15 + 15 alternating, then the next 10 wins",
        lost_2,
        [r for r in won if r["boss_start_team_hp"][1] < 0.75][:25],
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="only compare with the panels on disk")
    args = ap.parse_args()
    rows = [json.loads(line) for line in GAMES.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1000
    for fname, panel in build(rows).items():
        path = PANELS / fname
        if path.exists():
            same = json.loads(path.read_text(encoding="utf-8")) == panel
            print(f"{fname}: {'same as on disk' if same else 'DIFFERS from disk'}")
            if not same and fname == "boss_b_rank40.json":
                raise SystemExit("boss_b_rank40.json is not reproduced: the rule above is wrong")
            if same or args.check:
                continue
        elif args.check:
            print(f"{fname}: missing")
            continue
        path.write_text(json.dumps(panel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{fname}: written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
