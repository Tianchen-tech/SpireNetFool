"""Generate deterministic development panels for 06_diag_and_probe from runs/dev1000."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha_key(salt: str, seed: str) -> bytes:
    return hashlib.sha256(f"{salt}/{seed}".encode()).digest()


def build_panels(root: Path) -> dict[str, dict]:
    dev_path = root / "runs/dev1000/a20261206-180957/p0of1/games.jsonl"
    base_panel = json.loads((root / "runs/FOOL-a10-dev1000.json").read_text())
    rows = [json.loads(line) for line in dev_path.read_text().splitlines()]
    assert len(rows) == 1000
    by_seed = {r["seed"]: r for r in rows}
    expected = base_panel["seeds"]
    assert set(expected) == set(by_seed)

    losses = [r for r in rows if not r["win"]]
    wins = [r for r in rows if r["win"]]
    assert len(losses) == 166 and len(wins) == 834

    # 1. diag_trace300: ALL 166 losses + 134 uniformly hashed wins, interleaved cleanly
    wins_134 = sorted(wins, key=lambda r: _sha_key("diag-trace-win-v1", r["seed"]))[:134]
    losses_ord = sorted(losses, key=lambda r: _sha_key("diag-trace-loss-v1", r["seed"]))
    interleaved: list[dict] = []
    i = j = 0
    while i < len(losses_ord) or j < len(wins_134):
        if i < len(losses_ord):
            interleaved.append(losses_ord[i])
            i += 1
        if j < len(wins_134):
            interleaved.append(wins_134[j])
            j += 1
    diag_trace300 = {
        "name": "FOOL-diag-trace-300",
        "seeds": [r["seed"] for r in interleaved],
        "lineups": ["FOOL"],
        "ascensions": [10],
        "source": "FOOL-a10-dev1000",
        "n_losses_dev1000": len(losses_ord),
        "n_wins_dev1000": len(wins_134),
        "pop_losses_dev1000": len(losses),
        "pop_wins_dev1000": len(wins),
        "dev1000_win": {r["seed"]: bool(r["win"]) for r in interleaved},
    }

    # 2. plan_ab160: 160 unbiased seeds from dev1000 (standard habit_eval panel)
    unbiased_160 = sorted(expected, key=lambda s: _sha_key("plan-ab-v1", s))[:160]
    plan_ab160 = {
        "name": "FOOL-plan-ab-160",
        "seeds": unbiased_160,
        "lineups": ["FOOL"],
        "ascensions": [10],
        "source": "FOOL-a10-dev1000",
        "sampling": "first 160 by SHA256('plan-ab-v1/' + seed); no outcome filtering",
        "dev1000_wins": sum(by_seed[s]["win"] for s in unbiased_160),
    }

    # 3. late_oracle24: 24 losing seeds reaching Act 3 floor 44..47 card reward with >=2 distinct cards
    late_loss_cases = []
    for r in losses:
        offers = [
            e for e in r["card_reward_offers"]
            if e["act"] == 3 and 44 <= e["floor"] < 48 and len(set(e["cards"])) >= 2
        ]
        if offers:
            first = offers[0]
            late_loss_cases.append({
                "seed": r["seed"],
                "floor": first["floor"],
                "visible_cards": first["cards"],
                "died_floor": r["floor"],
                "enemies": r["enemies"],
            })
    late_loss_cases.sort(key=lambda c: _sha_key("late-oracle-v1", c["seed"]))
    late_oracle24 = {
        "name": "FOOL-late-oracle-24",
        "character": "FOOL",
        "ascension": 10,
        "source": "FOOL-a10-dev1000 (losing runs with floor 44..47 card reward)",
        "total_eligible_losses": len(late_loss_cases),
        "cases": late_loss_cases[:24],
    }

    # 4. macro_1step64: 64 unbiased seeds from dev1000 for 1-step deterministic macro lookahead A/B
    unbiased_64 = sorted(expected, key=lambda s: _sha_key("macro-1step-v1", s))[:64]
    macro_1step64 = {
        "name": "FOOL-macro-1step-64",
        "character": "FOOL",
        "ascension": 10,
        "source": "FOOL-a10-dev1000",
        "sampling": "first 64 by SHA256('macro-1step-v1/' + seed); no outcome filtering",
        "dev1000_wins": sum(by_seed[s]["win"] for s in unbiased_64),
        "cases": [{"seed": s, "dev1000_win": bool(by_seed[s]["win"])} for s in unbiased_64],
    }

    return {
        "diag_trace300.json": diag_trace300,
        "plan_ab160.json": plan_ab160,
        "late_oracle24.json": late_oracle24,
        "macro_1step64.json": macro_1step64,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "search/panels"
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = build_panels(root)
    for name, obj in panels.items():
        dest = out_dir / name
        dest.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        n = len(obj.get("seeds") or obj.get("cases", []))
        extra = ""
        if "dev1000_wins" in obj:
            extra = f" (dev1000 wins: {obj['dev1000_wins']}/{n})"
        elif "total_eligible_losses" in obj:
            extra = f" (from {obj['total_eligible_losses']} eligible losses)"
        print(f"wrote {dest}: n={n}{extra}")


if __name__ == "__main__":
    main()
