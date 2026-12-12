"""Print fine-tune reports (distill_finetune.py's report.json) side by side:

    python distill_report.py RUN/finetune_*/report.json

One line per run and step: corrections where the network now picks the beam's action (train and held-out), mean
p(beam action), keep decisions whose top action changed, mean KL(base || new) and the largest change of P(win).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def line(name: str, row: dict) -> str:
    out = [f"{name:<22} step {row['step']:>4}"]
    for split in ("train", "held"):
        c, k = row[split]["corrections"], row[split]["keep"]
        p = "  -  " if c["p_target_mean"] is None else f"{c['p_target_mean']:.3f}"
        kl = "   -  " if k["kl_mean"] is None else f"{k['kl_mean']:.4f}"
        dp = "  -  " if k["dpwin_abs_max"] is None else f"{k['dpwin_abs_max']:.3f}"
        out.append(f"{split}: beam {c['hit']:>3}/{c['n']:<3} p {p}  flips {k['flips']:>3}/{k['n']:<4} KL {kl} "
                   f"dP(win) max {dp}")
    return " | ".join(out)


def main(paths: list[str]) -> None:
    for path in paths:
        report = json.loads(Path(path).read_text())
        name = Path(path).parent.name
        a = report["args"]
        print(f"{name}: scope {a['scope']}, lr {a['lr']}, steps {a['steps']}, keep {a['keep_coef']}, "
              f"value {a['value_coef']}, cap {a['target_cap']}; data {report['data']}; checks {report['checks']}")
        for row in report["curve"]:
            print("  " + line(name, row))


if __name__ == "__main__":
    main(sys.argv[1:])
