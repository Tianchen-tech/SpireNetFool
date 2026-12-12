"""Show progress for all local v3 ablations, or the run selected by ABL_NAME."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path[:0] = ["/content/beam_v3", str(Path(os.environ.get("REPO", "/content/spirenet")) / "py")]
from turn_beam_probe import summarize_rank_audit

root = Path("/content/runs/beam_v3")
for manifest in sorted(root.glob("*/ablation.json")):
    out = manifest.parent
    if os.environ.get("ABL_NAME") and out.name != os.environ["ABL_NAME"]:
        continue
    info = json.loads(manifest.read_text())
    records = [json.loads(p.read_text()) for p in sorted(out.glob("seed-*.json"))]
    s = summarize_rank_audit(records)
    print(f"{out.name} | {len(records)}/{info['n_cases']} seeds | {s['total_turns_verified']} verified turns "
          f"| {s['total_aborts']} aborts")
    for label, row in s.get("verified_by_confirm", {}).items():
        print(f"  {label} | {row['n']} turns | seed lift {row.get('det_prefix_seed_lift_pp', 'n/a')} pp")
    for w in info["workers"]:
        try:
            cmd = Path(f"/proc/{w['pid']}/cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            cmd = []
        alive = os.fsencode(out) in cmd
        print(f"  worker {w['worker']} pid {w['pid']} {'alive' if alive else 'exited'}")
for cmd in (["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv"],
            ["uptime"], ["free", "-h"]):
    print(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip())
