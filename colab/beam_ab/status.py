"""Show live paired A/B outcomes, worker logs, and VM utilization."""
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path[:0] = ["/content/beam_ab", str(Path(os.environ.get("REPO", "/content/spirenet")) / "py")]
from live_beam_ab import format_summary, summarize_ab


def override_counts(rows):
    return ", ".join(f"{key}={row['total_overrides']}" for key, row in rows.items() if row["total_overrides"])


pids = json.loads(Path("/content/runs/beam_ab_pids.json").read_text())
for dirname in sorted({p["out"] for p in pids}):
    out = Path(dirname)
    workers = [p for p in pids if p["out"] == dirname]
    total = len(json.loads(Path(workers[0]["panel"]).read_text())["cases"])
    records = [json.loads(f.read_text()) for f in out.glob("pair-*.json")]
    summary = summarize_ab(records)
    print(f"{out.name} {len(records)}/{total} complete | {format_summary(summary)}")
    if summary["timing"]["total_overrides"]:
        print(f"  overrides by target {override_counts(summary['by_target'])} | "
              f"by search_idx {override_counts(summary['by_search_idx'])}")
    for worker in workers:
        try:
            state = Path(f"/proc/{worker['pid']}/stat").read_text().rsplit(") ", 1)[1][0]
        except FileNotFoundError:
            state = "X"
        log = out / "logs" / f"worker-{worker['worker']}.out"
        tail = ""
        if log.exists():
            with log.open(errors="replace") as f:
                tail = "".join(deque(f, maxlen=3)).rstrip()
        print(f"w{worker['worker']} pid={worker['pid']} {'exited' if state in 'ZX' else 'alive'} | {tail}")
for cmd in (["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            ["uptime"], ["free", "-g"]):
    print(subprocess.run(cmd, capture_output=True, text=True).stdout.strip())
count = subprocess.run(["pgrep", "-fc", "SpireHost"], capture_output=True, text=True)
print("SpireHost processes", count.stdout.strip())
