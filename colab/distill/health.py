"""One line on how a distillation collection is doing, for polling (the fields watch.sh reads, plus record counts)."""
import json
import os
from pathlib import Path
import subprocess

out = Path(os.environ["AB_OUT"])
records = [json.loads(f.read_text()) for f in out.glob("pair-*.json")]
beams = [r["beam"] for r in records]
failures = (out / "failures.jsonl").read_text().count("\n") if (out / "failures.jsonl").exists() else 0
log = (out / "logs" / "supervisor.out").read_text() if (out / "logs" / "supervisor.out").exists() else ""
shard_mb = sum(f.stat().st_size for f in out.glob("shards/*/*.pt")) / 2 ** 20


def alive(pattern):
    return int(subprocess.run(["pgrep", "-fc", pattern], capture_output=True, text=True).stdout.strip() or 0)


def total(kind):
    return sum(r["counts"][kind] for r in records)


gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                     text=True).stdout.split()
print("HEALTH done", len(records), "sup", alive("supervise.py"), "workers", alive("collect_worker.py --mode"),
      "gpu", gpu[0] if gpu else "?", "load", round(os.getloadavg()[0], 1),
      "starts", log.count(" started (pid"), "errors", log.count(" failed with exit code"), "failures", failures,
      "aborts", sum(b["aborts"] for b in beams), "prefix", sum(b["prefix_aborts"] for b in beams),
      "mismatch", 0, "overrides", sum(b["overrides_count"] for b in beams),
      "corrections", total("corrections"), "agreements", total("agreements"), "anchors", total("anchors"),
      "shard_mb", round(shard_mb, 1), "| " + (log.strip().splitlines() or ["-"])[-1])
