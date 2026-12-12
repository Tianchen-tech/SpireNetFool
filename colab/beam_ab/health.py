"""One line on how a supervised A/B run is doing, for polling. Prints no win counts: a blind run is judged once, at the end."""
import json
import os
from pathlib import Path
import subprocess

out = Path(os.environ["AB_OUT"])
records = [json.loads(f.read_text()) for f in out.glob("pair-*.json")]
beams = [r["beam"] for r in records]
failures = (out / "failures.jsonl").read_text().count("\n") if (out / "failures.jsonl").exists() else 0
log = (out / "logs" / "supervisor.out").read_text() if (out / "logs" / "supervisor.out").exists() else ""


def alive(pattern):
    return int(subprocess.run(["pgrep", "-fc", pattern], capture_output=True, text=True).stdout.strip() or 0)


gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                     text=True).stdout.split()
print("HEALTH done", len(records), "sup", alive("supervise.py"), "workers", alive("ab_worker.py"),
      "gpu", gpu[0] if gpu else "?", "load", round(os.getloadavg()[0], 1),
      "starts", log.count(" started (pid"), "errors", log.count(" failed with exit code"), "failures", failures,
      "aborts", sum(b["aborts"] for b in beams), "prefix", sum(b["prefix_aborts"] for b in beams),
      "mismatch", sum(r["zero_override_mismatch"] for r in records), "| " + (log.strip().splitlines() or ["-"])[-1])
