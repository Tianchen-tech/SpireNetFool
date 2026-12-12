"""Summarize the paired A/B results and pack the run directories for download."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

BUNDLE = Path("/content/beam_ab")
PY = Path(os.environ.get("REPO", "/content/spirenet")) / "py"
PIDS = Path("/content/runs/beam_ab_pids.json")
outs = sorted({Path(p["out"]) for p in json.loads(PIDS.read_text())})
for out in outs:
    res = subprocess.run([sys.executable, str(BUNDLE / "live_beam_ab.py"), "--mode", "summarize", "--out", str(out)],
                         cwd=PY, env=dict(os.environ, PYTHONPATH=str(PY)), check=True, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.stderr:
        print(res.stderr, end="", flush=True)

archive = Path("/content/beam_ab_done.tar.gz")
with tarfile.open(archive, "w:gz") as tf:
    for out in outs:
        tf.add(out, arcname=out.name,
               filter=lambda ti: None if ti.isdir() and Path(ti.name).name.startswith("tmp-") else ti)
    tf.add(PIDS, arcname=PIDS.name)
print(archive, archive.stat().st_size, "bytes")
