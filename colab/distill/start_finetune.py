"""Run distill_finetune.py detached in the bootstrapped Colab kernel (`colab exec -f`); output in DISTILL_FT_OUT.

Env: DISTILL_DATA (collection folders, comma-separated), DISTILL_FT_OUT, DISTILL_FT_ARGS (extra arguments, one string).
Writes DISTILL_FT_OUT/finetune.out (log), report.json and distilled.pt.
"""
import os
from pathlib import Path
import shlex
import subprocess
import sys

BUNDLE = Path("/content/distill")
PY = Path(os.environ.get("REPO", "/content/spirenet")) / "py"
out = Path(os.environ["DISTILL_FT_OUT"])
data = [d for d in os.environ["DISTILL_DATA"].split(",") if d]
out.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, "-u", str(BUNDLE / "distill_finetune.py"), "--data", *data, "--out", str(out),
       *shlex.split(os.environ.get("DISTILL_FT_ARGS", ""))]
with (out / "finetune.out").open("ab") as f:
    p = subprocess.Popen(cmd, cwd=PY, env=dict(os.environ, PYTHONPATH=str(PY), PYTHONUNBUFFERED="1"), stdout=f,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
print(f"finetune pid {p.pid} -> {out}: {' '.join(cmd[3:])}", flush=True)
