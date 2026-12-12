"""Summarize completed v3 panels and pack them for download. ABL_NAME selects a single ablation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

root = Path("/content/runs/beam_v3")
py = Path(os.environ.get("REPO", "/content/spirenet")) / "py"
outs = [p.parent for p in sorted(root.glob("*/ablation.json"))
        if not os.environ.get("ABL_NAME") or p.parent.name == os.environ["ABL_NAME"]]
if not outs:
    raise RuntimeError("No matching Beam v3 ablations")
for out in outs:
    n = json.loads((out / "ablation.json").read_text())["n_cases"]
    if {p.name for p in out.glob("seed-*.json")} != {f"seed-{i:02}.json" for i in range(n)}:
        raise RuntimeError(f"{out.name} has an incomplete panel")
    result = subprocess.run(
        [sys.executable, "-u", "/content/beam_v3/turn_beam_probe.py", "--mode", "summarize", "--out", str(out)],
        cwd=py, env=dict(os.environ, PYTHONPATH=str(py)), capture_output=True, text=True,
    )
    print(out.name, result.stdout, flush=True)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    result.check_returncode()

archive = Path("/content/beam_v3_ablation_done.tar.gz")
tmp = archive.with_suffix(".tmp")
with tarfile.open(tmp, "w:gz") as tf:
    for out in outs:
        tf.add(out, arcname=out.name, filter=lambda member: None if "/tmp-" in member.name else member)
tmp.replace(archive)
print(archive, archive.stat().st_size, "bytes")
