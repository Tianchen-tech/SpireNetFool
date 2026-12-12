"""Start supervise.py with the frozen Beam v2 settings, detached, in the bootstrapped Colab kernel (`colab exec -f`).

Settings (2026-12-10, the ones of runs/live_ab200_v2) are fixed here on purpose. Only these come from --env:
AB_PANEL (file in /content/beam_ab/panels), AB_OUT, AB_WORKERS, AB_PAIRS_PER_PROCESS and AB_MIN_FREE_GB (see
ab_worker.py), and AB_FIRST / AB_LAST to run only the panel pairs with that range of idx (two machines can share a panel that way).
"""
import json
import os
from pathlib import Path
import subprocess
import sys

V2 = [
    "--targets", "act1_elite,act1_boss,act2_elite,act2_boss,act3_elite,boss_b",
    "--dpwin-thresh", "0.05", "--pwin-lo", "0.05", "--pwin-hi", "0.96",
    "--target-pwin-hi", "act1_elite=0.72,act1_boss=0.82,act2_elite=0.78,act2_boss=0.90,act3_elite=0.82,boss_b=0.96",
    "--width", "4", "--branch-k", "3", "--max-depth", "8", "--k-leaf-worlds", "6", "--max-searches-per-turn", "2",
]
BUNDLE = Path("/content/beam_ab")
PY = Path(os.environ.get("REPO", "/content/spirenet")) / "py"
panel = BUNDLE / "panels" / os.environ["AB_PANEL"]
out = Path(os.environ["AB_OUT"])

if Path("/proc/self/cgroup").read_text().strip() != "0::/":
    raise RuntimeError("Run colab/cli_bootstrap.py in this kernel first")
running = subprocess.run(["pgrep", "-f", "supervise.py|live_beam_ab|ab_worker.py"], capture_output=True, text=True)
if running.stdout.strip():
    raise RuntimeError(f"Already running: {running.stdout.split()}")
first, last = int(os.environ.get("AB_FIRST") or 0), int(os.environ.get("AB_LAST") or 10 ** 9)
data = json.loads(panel.read_text())
data["cases"] = [c for c in data["cases"] if first <= c["idx"] <= last]
panel = panel.with_name(f"{panel.stem}.{first}-{last}.json")
panel.write_text(json.dumps(data))
if not subprocess.run(["pgrep", "-f", "nvidia-cuda-mps"], capture_output=True).stdout:
    # NVIDIA's multi-process service: the workers' GPU work overlaps instead of taking turns (about a third faster)
    subprocess.run(["nvidia-cuda-mps-control", "-d"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=30)
(out / "logs").mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, "-u", str(BUNDLE / "supervise.py"), "--workers", os.environ.get("AB_WORKERS", "3"),
       "--panel", str(panel), "--out", str(out), "--", *V2]
env = dict(os.environ, PYTHONPATH=str(PY), PYTHONUNBUFFERED="1",
           AB_PAIRS_PER_PROCESS=os.environ.get("AB_PAIRS_PER_PROCESS", "12"))
with (out / "logs" / "supervisor.out").open("ab") as f:
    p = subprocess.Popen(cmd, cwd=PY, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
(out / "supervisor.pid").write_text(str(p.pid))
print("supervisor pid", p.pid, "->", out, len(data["cases"]), "pairs", flush=True)
