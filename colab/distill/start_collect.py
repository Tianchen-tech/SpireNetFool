"""Start a distillation data collection (supervise.py + collect_worker.py) with frozen Beam v3 settings, detached, in
the bootstrapped Colab kernel (`colab exec -f`).

Beam v3 = the frozen preset of colab/beam_v3/start_supervised_v3.py (v2's search, 2-turn confirmation of every
override, boss_a added); its confirmation is the label filter: a correction is kept only if it survived it.
Env: DISTILL_PANEL (file in /content/distill/panels), DISTILL_OUT, DISTILL_WORKERS (4), DISTILL_ANCHOR_RATE (0.02),
DISTILL_FIRST / DISTILL_LAST (inclusive idx range of the panel), AB_PAIRS_PER_PROCESS (10), AB_MIN_FREE_GB (3.5).
"""
import json
import os
from pathlib import Path
import subprocess
import sys

V3 = [
    "--targets", "act1_elite,act1_boss,act2_elite,act2_boss,act3_elite,boss_a,boss_b",
    "--dpwin-thresh", "0.05", "--pwin-lo", "0.05", "--pwin-hi", "0.96",
    "--target-pwin-hi",
    "act1_elite=0.72,act1_boss=0.82,act2_elite=0.78,act2_boss=0.90,act3_elite=0.82,boss_a=0.85,boss_b=0.96",
    "--width", "4", "--branch-k", "3", "--max-depth", "8", "--max-finalists", "6",
    "--leaf-turns", "1", "--k-leaf-worlds", "6", "--max-searches-per-turn", "2",
    "--confirm-worlds", "16", "--confirm-leaf-turns", "2", "--confirm-scope", "all",
    "--confirm-trigger", "0.05", "--confirm-dpwin", "0.05", "--confirm-t", "1.5",
]
BUNDLE = Path("/content/distill")
PY = Path(os.environ.get("REPO", "/content/spirenet")) / "py"
panel = BUNDLE / "panels" / os.environ["DISTILL_PANEL"]
out = Path(os.environ["DISTILL_OUT"])
anchor_rate = os.environ.get("DISTILL_ANCHOR_RATE", "0.02")

if Path("/proc/self/cgroup").read_text().strip() != "0::/":
    raise RuntimeError("Run colab/cli_bootstrap.py in this kernel first")
running = subprocess.run(["pgrep", "-f", "supervise.py|live_beam_ab|ab_worker.py|collect_worker.py"],
                         capture_output=True, text=True)
if running.stdout.strip():
    raise RuntimeError(f"Already running: {running.stdout.split()}")
first, last = int(os.environ.get("DISTILL_FIRST") or 0), int(os.environ.get("DISTILL_LAST") or 10 ** 9)
data = json.loads(panel.read_text())
data["cases"] = [c for c in data["cases"] if first <= c["idx"] <= last]
sliced = panel.with_name(f"{panel.stem}.{first}-{last}.json")
sliced.write_text(json.dumps(data))
if not subprocess.run(["pgrep", "-f", "nvidia-cuda-mps"], capture_output=True).stdout:
    subprocess.run(["nvidia-cuda-mps-control", "-d"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=30)
(out / "logs").mkdir(parents=True, exist_ok=True)
(out / "run_config.json").write_text(json.dumps({
    "preset": "v3", "panel": panel.name, "first": first, "last": last, "n_cases": len(data["cases"]),
    "anchor_rate": float(anchor_rate), "args": V3,
}, indent=2) + "\n")
cmd = [sys.executable, "-u", str(BUNDLE / "supervise.py"), "--workers", os.environ.get("DISTILL_WORKERS", "4"),
       "--worker", str(BUNDLE / "collect_worker.py"), "--panel", str(sliced), "--out", str(out), "--",
       *V3, "--anchor-rate", anchor_rate]
env = dict(os.environ, PYTHONPATH=str(PY), PYTHONUNBUFFERED="1",
           AB_PAIRS_PER_PROCESS=os.environ.get("AB_PAIRS_PER_PROCESS", "10"),
           AB_MIN_FREE_GB=os.environ.get("AB_MIN_FREE_GB", "3.5"))
with (out / "logs" / "supervisor.out").open("ab") as f:
    p = subprocess.Popen(cmd, cwd=PY, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
(out / "supervisor.pid").write_text(str(p.pid))
print(f"supervisor pid {p.pid} -> {out} ({len(data['cases'])} games, anchor rate {anchor_rate})", flush=True)
