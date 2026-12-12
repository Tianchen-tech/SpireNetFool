"""Start supervise.py with frozen Beam v3 (or v2 control) settings in the bootstrapped Colab kernel.

Frozen Beam v3 (2026-12-11, frozen from dev1000 3-boss hybrid rank-audit ablations):
  - Stage 1: identical fast 1-turn beam (width=4, branch_k=3, max_depth=8, max_finalists=6, K1=6, max_searches=2)
  - Stage 2: 2-turn independent Confirm Gate on ALL K1>=0.05 overrides (K2=16, leaf_turns=2, dpwin>=0.05, t>=1.5)
  - Targets: v2's 6 targets + newly recovered boss_a (pwin_hi=0.85, passed boss_a_rank40 at +16.67pp, t=+2.79, 0 worse)

Env vars:
  AB_PRESET: "v3" (default) or "v2"
  AB_PANEL: panel filename under /content/beam_v3/panels/
  AB_OUT: output directory on remote VM
  AB_WORKERS: worker count (default 4)
  AB_PAIRS_PER_PROCESS: restart worker after N pairs (default 10)
  AB_MIN_FREE_GB: restart heaviest worker when free VRAM < GB (default 3.5)
  AB_FIRST / AB_LAST: inclusive idx slice of the panel
"""
import json
import os
from pathlib import Path
import subprocess
import sys

PRESETS = {
    "v2": [
        "--targets", "act1_elite,act1_boss,act2_elite,act2_boss,act3_elite,boss_b",
        "--dpwin-thresh", "0.05", "--pwin-lo", "0.05", "--pwin-hi", "0.96",
        "--target-pwin-hi", "act1_elite=0.72,act1_boss=0.82,act2_elite=0.78,act2_boss=0.90,act3_elite=0.82,boss_b=0.96",
        "--width", "4", "--branch-k", "3", "--max-depth", "8", "--k-leaf-worlds", "6", "--max-searches-per-turn", "2",
    ],
    "v3": [
        "--targets", "act1_elite,act1_boss,act2_elite,act2_boss,act3_elite,boss_a,boss_b",
        "--dpwin-thresh", "0.05", "--pwin-lo", "0.05", "--pwin-hi", "0.96",
        "--target-pwin-hi",
        "act1_elite=0.72,act1_boss=0.82,act2_elite=0.78,act2_boss=0.90,act3_elite=0.82,boss_a=0.85,boss_b=0.96",
        "--width", "4", "--branch-k", "3", "--max-depth", "8", "--max-finalists", "6",
        "--leaf-turns", "1", "--k-leaf-worlds", "6", "--max-searches-per-turn", "2",
        "--confirm-worlds", "16", "--confirm-leaf-turns", "2", "--confirm-scope", "all",
        "--confirm-trigger", "0.05", "--confirm-dpwin", "0.05", "--confirm-t", "1.5",
    ],
}

BUNDLE = Path("/content/beam_v3")
PY = Path(os.environ.get("REPO", "/content/spirenet")) / "py"
preset = os.environ.get("AB_PRESET", "v3")
if preset not in PRESETS:
    raise ValueError(f"Unknown AB_PRESET={preset!r}, expected one of {sorted(PRESETS)}")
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
sliced = panel.with_name(f"{panel.stem}.{preset}.{first}-{last}.json")
sliced.write_text(json.dumps(data))
if not subprocess.run(["pgrep", "-f", "nvidia-cuda-mps"], capture_output=True).stdout:
    subprocess.run(["nvidia-cuda-mps-control", "-d"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=30)
(out / "logs").mkdir(parents=True, exist_ok=True)
(out / "run_config.json").write_text(json.dumps({
    "preset": preset, "panel": panel.name, "first": first, "last": last,
    "n_cases": len(data["cases"]), "args": PRESETS[preset],
}, indent=2) + "\n")
cmd = [sys.executable, "-u", str(BUNDLE / "supervise.py"), "--workers", os.environ.get("AB_WORKERS", "4"),
       "--panel", str(sliced), "--out", str(out), "--", *PRESETS[preset]]
env = dict(
    os.environ,
    PYTHONPATH=str(PY),
    PYTHONUNBUFFERED="1",
    AB_PAIRS_PER_PROCESS=os.environ.get("AB_PAIRS_PER_PROCESS", "10"),
    AB_MIN_FREE_GB=os.environ.get("AB_MIN_FREE_GB", "3.5"),
)
with (out / "logs" / "supervisor.out").open("ab") as f:
    p = subprocess.Popen(cmd, cwd=PY, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
(out / "supervisor.pid").write_text(str(p.pid))
print(f"supervisor pid {p.pid} [{preset}] -> {out} ({len(data['cases'])} pairs)", flush=True)
