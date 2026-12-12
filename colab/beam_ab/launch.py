"""Start paired A/B workers in the bootstrapped Colab kernel. The search bundle lives in /content/beam_ab."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

BUNDLE = Path("/content/beam_ab")
PY = Path(os.environ.get("REPO", "/content/spirenet")) / "py"
PIDS = Path("/content/runs/beam_ab_pids.json")

if Path("/proc/self/cgroup").read_text().strip() != "0::/":
    raise RuntimeError("Run colab/cli_bootstrap.py in this kernel first")
if not (PY / "configs/hosts/colab_search.toml").is_file():
    raise RuntimeError("Missing colab_search.toml from bootstrap")

workers = int(os.environ.get("BEAM_AB_WORKERS", "6"))
if workers < 1:
    raise ValueError("BEAM_AB_WORKERS must be positive")
panel = BUNDLE / "panels" / os.environ.get("BEAM_AB_PANEL", "live_ab200.json")
out = Path(os.environ.get("BEAM_AB_OUT", "/content/runs/live_ab200")).resolve()
targets = os.environ.get("BEAM_AB_TARGETS", "act1_boss,act2_boss,boss_b")
target_pwin_hi = os.environ.get("BEAM_AB_TARGET_PWIN_HI", "").strip()
dpwin = os.environ.get("BEAM_AB_DPWIN", "0.05")
max_searches = os.environ.get("BEAM_AB_MAX_SEARCHES", "1")
max_graphs = os.environ.get("BEAM_AB_MAX_GRAPHS", str(1 << 20))
extra = shlex.split(os.environ.get("BEAM_AB_EXTRA", ""))
append = os.environ.get("BEAM_AB_APPEND", "0")
if append not in {"0", "1"}:
    raise ValueError("BEAM_AB_APPEND must be 0 or 1")
if not panel.is_file():
    raise FileNotFoundError(panel)
(out / "logs").mkdir(parents=True, exist_ok=True)
PIDS.parent.mkdir(parents=True, exist_ok=True)
started = json.loads(PIDS.read_text()) if PIDS.exists() else []
if append == "0":
    for p in started:
        if p["out"] != str(out):
            continue
        stat = Path(f"/proc/{p['pid']}/stat")
        try:
            state = stat.read_text().rsplit(") ", 1)[1][0]
        except FileNotFoundError:
            continue
        if state not in "ZX":
            raise RuntimeError("Workers are still running. Use BEAM_AB_APPEND=1 to add workers.")
    started = [p for p in started if p["out"] != str(out)]
    for stale in out.glob("pair-*.claim"):
        stale.unlink(missing_ok=True)
first = 1 + max((p["worker"] for p in started if p["out"] == str(out)), default=-1)
total = first + workers
env = dict(os.environ, PYTHONPATH=str(PY), PYTHONUNBUFFERED="1")
for k in range(first, total):
    cmd = [
        sys.executable, "-u", str(BUNDLE / "live_beam_ab.py"), "--mode", "run",
        "--panel", str(panel), "--out", str(out), "--targets", targets, "--dpwin-thresh", dpwin,
        "--max-searches-per-turn", max_searches, "--max-graphs", max_graphs,
        "--claim", "--shard", str(k), "--shards", str(total),
    ]
    if target_pwin_hi:
        cmd.extend(["--target-pwin-hi", target_pwin_hi])
    cmd.extend(extra)
    with (out / "logs" / f"worker-{k}.out").open("ab") as log:
        p = subprocess.Popen(cmd, cwd=PY, env=env, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    started.append({"worker": k, "pid": p.pid, "out": str(out), "panel": str(panel)})
    tmp = PIDS.with_suffix(".tmp")
    tmp.write_text(json.dumps(started, indent=2) + "\n")
    tmp.replace(PIDS)
    print(f"Started worker {k}, pid {p.pid}", flush=True)
    if k + 1 < total:
        time.sleep(3)
