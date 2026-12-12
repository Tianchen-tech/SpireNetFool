"""Launch a dev1000 rank-panel ablation in the kernel prepared by colab/cli_bootstrap.py.

Stage search/turn_beam_probe.py and search/panels/*.json under /content/beam_v3/ and
/content/beam_v3/panels/. Set ABL_NAME and ABL_TARGET. ABL_PANEL defaults to the
target's rank40 panel. ABL_WORKERS defaults to 4. Example ABL_EXTRA:
--width 6 --branch-k 4 --max-depth 10 --max-finalists 8 --leaf-turns 2 --confirm-worlds 16
--verify-margin 0.05 --no-graphs --verify-chunk 48

ABL_MPS=1 starts NVIDIA MPS. ABL_APPEND=1 adds workers to the named run and keeps
active claims. A stopped run can resume with ABL_APPEND=0 to reclaim unfinished seeds.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

BUNDLE = Path("/content/beam_v3")
PY = Path(os.environ.get("REPO", "/content/spirenet")) / "py"
PANELS = {"boss_b": "boss_b_rank40.json", "boss_a": "boss_a_rank40.json",
          "act1_boss": "act1_rank40.json", "act2_boss": "act2_rank40.json"}
name = os.environ["ABL_NAME"]
if Path(name).name != name or name in ("", ".", ".."):
    raise ValueError("ABL_NAME must be a run directory name")
out = Path("/content/runs/beam_v3") / name
manifest = out / "ablation.json"
previous = json.loads(manifest.read_text()) if manifest.exists() else {}
prior_config = previous.get("config", {})
target = os.environ.get("ABL_TARGET", prior_config.get("target", "boss_b"))
panel = BUNDLE / "panels" / os.environ.get("ABL_PANEL", prior_config.get("panel", PANELS[target]))
extra = shlex.split(os.environ["ABL_EXTRA"]) if "ABL_EXTRA" in os.environ else prior_config.get("extra", [])
workers = int(os.environ.get("ABL_WORKERS", "4"))
mps = os.environ.get("ABL_MPS", "0")
append = os.environ.get("ABL_APPEND", "0")
if workers < 1 or mps not in ("0", "1") or append not in ("0", "1"):
    raise ValueError("Expected positive ABL_WORKERS and 0 or 1 for ABL_MPS and ABL_APPEND")
probe = BUNDLE / "turn_beam_probe.py"
if Path("/proc/self/cgroup").read_text().strip() != "0::/" or not (PY / "configs/hosts/colab_search.toml").is_file():
    raise RuntimeError("Run colab/cli_bootstrap.py in this kernel first")
panel_bytes = panel.read_bytes()
data = json.loads(panel_bytes)
if data.get("target", "boss_b") != target:
    raise ValueError(f"{panel} does not match ABL_TARGET={target}")
config = dict(target=target, panel=str(panel.relative_to(BUNDLE / "panels")), extra=extra,
              panel_sha256=sha256(panel_bytes).hexdigest(), probe_sha256=sha256(probe.read_bytes()).hexdigest())
if previous and config != prior_config:
    raise ValueError(f"{out} already contains a different ablation")
started = previous.get("workers", [])
if append == "0":
    for worker in started:
        proc = Path(f"/proc/{worker['pid']}/cmdline")
        if proc.exists() and os.fsencode(out) in proc.read_bytes().split(b"\0"):
            raise RuntimeError(f"Worker {worker['pid']} is still running. Use ABL_APPEND=1 to add workers.")
    for claim in out.glob("seed-*.claim"):
        if not claim.with_suffix(".json").exists():
            claim.unlink()
if mps == "1" and subprocess.run(["pgrep", "-f", r"(^|/)nvidia-cuda-mps-control( |$)"],
                                  stdout=subprocess.DEVNULL).returncode != 0:
    subprocess.run(["nvidia-cuda-mps-control", "-d"], check=True, timeout=30, stdin=subprocess.DEVNULL)

(out / "logs").mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONPATH=str(PY), PYTHONUNBUFFERED="1")
first = 1 + max((w["worker"] for w in started), default=-1)
for worker in range(first, first + workers):
    cmd = [sys.executable, "-u", str(probe), "--mode", "rank_audit", "--target", target, "--panel", str(panel),
           "--out", str(out), "--claim", "--shard", str(worker), "--shards", str(first + workers), *extra]
    with (out / "logs" / f"worker-{worker}.out").open("ab") as log:
        p = subprocess.Popen(cmd, cwd=PY, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
    started.append(dict(worker=worker, pid=p.pid))
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(config=config, n_cases=len(data["cases"]), workers=started), indent=2) + "\n")
    tmp.replace(manifest)
    print(f"{name} worker {worker} pid {p.pid}", flush=True)
    if worker + 1 < first + workers:
        time.sleep(3)
