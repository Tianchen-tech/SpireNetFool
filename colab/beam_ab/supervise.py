"""Keep N paired A/B workers running until every pair of the panel has a record.

    python supervise.py --workers 3 --panel PANEL --out DIR -- <live_beam_ab.py arguments>

Every worker is an ab_worker.py that exits after a few pairs (its GPU memory only grows), or dies of an error; either
way it is started again while unfinished pairs are left. Finished pairs (pair-NNN.json in DIR) are never replayed, so a
run continues on a new machine once its records are copied into DIR. Exit codes: 0 all pairs done, 3 only pairs that
keep failing are left, 2 gave up after too many errors in a row.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def log(msg):
    print(time.strftime("%H:%M:%S", time.gmtime()), msg, flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    split = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stagger", type=float, default=20.0, help="seconds between two worker starts")
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--max-errors", type=int, default=8, help="errors in a row, with no pair finished in between")
    ap.add_argument("--worker", type=Path, default=HERE / "ab_worker.py",
                    help="worker script taking live_beam_ab.py run arguments (distill: collect_worker.py)")
    args = ap.parse_args(argv[:split])
    worker_args = argv[split + 1:]

    out = args.out.resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.panel.read_text())["cases"]
    record = {c["idx"]: out / f"pair-{c['idx']:03d}.json" for c in cases}
    max_failures = int(os.environ.get("AB_MAX_FAILURES", "3"))

    def failing():
        path = out / "failures.jsonl"
        seeds = [json.loads(x)["seed"] for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
        return {s for s in seeds if seeds.count(s) >= max_failures}

    def unfinished():
        bad = failing()
        return [c["idx"] for c in cases if c["seed"] not in bad and not record[c["idx"]].exists()]

    for claim in out.glob("pair-*.claim"):  # this supervisor starts the only workers, so these are left over
        claim.unlink()
    procs, last_start = {}, 0.0
    starts = errors = streak = 0
    done_at_error = -1
    log(f"start: {len(cases)} pairs, {len(cases) - len(unfinished())} done or failing, {args.workers} workers")
    while True:
        left = unfinished()
        for k in [k for k, p in procs.items() if p.poll() is not None]:
            code = procs.pop(k).returncode
            done = len(cases) - len(left)
            if code:
                errors += 1
                streak = streak + 1 if done == done_at_error else 1
                done_at_error = done
                for claim in out.glob("pair-*.claim"):  # a killed worker leaves its claim behind
                    if claim.read_text().strip() == str(k):
                        claim.unlink(missing_ok=True)
                log(f"worker {k} failed with exit code {code} ({streak} in a row), {done} pairs done")
        if streak >= args.max_errors:
            log("giving up: too many errors in a row")
            for p in procs.values():
                p.terminate()
            return 2
        unclaimed = [i for i in left if not (out / f"pair-{i:03d}.claim").exists()]
        if not left and not procs:
            break
        for k in range(args.workers):
            if k not in procs and unclaimed and time.monotonic() - last_start >= args.stagger:
                cmd = [sys.executable, "-u", str(args.worker), "--mode", "run", "--panel", str(args.panel),
                       "--out", str(out), "--claim", "--shard", str(k), "--shards", str(args.workers), *worker_args]
                with (out / "logs" / f"worker-{k}.out").open("ab") as f:
                    procs[k] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                start_new_session=True)
                last_start = time.monotonic()
                starts += 1
                log(f"worker {k} started (pid {procs[k].pid}), {len(left)} pairs left")
        time.sleep(args.poll)
    bad = failing()
    log(f"finished: {starts} worker starts, {errors} errors, pairs that keep failing: {sorted(bad) or 'none'}")
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
