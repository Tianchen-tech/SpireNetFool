"""Run live_beam_ab.py unchanged, but end the worker between two pairs when less than AB_MIN_FREE_GB of GPU memory is
free and it is the process using the most (or after AB_PAIRS_PER_PROCESS pairs).

A worker never frees its CUDA graphs (freeing them crashes, see README), so its GPU memory only grows: 4-5 GB after one
pair, about 7 GB after half an hour. It is the driver's memory, PyTorch's counters show under 1 GB of it. A new process
is the safe way to get it back; supervise.py starts one.

A pair that raised AB_MAX_FAILURES times (counted in failures.jsonl, any worker) is skipped, so that one bad seed cannot
keep crashing every worker.
"""
from contextlib import contextmanager
import json
import os
import subprocess
import sys

import live_beam_ab as ab

PAIRS = int(os.environ.get("AB_PAIRS_PER_PROCESS", "12"))
MIN_FREE_GB = float(os.environ.get("AB_MIN_FREE_GB", "0"))
MAX_FAILURES = int(os.environ.get("AB_MAX_FAILURES", "3"))
claim_case = ab.claim_case
finished = 0
full = False


def failure_count(path, seed):
    if not path.exists():
        return 0
    return sum(json.loads(line)["seed"] == seed for line in path.read_text().splitlines() if line.strip())


def gpu_memory():
    """MiB of GPU memory by process id."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    rows = [line.split(", ") for line in out.splitlines()]
    return {int(pid): int(mib) for pid, mib in rows if mib.isdigit()}


@contextmanager
def limited_claim(dest, seed, shard, claim):
    global finished, full
    failures = dest.parent / "failures.jsonl"
    if full or finished >= PAIRS or failure_count(failures, seed) >= MAX_FAILURES:
        yield False
        return
    with claim_case(dest, seed, shard, claim) as assigned:
        try:
            yield assigned
        except Exception as exc:
            if "out of memory" not in str(exc):  # a full GPU is not the seed's fault
                with failures.open("a") as f:
                    f.write(json.dumps({"seed": seed, "dest": dest.name, "shard": shard,
                                        "error": f"{type(exc).__name__}: {str(exc)[:300]}"}) + "\n")
            raise
    if assigned:
        finished += 1
        free = ab.torch.cuda.mem_get_info()[0] / 2 ** 30
        used = gpu_memory()
        mine = used.get(os.getpid(), 0)
        full = free < MIN_FREE_GB and mine >= max(used.values(), default=0)
        print(f"MEM pid {os.getpid()} after {finished} pairs: {mine} MiB, {free:.1f} GB of the GPU free"
              + (", restarting" if full else ""), flush=True)


ab.claim_case = limited_claim

if __name__ == "__main__":
    sys.exit(ab.main())
