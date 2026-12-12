"""ab_worker.py's restarts (GPU memory, pairs per process, seeds that keep failing) around distill_collect.py.

supervise.py --worker collect_worker.py starts this with live_beam_ab.py run arguments plus --anchor-rate.
"""
import sys

import ab_worker  # noqa: F401  (installs its memory-aware claim on live_beam_ab, which distill_collect uses)
import distill_collect

if __name__ == "__main__":
    sys.exit(distill_collect.main())
