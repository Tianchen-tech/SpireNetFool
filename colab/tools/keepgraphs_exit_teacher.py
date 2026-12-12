"""像 `python -m spire.exit_teacher` 一样运行（参数相同），但从不删除 CUDA 图。

    cd $REPO/py && python3 -u -B -m keepgraphs_exit_teacher <exit_teacher 的参数>
    （run_boss_ab.py --module keepgraphs_exit_teacher 就是这样启动每个进程的）

原因（2026-12-07，Colab A100，torch 2.14.1+cu130）：配对 A/B 的 5 个进程里有 2 个在搜索时崩溃（CUDA error: an illegal
memory access，出在 eval_candidates_on_seeds -> decide -> TorchPolicy.finish）。用 dbg_run.py 重放 a02 的种子：
开 CUDA 图会崩（每次前向后都同步也崩；只去掉 LRU 淘汰也崩），关 CUDA 图或从不删除图则不崩。崩溃的必要条件是
TorchPolicy._grow_shape 删除被更大形状取代的图：这是 port/fixups.patch 加的（上游的 pop(cap) 碰不到叠加版
GraphRunner 的 (形状, 标志) 键，等于不删）。同一 GraphRunner 的图共用一个显存池，删图后为什么会访问非法地址没有查清。

这里两处都不删：_grow_shape 不再删旧形状的图，TorchPolicy 的 max_graphs 设成 2**20（也不按 LRU 淘汰）。
旧形状的图不会再被用到，只占显存：一局下来每个进程保留约 1 GB。每 5 分钟往 stderr 打一行 keepgraphs（图数、显存）。
"""
import hashlib
import os
import runpy
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

import spire.actor as actor  # noqa: E402

# 与 T4 试跑和崩溃那次相同的 exit_teacher（run_boss_ab.py 只在 --module 为 spire.exit_teacher 时自己核对）
EXIT_TEACHER_SHA256 = "9ddd3fd1204ff7723bf3ab1772e437fe316b7bc4b863e1d82f956d0837decd9e"
_sha = hashlib.sha256(Path("spire/exit_teacher.py").read_bytes()).hexdigest()
if _sha != EXIT_TEACHER_SHA256:
    raise SystemExit(f"spire/exit_teacher.py 和试跑时的不同：{_sha}")

_policies: list = []
_orig_init = actor.TorchPolicy.__init__


def _init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
    kwargs["max_graphs"] = 1 << 20
    _orig_init(self, *args, **kwargs)
    _policies.append(self)


def _grow_shape(self, need):  # type: ignore[no-untyped-def]
    """TorchPolicy._grow_shape without dropping the superseded shape's graphs (or its staging buffers)."""
    key = (need.batch, need.tokens)
    cap = self._caps.get(key)
    if cap is None or not cap.fits(need):
        cap = need if cap is None else actor.BatchShape(*(max(a, b) for a, b in zip(cap.astuple(), need.astuple())))
        self._caps[key] = cap
        self._staging.setdefault(cap, [])
    return cap


actor.TorchPolicy.__init__ = _init  # type: ignore[method-assign]
actor.TorchPolicy._grow_shape = _grow_shape  # type: ignore[method-assign]


def _report() -> None:
    gb = float(1 << 30)
    t0 = time.monotonic()
    while True:
        time.sleep(300)
        try:
            parts = [f"graphs={len(p.runner.graphs)} captures={p.runner.captures}"
                     for p in list(_policies) if getattr(p, "runner", None) is not None]
            print(f"keepgraphs {time.monotonic() - t0:.0f}s {' | '.join(parts) or 'no runner'} | "
                  f"reserved={torch.cuda.memory_reserved() / gb:.2f}G "
                  f"max_reserved={torch.cuda.max_memory_reserved() / gb:.2f}G", file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001 - diagnostics only
            print(f"keepgraphs error {e!r}", file=sys.stderr, flush=True)


threading.Thread(target=_report, daemon=True).start()
sys.argv = ["spire.exit_teacher", *sys.argv[1:]]
runpy.run_module("spire.exit_teacher", run_name="__main__", alter_sys=True)
