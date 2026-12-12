#!/usr/bin/env python3
"""并行跑作者 exit_teacher 的第 3 幕 Boss 配对 A/B，凑够指定对数，逐对记录同步到 Drive，最后汇总。

    cd $REPO/py && python3 -u run_boss_ab.py --save <Drive 上的目录> [--target 200] [--workers N]

每个进程（--worker-id 不同）用自己的私有种子序列：先用原策略（贪心）打完整局；打到第 3 幕 Boss 的种子，再用同一个
种子重打，在两场 Boss 战里搜索并照搜索结果出牌。没打到第 3 幕 Boss 的种子不计入对数。参数与 2026-12-06 在 T4 上
试跑 3 对时相同。

每次运行在 --save 下新建 a<UTC 时间>/：argv.json，加每个进程一个 <进程号>.jsonl（exit_teacher 的输出）和 .err。
本地记录每 5 分钟同步一次。中途断线后重跑即可：先停掉上次留下的进程、把本地已有的记录同步过去，Drive 上已完成的
对照算，新进程换一批进程号（也就换了一批种子）补足剩下的。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_boss_ab as sb  # noqa: E402  同目录的汇总脚本

# 与 T4 试跑相同的 exit_teacher（作者 SpireNet v2.2 + SpireAdvisor 叠加后的版本）
EXIT_TEACHER_SHA256 = "9ddd3fd1204ff7723bf3ab1772e437fe316b7bc4b863e1d82f956d0837decd9e"
ARGS = [
    "--checkpoint", "../checkpoints/FOOL-s44fr4-h15-v255133-ema.pt",
    "--host-config", "configs/hosts/colab_search.toml",
    "--removal-ratings", "configs/removal-ratings.json",
    "--no-shards", "--char", "FOOL", "--ascension", "10", "--device", "cuda",
    "--ab-paired-lift", "--only-boss-act", "3", "--joint-double-boss", "--m3", "12",
]
SMOKE_WORKERS = ("0",)  # T4 试跑用过的进程号：避开它们的种子
STATUS_EVERY = 300


class Stop(Exception):
    pass


def _on_signal(signum: int, _frame: object) -> None:
    raise Stop(signal.Signals(signum).name)


def wid_hash(wid: str) -> int:
    """exit_teacher 用这个值推出每个进程的种子序列：值相同的两个进程会打完全相同的种子。"""
    return sum((i + 1) * ord(ch) for i, ch in enumerate(wid))


def copy_dir(src: Path, dst: Path) -> None:
    """先写临时名再改名，Drive 上不会出现写了一半的文件。"""
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_file() and f.suffix in (".json", ".jsonl", ".err"):
            tmp = dst / (f.name + ".tmp")
            shutil.copyfile(f, tmp)
            os.replace(tmp, dst / f.name)


def sync(local: Path, save: Path, only: str | None = None) -> None:
    for d in sorted(local.glob("a*")):
        if d.is_dir() and (only is None or d.name == only):
            try:
                copy_dir(d, save / d.name)
            except OSError as exc:
                print(f"  同步 {d.name} 到 Drive 失败，下次再试：{exc}", flush=True)


def kill_matching(pattern: str) -> int:
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    pids = [int(x) for x in out if int(x) != os.getpid()]
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return len(pids)


def stop_leftovers(module: str) -> None:
    n = kill_matching(module)
    if n:
        print(f"停掉上次留下的 {n} 个 {module} 进程", flush=True)
        time.sleep(2)
    kill_matching("SpireHost.dll --serve")


def pick_workers(n: int, save: Path) -> list[str]:
    used = {wid_hash(w) for w in SMOKE_WORKERS}
    for _, argv in sb.load_attempts(save):
        used.update(wid_hash(w) for w in argv["workers"])
    letter = "abcdefghijklmnopqrstuvwxyz"[len(sb.load_attempts(save)) % 26]
    wids, i = [], 1
    while len(wids) < n:
        wid = f"{letter}{i:02d}"
        if wid_hash(wid) not in used:
            used.add(wid_hash(wid))
            wids.append(wid)
        i += 1
    return wids


def machine() -> dict:
    info: dict = {"nproc": os.cpu_count()}
    try:
        info["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = None
    return info


def load_line() -> str:
    parts = []
    try:
        parts.append(f"负载 {os.getloadavg()[0]:.0f}/{os.cpu_count()}")
    except OSError:
        pass
    try:
        mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        parts.append(f"可用内存 {int(mem['MemAvailable'].split()[0]) / 2**20:.0f} GB")
    except (OSError, KeyError, ValueError):
        pass
    try:
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        if used:
            parts.append(f"GPU {used}")
    except (OSError, subprocess.SubprocessError):
        pass
    return "，".join(parts)


def tally(run: Path) -> dict:
    t = {"pairs": 0, "skips": 0, "searched": 0, "overrides": 0, "gained": 0, "lost": 0, "recovered": 0}
    for f in run.glob("*.jsonl"):
        events, _ = sb.read_jsonl(f)
        for e in events:
            kind = e.get("event")
            if kind == "ab_pair":
                t["pairs"] += 1
                t["searched"] += int(e.get("searched_decs", 0) or 0)
                t["overrides"] += int(e.get("overrides", 0) or 0)
                t["gained"] += int(e.get("door_diff", 0) == 1)
                t["lost"] += int(e.get("door_diff", 0) == -1)
            elif kind == "ab_skip":
                t["skips"] += 1
            elif kind == "host_recovered":
                t["recovered"] += 1
    return t


def tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def run_attempt(a: argparse.Namespace, done: int, remaining: int) -> None:
    sha = hashlib.sha256(Path("spire/exit_teacher.py").read_bytes()).hexdigest()
    if a.module == "spire.exit_teacher" and sha != EXIT_TEACHER_SHA256:
        raise SystemExit(f"spire/exit_teacher.py 和试跑时的不同：{sha}")
    n = min(a.workers, remaining)
    per = math.ceil(remaining / n)
    wids = pick_workers(n, a.save)
    att = "a" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run = a.local / att
    run.mkdir(parents=True)
    argv = {"args": ARGS, "workers": wids, "max_games": per, "target": a.target, "done_before": done,
            "module": a.module, "exit_teacher_sha256": sha,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **machine()}
    (run / "argv.json").write_text(json.dumps(argv, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sync(a.local, a.save, only=att)

    procs: dict[str, subprocess.Popen] = {}
    t0 = time.time()
    try:
        for wid in wids:
            cmd = [sys.executable, "-u", "-B", "-m", a.module, *ARGS, "--worker-id", wid,
                   "--max-games", str(per), "--sock-dir", str(a.local / "sock")]
            with open(run / f"{wid}.jsonl", "wb") as out, open(run / f"{wid}.err", "wb") as err:
                # 自成一个会话：单元格被中断时由下面的 finally 统一收拾，不让信号直接打断正在打的局
                procs[wid] = subprocess.Popen(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                              start_new_session=True)
            time.sleep(a.stagger)
        print(f"{att}：启动 {n} 个进程（{wids[0]}…{wids[-1]}），每个 {per} 对；Drive 上已有 {done} 对。"
              f"机器：{argv['nproc']} 个 vCPU，{argv['gpu']}", flush=True)
        ended: set[str] = set()
        last = t0 - STATUS_EVERY + 120  # 第一次报告在 2 分钟后
        while True:
            for wid, p in procs.items():
                if wid in ended or p.poll() is None:
                    continue
                ended.add(wid)
                events, _ = sb.read_jsonl(run / f"{wid}.jsonl")
                pairs = sum(e.get("event") == "ab_pair" for e in events)
                finished = any(e.get("event") == "ab_boss_summary" for e in events)
                mins = (time.time() - t0) / 60
                print(f"  进程 {wid} 结束（退出码 {p.returncode}，{pairs} 对，第 {mins:.0f} 分钟）", flush=True)
                if p.returncode != 0 or not finished:
                    print("    stderr 末尾：\n" + tail(run / f"{wid}.err"), flush=True)
            now = time.time()
            if len(ended) == len(procs) or now - last >= STATUS_EVERY:
                last = now
                sync(a.local, a.save, only=att)
                t = tally(run)
                print(f"{time.strftime('%H:%M:%S')} 第 {(now - t0) / 60:.0f} 分钟：进程 {len(procs) - len(ended)}/"
                      f"{len(procs)} 在跑；本轮 {t['pairs']}/{n * per} 对（累计 {done + t['pairs']}/{a.target}），"
                      f"没打到第 3 幕 Boss 的种子 {t['skips']}；搜索 {t['searched']} 个决策，改了 {t['overrides']} 个动作；"
                      f"救回 {t['gained']}、弄输 {t['lost']}；宿主重开 {t['recovered']}；{load_line()}", flush=True)
            if len(ended) == len(procs):
                break
            time.sleep(10)
    finally:
        left = [p for p in procs.values() if p.poll() is None]
        if left:
            print(f"中断：停掉本轮还在跑的 {len(left)} 个进程（已打完的对都在记录里）", flush=True)
            for p in left:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            kill_matching("SpireHost.dll --serve")
        sync(a.local, a.save, only=att)
    print(f"{att} 用时 {(time.time() - t0) / 60:.0f} 分钟", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save", type=Path, required=True, help="Drive 上的记录目录")
    ap.add_argument("--local", type=Path, default=Path("/content/boss_ab3"), help="本地工作目录")
    ap.add_argument("--target", type=int, default=200, help="要凑够的对数（打到第 3 幕 Boss 的种子）")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行进程数（默认按 vCPU 数：每 12 个 vCPU 5 个，最多 20 个；G4 的 48 个 vCPU 正好 20 个）")
    ap.add_argument("--rounds", type=int, default=3, help="最多补跑几轮（进程出错导致对数不够时）")
    ap.add_argument("--min-vcpus", type=int, default=8, help="vCPU 少于这个数就不跑")
    ap.add_argument("--stagger", type=float, default=1.0, help="相邻进程启动间隔（秒）")
    ap.add_argument("--module", default="spire.exit_teacher", help=argparse.SUPPRESS)  # 04 用 keepgraphs_exit_teacher 包一层；本地测试用假模块
    a = ap.parse_args()
    # Colab 分不到所选 GPU 时会自动退到别的类型（G4 → A100 → L4 → T4）。T4 只有 2 个 vCPU，200 对要跑一天以上：
    # vCPU 不到 8 个就不开跑，换回 G4 再来
    if (os.cpu_count() or 0) < a.min_vcpus:
        raise SystemExit(f"这台机器只有 {os.cpu_count()} 个 vCPU，太慢了（G4 有 48 个）。断开并删除运行时，换 G4 再跑。")
    if a.workers <= 0:
        a.workers = max(2, min(20, (os.cpu_count() or 2) * 5 // 12))
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _on_signal)

    stop_leftovers(a.module)
    a.save.mkdir(parents=True, exist_ok=True)
    a.local.mkdir(parents=True, exist_ok=True)
    sync(a.local, a.save)  # 上次在这台机器上没来得及同步的记录
    for _ in range(a.rounds):
        done = sb.summarize(a.save)["door_seeds"]
        remaining = a.target - done
        print(f"Drive 上已完成 {done} 对，目标 {a.target}", flush=True)
        if remaining <= 0:
            break
        run_attempt(a, done, remaining)

    s = sb.summarize(a.save)
    (a.save / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(sb.report(s), flush=True)
    archive = a.local / f"{a.save.name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(a.save, arcname=a.save.name)
    tmp = a.save.parent / (archive.name + ".tmp")
    shutil.copyfile(archive, tmp)
    os.replace(tmp, a.save.parent / archive.name)
    print(f"记录在 Drive 的 {a.save}/，打包为 {a.save.parent / archive.name}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, Stop) as exc:
        print(f"被中断（{exc or 'SIGINT'}）。已完成的对都在 Drive 上，重跑会接着补。", flush=True)
        sys.exit(130)
