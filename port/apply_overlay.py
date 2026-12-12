"""把 SpireAdvisor 里的新版代码叠加到 SpireNet v2.2 上，再打上本项目的修补（fixups.patch）。

    python3 -I apply_overlay.py <spirenet 目录> <spire-advisor 目录> [--fixups fixups.patch | --no-fixups]

SpireNet v2.2 公开代码载入不了作者同时发布的 v2.2 权重：权重用的是更新的模型（fool_control_v1 等）和新的
观测特征（Calc5 / Calc6）。这些新代码在同一作者的 SpireAdvisor 里：

- mod/HostSrc/**：从新版 SpireHost 原样拷贝的观测编码器等 C# 源码，按它自带的 SOURCES.sha256 逐个核对后覆盖
  到 host/** 对应位置；
- server/spire/*.py：新版 Python 模型、分词器和输入模块，覆盖到 py/spire/。

只认下面固定的两个提交。最后在 SpireNet 根目录写 OVERLAY.json，记下来源提交、修补的哈希和每个文件的处理结果。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SPIRENET_COMMIT = "192d5c650e8156481db515c67fc5fa182e6c7a13"  # SpireNet v2.2（main 最新）
ADVISOR_COMMIT = "5ee19efb6a881a64a13aa5c5f99d633559843925"  # SpireAdvisor v1.7.4（main 最新）


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def copy_file(src_data: bytes, dst: Path) -> str:
    old = dst.read_bytes() if dst.exists() else None
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src_data)
    return "new" if old is None else ("same" if old == src_data else "replaced")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spirenet", type=Path)
    ap.add_argument("advisor", type=Path)
    ap.add_argument("--fixups", type=Path, default=Path(__file__).resolve().with_name("fixups.patch"))
    ap.add_argument("--no-fixups", action="store_true", help="只叠加，不打修补（用来重新生成 fixups.patch）")
    a = ap.parse_args()
    sn, sa = a.spirenet.resolve(), a.advisor.resolve()

    for repo, want in ((sn, SPIRENET_COMMIT), (sa, ADVISOR_COMMIT)):
        got = git(repo, "rev-parse", "HEAD").strip()
        if got != want:
            sys.exit(f"{repo}: HEAD 是 {got}，应为 {want}")
    if (sn / "OVERLAY.json").exists():
        sys.exit(f"{sn} 已经叠加过（有 OVERLAY.json）")
    if git(sn, "status", "--porcelain", "--untracked-files=no").strip():
        sys.exit(f"{sn} 里有改动过的受版本控制文件，请用干净的 v2.2 检出")

    report: dict[str, dict[str, str]] = {"host": {}, "py": {}}

    # 1. C#：只拷 SOURCES.sha256 列出的文件，且内容（按 LF 归一）必须与清单一致
    host_src = sa / "mod" / "HostSrc"
    listed: dict[str, bytes] = {}
    for line in (host_src / "SOURCES.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        digest, rel = line.split(None, 1)
        rel = rel.strip()
        data = lf((host_src / rel).read_bytes())
        if hashlib.sha256(data).hexdigest() != digest:
            sys.exit(f"HostSrc/{rel} 与 SOURCES.sha256 不符")
        listed[rel] = data
    unlisted = {p.relative_to(host_src).as_posix() for p in host_src.rglob("*.cs")} - set(listed)
    if unlisted:
        sys.exit(f"HostSrc 里有不在 SOURCES.sha256 中的源码: {sorted(unlisted)}")
    for rel, data in sorted(listed.items()):
        report["host"][rel] = copy_file(data, sn / "host" / rel)

    # 2. Python：server/spire/*.py -> py/spire/
    for p in sorted((sa / "server" / "spire").glob("*.py")):
        report["py"][p.name] = copy_file(lf(p.read_bytes()), sn / "py" / "spire" / p.name)

    # 3. 本项目的修补
    fixups_sha = None
    if not a.no_fixups:
        patch = a.fixups.resolve()
        git(sn, "apply", "--check", str(patch))
        git(sn, "apply", str(patch))
        fixups_sha = hashlib.sha256(patch.read_bytes()).hexdigest()

    (sn / "OVERLAY.json").write_text(json.dumps({
        "spirenet": SPIRENET_COMMIT, "spire_advisor": ADVISOR_COMMIT, "fixups_sha256": fixups_sha, "files": report,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    for part in ("host", "py"):
        counts: dict[str, int] = {}
        for status in report[part].values():
            counts[status] = counts.get(status, 0) + 1
        print(f"{part}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print("fixups:", "未打" if fixups_sha is None else f"已打 ({fixups_sha[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
