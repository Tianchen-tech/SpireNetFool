#!/usr/bin/env python3
"""汇总作者 exit_teacher 的第 3 幕 Boss 配对 A/B（--ab-paired-lift --only-boss-act 3 --joint-double-boss）。

    python3 -I summarize_boss_ab.py <记录目录> [--out summary.json]

记录目录下每个 a*/ 子目录是一次运行：argv.json 加每个进程一个 <进程号>.jsonl（exit_teacher 的标准输出）。
每一对：对照组（OFF）用原策略打完整局，打到第 3 幕 Boss 时搜索组（ON）用同一个种子重打，在两场 Boss 战里搜索。

核查（不通过的对不计入结果，单独列出）：
  - 搜索组那一局的记录存在、种子相同、也打到了 Boss 门口，进门时的 Boss、血量、血上限与对照组相同；
  - 同一个种子只算一次。
另外列出“一个动作也没改、结果却不同”的对：搜索组在门口之后若没改动作，应与对照组完全一样，出现就说明重打不确定。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

# dev1000（同一权重、habit_eval 贪心、16 局并行）：1000 局里 916 局打到第 3 幕 Boss，其中 834 局赢
DEV1000_DOOR = (834, 916, 1000)

# 搜索组每局的搜索统计（exit_teacher 的 game 事件）
SEARCH_KEYS = ("searched_decs", "overrides", "s2_decs", "s3_decs", "s1_zero_var", "s2_rej_gain", "s2_rej_t",
               "s2_rej_dv", "skip_pwin_hi", "skip_pwin_lo", "skip_conf", "child_aborts")


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    """读一个进程的输出；被打断时最后一行可能不完整，跳过并计数。"""
    events, bad = [], 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(ev, dict):
                events.append(ev)
            else:
                bad += 1
    return events, bad


def mcnemar_p(gained: int, lost: int) -> float:
    """配对比较的精确 McNemar 检验（只看结果不同的对，双侧）。"""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def audit_pair(pair: dict, on: dict | None) -> str | None:
    if on is None:
        return "搜索组记录缺失"
    if on.get("seed") != pair.get("seed"):
        return "种子对不上"
    if not on.get("door_reached"):
        return "搜索组没打到 Boss 门口"
    if (on.get("door_boss_name") or "") != (pair.get("boss_name") or ""):
        return "进门时的 Boss 不同"
    if on.get("door_start_hp") != pair.get("start_hp") or on.get("door_max_hp") != pair.get("max_hp"):
        return "进门时的血量不同"
    return None


def load_attempts(root: Path) -> list[tuple[Path, dict]]:
    out = []
    for att in sorted(p for p in Path(root).iterdir() if p.is_dir() and p.name.startswith("a")):
        argv = att / "argv.json"
        if argv.is_file():
            out.append((att, json.loads(argv.read_text(encoding="utf-8"))))
    return out


def summarize(root: Path) -> dict:
    attempts = load_attempts(root)
    settings = {json.dumps(argv["args"]) for _, argv in attempts}
    if len(settings) > 1:
        raise SystemExit(f"{root} 下各次运行的 exit_teacher 参数不一样，不能合并：{sorted(settings)}")

    pairs: list[dict] = []
    issues: Counter[str] = Counter()
    examples: list[dict] = []
    seen: set[str] = set()
    workers: list[dict] = []
    skips = recovered = bad_lines = door_seeds = 0
    for att, argv in attempts:
        for wid in argv["workers"]:
            path = att / f"{wid}.jsonl"
            events, bad = read_jsonl(path) if path.is_file() else ([], 0)
            bad_lines += bad
            ons = {e.get("game"): e for e in events if e.get("event") == "game"}
            n_ok = 0
            for e in events:
                kind = e.get("event")
                if kind == "ab_skip":
                    skips += 1
                elif kind == "host_recovered":
                    recovered += 1
                elif kind == "ab_pair":
                    door_seeds += 1
                    on = ons.get(e.get("pair"))
                    why = audit_pair(e, on)
                    if why is None and e["seed"] in seen:
                        why = "种子重复"
                    if why is not None:
                        issues[why] += 1
                        if len(examples) < 10:
                            examples.append({"attempt": att.name, "worker": wid, "pair": e.get("pair"),
                                             "seed": e.get("seed"), "problem": why})
                        continue
                    seen.add(e["seed"])
                    assert on is not None
                    rec = dict(e, attempt=att.name)
                    for k in SEARCH_KEYS:
                        rec[k] = int(on.get(k, 0) or 0)
                    rec["overrides"] = int(on.get("overrides", 0) or 0)
                    pairs.append(rec)
                    n_ok += 1
            err = att / f"{wid}.err"
            workers.append({
                "attempt": att.name, "worker": wid, "max_games": argv.get("max_games"), "pairs": n_ok,
                "finished": any(e.get("event") == "ab_boss_summary" for e in events),
                "err_bytes": err.stat().st_size if err.is_file() else None,
            })

    n = len(pairs)
    won_off = sum(bool(p["door_won_off"]) for p in pairs)
    won_on = sum(bool(p["door_won_on"]) for p in pairs)
    gained = sum(bool(p["door_won_on"]) and not p["door_won_off"] for p in pairs)
    lost = sum(bool(p["door_won_off"]) and not p["door_won_on"] for p in pairs)
    a_off = sum(bool(p.get("boss_a_won_off")) for p in pairs)
    a_on = sum(bool(p.get("boss_a_won_on")) for p in pairs)
    a_gained = sum(bool(p.get("boss_a_won_on")) and not p.get("boss_a_won_off") for p in pairs)
    a_lost = sum(bool(p.get("boss_a_won_off")) and not p.get("boss_a_won_on") for p in pairs)
    both = [p for p in pairs if p["door_won_off"] and p["door_won_on"]]
    # 赢下的最后一战，exit_teacher 记的结束血量是 0（整局已结束），两场合计的掉血总等于进门血量，比不出差别：
    # 只比第一个 Boss（两边都赢了它的对）
    both_a = [p for p in pairs if p.get("boss_a_won_off") and p.get("boss_a_won_on")
              and p.get("boss_a_hp_lost_off") is not None and p.get("boss_a_hp_lost_on") is not None]
    unexplained = [p["seed"] for p in pairs if p["overrides"] == 0 and (
        p["door_won_off"] != p["door_won_on"] or p.get("door_hp_lost_off") != p.get("door_hp_lost_on")
        or p.get("boss_a_hp_lost_off") != p.get("boss_a_hp_lost_on"))]
    searched = [p for p in pairs if p["searched_decs"] > 0]
    by_boss: dict[str, dict] = {}
    for p in pairs:
        b = by_boss.setdefault(f"{p.get('boss_name')} → {p.get('boss_b_name')}",
                               {"pairs": 0, "won_off": 0, "won_on": 0, "searched": 0, "overrides": 0})
        b["pairs"] += 1
        b["won_off"] += bool(p["door_won_off"])
        b["won_on"] += bool(p["door_won_on"])
        b["searched"] += p["searched_decs"]
        b["overrides"] += p["overrides"]

    def mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 2) if xs else None

    d_won, d_door, d_all = DEV1000_DOOR
    return {
        "pairs": n,
        "won_off": won_off,
        "won_on": won_on,
        "win_rate_off": round(won_off / n, 4) if n else None,
        "win_rate_on": round(won_on / n, 4) if n else None,
        "wilson95_off": [round(x, 4) for x in wilson(won_off, n)],
        "gained": gained,
        "lost": lost,
        "lift_pp": round(100.0 * (gained - lost) / n, 2) if n else None,
        "mcnemar_p": round(mcnemar_p(gained, lost), 4),
        "boss_a": {"won_off": a_off, "won_on": a_on, "gained": a_gained, "lost": a_lost},
        "both_won": len(both),
        "boss_a_both_won": len(both_a),
        "boss_a_hp_saved_mean": mean([p["boss_a_hp_lost_off"] - p["boss_a_hp_lost_on"] for p in both_a]),
        "boss_a_hp_differs": sum(p["boss_a_hp_lost_off"] != p["boss_a_hp_lost_on"] for p in both_a),
        "search": {
            "pairs_searched": len(searched),
            "pairs_with_override": sum(p["overrides"] > 0 for p in pairs),
            **{k: sum(p[k] for p in pairs) for k in SEARCH_KEYS},
        },
        "outcome_changed_seeds": [p["seed"] for p in pairs if p["door_won_off"] != p["door_won_on"]],
        "unexplained_differences": unexplained,
        "wall_s": {
            "off_mean": mean([p["wall_s_off"] for p in pairs]),
            "on_mean": mean([p["wall_s_on"] for p in pairs]),
            "on_mean_searched": mean([p["wall_s_on"] for p in searched]),
            "on_max": max((p["wall_s_on"] for p in pairs), default=None),
        },
        "by_boss": dict(sorted(by_boss.items(), key=lambda kv: -kv[1]["pairs"])),
        "door_seeds": door_seeds,
        "skipped_seeds": skips,
        "door_reach_rate": round(door_seeds / (door_seeds + skips), 4) if door_seeds + skips else None,
        "dev1000_reference": {"door_won": d_won, "door_games": d_door, "games": d_all,
                              "door_win_rate": round(d_won / d_door, 4), "door_reach_rate": round(d_door / d_all, 4)},
        "audit": {"excluded": dict(issues), "examples": examples, "bad_lines": bad_lines,
                  "host_recovered": recovered},
        "attempts": [att.name for att, _ in attempts],
        "args": json.loads(next(iter(settings))) if settings else None,
        "workers": workers,
    }


def report(s: dict) -> str:
    n = s["pairs"]
    if n == 0:
        return "还没有完成的对。"
    pct = lambda k, m: f"{k}/{m} = {100.0 * k / m:.1f}%" if m else f"{k}/0"
    ref = s["dev1000_reference"]
    lo, hi = s["wilson95_off"]
    se = s["search"]
    w = s["wall_s"]
    a = s["boss_a"]
    lines = [
        f"第 3 幕 Boss 配对 A/B：{n} 对（{len(s['attempts'])} 次运行，{len(s['workers'])} 个进程）",
        f"  原策略赢 {pct(s['won_off'], n)}（95% 区间 {lo:.1%}–{hi:.1%}；"
        f"dev1000 打到第 3 幕 Boss 的局赢 {pct(ref['door_won'], ref['door_games'])}）",
        f"  搜索后赢 {pct(s['won_on'], n)}",
        f"  搜索救回 {s['gained']} 局、弄输 {s['lost']} 局：提升 {s['lift_pp']:+.2f} 个百分点"
        f"（精确 McNemar 双侧 p = {s['mcnemar_p']:.3f}）",
        f"  第一个 Boss：原策略赢 {a['won_off']}，搜索后赢 {a['won_on']}（救回 {a['gained']}、弄输 {a['lost']}）",
        f"  有搜索的对 {se['pairs_searched']}/{n}，共搜索 {se['searched_decs']} 个决策，改了 {se['overrides']} 个动作"
        f"（{se['pairs_with_override']} 对有改动）",
        f"  进入第二轮验证的决策 {se['s2_decs']} 个，被筛掉：收益不够 {se['s2_rej_gain']}、t 值不够 {se['s2_rej_t']}、"
        f"价值差不为正 {se['s2_rej_dv']}；第一轮各候选无差别 {se['s1_zero_var']}；第三轮 {se['s3_decs']}；"
        f"子进程中止 {se['child_aborts']}",
        f"  因估计胜率 ≥ 0.94 跳过的决策 {se['skip_pwin_hi']} 个",
        f"  第一个 Boss 两边都赢的 {s['boss_a_both_won']} 对：搜索组平均少掉 {s['boss_a_hp_saved_mean']} 点血"
        f"（血量不同的 {s['boss_a_hp_differs']} 对；赢下的最后一战记录的结束血量是 0，两场合计比不出血量）",
        f"  用时：对照组平均 {w['off_mean']} 秒/局，搜索组平均 {w['on_mean']} 秒/局"
        f"（有搜索的局平均 {w['on_mean_searched']} 秒，最长 {w['on_max']} 秒）",
        f"  打到第 3 幕 Boss 的种子 {pct(s['door_seeds'], s['door_seeds'] + s['skipped_seeds'])}"
        f"（dev1000：{pct(ref['door_games'], ref['games'])}）",
        f"  核查：排除 {sum(s['audit']['excluded'].values())} 对"
        f"{'（' + '，'.join(f'{k} {v}' for k, v in s['audit']['excluded'].items()) + '）' if s['audit']['excluded'] else ''}；"
        f"没改动作却结果不同 {len(s['unexplained_differences'])} 对；宿主出错重开 {s['audit']['host_recovered']} 次；"
        f"坏行 {s['audit']['bad_lines']}",
    ]
    if s["outcome_changed_seeds"]:
        lines.append(f"  结果不同的种子：{', '.join(s['outcome_changed_seeds'])}")
    lines.append("  按 Boss 组合（对数 / 原策略赢 / 搜索后赢 / 搜索决策 / 改动）：")
    for name, b in s["by_boss"].items():
        lines.append(f"    {name}: {b['pairs']} / {b['won_off']} / {b['won_on']} / {b['searched']} / {b['overrides']}")
    unfinished = [f"{x['attempt']}/{x['worker']}" for x in s["workers"] if not x["finished"]]
    if unfinished:
        lines.append(f"  没正常结束的进程：{', '.join(unfinished)}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    s = summarize(a.root)
    print(report(s))
    if a.out:
        a.out.write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
