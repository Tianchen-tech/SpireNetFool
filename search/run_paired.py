"""Run a same-runtime Fool A10 policy comparison on a preselected development panel."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def paired_report(arms, events, elapsed, device):
    pairs = []
    doors = {e["seed"]: e for e in events if e["event"] == "door"}
    probes = [e for e in events if e["event"] == "search"]
    assert all(doors[e["seed"]]["active"] for e in probes)
    changed = {e["seed"] for e in probes if e["chosen"] != e["greedy"]}
    for seed, off in arms["off"].items():
        on = arms["on"][seed]
        hp = on["boss_start_team_hp"]
        door = doors.get(seed)
        assert (door is not None) == (len(hp) == 4)
        if door:
            assert abs(door["hp"]/door["max_hp"] - hp[3]) <= 0.000051
        same_entry = (off["boss_start_team_hp"] == hp and off["act3_door_deck"] == on["act3_door_deck"])
        matches = all(off[k] == on[k] for k in ("result","floor","decisions","bosses_won"))
        pairs.append(dict(seed=seed, off=off["result"], on=on["result"], off_hp=off["boss_start_team_hp"],
                          on_hp=hp, same_entry=same_entry, changed_action=seed in changed,
                          unchanged_policy_diverged=seed not in changed and not matches))
    return dict(device=device, paired=pairs, seconds=elapsed,
                rescues=sum(p["off"]=="loss" and p["on"]=="win" for p in pairs),
                regressions=sum(p["off"]=="win" and p["on"]=="loss" for p in pairs),
                entry_mismatches=sum(not p['same_entry'] for p in pairs),
                unchanged_policy_divergences=sum(p['unchanged_policy_diverged'] for p in pairs),
                searches=len(probes), overrides=sum(e["chosen"]!=e["greedy"] for e in probes),
                changed_seeds=len(changed), aborted_searches=sum("aborted" in e for e in probes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, panel, repo = args.output.resolve(), args.panel.resolve(), args.repo.resolve()
    definition = json.loads(panel.read_text())
    seeds = definition['seeds']
    assert len(seeds) == len(set(seeds)) and definition['lineups'] == ['FOOL'] and definition['ascensions'] == [10]
    root.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-B", "-m", "spire.habit_eval", "--checkpoint",
            "../checkpoints/FOOL-s44fr4-h15-v255133-ema.pt", "--host-config", "configs/hosts/colab_search.toml",
            "--habit", "baseline", "--commit-select", "on", "--removal-rule", "configs/removal-ratings.json",
            "--rules-mode", "free", "--plan-fixed", "0", "--plans-file", "configs/fool_ban_melody_v01140.json",
            "--envs", "1", "--gamelog-games", "0", "--panel", str(panel), "--round-budget-s", "2400"]
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    paths = ['py/spire/actor.py','py/spire/habit_eval.py','py/spire/final_boss_search.py','OVERLAY.json']
    protocol = dict(argv=argv, device=device, seeds=seeds, code_sha256={f:digest(repo/f) for f in paths})
    manifest = root/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("Existing output belongs to a different protocol")
    manifest.write_text(json.dumps(protocol, indent=2))
    arms, elapsed = {}, {}
    for arm in ("off","on"):
        folder = root/arm
        if not (folder/"summary.json").exists():
            if folder.exists():
                folder.rename(root/f"{arm}-incomplete-{time.time_ns()}")
            print(f"{arm} 开始", flush=True)
            with (root/f"{arm}.log").open("w") as log:
                command = argv + ["--out", str(folder)] + (["--final-boss-search"] if arm == "on" else [])
                status = subprocess.run(command, cwd=repo/"py", stdout=log, stderr=subprocess.STDOUT)
            if status.returncode:
                raise RuntimeError((root/f"{arm}.log").read_text()[-3500:])
        summary = json.loads((folder/"summary.json").read_text())
        rows = list(map(json.loads,(folder/"games.jsonl").read_text().splitlines()))
        by_seed = {x['seed']:x for x in rows}
        assert not summary['partial'] and not summary['summary']['all']['failures'] and not summary['games_at_cap']
        assert summary['info']['version'] == 255133 and bool(summary['info'].get('final_boss_search')) == (arm == 'on')
        assert len(rows)==len(seeds) and set(by_seed)==set(seeds) and all(x['result'] in ('win','loss') for x in rows)
        arms[arm],elapsed[arm] = by_seed,summary['seconds']
        print(f"{arm}: {sum(r['win'] for r in rows)}/{len(rows)}, {elapsed[arm]:.0f} 秒",flush=True)
    events = list(map(json.loads,(root/'on/final-search.jsonl').read_text().splitlines()))
    report = paired_report(arms,events,elapsed,device)
    (root/'paired.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='paired'}),flush=True)


if __name__ == '__main__':
    main()
