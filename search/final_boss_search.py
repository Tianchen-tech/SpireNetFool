"""Test-time rollouts for low-HP Fool A10 final fights (SpireNet v2.2 overlay)."""
import json
import socket
import tempfile
import time
from pathlib import Path

import torch
from . import exit_teacher as et
from .actor import TorchPolicy
from .gamelog import GameLogger
from .gym import SeedStream
from .schema import G, Kind


def beats(alternative, greedy):
    return sum(a - b for a, b in zip(alternative, greedy, strict=True))


class FinalBossSearch:
    def __init__(self, hosts, net, tok, device, version, output):
        self.hosts = hosts
        self.boss = tok.vocab["enum:RoomType"].entries.index("Boss")
        self.policy = TorchPolicy(net, tok, mode="greedy", seed=0, version=version,
                                  use_graphs=device != "cpu", max_graphs=8, include_pwin=True)
        self.ctx = et.TeacherCtx(tok, net, self.policy, GameLogger(tok.vocab, output, {}),
                                 None, 0, None, int(tok.vocab.hash), 0, version, (), torch.device(device))
        self.temp = tempfile.TemporaryDirectory(prefix="fool-search-", dir="/tmp")
        self.path = str(Path(self.temp.name) / "fork.sock")
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(self.path)
        self.listener.listen(16)
        self.worlds = SeedStream(78132067)
        self.tag = [0]
        self.log = (output / "final-search.jsonl").open("x", buffering=1)
        self.gates = {}

    def close(self):
        self.log.close()
        self.listener.close()
        self.temp.cleanup()
        self.policy.close()

    def emit(self, **record):
        self.log.write(json.dumps(record, allow_nan=False) + "\n")

    def reset(self, env_id):
        self.gates.pop(env_id, None)

    def snapshot_needed(self, env, frame):
        g = frame.gvals
        if not (g[G.IN_COMBAT] and g[G.ACT_INDEX] == 2 and g[G.BOSSES_WON] == 3
                and g[G.ROOM_TYPE] == self.boss):
            return False
        if env.env_id not in self.gates:
            hp, maximum = et._seat0_hp_max(frame)
            if maximum <= 0:
                raise ValueError("Unavailable final boss entry HP")
            active = 4 * hp < 3 * maximum
            self.gates[env.env_id] = (active, set())
            self.emit(event="door", seed=env.job.seed, hp=hp, max_hp=maximum, active=active)
        active, rounds = self.gates[env.env_id]
        return (active and g[G.KIND] == Kind.COMBAT and frame.n_actions >= 2
                and len(rounds) < 2 and int(g[G.COMBAT_ROUND]) not in rounds)

    def choose(self, env, frame, scores, greedy):
        banned = set(env.cycle.active_bans)
        reps, prob, _, _, _ = et.legal_action_stats(self.ctx, frame, scores, banned, greedy)
        if prob > 0.97:
            return greedy
        candidates = [c["row"] for c in et.select_candidates(reps, 3)]
        if len(candidates) < 2:
            return greedy
        assert candidates[0] == greedy and env._pre_cyc is not None
        turn = int(frame.gvals[G.COMBAT_ROUND])
        self.gates[env.env_id][1].add(turn)
        player = et.Player(None, env._pre_hist, env._pre_cyc)
        host = self.hosts[env.env_id]
        # The actor has received the public observation and has not sent its action.
        # Route this host's search reply to the synchronous upstream fork client.
        sink = host._sink
        host.route(None)
        start = time.monotonic()
        record = dict(event="search", seed=env.job.seed, step=int(frame.step_id),
                      turn=turn, greedy=greedy, candidates=candidates)
        choice = greedy
        try:
            def sample(rows, n):
                seeds = [self.worlds.next() for _ in range(n)]
                results = et.eval_candidates_on_seeds(self.ctx, host, frame, player, rows,
                              seeds, 10, self.listener, self.path, self.tag, [], max_child_steps=240)
                values = {row: [item["score"] for item in results[row]] for row in rows}
                if any(len(v) != n or any(x not in (0, 1) for x in v) for v in values.values()):
                    raise ValueError("Expected terminal win/loss for every final-boss rollout")
                return values

            first = sample(candidates, 3)
            record["discovery"] = first
            alt = max(candidates[1:], key=lambda row: sum(first[row]))
            if beats(first[alt], first[greedy]) >= 1:
                second = sample([greedy, alt], 4)
                record["confirmation"] = second
                if beats(second[alt], second[greedy]) >= 1:
                    choice = alt
        except et._ChildAbortedError as exc:
            record["aborted"] = str(exc)
        finally:
            host.route(sink)
            self.emit(**record, chosen=choice, seconds=round(time.monotonic()-start, 3))
        return choice
