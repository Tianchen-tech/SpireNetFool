"""Fine-tune tests on a tiny stand-in network: it learns the corrections, keeps the rest, and saves a checkpoint."""
from collections import OrderedDict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "search"), str(ROOT / "build/search-check/py")]

import distill_finetune as ft
from spire.exit_buffer import ExitRecord, save_exit_shard
from spire.tokenize import Sample

W = 4


class Tok:
    """Batches the action rows' raw slots; the stand-in network scores each action from them."""

    def collate(self, samples):
        B, A = len(samples), max(s.n_actions for s in samples)
        act, mask, glob = torch.zeros((B, A, W)), torch.zeros((B, A), dtype=torch.bool), torch.zeros((B, W))
        for i, s in enumerate(samples):
            n = s.n_actions
            act[i, :n] = torch.from_numpy(s.raw[-n:].astype(np.float32)) / 10
            mask[i, :n] = True
            glob[i] = torch.from_numpy(s.raw[0].astype(np.float32)) / 10
        return {"act": act, "act_mask": mask, "glob": glob}


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        gen = torch.Generator().manual_seed(0)
        self.trunk = torch.nn.Linear(W, W)
        self.act_score = torch.nn.Linear(W, 1)
        self.aux_head = torch.nn.Linear(W, 2)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen))

    def forward(self, batch):
        h = batch["act"] + torch.tanh(self.trunk(batch["act"]))
        logits = self.act_score(h).squeeze(-1).masked_fill(~batch["act_mask"], float("-inf"))
        aux = self.aux_head(torch.tanh(self.trunk(batch["glob"])))
        return {"logits": logits, "pwin_logit": aux[:, 0], "value": aux[:, 1]}


def sample(rng, n_actions):
    counts = (2, 0, 0, n_actions)
    n = sum(counts)
    raw = rng.integers(-10, 11, size=(n, W)).astype(np.int16)
    return Sample(np.zeros(n, np.int8), raw, np.full((n, 3), -1, np.int16), np.zeros((0, 3), np.int16),
                  np.zeros(6, np.int16), counts)


def write_collection(out: Path, n_games=40, decisions=12, seed=1):
    """Games whose 'beam' prefers the action with the largest first slot; elsewhere it keeps the network's choice."""
    rng = np.random.default_rng(seed)
    net, tok = Net(), Tok()
    for g in range(n_games):
        recs = {k: [] for k in ("corrections", "agreements", "anchors")}
        meta = []
        for step in range(decisions):
            s = sample(rng, int(rng.integers(3, 7)))
            with torch.no_grad():
                greedy = int(net(tok.collate([s]))["logits"][0].argmax())
            beam = int(np.argmax(s.raw[-s.n_actions:, 0]))
            kind = "anchors" if step % 3 == 2 else "corrections" if beam != greedy else "agreements"
            target = beam if kind == "corrections" else greedy
            recs[kind].append(ExitRecord(
                sample=s, target_action=target, legal_mask=np.ones(s.n_actions, bool), cand_rows=(greedy, target),
                greedy_action=greedy, gain=0.1 if kind == "corrections" else 0.0, gain_s2=0.0, t_stat=0.0,
                dv_after=0.0, p_old=0.2, p_group_old=0.2, teacher_version=255133, stage="boss_b", verb="PLAY_CARD",
                char="FOOL"))
            meta.append({"kind": kind, "step": step, "target": "boss_b", "action": target, "greedy": greedy,
                         "first_diff": kind == "corrections"})
        shards = {k: str(save_exit_shard(out / "shards" / k, "game", g, r, max_shards=0).relative_to(out))
                  for k, r in recs.items() if r}
        (out / f"pair-{g:03d}.json").write_text(json.dumps(
            {"idx": g, "seed": f"SEED{g:08d}", "records": meta, "shards": shards}))


def args(**kw):
    base = dict(eval_batch=64, seed=0, min_gain=0.05, first_diff_only=False, scope="all", lr=0.03, warmup=1,
                steps=80, batch_corr=16, batch_keep=32, keep_coef=1.0, value_coef=1.0, target_cap=0.9, eval_every=40)
    return SimpleNamespace(**{**base, **kw})


def test_split_by_seed_is_stable():
    seeds = [f"S{i}" for i in range(2000)]
    held = [s for s in seeds if ft.held_out(s, 0.2)]
    assert 300 < len(held) < 500 and held == [s for s in seeds if ft.held_out(s, 0.2)]
    assert not any(ft.held_out(s, 0.0) for s in seeds)
    assert set(held) <= {s for s in seeds if ft.held_out(s, 0.5)}
    folds = [[s for s in seeds if ft.held_out(s, 0.2, (k, 5))] for k in range(5)]
    assert sorted(x for f in folds for x in f) == sorted(seeds) and all(300 < len(f) < 500 for f in folds)


def run(items, **kw):
    return ft.finetune(Net(), Tok(), items, args(**kw), torch.device("cpu"), False, log=lambda s: None)


def test_finetune_learns_corrections_and_the_keep_term_holds_the_rest(tmp_path):
    write_collection(tmp_path)
    items = ft.load_items([tmp_path], 0.25)
    assert {it.held for it in items} == {False, True}
    assert all(len({it.held for it in items if it.seed == s}) == 1 for s in {it.seed for it in items})
    lines = []
    free = ft.finetune(Net(), Tok(), items, args(keep_coef=0.0), torch.device("cpu"), False, log=lines.append)
    kept = run(items, keep_coef=5.0)
    assert [row["step"] for row in free["curve"]] == [0, 40, 80] and len(lines) == 3
    for report in (free, kept):
        assert report["checks"] == {"records": len(items), "base_reproduces_choice": 1.0,
                                    "base_differs_from_record": 0, "legal_mismatch": 0, "illegal_targets": 0}
        for split in ("train", "held"):
            before, after = report["before"][split], report["after"][split]
            assert before["corrections"]["hit"] == 0 and before["keep"]["flips"] == 0
            assert before["keep"]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
            assert after["corrections"]["p_target_mean"] > before["corrections"]["p_target_mean"]
    # Without the keep term the 'beam' rule is learned, on unseen games too, at the cost of many other choices.
    assert free["after"]["train"]["corrections"]["hit_rate"] > 0.7
    assert free["after"]["held"]["corrections"]["hit_rate"] > 0.7
    # The keep term holds the other decisions: far fewer flips and a much smaller KL, none where the two agree.
    k, f = kept["after"]["train"]["keep"], free["after"]["train"]["keep"]
    assert k["flip_rate"] < f["flip_rate"] / 2 and k["kl_mean"] < f["kl_mean"] / 4
    assert k["by_kind"]["agreements"]["flips"] == 0
    data = free["data"]
    assert data["train_corrections_used"] == data["records"]["train"]["corrections"] > 0
    assert data["train_keep_used"] == data["records"]["train"]["agreements"] + data["records"]["train"]["anchors"]
    json.dumps(free)  # the report is plain JSON


def test_head_scope_cannot_move_the_value_heads(tmp_path):
    write_collection(tmp_path, n_games=12)
    report = run(ft.load_items([tmp_path], 0.25), scope="head", keep_coef=0.0)
    after, before = report["after"]["train"], report["before"]["train"]
    assert after["keep"]["dpwin_abs_max"] == 0.0  # the value heads read the frozen trunk only
    assert after["corrections"]["p_target_mean"] > before["corrections"]["p_target_mean"]


def test_filters_and_no_corrections_error(tmp_path):
    write_collection(tmp_path, n_games=6)
    items = ft.load_items([tmp_path], 0.0)
    corr, keep = ft.split_sets(items, args())
    assert corr and keep and all(it.kind == "corrections" for it in corr)
    assert not ft.split_sets(items, args(min_gain=0.2))[0]
    with pytest.raises(ValueError, match="no train corrections"):
        ft.finetune(Net(), Tok(), items, args(min_gain=0.2), torch.device("cpu"), False, log=lambda s: None)


def test_checkpoint_keeps_format_version_and_records_provenance(tmp_path):
    base = tmp_path / "base.pt"
    net = Net()
    torch.save({"format": 1, "config": {"lr": 1e-5, "betas": (0.9, 0.999)}, "counters": {"version": 255133},
                "extra": {"vocab_hash": 1, "catalog_hash": 2}, "ema": OrderedDict(net.state_dict()),
                "ret_moments": {}}, base)
    with torch.no_grad():
        net.act_score.bias.add_(1.0)
    dest = tmp_path / "distilled.pt"
    ft.save_checkpoint(base, net, dest, {"base": "base.pt", "seeds": ["A"], "args": {"lr": 1e-5}})
    ck = torch.load(dest, map_location="cpu", weights_only=True)
    assert ck["counters"] == {"version": 255133} and ck["extra"]["vocab_hash"] == 1
    assert ck["extra"]["distill"]["seeds"] == ["A"]
    assert torch.equal(ck["ema"]["act_score.bias"], net.act_score.bias) and list(ck["ema"]) == list(net.state_dict())
    other = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="do not match"):
        ft.save_checkpoint(base, other, tmp_path / "bad.pt", {})


def test_trainable_scopes():
    net = Net()
    assert len(ft.trainable(net, "all")) == 6
    head = ft.trainable(net, "head")
    assert head == [net.act_score.weight, net.act_score.bias] and not net.trunk.weight.requires_grad
    with pytest.raises(ValueError):
        ft.trainable(torch.nn.Linear(2, 2), "head")
