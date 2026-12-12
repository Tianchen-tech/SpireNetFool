"""Fine-tune the FOOL network toward the turn beam's corrections while keeping its other decisions (distillation).

    python distill_finetune.py --data DIR [DIR ...] --out OUT [--checkpoint BASE.pt] [--host-config TOML]
        [--scope all|head] [--steps 300] [--lr 1e-5] [--batch-corr 32] [--batch-keep 64] [--keep-coef 1]
        [--value-coef 1] [--target-cap 0.6] [--min-gain 0.05] [--first-diff-only] [--holdout 0.2 | --fold K/N]
    python distill_finetune.py --eval-only CANDIDATE.pt --data DIR [DIR ...] --out OUT   (check another checkpoint)

Data: distill_collect.py directories. Games are split by seed (a stable hash, --holdout share) into train and held-out
games; nothing of a held-out game is trained on. --fold K/N holds out fold K of N instead (hash mod N), so that N runs
see every game held out once: with few corrections, the only way to measure how far they carry to unseen games.

Loss per step, on a batch of train corrections and train "keep" decisions (agreements and anchors):
  weighted cross-entropy toward the beam's action on corrections (weight clip(gain / 0.08, 0.5, 3), as in the author's
  ExIt step; a correction stops pushing once p(beam action) >= --target-cap),
  + keep-coef x KL(base || new) over the legal actions of the keep decisions,
  + value-coef x squared change of the win logit and value on all of them,
so the network learns the corrections and changes as little else as possible. --scope head trains only the action
scorer (act_refs, act_ctx, act_score): the value heads then cannot change at all.

Report (OUT/report.json, and printed), before and after, for train and held-out games:
  corrections: share where the network's top action is the beam's (the base is 0 by construction), mean p(beam action);
  keep: share whose top action changed, mean KL(base || new), mean and max |change of P(win)|;
  checks: the base reproduces the recorded network choice, and its legal actions are the recorded ones (the stored
  inputs are complete).
OUT/distilled.pt is a checkpoint in the base's format and version (search tools load it unchanged), with
extra["distill"] saying how it was made.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

from distill_collect import KINDS, load_games
from spire.distributions import legal_uniform_log_probs
from spire.exit_buffer import ExitRecord

KEEP_KINDS = ("agreements", "anchors")
HEAD_MODULES = ("act_refs", "act_ctx", "act_score")
GAIN_SCALE, WEIGHT_MIN, WEIGHT_MAX = 0.08, 0.5, 3.0  # spire.learner's exit_gain_scale / exit_weight_min / _max


def held_out(seed: str, share: float, fold: tuple[int, int] | None = None) -> bool:
    """Stable split by seed: the same seed is on the same side in every run and data set. ``fold`` = (k, n): held out
    when the hash is k mod n (the folds of one n partition the seeds)."""
    h = int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16)
    return h % fold[1] == fold[0] if fold else h < share * 2 ** 32


@dataclass
class Item:
    rec: ExitRecord
    meta: dict
    kind: str
    seed: str
    held: bool


@dataclass
class Pred:
    """The network's output on one record: log-probabilities over its legal actions (0 elsewhere)."""
    logp: torch.Tensor  # (n_actions,) float32, CPU
    legal: torch.Tensor  # (n_actions,) bool: recorded legal and finite in the network's own logits
    pwin_logit: float
    value: float
    top1: int
    legal_match: bool  # the network's own legal actions equal the recorded ones


def load_items(dirs: Sequence[Path], holdout: float, vocab_hash: int | None = None,
               fold: tuple[int, int] | None = None) -> list[Item]:
    items, seen = [], set()
    for d in dirs:
        for game in load_games(Path(d), vocab_hash):
            if game["seed"] in seen:
                raise ValueError(f"seed {game['seed']} appears twice in the data")
            seen.add(game["seed"])
            held = held_out(game["seed"], holdout, fold)
            for kind in KINDS:
                items.extend(Item(rec, meta, kind, game["seed"], held) for meta, rec in game["data"][kind])
    return items


def forward(net, tok, recs: Sequence[ExitRecord], device: torch.device, autocast: bool):
    """Logits masked to the recorded legal actions, log-probabilities, P(win) logit, value, and the legal check."""
    batch = {k: v.to(device, non_blocking=True) for k, v in tok.collate([r.sample for r in recs]).items()}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
        out = net(batch)
    logits = out["logits"].float()
    stored = torch.zeros_like(logits, dtype=torch.bool)
    for i, r in enumerate(recs):
        stored[i, :len(r.legal_mask)] = torch.as_tensor(r.legal_mask, device=logits.device)
    own = torch.isfinite(logits)
    logits = logits.masked_fill(~stored, float("-inf"))
    return (logits, legal_uniform_log_probs(logits), out["pwin_logit"].float(), out["value"].float(),
            (own == stored).all(1))


@torch.no_grad()
def predict(net, tok, items: Sequence[Item], device: torch.device, autocast: bool, batch_size: int) -> list[Pred]:
    order = sorted(range(len(items)), key=lambda i: items[i].rec.sample.n_tokens)  # less padding per batch
    preds: list[Pred | None] = [None] * len(items)
    for lo in range(0, len(order), batch_size):
        idx = order[lo:lo + batch_size]
        logits, logp, pwin, value, match = forward(net, tok, [items[i].rec for i in idx], device, autocast)
        for j, i in enumerate(idx):
            n = items[i].rec.sample.n_actions
            preds[i] = Pred(logp[j, :n].cpu(), torch.isfinite(logits[j, :n]).cpu(), float(pwin[j]), float(value[j]),
                            int(logits[j, :n].argmax()), bool(match[j]))
    return preds  # type: ignore[return-value]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


def p_action(pred: Pred, action: int) -> float:
    return math.exp(float(pred.logp[action])) if bool(pred.legal[action]) else 0.0


def kl_base_new(base: Pred, new: Pred) -> float:
    p = torch.where(base.legal, base.logp.exp(), 0.0)
    return float((p * (base.logp - new.logp)).sum())


def metrics(items: Sequence[Item], base: Sequence[Pred], new: Sequence[Pred]) -> dict[str, Any]:
    """Correction and keep metrics of ``new`` (base = the network before fine-tuning) on one set of records."""
    corr = [i for i, it in enumerate(items) if it.kind == "corrections"]
    keep = [i for i, it in enumerate(items) if it.kind in KEEP_KINDS]
    hit = [new[i].top1 == items[i].rec.target_action for i in corr]
    by_target: dict[str, list[int]] = {}
    for i, h in zip(corr, hit):
        row = by_target.setdefault(items[i].meta["target"], [0, 0])
        row[0] += int(h)
        row[1] += 1
    first = [h for i, h in zip(corr, hit) if items[i].meta.get("first_diff")]
    flips = [new[i].top1 != base[i].top1 for i in keep]  # changed by the fine-tune (not bf16 noise vs. the record)
    dpwin = [abs(_sigmoid(new[i].pwin_logit) - _sigmoid(base[i].pwin_logit)) for i in keep]
    by_kind = {k: {"n": sum(items[i].kind == k for i in keep),
                   "flips": sum(f for i, f in zip(keep, flips) if items[i].kind == k)} for k in KEEP_KINDS}
    return {
        "corrections": {
            "n": len(corr), "hit": int(sum(hit)), "hit_rate": _mean(hit),
            "p_target_mean": _mean([p_action(new[i], items[i].rec.target_action) for i in corr]),
            "first_diff": {"n": len(first), "hit": int(sum(first))},
            "by_target": {t: {"hit": h, "n": n} for t, (h, n) in sorted(by_target.items())},
        },
        "keep": {
            "n": len(keep), "flips": int(sum(flips)), "flip_rate": _mean(flips),
            "kl_mean": _mean([kl_base_new(base[i], new[i]) for i in keep]),
            "dpwin_abs_mean": _mean(dpwin), "dpwin_abs_max": max(dpwin, default=None), "by_kind": by_kind,
            # how sure the network was of the choice it gave up: near 0.5 or below means a near tie
            "flipped_base_p_median": (float(np.median([p_action(base[i], base[i].top1) for i, f in zip(keep, flips) if f]))
                                      if any(flips) else None),
        },
    }


def _mean(xs) -> float | None:
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def checks(items: Sequence[Item], base: Sequence[Pred]) -> dict[str, Any]:
    reproduced = [p.top1 == it.rec.greedy_action for it, p in zip(items, base)]
    return {
        "records": len(items),
        "base_reproduces_choice": _mean(reproduced),
        "base_differs_from_record": int(len(reproduced) - sum(reproduced)),
        "legal_mismatch": int(sum(not p.legal_match for p in base)),
        "illegal_targets": int(sum(not bool(p.legal[it.rec.target_action]) for it, p in zip(items, base))),
    }


def trainable(net, scope: str) -> list[torch.nn.Parameter]:
    params = []
    for name, p in net.named_parameters():
        p.requires_grad_(scope == "all" or name.split(".")[0] in HEAD_MODULES)
        if p.requires_grad:
            params.append(p)
    if not params:
        raise ValueError(f"no parameters to train in scope {scope!r}")
    return params


def train_step(net, tok, opt, params, corr: Sequence[Item], keep: Sequence[Item], base: dict[int, Pred],
               args: argparse.Namespace, device: torch.device, autocast: bool) -> dict[str, float]:
    items = [*corr, *keep]
    logits, logp, pwin, value, _ = forward(net, tok, [it.rec for it in items], device, autocast)
    nc = len(corr)
    tgt = torch.as_tensor([it.rec.target_action for it in corr], device=device)
    tgt_logp = logp[:nc].gather(1, tgt[:, None]).squeeze(1)
    w = torch.as_tensor([min(WEIGHT_MAX, max(WEIGHT_MIN, it.rec.gain / GAIN_SCALE)) for it in corr],
                        dtype=torch.float32, device=device)
    active = (tgt_logp.detach().exp() < args.target_cap).float() if args.target_cap > 0 else torch.ones_like(w)
    ce = (w * active * -tgt_logp).sum() / w.sum()
    A = logits.shape[1]
    b_logp = torch.zeros((len(items), A), device=device)
    b_legal = torch.zeros((len(items), A), dtype=torch.bool, device=device)
    for i, it in enumerate(items):
        p = base[id(it)]
        b_logp[i, :len(p.logp)] = p.logp.to(device)
        b_legal[i, :len(p.legal)] = p.legal.to(device)
    kl = torch.zeros((), device=device)
    if keep:
        p_base = torch.where(b_legal[nc:], b_logp[nc:].exp(), 0.0)
        kl = (p_base * (b_logp[nc:] - logp[nc:])).sum(1).mean()
    b_pwin = torch.as_tensor([base[id(it)].pwin_logit for it in items], device=device)
    b_value = torch.as_tensor([base[id(it)].value for it in items], device=device)
    vterm = ((pwin - b_pwin) ** 2 + (value - b_value) ** 2).mean()
    loss = ce + args.keep_coef * kl + args.value_coef * vterm
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if torch.isfinite(grad_norm):
        opt.step()
    return {"loss": loss.item(), "ce": ce.item(), "kl": kl.item(), "value": vterm.item(),
            "active": active.mean().item(), "grad_norm": grad_norm.item()}


def split_sets(items: Sequence[Item], args: argparse.Namespace) -> tuple[list[Item], list[Item]]:
    """Train corrections (gain and first-departure filters) and train keep decisions."""
    corr = [it for it in items if not it.held and it.kind == "corrections" and it.rec.gain >= args.min_gain
            and (it.meta.get("first_diff") or not args.first_diff_only)]
    keep = [it for it in items if not it.held and it.kind in KEEP_KINDS]
    return corr, keep


def finetune(net, tok, items: list[Item], args: argparse.Namespace, device: torch.device, autocast: bool,
             log=print) -> dict[str, Any]:
    """Fine-tune ``net`` in place on the train records; returns the report (base outputs cached first)."""
    start = time.monotonic()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net.eval()  # the live network runs in eval mode; nothing here depends on dropout
    base_list = predict(net, tok, items, device, autocast, args.eval_batch)
    base = {id(it): p for it, p in zip(items, base_list)}
    usable = [it for it, p in zip(items, base_list) if bool(p.legal[it.rec.target_action])]
    corr, keep = split_sets(usable, args)
    if not corr:
        raise ValueError("no train corrections (check --min-gain, --first-diff-only and --holdout)")
    sets = {"train": [i for i, it in enumerate(items) if not it.held],
            "held": [i for i, it in enumerate(items) if it.held]}

    def evaluate(step: int) -> dict[str, Any]:
        new = predict(net, tok, items, device, autocast, args.eval_batch)
        row = {"step": step}
        for name, idx in sets.items():
            row[name] = metrics([items[i] for i in idx], [base_list[i] for i in idx], [new[i] for i in idx])
        return row

    report: dict[str, Any] = {
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items()},
        "data": {"games": len({it.seed for it in items}), "held_games": len({it.seed for it in items if it.held}),
                 "records": {name: {k: sum(items[i].kind == k for i in idx) for k in KINDS}
                             for name, idx in sets.items()},
                 "train_corrections_used": len(corr), "train_keep_used": len(keep)},
        "checks": checks(items, base_list),
    }
    curve = [evaluate(0)]
    log(f"step 0: {brief(curve[-1])}")
    params = trainable(net, args.scope)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-5, weight_decay=0.0)
    losses: list[dict[str, float]] = []
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / max(1, args.warmup))
        bc = [corr[i] for i in rng.choice(len(corr), size=args.batch_corr, replace=True)]
        bk = [keep[i] for i in rng.choice(len(keep), size=min(args.batch_keep, len(keep)), replace=False)] \
            if keep and args.batch_keep else []
        losses.append(train_step(net, tok, opt, params, bc, bk, base, args, device, autocast))
        if step % args.eval_every == 0 or step == args.steps:
            row = evaluate(step)
            row["train_loss"] = {k: _mean(x[k] for x in losses) for k in losses[0]}
            losses.clear()
            curve.append(row)
            log(f"step {step}: {brief(row)}")
    for p in net.parameters():
        p.requires_grad_(False)
    report.update(before={k: curve[0][k] for k in sets}, after={k: curve[-1][k] for k in sets}, curve=curve,
                  seconds=round(time.monotonic() - start, 1))
    return report


def brief(row: dict[str, Any]) -> str:
    parts = []
    for name in ("train", "held"):
        c, k = row[name]["corrections"], row[name]["keep"]
        kl = "n/a" if k["kl_mean"] is None else f"{k['kl_mean']:.4f}"
        parts.append(f"{name}: corrections {c['hit']}/{c['n']}, keep flips {k['flips']}/{k['n']}, KL {kl}")
    loss = row.get("train_loss")
    return " | ".join(parts) + (f" | loss {loss['loss']:.4f} (ce {loss['ce']:.4f}, active {loss['active']:.2f})"
                                if loss else "")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(base_path: Path, net, dest: Path, provenance: dict[str, Any]) -> None:
    """The base checkpoint with its EMA weights replaced by ``net``'s (same keys, dtypes and version)."""
    ck = torch.load(base_path, map_location="cpu", weights_only=True)
    state = net.state_dict()
    if set(state) != set(ck["ema"]):
        raise ValueError("the network's weights do not match the base checkpoint's EMA keys")
    ck["ema"] = type(ck["ema"])((k, state[k].detach().to("cpu", ck["ema"][k].dtype).clone()) for k in ck["ema"])
    ck["extra"] = {**ck["extra"], "distill": provenance}
    tmp = dest.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(dest)


def load_net(checkpoint: Path, host_config: str, device: str):
    """The network as make_context loads it for search: EMA weights, "free" rules, the search tokenizer settings."""
    from spire import exit_teacher as et
    spec = et.real_host_spec(host_config)
    net, tok, version, extra = et.load_policy_net(checkpoint, device=device, weights="ema", vocab_path=spec.vocab,
                                                  catalog_path=spec.catalog)
    tok.config = replace(tok.config, commit_select=True, removal_rule=True,
                         removal_ratings="configs/removal-ratings.json", rules_mode="free")
    net.rules_mode = "free"
    return net, tok, version, extra


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=Path("../checkpoints/FOOL-s44fr4-h15-v255133-ema.pt"))
    ap.add_argument("--host-config", default="configs/hosts/colab_search.toml")
    ap.add_argument("--eval-only", type=Path, help="evaluate this fine-tuned checkpoint against --checkpoint")
    ap.add_argument("--scope", choices=("all", "head"), default="all")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-corr", type=int, default=32)
    ap.add_argument("--batch-keep", type=int, default=64)
    ap.add_argument("--keep-coef", type=float, default=1.0)
    ap.add_argument("--value-coef", type=float, default=1.0)
    ap.add_argument("--target-cap", type=float, default=0.6, help="0 = always push toward the beam's action")
    ap.add_argument("--min-gain", type=float, default=0.05)
    ap.add_argument("--first-diff-only", action="store_true", help="train only on each plan's first departure")
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--fold", help="K/N: hold out fold K of N (by seed hash) instead of a --holdout share")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if not 0 <= args.holdout < 1 or args.steps < 1 or args.batch_corr < 1 or args.eval_every < 1:
        ap.error("expected 0 <= holdout < 1 and positive steps, batch-corr and eval-every")
    fold = None
    if args.fold:
        try:
            fold = tuple(int(x) for x in args.fold.split("/"))
            assert len(fold) == 2 and 0 <= fold[0] < fold[1]
        except (ValueError, AssertionError):
            ap.error("--fold must be K/N with 0 <= K < N")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    autocast = device.type == "cuda"
    net, tok, version, extra = load_net(args.checkpoint, args.host_config, args.device)
    items = load_items(args.data, args.holdout, tok.vocab.hash, fold)
    print(f"{len(items)} records from {len({it.seed for it in items})} games, version {version}", flush=True)
    if args.eval_only:
        base_list = predict(net, tok, items, device, autocast, args.eval_batch)
        cand = torch.load(args.eval_only, map_location="cpu", weights_only=True)
        if (cand["extra"]["vocab_hash"], cand["extra"]["catalog_hash"]) != (extra["vocab_hash"], extra["catalog_hash"]):
            raise ValueError("the candidate was trained with another vocabulary or catalog")
        net.load_state_dict(cand["ema"])
        new = predict(net, tok, items, device, autocast, args.eval_batch)
        report = {"candidate": str(args.eval_only), "distill": cand["extra"].get("distill"),
                  "checks": checks(items, base_list)}
        for name, held in (("train", False), ("held", True)):
            idx = [i for i, it in enumerate(items) if it.held == held]
            report[name] = metrics([items[i] for i in idx], [base_list[i] for i in idx], [new[i] for i in idx])
        (args.out / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(brief(report))
        return 0
    report = finetune(net, tok, items, args, device, autocast, log=lambda s: print(s, flush=True))
    provenance = {
        "base": args.checkpoint.name, "base_sha256": file_sha256(args.checkpoint), "base_version": int(version),
        "data": [str(d) for d in args.data], "seeds": sorted({it.seed for it in items if not it.held}),
        "held_seeds": len({it.seed for it in items if it.held}), "args": report["args"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
    }
    save_checkpoint(args.checkpoint, net, args.out / "distilled.pt", provenance)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out / 'distilled.pt'} and report.json; checks {report['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
