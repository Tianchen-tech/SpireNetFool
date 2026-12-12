# SpireNetFool — Inference-Time Turn Beam Search for Slay the Spire 2 (Fool, A10)

[中文说明 (README.zh-CN.md)](README.zh-CN.md)

Inference-time, fair (non-cheating) within-turn beam search built on top of [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) v2.2's published Fool Ascension 10 weights (`FOOL-s44fr4-h15-v255133-ema.pt`, 20.43M params, 19.89B samples seen) for Slay the Spire 2 (`v0.114.0`).

> **Scope & Assets Disclaimer**
> - This repository contains **research code, compatibility patches, seed panels, unit tests, and verifiable per-game JSON results**.
> - **No Slay the Spire 2 game files** (`sts2.dll`, localization data) and **no model weights** are distributed here. Game assets belong to Mega Crit; model weights must be downloaded from [YuuLuo/spirenet v2.2 releases](https://github.com/YuuLuo/spirenet/releases/tag/v2.2).
> - Because search relies on Linux process-forking the headless `SpireHost` simulator (`--search`), this is a **research benchmark**, not a plug-and-play in-game mod for SpireAdvisor.

---

## Headline Results (Fool, Ascension 10, Game `v0.114.0`)

All search evaluations strictly use SpireHost's public `--search` resampled-world FORK mode (`mode EXACT refused`): future draws, card generation, and RNG outcomes are resampled across shared worlds and never peeked from the true game RNG.

| Experiment | Panel (Disjointness) | Greedy Baseline | Search Variant | Paired Lift (95% CI) | Rescued / Hurt | Exact McNemar *p* | Records |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Official Blind Test (Primary)** | `FOOL-a10-blind1000` (1,000 seeds, one-shot) | `843/1000` (**84.3%**) | **Beam v2**: `877/1000` (**87.7%**) | **`+3.40 pp`** (`[+1.57, +5.23]`) | **`+61 / -27`** (-21.7% losses) | **`0.000374`** | [`runs/blind1000/`](runs/blind1000/ab_summary.json) |
| Fresh Dev A/B (v1) | `live_ab200` (200 fresh seeds) | `164/200` (82.0%) | Beam v1: `170/200` (85.0%) | `+3.00 pp` (`[-0.14, +6.14]`) | `+8 / -2` | `0.109` | [`runs/live_ab200/`](runs/live_ab200/ab_summary.json) |
| Fresh Dev A/B (v2) | `live_ab200_v2` (200 disjoint seeds) | `169/200` (84.5%) | Beam v2: `176/200` (88.0%) | `+3.50 pp` (`[-0.25, +7.25]`) | `+11 / -4` | `0.118` | [`runs/live_ab200_v2/`](runs/live_ab200_v2/ab_summary.json) |
| **3-Arm Paired Benchmark (v3 vs v2)** | `live_ab400_v3[0:200]` (200 new seeds, 0 overlap with all 2,400 prior seeds) | `171/200` (85.5%) | Beam v2: `177/200` (88.5%)<br>**Beam v3**: `179/200` (**89.5%**) | v2: `+3.00 pp` (`p=0.210`)<br>**v3: `+4.00 pp`** (`[+0.37, +7.63]`, `p=0.057`)<br>v3 vs v2: `+1.00 pp` (`[-2.10, +4.10]`, `p=0.754`) | v2: `+11 / -5`<br>**v3: `+11 / -3`**<br>v3 vs v2: `+6 / -4` | see left | [`runs/live_ab200_v3/`](runs/live_ab200_v3/ab_summary.json)<br>[`runs/live_ab200_v2_ctrl/`](runs/live_ab200_v2_ctrl/ab_summary.json) |

You can independently verify the official 1,000-game blind verdict locally without a GPU:

```bash
python3 search/blind_verdict.py runs/blind1000
```

---

## Method Overview

### 1. Why Within-Turn Combat Beam Search?
Tracing 300 games from `dev1000` (`runs/diag_probe/trace300/`) showed that `123/165` losses (vs only `4/135` wins) suffered a single-turn predicted win-rate cliff of at least `-20 pp`, with `101/123` worst cliffs in Boss fights and `18/123` in Elites. Conversely, 1-step macro/card-reward search failed to deliver reliable gains.

### 2. Deterministic-Prefix Turn Beam (`Beam v1` → `Beam v2`)
Implemented in [`search/turn_beam_probe.py`](search/turn_beam_probe.py) and [`search/live_beam_ab.py`](search/live_beam_ab.py):
- **Exact deterministic expansion (`width=4, branch_k=3, max_depth=8, max_finalists=6`)**: Expands candidate play lines within the current turn only across deterministic transitions. The greedy line is always preserved as the baseline candidate.
- **Stochastic truncation & shared-world scoring**: Whenever an action triggers a stochastic reveal (`card_drawn`, `card_generated`, `draw_pile_changed`, `choose_a_card`, etc.), expansion stops at the reveal boundary. Finalists are rolled out to the next combat turn (`leaf_turns=1`) across `K1 = 6` **shared resampled worlds** (common random numbers) and scored by mean `pwin`.
- **Execution**: If `dpwin = best_pwin - greedy_pwin >= 0.05`, the agent commits the deterministic prefix, then re-plans after a stochastic reveal (`max_searches_per_turn=2` in v2).
- **Beam v2 Targets & `pwin_hi` gates**: `act1_elite=0.72, act1_boss=0.82, act2_elite=0.78, act2_boss=0.90, act3_elite=0.82, boss_b=0.96` (`pwin_lo=0.05`). On Colab L4 (4 NVIDIA MPS workers), average runtime is ~27s/game greedy vs ~84s/game Beam v2.

### 3. Two-Stage 2-Turn Independent Confirm Gate (`Beam v3`)
Post-mortem of `blind1000` revealed that **78% of Beam v2's hurt games (`21/27`)** came from Winner's Curse on stochastic-truncated overrides (`K1=6` argmax over 6 finalists) and 1-turn `pwin` neural-net illusions.
- **Stage 1**: Unchanged fast 1-turn beam (`4/3/8/6, K1=6`).
- **Stage 2 (Confirm Gate)**: For every candidate passing `dpwin >= 0.05` (`confirm_scope=all`), evaluate `(best vs greedy)` across **`K2 = 16` fresh disjoint shared worlds rolled 2 turns ahead (`confirm_leaf_turns=2`)**, accepting only if `K2_dpwin >= 0.05` and paired `t >= 1.5` (~1.98s per confirm on L4 with CUDA graphs).
- **Dev 3-Boss Ablation Results (`runs/beam_v3/*_v3_hybrid`, 40 seeds each, 0 aborts)**:
  - **Boss B**: `+19.14 pp` (`t=+2.40`) accepted vs `+0.93 pp` rejected;
  - **Act 1 Boss**: `+31.64 pp` (`t=+3.78`) accepted vs `+4.46 pp` rejected;
  - **Boss A** (previously failed v2 due to `win_lowhp` harm): **recovered**, with all 3 `win_lowhp` harms caught and rejected (`+16.67 pp`, `t=+2.79`, `4 better / 2 tie / 0 worse`, `0` win-stratum harm accepted vs `-1.79 pp` rejected).
- **200-Seed Head-to-Head Findings (`v3` vs `v2`)**:
  - `v3` cut total overrides by 43% (`94 → 54`, rejecting `88/142` Stage-1 candidates), reached **89.5%** (`+4.00 pp`), unlocked `boss_a` (`+4 / -0`), improved `boss_b` (`+6 / -2` vs v2 `+3 / -3`), and flipped `search_idx=2` from `-2` (`+1 / -3`) in v2 to `+3` (`+3 / -0`) in v3 for only `+5.1s/game` extra overhead.
  - Forensic diff on the 4 seeds where `v2` beat `v3` revealed that 3/4 were short Elite fights over-filtered by the Boss-calibrated `K2>=0.05` 2-turn threshold — suggesting per-tier Boss vs. Elite confirm thresholds as a clean next experiment.
  - At `n=200`, `v3 vs v2` (`+6 / -4`, `+1.00 pp`) is directionally positive but not yet statistically separated (`p=0.754`).

---

## Negative Results & Practical Limitations

Documented so others don't repeat the same dead ends:
1. **Unconfirmed beam widening (`6/4/10/8`, `runs/beam_v3/boss_b_v3_wide_confirm`)**: Increased `K1=6` Winner's Curse in `[0.04, 0.10)` without beating `4/3/8`.
2. **Stage-1 2-turn scoring (`leaf_turns=2`, `runs/beam_v3/boss_b_v3_2turn`)**: Noisy for initial candidate selection (`r(K1, true) = 0.337`), whereas keeping 1-turn Stage-1 + 2-turn Stage-2 Confirm gave the best recall/precision trade-off.
3. **Small-scale offline distillation pilot (`runs/distill_trial`, 100 games → 31 override steps)**: Fine-tuning (`lr=1e-5`) cleanly memorized all 31 training overrides (`31/31`, KL `0.005`) but achieved only `1/31` held-out accuracy in 5-fold seed CV. Scaling to thousands of overrides via full-game collection on rented GPUs is expensive (~58 Colab CU per 1,000 overrides at 100% seed coverage), and remains an open question whether a single-step policy can internalize multi-turn combo lookahead.
4. **CUDA Graph Eviction Bug (`torch 2.14+cu130`)**: Evicting captured CUDA graphs sharing `GraphRunner.pool` triggers illegal memory accesses during search; keeping `max_graphs` unbounded and restarting workers between pairs (`colab/beam_ab/supervise.py` + `ab_worker.py`) resolves this reliably.

---

## Repository Structure

```text
port/
  apply_overlay.py          # Overlays SpireAdvisor encoder/model files onto SpireNet v2.2
  fixups.patch              # Minimal patches (Calc5/6 reset flags, frame size, fast_flags speedup)
search/
  turn_beam_probe.py        # Core deterministic-prefix turn beam + 2-turn confirm + rank audit
  live_beam_ab.py           # Paired live A/B runner (v1/v2/v3), panel maker, summary stats
  blind_verdict.py          # One-shot blind1000 acceptance check
  distill_collect.py        # Override/anchor trajectory collector for distillation pilot
  distill_finetune.py       # KL-anchored policy fine-tuning & 5-fold CV evaluator
  panels/                   # All disjoint seed panels (blind1000, live_ab*, rank40*, distill*)
  test_*.py                 # 132 unit & parity tests
analysis/
  diagnose_dev1000.py       # Baseline loss-stage diagnosis on dev1000
  audit_trace_cliffs.py     # Turn-level win-rate cliff audit on trace300
colab/
  cli_bootstrap.py          # Headless Linux/Colab builder (.NET 9 + overlay + SpireHost dist)
  beam_ab/                  # MPS-accelerated supervised worker pool (used for blind1000)
  beam_v3/                  # v3 ablation launcher & frozen v2/v3 supervised runner
  distill/                  # Distillation pilot collection & fine-tuning launchers
runs/
  blind1000/                # Official 1,000-pair blind test records (pair-000..999.json + summary)
  live_ab200*/              # Paired live A/B records for v1, v2, v3, and v2 control
  beam_v1/, beam_v2/, beam_v3/ # dev1000 40-seed rank-audit ablations
  distill_trial/            # Distillation pilot pair logs & 5-fold CV reports
```

---

## Reproduction

### Prerequisites
- Linux x86_64 with NVIDIA GPU (tested on Colab L4 23 GB / T4 16 GB) and .NET 9 SDK
- Your own copy of Slay the Spire 2 (`v0.114.0`) game files (`sts2.dll`, `fair-localization-eng.json`, etc.)
- Official Fool weights from [YuuLuo/spirenet v2.2](https://github.com/YuuLuo/spirenet/releases/tag/v2.2): `FOOL-s44fr4-h15-v255133-ema.pt` (SHA-256 `579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0`)

### 1. Overlay SpireAdvisor onto SpireNet v2.2
The published SpireNet v2.2 repo (`192d5c65`) cannot load the v2.2 Fool checkpoint directly (`calc5_inputs` / `calc6_inputs` / `fool_control_v1`). Use `port/apply_overlay.py` against pinned upstream commits:

```bash
git clone --depth 1 --branch v2.2 https://github.com/YuuLuo/spirenet.git spirenet
git clone https://github.com/YuuLuo/spire-advisor.git spire-advisor
git -C spire-advisor checkout 5ee19efb6a881a64a13aa5c5f99d633559843925

python3 -I port/apply_overlay.py spirenet spire-advisor --fixups port/fixups.patch
```

See [`colab/cli_bootstrap.py`](colab/cli_bootstrap.py) for the exact headless build steps (`.NET 9` + `SpireHost` dist + `colab_search.toml`).

### 2. Run Unit & Parity Tests
```bash
PYTHONPATH=spirenet/py pytest -q search
```

### 3. Run Paired Live A/B (Beam v2 or Beam v3)
```bash
# Beam v2 (frozen blind1000 settings)
PYTHONPATH=spirenet/py:search python3 search/live_beam_ab.py \
  --mode run --panel search/panels/blind1000.json --out runs/my_v2 \
  --targets act1_elite,act1_boss,act2_elite,act2_boss,act3_elite,boss_b \
  --target-pwin-hi act1_elite=0.72,act1_boss=0.82,act2_elite=0.78,act2_boss=0.90,act3_elite=0.82,boss_b=0.96 \
  --dpwin-thresh 0.05 --max-searches-per-turn 2

# Beam v3 (adds 2-turn K2=16 confirm gate + boss_a=0.85)
PYTHONPATH=spirenet/py:search python3 search/live_beam_ab.py \
  --mode run --panel search/panels/live_ab400_v3.json --limit 200 --out runs/my_v3 \
  --targets act1_elite,act1_boss,act2_elite,act2_boss,act3_elite,boss_a,boss_b \
  --target-pwin-hi act1_elite=0.72,act1_boss=0.82,act2_elite=0.78,act2_boss=0.90,act3_elite=0.82,boss_a=0.85,boss_b=0.96 \
  --dpwin-thresh 0.05 --max-searches-per-turn 2 \
  --confirm-worlds 16 --confirm-leaf-turns 2 --confirm-scope all \
  --confirm-trigger 0.05 --confirm-dpwin 0.05 --confirm-t 1.5
```

---

## Acknowledgments & License

Built on [SpireNet](https://github.com/YuuLuo/spirenet) and [SpireAdvisor](https://github.com/YuuLuo/spire-advisor) by **YuuLuo** (MIT License). Released under the [MIT License](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full third-party notices.
