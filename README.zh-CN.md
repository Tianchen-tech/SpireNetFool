# SpireNetFool — 杀戮尖塔 2 愚者（Fool A10）推理期回合内 Beam Search 研究

[English Version (README.md)](README.md)

本项目基于 [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) v2.2 公布的愚者（Fool）进阶 10（A10）权重（`FOOL-s44fr4-h15-v255133-ema.pt`，2043 万参数，训练样本约 198.9 亿），在 **完全不作弊（看不到真实牌序与随机数）** 的前提下，研究推理期回合内搜索（Beam Search）能将胜率进一步推高多少，以及搜索信号能否蒸馏回策略网络。

> **定位与声明**
> - 本仓库仅公开**研究代码、兼容补丁、种子面板、单元测试与可逐局核验的 JSON 实验记录**。
> - **不包含任何《杀戮尖塔 2》游戏本体文件**（`sts2.dll`、本地化资源等，版权归 Mega Crit 所有），也**不转存作者的模型权重**（请从 [YuuLuo/spirenet v2.2 Release](https://github.com/YuuLuo/spirenet/releases/tag/v2.2) 下载）。
> - 回合内搜索依赖在 Linux 下通过进程 fork 推演无头模拟器 `SpireHost`（`--search`），因此目前是**模拟器上的算法研究与复现基准**，不是玩家可直接装入 SpireAdvisor 的游戏内模组。

---

## 核心实验结果（Fool，进阶 10，游戏版本 `v0.114.0`）

所有搜索实验均严格运行在 `SpireHost` 公开的 `--search` 重采样 FORK 模式（`mode EXACT refused`）：每次跨随机事件推演都重新采样共享随机世界，绝不窥探真实抽牌序或随机数。

| 实验 | 种子面板（严格去重） | 原网络基线（Greedy） | 搜索策略 | 配对提升（95% CI） | 救回 / 弄输 | 精确 McNemar *p* | 记录路径 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **官方千局盲测（主结果）** | `FOOL-a10-blind1000`（1,000 局，一次性验收） | `843/1000` (**84.3%**) | **Beam v2**：`877/1000` (**87.7%**) | **`+3.40 pp`** (`[+1.57, +5.23]`) | **`+61 / -27`**（总败局降 **21.7%**） | **`0.000374`** | [`runs/blind1000/`](runs/blind1000/ab_summary.json) |
| 独立新种子 A/B（v1） | `live_ab200`（200 局） | `164/200` (82.0%) | Beam v1：`170/200` (85.0%) | `+3.00 pp` (`[-0.14, +6.14]`) | `+8 / -2` | `0.109` | [`runs/live_ab200/`](runs/live_ab200/ab_summary.json) |
| 独立新种子 A/B（v2） | `live_ab200_v2`（200 局） | `169/200` (84.5%) | Beam v2：`176/200` (88.0%) | `+3.50 pp` (`[-0.25, +7.25]`) | `+11 / -4` | `0.118` | [`runs/live_ab200_v2/`](runs/live_ab200_v2/ab_summary.json) |
| **三臂同源配对（v3 vs v2）** | `live_ab400_v3[0:200]`（200 局，与此前 2,400 局 0 重叠） | `171/200` (85.5%) | Beam v2：`177/200` (88.5%)<br>**Beam v3**：`179/200` (**89.5%**) | v2：`+3.00 pp` (`p=0.210`)<br>**v3：`+4.00 pp`** (`[+0.37, +7.63]`, `p=0.057`)<br>v3 vs v2：`+1.00 pp` (`[-2.10, +4.10]`, `p=0.754`) | v2：`+11 / -5`<br>**v3：`+11 / -3`**<br>v3 vs v2：`+6 / -4` | 见左栏 | [`runs/live_ab200_v3/`](runs/live_ab200_v3/ab_summary.json)<br>[`runs/live_ab200_v2_ctrl/`](runs/live_ab200_v2_ctrl/ab_summary.json) |

无需 GPU，本地即可直接复核千局盲测结论：

```bash
python3 search/blind_verdict.py runs/blind1000
```

---

## 核心方法演进

### 1. 败局诊断：为什么做战斗回合内搜索？
对 `dev1000` 中 300 局轨迹的逐步复算（[`runs/diag_probe/trace300/`](runs/diag_probe/trace300/turn_cliff_audit.json)）表明：`165` 场败局里有 `123` 场出现单回合预测胜率骤降 ≥ 20 个百分点（`135` 场胜局里仅 `4` 场），其中 `101` 个最差骤降回合在 Boss 战、`18` 个在精英战。相比之下，选牌画面 1 步宏观搜索未能带来稳定收益。

### 2. 确定性前缀回合内 Beam（`Beam v1` → `Beam v2`）
实现见 [`search/turn_beam_probe.py`](search/turn_beam_probe.py) 与 [`search/live_beam_ab.py`](search/live_beam_ab.py)：
- **确定性扩展（`width=4, branch_k=3, max_depth=8, max_finalists=6`）**：只对当前玩家确定的出牌链做精确推演，始终保留原策略（Greedy）序列作为基准候选。
- **随机边界截断 + 共享世界打分**：一旦动作触发随机事件（抽牌、生成牌、牌库变化、选牌等）即在边界截断；对所有入围候选在 `K1 = 6` 个**共享重采样世界**中推进到下一回合（`leaf_turns=1`）并用网络平均 `pwin` 评分。
- **改手与再规划**：当 `dpwin = best_pwin - greedy_pwin >= 0.05` 时执行该确定性前缀；若遇到随机揭示，v2 允许本回合内再次触发搜索（`max_searches_per_turn=2`）。
- **Beam v2 目标与 `pwin_hi` 门控**：`act1_elite=0.72, act1_boss=0.82, act2_elite=0.78, act2_boss=0.90, act3_elite=0.82, boss_b=0.96`。Colab L4（4 进程 + NVIDIA MPS）下平均单局耗时：原网络 ~27 秒，Beam v2 ~84 秒。

### 3. 两阶段 2-Turn 独立确认门（`Beam v3`）
对 `blind1000` 逐局尸检发现，Beam v2 **78% 的弄输局（21/27）**源于 `K1=6` 对随机截断分支取 argmax 的赢家诅咒，以及 1 回合后神经网络估值的短视幻觉。
- **阶段 1**：保持 v2 的高速 1-turn 搜索（`4/3/8/6, K1=6`）。
- **阶段 2（Confirm Gate）**：对所有满足 `K1 dpwin >= 0.05` 的候选（`confirm_scope=all`），在 **16 个全新独立共享世界（`K2=16`）里往后推演 2 个回合（`confirm_leaf_turns=2`）**，仅当 `K2_dpwin >= 0.05` 且配对 `t >= 1.5` 时才真正改手（L4 + CUDA graphs 下单次确认均值仅 **`1.98s`**）。
- **三 Boss 40 局开发面板消融（`runs/beam_v3/*_v3_hybrid`，0 abort）**：
  - **Boss B**：通过项 `+19.14 pp`（`t=+2.40`）vs 拒掉项 `+0.93 pp`；
  - **Act 1 Boss**：通过项 `+31.64 pp`（`t=+3.78`）vs 拒掉项 `+4.46 pp`；
  - **Boss A**（v2 时期因 `win_lowhp` 误伤未能准入）：**成功救活**——3 个赢局误伤 100% 被拦下，通过项达 **`+16.67 pp`（`t=+2.79`，`4 胜 / 2 平 / 0 负`，0 赢局伤害）** vs 拒掉项 `-1.79 pp`。
- **200 局同源三臂实盘发现（`v3` vs `v2`）**：
  - `v3` 在仅增加 `+5.1s/局` 耗时的前提下，拦下了 62%（`88/142`）的阶段 1 候选、总改手从 `94` 降至 `54`，打到 **89.5%（`+4.00 pp`）**，新解锁的 `boss_a` 贡献 **`+4 / -0`**，`boss_b` 从 v2 的 `+3 / -3` 升至 **`+6 / -2`**，`search_idx=2` 从 v2 的 `+1 / -3` 翻正至 **`+3 / -0`**。
  - 在 v2 胜过 v3 的 4 局中，有 3 局属于短精英战被 Boss 口径的 2-turn `K2>=0.05` 过筛，提示 Boss 与 Elite 分层门槛有明确优化空间。
  - 诚实口径：`n=200` 下 `v3 vs v2` 为 `+6 / -4`（`+1.00 pp`，`p=0.754`），方向为正但尚未达到统计显著。

---

## 踩过的坑与负结果（同样公开）

1. **盲目加宽束宽（`6/4/10/8`，`runs/beam_v3/boss_b_v3_wide_confirm`）**：在 `K1=6` 下加剧赢家诅咒，未优于 `4/3/8`。
2. **阶段 1 直接改 2-turn 打分（`runs/beam_v3/boss_b_v3_2turn`）**：阶段 1 噪声过大（`r(K1, true)=0.337`），远不如“1-turn 初筛 + 2-turn 独立确认”的混合架构。
3. **小规模离线蒸馏试跑（`runs/distill_trial`，100 局采出 31 条改手）**：带 KL 锚点微调（`lr=1e-5`）可 100% 记住这 31 条训练集改手（KL `0.005`），但 5 折按种子留出交叉验证仅命中 `1/31`。按整局采样在云端租卡凑齐上千条改手成本较高（约 58 Colab CU / 千条），且单步前馈网络能否泛化多步前瞻仍待大规模验证。
4. **CUDA Graph 淘汰崩溃（`torch 2.14+cu130`）**：共享 `GraphRunner.pool` 时淘汰旧图会导致搜索非法内存访问；需不设图数量上限，并在进程间通过 `colab/beam_ab/supervise.py` + `ab_worker.py` 在局间按显存余量安全重启。

---

## 移植补丁与复现步骤

详见英文版 [README.md](README.md#reproduction) 及 [`port/apply_overlay.py`](port/apply_overlay.py)、[`colab/cli_bootstrap.py`](colab/cli_bootstrap.py)。核心流程：
1. 检出固定提交的 `YuuLuo/spirenet`（`192d5c65`）与 `YuuLuo/spire-advisor`（`5ee19efb`）；
2. 运行 `python3 -I port/apply_overlay.py spirenet spire-advisor --fixups port/fixups.patch` 叠加新版观测与模型代码并修复 `Calc5/6`、`fast_flags` 提速；
3. 放入自备的正版《杀戮尖塔 2》`v0.114.0` 游戏文件与作者官方愚者权重 `FOOL-s44fr4-h15-v255133-ema.pt`；
4. 运行 `PYTHONPATH=spirenet/py pytest -q search` 验证全部 132 项测试，再用 `search/live_beam_ab.py` 复现任意面板。

## 致谢与许可

本项目基于 **YuuLuo** 开源的 [SpireNet](https://github.com/YuuLuo/spirenet) 与 [SpireAdvisor](https://github.com/YuuLuo/spire-advisor)（MIT License）。本仓库代码采用 [MIT License](LICENSE) 开源，第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
