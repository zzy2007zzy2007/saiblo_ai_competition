# 计划：稀疏 UCB 树 × 优化阶梯（逐档加优化，看搜索方式差异怎么变）

> 2026-11-07 建。承接 `docs/plan_sparse_ucb_rollout_20261107.md` 和 `force_salvage_lhsq` 系列。
> 目的：把"统一搜索系列"的最强配置拆成**一档一档的优化阶梯**，每一档都做
> **A（稀疏 UCB）vs B（flat rollout）**，两臂做**相同的优化**、只差搜索方式，
> 看每个优化对"搜索方式差异"的影响（被掩盖还是放大）。

## 1. 阶梯（5 档，L0 = 已定的基准）

| 档 | 新增优化 | 完整 env（相对 BASE） |
|---|---|---|
| **L0** | （基准） | `AZAI_CAND_MODE=unified` |
| **L1** | 跨类修复 | `AZAI_CAND_MODE=unified_single` |
| **L2** | 强制拆塔 | L1 + `AZAI_FORCE_SALVAGE_LIGHT=2` |
| **L3** | cd==0 只许闪电/HOLD | L2 + `AZAI_CAND_LIGHT_HOLD_ONLY=1` |
| **L4**（最强） | Q 网评分加权 | L3 + `AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt` + `AZAI_QNET_S2_MIX=0.3` |

- 每一档：**A = 该档 env + `AZAI_FLAT_SPARSE_UCB=1`**；**B = 该档 env + `AZAI_FLAT_SPARSE_UCB=0`**。
  两臂只差 `AZAI_FLAT_SPARSE_UCB`，其余逐字相同。
- 每档 16 局（`ab_search_modes.py --paired-sides --jobs 8`，seeds 100-107 × 2 座位，`--resume --retry-invalid 1`）。
- 共 5 档 × 16 局 = 80 局。**L0 就是当前已在跑的裸对照**（`sparse_ucb_vs_unified_ab_20261107`），
  只需补 L1–L4（4 档）。

### 1.1 两个独立实验（打 pin，终极标尺）

| 实验 | A 臂（稀疏 UCB + 优化） | B 臂 | 回答什么 |
|---|---|---|---|
| **P1 最强优化版打 pin** | L4（`unified_single` + 强制拆塔 + cd==0 只许闪电/HOLD + Q 网评分）+ `AZAI_FLAT_SPARSE_UCB=1` | pin（BASE，`AZAI_CAND_MODE=pin`） | 优化拉满的 UCB 树能不能打赢 pin（对照 flat 版的 75%） |
| **P2 换 fireable 价值网** | P1 + `AZAI_FEAT_FIREABLE=1` + `AZAI_CKPT=checkpoints/posnet_A_k5_m32_fireable_m1.pt` | pin（BASE） | fireable 价值网在优化拉满后还有没有增益 |

- 两实验各 16 局（seeds 100-107 × 2），A 臂开 `AZAI_SPARSE_UCB_DUMP=1`。
- **P2 注意**：Q 网 encoder 是 42 维，fireable 开着也只喂 `stats[:42]`（已有 `QNetScorer` 处理）；
  值网是 66 维（fireable），已有 `infer_stats_dim` 修复（`docs/fireable_vs_hardcode_ab_20261107.md` §1）。
- 输出目录：`match_results/sparse_ucb_p1_vs_pin_20261107`、`match_results/sparse_ucb_p2_fireable_vs_pin_20261107`。

## 2. Q 网评分加权（L4）——**不需要改代码**（subagent 已核实）

- 现役 `AZAI_QNET_S2_MIX=w` 语义（`flat_rollout_greedy.py` L943-953）：
  ```
  s2' = zscore_{候选集内}(s2) + w · zscore_{候选集内}(Q(s,a_candidate))
  ```
  这段混分在 `search()` 里"候选打分循环**之后**"，只吃 `scores` 向量。
- flat 臂 `scores` = 64 条叶子 V 均值；稀疏臂 `scores` = 树根 `W/N`（`_sparse_ucb_value` 填的就是它）。
  ⇒ **同一段代码、同一 z-score 口径，稀疏臂天然拿到等价的 S2_MIX**；`Q(s,a)` 已是
  `QNetScorer.score_actions`（内部 `stats_dim=42`，fireable 的 24 维被切掉）。
- ⇒ **不能再加 `(1−w)` 版钩子**（那会二次混分、两臂不可比）。前置验证
  `code/test_match/smoke_sparse_ucb_qnetmix.py` 会在 L4 前自动跑：同局面同候选下，flat 臂和稀疏臂在
  `AZAI_QNET_S2_MIX=0.3` 下都必须 `last_qnet_mix != None` 且 `mixed != s2z`（混分真的动了），失败即停。

## 3. 运行计划

1. **L0（裸对照）已在跑**，等它跑完、进程归零。
2. 加 §2 的根 Q 混 Q 网钩子（env 开关默认关，不影响 L0/L1/L2/L3）。
3. 依次跑 L1 → L2 → L3 → L4（每档 16 局，单进程 8 jobs，别并跑别的游戏）。
   输出目录：
   - `match_results/sparse_ucb_ladder_l1_unified_single_20261107`
   - `match_results/sparse_ucb_ladder_l2_force_salvage_20261107`
   - `match_results/sparse_ucb_ladder_l3_light_hold_20261107`
   - `match_results/sparse_ucb_ladder_l4_qnet_20261107`
4. A 臂全程开 `AZAI_SPARSE_UCB_DUMP=1`（复用 `docs/sparse_ucb_dump_format_20261107.md` 的格式）。

## 4. 判据

- 主：每档 A vs B 胜率 + 配对 Δhp。
- 辅：A 臂 `cd==0` 建塔比例（L3/L4 起 B 臂是 0%）、拆塔/闪电/建塔次数。
- 关键问题：**随着优化往上加，稀疏 UCB 相对 flat 的胜负差是收窄、放大还是不变？**
  （如果优化把搜索差异掩盖了，说明优化本身比搜索方式重要；如果放大，说明稀疏 UCB 在高配置下更值。）

## 5. 交付

- `docs/sparse_ucb_ladder_ab_20261107.md`（5 档一张表：胜率/Δhp/行为 + 结论）。
- commit 照旧（仓库身份 + Co-authored-by + Session-Id + Session-Parent: session-001e6cfc-688f-4d02-97c9-0dbf83c6f24a）。
