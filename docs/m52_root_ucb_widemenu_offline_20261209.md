# M52 根位置菜单扩宽与 UCB 离线对照（2026-12-09）

## 目的和配置口径

为 M52/C002 根 flat rollout 位置搜索提供一次轻量离线参照，检验把 KPOS 从 8 扩到 16 后，是否能在同样随机 rollout 总量下从更多 BUILD/LIGHTNING 位置中选到更高的 H16 critic 值。该分析不改引擎、不跑对局，也不等价于棋力评估。

现行 [`pos_menu_ppo.py`](../code/test_match/pos_menu_ppo.py) 先按 PPO top-1 类生成候选；BUILD 使用 S1HP 对合法位置排序，LIGHTNING 先按敌蚁密度预筛 24 格，再以 S1HP 排序，`KPOS` 截取位置数。位置候选后追加一个 HOLD，因此基准菜单为 8 格 + HOLD（9 臂），扩宽菜单为 16 格 + HOLD（17 臂）。HOLD 在实际菜单末尾，平分由原菜单靠前项胜出。DOWNGRADE 来自 catalog，不使用 BUILD/LIGHTNING 的 S1HP 排名；其采集器还会按合法性补入 catalog 未列候选，因此单独解释，不作为主要扩宽证据。

主要预算锚定原始菜单：固定基线每臂 64 次，总预算 `9×64=576`；KPOS8 与 KPOS16 UCB 均使用同一 576 次预算。UCB 每臂按菜单顺序先访问 4 次，再按

```text
mean_i + c * sqrt(log(t) / n_i)
```

分配；批量大小 8，批内使用 pending virtual counts 和未更新的观测均值，批末才揭示分数。最终推荐为访问样本均值最大项，平分取原菜单靠前项。`c` 以 HP 为单位，比较 `{0.1, 0.2, 0.5, 1.0, 1.5}`；`c=1.5` 是重点参考。另报原始菜单平均 32 次/臂的半预算敏感性，预算 `9×32=288`。这不是对 c 网格调参后再估计的无偏棋力提升。

## 数据拼接与复现口径

- H16/512 基线逐决策样本：`training_history/m52_flat_top1_stability_n512_20261208/raw.jsonl`，含 KPOS8 位置臂和 HOLD 臂的 512 个有序 leaf values。
- 扩宽位置样本：`training_history/m52_critic_depthwise_20261208/metadata.json` 加 `training_history/m52_critic_depthwise_72_20261208/new_metadata.json` 中各点的 NPZ；取 `scores[:, :, 16]`，即 H32 路径在深度 16 的 H16 CriticLeaf 分数。
- 按 `(seed, P0/P1 seat, round, declared family)` 拼接 HOLD。72 点中 65 点可拼接：BUILD 23、LIGHTNING 24、DOWNGRADE 18；7 点没有对应 raw/HOLD 行（BUILD 1、DOWNGRADE 6），排除。所有 65 个已拼接点的位置菜单都以基线位置顺序开头；原有位置臂在两个来源间最大 H16 分数差为 `1.83e-6 HP`。主扩宽分析共 47 个 BUILD/LIGHTNING 点（23 BUILD、24 LIGHTNING），每点用前 256/后 256 互换在线与独立参考，得到 94 个点×折观察。
- 每折的 held-out reference 对扩宽菜单所有可用位置与 HOLD 求 256 样本均值。固定 KPOS8 与 KPOS8 UCB 的所选臂映射到扩宽菜单后，也对同一个 17 臂 reference 评分；因此 fixed KPOS8 的 regret 会包含它无法选择额外位置的代价。agreement 指所选臂是否等于该折 reference 中的首个最大项；HP regret 是 reference 最大均值减所选臂均值。
- 重现流程伪代码：对每个匹配点，从元数据 NPZ 取 `scores[:,:,16]`，附加 raw 行中 `candidate_families == "HOLD"` 的 `leaf_values`；原菜单为 raw 的前 8 个位置 + HOLD，扩宽菜单为 NPZ 的 16 个位置 + 同一 HOLD。分别取 `[0:256]` 在线、`[256:512]` 参考和反向折叠；固定基线使用在线每臂前 64 个值，UCB 按上述 warm/batch 公式在总预算 576（或敏感性 288）内分配。所有 method 在同一扩宽 reference 上打分。置信区间按 `game_log` 整簇重采样 20,000 次；同一点的两个折始终放在同一 cluster 内。

## 主要结果：576 pulls，统一扩宽 reference

下表为两个折叠方向的点估计平均。`cap-hit` 表示该点折至少一臂消耗完整在线半段 256 个样本；这是离线数据上限，不是游戏中 UCB 的配置上限。

| 菜单/策略 | c (HP) | Reference top-1 agreement | Mean regret (HP) | cap-hit |
| --- | ---: | ---: | ---: | ---: |
| KPOS8 固定 x64 | — | 39.4% | 0.10109 | 0.0% |
| KPOS8 batch-8 UCB | 0.1 | 43.6% | 0.09609 | 96.8% |
| KPOS8 batch-8 UCB | 0.2 | 42.6% | 0.09736 | 94.7% |
| KPOS8 batch-8 UCB | 0.5 | 43.6% | 0.09673 | 79.8% |
| KPOS8 batch-8 UCB | 1.0 | 43.6% | 0.10145 | 59.6% |
| KPOS8 batch-8 UCB | 1.5 | 45.7% | 0.09692 | 51.1% |
| KPOS16 batch-8 UCB | 0.1 | 62.8% | 0.02601 | 91.5% |
| KPOS16 batch-8 UCB | 0.2 | 67.0% | 0.02063 | 86.2% |
| KPOS16 batch-8 UCB | 0.5 | 68.1% | 0.01753 | 68.1% |
| KPOS16 batch-8 UCB | 1.0 | 68.1% | 0.02338 | 51.1% |
| KPOS16 batch-8 UCB | 1.5 | 68.1% | 0.01824 | 37.2% |

For `c=1.5`, paired differences use the same points, fold, and expanded reference. Cluster-bootstrap intervals are descriptive for this small, stratified replay sample:

| Comparison | Δ agreement (95% cluster-bootstrap CI) | Δ regret HP (95% cluster-bootstrap CI) |
| --- | ---: | ---: |
| KPOS8 UCB − fixed KPOS8 x64 | +6.38 pp [−1.04, +13.83] | −0.00417 [−0.01251, +0.00302] |
| KPOS16 UCB − fixed KPOS8 x64 | +28.72 pp [+15.63, +42.55] | −0.08285 [−0.12223, −0.04674] |
| KPOS16 UCB − KPOS8 UCB | +22.34 pp [+9.57, +35.42] | −0.07867 [−0.11758, −0.04233] |

The KPOS16 difference against KPOS8 is primarily a menu-availability comparison: the reference optimum is allowed to be in positions 9–16, while KPOS8 cannot choose those positions. It does not isolate an allocation advantage over a KPOS16 fixed-allocation baseline.

### By action family and added-candidate availability

All family metrics below use the same top16+HOLD reference and the 576-pull budget. The depthwise data supplies 8 additional positions for every BUILD/LIGHTNING point.

| Family | Points | Fixed KPOS8 x64 agree / regret | KPOS8 UCB c=1.5 agree / regret | KPOS16 UCB c=1.5 agree / regret | Extra position beats best top8+HOLD reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| BUILD | 23 | 37.0% / 0.09525 | 43.5% / 0.08821 | 63.0% / 0.02778 | 45.7% of folds; positive-part gain mean 0.0687 HP, p90 0.237 HP |
| LIGHTNING | 24 | 41.7% / 0.10669 | 47.9% / 0.10527 | 72.9% / 0.00911 | 31.3% of folds; positive-part gain mean 0.0901 HP, p90 0.362 HP |

The optional 288-pull analysis is directionally similar: uniform KPOS8 x32 was 38.3% / 0.11022 HP, KPOS8 UCB c=1.5 was 43.6% / 0.09998 HP, and KPOS16 UCB c=1.5 was 62.8% / 0.02608 HP. Those half-budget rows are supplementary; the live comparison should use the 576-pull equal-budget anchor.

DOWNGRADE has 18 joined points; the original menu has 1–2 positions in most points and at most 2–3 in the expanded collector list. It offers little expansion and its added-candidate enumeration includes a legal fallback beyond the catalog order, so it is not pooled into the BUILD/LIGHTNING result.

## Limits and interpretation

- The points are a stratified 72-point offline replay cohort, not sampled in natural gameplay proportions. Only 47 matched BUILD/LIGHTNING points contribute to the primary analysis; the 94 folds are paired reuses of those 47 points, not independent games.
- H16 critic score is the objective here, not true expected match value. The 256-sample held-out half reduces shared-reference optimism, but each candidate estimate remains noisy.
- The depthwise collector used candidate-index RNG streams 0–15. Live KPOS16 preserves the original KPOS8 streams by remapping HOLD to stream 8 and new positions to streams 9–16. Thus common KPOS8 positions/HOLD match their historical streams, while the extra positions' offline sequences are distribution-matched but not bit-exact to the live remapped streams. No new rollout data was collected for this check.
- At 576 pulls, online folds cap any arm at 256 observations. This affected 37.2% of KPOS16 c=1.5 point-folds and more often at lower `c`; live UCB can continue past 256. The simulation therefore approximates allocation under the available 512-sample trace and cannot fully predict uncapped live allocation.
- This supports a controlled live KPOS16 test at the original 576-pull budget; it is not evidence of a strength increase. Keep KPOS8 UCB as the single-variable control if measuring the allocation effect separately.
