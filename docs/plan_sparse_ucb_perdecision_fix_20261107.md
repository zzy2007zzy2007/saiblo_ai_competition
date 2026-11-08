# 修复方案：per-decision 稀疏 UCB 树（独立审核后）

> 2026-11-07 建。承接 `docs/plan_sparse_ucb_perdecision_20261107.md`（方案 + 附录 A 误诊复盘）
> 和 `docs/sparse_ucb_perdecision_review_20261107.md`（独立审核，12+4 个问题）。
> 目的：把审核发现的问题按优先级修掉，再重跑，让 A/B 能干净回答"动态分配 vs 均匀分配"。

## 1. 现状（审核 + 讨论后的共识）

- 结构/记账层可信（negamax 对、总迭代记账对、关开关对）。
- 但结论层不可信，有三个 P0 级问题 + 一批 P1/P2 问题。
- 讨论还澄清了两点（已写进方案附录 A / 文档）：
  - "跨树不可比"是**误诊**（候选分都是同函数 V、同尺度）。
  - "max-of-noise"被"虚高→多访问→自纠偏"机制**部分抵消**（用户指出）——
    所以 min-visit k 的真正意义是"让样本数可比"，不是"修 max-of-noise"。

## 2. 问题清单（按严重度）

| 编号 | 问题 | 现状 |
|---|---|---|
| **P0-1** | 候选层 P0/P1 不对称：`_expand` 只在 `root_player==1` 时 `advance_round`，子节点恒 `(0,0,0)` ⇒ P0 座位每个候选多出一手自己的动作，HOLD 不再是空过 | **未修**（硬伤） |
| **P0-2** | 第一轮迭代恒选候选 0（`N_root=0⇒√0=0⇒全 0 分 + 严格大于`） | 已被 first-visit 解决主体，残留"候选 0 先拿样本"的顺序偏置 |
| **P0-3** | 最终 argmax 在样本数 6~1223 的 Q 上取 max（样本数不平衡，噪声量级不同） | 未修 |
| P1 | 未访问候选 `score` 写 0.0（可能选出零样本候选） | 未修 |
| P1 | 非法 bundle 的 try-except 是死代码（`apply_operation_list` 不抛异常、op 静默丢弃、`n_illegal` 恒 0） | 未修 |
| P1 | `last_perdec` 不重置 | 未修 |
| P1 | dump 三处口径（score 假 0、n_iters 变总量、n_visits 加了但 DUMP_VERSION 没 +1） | 未修 |
| P1 | smoke"动态"判据被放宽到 `max≥1.3×均匀`，会把退化均匀（c_root=8）误判成动态 | 未修 |
| P2 | per-decision 下 `children` 白建 48 次 / `_REC_SAMPLES` 给 [None]\*n / 终局根回退 priors[0] | 未修 |
| P2 | `_select` 里旧注释"默认 5.0×"与 2.0 矛盾 | 未修 |
| P2 | 首采顺序是 classes 下标顺序（"候选 0 先拿样本"偏置，被摊薄未清零） | 可接受/或随机化 |

## 3. 修复方案（按优先级）

### 3.1 P0-1 回合顺序 bug（**最重要，先修**）

- **修法**（reviewer 给）：候选子节点按座位取 `(ply, rounds_done, mover)`：
  - P0 座位（root_player==0）：`_Node(st, 1, 0, 1)`（P0 已落子，轮到 P1）
  - P1 座位（root_player==1）：`_Node(st, 0, 0, 0)`（下一回合起点）
  - 同时同步 `run()` 里 per-candidate 的树根，保持两臂同构。
- **影响**：修 P0 侧叶子值不真实 + HOLD 被高估；同时**修正之前"稀疏 vs pin"阶梯里 P0 座位的绝对值**（reviewer 说 per-candidate 同构所以 A/B 公平，但 vs pin 的 P0 读数被污染）。

### 3.2 P0-3 样本数不平衡（min-visit k）

- **修法**：最终 argmax 前，保证每个候选 ≥k 次访问（min-visit k），扫 `k=1/4/8`。
- **判据**（reviewer 建议）：用"与大队列 argmax 一致率"（不是只看分配形状），
  48×8=384 迭代 = 12.5% 预算，是取舍。
- **备选**：LCB（下界）`Q − c·sqrt(log N / N_child)` 惩罚样本少，或 shrinkage
  `Q·N/(N+λ)`。min-visit k 更简单直接，先做它。

### 3.3 P1 批次（顺手一起修）

- 未访问候选 `score` 写 `None`（或跳过，不参与 argmax）。
- 删掉非法 bundle 的死 try-except（`n_illegal` 用真校验而非静默丢弃）。
- `last_perdec` 每次 search 前重置。
- dump 口径修三处 + `DUMP_VERSION` +1。

### 3.4 探索修复的收尾

- **收紧 smoke"动态"判据**：恢复集中度维度（`max ≥ 2×均匀`），别用 1.3×。
- 删掉旧注释"5.0×"。
- 首采顺序：可先保留（偏置被摊薄到 ~1.6%），或随机化首采顺序（低优先）。

## 4. 修复顺序（reviewer 建议 + 补充）

1. **P0-1 回合 bug**（单独一个 commit，修 + 冒烟确认 P0/P1 座位结构正确）。
2. **收紧 smoke 判据 + 删旧注释**（防止误判动态）。
3. **min-visit k**：扫 k=1/4/8，判据用"与大队列 argmax 一致率"。
4. **扫 2~3 个局面**（现在只测了 seed102 r180 p0 且只测 p0）确认 c_root=2.0 不是单局面巧合。
5. **P1 批次**（score None、死代码、last_perdec、dump 口径）。
6. **重跑 16 局 A/B**（A = per-decision 修复版 vs B = per-candidate 现役，两臂只差树的形态）。

## 5. 重跑与结论口径

- **重跑前提**：P0-1 修完、两臂一起重跑（否则分不清是回合顺序还是探索修复的差异）。
- **结论口径要改**：修完后的 A/B 才"只差树的形态"（不含首采/2× 探索的额外差异）；
  之前 v1/v2 的 A/B 结果标注为"实现有 bug 的注脚"，不进入最终结论。
- **关键问题不变**：同 3072 迭代下，"动态分配"到底比"均匀分配"好多少。
  （预期仍是"不劣、可能略好"，不预期大胜。）

## 6. 交付

- 修复后的 `docs/sparse_ucb_perdecision_ab_20261107.md`（v1 bug 诊断 + 修复 + 16 局胜率/Δhp + 候选访问分布）。
- commit 照旧（仓库身份 + Co-authored-by + Session-Id + Session-Parent: session-001e6cfc-688f-4d02-97c9-0dbf83c6f24a）。
