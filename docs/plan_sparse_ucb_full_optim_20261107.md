# 计划：稀疏 UCB 树 × 全套优化（优化拉满后的搜索方式对照）

> 2026-11-07 建。承接 `docs/plan_sparse_ucb_rollout_20261107.md`（稀疏 UCB 方案）和
> `force_salvage_lhsq` 系列（统一搜索里最强的配置，打 pin 75%）。
> 目的：在"全套优化拉满"的前提下，测 **稀疏 UCB 树 vs flat rollout** 到底差多少。

## 1. 背景

- 现在在跑的是一组"裸"对照：A=unified+sparse UCB（无优化） vs B=plain unified（无优化），
  只差 `AZAI_FLAT_SPARSE_UCB`。
- 但"裸"时稀疏 UCB 的离线判据没变好（`docs/sparse_ucb_impl_20261107.md`），
  用户提出：**最强的优化配置（强制拆塔 + cd==0 只许闪电/HOLD + Q 网评分加权）是不是也能套到稀疏 UCB 上**，
  以及"优化拉满后搜索方式的差异是否被掩盖/放大"。
- 本实验 = 在最强优化配置下，A（稀疏 UCB） vs B（flat rollout），两臂**只差搜索方式**。

## 2. 实验设计

| 臂 | 搜索 | 优化 |
|---|---|---|
| **A（稀疏 UCB）** | `AZAI_FLAT_SPARSE_UCB=1` | 全套优化（见 §3） |
| **B（flat rollout）** | `AZAI_FLAT_SPARSE_UCB=0`（默认） | 全套优化（逐字相同） |

- 两臂环境**逐字相同**，唯一差别是 `AZAI_FLAT_SPARSE_UCB`。
- 16 局，`ab_search_modes.py --paired-sides --jobs 8`，seeds 100-107 × 2 座位，`--resume --retry-invalid 1`。

## 3. 全套优化配置（两臂共用）

```
AZAI_CAND_MODE=unified_single
AZAI_FORCE_SALVAGE_LIGHT=2          # 强制拆塔凑金币，返回 downgrade op 进菜单（stage-1，搜索无关）
AZAI_CAND_LIGHT_HOLD_ONLY=1         # cd==0 时菜单只许 闪电/HOLD（stage-1，搜索无关）
AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt
AZAI_QNET_S2_MIX=0.3                # Q 网评分加权（stage-2，见 §3.1）
# 其余 = BASE（AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt、AZAI_MODE=pos-only、
#   AZAI_POSPIN=mc_quiet、AZAI_FLAT_HORIZON=16、AZAI_FLAT_ROLLOUTS=64 …）
```

### 3.1 Q 网评分加权怎么套到稀疏 UCB（需要改代码）

- **flat rollout**：stage-2 分 = 64 条叶子 V 的均值；`AZAI_QNET_S2_MIX=w` 把 Q 网分混进去
  （最终分 ≈ (1−w)·叶子均值 + w·Q(s,bundle)，具体以 `qnet_action.py`/`flat_rollout_greedy.py` 现役实现为准）。
- **稀疏 UCB**：stage-2 分 = 树根 Q = W/N（叶子 V 的 backprop 均值）。要等价地套 S2_MIX，
  得在 `sparse_ucb.py` 加一个"**根 Q 混 Q 网**"的钩子：`root_Q_final = (1−w)·root_Q + w·Q(s,bundle)`。
  - **Q 网只喂 `stats[:42]`**（Q 网 encoder 是 42 维，即使 fireable 开着也只喂 42；已有 `QNetScorer` 的这个处理）。
  - 先确认现役 flat 的 S2_MIX 语义（是"叶子均值混 Q"还是"其它"），稀疏侧照同一个语义实现，保证可比。

## 4. 运行计划

1. **先等当前"裸"对照跑完**（`match_results/sparse_ucb_vs_unified_ab_20261107`，8 局在跑），
   确认没有游戏进程再启动本实验，避免超载（16 核）。
2. 改 `sparse_ucb.py` 加 §3.1 的根 Q 混 Q 网钩子（env 开关，默认关、不影响现役/裸对照）。
3. 冒烟：开全套优化 + `AZAI_FLAT_SPARSE_UCB=1` 跑 1-2 局不崩、`illegal=0`、stderr 无 traceback。
4. 16 局 A/B，输出 `match_results/sparse_ucb_fulloptim_vs_flat_ab_20261107`，A 臂开 dump
   （`AZAI_SPARSE_UCB_DUMP=1`，复用 `docs/sparse_ucb_dump_format_20261107.md` 的格式，看闪电决策）。

## 5. 判据

- 主：A vs B 胜率 + 配对 Δhp（稀疏 UCB 在优化拉满后能不能赢 flat rollout）。
- 辅：A 臂 `cd==0` 时建塔比例（对比 B 臂的 0%，看稀疏 UCB 有没有让搜索更"该 HOLD 就 HOLD"）；
  拆塔/闪电/建塔次数。
- 对照：与"裸"对照（稀疏 UCB vs plain unified）一起看，判断稀疏 UCB 的增益会不会被优化放大/掩盖。

## 6. 交付

- `docs/sparse_ucb_fulloptim_vs_flat_ab_20261107.md`（胜率/Δhp/行为 + 结论）。
- commit 照旧（仓库身份 + Co-authored-by + Session-Id + Session-Parent: session-001e6cfc-688f-4d02-97c9-0dbf83c6f24a）。
