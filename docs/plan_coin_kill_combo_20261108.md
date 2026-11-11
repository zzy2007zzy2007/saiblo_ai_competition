# 计划：COIN_ALPHA（金币权重）× K_KILL（杀蚁权重）组合试验（2026-11-08）

前置：K_TOWER 存量线已证伪（§7.13 commit `f2c6d0b`）；K_KILL 单测有效（§12：0.01/0.03/0.05
→ 62.5%/68.8%/56.2%，合并 60.4%）；COIN_ALPHA 单测在**旧 unified 架构 vs pin** 下全线负
（补算见 `code/test_match/_recompute_leaf_coin_results.py`，commit `de4b513`）。

## 1. 动机（用户提出）

同时加大「金币权重」和「杀蚁权重」。两者此前**从未合起来测过**（只有 uniform+KILL，那是先验不是金币）。
机制上：
- `AZAI_LEAF_COIN_ALPHA=α`（leaf_fn 里 `v += α·coins/300`）：让金币更值钱 ⇒ 更攒钱/HOLD；
- `AZAI_LEAF_KILL_K=k`（`_leaf_value` 里 `v += k·击杀数`）：让击杀更值钱 ⇒ 更爱放闪电。
- 假设的组合价值：**「攒钱到 90 → 放闪电 → 杀蚁」** 这条链，一个管"攒"、一个管"放"，可能互补。
- 风险：离线预检显示 +α 更 HOLD/降级**而非**放闪电（α≥0.5 反而抑制闪电），可能与 K_KILL 抵消。

## 2. 关键架构注意（诚实记录）

- COIN_ALPHA 只在**旧 unified + flat rollout 架构**下测过（对手是 pin，不是镜像自对弈），
  **从未在现役稀疏 UCB（per-decision v3）架构下单独测过**。
- K_KILL 是在现役架构下测的（镜像 A/B vs 现役 K_KILL=0）。
- 所以本试验的 G1 是「COIN_ALPHA 在现役架构下的**首次**单独测量」，是后面读 G2/G3 的必要对照。

## 3. 设计：3 组镜像 A/B，每组 16 局

现役 B = `BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1`
（= per-decision v3，K_KILL=COIN_ALPHA=0，逐位同现役）。

| 组 | A（挑战臂） | B（对照） | 回答什么 |
|---|---|---|---|
| g1 | 现役 + `AZAI_LEAF_COIN_ALPHA=0.1` | 现役 | COIN 在现役架构下单独有没有效 |
| g2 | 现役 + `AZAI_LEAF_KILL_K=0.01;AZAI_LEAF_COIN_ALPHA=0.1` | 现役 | 组合1 vs 现役（参照 K_KILL=0.01 单测 62.5%） |
| g3 | 现役 + `AZAI_LEAF_KILL_K=0.03;AZAI_LEAF_COIN_ALPHA=0.1` | 现役 | 组合2 vs 现役（参照 K_KILL=0.03 单测 68.8%） |

- 参数依据：K_KILL 取单测的两档（0.01 保守健康 / 0.03 最优）；COIN_ALPHA=0.1 = 旧离线预检甜区
  （≈2.7× 值网自带 +0.037）。COIN_ALPHA 用 linear 模式（默认）。
- 每臂 16 局 = seeds 100-107 × 2 座位（`--paired-sides`），`--jobs 8`，`--resume --retry-invalid 1`。
- 座位约定：**A = 挑战臂 / B = 现役**；读结果 A 胜率>50% 或 Δhp(A−B)>0 = 挑战臂更好。
- 3 组串行（每组 8 并行，避免 >16 进程），总约 9-12 小时。

## 4. 输出

`match_results/coin_kill_combo_ab_20261108/{g1,g2,g3}/`，每组 `seed*_p*.log` + `_run.log` + `_progress.json`。
行为从 `--trace-ops` + progress 逐回合读（建塔/拆塔/升级/HOLD/闪电/击杀/塔数/基地血末值）。

## 5. 判读（诚实版，避免重蹈 K_TOWER overclaim）

1. **g1（COIN 单独）**：若 COIN=0.1 在现役架构下也负或近 tie ⇒ 说明「加大金币权重」这条本身在现役架构带不出胜率，
   与旧 unified 结论一致（只是换了个更公平的镜像对照）。
2. **g2/g3（组合）**：核心判据 = **组合是否 > 对应 K_KILL 单独**（0.01→62.5% / 0.03→68.8%）。
   - 组合 < K_KILL 单独 ⇒ 「攒钱」和「放闪电」**互相抵消**，COIN 拖后腿；
   - 组合 ≈ K_KILL 单独 ⇒ COIN 无增量；
   - 组合 > K_KILL 单独（且 >60~70%）⇒ 互补，值得继续调 α。
3. **行为判据**：COIN 单独是否让「建塔/升级↓、HOLD↑」但不压闪电；组合是否「攒钱↑ 且 闪电/击杀↑」。
   若出现 K_TOWER 式的 churn（建塔暴涨/升级消失/闪电崩），立即记负。
4. 所有「不显著」结论按「样本不足，方向不确定」记录，不硬凑。
