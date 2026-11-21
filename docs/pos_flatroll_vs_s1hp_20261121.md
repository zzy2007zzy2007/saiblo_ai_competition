# `flatroll` vs `s1hp`：把**搜索阶段 2 的口径**搬来选位置

- 日期：2026-11-21
- 目的（用户定的最终设计）：**两臂的动作类都由 PPO 决定，只换"位置由谁选"**：
  * **A** = PPO 选类 + **flat rollout 选位置**（搜索阶段 2 的口径）
  * **B** = PPO 选类 + **s1hp 选位置**（现役）
- ⚠️ 前两批（`rollout`/`vleaf`）作废的原因已写进 `docs/vleaf_vs_s1hp_20261121.md` §0；
  本节严格避免：**候选不截断**（全部合法位置）、**参数就是搜索口径**（N=64、H=16、对手随机、叶值网 V）。

## 1. 实现（`AZAI_PPO_V3_POS_SOURCE=flatroll`，默认不用 ⇒ 逐位不变）

```
候选 = 该类**全部合法位置**（建塔 31-33、闪电全部；不截断）
每个候选：
  clone → 落 op
  for N = AZAI_FLAT_ROLLOUTS(64):
      for r in 0..H-1（H = AZAI_FLAT_HORIZON(16)）:
          对手按 `_decide_actions` 的 random+opponent 分支做随机动作
            （p(r) = C·exp(-r/K)，BASE = decay(1.0, 3.0)；出招时 70% 建塔 / 30% 降级随机一座塔）
          我方 idle；advance_round()
      叶子 = 叶值网 V（`posnet_A_k5_m32` 的 `value_state`，**tanh**，复用 `_leaf_values_with`）
  分数 = mean(V over N)
argmax（同分按 (x,y) 字典序）
```
默认只对类 `0,17`（`AZAI_PPO_V3_FLATROLL_CLASSES`，与 s1hp 覆盖面一致）。

## 2. 冒烟 + **打分打印**（用户要求：证明两臂都在打分、且选的格子不同）

`AZAI_PPO_V3_FLATROLL_TRACE=1` 会逐决策打印：

```
[flatroll] p0 round=1 cls=0 n_cand=32 选中=(8, 2)  score=+0.2446 次优=+0.2392
[flatroll] p1 round=1 cls=0 n_cand=32 选中=(11, 2) score=+0.1438 次优=+0.1425
[flatroll] p0 round=3 cls=0 n_cand=32 选中=(7, 1)  score=+0.2366 次优=+0.2272
[flatroll] p1 round=3 cls=0 n_cand=32 选中=(13, 2) score=+0.1588 次优=+0.1552
```

⇒ **`n_cand = 32`（全部合法格，不是 1-2）**；每个决策都真的在 32 个候选里选，
且**选中分数严格高于次优**（分辨率存在，不是平局）；两个座位选到的格子不同。

**成本实测**（N=8/H=4 冒烟，用于外推）：`p50 405 ms`、每决策 **32 候选 × 8 × 4 = 1024** 次 `advance_round`
⇒ 单次 advance ≈ **0.40 ms** ⇒ **N=64/H=16 全配置 ≈ 13 s/位置决策**（32×64×16 = 32,768 次）
⇒ 每局约 224 个位置决策 ⇒ **~48 min/局**。
⚠️ 这比父任务估算的 3.4 s/决策 **慢 ~4×**（我的实现每次 rollout 都要 `clone`，且 `advance_round` 是 Python 侧的
native 调用）⇒ **按"只减局数、不减配置"的纪律 ⇒ A/B 降到 8 局**。

## 3. A/B 结果

（跑完填：8 局 / 8 并发 / `--rng-mode actor` / 同一 ckpt / 两臂都 `--pos-source` 不同）
