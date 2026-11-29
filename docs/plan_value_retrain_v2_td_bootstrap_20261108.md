# 计划：TD bootstrap 重训价值网（第一格：terminal → V₁ → V₂ 用 terminal+λ·V₁(s_{t+τ})）

> **状态（2026-11-11 执行完毕）：第一格离线判据不通过 ⇒ 本轮收敛，不迭代第三轮、不跑棋力 A/B。**
> 结果见 `docs/value_net_retrain_v2_td_bootstrap_20261108.md`（V₁ val MSE 0.20560；V₂×3 val MSE
> 0.10635/0.05890/0.02809；三个 λ 都没长出 90 币折点，金币定价量级随 λ 单调变小）。
> 另修了 `run_value_arms_probe.py` 的组别解析 bug（v1 文档 P0-3 表的数其实来自 no_tower 组）。

日期：2026-11-08
前置：值网 9 臂重训证明「换标签推不动金币定价」（`docs/value_net_retrain_v1_20261101.md`）；
现役值网读不懂「塔的账」和 90 币折点。用户提出 TD bootstrap 迭代（terminal 当第一轮真实锚，
后续用 `(1-λ)·terminal + λ·V_{上一轮}(s_{t+τ})` 逐步延长视野）。

## 1. 为什么这是新东西（不是再来一次 terminal）

历史 `az_train.add_weighted_labels` 的「加权未来 HP 差」标签用的是**真实引擎推进后的真实 HP 差**
（n-step return，MC 口径），**不是**用网自己的输出 bootstrap。本方案第一次在价值网层面用
「V 输出当 target + terminal 锚」做 TD bootstrap，理论上能把「预测终局血量差」这个高方差任务
换成「短视野 + bootstrap」的低方差任务，可能突破 terminal 标签 R²≈0.47 的可预测上限。

## 2. 第一格范围（不做多轮迭代，先验证「第二轮」这一格）

- V₁ = terminal 标签训（= 历史 arm1「terminal 重训对照」，但用**全 256 局**，不是 116 局快照）。
- V₂ = 标签 `(1-λ)·terminal + λ·V₁(s_{t+τ})`，λ ∈ {0.3, 0.5, 0.7}。
- τ = **16 决策点**（≈ 8 回合，与亚军 horizon 同量级；npz 帧 = 决策点，每回合 2 决策点）。
  若第一格有信号，再补 τ ∈ {8, 32}。

## 3. 数据与步骤

数据：`training_history/collect_v2_s1`（256 局 / 172,752 决策点，unified 自对弈）。
⚠️ 之前 `value_retrain_v1/cache_snap1` 只有 116 局快照；这次**重建全量 cache**（`--limit 0`）。

1. **建全量 cache**：`build_value_cache_from_npz.py --src collect_v2_s1 --out value_retrain_v2/cache_all`。
2. **训 V₁**：`train_value_net.py --cache cache_all`（terminal 标签，与历史 arm1 同口径，全 256 局）。
3. **造 bootstrap 标签**（新脚本 `make_bootstrap_targets.py`）：
   - 读 cache 的 board/stats/player/value_target/meta（counts 记录每局行数）；
   - 对每帧 t，取**同局** t+τ 帧的 (board, stats)，用 V₁ 前向推理得 `V₁(s_{t+τ})`；
   - ⚠️ **player 视角**：τ=16 是偶数 ⇒ t 与 t+τ 同 player，符号天然一致；若 t+τ 越过局末 ⇒ 用 terminal 标签（无 bootstrap）；
   - 新标签 = `(1-λ)·value_target + λ·V₁(s_{t+τ})`，写 `value_target_boot_λ{λ}.npy`；
   - 校验：打印新标签的 mean/std/与 terminal 的 corr，确认没炸（不应出现 NaN/量级爆炸）。
4. **训 V₂**（3 个 λ）：train_value_net.py 读 board/stats/player + 替换后的 value_target。
5. **离线探针**（`probe_value_coin_curve.py` 同款，样本 = 真实日志 103 个有塔局面）：
   - ① `slope_cd0 > 0`（金币对价值为正）且 ② `slope_cd0 > slope_cd≥0.6`（冷却好时金币更值钱）；
   - ③ 90 币折点是否比 V₁（terminal 版）更早/更明显出现。
   - 对照：V₁（terminal）和现役 `valnet_A2`。

## 4. 判据（诚实，不直接上棋力 A/B）

- **主判据（离线）**：V₂（某个 λ）是否比 V₁/现役 在 90 币折点 / 金币斜率方向 / 塔价值排序上
  **明显更好**（折点从无到有，或斜率方向转对）。
- **这一步不跑棋力 A/B**（历史已证「离线更准≠棋力」，先看离线有没有真信号）。
- 若三个 λ 的 V₂ 离线探针都和 V₁ 一样（无折点、斜率方向不对）⇒ 记「TD bootstrap 第一格在
  离线层面就推不动」，本轮收敛，不再迭代第三轮。
- 若某个 λ 明显变好 ⇒ 再谈「用探针选 λ → 跑棋力 A/B」或「迭代第三轮」。

## 5. 成本与产物

- 训练每臂 ~2 min（GPU），V₁ + 3×V₂ + 探针 ≈ 30-60 min 内完成。
- 产物：`value_retrain_v2/`（cache_all、V₁、3 个 V₂ ckpt、bootstrap 标签、探针结果）。
- 结论写进 `docs/value_net_retrain_v2_td_bootstrap_20261108.md`（§：执行 / 标签构造校验 / 探针表 / 结论）。
