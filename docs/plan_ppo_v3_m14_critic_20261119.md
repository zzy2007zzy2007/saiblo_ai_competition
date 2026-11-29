# 计划 · PPO v3 · M14 —— 加 critic（value head + GAE λ<1）并跑三臂对照

状态：**计划**（写于动手前）。交付文档将是 `docs/ppo_v3_m14_critic_20261119.md`。

## 0. 背景（已定结论，本任务不推翻）

| 结论 | 来源 |
|---|---|
| γ=0.98 的折扣回报 `G_γ` 与胜负**脱钩**（t0=50% 时符号一致率 0.5、AUC 0.486）；γ=1 时 `Σr = 终局血量差` | `docs/ppo_v3_m11_gamma_alignment_20261118.md` |
| 中途 H2H：γ=1.0（无 critic）**明显更差**（A vs 对照 25.0%、Δhp −5.34±1.36、t=−3.9），同起点同预算 | `match_results/h2h_g1_vs_g098_iter90.json` |
| 当前最优 = `iter0200.pt`（small、线性头、γ=0.98、无 critic）对 rv4 84.4% / Δhp +8.78 | `docs/ppo_v3_m5_20261118.md` |

解释：**受限于方差，不是偏差**。γ<1 在这里起"降方差/改善信用分配"的作用；能同时拿无偏目标 + 低方差的
唯一做法是 **critic + GAE(λ<1)**。M14 就是把这条路实现出来并做三臂对照。

## 1. 代码改动（只碰 4 个文件）

| 文件 | 改什么 |
|---|---|
| `code/my_ai/az_intent/ppo_v3.py` | `ValueHead`（74→64→ReLU→1，零 BN）+ `Policy(critic=...)` + `forward_value` / `features`；`compute_gae()`；`check_critic_lam()`；`explained_var()`；`PPOTrainer.update(critic=, lam=, vf_coef=, clip_vloss=)`；`REQUIRED_LOG_FIELDS` 加 6 个字段 |
| `code/my_ai/az_intent/ppo_v3_train.py` | `--critic {none,vsmall}`、`--gae-lam`、`--vf-coef`、`--clip-vloss`；`configure_train_scope` 把 value head 纳入**每一档**并断言其 BN=0；ckpt 的 spec/平铺字段加 `critic`；日志填 `loss_v`/`explained_var`/`V_mean`/`V_std` |
| `code/my_ai/az_intent/ppo_v3_collect.py` | `policy_spec` 加 `"critic"`、`build_policy` 透传（否则 worker/评测端 `strict=True` 加载会因缺 `value_head.*` 键而崩） |
| `code/test_match/test_ppo_v3.py` | T23（`critic=none` 逐位回归）、T24（GAE 五条 + value head 可训性） |

**不碰**：`ppo_v3_pos.py`、`ppo_v3_arch.py`、`Ant-Game`、引擎、老管线。

### 1.1 三条硬约束（怎么保证"加不加 critic 是唯一变量"）

1. `critic=none`（默认）走**原样代码路径**：`A = compute_returns(...)`（= 老的 `g_eff`），不做任何 `+0.0`、
   不多抽一次随机数 ⇒ 同 seed 同数据的日志字段**逐位相等**（T23 用一份"改前代码的逐字复刻"当基准）。
2. **advantage 归一化不改**：仍是 batch 级 `(a − mean)/std`（`adv = ((g_eff − g_eff.mean()) / (std+1e-8))`）。
3. **rollout 不存 V**：V 在 `update()` 里用当前策略 + buffer 的 obs **统一算一次**（chunk 前向、`no_grad`），
   GAE 用它当 `V_old`；价值损失的梯度走 minibatch 内**重算**的 `V(s)`（标准 PPO，与 `logp_old` 同理）。

### 1.2 GAE 的口径（写下来，避免歧义）

* `δ_t = r_t + γ·V_{t+1} − V_t`，`A_t = δ_t + γλ·δ_{t+1} + …`，按 `(game_id, seat)` 分轨迹（与
  `compute_returns` 同一分组 ⇒ 跨局/跨座位不串）；轨迹末尾 `V_{t+1} = 0`（基地 HP 归零 = 真 terminal；
  截断局同样按 terminal 处理 —— 已知近似，写进文档）。
* 价值目标 `R^λ = A + V_old`；`loss = loss_pi − ent_coef·H + vf_coef·0.5·MSE(V(s), R^λ)`。
* `explained_var = 1 − Var(R^λ − V_old)/Var(R^λ)`（V=0 ⇒ 0，V 完美 ⇒ 1）。
* **数学事实**（T24(c) 会用）：`V≡0` 时 GAE 退化成"折扣求和"，但折扣是 **γλ** 而不是 γ
  （`A_t = Σ (γλ)^{k−t} r_k`）；`λ=1 且 V≡0` 才等于 `compute_returns(γ)`。任务描述里写的是后者，
  测试里两条都断（γλ 那条用公开 API，λ=1 那条直接调 `compute_gae`）。
* `lam<1` 且 `critic=none` ⇒ **直接报错**（`check_critic_lam`；`compute_returns` 自己的 `lam≠1` 断言保留）。

## 2. 单测

* **T23**：`critic=none` 与"改前代码的逐字复刻"在同一 buffer 上比 `update` 日志**逐位相等**（含 `apply=True`
  的最终权重逐位相等）；两条 aux 通路各一遍（`aux_lam=0` 与带 `q_center` 的 `aux_lam=0.1`）。
* **T24**：(a) GAE 与朴素双重循环 `<1e-9`；(b) `lam<1 & critic=none` 抛错；(c) `V≡0` 退化（γλ + λ=1 两条）；
  (d) `explained_var` 完美 V ⇒ 1.0、V=0 ⇒ 0.0；(e) `critic=vsmall` 的 `ratio@epoch0 ≤ 1e-5`；
  (f) value head 参数 = 4,865、BN=0、`train_scope` 三档都含 value head。

## 3. 三臂实验（全部从 iter 0 起跑，串行）

共同：`--arch small --warm-start-head`（**不 resume**）、`--games-per-iter 64 --workers 8 --device cuda
--minibatch 4096 --aux-lambda 0.1 --seed 0 --ckpt-every 10 --iters 80`

| 臂 | 参数 | out-dir |
|---|---|---|
| 对照 | `--gamma 0.98` | `training_history/ppo_v3_m14_base` |
| A | `--gamma 0.99 --critic vsmall --gae-lam 0.95` | `training_history/ppo_v3_m14_g099c` |
| B | `--gamma 1.0 --critic vsmall --gae-lam 0.95` | `training_history/ppo_v3_m14_g1c` |

预算：3 × 80 × ~45 s ≈ 1.8 h；评测三对（A vs 对照、B vs 对照、B vs A）各 32 局
（`eval_ppo_v3_vs_ppo.py --games 16 --workers 8 --pos-source s1hp`，每对 ≈5 min）⇒ 总 ~2.2 h。

## 4. 判据（预注册，抄自任务）

1. 主判据 = H2H 的 `a_winrate` + `Δhp ± se`（配对、零和）；
2. **关键预测**：critic 若能替代 γ<1 的降方差作用 ⇒ **臂B（γ=1+critic）≥ 对照**；若 B ≤42% ⇒ 方差削减不够；
3. 若臂A（γ=0.99+critic）≥58% ⇒ 找到比 γ=0.98 更好的折中；
4. 三臂都不可分辨 ⇒ 这条路在本预算下无效，回去堆训练量/换结构。

## 5. 风险与对策

| 风险 | 对策 |
|---|---|
| value head 进 `state_dict` 而 worker/评测端不建 ⇒ `strict=True` 崩 | `spec["critic"]` 全链路透传（`policy_spec`/`build_policy`/`load_ckpt`），T24 里跑一次 `build_policy` 往返 |
| V 前向在 8 GB 显存上 OOM（60k×28×19×19） | 分块（2048 行/块）+ `no_grad` |
| 训练变慢（每 iter 多一次全量 V 前向） | 只在 `critic=vsmall` 时发生；预算里按 +10% 打到 45 s/iter |
| 两个 run 写同一 out-dir | 三条命令的 `--out-dir` 各不同，跑前 `Test-Path` 确认不存在 |
