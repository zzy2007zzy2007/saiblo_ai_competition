# 探索/偏置状态持久化 + 正确续训（审计 Y5）

> 2026-11-26。用户提出：**阈值（K₁）调高后 40 iter 可能不够，需要续训**，但 `--resume` 以前
> 只恢复权重、**不恢复任何计数/门控状态** ⇒ 续训会让**剂量爆表**、退火重来。
>
> 本文记录：问题、实现、**A/B 验证证据**、老 ckpt 的处理、`--iters-mode total` 的语义。

---

## §1 问题（审计 Y5 的五条，逐条对应实现）

| # | 问题 | 不修的后果 |
|---|---|---|
| ① | `ExploreCounter.counts` 归零 | `f` 全 = `1/ε` ⇒ `Δf` 回到"所有类都最该探索"⇒ **r_aux 爆表**（剂量回到 iter0 的 360%） |
| ② | goal-bias 的 `N_j` 归零 | `w_j = 1/(N_j+ε)` 全相等 ⇒ **计数采样退化成均匀采样**；门控回到"未放行" |
| ③ | `t_open1 / t_open2` 丢失 | `η` 从 1.0 重来 ⇒ **退火白做**（且与 `t/T` 的总进度矛盾） |
| ④ | 闭环 β 的 `adv_std_env_0` 丢失 | 剂量基准错 ⇒ 闭环从错的初值开始 |
| ⑤ | `--iters` 只有"再跑 N iter"语义 | 无法表达"续到第 T iter"，退火进度按剩余 iter 算 ⇒ 也错 |

## §2 实现

### 2.1 存什么、存哪

`explore_state`（**纯 JSON 可序列化**）随 ckpt 一起存（`torch.save` 的 dict 里多一个键），
**同时**写一份人类可读的 sidecar `out_dir/explore_state.json`（便于检查/手改；**真源仍是 ckpt**）：

```python
explore_state = {
  # 探索奖励（M53）
  "counts":    [int] * 24,        # ExploreCounter.counts（每类累计被执行次数）
  "n_bar0":    float,             # --explore-dose-mode adapt 的基准
  "explore_dose_mode": "cum",     # 口径（cum/window/adapt）
  "explore_window": int, "explore_f_shift": int, "explore_f_m": float, "explore_eps_f": float,
  # goal-bias（A1）
  "gb_n_draw": {"5": int, ...},   # 被抽中的局数（诊断）
  "gb_n_hit":  {"5": int, ...},   # **真的被执行**的次数（w_j 与门控都读它）
  "gb_t_open": int | None,        # 门控放行 iter（锁死值）
  "gb_pool":   [int, ...],
  # 进度与闭环
  "iters_done": int,              # **已完成的 iter 数**（`--iters-mode total` 用它当起点）
  "t_open1": int | None,          # M53 的覆盖门控放行 iter
  "adv_std_env_0": float | None,  # 闭环 β 的分母基准
  "f_mode": "share", "beta_loop_mode": 0,
}
```

* 只在**开了探索或 goal-bias** 时写（否则 `None`）⇒ **默认配置下 ckpt 只多一个 `None` 字段**，
  老代码/老读法不受影响。
* 存点：每个 `iter{n}.pt`（`ckpt-every`）与收尾 `iter{T}.pt`。

### 2.2 怎么恢复

`--resume` 时：
1. `load_ckpt` 把 `explore_state` 带回（老 ckpt ⇒ `None`）。
2. **没有 `explore_state` ⇒ 默认拒绝续训**（`return 3`），除非显式
   `--resume-allow-missing-explore-state 1`（那时会 warn"剂量会从 iter0 量级重来"）。
3. 有 ⇒ 在**第一次 `draw()` 之前**恢复（顺序很关键）：`ExploreCounter.counts` / `n_bar0`、
   `GoalBiasController.n_hit / n_draw / t_open`、`t_open1`、`adv_std_env_0`，并逐项打印
   （例：`↳ 恢复 explore_counts: ΣN = 8112（24 类，非零 14 类）`）。

### 2.3 `--iters-mode {relative,total}`

| 模式 | `--iters` 的含义 | 退火/门控进度 | 用途 |
|---|---|---|---|
| `relative`（**默认**） | 再跑 N iter | `t/T` 按这 N iter 算 | **与改动前逐位相同**；单次跑完的臂 |
| **`total`** | **总共跑到第 T iter** | 起点 = ckpt 的 `iters_done`，进度仍按 `t/T`（T = 总目标） | **续训**（K₁ 调高后 40 iter 不够时） |

注意点：
* `total` 模式下**必须**给 `--resume`（没有 ckpt 就从 0 开始，等价于 `relative`）；
* `iters_done ≥ T` ⇒ 什么都不跑（会打印提示，不静默空转）；
* **优化器状态没有恢复**（Adam 的动量从头开始）⇒ 续训后的前 1-2 iter 会有轻微跳变，
  见 §3 的 iter3 差异（`r_aux_std` 差 7%）；
* **RNG 状态没有恢复** ⇒ update 的 minibatch 打乱顺序与"不中断"不同 ⇒ **不是逐位复现**，
  但 rollout 的种子是 `seed*1e6 + it*1000 + i`（**按 iter 确定**）⇒ **rollout 本身可复现**。

---

## §3 验证（A/B）

配置：8 局/iter、4 workers、`γ=0.995`、`--explore-f share β=1.5`、`--explore-beta-end 0.5`、
goal-bias 3 类池 `{5,9,8}` + `K₁=2`（让门控在 iter 1-2 就放行，好测 `t_open`）、`ckpt-every 2`。
脚本 `_tmp_resume_ab.sh`，数据 `training_history/_resume_ab/`。

* **A**：不中断跑 4 iter
* **B**：跑 2 iter（存 `iter0002.pt`）→ `--resume .../iter0002.pt --iters-mode total --iters 4`

### 3.1 恢复日志（B 的第 2 段）

```
[train] 续训 .../iter0002.pt（iter 2，arch small，scope head，λ 0.0，ckpt γ 0.995，critic vsep→vsep）
[train] ✅ 找到 `explore_state`（iters_done=2、t_open1=None、f=share、β_loop=0）
[train]   ↳ 恢复 explore_counts: ΣN = **8112**（24 类，非零 14 类）
[train]   ↳ 恢复 goal_bias: N_j = {'5': 66, '9': 42, '8': 3}、t_open = None
[train] `--iters-mode total`：从 iter **2** 接着跑到 **4**（退火/门控的进度按**总进度** `t/T` 算）
[train]   ckpt → .../iter0004.pt（含 explore_state）
```

### 3.2 逐 iter 对比（A 不中断 vs B 续训）

| iter | 说明 | 结果 |
|---|---|---|
| 0 | B1 段（续训前） | **全同**（A/B 用同一 seed ⇒ rollout 种子按 iter 确定） |
| 1 | 同上 | **全同** |
| 2 | **B 的第 1 个续训 iter** | **全同**（`explore_r_aux_std`、`upg_l2`、`coins_p90`、`goal_bias_p_eff` 全部一致） |
| 3 | B 的第 2 个续训 iter | 2 个字段不同：`explore_r_aux_std` **0.1194 vs 0.1111**（差 7%）、`coins_p90` **62.81 vs 62.50**（差 0.5%） |

字段级：**22/24 相同**。

### 3.3 逐项"接上了/没接上"

| 检查 | 证据 | 结论 |
|---|---|---|
| **① 剂量没爆** | B 的 iter2 `explore_r_aux_std` **0.4966**（与 A 逐位相同）、iter3 **0.1111** vs A 0.1194 | ✅ **接上了**（若计数归零，`f=1/ε` 会让它跳到 10-100×） |
| **② counts 接上** | `ΣN = 8112`（24 类、非零 14 类）—— 若不恢复会是 `ΣN = 0` | ✅ **接上了** |
| **③ `N_j` 接上** | `{'5': 66, '9': 42, '8': 3}`（3 类池的总局数 8×2=16 局里命中 111 次两座位合计） | ✅ **接上了** |
| **④ `t_open` / 退火接上** | iter3 的 `goal_bias_p_eff = 0.0973`（A 与 B 都是）；若丢 `t_open` 会退回 `p_high = 0.5` | ✅ **接上了** |
| **⑤ `--iters-mode total`** | 起点 iter 2、目标 4 ⇒ 只跑 iter 2、3 两个（不是 4 个） | ✅ 语义正确 |
| ⑥ 残留差异 | iter3 的 `r_aux_std` 差 7% | ⚠️ **预期内**：优化器动量与 RNG（minibatch 打乱）没恢复，见 §2.3 |

### 3.4 顺带修掉一个真 bug
A/B 第一次跑时三条命令**都**在最后 1 iter 崩：
`TypeError: 'NoneType' object is not subscriptable @ _r_aux = torch.from_numpy(_ex["r_aux"])`
—— `ExploreCounter.apply()` 在 `β_eff <= 0`（退火走到 0 的那一步）时返回 **`None`**，调用方没判。
现在按"本 iter 没有奖励"处理（全 0）。**这是 `--explore-beta-end 0` + 门控晚开时的必踩路径**，
以前没踩到是因为那几臂的 β 没正好走到 0。

---

## §4 老 ckpt 的处理

* 老 ckpt 没有 `explore_state` ⇒ **默认拒绝续训**（`return 3`），并打印五条后果；
* 想强行续训（只为看曲线、不当连续训练）⇒ `--resume-allow-missing-explore-state 1`；
* **不影响老 ckpt 的其它用途**（评测、镜像 A/B、logit 读数）——那些不读这个键。

---

## §4.5 **真实规模**（120 iter 臂）的续训验证：`p_eff` 现在**逐位连续**

§3 的 A/B 是缩小配置（4 iter、8 局）。真实规模上又发现**两件事**：

### 4.5.1 漏了 `anchor` ⇒ `p_eff` 会塌（已修）
用 **E25g**（40 iter、无奖励）的 `iter0020.pt` 续训 2 iter：`N_j` / `t_open` / `η` 都接上了
（`eta_scale` 0.8533/0.8230 与 E25g 自己的**逐位相同**），但 **`p_eff` 从 0.2412 塌到 0.0098**。
根因：`p_eff = Σw/(Σw + C(t))`、`C(t) = C0·anchor·grow^u`，而
**`anchor = Σw(t_open)/Σw(0)`（放行那一刻算一次就冻结）没存** ⇒ 续训时用**当前 Σw**重算 ⇒ `C(t)` 被放大。
**已修**：`explore_state` 增加 `gb_gate_anchor` 与 `gb_avail_rate`（后者参与 `w_j^avail_weight`）。

### 4.5.2 用 **E25f（120 iter）的 `iter0020.pt`** 复验：**逐位连续** ✅
```
[train] ✅ 找到 explore_state（iters_done=20、t_open1=None、f=inv、β_loop=0）
[train]   ↳ 恢复 goal_bias.anchor: 1.000000 → 0.103650
[train]   ↳ 恢复 goal_bias.avail_rate: {'5': 0.0086, '9': 0.0103, '8': 0.0038}
[train]   ↳ 恢复 goal_bias: N_j = {'5': 4346, '9': 2946, '8': 257}、t_open = 11
[train] --iters-mode total：从 iter 20 接着跑到 120
```
| iter | `p_eff`（续训） | `p_eff`（E25f 自己） | `η_scale`（续训） | `η_scale`（自己） | `upg_l2`（续训/自己） |
|---|---|---|---|---|---|
| 20 | **0.34051053534726006** | **0.340511** | **0.9333333333333** | **0.933333** | 13 / 13 |
| 21 | **0.3324071029040158** | **0.332407** | **0.9259259259259** | **0.925926** | 16 / 17 |

⇒ **`p_eff` 与 `η` 都逐位相同**；`upg_l2` 差 1 次（优化器动量/RNG 没恢复，见 §5）。

### 4.5.3 ⚠️ **`--iters-mode total` 的用法陷阱**（我踩了一次）
第 1 次验证我传了 `--iters 24`（想"只跑 2 个 iter"）⇒ trainer 把**总窗口**当成 24
⇒ 退火窗口 `T−1−t_open` 从 108 变成 12 ⇒ **`η_scale` 掉到 0.267（应为 0.933）**、`p_eff` 0.081（应为 0.341）。
**规则：`total` 模式下 `--iters` 必须始终是"这条臂的同一个最终 T"**（E25f 就是 120）；
想中途停就**按 PID 停**，不要靠改 `--iters` 来"缩短"。

---

## §5 局限
2. **RNG 状态没恢复** ⇒ 续训后不是逐位复现（rollout 可复现、update 的打乱不可）。
3. `--iters-mode total` 只改 iter 的**起止**与进度分母；**其它按 iter 计数的量**（例如
   `--ckpt-every`、`RecordBuffer`）行为不变。
4. 验证只到 4 iter / 8 局每 iter 的规模（为了不与 E25d 抢资源）；**长臂（40-160 iter）的续训
   还没在真实规模上验过**——建议第一次真续训时盯 `dose_std_env` 与 `explore_counts.csv` 的头两行。

---

## §6 建议（回答"以后长臂是否直接用 total"）

**建议：长臂默认用 `--iters-mode total`**，理由：
* 它的语义是"**跑到第 T iter 为止**"，与"我想练够 160 iter（可能分几次跑）"直接对应；
* 断点续训时**退火/门控进度自动接上**，不需要人肉算"还剩多少"；
* `relative` 的"再跑 N iter"在**单次跑完**时与 `total` 等价，但它把"剩余"当分母 ⇒
  **一旦续训，退火窗口就被悄悄拉长**（同一个 T 会得到两种 η 曲线）——这正是 Y5 想避免的。
* 代价：`total` 需要 ckpt 带 `explore_state`（本次之后生成的都有），老 ckpt 要先迁移或重跑。
