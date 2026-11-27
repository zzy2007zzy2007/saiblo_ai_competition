# 计划：把目标条件探索 + 低频奖励的**所有退火**改成 `N_i` 度量

> 状态：**设计方案（未实现）**　日期：2026-11-27
> 前置阅读：`docs/goal_bias_annealing_20261123.md` §15（现状的全部公式与依赖关系）
> 实现位置：`code/my_ai/az_intent/ppo_v3_train.py`
> - `explore_f` L884 · `explore_beta_at` L924 · `explore_beta_at_gated` L958
> - `goal_bias_c_at` L1799 · `goal_bias_eta_scale` L1812 · `goal_bias_eta_scale_gated` L1824 · `goal_bias_p_eff` L1897
> - `GoalBiasController._w_counts` L2175 · `_gate_min` L2184

---

## 1. 问题：一半机制跟 `N` 走、一半跟 `t` 走，而后者分母含 `T`

### 1.1 现状（逐条，准确）

| 机制 | 现状公式 | 依赖 |
|---|---|---|
| 目标抽样权重 | `w_j = 1/(N_j + ε₁)` | **N**（每类独立）|
| 目标门控 K₁ | `min_{j∈pool} N_j ≥ K₁` ⇒ 记录 `t_open1` | **N** |
| 奖励 `f_i` | `1/(max(0,N_i−K_f)+ε₂)` / `−N_i/ΣN` / `exp(−(N_i/M1)²)` | **N**（每类独立）|
| 奖励门控 K₂ | `min_{i∈focus} N_i ≥ K₂` ⇒ 记录 `t_open2` | **N** |
| 可用率加权 γ | `w_j ← w_j · avail_rate_j^γ` | **N / 状态** |
| **`p_eff`（探索概率）** | `C(t) = C0·anchor·grow^u`，`u=(t−t_open1)/(T−1−t_open1)`；`p_eff = Σw/(Σw+C)` | **t 与 T** |
| **`η`（偏置幅度）** | 线性 `η_table·[(1−r)(1−u)+r]`（同一个 `u`）；高斯可选 `r+(1−r)exp(−((t−t_open1)/M2)²)` | 线性 **t/T**；高斯若显式给 `M2` 才独立，**默认 `M2 = (T−1−t_open)/4`** |
| **`β`（奖励系数）** | `β0·(1−u₂)+β_end·u₂`，`u₂=(t−t_open2)/(T−1−t_open2)` | **t 与 T** |
| 闭环 β（mode 2） | `β_t = β_{t−1}·target/dose_{t−1}`（clamp） | 实测剂量，**不绑 T** ✅ |

### 1.2 后果（实测，不是推测）

"**跑更多 iter ⇒ 退火自动变慢**"，而且慢得很快（窗口 ∝ `T−1−t_open`）：

| 臂 | T | 退火窗口 | 后果 |
|---|---|---|---|
| E14/E15 | 40 | 28 | `p_eff` 在 iter 17 就降到 0.15 |
| **E25f** | **120** | **108（3.9×）** | 拐杖几乎不撤 ⇒ none 组自发 **1/2369 = 0.042%**（E25e 是 11/910 = **1.21%**）|
| **E28c** | **100** | **84** | iter 41 时 `p_eff` 仍 **0.284** ⇒ 结构上测不到"发起"（none 0/769）|

⇒ **"想练更多 iter" 与 "想及时撤拐杖" 互相冲突**。E25f 与 E28c 两条结论都因此被污染（前者不能回答"训练更久是否更差"，后者不能回答"奖励能否加成到发起"）。

### 1.3 结论

`t_open`（由 N 决定）→ 喂给一条**速度为 `f(T)`** 的曲线 ⇒ 两个来源混在一起，既难调、也让"改 T"变成隐性实验变量。**必须把"多大力度 / 多快撤"从 `T` 里解耦。**

---

## 2. 设计：唯一的进度变量 `s_i`

### 2.1 定义

```
s_i = clamp( progress_i / K , 0, 1 )        # 类 i 的"练够了多少"：0 = 没练过，1 = 练够
```

`progress_i` 两种口径（新参数 `--anneal-progress`）：

| 口径 | 公式 | 含义 | 风险 |
|---|---|---|---|
| `hits`（纯命中） | `progress_i = N_i` | 只有真的做过才算 | **结构上不可达的类永远 `s=0` ⇒ 偏置/奖励永不退火** |
| **`hits_or_draws`（建议默认）** | `progress_i = max(N_i, rounds_drawn_i × p̄)` | "**抽中过很多次但一次没成功**"也算练过 | 可能**过早退火**（试了但没成，之后就不再给机会）|

其中：
- `N_i` = 类 i **被真正执行（选中）** 的累计次数 —— 就是 `ExploreCounter.counts` 的 hit 口径（与 `goal_bias_n_hit` 同源）；
- `rounds_drawn_i` = 类 i 作为**目标**被抽中的累计局数 —— 现有 `goal_bias_n_draw`（只有 pool 内的类有）；
- `p̄` = 该类在当前策略下"被抽中后真的做到"的经验比例（用 `hit/draw` 的历史平滑值，缺省 1）。

**为什么默认 `hits_or_draws`**：`hits` 口径下，若某个类结构上不可达（如早期的 SNIPER：QUICK 塔 ∧ 200 币的交集长期为 0），`s_i` 恒 0 ⇒ `p_eff` 永远高位 ⇒ **整个 run 永远满剂量**，实验无法收尾。`hits_or_draws` 保留"试了就算"的语义，让退火必然能完成，同时不掩盖"没成功"这个事实（它仍体现在 `N_i` 与命中率的读数里）。

### 2.2 关键性质

- `s_i` **单调不减**（`N_i`、`rounds_drawn_i` 都是累计量）⇒ 进度条只前进不后退；
- `s_i` **与 `T` 完全无关**；
- `s_i` 天然**持久化**（`N_i` 与 `n_draw` 都已在 `explore_state` 里）⇒ **续训不需要 anchor 之类的冻结量**；
- `s_i = 1` ⇔ "该类练够 K 次"（与现有门控 `min N_j ≥ K` 语义完全一致 ⇒ 可以把门控合并进 `s`）。

---

## 3. 逐机制的替换（"现在 → 改成"）

### 3.1 `p_eff`（探索概率）

```
现在：C(t) = C0·anchor·grow^u,  u=(t−t_open1)/(T−1−t_open1)
      p_eff = Σw / (Σw + C(t))                 ← 起点由 Σw 与 C(0) 反算，且随 N 漂移
改成：p_eff = p_low + (p_high − p_low)·(1 − s_pool)
      s_pool = min_{j ∈ pool} s_j              ← 由"最欠练的那个池内类"决定
      p_high = `--anneal-p-high`（默认 0.5）、p_low = `--anneal-p-low`（默认 0.05）
```

**为什么不再由 `Σw/(Σw+C)` 反算**：`Σw = Σ 1/(N_j+ε₁)` 本身随 N 下降，导致"起点"也在漂 ⇒ 现状里 `anchor` 就是为了掩盖这一点。用显式 `p_high` 后：`s_pool=0 ⇒ p=p_high`、`s_pool=1 ⇒ p=p_low`，**端点明确、与 Σw 无关**。`w_j` 仍用于"抽谁"（§3.5）。

### 3.2 `η`（logit 偏置幅度）—— **按目标类各自退火**

```
现在：η = η_table·[(1−r)(1−u)+r]              ← 所有目标共用一条按 t 的曲线
改成：η_j = η_table·[ r + (1−r)·(1 − s_j) ]   ← **目标 j 练够就撤它自己的偏置**
```

⇒ 好处：SNIPER（练得慢）的偏置保持得久，而 QUICK/MORTAR（早就练够）的偏置先撤 ⇒ **不需要一个全局 K₁ 折中**。

### 3.3 `β`（低频奖励系数）

```
现在：β = β0·(1−u₂) + β_end·u₂,  u₂=(t−t_open2)/(T−1−t_open2)
改成：β = β_end + (β0 − β_end)·(1 − s_focus),  s_focus = min_{i ∈ focus} s_i
```

### 3.4 门控 `K₁ / K₂` ⇒ 与 `s` 合并

```
现在：min_j N_j ≥ K  ⇒ 置 t_open，之后按 t 退火
改成：K 改名为 K_p / K_eta / K_beta（可各自不同，直接进 s_i 的归一化）
      ⇒ **"门控"这个概念消失**：s_i 从 0 连续走到 1，退火是连续的
```

### 3.5 保持不变（本来就是 N）

- `w_j = 1/(N_j + ε₁)`：抽谁（每类独立）；
- `f_i`（`inv` / `share` / `gauss M1`）与 `--explore-r-aux {centered,one_sided,raw}`：奖励形状；
- **闭环 β（mode 2）**：它跟的是**实测剂量**而非 `t`，与 `s` 正交，保留；
- `--explore-beta-eps` 与 `--explore-eps` 分家（ε₁ vs ε₂）保持。

---

## 4. 与 `T` 解耦的程度 —— 以及一条**可测的验收标准**

```
· `T` **只决定何时停**，不进入任何退火公式
· 推论（强判据）：**同一 seed 下，T=40 与 T=200 的运行，其前 40 iter 应逐位相同**
  （因为前 40 iter 里所有 `s_i` 的演化只取决于 N，而 N 的演化只取决于策略与 seed）
⇒ 这就是本方案的**验收实验**：
   A: `--iters 40  --anneal-mode count`
   B: `--iters 200 --anneal-mode count`
   比较前 40 iter 的 `goal_bias_p_eff` / `goal_bias_eta_*` / `explore_beta` / buffer 行数
   ⇒ **全部逐位相同** = 解耦成功
   ⇒ 旧实现（`time` 模式）下**必然不同**（可用作反向验证）
```

⚠️ 一个细节：`--iters` 还影响 `ckpt-every`、日志窗口等**非训练数值**，验收只比"训练数值 + buffer"。

---

## 5. 兼容性、默认值与续训

```
`--anneal-mode {time, count}`  （默认 **time** = 现状 ⇒ **逐位不变**）
count 模式新增：
  --anneal-progress {hits, hits_or_draws}   （默认 hits_or_draws）
  --anneal-K-p     （默认 150）
  --anneal-K-eta   （默认 150）
  --anneal-K-beta  （默认 300）
  --anneal-p-high  （默认 0.5）
  --anneal-p-low   （默认 0.05）
```

**续训**：`N_i`、`n_draw` 已在 `explore_state` 里 ⇒ **count 模式下进度天然可恢复**。
`gb_gate_anchor` / `gb_avail_rate` 在 count 模式下**不再需要**（没有 `anchor` 这一层），但**保留字段**以免破坏旧 ckpt 的读取。

---

## 6. 预期收益与风险（诚实版）

### 收益
1. **消除"iter 多 ⇒ 退火慢"** ⇒ E25f / E28c 那类混淆从根上消失；长跑终于有意义。
2. **每个类自己的进度条** ⇒ 冷门类自动获得更久的偏置/奖励，不需要全局 `K` 折中。
3. **自动课程（自平衡反馈环）**：`s_pool` 由最慢的类决定 ⇒ 没练够 ⇒ `p` 保持高 ⇒ 更多偏置局 ⇒ 更多样本。这在 E25 系列里已经手工模拟过（`K₁=150` 的效果），但要靠手调；count 模式是自动的。
4. **续训更简单**：进度条随 N 存，不需要冻结 `anchor`。

### 风险
1. **`hits_or_draws` 可能过早退火**：抽了很多次但没成功 ⇒ `s` 提前到 1 ⇒ 之后不再给机会。需要在文档/读数里同时看 `hit/draw` 转化率。
2. **反馈环可能失控**：若某类永远练不够（且用 `hits` 口径），`p` 永远高 ⇒ 其它类的样本被挤（表现为"偏置局占比过高、none 局过少"）。监控项：`none 局占比`。
3. **与历史臂不可横比**：count 模式必须新起基线，不能与 `time` 模式的臂直接比较（曲线形状不同）。
4. **`s_i = 1` 之后永久为 1**（单调）⇒ 若某类后期又变冷门，不会"重新给奖"。这是有意的（我们要的是"练够过一次就够"），但要写明。

---

## 7. 落地步骤（给实现者，**本文档不实现**）

```
① `--anneal-mode count` + 6 个新参数 + `s_i` 计算
   复用：`ExploreCounter.counts`（N_i）、`GoalBiasController.n_hit` / `n_draw`
   新增纯函数：`anneal_s(progress, K)`、`anneal_p(s_pool, p_high, p_low)`、
              `anneal_eta(s_j, r)`、`anneal_beta(s_focus, b0, b_end)`
② 自检（必须全过）
   a. `--anneal-mode time` ⇒ buffer 11 列 / policy_state 28 张量 / jsonl 训练字段 **逐位不变**
   b. §4 的验收：T=40 vs T=200 前 40 iter **逐位相同**（反向：time 模式必须不同）
   c. 单测：`s` 单调、clamp 到 [0,1]；所有类 `s=1` ⇒ `p=p_low / η=r / β=β_end`；
      `s=0` ⇒ `p=p_high / η=η_table / β=β0`
   d. 续训：从 iter0020 续到 iter0040（count 模式）⇒ `p_eff`/`η` **逐位相同**
③ 1-iter 冒烟（核对 `p_eff(0)=p_high`、`η=η_table`、`β=β0`）
④ 起 **E30**：`--anneal-mode count` + 100 iter
   （建议起点：`K_p=K_eta=150`、`K_beta=300`、`p_high=0.5`、`p_low=0.05`、γ0.995、
     3 类池 5/9/8、`raw` 奖励 + 闭环钳位 64、无 ban）
   判据：**none 组 `upg_l2` 率**（锚 E25e = 1.21%）+ 末段（`p_eff<0.1`）窗口 + `coins_p90`
```

---

## 附：一张"谁依赖什么"的最终期望状态

| 量 | 依赖 `N` | 依赖 `t` | 依赖 `T` |
|---|---|---|---|
| `w_j`（抽谁）| ✅ 每类独立 | ❌ | ❌ |
| `s_i`（进度条）| ✅ 每类独立 | ❌ | ❌ |
| `p_eff` | ✅（经 `s_pool`）| ❌ | ❌ |
| `η_j` | ✅（经 `s_j`）| ❌ | ❌ |
| `β` | ✅（经 `s_focus`）| ❌ | ❌ |
| `f_i` | ✅ 每类独立 | ❌ | ❌ |
| 闭环 β | ✅（经剂量）| ⚠️ 时序对齐 | ❌ |
| **何时停** | — | — | ✅ **唯一保留的 T 作用** |
