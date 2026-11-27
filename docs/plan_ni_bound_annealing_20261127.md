# 计划：把目标条件探索 + 低频奖励的**所有退火**改成 **`N_i` 度量（纯高斯，无 K、无 s）**

> 状态：**设计方案（未实现）**　日期：2026-11-27（v2，按用户意见改为"只用 M"）
> 前置阅读：`docs/goal_bias_annealing_20261123.md` §15（现状公式与依赖关系）
> 实现位置：`code/my_ai/az_intent/ppo_v3_train.py`
> - `explore_f` L884 · `explore_beta_at` L924 · `explore_beta_at_gated` L958
> - `goal_bias_c_at` L1799 · `goal_bias_eta_scale` L1812 · `goal_bias_eta_scale_gated` L1824 · `goal_bias_p_eff` L1897
> - `GoalBiasController._w_counts` L2175 · `_gate_min` L2184

---

## 1. 问题：一半机制跟 `N` 走、一半跟 `t` 走，而后者分母含 `T`

### 1.1 现状（逐条）

| 机制 | 现状公式 | 依赖 |
|---|---|---|
| 目标抽样权重 | `w_j = 1/(N_j + ε₁)` | **N**（每类独立）|
| 目标门控 K₁ | `min_{j∈pool} N_j ≥ K₁` ⇒ 记录 `t_open1` | **N** |
| 奖励 `f_i` | `1/(max(0,N_i−K_f)+ε₂)` / `−N_i/ΣN` / `exp(−(N_i/M1)²)` | **N**（每类独立）|
| 奖励门控 K₂ | `min_{i∈focus} N_i ≥ K₂` ⇒ 记录 `t_open2` | **N** |
| 可用率加权 γ | `w_j ← w_j · avail_rate_j^γ` | **N / 状态** |
| **`p_eff`（探索概率）** | `C(t)=C0·anchor·grow^u`，`u=(t−t_open1)/(T−1−t_open1)` | **t 与 T** |
| **`η`（偏置幅度）** | 线性 `η_table·[(1−r)(1−u)+r]`；高斯 `r+(1−r)exp(−((t−t_open1)/M2)²)`（默认 `M2=(T−1−t_open)/4`）| 线性 **t/T**；高斯默认也 **T** |
| **`β`（奖励系数）** | `β0·(1−u₂)+β_end·u₂` | **t 与 T** |
| 闭环 β（mode 2） | `β_t = β_{t−1}·target/dose_{t−1}`（clamp）| 实测剂量，**不绑 T** ✅ |

### 1.2 后果（实测）

"**跑更多 iter ⇒ 退火自动变慢**"（窗口 ∝ `T−1−t_open`）：

| 臂 | T | 窗口 | 后果 |
|---|---|---|---|
| E14/E15 | 40 | 28 | `p_eff` 在 iter 17 就降到 0.15 |
| **E25f** | **120** | **108（3.9×）** | 拐杖几乎不撤 ⇒ none 组自发 **1/2369 = 0.042%**（E25e 是 **11/910 = 1.21%**）|
| **E28c** | **100** | **84** | iter 41 时 `p_eff` 仍 **0.284** ⇒ 结构上测不到"发起"（none 0/769）|

⇒ **"想练更多 iter" 与 "想及时撤拐杖" 互相冲突**；E25f 与 E28c 两条结论都因此被污染。

---

## 2. 设计：一个函数家族 + **每机制一个 `M`**（**不要 K、不要 s**）

### 2.1 核心思想

用户 2026-11-27 定的原则：

> `exp(−(N/M)²)` 里的 **`M` 本身就是软阈值**（`N=M` ⇒ 0.368、`N≫M` ⇒ 0）
> ⇒ **不需要额外的硬阈值 `K`**，也**不需要中间变量 `s_i`**（若要日志里看进度，直接打印 `N_i/M` 即可）

⇒ 四个机制统一成同一形状，各带自己的 `M`（单位都是"该类被执行的次数"）：

```
f_i     = exp( −(N_i / M1)² )                                    # 奖励形状（已有 `--explore-f gauss`）
η_j     = η_table · [ r + (1−r)·exp(−(N_j / Mη)²) ]              # 目标 j 的偏置幅度
p_eff   = p_low + (p_high − p_low)·exp(−(N_pool / Mp)²)          # 探索概率
β       = β_end + (β0 − β_end)·exp(−(N_focus / Mβ)²)             # 奖励系数
```

其中：

```
N_i     = 类 i 被**真正执行（选中）**的累计次数（`ExploreCounter.counts`，hit 口径，每类独立）
N_pool  = min_{j ∈ pool} N_j          # 池内**最欠练**的那个（池 = 5,9,8）
N_focus = min_{i ∈ focus} N_i         # 关注集合里最欠练的那个（focus = 1,5,9,8,17）
r       = 末期保留比例（原 `--goal-bias-eta-end`，默认 0.2）
```

### 2.2 端点行为（设计上的"为什么")

| 机制 | `N → 0`（没练过）| `N = M` | `N ≫ M`（练够）|
|---|---|---|---|
| `f_i` | 1（最冷门拿满奖）| 0.368 | → 0 |
| `η_j` | `η_table`（满偏置）| `r + 0.368(1−r)` ≈ 0.494（r=0.2）| → `r` |
| `p_eff` | `p_high`（全速探索）| `p_low + 0.368(p_high−p_low)` | → `p_low` |
| `β` | `β0`（满剂量）| `β_end + 0.368(β0−β_end)` | → `β_end` |

⇒ 每条曲线**连续、单调、端点明确**，不需要 `t_open`、`anchor`、`K`、"安全阀"这些补丁。

### 2.3 与旧设计相比删掉了什么

| 旧东西 | 处置 | 理由 |
|---|---|---|
| `K₁ / K₂`（硬门控）| **删** | `M` 已充当软阈值；硬门控还引入 `t_open` 与 `anchor` 两个补丁 |
| `t_open1 / t_open2` | **删** | 不再需要"起点"这个概念 |
| `anchor`（放行瞬间冻结 Σw 比值）| **删** | 它只是为了掩盖 `Σw` 随 N 漂移；改用显式 `p_high` 后不需要 |
| `s_i = clamp(N_i/K)` | **删** | 中间变量冗余；日志直接打 `N_i/M` |
| `--goal-bias-c0 / c-grow`（几何增长）| **删（count 模式下）** | 被 `Mp` 取代 |
| `--goal-bias-gate-*`、`--explore-beta-gate-*` | **删（count 模式下）** | 同上 |
| `--goal-bias-anneal-shape / -M2` | **删（count 模式下）** | `Mη` 取代（且不再绑 T）|

### 2.4 唯一保留的口径选择：`N_i` 里要不要算"试过但没成"

```
新参数 `--anneal-progress {hits, hits_or_draws}`（默认 **hits_or_draws**）

hits           : N_i = 真正执行次数（严格）
hits_or_draws  : N_i = max(执行次数, rounds_drawn_i × p̄)
                 其中 rounds_drawn_i = 类 i 作为**目标**被抽中的累计局数（`goal_bias_n_draw`）
                      p̄ = 该类历史上"抽中后真的做到"的比例（平滑，缺省 1）
```

**为什么默认 `hits_or_draws`**：结构上不可达的类（早期 SNIPER：QUICK 塔 ∧ 200 币的交集长期为 0）在 `hits` 口径下 `N_i ≡ 0` ⇒ `exp(0)=1` ⇒ **偏置/奖励永远满剂量** ⇒ run 无法收尾。`hits_or_draws` 让"抽了很多次但一次没成功"也算练过（退火能完成），同时**不掩盖失败**（`N_i` 与命中率仍然分开记录）。

---

## 3. 逐机制的替换（"现在 → 改成"）

```
① p_eff
   现在：C(t)=C0·anchor·grow^u, u=(t−t_open1)/(T−1−t_open1);  p_eff = Σw/(Σw+C(t))
   改成：p_eff = p_low + (p_high − p_low)·exp(−(N_pool/Mp)²)
        `--anneal-p-high`（默认 0.5）、`--anneal-p-low`（默认 0.05）、`--anneal-Mp`（默认 150）
   说明：p_high 显式给定 ⇒ 不再由 Σw 反算（Σw 随 N 漂是现状必须引入 anchor 的根因）
        `w_j = 1/(N_j+ε₁)` 仍用于"抽谁"（不变）

② η（按目标类各自退火）
   现在：η = η_table·[(1−r)(1−u)+r]（所有目标共用一条 t 曲线）
   改成：η_j = η_table·[ r + (1−r)·exp(−(N_j/Mη)²) ]
        `--anneal-Meta`（默认 150）
   说明：SNIPER 练得慢 ⇒ 偏置保持久；QUICK/MORTAR 早练够 ⇒ 先撤自己的偏置
        （不再需要用一个全局 K 折中，这是 v1 文档里就指出过的收益）

③ β
   现在：β = β0·(1−u₂)+β_end·u₂
   改成：β = β_end + (β0−β_end)·exp(−(N_focus/Mβ)²)
        `--anneal-Mbeta`（默认 300）

④ 门控 K₁/K₂ ⇒ **删除**（由 ①②③ 的 M 取代）
   注意：jsonl 里 `goal_bias_gate_*` 等键在 count 模式下应写 `null`/不写，避免误读

⑤ 保持不变（本来就跟 N）
   · w_j = 1/(N_j+ε₁)（抽谁）
   · f_i 的三种形状 `inv/share/gauss(M1)` 与 `--explore-r-aux {centered,one_sided,raw}`
   · **闭环 β（mode 2）**：跟实测剂量而非 t，与本节正交，保留
   · 两个 ε 分家（ε₁=50 给 w、ε₂=0.2 给 f）
```

---

## 4. 与 `T` 解耦 —— 一条**可测的验收标准**

```
· `T` **只决定何时停**，不进入任何退火公式
· 强判据：**同 seed 下，T=40 与 T=200 的前 40 iter 应逐位相同**
  （前 40 iter 里所有 N_i 的演化只取决于策略与 seed，与 T 无关）
⇒ 验收实验：
   A: `--iters 40  --anneal-mode count`
   B: `--iters 200 --anneal-mode count`
   比较前 40 iter 的：buffer 行数与列、`goal_bias_p_eff`、`goal_bias_eta_*`、`explore_beta`
   ⇒ **全部逐位相同** = 解耦成功
   ⇒ 反向验证：`--anneal-mode time` 下必然不同
```

---

## 5. 兼容性、参数与续训

```
`--anneal-mode {time, count}`   （默认 **time** = 现状 ⇒ **逐位不变**；count 为本文档的新模式）

count 模式参数：
  --anneal-progress {hits,hits_or_draws}   默认 hits_or_draws
  --anneal-Mp       默认 150      # p_eff 的软阈值（次数）
  --anneal-Meta     默认 150      # η 的
  --anneal-Mbeta    默认 300      # β 的
  --anneal-p-high   默认 0.5
  --anneal-p-low    默认 0.05
（`--explore-f-M1` 已有，默认口径不变）
```

**续训**：`N_i`、`n_draw` 已在 `explore_state` ⇒ **count 模式进度天然可恢复**，不需要 `anchor`。
旧 ckpt 的 `gb_gate_anchor` / `gb_avail_rate` 字段**保留读兼容**（count 模式忽略）。

**与 `--resume` 的关系**：count 模式比 time 模式更安全（没有 `t_open`/`anchor` 这类"时刻相关"的冻结量）。

---

## 6. 预期收益与风险（诚实版）

### 收益
1. **消除"iter 多 ⇒ 退火慢"**：E25f / E28c 那类混淆从根上消失，长跑终于有意义。
2. **每个类自己的进度**：冷门类自动获得更久偏置/奖励；无需全局 `K` 折中。
3. **自动课程**：`N_pool` 由最慢的类决定 ⇒ 没练够 ⇒ `p_eff` 保持高 ⇒ 更多偏置局 ⇒ 更多样本（自平衡）。
4. **实现更简单**：删掉 `t_open` / `anchor` / `K` / 安全阀 / `s_i` ⇒ 少 5 类状态、少 4 组参数。
5. **续训更稳**：进度只依赖 N。

### 风险
1. **`hits_or_draws` 可能过早退火**（"试了很多次没成"也算练够）⇒ 需同时监控 `hit/draw` 转化率。
2. **反馈环可能失控**：若某类永远练不够（`hits` 口径）⇒ `p_eff` 永远高 ⇒ 其它类样本被挤。监控 `none 局占比`。
3. **与历史臂不可横比**：count 模式必须新起基线。
4. **单调性**：`N_i` 只增不减 ⇒ 一旦退火就**不会回头**（这是有意的：练够过一次就够）。

---

## 7. 落地步骤（给实现者；本文档不实现）

```
① 新增 `--anneal-mode count` + 6 个参数 + 三个纯函数：
     anneal_decay(n, m)  = exp(−(n/m)²)
     annex_p(pool_min_n, Mp, p_high, p_low)
     anneal_eta(n_j, Mη, r) / anneal_beta(focus_min_n, Mβ, β0, β_end)
   数据来源：`ExploreCounter.counts`（N_i）、`GoalBiasController.n_hit` / `n_draw`
② 自检（必须全过）
   a. `--anneal-mode time` ⇒ buffer 11 列 / policy_state 28 张量 / jsonl 训练字段 **逐位不变**
   b. §4 验收：T=40 vs T=200 前 40 iter **逐位相同**（反向：time 模式必须不同）
   c. 单测：`N=0 ⇒ p=p_high / η=η_table / β=β0`；`N=M ⇒ 0.368`；`N=5M ⇒ ≈0`；单调
   d. 续训：iter0020 → iter0040（count 模式）⇒ `p_eff`/`η`/`β` 逐位相同
③ 1-iter 冒烟：核对 `p_eff(0)=p_high`、`η(0)=η_table`、`β(0)=β0`
④ 起 **E30**（count 模式 + 100 iter）
   建议起点：`Mp=Meta=150`、`Mβ=300`、`p_high=0.5`、`p_low=0.05`、`hits_or_draws`、
             γ0.995、3 类池 5/9/8、`raw` 奖励 + 闭环钳位 64、无 ban
   判据：**none 组 `upg_l2` 率**（锚 E25e = 1.21%）、末段（`p_eff<0.1`）窗口、`coins_p90`、`2:23`/`3:32`
```

---

## 附：最终"谁依赖什么"

| 量 | 依赖 `N` | 依赖 `t` | 依赖 `T` |
|---|---|---|---|
| `w_j`（抽谁）| ✅ 每类独立 | ❌ | ❌ |
| `p_eff` | ✅（`N_pool`）| ❌ | ❌ |
| `η_j` | ✅（`N_j`）| ❌ | ❌ |
| `β` | ✅（`N_focus`）| ❌ | ❌ |
| `f_i`（奖励形状）| ✅ 每类独立 | ❌ | ❌ |
| 闭环 β | ✅（经剂量）| ⚠️ 仅时序对齐 | ❌ |
| **何时停** | — | — | ✅ **唯一保留的 T 作用** |
