# 计划：把目标条件探索 + 低频奖励的退火改成 **`N_i` 度量**（每类独立 · none 作为固定权选项 · 纯高斯）

> 状态：**设计方案（未实现）**　版本：**v3**（2026-11-27，按用户"每类独立 + none 固定权归一化"的意见重写）
> 前置：`docs/goal_bias_annealing_20261123.md` §15（现状公式）
> 实现位置：`code/my_ai/az_intent/ppo_v3_train.py`
> `explore_f` L884 · `explore_beta_at` L924 · `explore_beta_at_gated` L958 · `goal_bias_c_at` L1799 ·
> `goal_bias_eta_scale` L1812 · `goal_bias_eta_scale_gated` L1824 · `goal_bias_p_eff` L1897 ·
> `GoalBiasController._w_counts` L2175 · `_gate_min` L2184

---

## 1. 问题：三处"名义上每类、实际是全局"

### 1.1 现状（逐条，含行号）

| 机制 | 实际实现 | 每类独立？ |
|---|---|---|
| **`p_eff`** | 每 iter **一个标量**（这局要不要设目标）| ❌ 全局 |
| **抽哪个目标** | `goal = pool[rng.integers(len(pool))]` ⇒ **均匀**（L1897 附近，注释写着"均匀抽一个目标"）| ❌ 均匀 |
| **`η` 退火** | `eta_scale = goal_bias_eta_scale(t, T, r)` ⇒ **一个全局乘子**，所有目标共用 | ❌ 全局 |
| `w_j = 1/(N_j+ε₁)` | **只进 `Σw`，而 `Σw` 只影响 `p_eff`** | ⚠️ 等于没用上 |
| 奖励 `f_i` | 每类各自（`inv`/`share`/`gauss M1`）| ✅ |
| `β` | 一个标量，随 `t/T` 衰减 | ❌ 全局 |

⇒ **"冷门类 η/p 保持大、热门类减小"这个原始意图没有实现**：抽签是均匀的、η 的退火是全局的。

### 1.2 第二个问题：退火速度绑 `T`

`u = (t−t_open)/(T−1−t_open)` ⇒ 跑得越久退火越慢：

| 臂 | T | 窗口 | 后果 |
|---|---|---|---|
| E14/E15 | 40 | 28 | `p_eff` 在 iter 17 降到 0.15 |
| **E25f** | **120** | **108（3.9×）** | 拐杖几乎不撤 ⇒ none 组 **1/2369 = 0.042%**（E25e 是 **11/910 = 1.21%**）|
| **E28c** | **100** | **84** | iter41 仍 `p_eff=0.284` ⇒ 测不到"发起"（none 0/769）|
| **E29** | 40 | t_open≈32 ⇒ 窗口 **7** | 低 p 窗口只剩 ~5 iter（~80 局 none）⇒ **证据不足** |

⇒ 三次因为"窗口由 T 决定"而无法判读。**必须把退火从 T 里解耦。**

---

## 2. 设计（v3）：一个 categorical 分布 + 两个家族各自的 M

### 2.1 目标探索：**每类一个权重，none 是固定权选项**

```
w_i    = exp( −(N_i / Mp)² )            # 池内每个类各自（冷门 ⇒ w≈1；练够 ⇒ w→0）
w_none = **c**（`--anneal-none-weight`，固定常数，不随 N/t 变）

P(i)    = w_i / (c + Σ_{j∈pool} w_j)                 # 该类被选为本局目标
P(none) = c   / (c + Σ_{j∈pool} w_j)                 # 本局不设目标

抽签：按 P 抽 {pool 各类} ∪ {none}       # 一局仍只有一个目标（无冲突）
```

**为什么 none 用固定权、合起来归一化（用户 2026-11-27 的设计）**：

```
· **退火自动长出来**：所有类的 N_i 变大 ⇒ w_i→0 ⇒ P(none)→1
  ⇒ 无需 p_eff 曲线、无需 K₁/t_open/anchor
· **自适应强度**：只有部分类冷门时（热门 w→0、冷门 w≈1）⇒ P(none) 自动**变小** ⇒ 更多偏置局
  ⇒ 这恰好实现"把探索预算集中给最欠练的类"
· `c` 有直接解释：初始 `P(none) = c/(c+|pool|)` ⇒ 想要初始探索率 `p_high`，取
  **`c = |pool| · (1/p_high − 1)`**（pool=3、p_high=0.5 ⇒ c=3）
```

⇒ **`w_j = 1/(N_j+ε₁)` 可以删除**：它的职能（"冷门更该被抽"）已由 `w_i = exp(−(N_i/Mp)²)` 直接承担。

### 2.2 偏置幅度：**每类各自的 η**

```
η_i = η_table_i · [ r + (1−r)·exp(−(N_i / Mη)²) ]
  · N_i = 0   ⇒ η_i = η_table_i（该类满偏置）
  · N_i = Mη  ⇒ η_i = η_table_i·(r + 0.368(1−r))
  · N_i ≫ Mη  ⇒ η_i → r·η_table_i
⇒ **SNIPER（练得慢）保持偏置，QUICK/MORTAR（早练够）先撤自己的偏置**
```

`r` = `--anneal-residual`（原 `--goal-bias-eta-end`，默认 0.2）。**count 模式建议取 0**（连续衰减下不需要残留底，且部署时不留人工推力）。

### 2.3 奖励：`f_i` 承担全部衰减，`β` 取常数

```
f_i = exp( −(N_i / M1)² )                # 每类各自的奖励形状（已有 `--explore-f gauss`）
r_aux(i) = β · f_i   （`--explore-r-aux raw`，推荐）  或  β·(f_i − mean f)（centered）
β   = **常数**（`--explore-beta`，默认 1.5；可选 `--explore-beta-loop 2` 只按实测剂量微调幅度）
```

**`β` 不配 M 的理由**：若 β 也带高斯衰减，实际奖励 = `β(N_focus)×f(N_i)` ⇒ **两条衰减曲线相乘**（衰减算两遍），且 `M1` 与 `Mβ` **不可辨识**（只有乘积进入梯度）。⇒ 衰减只放 `f_i`，β 只做幅度。

### 2.4 **两个家族、三个 M（不可合并）**

| 家族 | 参数 | 作用 | 单位 | 默认 |
|---|---|---|---|---|
| **目标探索** | `--anneal-Mp` | `w_i`（被抽为目标）| 次数 | 150 |
| | `--anneal-Mη` | `η_i`（偏置幅度）| 次数 | 150 |
| | `--anneal-none-weight` | `c`（none 固定权）| 无量纲 | 3.0（⇒ p_high≈0.5，pool=3）|
| **奖励** | `--explore-f-M1` | `f_i`（奖励形状 + 唯一衰减）| 次数 | 已有 |
| | `--explore-beta` | `β`（幅度，**常数**）| 无量纲 | 1.5 |

**为什么必须分开**：
1. 语义不同：`Mp/Mη` 管"**要不要强制它做**"，`M1` 管"**要不要额外奖它**"；
2. **这是"阶段 2"的实现方式**：`N_pool` 先到 `Mp/Mη` ⇒ 偏置先撤；`N_focus` 后到 `M1` ⇒ 奖励后撤 ⇒ 中间那段"只有奖励在推"。
   若共用一个 M，阶段 2 从定义上不存在（E28b 的 `K₁=K₂=150` 就是这个错）；
3. 耦合会毁掉实验：共用 M ⇒ "奖励退快点"必然同时"偏置退快点" ⇒ 无法归因。

### 2.5 删掉的东西（相比 v2 又简化一轮）

| 旧物 | 处置 | 理由 |
|---|---|---|
| `p_eff` 曲线（`C0/anchor/grow/t_open`）| **删** | 由 `P(none)=c/(c+Σw)` 自动给出 |
| `w_j = 1/(N_j+ε₁)` | **删** | 被 `w_i = exp(−(N_i/Mp)²)` 取代 |
| `K₁ / K₂`、`t_open1/2`、`anchor`、`--goal-bias-gate-*` | **删** | 无"起点"概念 |
| `--explore-beta-end`、`Mβ`、`K₂` | **删** | β 取常数 |
| `p_high / p_low` 两个参数 | **删** | 合并成 `c`（一个数决定初始探索率）|
| `s_i` | 从不引入 | 日志直接打 `N_i/M` |

### 2.6 唯一保留的口径选择：`N_i` 要不要算"试过但没成"

```
`--anneal-progress {hits, hits_or_draws}`（默认 **hits_or_draws**）

hits          : N_i = 真正执行次数
hits_or_draws : N_i = max(执行次数, rounds_drawn_i × p̄)
                rounds_drawn_i = 类 i 被抽为目标的累计局数（`goal_bias_n_draw`）
                p̄ = 该类"抽中后做到"的历史比例（平滑；缺省 1）
```

**为什么默认 `hits_or_draws`**：结构上不可达的类（早期 SNIPER：QUICK 塔 ∧ 200 币交集为 0）在 `hits` 下 `N_i≡0` ⇒ `w_i≡1` ⇒ **永不退火** ⇒ run 无法收尾。`hits_or_draws` 保留"试了就算"的语义，同时失败仍体现在命中率读数列里。

---

## 3. 端点行为（一眼可核）

| 机制 | `N=0` | `N=M` | `N≫M` |
|---|---|---|---|
| `w_i`（抽中权重）| 1 | 0.368 | → 0 |
| `P(none)`（pool=3，c=3）| 0.50 | （Σw=1.10 ⇒ 0.732）| → 1.0 |
| `η_i`（r=0.2）| `η_table_i` | 0.494·`η_table_i` | → 0.2·`η_table_i`（r=0 时 → 0）|
| `f_i` | 1 | 0.368 | → 0 |
| `β` | 常数 | 常数 | 常数 |

---

## 4. 与 `T` 解耦 —— 可测验收

```
`T` 只决定何时停，不进入任何公式
⇒ 强判据：**同 seed 下 T=40 与 T=200 的前 40 iter 应逐位相同**
验收：
  A: `--iters 40  --anneal-mode count`
  B: `--iters 200 --anneal-mode count`
  比较前 40 iter：buffer 行/列、`goal_bias_pick_*`（每类被抽次数）、`goal_bias_eta_*`、`explore_beta`
⇒ 全同 = 解耦成功；`--anneal-mode time` 下**必然不同**（反向验证）
```

---

## 5. 参数与兼容

```
`--anneal-mode {time, count}`       默认 **time** ⇒ 逐位不变
count 模式参数：
  --anneal-Mp            默认 150     # 每类"被抽为目标"的软阈值（次数）
  --anneal-Mη            默认 150     # 每类偏置的软阈值（次数）
  --anneal-none-weight   默认 3.0     # none 的固定权 c
  --anneal-residual      默认 0.0     # η 末期残留比例 r（count 模式建议 0；time 模式沿用 --goal-bias-eta-end=0.2）
  --anneal-progress      默认 hits_or_draws
  （奖励侧沿用 `--explore-f gauss` + `--explore-f-M1` + `--explore-beta` 常数）
```

**续训**：`N_i`、`n_draw` 已在 `explore_state` ⇒ count 模式进度天然可恢复（**不需要 anchor / t_open 这类冻结量**）。
旧 ckpt 的 `gb_gate_anchor` / `gb_avail_rate` **保留读兼容**，count 模式忽略。

---

## 6. 风险（诚实版）

1. **`hits_or_draws` 可能过早退火**（"试了很多次没成"也算练够）⇒ 同时监控 `hit/draw` 转化率。
2. **`c` 不好定**：它同时决定"初始探索率"和"退火终点的快慢"。建议 `c=|pool|(1/p_high−1)` 反推；若观察到 `P(none)` 长期偏低（探索过度）⇒ 加大 `c`。
3. **单调性**：`N_i` 只增 ⇒ 一旦退火就不回头（有意）。若某类后期变冷门，不会"重新给奖"。
4. **不可与历史臂横比**：count 模式必须新起基线。

---

## 7. 落地步骤（给实现者；本文档不实现）

```
① `--anneal-mode count` + 5 个参数；新增纯函数
     w_soft(n, m) = exp(−(n/m)²)
     pick_probs(N_list, Mp, c)  ->  [P(class_i)], P(none)
     eta_scale(n_i, Mη, r)      =  r + (1−r)·exp(−(n_i/Mη)²)
   （β 为常数，无需退火函数；`f_i` 已有 `explore_f(..., name="gauss")`）
② 改 `draw()`：从"全局 p_eff + 均匀抽"改为"**按 pick_probs 抽**（含 none）"，并把每类被抽次数记进
   `goal_bias_n_draw`（已有）+ 新增 `goal_bias_pick_prob` 诊断键（每类的 P(i) 与 P(none)）
③ 改偏置施加：`tab[i] = row_j * η_scale(N_j, Mη, r)`（**按目标类取各自的 η**，不是全局乘子）
④ 自检（必须全过）
   a. `--anneal-mode time` ⇒ buffer 11 列 / policy_state 28 张量 / jsonl 训练字段 **逐位不变**
   b. §4 验收：T=40 vs T=200 前 40 iter 逐位相同（反向：time 模式不同）
   c. 单测：`Σ P(class)+P(none)=1`；`N=0` 时 `P(none)=c/(c+|pool|)`；两端点 `w`/`η`/`f` 的数值；
      `N` 单调 ⇒ `P(class_i)` 单调不增
   d. 蒙特卡洛：1e5 次抽签频率 vs 解析概率（±0.5%）
   e. 续训：iter0020 → iter0040（count 模式）逐位相同
⑤ 冒烟 1 iter ⇒ 起 **E30**（count 模式 + 100 iter）
   起始参数：`Mp=Mη=150`、`c=3`（p_high≈0.5）、`r=0`、`M1=300`、`β=1.5` 常数、
            γ0.995、pool 5/9/8、`raw` 奖励、无 ban
   判据：**none 组 `upg_l2` 率**（锚 E25e = 1.21%）+ 末段（`P(none)>0.9`）窗口 + `coins_p90` + `2:23`/`3:32`
```

---

## 附：最终"谁依赖什么"

| 量 | 依赖 `N_i`（每类）| 依赖 `t` | 依赖 `T` |
|---|---|---|---|
| `P(class i)` | ✅（`N_i`）| ❌ | ❌ |
| `P(none)` | ✅（Σw）| ❌ | ❌ |
| `η_i` | ✅（`N_i`）| ❌ | ❌ |
| `f_i` | ✅（`N_i`）| ❌ | ❌ |
| `β` | ❌（常数）| ❌ | ❌ |
| **何时停** | — | — | ✅ **唯一保留的 T 作用** |
