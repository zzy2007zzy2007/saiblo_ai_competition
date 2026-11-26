# A1 的两个退火：**p 用计数采样（+ C 增长）、η 用时间排程**

> 2026-11-24（**2026-11-25 追加 §11：覆盖驱动门控 `--goal-bias-min-count`；
> §12：`N_j` 语义修正 —— draw → **hit（执行次数）**，§11 的 draw 口径作废**）。
> 上游：`docs/plan_goal_conditioned_exploration_20261123.md` **§8.6②**（设计 + 为什么 η 不能用计数衰减）、
> `docs/e11_goal_bias_20261123.md`（E11 实测）、`docs/logit_bonus_exploration_result_20261122.md` §4.4（`inv_cum` 的 22× 塌）。
> 本文 = **实现 + 四条自检 + 用 E11 真实计数模拟出来的曲线**。
>
> **纪律**：默认全关（`--goal-bias-c0 0` 且 `--goal-bias-eta-end 1.0` 且 `--goal-bias-min-count 0`）
> ⇒ **逐位不变**（§3.1 / §11.5 是实测，不是承诺）。
> **本会话没有起任何训练**：所有证据来自 (a) CPU 上的 `--collect-only` 冒烟（只采集、不 update）、
> (b) 2 局 CPU 回放、(c) 纯算术 + 对**正在跑的 E14** 的 jsonl 重放。GPU 上没跑过任何东西。

---

## §0 一页纸结论

```
① 实现了 4 个参数（任务书写"三个新参数"= p 那一组，η 的 --goal-bias-eta-end 是第 4 个）：
     --goal-bias-c0           0.0   （>0 启用 p 退火；启用后 --goal-bias-p 被忽略）
     --goal-bias-c-grow       8.0   （C 从 C0 涨到 8·C0）
     --goal-bias-eta-end      1.0   （1.0 = 不退火；0.2 ⇒ 末期留 20%）
     --goal-bias-avail-weight 0.0   （γ；>0 时 w_j ← w_j·可用率^γ）
   权重里的 ε **复用 `--explore-eps`**（默认 0.2），没有新参数。
② 默认关逐位不变：HEAD 的代码 vs 新代码、同 seed 同参数、CPU `--collect-only` 采 1 iter/2 局
   ⇒ buffer **11/11 列**、`policy_state` **28/28 张量**、train.jsonl **91 个数值字段**全部逐位相同。
③ ⚠️ **最重要的发现（会影响 E13 怎么起）**：把 ε 留在默认 **0.2** 时，`w_j = 1/(N_j+0.2)` 的计数项
   **掉得极快**（32 局/iter、3~4 个目标的池子，第 1 个 iter 就把 Σw 从 15 砸到 0.6）
   ⇒ p_eff 从 0.500 掉到 **0.036（第 2 个 iter）**、40 iter 全程只有 **~29 局**带目标（E11 是 650）。
   **ε 就是"计数多快开始起作用"的时间常数**：`--explore-eps 50` ⇒ p: 0.500→0.047、全程 **~232 局**。
   ⇒ E13 建议 `--explore-eps 50 --goal-bias-c0 0.06`（见 §5）。
④ 用 **E11 的真实计数**模拟（`c0=0.06 grow=8 ε=50 eta_end=0.2`）：
     t=0/10/20/30/39 ⇒ p_eff = 0.500 / 0.220 / 0.099 / 0.046 / 0.023
                       η_eff/η_table = 1.000 / 0.795 / 0.590 / 0.385 / 0.200      （两者都在降 ✓）
⑤ 顺带修了 `cmp-run` 的两个 bug —— 不修的话"逐位不变"是**空话**：
   * 它只找 ckpt 里的 `policy`/`state_dict`，而本仓库的键叫 **`policy_state`**
     ⇒ 旧版"18 个张量逐位相同"其实**一个张量都没比**（18 是 ckpt 顶层键数）。E11 文档 §1 那一行是空转的。
   * `float('nan') != float('nan')` ⇒ `collect-only`/`critic=none` 的 NaN 字段被误报成"不同"。
```

---

## §1 设计

### 1.1 p 的退火（用户原设计 + 一处修正）

目标采样权重用**计数**，另加一个"**不设目标**"的选项，其权重**随时间增长**：

```
每个目标 j ∈ pool（池子里 `CTRL` 也算一员）：
    N_j(t)   = 迭代到第 t 个 iter **开始**时，累计"抽到 j"的局数
    w_j(t)   = f(N_j) · (可用率_j)^γ = 1/(N_j + ε) · (可用率_j)^γ        γ = --goal-bias-avail-weight
    C(t)     = C0 · grow^(t/(T−1))                                       C0 = --goal-bias-c0
    p_eff(t) = Σ_j w_j(t) / ( Σ_j w_j(t) + C(t) )
抽签：每局 rng(seed, game_id) 先抽 u~U(0,1)，u < p_eff(t) 才从 pool 里**均匀**抽一个目标 j
```

三条性质（都来自算术，不依赖训练）：

| 性质 | 说明 |
|---|---|
| `p_eff(0)` 只由 `C0/ε` 决定 | `N_j(0)=0` ⇒ `Σw(0)=n_pool/ε` ⇒ `p_eff(0) = (n_pool/ε)/(n_pool/ε + C0)`。**想要 p(0)=p₀ ⇒ `C0 = (n_pool/ε)·(1/p₀ − 1)`**（如 n=3、ε=50、p₀=0.5 ⇒ C0=0.06）|
| 计数涨 ⇒ p 落 | `N_j` 涨 ⇒ `Σw` 落 ⇒ p 落。**不需要排程**（这正是用户设计里最漂亮的一点）|
| C 涨 ⇒ p 落 | 即使某目标的 `N_j` 永远小（结构性不可用，如 SNIPER），C 也把 p 按时挤到 0 |
| `γ>0` ⇒ 把"抽了也没用"的目标降权 | 可用率 = `抽到 j 且 j 可用的次数 / 抽到 j 的决策数`，取**上一 iter** 的实测值 |

**为什么需要 C(t) 这条"保险丝"**（计划 §8.6 的失效情形）：SNIPER 的可用率是 0.136%
（`n_avail(8)=245 / n_avail(5)=180,606`，E11 §7④）⇒ 抽到它也没法升 ⇒ 它的 `N_j` 涨得一样快
（抽签与可用性无关），但**"有效样本"永远不涨**。只靠计数的 p 衰减在那种目标上等于"白抽"。
C 与可用率降权是两种独立修法，**可以同时开**，本实现两个都做了、默认都关。

**与 `--goal-bias-p` 的关系**：`c0 > 0` ⇒ **`--goal-bias-p` 被忽略**（启动 banner 会明说，
`summary.json` 里 `goal_bias_anneal.p_arg_ignored = true`）；`c0 == 0` ⇒ 完全退回固定 p
（逐位不变，§3.1 实测）。

### 1.2 η 的退火（**时间排程，不是计数**）

```
η_eff(t) = η_table · [ (1 − r)·(1 − t/(T−1)) + r ]        r = --goal-bias-eta-end
```

| 端点 | 值 |
|---|---|
| `t = 0` | 乘子 `(1−r)·1 + r = 1` ⇒ **η_eff = η_table**（第一 iter 与 E11 完全同幅）|
| `t = T−1` | 乘子 `r` ⇒ 末期保留 `100r`%（`r=0.2` ⇒ 20%）|
| `r = 1.0`（默认） | 乘子**恰 1.0**，代码里**根本不做乘法** ⇒ `η_eff ≡ η_table`（逐位不变）|
| `T ≤ 1` | 进度取 0 ⇒ 乘子 1.0（单 iter 谈不上退火）|

⚠️ **明令禁止**：**不要**用 `f(N_j)` 去缩放 η。那就是 `inv_cum` 的口径，实测
**1 个 iter 塌 22×** 且随后反向（`docs/logit_bonus_exploration_result_20261122.md` §4.4 / 计划 §8.6）。
η 是"**剂量**"（我们要求的偏置有多强），它该随**时间**收，而不是随"探索得多不多"收 ——
否则第一个 iter 一探索就把剂量掐死，等于没做实验。

### 1.3 参数表

| 参数 | 默认 | 语义 | 关掉时 |
|---|---|---|---|
| `--goal-bias-c0` | 0.0 | "不设目标"选项的初始权重 C0；>0 ⇒ 启用 p 退火 | `--goal-bias-p` 照旧生效 |
| `--goal-bias-c-grow` | 8.0 | C 从 C0 涨到 `grow·C0`（指数 `t/(T−1)`；必须 ≥1）| 不参与 |
| `--goal-bias-eta-end` | 1.0 | 末 iter 保留比例 r（`(0,1]`）| `η_eff ≡ η_table`（不乘）|
| `--goal-bias-avail-weight` | 0.0 | γ：`w_j ← w_j·(可用率_j)^γ`，`(0,1,2…)` | 不乘 |
| `--explore-eps`（复用）| 0.2 | `w_j` 里的 ε：`1/(N_j+ε)` | 恒定 |

### 1.4 与 E11 的关系

E11 = 本实现的**退化情形**（`c0=0`、`eta_end=1.0`、`p=0.5` 固定）⇒ 表逐位相同（§3.1 的 head-vs-new）。
所以 `E13 = E11 + 退火` 是**单一变量**的对照。

---

## §2 实现位置

文件：`code/my_ai/az_intent/ppo_v3_train.py`

| 内容 | 位置（行号随提交 `b20aad8`）|
|---|---|
| 5 个常量（`GOAL_BIAS_EPS_DEFAULT` … `GOAL_BIAS_AVAIL_WEIGHT_DEFAULT`）| `L1264-1280`（`goal_key_logits` 之后）|
| **纯函数** `goal_bias_progress(1282) / goal_bias_c_at(1293) / goal_bias_eta_scale(1306) / goal_bias_weights(1318) / goal_bias_p_from_weights(1337) / goal_bias_p_eff(1349)` | `L1282-1360`（**训练、单测、模拟三处共用同一份算术**）|
| 退火状态（`c0/c_grow/eta_end/avail_weight/eps`、`anneal/eta_anneal`、`n_draw`、`avail_rate`、`last_p_info/last_eta_scale/last_c`）| `GoalBiasController.__init__`（`L1386-1440`，`--goal-bias-ctrl-eta` 之后）|
| 现算 `p_eff(t)` + 表行乘 `η_scale` + 累计 `N_j` + 签名加 η 比值 | `GoalBiasController.draw()`（`L1492-1543`）|
| 逐 iter 读数：`C(t)/Σw/w_j/N_j/可用率(drawn,hit,rate)/η 比值/η_eff/none%` | `GoalBiasController.iter_record()`（`L1585-1690`）|
| `summary.json` 的 `goal_bias_anneal{...公式...}` | `GoalBiasController.summary()`（`L1546-1583`）|
| 逐局 CSV 的 `eta`/`lg_*` 写**实际用上的 η_eff** | `append_goal_bias_games_csv()`（`L1745-1760`）|
| 4 个 CLI 参数 | `main()` 的 `L2097-2125`（`--goal-bias-ctrl-eta` 之后）|
| 门（`c0>0 或 p>0` 才建控制器）+ 启动 banner 两段公式 + "`--goal-bias-p` 被忽略" | `main()`（`L2327`：`if _goal_p_anneal or float(args.goal_bias_p) > 0.0:`）|
| 每 iter 一行退火日志 | `main()`（`L2637-2660`，`A1 逐局目标` 之后）|
| 自检 / 模拟脚本 | `code/_goal_anneal_selftest.py`（新，`head-vs-new/defaults/columns/pure/sim`）|
| ② 用的 on-policy 自检 | `code/my_ai/az_intent/selftest_logit_bonus.py`（加 `--c0/--c-grow/--eta-end/--avail-weight/--iters-anneal/--iter-t`；并修了 `cmp-run` 的两个 bug）|

**默认路径为什么是"逐位"而不是"几乎逐位"**：

```
① `c0 == 0 且 p == 0` ⇒ `main()` 那个 if 是 False ⇒ `goal_ctrl = None`（§3.1 用探针真跑证了：构造 0 次）
   ⇒ `logit_bonus=None` 一路传下去 ⇒ rollout/update 里那几处 `if` 一行都不执行；
② `eta_end == 1.0` ⇒ `goal_bias_eta_scale()` 直接 `return 1.0`，`draw()` 里 `if eta_scale == 1.0`
   **不乘**；`iter_record`/`summary` 的退火键**不产生**（`anneal_rec = {}`）⇒ train.jsonl 键集合不变；
③ 采样路径（`ppo_v3_collect.py`）与 update 路径（`ppo_v3.py`）**一个字都没改**（`git diff --stat` 可查）。
```

---

## §3 四条自检（全部实测，命令可复现）

### 3.1 ① 默认关 ⇒ **逐位不变**（三段证据）

**(a) 端到端：HEAD 的代码 vs 新代码，同 seed 同参数，CPU `--collect-only`（不 update、不碰 GPU）**

```bash
# A 侧 = HEAD 的源码（写到临时文件，跑完删掉；不动工作区）
git show HEAD:code/my_ai/az_intent/ppo_v3_train.py > code/my_ai/az_intent/_head_probe_ppo_v3_train.py
$P code/my_ai/az_intent/_head_probe_ppo_v3_train.py --arch small --pos-source s1hp --head-mlp 64 \
  --critic vsep --aux-lambda 0 --iters 1 --games-per-iter 2 --workers 2 --gamma 0.98 --minibatch 4096 \
  --seed 0 --device cpu --buffer-mode copy --collect-only --save-buffer _tmp/anneal_selftest/cmp_head/buf.pt \
  --out-dir _tmp/anneal_selftest/cmp_head                                        # rc=0，1010 决策
# B 侧 = 新代码，**同一条命令，一个 --goal-bias-* 都不传**（= 默认关）
$P code/my_ai/az_intent/ppo_v3_train.py <同上，--out-dir _tmp/anneal_selftest/cmp_new>   # rc=0，1010 决策
$P code/my_ai/az_intent/selftest_logit_bonus.py cmp-run \
  --a _tmp/anneal_selftest/cmp_head --b _tmp/anneal_selftest/cmp_new             # rc=0
```

```
① buffer 11 列逐位比较：  n = 1010 vs 1010；列数 = 11；board_dtype = fp32 vs fp32
   ✓ board ✓ stats ✓ player ✓ seat ✓ macro_id ✓ avail_mask ✓ logp_old ✓ reward ✓ round
   ✓ game_id ✓ q_center                                          ← 11/11 逐位相同
② policy_state 张量 28 个，逐位不同 0 个                          ← 28/28 逐位相同
③ train.jsonl：共比较 91 个训练数值字段值，不同 0 个
结论：✅ 全部逐位相同
```

**(b) "默认关 ⇒ 整块不执行"（真跑 `main()`，`--iters 0` ⇒ 0 局）**

```
①-a 三个新参数的**默认值**（AST 取自真源码）
   ✓ --goal-bias-c0 0.0   ✓ --goal-bias-c-grow 8.0
   ✓ --goal-bias-eta-end 1.0   ✓ --goal-bias-avail-weight 0.0
①-b 默认参数：rc=0，GoalBiasController 构造次数 = **0**（必须 0）
   正对照 `--goal-bias-c0 15`：rc=0，构造次数 = **1**（⇒ 上面的 0 不是探针失灵）
   ⇒ ✅ 默认关 ⇒ 整块不执行（与改动前同一条路）
```

**(c) 即使 `p > 0`（退火仍关），控制器输出与 HEAD **逐位同构**（`head-vs-new`）**

```
p=0.0  目标局  0/32 | p_eff 0.0 vs 0.0 | 表逐位相同 | summary 相同 | pick 新增键 []
p=0.5  目标局 15/32 | p_eff 0.5 vs 0.5 | 表逐位相同 | summary 相同 | pick 新增键 []
p=1.0  目标局 32/32 | p_eff 1.0 vs 1.0 | 表逐位相同 | summary 相同 | pick 新增键 []
⇒ ✅ 默认关时新代码与 HEAD **完全同构**
```

**(d) 顺带发现并修掉的 `cmp-run` bug（否则上面"逐位"是空话）**

| bug | 后果 | 现在 |
|---|---|---|
| 只找 ckpt 的 `policy`/`state_dict`，本仓库键名是 **`policy_state`** | 旧版只比了 ckpt 的**顶层键名**，`policy_state` 是 dict 被跳过 ⇒ **一个权重都没比**（打印出的"18 个"是顶层键数，不是张量数）| 找 `policy_state` 等 4 个候选键；报"张量 N 个"+两侧独有键 |
| `nan != nan` | `collect-only`/`critic=none` 的 18 个 NaN 字段被误报"不同" | 两个 NaN 算相等 |

修完重跑 **E11 时代那对产物**（`_goal_selftest_before/after`，A1 改前/改后）：
`policy_state` **28 张量、不同 0 个**；train.jsonl **99 字段、不同 0 个**。
⇒ A1 的结论仍成立，但之前"18 张量逐位相同"那一行确实是空转，**已修正口径**（`docs/e11_goal_bias_20261123.md` §1
的表格现在应读作"buffer 11 列 ✓ + jsonl 99 字段 ✓ + 权重 28 张量 ✓"）。

### 3.2 ② 开退火时 on-policy 一致：`max|Δlogp| = 0.000e+00`

```bash
$P code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --mode goal \
  --ckpt training_history/_goal_selftest_before/iter0001.pt \
  --p 1.0 --pool 5,9,8 --seat 0 --games 2 \
  --c0 0.01 --eta-end 0.2 --iters-anneal 40 --iter-t 13        # rc=0，974 决策
```

```
[onpolicy] **退火开**：c0=0.01 grow=8 eps=0.2 γ=0 | t=13/39 ⇒ p_eff=0.9987（Σw=15.0000，C=0.02）
           | **η_eff/η_table=0.7333** ⇒ 表里的幅值应当 = 原值 × 0.7333
[onpolicy] 逐局目标={0: 9, 1: 8}
[onpolicy]   game 0: 目标 9:UP_MORTAR η=10.8×0.7333=7.92 ⇒ 实际加上的 logits：
             目标(9)=+5.1775 父类(—)=+0.0000 HOLD(23)=+3.1065 DOWN(16)=-3.6242 闪(17)=-3.6242
[onpolicy]   game 1: 目标 8:UP_SNIPER η=13.2×0.7333=9.68 ⇒ 目标(8)=+5.2967 父类(5)=+5.2967 …
```

| 检验 | 结果 |
|---|---|
| 实测幅值 = η_table 的向量 × 0.7333 | `7.0602×0.7333 = 5.1775` ✓、`7.2227×0.7333 = 5.2967` ✓ |
| (a) `goal_bias_rows` 整块 vs 逐行切片 | **`array_equal = True`** |
| (b) **逐行 batch=1 + 同一份逐局偏置**重算 vs `logp_old` | **`max|Δlogp| = 0.000e+00`**（974 决策；seat0/seat1 各 487 也都是 0）|
| (c) 去掉偏置重算（证明偏置真被用上）| `max|Δ| = 5.978e+00`、mean 5.89e-01、p99 2.38e+00 |
| (d) batch=N（update 的真实形状）| `2.384e-07`（既有卷积 batch 差异，1–2 ulp）|
| 座位掩码 | seat0 `max|bias|=5.297`、seat1 `0.000`（`seat=0` ⇒ 只给该座位）|

### 3.3 ③ 每 iter 打印/记录：p_eff、实际目标分布（含 none）、η_eff/η_table

用 CPU `--collect-only` 真跑 2 iter × 2 局（**不 update**；`T=2` 只为把两端都打到日志里，
真实排程见 §4）：

```bash
$P code/my_ai/az_intent/ppo_v3_train.py --arch small --pos-source s1hp --head-mlp 64 --critic vsep \
  --aux-lambda 0 --iters 2 --games-per-iter 2 --workers 2 --gamma 0.98 --minibatch 4096 --seed 0 \
  --device cpu --buffer-mode copy --collect-only \
  --goal-bias-c0 0.5 --goal-bias-seat 0 --goal-bias-pool 5,9,8 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json --goal-bias-eta-end 0.3 \
  --out-dir _tmp/anneal_selftest/run_iter2c                                 # rc=0
```

```
[train] **A1 ① p 退火（自动，无排程）：`--goal-bias-p 0` 被忽略**；C0=0.5 grow=8 ε=0.2 γ(avail)=0
        | t=0: N_j=0 ⇒ w_j=1/ε=5.000/目标, Σw=15.0000, C=0.5000 ⇒ **p_eff(0)=0.9677**；
        C(末 iter)=C0·grow=4 ⇒ 计数涨 + C 涨 ⇒ **p_eff→0**（不需要排程）
[train] **A1 ② η 退火（时间排程，**不是计数**）：eta_end r=0.3 ⇒ η_eff(t)=η_table·[(1−r)(1−t/(T−1))+r]，T=2**：
        t=0 ⇒ ×1.0000，t=1 ⇒ ×0.3000 | 逐目标 η_table→η_eff(末)：5 10.8→3.24  8 13.2→3.96  9 10.8→3.24
        | ⚠️ **不用 f(N_j) 缩放 η**（那是 inv_cum：1 个 iter 塌 22× 并反向）
[train]   A1 退火 t=0/1 | **p_eff=0.9677**（C(t)=0.5 Σw=15 5:N=0,w=5,avail=1.0000 9:N=0,w=5,avail=0.0188
          8:N=0,w=5,avail=0.0041）| **η_eff/η_table=1.0000**（5:10.8→10.8 8:13.2→13.2 9:10.8→10.8）
          | **实际目标分布** none=0.0% 5=0.0% 9=50.0% 8=50.0% | n_avail(L2)=3
[train]   A1 退火 t=1/1 | **p_eff=0.6250**（C(t)=4 Σw=6.667 5:N=0,w=5,avail=1.0000 9:N=1,w=0.8333,avail=0.0962
          8:N=1,w=0.8333,avail=0.0041）| **η_eff/η_table=0.3000**（5:10.8→3.24 8:13.2→3.96 9:10.8→3.24）
          | **实际目标分布** none=50.0% 5=0.0% 9=50.0% 8=0.0% | n_avail(L2)=0
```

`train.jsonl` 里对应新增的键（**只在 `c0>0` 或 `eta_end≠1` 时出现**，E11 的 jsonl 里 0 个）：

| 键 | t=0 | t=1 |
|---|---|---|
| `goal_bias_p_eff` | 0.967742 | 0.625 |
| `goal_bias_c` | 0.5 | 4.0 |
| `goal_bias_w_sum` / `goal_bias_w` | 15.0 / `{5:5, 9:5, 8:5}` | 6.667 / `{5:5, 9:0.833, 8:0.833}` |
| `goal_bias_n_draw`（**算 p_eff 时用的 N_j**）| `{5:0, 9:0, 8:0}` | `{5:0, 9:1, 8:1}` |
| `goal_bias_avail_rate` / `_drawn` / `_hit` | 1.0 / 0.0188 / 0.0041；drawn 0/266/243，hit 0/5/1 | 0.0962 / 0.0041；drawn 0/239/0，hit 0/23/0 |
| `goal_bias_eta_scale` / `goal_bias_eta_eff` | 1.0 / `{5:10.8, 8:13.2, 9:10.8}` | 0.3 / `{5:3.24, 8:3.96, 9:3.24}` |
| `goal_bias_group_cnt`（含 `none`）+ `goal_bias_none_pct` | `{none:0,5:0,9:1,8:1}` / 0.0% | `{none:1,5:0,9:1,8:0}` / 50.0% |

`goal_bias_games.csv` 的 `eta` 与 `lg_*` 列在开退火时写**实际用上的 η_eff**（自洽；不开退火时一个数都不变）：

```
0,1,1,8,UP_SNIPER,0,0.967742,13.2,1.827567,+7.222719,+7.222719,+4.333632,-5.055903,-5.055903,...
1,10001,1,9,UP_MORTAR,0,0.625000,**3.24**,1.529706,**+2.118054**,+0.000000,+1.270833,-1.482638,-1.482638,...
                                   ↑ η_eff                ↑ = 7.060181 × 0.3
```

### 3.4 ④ 纯函数单测

```bash
$P code/_goal_anneal_selftest.py pure      # rc=0
```

```
④-a `p_eff` 对 N 单调不增（C0=15, grow=8, ε=0.2）：
   N_j=0 ⇒ p=0.500  N=1 ⇒ 0.1429  N=2 ⇒ 0.0833  N=5 ⇒ 0.0370  N=10 ⇒ 0.0192  N=100 ⇒ 0.00199  N=1000 ⇒ 0.000200
   ✓ 11 个点全部单调不增（Δ<0）
④-b `p_eff` 对 t 单调不增（N=30 固定）：t=0/5/10/20/30/39 ⇒ 0.006579/0.005047/0.003871/0.002275/0.001336/0.000827 ✓
④-c `eta_end == 1.0` ⇒ 乘子 ≠1.0 的 t 个数 = **0**（T=40 全 40 个 t）⇒ η_eff ≡ η_table ✓
④-d `r=0.2`：f(0)=1.0、f(39)=0.2、单调不增 ✓；t=0/10/20/30/39 = 1.0000/0.7949/0.5897/0.3846/0.2000
④-e 边界：T=1 ⇒ f(0)=1.0、C(0)=C0；c0=0 ⇒ p_eff=1.0（**此时 main 根本不用它**）
结论：✅ 纯函数全过
```

---

## §4 示例曲线（把 p_eff(t) 与 η_eff(t) 打在表里）

### 4.0 数据来源与口径

* **计数**：`training_history/ppo_v3_e11_goal_bias_p50/train.jsonl` 的 `goal_bias_goal_cnt`（40 iter，每 iter 真抽到的
  5/9/8 局数；合计 **650 局**）。`N_j(t) = Σ_{s<t} cnt_j(s)` — **E11 实测**，不是重采。
* **可用率**：同一文件的 `goal_bias_n_avail[5/9/8] / decisions`（全局口径的近似；代码里的分母是"抽到 j 的局里的
  决策数"，比全局小 ⇒ 实现测出来的率会大一个 `1/(goal 局占比)` 的因子。γ=0 时两者都不参与，本表 γ=0）。
* **模拟脚本**：`code/_goal_anneal_selftest.py sim`（跑的是**训练同一个纯函数** `goal_bias_p_eff`）。
* ⚠️ **口径警告**：E11 的计数是"p 恒 0.5"跑出来的 ⇒ 它是**退火下 p 的上界偏保守的版本**（真实退火时计数更小、
  p 会更高）。§4.2 给了"自洽模拟"（N 由 p 自己产生）作对照。

### 4.1 推荐参数：`c0=0.06  grow=8  ε=50  γ=0  eta_end=0.2`（= §5 的 E13 建议）

```
$P code/_goal_anneal_selftest.py sim --c0 0.06 --grow 8 --eps 50 --eta-end 0.2 --pool 5,9,8
```

| t | Σw | C(t) | **p_eff(t)** | w_5 | w_9 | w_8 | **η_eff/η_table** | η_eff(5/9/8) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.06 | 0.06 | **0.5000** | 0.02 | 0.02 | 0.02 | 1.0000 | 10.80/10.80/13.20 |
| 1 | 0.05456 | 0.06329 | **0.4630** | 0.01818 | 0.01786 | 0.01852 | 0.9795 | 10.58/10.58/12.93 |
| 2 | 0.04896 | 0.06675 | **0.4231** | 0.01667 | 0.01667 | 0.01562 | 0.9590 | 10.36/10.36/12.66 |
| 3 | 0.04462 | 0.07041 | **0.3879** | 0.01515 | 0.01538 | 0.01408 | 0.9385 | 10.14/10.14/12.39 |
| 4 | 0.04142 | 0.07426 | **0.3580** | 0.01389 | 0.01471 | 0.01282 | 0.9179 | 9.91/9.91/12.12 |
| 5 | 0.03867 | 0.07833 | **0.3305** | 0.01250 | 0.01351 | 0.01266 | 0.8974 | 9.69/9.69/11.85 |
| 6 | 0.03664 | 0.08262 | **0.3072** | 0.01163 | 0.01282 | 0.01220 | 0.8769 | 9.47/9.47/11.58 |
| 7 | 0.03427 | 0.08715 | **0.2822** | 0.01031 | 0.01220 | 0.01176 | 0.8564 | 9.25/9.25/11.30 |
| 8 | 0.03213 | 0.09192 | **0.2590** | 0.00990 | 0.01136 | 0.01087 | 0.8359 | 9.03/9.03/11.03 |
| 9 | 0.03032 | 0.09695 | **0.2382** | 0.00980 | 0.01042 | 0.01010 | 0.8154 | 8.81/8.81/10.76 |
| **10** | 0.02888 | 0.1023 | **0.2202** | 0.00917 | 0.01000 | 0.00971 | **0.7949** | 8.58/8.58/10.49 |
| 11 | 0.02712 | 0.1079 | **0.2009** | 0.00885 | 0.00935 | 0.00893 | 0.7744 | 8.36/8.36/10.22 |
| 12 | 0.02595 | 0.1138 | **0.1857** | 0.00840 | 0.00885 | 0.00870 | 0.7538 | 8.14/8.14/9.95 |
| 13 | 0.02488 | 0.1200 | **0.1717** | 0.00800 | 0.00855 | 0.00833 | 0.7333 | 7.92/7.92/9.68 |
| 14 | 0.02389 | 0.1266 | **0.1588** | 0.00769 | 0.00826 | 0.00794 | 0.7128 | 7.70/7.70/9.41 |
| 15 | 0.02296 | 0.1335 | **0.1467** | 0.00714 | 0.00807 | 0.00775 | 0.6923 | 7.48/7.48/9.14 |
| 16 | 0.02222 | 0.1408 | **0.1363** | 0.00690 | 0.00775 | 0.00758 | 0.6718 | 7.26/7.26/8.87 |
| 17 | 0.02142 | 0.1485 | **0.1261** | 0.00649 | 0.00758 | 0.00735 | 0.6513 | 7.03/7.03/8.60 |
| 18 | 0.02064 | 0.1567 | **0.1164** | 0.00625 | 0.00730 | 0.00709 | 0.6308 | 6.81/6.81/8.33 |
| 19 | 0.01978 | 0.1652 | **0.1069** | 0.00602 | 0.00704 | 0.00671 | 0.6103 | 6.59/6.59/8.06 |
| **20** | 0.01917 | 0.1743 | **0.0991** | 0.00588 | 0.00671 | 0.00658 | **0.5897** | 6.37/6.37/7.78 |
| 21 | 0.01848 | 0.1838 | **0.0913** | 0.00578 | 0.00629 | 0.00641 | 0.5692 | 6.15/6.15/7.51 |
| 22 | 0.01794 | 0.1939 | **0.0847** | 0.00562 | 0.00599 | 0.00633 | 0.5487 | 5.93/5.93/7.24 |
| 23 | 0.01732 | 0.2045 | **0.0781** | 0.00544 | 0.00575 | 0.00614 | 0.5282 | 5.70/5.70/6.97 |
| 24 | 0.01679 | 0.2157 | **0.0722** | 0.00532 | 0.00562 | 0.00585 | 0.5077 | 5.48/5.48/6.70 |
| 25 | 0.01628 | 0.2275 | **0.0668** | 0.00518 | 0.00535 | 0.00575 | 0.4872 | 5.26/5.26/6.43 |
| 26 | 0.01561 | 0.2400 | **0.0611** | 0.00493 | 0.00516 | 0.00553 | 0.4667 | 5.04/5.04/6.16 |
| 27 | 0.01528 | 0.2531 | **0.0569** | 0.00483 | 0.00508 | 0.00538 | 0.4462 | 4.82/4.82/5.89 |
| 28 | 0.01503 | 0.2670 | **0.0533** | 0.00476 | 0.00498 | 0.00529 | 0.4256 | 4.60/4.60/5.62 |
| 29 | 0.01469 | 0.2816 | **0.0496** | 0.00463 | 0.00488 | 0.00518 | 0.4051 | 4.38/4.38/5.35 |
| **30** | 0.01431 | 0.2971 | **0.0460** | 0.00457 | 0.00472 | 0.00503 | **0.3846** | 4.15/4.15/5.08 |
| 31 | 0.01394 | 0.3133 | **0.0426** | 0.00453 | 0.00448 | 0.00493 | 0.3641 | 3.93/3.93/4.81 |
| 32 | 0.01364 | 0.3305 | **0.0396** | 0.00448 | 0.00435 | 0.00481 | 0.3436 | 3.71/3.71/4.54 |
| 33 | 0.01324 | 0.3486 | **0.0366** | 0.00435 | 0.00422 | 0.00467 | 0.3231 | 3.49/3.49/4.26 |
| 34 | 0.01288 | 0.3677 | **0.0339** | 0.00426 | 0.00408 | 0.00455 | 0.3026 | 3.27/3.27/3.99 |
| 35 | 0.01256 | 0.3878 | **0.0314** | 0.00412 | 0.00402 | 0.00443 | 0.2821 | 3.05/3.05/3.72 |
| 36 | 0.01221 | 0.4090 | **0.0290** | 0.00398 | 0.00395 | 0.00427 | 0.2615 | 2.82/2.82/3.45 |
| 37 | 0.01192 | 0.4314 | **0.0269** | 0.00388 | 0.00385 | 0.00420 | 0.2410 | 2.60/2.60/3.18 |
| 38 | 0.01173 | 0.4551 | **0.0251** | 0.00385 | 0.00370 | 0.00418 | 0.2205 | 2.38/2.38/2.91 |
| **39** | 0.01151 | 0.4800 | **0.0234** | 0.00377 | 0.00362 | 0.00412 | **0.2000** | 2.16/2.16/2.64 |

读法：**p 单调降（0.500 → 0.023，21×）、η 单调降（1.000 → 0.200，5×）、两者互不干扰**
（p 只看 Σw/C，η 只看 t）。Σw 这 40 iter 只落 5.2×，而 C 涨 8× —— 两者的乘积解释了 p 的 21× 降幅：
**计数项贡献 ~5×、时间项贡献 ~4×**（即 ε=50 时"计数"仍然是主要机制，不是纯排程）。

### 4.2 同一组参数的自洽模拟（N 由 p 自己产生，更接近真跑）

```
t= 0 N_j= 0.00 Σw=0.06000 ⇒ p_eff=0.5000   η/η_table=1.0000
t=10 N_j=39.11 Σw=0.03367 ⇒ p_eff=0.2477   η/η_table=0.7949
t=20 N_j=59.49 Σw=0.02740 ⇒ p_eff=0.1359   η/η_table=0.5897
t=30 N_j=70.85 Σw=0.02482 ⇒ p_eff=0.0771   η/η_table=0.3846
t=39 N_j=76.84 Σw=0.02365 ⇒ p_eff=0.0470   η/η_table=0.2000
自洽总抽到局数 = 232（E11 实测 40 iter 共 650 局 ⇒ 剂量约 E11 的 36%）
```

### 4.3 ε 是"计数多快起作用"的时间常数（⚠️ 本轮的**关键结论**）

`--explore-eps` 留在默认 **0.2**、`c0=15`（⇒ 同一个 `p_eff(0)=0.5`）：

| t | **p_eff（E11 真实计数）** | p_eff（自洽） |
|---|---|---|
| 0 | 0.5000 | 0.5000 |
| 1 | **0.0360** | — |
| 10 | 0.0022 | 0.0149 |
| 20 | 0.0006 | 0.0076 |
| 30 | 0.0003 | 0.0042 |
| 39 | 0.0001 | 0.0025 |
| 40 iter 总剂量 | 650（照抄 E11 计数）| **29 局** |

⇒ **ε=0.2 时 `1/(N_j+ε)` 在第 1 个 iter 就把 Σw 从 15 砸到 0.59**（一次抽 5 局 ⇒ N_j=5 ⇒
`3/(5+0.2)=0.577`）⇒ p 立刻塌到 3.6%，之后基本"没有目标局"了。**这不是 bug，是 `1/(N+ε)` 的数学**：
`p_eff ≈ Σw/C`，而 `Σw ≈ n/(N+ε)`，`N` 随抽签线性涨 ⇒ p 至少按 `1/N` 掉。

三档 ε 的对比（同一个 `p_eff(0)=0.5`，自洽模拟，40 iter）：

| ε | C0（= n/ε·(1/p₀−1)）| p_eff(t)：0 / 10 / 20 / 30 / 39 | 总目标局数 | 评价 |
|---|---|---|---|---|
| 0.2（默认）| 15 | 0.500 / 0.0149 / 0.0076 / 0.0042 / 0.0025 | **29** | 剂量几乎全在第 1 个 iter ⇒ 等于"一次性踢一脚" |
| 20 | 0.15 | 0.500 / 0.1811 / 0.0926 / 0.0510 / 0.0307 | **178** | 可用；前 10 iter 衰减偏快 |
| **50** | **0.06** | **0.500 / 0.2477 / 0.1359 / 0.0771 / 0.0470** | **232** | **推荐**：40 iter 里都还有 5% 以上的目标局 |

（同一组 ε=20 在 E11 真实计数上：0.500 / 0.1372 / 0.0517 / 0.0220 / 0.0107。）

### 4.4 γ（可用率降权）的影响：**γ>0 会把 SNIPER 直接掐死**

`c0=0.04, grow=8, ε=50, eta_end=0.2`、E11 真实计数：

| γ | p_eff(t)：0 / 10 / 20 / 39 | SNIPER 的 w（t=10）| 自洽总剂量 |
|---|---|---|---|
| **0**（推荐）| 0.6000 / 0.3101 / 0.1728 / 0.0604 | 0.00971（≈ 与 5/9 同量级）| 289 |
| 0.5 | 0.3202 / 0.1559 / 0.0847 / 0.0291 | **0.00025**（比 5/9 小 **37×**）| 146 |
| 1.0 | 0.1786 / 0.0904 / 0.0497 / 0.0171 | **0.0000034**（小 **2700×**）| 84 |

原因：E11 实测的逐决策可用率约 `QUICK/MORTAR ≈ 0.02~0.22`、`SNIPER ≈ 1e-4~6e-4`（§3.3 那个 2 局冒烟里
9 是 0.0188/0.0962、8 是 0.0041）。`γ=1` 时 SNIPER 的权重只有 5 的 1/2700 ⇒ 它几乎**永远抽不到**
⇒ "把它当目标"这条路径彻底消失（而 §8.1 说它**本来就到不了**，所以这未必是坏事，但 E13 阶段
**不要**同时开 γ，否则"退火"和"杀掉 SNIPER"两件事混在一起无法归因）。**E13 建议 γ=0。**

⚠️ 另外：可用率只用"上一 iter"的值，小样本时**很抖**（上面 2 局冒烟里目标 9 从 0.0188 跳到 0.0962，5×）。
γ>0 时这会直接传到 w_j 上 ⇒ 若以后要开 γ，先把可用率改成 EMA（本实现**刻意**没加，保持与任务书一致）。

---

## §5 E13 起跑建议

```bash
bash code/run_logged.sh e13_goal_anneal env AZAI_PPO_V3_POS_MAX_MS=1500 \
  D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 \
  --goal-bias-eta-end 0.2 --explore-eps 50 \
  --goal-bias-seat 0 --goal-bias-pool 5,9,8 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e13_goal_anneal
```

| 参数 | 取值 | 为什么 |
|---|---|---|
| `--goal-bias-c0` | **0.06** | `n/ε=3/50=0.06` ⇒ **`p_eff(0)=0.5000`，与 E11 完全一样** ⇒ E13 vs E11 只有"退火"一个变量 |
| `--goal-bias-c-grow` | **8**（默认） | 40 iter 涨 8× ⇒ 时间项贡献 ~4× 衰减；再大就变成"纯排程"（计数项被淹没，违背"自动退火"的初衷）|
| `--goal-bias-eta-end` | **0.2** | η 从 10.8/13.2 线性收到 2.16/2.64 ⇒ 末期数据"干净"（计划 §5②："容量稀释 ⇒ 末期衰减到 0"）|
| `--explore-eps` | **50** | ⭐ 关键：ε 是计数项的时间常数。0.2 ⇒ 剂量 ~29 局（太少，等于没做实验）；50 ⇒ ~232 局且 p 一路降 |
| `--goal-bias-avail-weight` | **0** | 先只测"退火"；γ>0 会把 SNIPER 掐死（§4.4），单独一臂再测 |
| `--goal-bias-seat` / `--goal-bias-pool` | **0 / 5,9,8** | 与 E11 完全一致（`seat=0` ⇒ 每局天然 A/B）|

**如果想顺手把"退火"与"剂量"分开**（推荐加两条便宜的小臂，各 40 iter）：

| 臂 | 命令差异 | 隔离了什么 |
|---|---|---|
| **E13a**（只退 p）| 上条 + `--goal-bias-eta-end 1.0` | p 的效应（η 恒 10.8/13.2）|
| **E13b**（只退 η）| `--goal-bias-c0 0`（p 固定）+ `--goal-bias-p 0.5` + `--goal-bias-eta-end 0.2` | η 的效应（剂量与 E11 完全相同）|

**读数判据**（都用现成脚本，不用新写）：
1. `train.jsonl` 的 `goal_bias_p_eff` / `goal_bias_eta_scale` **单调不增**（本来就是构造保证的，
   但**如果 p_eff 在第 1 个 iter 就 <0.05，说明 ε 又被留在 0.2 了** —— 这是最容易犯的配置错）；
2. `goal_bias_group_cnt["none"]` 占比**单调升**（目标局越来越少，§3.3 的 `none%`）；
3. `code/_e11_goal_readout.py --dir ...` 看 `upg_l2` / 因果 Δ / 采纳率（与 E11 同口径）；
4. `code/test_match/eval_ppo_v3_vs_ppo.py --ckpt-a <E13>/iter0040.pt --ckpt-b <E8b>/iter0040.pt`
   （镜像 16 局，与 E11 同一条命令）。

---

## §6 已知限制 / 风险

1. **ε 与 `--explore-eps` 共用**（任务书要求）。M53 的计数式探索奖励（`--explore-beta`）与变体 B 的
   `--logit-bonus-eps` 也用这个数 —— 但 A1 那三个 `--logit-bonus-*` 本来就不能与 A1 同开（`main()` 会 raise），
   `--explore-beta 0`（默认）时 `--explore-eps` 唯一的消费者就是这里的 `w_j`。
2. **`p_eff == 0` 会让后面的 iter 完全没有目标局**（不再是"少量"）。`draw()` 会打一行警告，
   但**不会**自动兜底（静默兜底 = 假证据）。γ>0 且某目标可用率实测为 0 时最容易触发。
3. **可用率只用上一 iter**（不是 EMA）⇒ 小样本抖动大（§4.4 实测 5×）。γ=0 时无影响。
4. **`T ≤ 1` 时 η 不退火**（进度定义取 0）。做 1-iter 冒烟时 `--goal-bias-eta-end` 不起作用，这是有意的。
5. **没有在真跑里验证 40 iter 的曲线**（本轮禁训）。§4 的两条曲线一条来自 E11 的真实计数、一条来自
   同参数的确定性自洽模拟；真跑的第一件事就是看 `goal_bias_p_eff` 与 §4.1/§4.2 是否吻合。
6. **退火不解决"到不了"**（计划 §8.1）：SNIPER 的可用率 0.136% 是**游戏结构**（要有 QUICK 塔 + 200 币），
   p 退火只改变"多常拿它当目标"，不改变"它能不能被选"。E12（γ=0.99）在测另一条路径。

---

## §7 复现命令清单（全部不训练）

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe

$P code/_goal_anneal_selftest.py pure          # ④ 纯函数（单调性 / eta_end=1.0 / 边界）
$P code/_goal_anneal_selftest.py head-vs-new   # ① HEAD vs 新代码的控制器：表/summary/pick 逐位
$P code/_goal_anneal_selftest.py defaults      # ① 参数默认值 + 默认关不建控制器（真跑 main，0 iter）
$P code/_goal_anneal_selftest.py columns       # ① 11 列 / policy_state / jsonl 键集合口径
$P code/_goal_anneal_selftest.py sim --c0 0.06 --grow 8 --eps 50 --eta-end 0.2   # ③/§4 曲线

# ① 端到端（CPU，--collect-only，1 iter × 2 局 × 2 侧）
git show HEAD:code/my_ai/az_intent/ppo_v3_train.py > code/my_ai/az_intent/_head_probe_ppo_v3_train.py
$P code/my_ai/az_intent/_head_probe_ppo_v3_train.py <ARGS> --out-dir _tmp/anneal_selftest/cmp_head --save-buffer ...
$P code/my_ai/az_intent/ppo_v3_train.py              <ARGS> --out-dir _tmp/anneal_selftest/cmp_new  --save-buffer ...
$P code/my_ai/az_intent/selftest_logit_bonus.py cmp-run --a _tmp/anneal_selftest/cmp_head \
   --b _tmp/anneal_selftest/cmp_new
rm code/my_ai/az_intent/_head_probe_ppo_v3_train.py

# ② 开退火的 on-policy（CPU，2 局）
$P code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --mode goal \
   --ckpt training_history/_goal_selftest_before/iter0001.pt --p 1.0 --pool 5,9,8 --seat 0 --games 2 \
   --c0 0.01 --eta-end 0.2 --iters-anneal 40 --iter-t 13

# ③ 逐 iter 日志（CPU，2 iter × 2 局，不 update）
$P code/my_ai/az_intent/ppo_v3_train.py --arch small --pos-source s1hp --head-mlp 64 --critic vsep \
   --aux-lambda 0 --iters 2 --games-per-iter 2 --workers 2 --gamma 0.98 --minibatch 4096 --seed 0 \
   --device cpu --buffer-mode copy --collect-only \
   --goal-bias-c0 0.5 --goal-bias-seat 0 --goal-bias-pool 5,9,8 \
   --goal-bias-table code/test_match/goal_bias_table_a1.json --goal-bias-eta-end 0.3 \
   --out-dir _tmp/anneal_selftest/run_iter2c
```

---

## 8. 一条**必须记录**的自检事故：旧 `cmp-run` 是**空转的**

```
旧口径：`selftest_logit_bonus.py cmp-run` 只找 ckpt 里的键 `policy` / `state_dict`
而本仓库的键名是 **`policy_state`** ⇒ **一个权重都没比**（报出的"18 个张量"其实是**顶层键数**）
⇒ 之前所有基于它写的"policy_state 18 张量逐位相同"**都是空转结论**
修复后重跑 E11 那对产物：**28 张量 / 99 字段全同**（另修 NaN≠NaN 误报）
```

**教训（写进方法论）**：
```
"自检通过"必须能证明它**真的比到了东西** —— 至少报"比较的对象数量 > 0"，并做一次**故意制造差异**的反向验证
（我们已经在 λ/on-policy 上做过反向验证：去掉偏置后 max|Δlogp| ≠ 0 ✅；但 ckpt 比对缺了这一步）
```

## 9. E13 起跑参数（按实测定，**注意 ε**）

```
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2
--explore-eps **50** --goal-bias-seat 0 --goal-bias-pool 5,9,8
（其余同 E11：40 iter / 32 局 / 8 workers / γ=0.98）
```
**为什么 ε=50**：ε 是"计数多快起作用"的时间常数。
```
ε=0.2（默认）：32 局/iter、3 个目标 ⇒ 第 1 个 iter 就把 Σw 从 15 砸到 **0.59（25×）**
              ⇒ p_eff 0.5 → **0.036** ⇒ 全程只有 ~29 局带目标（E11 是 650）⇒ 等于"踢一脚"，几乎没做实验
ε=50：n/ε = 3/50 = 0.06 ⇒ **p_eff(0)=0.5000（与 E11 完全一致）**、全程 ~232 局带目标
      ⇒ E13 vs E11 **只差"退火"一个变量**
```
**为什么 `avail-weight=0`**：γ>0 会把 SNIPER 掐死（其逐决策可用率 ~1e-4 vs QUICK 0.02-0.22 ⇒ γ=0.5 时权重只有 1/37，γ=1 时 1/2700）⇒ 与"退火"混在一起无法归因。

**拆分方案**（若要分开测）：E13a 只退 p（`--goal-bias-eta-end 1.0`）、E13b 只退 η（`--goal-bias-c0 0 --goal-bias-p 0.5 --goal-bias-eta-end 0.2`）。

## 10. git 记账说明（不重写历史）
```
子会话的 `git commit --amend` 落在了兄弟会话的 `bc46a6c` 上 ⇒ 那条 commit 多带了一处 doc 行号小改
⇒ 决定：**不拆**（拆会改写 bc46a6c 的哈希，风险大于收益）；文件内容以 HEAD 为准，仅 last-touch 归属有偏
```

---

# 11. **覆盖驱动门控**（2026-11-25 用户提的改进）

> 一句话：**别在"每类还没抽够"的时候就开始退火**。门控只决定 `p` 从哪个 iter 开始降，
> `c0/c-grow`（计数采样 + C 增长）与 `eta-end`（η 时间排程）**一个字都没动**。

## 11.1 为什么需要（E14 已经把这个坑踩出来了）

`p_eff` 的自动衰减由池子里**最冷门**的那个目标主导：`Σw = Σ 1/(N_j+ε)`。
E14（**正在跑**，`c0=0.06 eps=50 grow=8 γ=0.99`，`--goal-bias-pool 5,9,8`）的实测：

```
t=13: p_eff 已经降到 0.2029，但 N_j = (52, 44, 49) —— 最冷门的 MORTAR 只有 44 局
t=10: p_eff = 0.2452，N_j = (43, 39, 39)
```

按计划 §5④"每类 n<30 标样本不足"、§8 的判据要按类比因果 Δ —— **p 在"最少的那一类"刚好够用之前
就开始掉了**，于是后面 20 多个 iter 里这一类只会更少。门控就是把这个顺序反过来：
**先覆盖够，再退火**。

## 11.2 语义（4 条，`N_j` 的口径写在第一条）

```
① N_j = 目标类 j **被抽中并真的加了偏置的累计局数**（= train.jsonl 里已有的 `goal_bias_n_draw`；
   与 `w_j = 1/(N_j+ε)` 用的是**同一个计数器**、**同一个时刻**（本 iter 抽签之前，不含本 iter））
   ⚠️ 不是"被做成动作的次数"（那是采纳率，是结果不是干预）；`N_j` 是**干预次数**
② min_{j∈pool} N_j < K            ⇒ p_eff **冻结在 p_high**（对 t 完全平坦，不衰减）
③ min_{j∈pool} N_j >= K 的那个 iter ⇒ 记 t_open，**从该 iter 起**按原曲线衰减：
      u(t)   = (t − t_open)/(T−1 − t_open)                  ∈[0,1]（把窗口压进剩下的 iter）
      C(t)   = C0 · anchor · grow^u(t)，  anchor = Σw(t_open)/Σw(0)
      p_eff  = Σw(t)/(Σw(t) + C(t))
   ⇒ **p_eff(t_open) = p_high 精确成立**（没有跳变；"起点仍是 p_high"）；
     末期 p_end = p_eff(T−1) 由 grow 与 K 共同决定（不是独立参数）
④ **安全阀**：`--goal-bias-gate-fallback-frac`（默认 0.75）⇒ `t_fb = round(frac·(T−1))`，
   到那时即使没达标也**强制放行**，并在 stdout 打 `**门控未达标，按 fallback 强制退火**`
   （`0` = 不要安全阀 ⇒ 条件永不满足时整个 run 都不退火；`1` = 等价于关掉门控）
```

为什么 `anchor` 这个因子是必须的：`t_open` 时 `Σw` 已经从 `Σw(0)` 掉下来了（覆盖把 N_j 推大了），
直接套 `C0·grow^u` 会让 `p_eff(t_open) = Σw/(Σw+C0) < p_high` ⇒ **开门那一刻 p 会向下跳一大格**，
"起点 p_high" 就不成立了。乘上 `Σw(t_open)/Σw(0)` 后两个因子一起抵消 ⇒ 严格连续。

## 11.3 参数（2 个，默认关）

| 参数 | 默认 | 语义 | 关掉时 |
|---|---|---|---|
| `--goal-bias-min-count` | **0** | K；>0 才启用门控（**要求 `--goal-bias-c0 > 0`**，否则直接 `SystemExit`）| `t_open` 恒为 `0`，走加门控之前那条路 |
| `--goal-bias-gate-fallback-frac` | **0.75** | 安全阀时刻 `round(frac·(T−1))`；`0`=不要安全阀 | 不参与（K=0 时无意义）|

## 11.4 实现位置（`code/my_ai/az_intent/ppo_v3_train.py`，提交 `HEAD` 起）

| 内容 | 位置 |
|---|---|
| 2 个常量 `GOAL_BIAS_MIN_COUNT_DEFAULT / GOAL_BIAS_GATE_FALLBACK_FRAC_DEFAULT` | 紧邻 `GOAL_BIAS_AVAIL_WEIGHT_DEFAULT` |
| 纯函数 `goal_bias_p_high / goal_bias_gate_fallback_t / goal_bias_gate_decision / goal_bias_c_gated` | 紧随 `goal_bias_p_eff`（**单测/模拟/训练共用**）|
| `goal_bias_p_eff(..., t_open=None, anchor=1.0)`：`t_open is None` ⇒ 老路径（逐位不变）| 同上 |
| 状态：`k_min / gate / gate_fallback_frac / t_open / gate_fallback_fired / gate_anchor / p_high / w_sum0 / last_gate` | `GoalBiasController.__init__`（`eps` 之后）|
| 门控判定 + 冻结分支 + 放行时算 `anchor` | `GoalBiasController.draw()` 最前面 |
| 逐 iter 读数 `goal_bias_gate_*`（11 个键，**只在 K>0 时出现**）| `iter_record()` / `summary()`（`goal_bias_gate{...}`）|
| 启动 banner（K / p_high / t_fb / 公式）+ 每 iter 一行门控状态 | `main()` |
| 自动化的 4 条自检 | `code/_goal_anneal_selftest.py` 的 `gate` / `sim` / `replay` 子命令 |

## 11.5 自检①：默认（K=0）⇒ **逐位不变**

**HEAD（= 加门控之前）vs 新代码，同 seed 同参数，CPU `--collect-only`（不 update、不碰 GPU）**

```bash
git show HEAD:code/my_ai/az_intent/ppo_v3_train.py > code/my_ai/az_intent/_head_probe_ppo_v3_train.py
# A=HEAD 版、B=新代码，两条命令**完全一样、一个 --goal-bias-* 都不传**（= 默认关）
$P .../_head_probe_ppo_v3_train.py  <ARGS> --out-dir _tmp/anneal_selftest/cmp_head --save-buffer ...
$P code/my_ai/az_intent/ppo_v3_train.py <ARGS> --out-dir _tmp/anneal_selftest/cmp_new --save-buffer ...
$P code/my_ai/az_intent/selftest_logit_bonus.py cmp-run --a .../cmp_head --b .../cmp_new   # rc=0
```

```
① buffer 11 列：11/11 逐位相同（1010 行；dtype/shape/array_equal 全过）
② policy_state：28/28 张量逐位相同（A/B 独有键都是 []）
③ train.jsonl ：91 个训练数值字段，不同 0 个
结论：✅ 全部逐位相同
```

配套（同一份代码、`--iters 0` 真跑 `main()`，0 局）：默认参数下 `GoalBiasController` 构造 **0 次**；
`--goal-bias-c0 15` 正对照构造 1 次。`head-vs-new`（p=0/0.5/1）控制器输出也**逐位同构**。

## 11.6 自检②：**开着门控**时 on-policy 仍一致 ⇒ `max|Δlogp| = 0.000e+00`

```bash
$P code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --mode goal \
  --ckpt training_history/_goal_selftest_before/iter0001.pt \
  --p 1.0 --pool 5,9,8 --seat 0 --games 2 \
  --c0 0.01 --eta-end 0.2 --iters-anneal 40 --iter-t 13 --min-count 50     # rc=0，974 决策
```

```
[onpolicy] **退火开**：c0=0.01 grow=8 eps=0.2 γ=0 | t=13/39 ⇒ p_eff=0.9993
           （门控期：冻结在 p_high，C=0.01）| **η_eff/η_table=0.7333**
[onpolicy] **门控开**：K=50 p_high=0.9993 | {'open': False, 'covered': False, 'fallback': False,
           't_fb': 29, 'min_n': 0, 'k_min': 50.0, 'short': 50} | t_open=None（N_j 从 0 起 ⇒ 门还没开）
b. 逐行 batch=1 + 同一份逐局偏置重算 vs logp_old：**max|Δlogp| = 0.000e+00**（974 决策）
a. 整块 vs 逐行 goal_bias_rows：array_equal = True
c. 去偏置重算 max|Δ| = 5.978（偏置真被用上）；d. batch=N 只有既有 1-ulp（2.384e-07）
```

## 11.7 自检③：纯函数 + 真跑日志

**纯函数（`_goal_anneal_selftest.py gate`，rc=0）**

```
③-a 安全阀：T=40, frac=0.75 ⇒ t_fb = 29（= round(0.75·(T−1))）；frac=0 ⇒ None（无阀）
③-b 覆盖永不达标（每 iter 只 +1 局，K=50）⇒ t<29 的 29 个 iter **p_eff 恒等于 p_high=0.5** = True
     ⇒ **fallback 在 t=29 开始降**：t=29 0.5000 → t=39 0.0999（单调不增）
③-c 覆盖达标（每 iter +5 局）⇒ **门控在 t=10 打开**（min_j N_j=50 ≥ K=50）、
     t_open 那一 iter p=0.500000 **仍 = p_high**（无跳变）；p(t=0/10/20/30/39) =
     0.5000 / 0.5000 / 0.2455 / 0.1065 / 0.0485；单调不增 = True；末期 p_end = 0.048544
③-d K=0（t_open=None）⇒ 与加门控之前的公式**逐位相同** = True
```

**真跑（CPU `--collect-only`，2 iter × 2 局，不 update）**——两条路径各跑一次，stdout 原样：

```
# (甲) 覆盖达标：--goal-bias-pool 5 --goal-bias-min-count 1 --goal-bias-c0 0.5 --goal-bias-eta-end 0.3
[train] **A1 ③ 覆盖驱动门控：K=1（min_j N_j < K 时 p 冻结在 p_high=0.9091）**；安全阀 = round(0.75·(T−1)) = t=1
[train]   A1 退火 t=0/1 | **p_eff=0.9091（门控期：冻结在 p_high，不衰减）**（C=C0=0.5；N_j=5:0）
          | 门控**未开**（min_j N_j=0 < K=1，还差 1）⇒ p 冻结；安全阀 t=1 | η×1.0000
[train]   A1 退火 t=1/1 | **p_eff=0.9091**（C(t)=0.04545 Σw=0.4545 5:N=2,w=0.4545,avail=0.0741）
          | **门控打开 t_open=1**（覆盖率达标 min_j N_j=2 >= K=1）⇒ anchor=0.0909、剩余窗口 1 iter
          | η×0.3000
# (乙) 安全阀：--goal-bias-pool 5,9,8 --goal-bias-min-count 999
[train]   A1 退火 t=0/1 | **p_eff=0.9677（门控期：冻结在 p_high）** | 门控**未开**（min_j N_j=0 < K=999，还差 999）
[train]   A1 退火 t=1/1 | **门控打开 t_open=1**（**门控未达标，按 fallback 强制退火**）⇒ anchor=0.4444
```

`train.jsonl` 新增键（**只在 K>0 时出现**；E11/E14 的 jsonl 里 0 个）：
`goal_bias_gate_k / _gate_fallback_frac / _gate_min_n / _gate_short / _gate_open / _gate_opened_now /
_gate_t_open / _gate_fallback / _gate_t_fallback / _p_high / _gate_anchor`
（门控期 `goal_bias_w_sum` / `goal_bias_w` 记 `null`——Σw 在门控期**不参与算术**，记个数只会撒谎）。

## 11.8 自检④：真实计数上的 `p_eff` 表（K=50 / 100 / 200）

`$P code/_goal_anneal_selftest.py sim --source e11 --min-count 50,100,200`
（E11 的 40 iter 真实计数，`c0=0.06 grow=8 eps=50 γ=0 eta_end=0.2`；`min_j N_j` = 本 iter 抽签前的累计）

| t | min_j N_j | 门控(50/100/200) | **p_eff K=50** | **p_eff K=100** | **p_eff K=200** | p_eff K=0 | η_eff/η_table |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 1.0000 |
| 1 | 4 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.4630 | 0.9795 |
| 2 | 10 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.4231 | 0.9590 |
| 3 | 15 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.3879 | 0.9385 |
| 4 | 18 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.3580 | 0.9179 |
| 5 | 24 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.3305 | 0.8974 |
| 6 | 28 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.3072 | 0.8769 |
| 7 | 32 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.2822 | 0.8564 |
| 8 | 38 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.2590 | 0.8359 |
| 9 | 46 | 关 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.2382 | 0.8154 |
| **10** | 50 | **开** 关 关 | 0.5000 | 0.5000 | 0.5000 | 0.2202 | 0.7949 |
| 11 | 57 | 开 关 关 | 0.4664 | 0.5000 | 0.5000 | 0.2009 | 0.7744 |
| 12 | 63 | 开 关 关 | 0.4377 | 0.5000 | 0.5000 | 0.1857 | 0.7538 |
| 13 | 67 | 开 关 关 | 0.4099 | 0.5000 | 0.5000 | 0.1717 | 0.7333 |
| 14 | 71 | 开 关 关 | 0.3831 | 0.5000 | 0.5000 | 0.1588 | 0.7128 |
| 15 | 74 | 开 关 关 | 0.3571 | 0.5000 | 0.5000 | 0.1467 | 0.6923 |
| 16 | 79 | 开 关 关 | 0.3335 | 0.5000 | 0.5000 | 0.1363 | 0.6718 |
| 17 | 82 | 开 关 关 | 0.3099 | 0.5000 | 0.5000 | 0.1261 | 0.6513 |
| 18 | 87 | 开 关 关 | 0.2871 | 0.5000 | 0.5000 | 0.1164 | 0.6308 |
| 19 | 92 | 开 关 关 | 0.2642 | 0.5000 | 0.5000 | 0.1069 | 0.6103 |
| 20 | 99 | 开 关 关 | 0.2447 | 0.5000 | 0.5000 | 0.0991 | 0.5897 |
| **21** | 106 | 开 **开** 关 | 0.2253 | 0.5000 | 0.5000 | 0.0913 | 0.5692 |
| 22 | 108 | 开 开 关 | 0.2080 | 0.4637 | 0.5000 | 0.0847 | 0.5487 |
| 23 | 113 | 开 开 关 | 0.1910 | 0.4265 | 0.5000 | 0.0781 | 0.5282 |
| 24 | 121 | 开 开 关 | 0.1756 | 0.3911 | 0.5000 | 0.0722 | 0.5077 |
| 25 | 124 | 开 开 关 | 0.1612 | 0.3568 | 0.5000 | 0.0668 | 0.4872 |
| 26 | 131 | 开 开 关 | 0.1464 | 0.3215 | 0.5000 | 0.0611 | 0.4667 |
| 27 | 136 | 开 开 关 | 0.1352 | 0.2925 | 0.5000 | 0.0569 | 0.4462 |
| 28 | 139 | 开 开 关 | 0.1252 | 0.2659 | 0.5000 | 0.0533 | 0.4256 |
| **29** | 143 | 开 开 **开(fb)** | 0.1152 | 0.2398 | 0.5000 | 0.0496 | 0.4051 |
| 30 | 149 | 开 开 开(fb) | 0.1056 | 0.2149 | 0.4417 | 0.0460 | 0.3846 |
| 31 | 153 | 开 开 开(fb) | 0.0967 | 0.1919 | 0.3850 | 0.0426 | 0.3641 |
| 32 | 158 | 开 开 开(fb) | 0.0888 | 0.1716 | 0.3323 | 0.0396 | 0.3436 |
| 33 | 164 | 开 开 开(fb) | 0.0810 | 0.1519 | 0.2818 | 0.0366 | 0.3231 |
| 34 | 170 | 开 开 开(fb) | 0.0739 | 0.1344 | 0.2367 | 0.0339 | 0.3026 |
| 35 | 176 | 开 开 开(fb) | 0.0675 | 0.1188 | 0.1971 | 0.0314 | 0.2821 |
| 36 | 184 | 开 开 开(fb) | 0.0615 | 0.1046 | 0.1624 | 0.0290 | 0.2615 |
| 37 | 188 | 开 开 开(fb) | 0.0562 | 0.0922 | 0.1333 | 0.0269 | 0.2410 |
| 38 | 189 | 开 开 开(fb) | 0.0517 | 0.0818 | 0.1095 | 0.0251 | 0.2205 |
| **39** | 193 | 开 开 开(fb) | **0.0475** | **0.0722** | **0.0892** | 0.0234 | 0.2000 |

```
K=50   ⇒ **门控在 t=10 打开**（覆盖达标），anchor=S(t_open)/S(0)=0.4814、剩余窗口 29 iter
K=100  ⇒ **门控在 t=21 打开**（覆盖达标），anchor=0.3080、剩余窗口 18 iter
K=200  ⇒ **门控在 t=29 打开**（**fallback 强制**：min_j N_j 到 t=39 也只有 193 < 200）、剩余 10 iter
```

**自洽模拟**（N 由 `p_eff` 自己产生，每 iter 32 局 —— 更接近真跑，因为门控真的会改变计数）：

```
K=0    t_open=None   p(0/10/20/30/39) = 0.5000 / 0.2477 / 0.1359 / 0.0771 / 0.0470 | 总被偏置局 ≈ 232
K=50   t_open=10     p = 0.5000 / 0.5000 / 0.2595 / 0.1301 / 0.0690 | ≈ 375
K=100  t_open=19     p = 0.5000 / 0.5000 / 0.4654 / 0.2006 / 0.0842 | ≈ 470
K=200  t_open=29(fb) p = 0.5000 / 0.5000 / 0.5000 / 0.4418 / 0.0982 | ≈ 558
```

**E14（正在跑的真臂）上的同款读数**（`sim --source e14`）——它就是"没门控"的对照组：

```
E14 实测：t=13 时 p_eff 已降到 0.2029，而 min_j N_j 只有 44
如果加 K=50：t=0..14 门控**一直关着** ⇒ p 冻结在 0.5000（安全阀 t=29 在数据之外）
⇒ 门控会把 p=0.2 之后那些 iter 的目标局"挪"到 t≈15-20（那一段 N_j 才刚过 50）
```

**重放校验（证明模拟器不是"量级差不多"）**：`sim/replay` 用 E14 自己 jsonl 里的
`n_draw` + `avail_rate` + c0/grow/eps 重算 `p_eff` ⇒ 14 个 iter **max|Δ| = 0.000e+00**（逐位相同）。
⚠️ 这里有个坑（第一版踩了）：一个**还在跑**的臂只有前 k 行，但它的 `p_eff` 是按 `--iters 40` 算的
⇒ `T` 必须从 `C(t)` 反解（`T = 1 + t·ln grow / ln(C/C0)`），**不能拿行数当 T**。

## 11.9 注意 / E16 建议

1. **η 不跟着门控走**（用户明确要求"η 不动"）：门控把 p 顶到 `t_open`，但 η 从 t=0 就在线性降
   ⇒ K=100 时 t_open=21，那之后的"高 p"阶段 η 只剩 0.59。若 E16 想让"高 p 段"也有足量剂量，
   可考虑下一版把 η 的窗口也锚到 `t_open`（**本版没做**，别在报告里混为一谈）。
2. **K 与 ε 的相对大小是关键**：`N_j` 每 iter 涨 ≈ `32·p/|pool|` ⇒ ε=50 时 `w_j = 1/(N_j+50)`
   在 N≲150 的范围内都还算"平滑"；K 设到 200 以上就基本只能靠 fallback 触发（表里 K=200 就是这样）。
3. **K=0 与"不设门控"逐位等价**（§11.5），所以老臂（E11/E14）随时可以当对照。
4. **建议 E16 用 K=50**（理由：E11 计数下 t=10 打开、E14 的 min_j N_j 在 t≈15 过 50 ⇒ 正好在
   "最冷门那类刚够用"的时候开始退火；末期 p 仍能降到 0.05-0.07，40 iter 总目标局 ~375，
   每类 ~125 局 ≥ 计划 §5④ 的 n≥30 三倍余量）。想更稳就 K=100（末期 0.07-0.08、每类 ~157 局），
   **不建议 K≥200**（退化成"前 3/4 完全不退火"）。

```bash
# E16 建议（= E14 + 门控，只多两个参数）
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
--explore-eps 50 --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0.75 \
--goal-bias-seat 0 --goal-bias-pool 5,9,8 --goal-bias-table code/test_match/goal_bias_table_a1.json
```

---

# 12. **语义修正：`N_j` = 执行次数（hit），不是被抽中的次数（draw）**

> 2026-11-25（用户确认）。**§11 里 `N_j` 用的是 draw 口径，是错的**；§12 改成 hit 口径并重跑全部自检。
> §11 的公式（`p_eff = Σw/(Σw+C)`、`C0·anchor·grow^u`、门控与安全阀的语义）**一个字都没变** ——
> 变的只是 `N_j` 这个量的定义。

## 12.1 两个口径的区别（为什么这不是小事）

```
draw（旧/错）：N_j = 目标 j **被抽中**的局数（`goal_bias_n_draw`）
              ⇒ 只要"抽到了"就 +1，哪怕那一局里目标类一次都没被执行
hit （新/对）：N_j = 目标 j **真的被执行**的次数 = 该 iter 里目标类被**选中**的次数
              （`goal_bias_n_hit`，`class_hist`/`n_chosen` 同一口径、两座位合计、全局；
               与变体 B 的 `N_j` 同源。不可用时它自然不涨 ⇒ SNIPER 这种目标 N 几乎不动）
```
实测的差距有多大（E14 全 40 iter、E11 全 40 iter 的"执行次数 / 抽中局数"）：

| 目标 | E14 hits/draw | E11 hits/draw | E14 累计 hit（40 iter）| E11 累计 hit |
|---|---|---|---|---|
| 5 UP_QUICK | **124.7** | 30.4 | 10166 | 6680 |
| 9 UP_MORTAR | **106.7** | 24.5 | 7960 | 5575 |
| 8 UP_SNIPER | **0.51** | 0.43 | **39** | **85** |

⇒ 同一局里"抽到 SNIPER"只换来 **0.5 次**执行；"抽到 QUICK"换来 **125 次**。
所以两个口径在 `Σw = Σ 1/(N_j+ε)` 上会给出**完全不同的相对权重**，而且门控的 `min_j N_j` 在 hit 口径下
基本就是**"SNIPER 被执行了多少次"**（它永远是最小的那个）。

## 12.2 改了什么（`w_j` 与门控一起改，draw 计数保留）

| 用途 | 旧 | 新 |
|---|---|---|
| 采样权重 `w_j = 1/(N_j+ε)` | `n_draw[j]` | **`n_hit[j]`** |
| 门控 `min_j N_j >= K` | `min_j n_draw[j]`（含 CTRL）| **`min_{真目标} n_hit[j]`**（CTRL 不参与）|
| `anchor = Σw(t_open)/Σw(0)` | 用 draw 的 w | 同口径改成 hit 的 w |
| 日志 `goal_bias_n_draw` | 计算用 | **只做诊断**（+ `goal_bias_hit_rate = hit/draw` 转化率）|

两个边界（用户点名要求）：
1. **结构性不可用的目标**（SNIPER）`N_j` 永远不涨 ⇒ `w_j` 恒高（它成了"最该被抽"的目标，这正是
   count-based 探索的语义）⇒ 门控可能永远不达标 ⇒ **靠两条保险丝兜底**：`C(t)` 随时间增长 +
   `--goal-bias-gate-fallback-frac 0.75` 强制放行（日志里**分开打** `覆盖率达标` vs `门控未达标，按 fallback 强制退火`，
   并同时打印 `min_j N_j(执行)` 与对照的 `min_j N_j(抽中)`、以及每个目标的 `(N, d, hit/draw)`）。
2. **汇总窗口**：仍是"到本 iter 为止的**累计**执行次数"（与原来 draw 的累计口径一致；本 iter 的
   `n_hit` 在该 iter 结束、`iter_record()` 里才累加 ⇒ `draw()` 读到的是"上一 iter 为止"的值，
   与 `w_j` 同一时刻，日志/`jsonl` 里两者永远对得上）。

`CTRL`（伪目标，没有目标类）：它没有"执行"这回事 ⇒ **用它的 draw 计数顶上**参与 `w`
（否则它的 w 恒为 1/ε、会抢走大半抽签），且**不参与门控的 min**。池子里全是 CTRL 时才退化到对全部键取 min。

## 12.3 实现位置（`code/my_ai/az_intent/ppo_v3_train.py`）

| 内容 | 位置 |
|---|---|
| `self.n_hit`（新增）+ `self.n_draw` 降级成诊断 | `GoalBiasController.__init__` |
| `_w_counts()`：`w/anchor` 的计数表（真目标用 hit、CTRL 用 draw）| 同上（`draw()` 之前）|
| `_gate_min()`：门控的 `min_j N_j`（**只在真目标上取 min**）| 同上 |
| `draw()`：`_wc = self._w_counts()`、门控用 `_gate_min()`、额外记 `min_draw` 做对照 | `draw()` |
| `iter_record()`：`n_hit[k] += n_chosen[slot]`（本 iter 结束才累加）+ 新键 `goal_bias_n_hit / goal_bias_hit_rate / goal_bias_gate_min_hit / goal_bias_gate_min_draw` | `iter_record()` |
| 启动 banner 与每 iter 一行（打印 `N`(执行)、`d`(抽中)、`w`、`hit/draw`）| `main()` |
| 自检：`gate`（hit 口径）、`cmp-modes`（draw vs hit 对照）、`sim`（两种口径各一张表）| `code/_goal_anneal_selftest.py` |

`jsonl` 里 `goal_bias_n_draw` 的**含义没变**（累计抽中局数），只是不再参与算术；新键
`goal_bias_n_hit` 才是"算 `p_eff` / 判门控用的那个 N"。E11/E14 这两个老臂的 jsonl **没有**
`goal_bias_n_hit`（它们跑的是旧口径）⇒ 拿它们做对照时用 `goal_bias_n_chosen` 自己累加（§12.4 就是这么做的）。

## 12.4 自检

### ① 默认关（K=0 且 c0=0）⇒ **逐位不变**（HEAD vs 新代码，同 seed 同参数，CPU `--collect-only`）

```
buffer 11 列：11/11 逐位相同（1010 行）
policy_state：28/28 张量逐位相同（A/B 独有键都是 []）
train.jsonl ：91 个训练数值字段，不同 0 个
⇒ ✅ 全部逐位相同        （默认参数下 GoalBiasController 构造 0 次；--goal-bias-c0 15 正对照 1 次）
```
⚠️ **注意口径**：`c0>0` 的臂（E14 那类）**不可能**逐位不变 —— 语义修正就是来改它的。① 只承诺
"两个默认都关"这一条路。

### ② on-policy（门控开着）⇒ `max|Δlogp| = 0.000e+00`

```
--min-count 50 --c0 0.01 --eta-end 0.2 --iter-t 13（2 局 CPU，974 决策）
[onpolicy] 门控开：K=50 p_high=0.9993 | {'open': False, 'covered': False, 'fallback': False,
           't_fb': 29, 'min_n': 0, 'k_min': 50, 'short': 50, 'min_draw': 0} | t_open=None
b. 逐行 batch=1 + 同一份逐局偏置重算 vs logp_old：**max|Δlogp| = 0.000e+00**
（a 整块 vs 逐行 array_equal=True；c 去偏置 5.978；d batch=N 2.384e-07）
```

### ③ 纯函数（`gate`，rc=0）

```
③-a 安全阀 t_fb = round(0.75·(T−1)) = 29；frac=0 ⇒ None
③-b N_j 单调增 ⇒ w_sum 单调减 ⇒ p_eff 单调不增：
     N=0/1/2/5/10/20/50/100/200/500/1000 ⇒ w_sum 0.06→0.0588→…→0.00286、p 0.500→0.495→…→0.0455 ✓
③-c 执行速率极低（每 iter 只 +1 次执行，K=50）⇒ 前 29 个 iter **p 恒等于 p_high=0.5**，
     fallback 在 t=29 起降（0.5000 → 0.0999）✓
③-d 执行速率够（每 iter +5 次执行）⇒ **门控在 t=10 打开**（min hit=50），t_open 那 iter 仍 = p_high，
     之后单调不增、末期 0.048544 ✓
③-e K=0 ⇒ 与加门控之前的公式**逐位相同** ✓
```

### ④ **用 E14 实测数据回放：draw 口径 vs hit 口径**（`cmp-modes`，E14 全 40 iter）

E14 已完成 40 iter（`p_eff` 0.500→0.203 是它**旧口径**的实测）。用它的 `goal_bias_n_chosen` 累加出
hit 口径的 `N_j`，两种口径各跑一遍同一条曲线（`c0=0.06 eps=50 grow=8 η_end=0.2`）：

| t | N_j(hit) 5/9/8 | N_j(draw) 5/9/8 | p_hit(K=50) | p_draw(K=50) |
|---|---|---|---|---|
| 0 | 0 0 0 | 0 0 0 | 0.5000 | 0.5000 |
| 1 | 107 104 4 | 5 6 4 | 0.5000 | 0.5000 |
| 5 | 811 569 29 | 25 20 26 | 0.5000 | 0.5000 |
| 10 | 1941 1670 **32** | 43 39 39 | 0.5000 | 0.5000 |
| 15 | 3643 3051 **39** | 58 47 54 | 0.5000 | 0.5000 |
| 17 | 4274 3636 39 | 65 51 57 | 0.5000 | 0.4729 ← draw 口径门控在此打开 |
| 20 | 5220 4601 39 | 66 56 61 | 0.5000 | 0.3985 |
| 30 | 7910 6656 39 | 76 68 67 | 0.4480 | 0.1983 |
| 39 | 10166 7960 **39** | 83 75 76 | **0.1106** | 0.0934 |
| | | | t_open=**29 (fb)** | t_open=**16** |

**读法（正是用户预期的那件事）**：
```
hit 口径下 SNIPER 的执行次数从 t≈5 起就**卡在 39 不动**（E14 的策略根本升不出 SNIPER）
⇒ min_j N_j 永远 < 50 ⇒ **门控靠 fallback 在 t=29 才放行** ⇒ p 一直保持 0.5000 到 t=29
⇒ "练够再收"：前 3/4 全程满剂量，最后 10 iter 才收（p → 0.11）
draw 口径下 SNIPER 的 draw 计数涨到 76 ⇒ 门控 t=16 就开了 ⇒ p 在 t≈17 就开始掉（t=39 → 0.093）
⇒ **draw 口径会让 p 过早衰减**，正是这次要修的病。
```
（左半张表是 E14 自己的计数；`p_hit` 那列是"如果 E14 当初就用 hit 口径会怎样"的**反事实**，
不是 E14 的实测值 —— E14 的实测 p_eff 是 0.500→0.203，见 §4/E14 文档。）

**自洽模拟**（N 由 p 自己产生；hit 口径下按 `w_j` 分配抽签 ⇒ SNIPER 的 w 恒高、它被抽得最多）：

| 口径 | K=0 | K=50 | K=100 | K=200 |
|---|---|---|---|---|
| hit（E11 计数） | p(39)=0.0275 | **t_open=11**、p(39)=0.0686 | t_open=20、0.0845 | t_open=29(fb)、0.0977 |
| hit（E14 计数） | p(39)=0.0227 | **t_open=8**、p(39)=0.0606 | t_open=15、0.0749 | t_open=29(fb)、0.0972 |
| draw（E11 计数） | p(39)=0.0470 | t_open=10、0.0690 | t_open=19、0.0842 | t_open=29(fb)、0.0982 |

⇒ 关键结论：**在 hit 口径下 SNIPER 的 `w` 恒高 ⇒ 它会被优先抽到** ⇒ 一旦它在某局真的可用，
它的执行次数会**涨得比 draw 口径快**。所以门控是否打开取决于"SNIPER 到底能不能升出来"：
能 ⇒ t≈8-11 自然打开；不能 ⇒ fallback 在 t=29 兜底。两种情况都有定义良好的行为。

### ⑤ 真跑日志（CPU `--collect-only` 2 iter × 2 局，不 update）

```
[train] **A1 ③ 覆盖驱动门控：K=5（min_j N_j < K 时 p 冻结在 p_high=0.9677）**；N_j = 目标 j
        **被真正执行的累计次数**（= jsonl 的 `goal_bias_n_hit`，即该 iter 里目标类被选中的次数、
        两座位合计；不含本 iter）——⚠️ 不是『被抽中』的次数（那个记在 `goal_bias_n_draw`，
        只做诊断/转化率）；安全阀 = round(0.75·(T−1)) = t=1
[train]   A1 退火 t=0/1 | p_eff=0.9677（门控期：冻结在 p_high，不衰减）（C=C0=0.5；
          5:N=0,d=0,w=—,av=1.0000  9:N=0,d=0,w=—,av=0.0188  8:N=0,d=0,w=—,av=0.0041）
          | 门控**未开**（min_j N_j(执行)=0 < K=5，还差 5；对照 min_j N_j(抽中)=0）
[train]   A1 退火 t=1/1 | p_eff=0.9677（C(t)=0.03978 Σw=1.193
          5:N=4,d=0,w=0.2381,av=1.0000  9:N=8,d=1,w=0.122,av=0.0859  8:N=1,d=1,w=0.8333,av=0.0041）
          | **门控打开 t_open=1**（**门控未达标，按 fallback 强制退火**）⇒ anchor=0.0796
```
两行就能看出新口径在干活：**t=1 时 QUICK 被执行了 4 次、但一次也没被抽成目标**（`N=4, d=0`）；
而 SNIPER 只被执行 1 次 ⇒ 它的 `w=0.833` 是三者里最高的（**最该被"补课"的就是它**）。

`jsonl` 新增/改名的键（只在退火/门控开时出现）：

```
goal_bias_n_hit     {"5": 4, "9": 8, "8": 1}        ← **真正算 w/门控的 N**
goal_bias_n_draw    {"5": 0, "9": 1, "8": 1}        ← 只做诊断
goal_bias_hit_rate  {"5": null, "9": 8.0, "8": 1.0} ← 执行/抽中（draw=0 时 null）
goal_bias_gate_min_hit / _min_draw                  ← 门控口径 vs 对照口径（旧 `_gate_min_n` 已删）
```

## 12.5 E16 起跑建议（hit 口径；**取代 §11.9 那一版**）

```
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2
--explore-eps 50 --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0.75
--goal-bias-seat 0 --goal-bias-pool 5,9,8 --goal-bias-table code/test_match/goal_bias_table_a1.json
```

| 参数 | 取值 | 为什么 |
|---|---|---|
| `--goal-bias-min-count` | **50** | 两种世界都成立：SNIPER 能被执行 ⇒ 自洽模拟 t_open=8(E14)/11(E11)；不能 ⇒ fallback t=29 兜底，行为仍是"前 3/4 满剂量、最后 1/4 收"。K=100 会推到 t=15-20（更接近"半程才收"）；K≥200 只能靠 fallback，等于放弃门控信息 |
| `--goal-bias-gate-fallback-frac` | 0.75 | 必须留（hit 口径下 SNIPER 极可能永远不达标）|
| `--goal-bias-c0` | 0.06 | `p_eff(0)=0.5`（与 E11/E14 同起点；`n/ε = 3/50`）|
| `--explore-eps` | 50 | ε 现在表示"**执行次数**的平滑量"。注意它对新口径的含义变了：QUICK/MORTAR 一个 iter 就产出上百次执行 ⇒ `N_j+50` 里 50 立刻变得可忽略；**只有 SNIPER 长期停在 ε 附近** ⇒ ε 实际上在控制"多快把 SNIPER 当成最欠练的目标" |
| `--goal-bias-eta-end` | 0.2 | 与 E14 一致（η 不跟门控走，见 §11.9①）|

⚠️ **`w_j` 只进 `p_eff`、不参与"抽谁"**（⚠️ 这一条**修正了本节最早的错误预期**）：
`w_j = 1/(N_j+ε)` 里 QUICK/MORTAR 的 `N_j` 一上来就是上千、SNIPER 只有几十 ⇒ `w_8/w_5 ≈ 160×`（E16 实测），
**但** `draw()` 里抽哪一个目标是 `rng.integers(len(pool))` **均匀抽** ⇒ `w_j` 只影响"要不要设目标"的总量
`p_eff = Σw/(Σw+C)`，不影响"抽到谁"。
⇒ **"~92% 目标局都会是 SNIPER"没有发生**：E16 实测目标局 5/9/8 = **157/149/138**（≈ 各 1/3）。
（本节最早写的"~92% 是 SNIPER"是错的；E16 的 log `docs/e16_hitgate_k50_20261123.md` 也点了这条。）
若以后真想让 `w_j` 去分配"抽谁"（count-based 目标选择），那是一条**独立的**改动（本版没做）。

---

# 13. **η 也跟门控**（`--goal-bias-gate-eta`，默认 1）

> 2026-11-25。修一处**不对称**：p 有门控（练够才降），η 却从 t=0 就线性降到 `eta_end`
> ⇒ E16 在 `t_open=15` 之前的 15 个 iter 里，"满 p 段"的 η 已经从 1.0 掉到 **0.69**
> （那一段占 E16 全部 `upg_l2` 的 99/136）⇒ **探索量给足了、剂量却提前打折**。

## 13.1 公式（与 p 的 anchor 同一套语义）

```
门控关闭期（t_open 还没定，或 t <= t_open）：  η_eff/η_table ≡ **1.0**（完全不退火）
放行后：u = (t − t_open) / (T−1 − t_open)  ⇒  η_eff/η_table = (1−r)·(1−u) + r      r = --goal-bias-eta-end
```
端点：`t = t_open` ⇒ 1.0（与门控期连续）；`t = T−1` ⇒ `r`。
边界：`T−1 == t_open`（放行就落在最后一个 iter）⇒ 该 iter **直接取 `r`**（不除零）；
`K=0` 或 `--goal-bias-gate-eta 0` ⇒ **走老排程**（从 t=0 就降）—— 后者是 E16 的行为，逐位不变（§13.4③）。

## 13.2 参数与实现位置

| 参数 | 默认 | 语义 |
|---|---|---|
| `--goal-bias-gate-eta` | **1** | 1 ⇒ η 跟门控（门控期恒 1.0，放行后 1.0→`eta_end`）；0 ⇒ 老行为（η 从 t=0 降）。**只在 `K>0` 时有意义** |

| 内容 | 位置（`code/my_ai/az_intent/ppo_v3_train.py`）|
|---|---|
| 纯函数 `goal_bias_eta_scale_gated(t, iters, eta_end, *, t_open)` | 紧随 `goal_bias_eta_scale`（`t_open is None` ⇒ **1.0**，语义是"门控开着但没放行"，**不是**"没有门控"）|
| `self.gate_eta = bool(gate_eta) and self.gate` | `__init__`（`K=0` ⇒ 恒 False ⇒ 老路）|
| `draw()` 里二选一 | `gate_eta` ⇒ `goal_bias_eta_scale_gated(..., t_open=self.t_open)`；否则 `goal_bias_eta_scale(...)` |
| CLI `--goal-bias-gate-eta 0|1` | `--goal-bias-gate-fallback-frac` 之后 |
| 记录 | `jsonl` 的 `goal_bias_gate_eta`（K>0 才出现）+ `summary.goal_bias_gate.gate_eta` + banner/每行日志 |
| 自检 | `code/_goal_anneal_selftest.py gate`（③-f~③-i）、`sim --gate-eta/--force-t-open` |

## 13.3 自检①：默认（K=0）⇒ **逐位不变**

```
HEAD（= 加 η 门控之前）vs 新代码，同 seed 同参数，CPU --collect-only（1 iter × 2 局）
buffer 11 列：11/11 逐位相同（1010 行）
policy_state：28/28 张量逐位相同
train.jsonl ：91 个训练数值字段，不同 0 个
⇒ ✅ 全部逐位相同
```

## 13.4 自检②③④

**② 纯函数（`gate` 的 ③-f~③-i，rc=0）**

```
③-f t_open=15, r=0.2：门控关闭期 t<=t_open 的 16 个 t **全 = 1.0** ✓；放行后单调不增 ✓；末期 = 0.2 ✓
     η 乘子 t=15/16/20/30/39 = 1.0000 / 0.9667 / 0.8333 / 0.5000 / 0.2000
     （对照 老排程同点        = 0.6923 / 0.6718 / 0.5897 / 0.3846 / 0.2000）
③-g 门控**还没放行**（t_open=None）⇒ 40 个 t 的 η 乘子全 = 1.0 ✓
③-h 边界 t_open = T−1 = 39 ⇒ 前 39 个 t 全 = 1.0、t=39 = 0.2（**直接取 eta_end，不除零**）✓
③-i `--goal-bias-gate-eta 0`（或 K=0）⇒ 与 `t_open=0` 的 gated 版**逐位相同** ✓（= 老排程）
```

**③ 关键对照：`--goal-bias-gate-eta 0` 与当前 HEAD **逐位相同**（E18/E19 的单变量前提）**

```
# K>0 的臂（c0=0.5, eta_end=0.3, K=5, 1 iter × 2 局，CPU --collect-only）
A = HEAD 的代码（没有这个开关）                  → ga_head
B = 新代码 + `--goal-bias-gate-eta 0`            → ga_new
cmp-run：buffer 11 列 11/11 逐位相同；policy_state 28/28 张量逐位相同；
         train.jsonl 共有数值字段 **129 个，不同 0 个**
         （B 多一个键 `goal_bias_gate_eta`：布尔配置回显，非训练数值）
⇒ ✅ 行为逐位相同
```

**④ E16 实测回放（`t_open=15`）**——`sim --source training_history/ppo_v3_e16_hitgate_k50 --min-count 50 --gate-fallback-frac 0 --gate-eta 1`：

先说**校验**：模拟器用 E16 的真实计数重算出的 `p_eff` 与 E16 自己的 `train.jsonl` **逐 iter 相同**
（t=16 0.4747 / t=20 0.3659 / t=30 0.1832 / t=39 0.0923），`t_open=15`、`anchor=0.1737` 也与 E16 的
`summary.json` 一致 ⇒ 下面这张表的 p 列不是"新算的"，是 **E16 的实测值**；η 列才是"如果当初 gate-eta=1"。

| t | min_j N_j(hit) | 门控 | **p_eff（E16 实测）** | **η_eff/η_table（新）** | η（E16 实际=老排程） | dose=p·η（新 / 老）|
|---|---|---|---|---|---|---|
| 0 | 0 | 关 | 0.5000 | **1.0000** | 1.0000 | 0.5000 / 0.5000 |
| 5 | 26 | 关 | 0.5000 | **1.0000** | 0.8974 | 0.5000 / 0.4487 |
| 10 | 34 | 关 | 0.5000 | **1.0000** | 0.7949 | 0.5000 / 0.3974 |
| **15** | 53 | **开** | 0.5000 | **1.0000** | 0.6923 | 0.5000 / 0.3462 |
| 16 | 54 | 开 | 0.4747 | 0.9667 | 0.6718 | 0.4589 / 0.3189 |
| 20 | 64 | 开 | 0.3659 | 0.8333 | 0.5897 | 0.3049 / 0.2158 |
| 25 | 70 | 开 | 0.2603 | 0.6667 | 0.4872 | 0.1735 / 0.1268 |
| 30 | 71 | 开 | 0.1832 | 0.5000 | 0.3846 | 0.0916 / 0.0705 |
| 35 | 71 | 开 | 0.1262 | 0.3333 | 0.2821 | 0.0421 / 0.0356 |
| **39** | 71 | 开 | 0.0923 | **0.2000** | 0.2000 | 0.0185 / 0.0185 |
| 合计 | | | | | | **Σp·η = 12.011 / 9.684（+24.0%）** |

读法：**门控关闭的 15 个 iter 里 η 从 0.856（均值）变成 1.000**（满剂量），
放行后仍按同一套端点收到 0.2；整段"偏置暴露量" `Σ p·η` 从 **9.684 → 12.011（+24%）**，
而且**增量全部落在 t≤20 的"高 p 段"**（t=20 那一 iter +41%）。p 轨迹**完全不动**
（门控的 `min_j N_j` 只看 hit，与 η 无关）。

自洽模拟（N 由 p 自己产生、抽签均匀）：K=50 ⇒ t_open=19，p(t=0/10/20/30/39) = 0.500/0.500/0.467/0.208/0.089。

## 13.5 E19 建议（= E16 + 只改一个开关）

```bash
bash code/run_logged.sh e19_gate_eta env AZAI_PPO_V3_POS_MAX_MS=2000 \
  D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8 \
  --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 \
  --goal-bias-gate-eta 1 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e19_gate_eta
```
与 E16 **只差** `--goal-bias-gate-eta 1`（E16 跑在 `150431c`，那时还没有这个开关
⇒ 它的行为等价于 `gate-eta 0`）⇒ 干净的单变量：**"η 跟不跟门控"**。

预期（§13.4 的表）：`p_eff`/`min_j N_j`/`goal_bias_group_cnt` **逐 iter 应完全复现 E16**
（同样的 seed/参数/门控），只有 `goal_bias_eta_scale` 与 `goal_bias_eta_eff` 变。
⇒ **这条臂的读法**：如果"高剂量期延长"有用，`upg_l2` 应 ≥ E16 的 136（尤其 iter 0-15 那 99 个），
且 `upg_sniper` / L2 可用率窗口应更宽；镜像 vs E8b 的 Δhp 应不比 E16（−0.69±1.86）更差。
⚠️ 若 `goal_bias_p_eff` 与 E16 有任何一位不同 ⇒ **说明代码在默认路径上被动过**，先停下查（那是 bug，不是结果）。

---

# 14. **低频动作奖励也有覆盖门控 + 达标后退火**（M53 `--explore-beta`，2026-11-25）

## 14.1 为什么：两阶段分工（用户的理由）

```
阶段一（goal-bias + 逐局 logit 偏置，K₁=50）：解决「**能不能放出来**」
  —— 已由 E16 完成：SNIPER 被执行 **71 次**（E11 是 85/E14 39），`upg_l2` 136（E14 70 / E15 74）
  —— 期**满剂量**：门控关闭期 η ≡ 1.0（§13）

阶段二（低频动作奖励 `--explore-beta`，**K₂ 更高**）：解决「**能不能学进去**」
  —— "出现过" ≠ "稳定被选"：policy gradient 把一条新行为内化需要**多得多的样本**
  —— 所以 **K₂ 之前 β 必须满剂量**；达标后才衰减到 0
  —— 否则部署策略是在优化「探索奖金」而不是真实回报（β 是加在 reward 上的外部项）
```
⇒ 与 §11/§13 完全同构的三个量：**关哪个 iter 才放行**（K₂）、**放行前满剂量**、**放行后线性收到 0**。
唯一的区别是"被门控的量"从 `p_eff`（选不选目标）/`η`（偏置多强）变成 **β**（奖励项多强）。

## 14.2 公式与边界

```
门控关闭期（t_open 还没定，或 t <= t_open）：  β_eff ≡ β0（**不退火**）
放行后：u = (t − t_open)/(T−1 − t_open)  ⇒  β_eff = β0 + (β_end − β0)·u     ← **线性**（能落到 0）
```
* `t_open = T−1` ⇒ 该 iter **直接取 β_end**（不除零）；`t = T−1` 恒**精确**等于 β_end。
* `--explore-beta-end` 为 `None`（或不等于 β0 且没给）⇒ 恒 β0（没有"降"这回事）。
* **`β_end = 0` 只有这条线性路径能到**：老的几何插值 `β0·(β_end/β0)^{t/(T−1)}` 到 0 会除零
  ⇒ `main()` 里**提前拒绝**这个组合（否则会在第 1 个 iter 才炸）。
* 关卡：`--explore-beta-gate-eta-scale 0`（**默认**）⇒ 走老路径（`explore_beta_at`，几何、从 t=0 就降）
  ⇒ **与改动前逐位相同**，即使 K2>0（门控值仍逐 iter 记进 jsonl 供对照，日志会打一行警告）。
* 门控**没有安全阀**（用户没要求）：若关注集合里有一类永远不涨，β 全程不退火。⚠️ 见 §14.5 的风险提示。

⚠️ **两条"衰减"必须分清**（用户点名）：
```
f(N_i) = 1/(N_i+ε)   ← **内在**衰减：计数涨 ⇒ 差值 ~1/N̄ 自然变小（机制自带）
β(t)                 ← **外部**衰减：这条奖励通道整体关灯（我们加的），保证末期策略不被奖金污染
```
两者正交：`r_aux = β·(f(N_i) − mean f)`。本文档里"β 退火"永远指**外部**那条。

## 14.3 参数（3 个，默认全关 ⇒ 逐位不变）

| 参数 | 默认 | 语义 |
|---|---|---|
| `--explore-beta-gate-min-count` | **0** | K₂；>0 启用门控（需要 `--explore-beta > 0`，否则 `SystemExit`）|
| `--explore-focus-classes` | **""** | 门控关注的类集合（如 `1,5,9,8,17`）；**空 = 全部 24 类**（⚠️ 只要有一类结构性不可达就永不达标）|
| `--explore-beta-gate-eta-scale` | **0** | 0 = β **不**跟门控（老行为，逐位不变）；1 = 跟（门控期 β≡β0、放行后线性降到 `--explore-beta-end`）|
| `--explore-beta-end`（**已存在**，复用）| None | 放行后的末端 β；门控线性路径允许 **0** |

**`N_j` 的口径**：门控用 `ExploreCounter.counts`（按类累计**被选中**的次数 = 与 §12 的 hit 口径**同一套**），
在 `--explore-focus-classes` 上取 `min`。这与 goal-bias 门控的 `min_j N_j(hit)` 完全一致（同一个量、同一时刻：
本 iter 的 `apply()` 之前）。

## 14.4 实现位置（`code/my_ai/az_intent/ppo_v3_train.py`）

| 内容 | 位置 |
|---|---|
| 纯函数 `explore_beta_at_gated(beta0, beta_end, t, iters, *, t_open)` | 紧随 `explore_beta_at` |
| 纯函数 `explore_beta_gate_min(counts, slots)` / `parse_focus_classes(spec, macro)` | 同上 |
| 3 个 CLI 参数 | `--explore-beta-end` 之后 |
| 门控状态与判定 + β 二选一 | 训练循环里 `explore_rec` 块开头（`_ex_t_open` 在循环外初始化、一旦放行锁死）|
| 逐 iter 读数 | `explore_rec` 里 5 个 `explore_beta_gate_*` 键（K2=0 ⇒ 不出现）+ 一行 `explore 门控:` 日志 |
| `summary.explore_beta_gate{...}` | 汇总段（K2=0 ⇒ 键集合不变）|
| 两处早失败 | `K2>0 且 β=0`、`β_end=0 但没走门控线性路径` |
| 自检 | `code/_goal_anneal_selftest.py explore-beta`（逻辑单测 + β_eff 表）|

## 14.5 自检

### ① 默认（K2=0）⇒ 逐位不变
```
HEAD（加门控之前）vs 新代码，CPU --collect-only（1 iter × 2 局，β=0 ⇒ 整块不执行）
buffer 11 列：11/11 逐位相同 | policy_state：28/28 张量逐位相同 | jsonl：91 个数值字段，不同 0 个
⇒ ✅ 全部逐位相同
```

### ② 逻辑单测（`explore-beta`，rc=0；β0=0.02, β_end=0, T=40）
```
门控未放行（t_open=None）⇒ 40 个 t 全 = β0 ✓
t_open=20 ⇒ t<=20 全 = β0 ✓；放行后单调不增 ✓；末期 = 0（= β_end ✓）
   β_eff(t) t=0/10/20/21/30/39 = 0.02 / 0.02 / 0.02 / 0.018947 / 0.0094737 / 0
边界 t_open=T−1=39 ⇒ 前 39 个 t 全 = β0 ✓、t=39 = 0（不除零）✓
`min_j N_j`：关注 {1,5,9,8,17} ⇒ 60（类 8）；空集合（全部 24 类）⇒ **0 ⇒ 永不达标** ✓（这条正是空默认的陷阱）
```

### ③ `--explore-beta-gate-eta-scale 0` ⇒ 与当前 HEAD 逐位相同（E20 的对照前提）
```
K2=50 + 关注 1,5,9,8,17 + scale 0 vs HEAD（同 seed/参数，β0=0.02 β_end=0.001，1 iter × 2 局）
buffer 11 列 11/11 逐位相同（含 **reward** 列 —— β 一样 ⇒ r_aux 一样）
policy_state 28/28 张量逐位相同 | jsonl 共有数值字段 **102 个，不同 0 个**
B 独有键（只读）：explore_beta_gate_k / _min / _n_focus / _open / _t_open
⇒ ✅ 行为逐位相同
```

### ④ β_eff(t) 表（关注集合 `1,5,9,8,17`，min_j N_j 取 **E16 的真实逐类被执行次数**）

`min_j N_j` 的轨迹（累计、不含本 iter）：**t=0:0 / 10:34 / 20:64 / 30:71 / 39:71**
（被 SNIPER 卡住：E16 里类 8 从 t≈5 起饱和在 **71**）⇒ `K2=50 ⇒ t_open=15`。

| t | min_j N_j | 门控 | **β_eff（gated 线性，β_end=0）** | β_eff（gated，β_end=0.001） | β_eff（老路径几何，β_end=0.001）|
|---|---|---|---|---|---|
| 0 | 0 | 关 | **0.02** | **0.02** | 0.02 |
| 10 | 34 | 关 | **0.02** | **0.02** | 0.00928 |
| 20 | 64 | 开 | **0.01583** | **0.01604** | 0.00430 |
| 30 | 71 | 开 | **0.0075** | **0.00813** | 0.00200 |
| 39 | 71 | 开 | **0** | **0.001** | 0.001 |

读法：老路径在 t=10 就把 β 砍到 46%（"高 p 段"里剂量已在掉），**门控版把满剂量 β0 一直给到 t=15**
（与 K₁ 放行同刻），之后 24 个 iter 线性收到 0。
（β_end=0 是老路径**做不到**的：几何插值到 0 会除零 ⇒ 表里那两列 n/a / 用 0.001 代替。）

## 14.6 E20 建议（`(K2, β_end)`）

```
--explore-beta 0.02 --explore-beta-end 0                       # β0=0.02（先看 Σ|r_aux|/Σ|r_true| ≤ 5%）
--explore-beta-gate-min-count 60 --explore-focus-classes 1,5,9,8,17 \
--explore-beta-gate-eta-scale 1
```
**取 `K2=60`、`β_end=0`**，理由：
* **K2 必须 > K₁=50**（阶段二要在阶段一之后），但**不能超过 SNIPER 的饱和点**：E16 里 `hit_8` 从 t≈5 起
  卡在 **71** 不动 ⇒ `K2 > 71` 在 E16 的轨迹上**永不达标** ⇒ β 全程不退火（"部署时还在优化奖金"，
  正是这条改动要避免的事）。`K2=60` 在 E16 计数下 **t_open≈19-20**（t=20 时 min=64），
  仍然明显晚于 K₁ 的 15，留出 20 个 iter 的"高 p + 满 β"重叠期。
* `β_end=0`：末期必须**完全关灯**（否则最终策略仍带奖金偏置）；只有门控线性路径能做到 ⇒
  必须同时给 `--explore-beta-gate-eta-scale 1`。
* ⚠️ **必须监控** `explore_beta_gate_min`：E20 的轨迹与 E16 不同（有奖励项），若它在 t≈30 还 < 60，
  那就是"永远不退火"的预兆 ⇒ 下一臂把 K2 降到 50，或把类 8 从关注集合里去掉换来一个可控的 K2。
* 若想要"K2 高得多"：只能把 SNIPER 移出关注集合（`1,5,9,17` 都到几百上千），取 `K2=500`
  ⇒ 门控语义变成"常用动作也都练够了"，**不再保证 SNIPER 内化** —— 这是一条需要明说的取舍。

---

## 15. **完整形式**：所有机制都是 `(N_i, t)` 的函数（用户要求写清）

### 15.1 符号
```
t        = 当前 iter 序号（0 … T−1），T = --iters
N_i      = **类 i 被真正执行（被选中）的累计次数**，**每类独立**（与 ExploreCounter 同源、本 iter 采样前读）
S        = 作用集合（scope）；默认 SCOPE = `available_classes`（可用类）
ε₁       = `--explore-eps`（**goal-bias 的 w 用**，默认 50）
ε₂       = `--explore-beta-eps`（**奖励的 f 用**，默认 = ε₁）
K₁       = `--goal-bias-min-count`（阶段一阈值，默认 50）
K_f      = `--explore-f-shift`（**f 的平移阈值**，主方案，默认 0）
K₂       = `--explore-beta-gate-min-count`（阶段二阈值，默认 150）
t_open1  = 阶段一放行时刻 = 最早的 t 使 `min_{i∈pool} N_i ≥ K₁`（否则 None/`fallback`）
t_open2  = 阶段二放行时刻 = 最早的 t 使 `min_{i∈focus} N_i ≥ K₂`
```

### 15.2 阶段一（目标条件探索 + **logit 偏置**）—— `p` 与 `η` 都是 `(N, t)` 的二元函数
```
(A) 目标抽样权重（**每类独立**）：
      w_i(t) = 1 / ( N_i(t) + ε₁ )
(B) "不设目标"的权重（只依赖 t）：
      C(t) = C0 · grow^( t / (T−1) )                       # C0=--goal-bias-c0, grow=--goal-bias-c-grow
(C) 探索概率（**同时依赖 N 与 t**）：
      若 门控启用 (K₁>0) 且 min_{i∈pool} N_i < K₁ ： p_eff(t) = p_high = Σw/(Σw + C0)   # 冻结
      否则（含 t ≥ t_open1，用 anchor 保证开门无跳变）：
          p_eff(t) = Σ_i w_i(t_open1) / ( Σ_i w_i(t_open1) + C(t)·anchor )
          其中 anchor = Σw(t_open1) / Σw(0)                # ⇒ p_eff(t_open1) = p_high，精确
      不使用门控（K₁=0）时： p_eff(t) = Σ_i w_i(t) / ( Σ_i w_i(t) + C(t) )
(D) 偏置幅度（**依赖 t，不依赖 N**）：
      门控关闭期（t ≤ t_open1）： η_eff(t) ≡ η_table
      放行后：                  η_eff(t) = η_table · [ (1−r)·(1 − u) + r ] ,  u = (t − t_open1)/(T−1−t_open1)
                                r = `--goal-bias-eta-end`（默认 0.2）
      不使用门控时：            η_eff(t) = η_table · [ (1−r)(1 − t/(T−1)) + r ]
(E) 实际施加的偏置（向量）：
      class_logits += η_eff(t) · v_j / ‖v_j‖            # j = 本局目标；v_j = B 的第 j 列（含负权重）

⇒ 结论：**p 是 (N, t) 的二元函数；η 只依赖 t**（"η 不跟 N 走"是有意的，见 §8.6）
```

### 15.3 阶段二（低频动作奖励）—— `f` 只依赖 `N_i`，`β` 只依赖 `t`，**合起来是 `(N_i, t)` 的二元函数**
```
(F) 每类的内在价值（**主方案：带平移阈值 K_f**）：
      f_i(t) = 1 / ( max(0, N_i(t) − K_f) + ε₂ )
      ⇒ N_i ≤ K_f 时 f_i ≡ 1/ε₂（**恒定最大**）
      ⇒ N_i > K_f 时 f_i = 1/(N_i − K_f + ε₂)
      （K_f = 0 ⇒ 退化成现行 f_i = 1/(N_i + ε₂)）
(G) 剂量系数（**只依赖 t**）：
      门控关闭期（t ≤ t_open2）： β_eff(t) ≡ β0
      放行后：                  β_eff(t) = β0 · [ (1 − u) ] + β_end · u ,  u = (t − t_open2)/(T−1−t_open2)
      （β_end = `--explore-beta-end`，建议 0）
(H) 每一步的辅助奖励（**同时依赖 N 与 t**）：
      r_aux(i, t) = β_eff(t) · ( f_i(t) − mean_{j∈S} f_j(t) )
      reward_buf(i,t) = r_env + aux_lam·q_center + r_aux(i,t)      # 就地写进 buffer 的 reward 列
(I) 有效剂量（用于监控/标定）：
      dose(t) = Σ|r_aux| / Σ|r_true|              # 目标：跨 iter **中位数** 落 10–25%
      ⇒ **必须报中位数/最低值**，不许只看 iter0（历史上就是只看 iter0 才误判 β=4 达标）

⇒ 结论：**r_aux 是 (N_i, t) 的二元函数**；其中"每类独立"的 N_i 是核心 —— 不能实现成共享计数
```

### 15.4 一眼看清"谁依赖什么"

| 量 | 依赖 `N_i` | 依赖 `t` | 备注 |
|---|---|---|---|
| `w_i`（抽谁）| ✅ 每类独立 | ❌ | `1/(N_i+ε₁)` |
| `C(t)`（不设目标）| ❌ | ✅ | `C0·grow^(t/(T−1))` |
| `p_eff` | ✅（经 Σw）| ✅（经 C）| **二元** |
| `η_eff` | ❌ | ✅ | 设计如此（避免"计数衰减"重演 inv_cum 的 1-iter 塌）|
| `f_i` | ✅ 每类独立 | ❌ | `1/(max(0,N_i−K_f)+ε₂)` |
| `β_eff` | ❌ | ✅ | 门控 + 线性退火 |
| `r_aux` | ✅ | ✅ | **二元**，`β_eff·(f_i − mean f)` |

### 15.5 两条**易混淆点**（写死在这里，防以后再错）
```
① **ε 有两个**：ε₁ 给 goal-bias 的 w（量级 50，因为 N 是上千级），ε₂ 给奖励的 f（量级 0.2，因为要保留 1/N 的差）
   ⇒ 混用会让其中一方彻底失效（§12 的 R2 就是三处混用）
② **"β 门控"不等于"剂量恒定"**：剂量 = β·Δf，Δf 随 N 塌 ⇒ 只有 `f` 也带阈值（K_f）时剂量才真的恒定
   ⇒ 这就是 `--explore-f-shift` 存在的原因（§13/§14 的 R1）
```

