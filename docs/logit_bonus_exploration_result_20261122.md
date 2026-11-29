# 变体 B：把计数探索 `f(N)` 从**奖励**搬到 **class_logits** —— 实现、自检、λ 标定、口径选型（2026-11-23）

> 用户背景：`ppo_v3_e6b_scratch_explore_b010`（`--explore-beta 0.1`，把 `f(N)` 加在**奖励**上）
> **探索项几乎没效果** ⇒ 停掉它，改做"把 `f(N_j)` 加到 `class_logits`"。
> 设计：`docs/plan_logit_bonus_exploration_20261122.md`（变体 B；本次补了 §9「实现决定」）。
> 代码：`code/my_ai/az_intent/{ppo_v3.py, ppo_v3_collect.py, ppo_v3_train.py}`
> 自检：`selftest_logit_bonus.py`（三个子命令）；标定：`calibrate_logit_bonus_f.py`；判定：`analyze_logit_bonus.py`

**一句话结论**

```
①（机制）**技术上完全生效**：λ=0 逐位不变（10 列/行级）+ on-policy 逐位一致（max|Δlogp|=0.000e+00）
   —— 三种口径（inv_cum / share / share+单边）都过了这两条自检。
②（口径）`f(x)=1/(x+ε)` 用**累计计数**时跨 6 个数量级（5 → 7e-7）⇒ **偏置 ≈ λ/N**
   ⇒ λ=200 只推得动 N ≲ 10³ 的类（EMP +2.8、UP_BASE_SPEED +1.4、UP_BASE_ANT +1.2 logits），
     而**四个真正被选的升级类 N 已在 10³–10⁴** ⇒ 只拿 **±0.03 logits**，其中
     **UP_QUICK / UP_MORTAR / UP_PRODUCER_FAST 连符号都是负的**（同一条可用集里 EVASION/DEFLECTOR 更"冷"）。
   要推 UP_HEAVY 到 +2.5 需要 λ≈**2.35e4**，那时 EMP 会被抬 **+340** logits（硬强制、数据退化）。
⇒ 结论**不是"logit 偏置没用"，而是"累计计数的 1/N 不是一个可用的 logit 尺度"**。
③（修法，已实现并标定）换成**份额口径** `f_j = −N_j/ΣN`（`--logit-bonus-f share`，现为默认）：
   4 个升级类与 EMP **同量级可比** ⇒ λ=15/20/25 分别给 **+1.56/+2.14/+2.61 logits**，
   且**与"跑了多少步"无关**（不会像 1/N 那样自己退火到 0）。
④（再加一个开关）`--logit-bonus-one-sided 1`：中心化后 `max(0,·)` ⇒ **只抬不压**。
   双边版在 share+λ=25 下会把 **HOLD 压 −8.98 logits**，那是"抬冷门"和"猛压 HOLD"两件事混在一起；
   单边版把 HOLD 裁成 **0.000**，而 4 个升级类的正偏置**数值不变**（仍 +2.5~2.7）。
```

### 口径三选一的**直接证据**（同一份计数 + 同一份真实 `avail_mask` 样本；λ 的线性外推）

| cls | 名称 | 份额 | `inv_cum` λ=1 | `share` λ=1 | `share`+单边 λ=1 | λ=25 双边 | λ=25 单边 | 抬到 +2.5 需要的 λ（share）|
|---|---|---|---|---|---|---|---|---|
| 1 | UP_HEAVY | 0.116% | +0.000106 | +0.1069 | +0.1069 | **+2.67** | **+2.67** | 23 |
| 5 | UP_QUICK | 0.352% | −0.000140 | +0.1045 | +0.1045 | +2.61 | +2.61 | 24 |
| 9 | UP_MORTAR | 0.368% | −0.000146 | +0.1043 | +0.1043 | +2.61 | +2.61 | 24 |
| 13 | UP_PRODUCER_FAST | 0.686% | −0.000199 | +0.1012 | +0.1012 | +2.53 | +2.53 | 25 |
| 18 | EMP | 0.003% | +0.013952 | +0.1331 | +0.1331 | +3.33 | +3.33 | 19 |
| 23 | HOLD | 57.9% | −0.000257 | **−0.3592** | **0.0000** | **−8.98** | **0.00** | — |
| 0 | BUILD_BASIC | 18.8% | −0.000282 | +0.0138 | +0.0392 | +0.34 | **+0.98** | 64 |
| 16 | DOWNGRADE | 19.1% | −0.000157 | +0.0131 | +0.0635 | +0.33 | **+1.59** | 39 |
| 17 | LIGHTNING | 2.43% | −0.000451 | +0.1173 | +0.1173 | +2.93 | +2.93 | 21 |

⚠️ **单边的副作用（必须写进结论）**：单边 **不等于"只有冷门类被抬"**。BUILD/DOWN 的份额（19%）
低于"可用集均值"（被 HOLD 的 57.9% 拉高）⇒ 它们在某些行本来就有正偏置、被保留 ⇒
单边后反而从 +0.014 涨到 **+0.039 / +0.064**（λ=25 ⇒ BUILD **+0.98**、DOWN **+1.59**）。
若要**严格只抬 4 个升级类 + EMP**，还需一层"share < 阈值才施加"的白名单（未实现，见 §7）。

---

## 0. 环境与纪律

```
GPU = RTX 5060 Laptop 8 GB；python = D:/anaconda3/envs/pytorch-gpu/python.exe
起臂前 python 进程数 = 2（≤6 ✓）；热启两臂**串行**（用户要求，防内存/进程超限）
A 臂起跑时的池子日志：`[collect] ResidentPool: workers=8（python 进程 3 个，预算 13）建池 3.9s`
⚠️ **本轮没有跑完的 A/B**：热启的那条臂被用户/父 agent 判定"热启动测不出探索效果"而在 iter 17 停下
   （见 §5.1）；在线三条臂（E8/E8b/E9，**从零**）由另一个 agent 起跑，本文只做**机制 + 自检 + 标定 + 选型**。
```

---

## 1. 任务①：E6b（奖励版探索）停止存档

### 1.1 怎么停的
```
PID 17584 = `code/my_ai/az_intent/ppo_v3_train.py ... --explore-beta 0.1 ... --out-dir training_history/ppo_v3_e6b_scratch_explore_b010`
（按"命令行含 ppo_v3_train + 目标 out-dir"挑出；它的 8 个 multiprocessing worker = 27888/38048/38068/31160/40996/38860/49168/3432）
操作：先 Stop-Process 主进程 → 再按 PID 清掉 8 个 worker（**只停这一臂**；另一臂 E6a 早已停）
目录改名：ppo_v3_e6b_scratch_explore_b010 → **ppo_v3_e6b_scratch_explore_b010_stopped**（数据全留，不删）
```

### 1.2 停在第几 iter
```
`train.jsonl` 共 **44 条**记录 = iter **0..43**（第 44 个 iter 的 update 已写完、iter0040.pt 已落盘）
⇒ **E6b 停在 iter 43**（不是 44：iter 编号从 0 起）。停的时刻 2026-11-23 21:41:33。
产物：train.jsonl(44) / iter0010,0020,0030,0040.pt / explore_counts.csv / explore_bonus.csv
```

### 1.3 奖励版探索**为什么无效**：一行数字
```
iter 43 的 `explore_over_r` = Σ|r_aux| / Σ|r_true| = **3.83e-05**（0.0038%）
iter 43 的 `explore_r_aux_abs_mean` = 6.27e-06 HP（环境奖励的 |r| 均值 = 5.50 HP）
⇒ 奖励扰动比真实奖励小 **4~5 个数量级** ⇒ 再叠上 batch 级优势归一化（`ppo_v3.py:728-729`）之后
  它在梯度里的贡献可以忽略 ⇒ **"几乎没效果"是必然的，不是调参问题**
```
而且它是**越跑越弱**（不是恒定小）：

| iter | 0 | 1 | 10 | 20 | 30 | 43 |
|---|---|---|---|---|---|---|
| 有效 β（几何衰减）| 0.100 | 0.0977 | 0.0794 | 0.0630 | 0.0500 | 0.0370 |
| `explore_over_r`（Σ\|r_aux\|/Σ\|r_true\|）| 2.41e-03 | 1.38e-04 | 1.07e-04 | 9.91e-05 | 4.96e-05 | **3.83e-05** |
| `r_aux` 的 \|均值\|（HP）| 6.8e-04 | 3.9e-05 | 2.4e-05 | 1.7e-05 | 8.3e-06 | **6.3e-06** |

⇒ `f=1/(N+ε)` 随累计计数衰减，而**奖励的尺度是固定的 HP** ⇒ 探索项从第 0 iter 起就只有 0.24%，
到 iter 43 只剩 0.0038%（弱了 63 倍）。**这就是"奖励整形压不过价值差"的量化版**。

### 1.4 类曲线（E6b vs E6a，同 iter）
`UP%` = 类 1/5/9/13 的份额合计；`LIGHT%` = 类 17；`DOWN%` = 类 16；`HOLD%` = 类 23。

| iter | 量 | E6a（无探索） | E6b（β=0.1 奖励版） | Δ(E6b−E6a) |
|---|---|---|---|---|
| 0 | 决策数 / HOLD% / DOWN% / BUILD% | 16136 / 35.07 / 30.04 / 29.07 | 16136 / 35.07 / 30.04 / 29.07 | **rollout 侧逐字段相同**（同权重同 seed）|
| 0 | UP% / LIGHT% | 1.78 / 0.087 | 1.78 / 0.087 | 0 / 0 |
| 0 | entropy / ratio_p99（**update 侧**）| 0.7979 / 1.2653 | 0.7979 / 1.2642 | −0.0001 / −0.0011（r_aux 进了 reward ⇒ 梯度不同）|
| 10 | HOLD% | 34.75 | 45.72 | **+10.97** |
| 10 | DOWN% / BUILD% | 30.75 / — | 24.91 / — | −5.84 |
| 20 | HOLD% | 50.20 | 53.98 | +3.78 |
| 20 | UP_QUICK% / UP_MORTAR% | 0.538 / 0.789 | 0.783 / 0.805 | +0.245 / +0.016 |
| 30 | HOLD% | 62.95 | 50.45 | **−12.50** |
| 30 | BUILD/局 | 157.6 | 200.0 | **+42.4** |
| 40 | HOLD% | 64.94 | 48.68 | −16.26 |
| 40 | entropy | 0.663 | 0.802 | +0.139 |
| 43 | HOLD% | 62.08 | 54.10 | −7.98 |
| 43 | UP% (1/5/9/13) | 1.00 (0.087/0.264/0.078/0.565) | 1.59 (0.086/0.706/0.511/0.291) | +0.59 |
| 43 | LIGHT% | 2.625 | 2.535 | −0.089 |
| 43 | BUILD% / DOWN% | 17.23 / 17.07 | 20.62 / 21.13 | +3.40 / +4.06 |
| 43 | coins_p90 | 114.54 | 113.28 | −1.26 |

**读法（重要）**：两臂**只在 iter 0 相同**，之后 `r_aux` 改变了 reward ⇒ 回报/优势变化 ⇒ 策略漂移
⇒ 轨迹**混沌分岔**。上表的 Δ 在 iter 10/30/40 之间**正负翻转**（HOLD% 从 +10.97 到 −16.26），
**没有任何单调趋势** ⇒ 这些差异**不能归因于探索项**，只能算"两条独立轨迹的噪声"。
同一 iter 的 Σ|r_aux|/Σ|r_true| = 3.8e-05 才是"机制本身无效"的直接证据。

---

## 2. 任务②：实现（变体 B，默认关、逐位不变）

### 2.1 施加点与"唯一真源"
```
偏置  bias_j(row) = λ·[ f_j − mean_{j∈SCOPE} f_j ]        （f 的口径见 §4.5/4.6）
      one_sided ⇒ 再套一层 max(0, ·)
施加在 `masked_log_softmax(logits + bias, avail_mask)` **之前**（mask 之前加偏置，mask 之后归一化）
```
* **单一实现**：`ppo_v3_collect.logit_bias_rows(f_frozen, avail_mask, lam, scope, one_sided)` → `(n,M) float32`。
  **rollout（worker 进程）与 update（主进程）字面上调同一个函数**，输入是同一份 `f`（float64）
  和同一份 `avail_mask`（buffer 的那一列）⇒ 输出逐位相同。这比"两边各写一遍、靠人保证一致"强一个量级。
* **冻结的是 `f`，不是偏置向量**：每 iter 开始时用"上一 iter 结束时的全局累计计数"算一次 `f`（24 维 float64）；
  该 iter 内逐 row 的偏置由 `(f, 该 row 的 avail_mask, λ, scope, one_sided)` **确定性**决定。
  所以**不需要**把偏置存进 buffer（buffer 仍是 11 列），也不需要改 ckpt。

### 2.2 计数从哪来（与奖励版的关键差别）
```
奖励版（M53）：逐 step 累加 N（因为 r_aux 要逐 step 的值）
logit 版：**每 iter 一次就够**（f 冻结）⇒ 直接累加 buffer 的 `class_hist`（24 维）⇒ `LogitBonusController.add_hist`
⇒ 便宜（无逐 step 循环），且"每 iter 冻结一次"这条硬约束**自动成立**
初值：`--logit-bonus-counts-from-jsonl <train.jsonl>`（可选）把该跑所有 iter 的 class_hist 求和当 N 初值。
  不给 ⇒ **ΣN=0 ⇒ 第 0 iter 的 f 全 0 ⇒ 中心化后偏置恒为 0**（两种口径都一样：第 0 iter 等于 λ=0）。
  已废的 E7a 热启臂用了 E6a 的 80 iter（ΣN=2,346,718）作初值 ⇒ 第 0 iter 的偏置就已经是稳态量级。
```

### 2.3 反"静默退化"（四条都 raise，不是警告）
```
① `buf.logit_bonus_active` 标记（采集时施加了偏置就置 True）与 `update(logit_bonus=...)` **必须一致**
   ⇒ 一边有一边没有 = raise（否则 `logp_old` 带偏置、重算不带 ⇒ ratio@epoch0 从 1 变成 e^{偏置}）
② `buf.logit_bonus_sig = (λ, scope, one_sided)` —— rollout 时记下，update 时**逐项比对**，
   任一不同就 raise（改 λ 忘了改一侧 = 最隐蔽的那种退化）
③ `epoch0_ratio_dev` 用的**子样本 buffer 会继承标记与签名**（否则 B1 回归检查自己会踩这条 raise）
④ 参数校验：λ≥0、ε∈[0.05,1.0]、scope∈(all,available)、f∈(share,inv_cum)、len(f)==M、
   `update` 拒收 λ==0 的零偏置
```

### 2.4 λ=0 时"整块不执行"的边界
```
λ==0 ⇒ 不建 `LogitBonusController`（一个 24 维向量都不分配）⇒
  · job 元组**仍是 5 元组**（不是"多一个 None 占位"）⇒ worker 侧 `_unpack_job` 走老分支
  · rollout 的 `if lb is not None:` 恒不执行 · update 的 `logit_bonus=None` ⇒ `bias_all=None`
  · train.jsonl 的键集合不变（`lb_rec` 是空 dict）· summary.json 不加键
```

### 2.5 新增 CLI
```
--logit-bonus-lambda            默认 0.0（= 逐位不变）
--logit-bonus-f  {share,inv_cum} 默认 **share**（份额口径，`f_j=−N_j/ΣN`）；inv_cum = 旧的 1/(N+ε)
--logit-bonus-one-sided  0|1    默认 0；1 ⇒ 中心化后 `max(0,·)`（只抬不压）
--logit-bonus-counts-from-jsonl 默认 ""（N 的初值来源）
复用 --explore-eps（默认 0.2，**只有 f=inv_cum 才用到**）、
    --explore-scope（**默认从 all 改成 available**，M53 结论；⚠️ 奖励版路径的默认 scope 也跟着变了，
    但 E6b 是**显式**传 `--explore-scope available` ⇒ 复现不受影响）
```

### 2.6 每 iter 的日志（用户点名要的都在）
```
λ / f 的口径 / one_sided / scope；f 的 max、mean、min；
**偏置在 logit 单位下的 max / min / |mean|** —— 分开报两个口径：
  「整块」= 全部 (n,M) 项（含**不可用**类：它们被 mask 掉，对决策**零影响**）
  「只看可用项」= 只统计本 row 可用的项（**这才是真正作用在决策上的偏置**）
被抬得最多的 3 个类 + 它们的**真实占比 / 采纳率**；
ratio_p99 / clip_frac / entropy（照旧）；
逐类落盘 `logit_bonus.csv`（iter, cls, n_chosen, n_avail, adopt%, f, bias_mean_avail）⇒ 判据①可逐 iter 复算
新增只读诊断：`n_upg_avail / n_upg_argmax / n_upg_chosen` ⇒ `upg_argmax_pct`（argmax 口径）
与 `upg_sampled_pct`（采样口径）
```

---

## 3. 自检证据（三条，全部实测）

### 3.1 λ=0 逐位不变 —— ① 全量 diff（改前 vs 改后，1 iter）
同一 ckpt（`E6a/iter0080.pt`）、同 seed（0）、同参数，各跑 1 iter / 8 局 / 4 workers：
`--buffer-mode copy --save-buffer ...`，然后用 `selftest_logit_bonus.py cmp-run` 逐项比。

```
命令：python code/my_ai/az_intent/selftest_logit_bonus.py cmp-run \
        --a training_history/_lb_selftest_before --b training_history/_lb_selftest_after
完整日志：training_history/_lb_selftest_cmp.log
```

| 比较项 | 结果 |
|---|---|
| buffer 行数 | 8138 vs 8138 |
| buffer **11 列**（board / stats / player / seat / macro_id / avail_mask / logp_old / reward / round / game_id / q_center）| **11/11 逐位相同**（dtype、shape、`np.array_equal` 全过）|
| `iter0001.pt` 的 policy_state | **18 个张量逐位相同**（`torch.equal`，不同 0 个）|
| train.jsonl 共有**训练数值**字段 | 比较 **96** 个字段值，**不同 0 个** |
| train.jsonl 新增键 | `n_upg_avail / upg_argmax_pct / upg_sampled_pct`（只读诊断，不影响任何数值）|
| 唯一的非数值差异 | 配置字符串 `explore_scope: 'all' → 'available'`（默认值改了，见 §2.5）|

⇒ **λ=0 逐位不变成立**（改后 1-iter 冒烟的闸门读数与改前逐一相同：
`ratio@epoch0 7.15e-07`、`clip_frac 0.07895`、`approx_kl 0.006096`、`ratio_p99 1.3851`、`entropy 0.5479`）。

### 3.1b λ=0 逐位不变 —— ② **不需要训练**的重放比对（加了 share/单边之后又做了一遍）
```
命令：python code/my_ai/az_intent/selftest_logit_bonus.py replay-l0 \
        --ref training_history/_lb_selftest_after/buf.pt --game-id 0 --seed 0
日志：training_history/_lb_selftest_replay_l0.log
```
用**当前代码**重放 seed 0 一局（1024 个决策），与"改前代码"落的 buffer 里 `game_id=0` 的那 1024 行逐字段比：

| 列 | 结果 |
|---|---|
| board / stats / player / seat / macro_id / avail_mask / logp_old / reward / round / game_id | **10/10 `np.array_equal`（逐位相同）** |
| 本局 `class_hist` vs 参考 buffer 的 `macro_id` 计数 | 相同 |

⚠️ **这一条抓到一个会污染所有离线分析的坑**：`Policy(ckpt_path=..., arch="small")` 会打印
`[Policy] ⚠️ arch=small 从零训 ⇒ 忽略 ckpt_path 的骨干权重` ⇒ 拿到的是**随机骨干**，
不是 ckpt 里的策略（第一版自检因此重放出 514 个决策 vs 参考 1024）。**必须用
`ppo_v3_train.load_ckpt()`**（`resume` 的正路）。本文所有"载入 ckpt 后"的读数都走 `load_ckpt`。

### 3.2 λ>0：on-policy 一致（**"没有静默退化"的直接证明**）
```
命令：python code/my_ai/az_intent/selftest_logit_bonus.py onpolicy \
        --ckpt training_history/ppo_v3_e6a_scratch_noexplore/iter0080.pt \
        --counts-from training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl \
        --lam <λ> --f <share|inv_cum> --one-sided <0|1> --games 2
日志：training_history/_lb_selftest_onpolicy.log（λ=0.5/200/f=inv_cum）
      training_history/_lb_selftest_onpolicy_lam200.log（λ=200）
      training_history/_lb_selftest_onpolicy_share25.log（**share λ=25**）
      training_history/_lb_selftest_onpolicy_share25_1s.log（**share + 单边 λ=25**）
```
单进程 / CPU / 真 ckpt（`load_ckpt`）：

| 检验 | `inv_cum` λ=200（1990 决策）| **`share` λ=25**（1274 决策）| **`share`+单边 λ=25**（1652 决策）|
|---|---|---|---|
| (a) `logit_bias_rows` 整块 vs 逐行切片 | `array_equal=True` | **True** | **True** |
| (b) 逐行 batch=1 + 同一份 f 重算 vs `logp_old` | **max\|Δlogp\|=0.000e+00** | **0.000e+00** | **0.000e+00** |
| (c) **去掉偏置**重算（证明偏置真被用上）| max\|Δ\|=7.78e-02 | **max\|Δ\|=7.917**（p99 5.48，mean 1.49）| **max\|Δ\|=4.764**（p99 3.60，mean 1.06）|
| (d) batch=N 重算（update 的真实形状）| 4.77e-07 | 9.54e-07 | 1.91e-06（1–2 ulp）|
| 偏置读数（只看可用项）| max +0.07 ~ +3.04 | max **+6.38** / min **−11.76** | max **+6.38** / **min +0.000** ✅ |

⇒ 偏置在 rollout 与 update 两侧**逐位一致**（b），**真的被施加了**（c），没引入新的漂移源（d）；
单边版把负的一半裁成**精确的 0.000**（不是 1e-17 那种"看起来是 0"）。

---

## 4. λ 标定（含一个**必须先说的发现**）

### 4.1 用户规则 vs 实际能作用到的类
用户规则：*"报最稀有类的偏置是多少 logits；若 <1.5 或 >5 就调 λ（目标 +2~+4）"*。
**但"最稀有类"有两个不同的读法，差 300 倍**：

| 读法 | λ=200 时的偏置 | 有没有用 |
|---|---|---|
| 最稀有的**类**（N=0，f=5.0，如 UP_HEAVY_PLUS/UP_ICE/UP_BEWITCH）| **+1000 logits** | **完全没用**：这些类 `n_avail = 0`（需要 200 币的二阶升级，结构性不可用）⇒ 被 mask 掉 |
| 最稀有的**可用**类（EMP，N=59）| **+2.6~+3.0 logits** | 真的作用在决策上 |

⇒ λ 必须按**第二个**读法标定，否则会得到一个"看起来 +2.5、实际 0.008"的假标定。
（`logit_bonus_*` 日志因此**永远分开报**「整块」与「只看可用项」两个数。）

### 4.2 离线量级（8 局 / 8138 个真实决策的 `avail_mask`）
```
g(λ) ∝ λ ⇒ 从 λ=1 的偏置直接线性外推（inv_cum 口径）：
  g(1) = max_{可用项} bias = 0.015215  ⇒ λ=131 得 +2.0、**λ=197 得 +3.0**、λ=263 得 +4.0
  λ=200 实测：max +3.04、p99 +0.07、p50 −0.0099、min −1.10；**4.3% 的行上有 >1 logit 的抬升**
```

### 4.3 1-iter 探针（= 已废的 E7a 热启臂的 iter 0，实跑 32 局）
```
[train]   logit-bonus: λ=200 ε=0.2 scope=available | f max=5.0000 mean=2.2933 |
          bias max=+1000.000 min=-1.126 |mean|=458.638 logits
          （只看可用项：**max=+3.043** min=-1.126）| ΣN=2346718
```
**⇒ 当时选 λ = 200**（可用项 max = **+3.04**，落在目标 +2~+4 的中间）。
iter 1..3 的实测：+2.64 / +2.53 / +2.53（随 N 增长**自退火**）。

### 4.4 ⚠️ **这个 λ 只够推动 N ≲ 10³ 的类**（本文最重要的发现）
`bias_j = λ·[f(N_j) − mean_avail]`，而 `mean_avail ≈ 1e-4 ~ 1e-3`（可用类都是常被选的类）
⇒ 近似 `bias_j ≈ λ/(N_j+ε)`。于是 λ 的物理含义是**"计数阈值 N\*"**：`N_j < N*` 的类才拿得到 >1 logit。
λ=1 时的逐类偏置（E6a 的累计 N + 8 局真实 avail 分布）：

| cls | 名称 | N（E6a 80 iter）| f | λ=1 的偏置（可用时均值）| 要 +2.5 logits 需要的 λ |
|---|---|---|---|---|---|
| 18 | EMP | 59 | 1.69e-02 | **+1.40e-02** | **179** |
| 21 | UP_BASE_SPEED | 92 | 1.08e-02 | +7.13e-03 | 351 |
| 22 | UP_BASE_ANT | 102 | 9.78e-03 | +6.07e-03 | 412 |
| 1 | **UP_HEAVY** | 2,720 | 3.68e-04 | +1.06e-04 | **23,548** |
| 19 | DEFLECTOR | 2,658 | 3.76e-04 | +1.03e-05 | 241,808 |
| 20 | EVASION | 2,055 | 4.87e-04 | +1.20e-04 | 20,792 |
| 5 | **UP_QUICK** | 8,256 | 1.21e-04 | **−1.40e-04（负！）** | 不可达 |
| 9 | **UP_MORTAR** | 8,638 | 1.16e-04 | **−1.46e-04（负！）** | 不可达 |
| 13 | **UP_PRODUCER_FAST** | 16,097 | 6.21e-05 | **−1.99e-04（负！）** | 不可达 |
| 23 | HOLD | 1,358,404 | 7.36e-07 | −2.57e-04 | 不可达 |

读法：
```
· **正偏置只落在"比同一可用集里其它类更少被选"的类上**。四个升级类里只有 UP_HEAVY 拿到正的
  （+0.021 @λ=200），UP_QUICK/MORTAR/PRODUCER_FAST 拿到的是**负偏置**（同集合里 EVASION/DEFLECTOR
  的 N 比它们还小）。
· `f` 跨 **6 个数量级**（5 → 7e-7）⇒ **不存在一个 λ 同时把 N~10² 和 N~10³–10⁴ 抬到 O(1) logits**：
  推 UP_HEAVY 到 +2.5 要 λ≈2.4e4，那时 EMP 会被抬 **+340 logits**（= 一定被选、数据分布退化）。
· 根因不在 λ，而在 **`1/N` 这个尺度**：它是"每类被选 ~λ 次"的强行探索器，不是"轻推冷门类"的偏置。
· 另一半：**1/N 会随训练自己退火到 0**（N 涨 10 倍 ⇒ 偏置降 10 倍）⇒ 判据①（看最后 10 iter）
  恰好落在"偏置已经熄火"的区间。`share` 口径没有这个问题（偏置强度与训练进程无关）。
```

### 4.5 修法：**份额口径** `f_j = −N_j/ΣN`（已实现，现为默认）
```
bias_j = λ·[ f_j − mean_{j∈SCOPE} f_j ] = λ·[ mean_{SCOPE}(share) − share_j ]
  scope=all       ⇒ mean_all(share) = 1/n ⇒ bias_j = λ·(1/n − share_j)   ← 用户给的公式
  scope=available ⇒ 基线换成"本步可用集的平均份额"
```
为什么这样就够：`share` 把 24 个类放在**同一个尺度**上（HOLD 57.9% / 升级类 0.1–0.7% / EMP 0.003%），
偏置只跟"占比差"有关，与"跑了多少步"无关 ⇒ **不会被累计计数稀释，也不会自己退火**。

实测（同一份计数 + 同一份真实 avail 样本；脚本 `calibrate_logit_bonus_f.py`）：

| λ | UP_HEAVY | UP_QUICK | UP_MORTAR | UP_PRODUCER_FAST | EMP | HOLD | BUILD | DOWN |
|---|---|---|---|---|---|---|---|---|
| 5 | +0.53 | +0.52 | +0.52 | +0.51 | +0.67 | −1.80 | +0.07 | +0.07 |
| 10 | +1.07 | +1.05 | +1.04 | +1.01 | +1.33 | −3.59 | +0.14 | +0.13 |
| **15** | **+1.60** | **+1.57** | **+1.57** | +1.52 | +2.00 | −5.39 | +0.21 | +0.20 |
| **20** | **+2.14** | **+2.09** | **+2.09** | +2.02 | +2.66 | −7.18 | +0.28 | +0.26 |
| **25** | **+2.67** | **+2.61** | **+2.61** | **+2.53** | +3.33 | **−8.98** | +0.34 | +0.33 |

⇒ **λ=15–25 ⇒ 4 个升级类拿到 +1.6 ~ +2.7 logits**（λ=25 时都进 +2~+4 的目标带）。

### 4.6 再加一个开关：`--logit-bonus-one-sided 1`（只抬不压）
```
bias_j = λ · max(0, [f_j − mean_SCOPE f_j])
```
动机：双边 `share` 在 λ=25 下是**两件事**——抬冷门 **且** 把 HOLD 压 −8.98 logits。
判据①（升级类采纳率）会被"HOLD 份额大跌"污染 ⇒ 归因不清。

| 口径 | UP_HEAVY | UP_QUICK | UP_MORTAR | UP_PRODUCER_FAST | EMP | HOLD | BUILD | DOWN |
|---|---|---|---|---|---|---|---|---|
| share λ=25（双边）| +2.67 | +2.61 | +2.61 | +2.53 | +3.33 | **−8.98** | +0.34 | +0.33 |
| **share λ=25 + 单边** | **+2.67** | **+2.61** | **+2.61** | **+2.53** | +3.33 | **0.00** | **+0.98** | **+1.59** |

✅ 冷门类的正偏置**数值完全不变**（λ 不用改），HOLD 从 −8.98 变**精确的 0**。

⚠️ **但单边 ≠"只有冷门类被抬"**：BUILD/DOWN 的份额（18.8% / 19.1%）**低于可用集均值**
（被 HOLD 的 57.9% 拉高）⇒ 它们在不少行本来就有正偏置、被保留下来 ⇒ 单边后反而从
+0.014/+0.013 涨到 **+0.039/+0.064**（λ=25 ⇒ BUILD **+0.98**、DOWN **+1.59**）。
⇒ 单边臂与对照臂的差异里仍含"BUILD/DOWN 被小幅抬起"这一项（只是去掉了"HOLD 被猛压"）。
**若要严格只抬"4 个升级类 + EMP"，还要再加一层 `share < 阈值才施加` 的白名单**（未实现，见 §7）。

---

## 5. **为什么这一轮没有 A/B（以及"热启动为什么无效"）**

### 5.1 用户/父 agent 的裁定
```
E7a（热启动 + λ=200）跑到 iter 17（18/40）时被**主动停止**并改名为
`ppo_v3_e7a_logitbonus_l200_warmstart_stopped`。理由（用户判断）：
  策略已在 E6a 的**局部最优**上 ⇒ update 的梯度全程把"被偏置推起来的动作"压回去
  ⇒ 撤掉偏置就弹回 ⇒ **"探索能否改变收敛点"在热启动下注定测不出**。
⇒ 改为**从零**的串行队列（由另一个 agent 执行）：
  · E8  = 从零 + `inv_cum` λ=55（**一次性早期猛推**，之后 λ/N 自己退火到 0）
  · E8b = 从零 + λ=0（同 commit 的对照）
  · E9  = 从零 + `share` + 单边 λ=25（**持续的均衡力**）
⇒ 两种口径各测一个**时间窗**，才能回答"早期一次猛推够不够，还是要持续推"。
本文件只负责**机制、自检、标定、口径选型**；在线判据（①②③④）由那三条臂出。
```

### 5.2 E7a（热启 18 iter）的存档读数 —— 作为"累计计数口径无效"的证据
`ppo_v3_e7a_logitbonus_l200_warmstart_stopped/train.jsonl`（iter 0..17）+ `logit_bonus.csv`：

| 类 | 可用次数（18 iter 累计）| 被选次数 | **采纳率** | 该类的平均偏置 |
|---|---|---|---|---|
| 23 HOLD | 256,596 | 162,279 | 63.24% | −0.043 |
| 0 BUILD_BASIC | 224,385 | 44,391 | 19.78% | −0.048 |
| 16 DOWNGRADE | 127,995 | 42,223 | 32.99% | −0.025 |
| 17 LIGHTNING | 6,861 | **6,861** | **100.00%** | −0.084 |
| 1 UP_HEAVY | 68,752 | 76 | **0.11%** | +0.026 |
| 5 UP_QUICK | 68,752 | 151 | **0.22%** | −0.022 |
| 9 UP_MORTAR | 68,752 | 241 | **0.35%** | −0.024 |
| 13 UP_PRODUCER_FAST | 68,752 | 176 | **0.26%** | −0.034 |
| **18 EMP** | **9,150** | **19** | **0.21%** | **+2.385** |
| 21 UP_BASE_SPEED | 75 | 30 | 40.0% | +1.142 |
| 22 UP_BASE_ANT | 75 | 35 | 46.7% | +0.923 |

读法（三条都重要）：
```
① **拿到 +2.4 logits 的 EMP 采纳率仍然只有 0.21%**（9,150 次可用只选了 19 次）
   ⇒ "+2~4 logits" 对一个 baseline 概率极低的类**不够**（e^2.4 ≈ 11 倍 ⇒ 0.02% → 0.21%）。
   ⇒ 想要"采纳率从 3.9% 到 30%"，偏置量级得再大一个数量级（或者 baseline 概率本身得先起来）。
② 四个升级类拿到的是 ±0.03 logits（其中 3 个是负的）⇒ 它们 18 iter 的采纳率
   0.11–0.35% 与 E6a 的 0.5–1.6%（份额口径不同，见 §6）**没有方向性变化**
   ⇒ **不是"偏置无效"，是"偏置根本没落在它们身上"**。
③ `bias_avail_max` 随 iter 从 +3.04 掉到 +2.16（EMP 的 N 涨了）⇒ 印证 1/N 的**自退火**。
```

### 5.3 已废的热启 A/B 命令（留档，不要再跑）
```bash
bash code/run_logged.sh <名字> env AZAI_PPO_V3_POS_MAX_MS=1500 \
  D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py \
  --resume training_history/ppo_v3_e6a_scratch_noexplore/iter0080.pt \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --critic vsep --aux-lambda 0 \
  --arch small --pos-source s1hp --head-mlp 64 --device cuda --ckpt-every 10 --seed 0 \
  --minibatch 4096  # ← 与 E6a/E6b 一致（默认 2048 会与 E6a 的曲线不可比）
  [--logit-bonus-lambda 200 --logit-bonus-counts-from-jsonl training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl]
  --out-dir training_history/ppo_v3_e7a_logitbonus_l200 | ppo_v3_e7b_logitbonus_l000
```
串行驱动脚本仍留在 `code/run_e7_serial.sh`（`--wait-a` 会数 A 臂的 iter 数、到 40 才起 B；**不查进程表**，
避免 Windows 上 `wmic` 弃用导致的误判）。

---

## 6. 判定（按计划文档 §3 的四条）

### 6.1 现在能判的（离线证据充分）

| 判据 | 结论 | 证据 |
|---|---|---|
| **机制是否生效** | ✅ **生效且可精确控制** | §3.1/3.1b/3.2：λ=0 逐位不变；λ>0 两侧逐位一致（`max\|Δlogp\|=0`）；去掉偏置后 `max\|Δ\|=4.8~7.9` |
| **① 采纳率**（主判据）| ⚠️ **在 `inv_cum` 口径下判为"不可能动"**：4 个升级类只拿到 ±0.03 logits（3 个为负）| §4.4；§5.2 的 18-iter 存档（0.11–0.35%）|
| 同上，`share` 口径 | **尚未在线验证**（E9 = 从零 + share + 单边 + λ=25 跑完才能判）| 离线标定：λ=25 ⇒ +2.5~2.7 logits |
| **② 类份额拉平** | 离线可算"目标达成度"：`share` λ=25 会把 HOLD 压 −8.98（双边）/ 0（单边），4 个升级类 +2.5 ⇒ **方向明确**；在线效果待 E9 | §4.5/4.6 |
| **③ 前置溢出** | 未验证（需要在线臂）| 读数已在 `train.jsonl`：`build_per_game / lightning_per_game / coins_p90` |
| **④ 稳定性** | 离线看不出风险（偏置只进 logits，不改奖励/优势）；**真跑里 `ratio@epoch0` 全 iter ≤ 1.4e-06**（E7a 的 18 iter）| §3.2(d) + §5.2 |

### 6.2 ⚠️ 判据①的**口径必须先统一**（否则数字没法比）
```
· 基线 **3.9%** 来自 `diag_upgrade_availability_20261122.md` 的 **B1**：
  E3 ckpt / **真对手对局** / 部署路径 `AZAI_POSPIN_PPO_TOPK=1`（类 = masked **argmax**）+ `FlatRolloutGreedy` 决定位置
  ⇒ 分母 = "av 里含 ≥1 个升级类"的决策，分子 = **argmax** 落在升级类。
· 但**训练侧是多项采样**（不是 argmax），而且在**自对弈**的状态分布上。实测二者差极大：
  用真 ckpt（`load_ckpt`）在 E6a 的 8138 个决策上重算：
      **argmax ∈ 升级类 = 0/2219 = 0.00%**（argmax 分布：HOLD 1219 / DOWN 872 / BUILD 71 / LIGHT 55）
      采样 ∈ 升级类     = 12/2219 = 0.54%
  ⇒ **训练的 argmax 口径基线 ≈ 0%**，与 3.9% 差两个数量级（策略/状态分布/部署路径三处都不同）。
⇒ 结论：判据①在线比较时**必须同口径**（同 ckpt、同状态分布、同 argmax/采样定义）。
  本文两臂都记 `upg_argmax_pct`（与 3.9% 同口径）**和** `upg_sampled_pct`（采样口径），
  逐类采纳率落盘在 `logit_bonus.csv` ⇒ 三条在线臂跑完后用 `analyze_logit_bonus.py` 一次出齐。
```

---

## 7. 下一步建议

```
① **先用 share + 单边（λ=25）从零跑 40 iter**（= E9，已排进队列），对照 = λ=0 从零（E8b）。
   看三件事：4 个升级类的"可用时采纳率"是否从 ~0.2% 抬到 >5%（逐类口径，见 logit_bonus.csv）；
   HOLD/BUILD/DOWN 的份额怎么挪；ratio_p99/clip_frac/entropy 有没有崩。
② 若 +2.5 logits 仍然抬不动采纳率（按 §5.2 的 EMP 读数，很可能）⇒ 加**白名单 + 更大 λ**：
   `--logit-bonus-classes 1,5,9,13`（只对这些类施加）⇒ 可以把 λ 拉到 50–100 而不碰 HOLD/BUILD/DOWN。
   （这需要一个新参数；目前没实现。）
③ 想"抬得更狠但不硬强制"的更一般做法：**有界映射**
   `bias_j = λ·tanh(κ·(1/n − share_j))` ⇒ 冷门类吃到约 λ、热门类被压不到 −λ，且不会 logits 爆炸。
④ 判据①的口径按 §6.2 统一后再比较（否则 3.9% vs 0.0% 会得出错误结论）。
⑤ 本轮的 logit 版**不要**再加"奖励版那一份"（两边都加 ⇒ 无法归因）。
```

---

## 8. 复现清单

```
代码：commit（`feat(变体B)` 系列，见 git log）
λ=0 全量 diff ：python code/my_ai/az_intent/selftest_logit_bonus.py cmp-run --a training_history/_lb_selftest_before --b training_history/_lb_selftest_after
λ=0 重放（不训练）：python code/my_ai/az_intent/selftest_logit_bonus.py replay-l0 --ref training_history/_lb_selftest_after/buf.pt --game-id 0 --seed 0
on-policy（share+单边）：python code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --ckpt training_history/ppo_v3_e6a_scratch_noexplore/iter0080.pt --counts-from training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl --lam 25 --f share --one-sided 1 --games 2
口径标定：python code/my_ai/az_intent/calibrate_logit_bonus_f.py --counts-from training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl --avail-from training_history/_lb_selftest_after/buf.pt
判定（三条在线臂跑完后）：python code/my_ai/az_intent/analyze_logit_bonus.py --a <挑战臂> --b <对照臂>
E7a（已废的热启臂）存档：training_history/ppo_v3_e7a_logitbonus_l200_warmstart_stopped/
自检日志：training_history/_lb_selftest_{cmp,replay_l0,onpolicy_share25,onpolicy_share25_1s,onpolicy_subset}.log、
          training_history/_lb_calibrate.log、training_history/_lb_subset_causal_selftest.log
```

---

## 9. **变体 C：子集偏置**（2026-11-23 深夜实现；计划 §9）

### 9.1 机制与实现
```
每局开局（`SubsetBiasController`）：
  u ~ U(0,1)，u < p_t ⇒ **该局被偏置**：从 pool 里无放回抽 k 个类，给它们各 **+b logits**
  该局**所有决策**加同一个偏置向量（逐局常量）⇒ 与变体 B 共用同一套 on-policy 机制
  p_t = 线性插值 p → p_end（`--logit-bonus-subset-p-end`，默认 None = 不衰减）
RNG：`np.random.default_rng([训练 seed, game_id])` ⇒ **可复现**（与进程数/调度顺序无关；
     同配置重跑抽到同一张表，已单测）
```
CLI（**全部默认关**）：
```
--logit-bonus-subset-p      0.0    （建议实验值 0.25）
--logit-bonus-subset-k      2
--logit-bonus-subset-b      2.5    （≈ 6× odds ⇒ 是"推"不是"逼"）
--logit-bonus-subset-pool   "1,5,9,17,18,19,20,21,22"   （**人工先验**：4 个 L1 升级里实测有信号的 1/5/9
                                                       + 4 个超武 17/18/19/20 + 2 个基地类 21/22）
--logit-bonus-subset-seat   -1     （-1 = 两座位都加；0/1 = **只给该座位** ⇒ 同一局内天然 A/B）
--logit-bonus-subset-p-end  None
--logit-bonus-f             none   （C 不用 f；与 λ>0 互斥，同时开会 SystemExit）
```

**"同一个函数"这条纪律照样守**：新增 `ppo_v3_collect.subset_bias_rows(table, game_ids, seats, game_id0, seat)`
—— rollout（worker，每局一行）与 update（主进程，整块）**字面上调它**，偏置由 `game_id` 索引
⇒ 逐位相同。**不需要把偏置存进 buffer**（buffer 仍 11 列）。
反静默退化的签名：`("subset", b, k, p_eff, pool, seat)`，update 时逐项比对，不等就 raise。

### 9.2 自检（两条都过）
| 检验 | 结果 |
|---|---|
| **p=0 逐位不变** | p=0 ⇒ `main()` **不建 `SubsetBiasController`**、`logit_bonus=None` 一路传下去 ⇒ 与 λ=0 同一条路径。用 `replay-l0` 重放 seed0 一局（1024 决策）与"改前"buffer 比：**10/10 列 `array_equal` + class_hist 相同**（`_lb_selftest_replay_l0_variantC.log`）|
| **on-policy 一致** | `onpolicy --mode subset --p 1.0 --k 2 --b 2.5`（2 局 / 1984 决策 / 真 ckpt）：<br>(a) `subset_bias_rows` 整块 vs 逐行 **`array_equal`**<br>(b) 逐行 batch=1 + 同一张表重算 vs `logp_old`：**max\|Δlogp\| = 0.000e+00**<br>(c) 去掉偏置重算：max\|Δ\|=2.489（偏置真生效）<br>(d) batch=N：1.19e-06（1–2 ulp）<br>偏置读数：**只看可用项 max=+2.500 / min=+0.000**（正好是 b，且**只加不减**）|

### 9.3 ⭐ 在线因果读数（C 的最大价值）
`subset_bias_games.csv`（**每局一行**，`append_subset_games_csv`）：
```
iter, game_id, biased, k, subset, seat_mode, p_eff, hp0, hp1, hp_diff, winner, rounds, decisions
```
`analyze_logit_bonus.py --subset-causal <out-dir>` 直接出**每类一次免费 A/B**：
分组 = "子集含该类 c 的局" vs "完全无偏的局"，报 `n / mean HP差 / se / Δ±2se / 判读`。

**离线验证过这条管线**（塞已知效应，看能不能还原）：构造 8 局 ×2 iter，偶数局偏置 [9,17] 且
终局 `hp_diff=+20`、其余 0 ⇒ 报告给出 **类 9/17 的 Δ = +20.000 ± 0.000，判"正（值得引导）"**，
无偏基线 `+0.000`（`_lb_subset_causal_selftest.log`）。⇒ 写→读→聚合三段的**口径一致**已被验证。

⚠️ 两个必须写进结论的口径限制：
```
① `hp0 − hp1` 在 self-play 里是**对称干预**（两座位都被偏置）⇒ 它测的是"偏置把这一局变得多不对称"，
   不是"谁的强度变高"。要直接读"偏置座位更占优"必须用 `--logit-bonus-subset-seat 0`
   （同一局内偏置座位 vs 不偏置座位，对手完全相同 ⇒ hp_diff 就是偏置的因果效应）。
② 每局是 k 个类**同时**加的 ⇒ 逐类归因是**边际**效应（子集内的类互相混杂）；
   k=2 且 |pool|=9 ⇒ 任意两类同时出现的概率不低，读单类 Δ 时要看 n 与 se。
```

### 9.4 E10 配置与判据（由另一个 agent 起跑）
```bash
--logit-bonus-subset-p 0.25 --logit-bonus-subset-k 2 --logit-bonus-subset-b 2.5 \
--logit-bonus-subset-pool "1,5,9,17,18,19,20,21,22" --logit-bonus-f none \
[--logit-bonus-subset-seat 0]   # ← 建议：这样在线因果读数才是"偏置座位 vs 对手"
# 对照臂 = E8b（从零 + λ=0，同 commit）
```
判据：① 各类**实际选择率**是否随"该类被偏置"上升（`logit_bonus.csv` 的 n_chosen/n_avail，
E8b 作基线）② **偏置局 − 无偏局的终局 HP 差**（按类聚合，报 n 与 se，见 §9.3）
③ 稳定性：`ratio_p99` / `entropy` / `HOLD%` 是否被掀翻。

### 9.5 与 B 的关系（一句话）
```
B 是"按计数/份额**连续地**推冷门类" ⇒ 剂量随统计量变、需要标定 λ、还会压热门类；
C 是"**随机地、常数剂量地**推人工指定的候选池" ⇒ 剂量恒定、只加不减、自带对照局
⇒ C 更干净，但**覆盖靠随机**（1280 局 × p=0.25 × k=2 ⇒ 每类约 27 次）
⇒ 若 C 也抬不动采纳率，问题就不在"推哪些类/怎么推"，而在**反馈与价值**（见 §7）。
```

