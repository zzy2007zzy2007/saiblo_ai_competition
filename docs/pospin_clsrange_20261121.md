# M35：`AZAI_PIN_K=3`（放宽"钉住的类"）+ 稀释假设（K2/K2B/P3）

- 日期：2026-11-21
- 目的：`mc_quiet` 的候选类只有 `_econ_rank[0]`（**1 个类**）。这条"放宽类范围"历史上从无有效读数
  （`experiment_log.md:13380/13396` 的 `pin_k2_ab` 两次都因机器清场作废）。本节把它跑起来，并分离
  "**类更多**"与"**采样被摊薄**"两个解释。

## 0. 代码事实（先钉死，别猜）

```
bundle_mcts.py:765        n_samples = k * self.sample_mult        # BASE: k=48 × mult=15 = 720
bundle_mcts.py:1103-1124  if self.pin_k > 1:
    _seq = <pinned 类的有序序列>[:pin_k]
    class_ids = [[_seq[_i % len(_seq)] for _i in range(n_samples)]   ← 720 次**轮流**分给 K 个类
```

⇒ **`AZAI_PIN_K=3` 时每类只拿到 720/3 = 240 次采样**（原 720）⇒ `mc_quiet` 的类排序噪声 ≈ **√3 倍**。
⇒ 所以"K=3 变差"有**两个**互斥解释：**(i) 3 个类本身更差**；**(ii) 每类预算被摊薄**。

## 1. 三臂定义

| 臂 | 文件 | 配置 |
|---|---|---|
| **B（对照）** | `az_bridge_ai_truebase.py` | 真 BASE（`_econ_rank[0]`，1 个类，`SAMPLE_MULT=15`）|
| **K2** | `az_bridge_ai_k3.py` | BASE + `AZAI_PIN_K=3`（**同预算** ⇒ 每类 240）|
| **K2B** | `az_bridge_ai_k3buk3.py` | BASE + `PIN_K=3` + **`SAMPLE_MULT=45`** ⇒ `n_samples = 48×45 = 2160` ⇒ **每类 720**（与 BASE 同预算）|
| **P3** | `az_bridge_ai_p3.py` | BASE + `AZAI_POSPIN=mc_quiet_ppo`（候选类 = **PPO 类分布 top-3**，其余 mc_quiet 不动）|

三臂都 `MODE=pos-only`（否则 `POSPIN` 是死参数）+ `AZAI_EXPECT_MECH`（K2/K2B: `pospin,mc_cell,clsrange`；
P3: 再加 `mc_cell` 与自动的 `clsrange`）。

## 2. K2 读数（**9/16 局时**，全 `verdict=engine`）

| tok | AI0(K2) | Δhp(A−B) | hp(P0,P1) |
|---|---|---|---|
| 10 | 负 | −30 | (0,30) |
| 10r | 负 | −12 | (12,0) |
| 13 | 负 | −35 | (0,35) |
| 7 | 负 | −11 | (0,11) |
| 7r | 负 | −1 | (5,4) |
| 8 | 负 | −11 | (1,12) |
| 8r | 负 | −5 | (9,4) |
| 9 | 负 | −16 | (0,16) |
| 9r | **胜** | +13 | (2,15) |

**K2 = 1/9 = 11.1%（Wilson 2.0–43.5%）、Δhp −12.00 ± 4.81**（剩余局见 `match_results/ladder_logs/M35_K2_PINK3`）。

> **写法（重要）**：`K=3` 在**每类 1/3 采样预算**下 = 11.1%（n=9）。
> **不能**写成"放宽类范围更差" —— 那要先由 **K2B** 分离"稀释 vs 类集本身"。

## 3. K2B 的条件判据（**跑前预注册**）

| K2B 结果（vs 真 BASE）| 结论 |
|---|---|
| **≥58%** | **BASE 的 `SAMPLE_MULT=15` 偏小 = 免费改进** ⇒ 采纳，并补测 `BASE + SAMPLE_MULT=45`（**不加** PIN_K）|
| **≈50%** | **是稀释**（宽类中性）⇒ 记账，不再投 |
| **≤42%** | **宽了确实更差** |

## 4. P3 的两条打折规则（防止把"宽度"读成"排序"）

P3 若 ≥58%，必须同时满足：
1. **选中类直方图**与 BASE 不同（证明类真的换了，不是"计数器为真"）——
   可从**裁判日志**恢复：`[round N] pX(label) 原文='..' -> [Operation(...)]`，按 `op_type` 映射到类；
2. **`n_cand` 分布**：若 P3 的菜单显著比 BASE 宽（BASE 基线 p50=1/p90=35），那"赢"也可能来自**宽度**而非 PPO 排序。

⇒ 两条不满足 ⇒ **P3 的正结果要打折**。

## 5. 已知不一致（P3 的固有局限）

`mc_quiet` 的候选是 **(类×格)**（一个类可出多个 op），而 PPO 训练时是**单动作**
⇒ P3 换的只是"**类范围/排序**"，不是同一个动作空间。所以即使 P3 > BASE，
只能说"**PPO 给的类排序比 `_econ_rank` 更有用**"，不能说"PPO 的动作分布更好"。
