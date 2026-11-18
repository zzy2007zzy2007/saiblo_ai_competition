# 计划：`动作 × 随机流` 两因素分解探针（PPO 可行性闸门）

状态：**已完成** —— 结论与全部表格见 **`docs/ppo_action_variance_decomp_20261117.md`**
（主读数：信号占比 14.25%（主样本 50 dp，95%CI 6.4–20.5%）；闪电可放的 dp 50%、其余 8%；
全体决策点口径 ≈4.9%，因为 65% 的决策点只有 HOLD 可选；视界扫描 ⇒ 支持 γ=1、反对截断）
上游：`docs/ppo_design_20261117.md` §5.1.1（`Var(G^K)/Var(G)` 判据被用户判定为混淆，改成本探针）
产物：`code/test_match/probe_action_variance_decomp.py`、`docs/ppo_action_variance_decomp_20261117.md`

> 实施与本计划的差异（都已写进正式文档）：
> 1. 随机补位槽的位置从「第一个合法位置」改成「该类里的**随机**合法格」—— 前者会让 16 个塔类
>    塌成同一个 `BUILD_TOWER` op（逐 dp 实测只有 **3.32** 个不同 op，M=6 凑不满）；
> 2. 加了 **`supp_light` 补充臂**（12 dp，要求闪电可放）—— 主样本里只有 7/50 个 dp 闪电可放，
>    撑不起「闪电 vs 其它」的分层；
> 3. 加了**视界扫描**（H=8/16/32/64/终局，同一批 rollout 内记 `G^H`）—— 几乎零成本，
>    直接回答 γ/截断；
> 4. 加了与 `qnet_delta_hp` 的 `R²(A)` **同口径对照**（不去 dp 均值 vs 去 dp 均值）。


## 1. 要测什么

`G(s,a,k) = D_true − diff(s)`（γ=1 的 MC 回报，玩家视角），两因素分解：

```
信号  = Var_a[ E_k G ]      # 换动作能改变多少
噪声  = E_a[ Var_k G ]      # 同动作、换一条流差多少
信号占比 = 信号 / Var(G)
```

**必须按决策点去掉 dp 主效应**：`Var_a(m_a) + E_a(Var_k) ≡ Var_{a,k}(G|s)` 在两因素平衡时是**恒等式**
（总平方和 = 组间平方和 + 组内平方和）。若不减 dp 主效应，`Var(G)` 里 70%+ 是「这局谁在碾压」
（`docs/ppo_critic_r2_probe_20261117.md` §7.1：局间方差占 77%），信号占比会被机械压到 0 而毫无信息。
减掉它也不是作弊：**V(s)/baseline 的本职就是提供这一项**（PPO 的 advantage 本来就在状态内部比较）。

## 2. 决策点

* 来源：`training_history/collect_v3_full/*.replay.json`（192 局真实自对弈），复用
  `code/test_match/probe_rng_reseed.py` 的 `Replayer / _op / legal_cells / bootstrap_rng / derive_rng_state`；
* **N=50，固定选取规则（写进文档）**：3 个 round 桶（100–200 / 200–300 / 300–400）分别取
  17 / 17 / 16 个；桶内第 j 个 dp 的 target round = `lo + int((j+0.5)*100/n_b)`；
  座位按 j 奇偶交替（桶内 9/8 或 8/8 分配）；同一桶内每局最多取 1 个 dp，
  局按 `default_rng(20261117)` 的**固定置换序**遍历；
  `require rounds >= target_round + 20`（否则换下一局），**不按闪电合法性筛**（避免把样本筛成"闪电局"），
  但记录 `闪电是否在动作集里`。若主样本里带闪电的 dp 太少（<10），
  再跑一个**单列报告**的补充臂 `supp_light`（12 个 dp，要求 `cd==0 ∧ coins>=90`），**不与主样本混合**。

## 3. 动作集（M=6，每个 dp 固定）

| 槽 | 动作 | 规则 |
|---|---|---|
| 1 | `HOLD` | 无 op |
| 2–3 | `POL1` / `POL2` | 现役 `posnet_A` 的 `class_model` 输出 `head{1..N}_logits` 取**跨 head 均值**，用 `class_mask` 掩掉非法类，取 top-2（= 部署解码器 `argmax(head_logits)` 的语义：最可能被选的合法类；平局按类号升序） |
| 4 | `BUILD` | 类 0（建基本塔），若合法：位置 = `STRATEGIC_BUILD_ORDER[player]` 里**首个 `position_mask[0]` 为真且 `tower_at()` 为空**的格 |
| 5 | `LIGHT` | 类 17，若可放（`class_mask[17]`，即 `cd==0 ∧ coins>=cost`）：位置 = 半径 3 内敌蚁最多的格（引擎口径 `hex_distance<=3`，平局按 (x,y) 升序） |
| 6 | `RAND` | `default_rng(dp_id)` 从剩余合法类里均匀抽 1 个（去掉 16 降级 / 21–22 基地升级之外都可） |

* 槽位去重（`POL1` 可能正好等于 `BUILD`/`LIGHT` 的类，或 `POL2==POL1`）；
  固定槽不足 6 个时用 `default_rng(dp_id)` **继续抽随机合法类**补到 6 个（不重复）。
* 其它类的落点 = `position_mask[cls]` 的**第一个**使 `can_apply_operation` 通过的位置（行主序）。
* 类 → op 的映射**逐字复用** `code/my_ai/decoder.py` 的语义（`_decode_tower_action` / `SUPER_WEAPON_TO_OP_TYPE`），
  **不手写 op 号**：建塔 op=11 / 闪电 op=21 只在文档里写，代码里走 `OperationType` 枚举。
* 每个动作落子后用 `(tower_count, usage, coins)` 前后差判 `applied`，并统计"合法但没生效"的比例。

## 4. 随机流 K=8

`state = blake2b(f"{dp_id}|{action_label}|{k}", digest_size=8) & ((1<<48)-1)`，`dp_id = s{seed}_r{round}_p{player}`；
**只在 `clone()` 上** `set_rng_state`（主 replay 状态一个字节都不动，靠 `--verify` 的隔离断言 + 后续 rollouts 的一致性间接验证）。

## 5. rollout

`clone → set_rng_state → apply_operation_list(player, [op]) → 双方 idle 推进`，
每回合 `advance_round()`，直到 `terminal` 或推进满 512 回合；记 `hp_us−hp_opp`：
* `G = diff_final − diff_now`（γ=1 MC 回报）；
* `dhp1 = diff(after 1 round) − diff_now`（**单步 Δhp**，对照 `qnet_delta_hp` 的 R²(A)=+0.0001）；
* `term_natural`（自然终局）/ `n_rounds`。

**撞上限比例**（推进满 512 仍非 `terminal`）单独报。

## 6. 分析

* 主表：`E_s[Var_a(E_k G)]`、`E_s[E_a(Var_k G)]`、`E_s[Var(G)]`、
  信号占比三种口径（**比值 of means（主）/ 均值 of ratios / SS 加权**）+ 按 dp bootstrap 2000 次 CI + 逐 dp 分位；
* 恒等式自检：`Var_a(m_a) + E_a(Var_k) − Var_{a,k}(G) ≈ 0`（浮点残差报出来）；
* 逐动作对比表：`c_a = m_a − m̄`、`|c_a|`、`c_a / sqrt(噪声)`（效应量）、单动作对信号的贡献份额；
* 分层：round 桶 × 座位；**按类**：`建塔 vs 其它`、`闪电 vs 其它`（组间/组内方差分解，nested，见下）；
* `HOLD vs 非 HOLD` 单列（用来量化"HOLD 会拉低/抬高信号占比"这个局限）；
* 同一套分解在 `dhp1` 上重算一遍。

分层「按类」的定义（nested 分解，两因素 unbalanced 也成立）：把动作集划成组 {g}，
`m_g = mean_{a∈g} m_a`（`m_a = E_k G`），`w_g = |g|/M`：

```
组间 = Σ_g w_g (m_g − m)^2      # "建塔 vs 其它"这一刀能解释的动作信号
组内 = Σ_g w_g Var_{a∈g}(m_a)   # 组内换动作还能改多少
信号 = 组间 + 组内（恒等）
```
报 `组间/E_s[Var(G)]` 与 `组内/E_s[Var(G)]`，再乘上整体信号占比就是"信号里有多少来自这一刀"。

## 7. 进程 / 成本

`--workers` 默认 1（总进程 ≤2）；`torch.set_num_threads(1)`；worker 内先 `rng_engine.enable()` 再建局。
50 dp × 6 动作 × 8 流 = 2400 条 rollout（每条到终局 ≈ 20–40 ms）⇒ 1–2 min 单进程。
`--verify`：同一条 rollout 代码在**串行**与 **2-worker Pool** 两条路径上跑前 3 个 dp，`G` 逐位相同才算过。

## 8. 纪律

只读 `Ant-Game/`、引擎、pyd、`code/my_ai/`；新增文件为主。
文档必须写局限：双方 idle 续局（不是真实对局）、M=6 不是全空间、位置用规则、HOLD 在动作集里。
