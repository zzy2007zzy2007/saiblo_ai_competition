# M52 —— 叶子评估器换成 PPO critic（`AZAI_LEAF_SRC=critic`）+ 镜像 16 局 A/B

> **2026-11-28 事后修正**：本文记录的是当时实际运行的旧公式 `hp_diff(root)+γ^Δ·V(leaf)` 与其 4/16 结果。代码复核发现它漏掉搜索模拟期间已经产生的血差变化；`hp_diff(root)` 对同一决策的候选还是常数。现行实现改为 `hp_diff(leaf)+γ^Δ·V(leaf)`，终局叶仍用真实血差。本文原始对局数字保留作历史记录，不能用来判定修正后 critic 叶的强度。详见 `docs/plan_e3_vsep_g99_tierandom_20261128.md`。

状态：**已完成**（2026-11-22 计划 → 2026-11-23 跑完）。
计划：`docs/plan_m52_criticleaf_20261122.md`。

> **一句话**：把搜索的叶子评估器从「老值网 `tanh`（终局血差/20）」换成「PPO critic 的
> `hp_now + γ^剩余·V(leaf)`（HP 量纲）」，**默认路径逐位不变**（18/18 指纹相同）。
> ⚠️ 任务书指定的 `ppo_v3_e3_long/iter0150.pt` **没有 critic**（`critic="none"`、无 `value_head.*` 键），
> 只能改用全仓库唯一「γ=0.98 + 独立骨干」的 `ppo_v3_m14_g098_vsep/iter0080.pt`。
> 单元自检：同局面同候选，**选中项 10/18 = 55.6% 与 legacy 不同**（改动确实生效）。
> 镜像 16 局：A（critic 叶）**4/16 = 25.0%**（B 12/16），Δhp(A−B) **−4.31 ± 2.66**（se, n=16；
> 按 seed 配对 −4.31 ± 2.17，t = −1.99）。
> **每决策耗时 A 反而更省**（p50 中位 **0.48 s vs 0.57 s**、单局 max 中位 3.77 vs 5.07 s、
> 全局 max **4.19 s vs 5.39 s**），两臂都远低于 10 s 上限。
> 判定（**仅限当时错误叶分公式**）：该组合明显更差（不进 BASE）；机制读数是"它让 AI 更爱动"——
> 非空操作 **104.6 vs 78.9 次/局**（建塔 +29%、降级 +53%），闪电次数逐位相同。

---

## 1. 两个口径（**以代码为准**，不是猜）

### 1.1 现役叶子（legacy）

调用链（`AZAI_SEARCH=flat` + `AZAI_CAND_MODE=pin`，= M44 口径）：

```
az_bridge_ai.build_engine()
  → FlatRolloutGreedy(net_fn, value_model=load_three_models(ckpt)[2], feature_extractor=feat)
      → search() → 每候选 N 条 rollout（`_tree_rollout_value`，H=16 回合）
          → _leaf_values(leaf_states, player)                        # flat_rollout_greedy.py:498
              → _leaf_values_with(value_model, feat, states, player)  # :511
                  raw = value_of(value_model(board, stat))            # 三网 dict["value"]
                  if self.value_tanh: raw = torch.tanh(raw)           # AZAI_VALUE_TANH 默认 1
      候选分 = 若干叶子的**均值**
```

**输出口径**：

| 项 | 值 | 证据 |
|---|---|---|
| 训练标签 | `clip((hp_us − hp_opp)/20, ±1)`（**终局血差 / 20**） | `code/my_ai/train_value_net.py:19,58,100`、`code/my_ai/value_network.py:13` |
| 损失 | `MSE(tanh(v), target)` | 同上 |
| 部署输出 | `tanh(raw)` ∈ (−1, 1)，**不反归一化** | `flat_rollout_greedy.py:546-547`、`value_batch.py:60-61` |
| **HP 换算** | **1.0 单位 ≈ 终局血差 20 HP**（HP = 20 × v） | 标签定义 |

### 1.2 PPO critic（本任务的替代方案）

| 项 | 值 | 证据 |
|---|---|---|
| 奖励 | `r(t) = diff_p(t+1) − diff_p(t)`，`diff_p = hp_us − hp_opp`（**原始 base_hp**，不归一化） | `ppo_v3_collect.py:20-31,134-137,572-583` |
| 折扣 | **γ=0.98，按"该座位的每个决策"打一次折**（≈ 每回合一次，见下） | `ppo_v3_collect.py` 的 `settle()` + `ppo_v3.py:compute_gae` 按 `(game_id, seat)` 分轨迹 |
| 回归目标 | `G_t = Σ_k γ^k r_{t+k}`（λ=1 时 = `A + V`；`gae_lam=1.0` 已核实） | `ppo_v3.py:695-724` |
| 归一化 | `ret_norm=False`（ckpt 里 `ret_norm` 缺省/0）⇒ **没有 σ 缩放** | `ppo_v3_m14_g098_vsep/iter0080.pt` 的 `spec`/`log` |
| 输出 | **裸标量，单位就是 HP**（`hp_scale = 1.0`），**不 tanh、不 ×20** | 本文件 §1.3 的实测 |

⇒ **换算系数**：`critic 输出 [HP] = hp_scale(=1.0) × V`；`legacy 输出 [HP] = 20 × tanh(raw)`。
两者都是 HP 量纲之后，critic 的**语义更窄**：它只预测"**未来还能拿到多少**"，
已经实现的血差要靠 `hp_now` 补上 ⇒ 语义对齐版：

```
叶子得分(HP) = hp_now + γ^(leaf.round_index − root.round_index) · V(leaf)
             = 决策点的 base_hp 差 + 折扣后的"未来增量"
```

* 终局叶 ⇒ 直接给**真·终局总额** `diff(leaf)`（HP），不走网络；
* `γ^Δ` 用**回合数**差折算（Δ 实测 16 左右 ⇒ `γ^16 = 0.724`）；
* ⚠️ **`hp_now` 在同一决策内是常数** ⇒ 对候选排序**没有影响**（保留它是为了语义/可读性）。

### 1.3 ⚠️ 任务书指定的 ckpt **没有 critic**（必须写在最前面）

实测（`training_history/ppo_v3_e3_long/iter0150.pt`）：

```
critic = "none"         （spec.critic 与平铺字段都是 none）
gamma  = 0.98
policy_state 里 18 个键：enc.*, class_head.*, class_head_mlp.* —— **没有任何 value_head.***
```

E1/E2/E3 三条 PPO 线都**没训过 critic**（扫 `training_history/**/*.pt` 全部 ckpt 得到确认）。
有 critic 的只有 M14 四臂；其中 **γ=0.98 + 独立骨干（vsep）** 的唯一一个是
`training_history/ppo_v3_m14_g098_vsep/iter0080.pt`：

| 字段 | 值 |
|---|---|
| `critic` | `vsep`（**自己一套小 CNN**，与策略骨干不相交 ⇒ 正好符合"只取 critic 头"） |
| 参数量 | 31,457 |
| `gamma` / `gae_lam` | 0.98 / 1.0 |
| 训练读数（末 20 iter） | `explained_var ≈ 0.45`、`G_std ≈ 1.55 HP` |
| 本项目此前用途 | `docs/ppo_v3_pos_scorer_referee_20261120.md:114` 用它当值网做位置评分 |

⇒ 本实验**用这个 critic**；机制是通用的（`AZAI_LEAF_CRITIC_CKPT`），以后 E3 线训出 critic
只改一个环境变量。**结论只能代表"这个 critic"**，不等于"E3 的 critic 当叶子会怎样"。

## 2. 改动位置（默认路径一个字节都不碰）

| 文件 | 改动 | 默认行为 |
|---|---|---|
| `code/my_ai/az_intent/critic_leaf.py` | **新文件**：`CriticLeaf`（加载/批量前向/`hp_now + γ^Δ·V`/终局给真 HP）+ `load_critic_leaf()` + `LEGACY_HP_PER_UNIT=20` | 不被 import |
| `code/my_ai/az_intent/flat_rollout_greedy.py` | `__init__` 加 `self.critic_leaf = None`（+ 两个上下文属性）；`_leaf_values_with()` **开头**一个受保护的分支；`search()` 里**只在开关打开时**写决策点上下文 | `critic_leaf is None` ⇒ 分支恒 False，属性都不写 |
| `code/test_match/az_bridge_ai.py` | 读 `AZAI_LEAF_SRC`（默认空/`legacy`）；`critic` ⇒ `load_critic_leaf()` 挂到 `mcts.critic_leaf`；`_MECH_MATRIX` 加 `leaf_critic` 护栏；收尾加 `[leaf] 统计` 行（`n_states==0` ⇒ FATAL） | 开关不设 ⇒ 不 import、不加载、不打日志 |
| `code/test_match/az_bridge_ai_m52_criticleaf.py` | **新臂 A**：与 `az_bridge_ai_ppo_e3.py`（B）**逐字相同**，只多 `AZAI_LEAF_SRC=critic` + `AZAI_LEAF_CRITIC_CKPT` + `AZAI_EXPECT_MECH=cand_fn,leaf_critic` | — |
| `code/test_match/_selftest_leaf_src.py` | **自检**（任务书 ④ + 逐位不变指纹） | — |
| `code/test_match/_m52_criticleaf_time.py` | 从 stderr 日志抽每决策耗时 + critic 自证行 | — |

开关全表：

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `AZAI_LEAF_SRC` | 空/`legacy` | `legacy` = 现役；`critic` = 换 critic |
| `AZAI_LEAF_CRITIC_CKPT` | `training_history/ppo_v3_m14_g098_vsep/iter0080.pt` | critic 所在 ckpt（**加载不到 value 头就 raise**） |
| `AZAI_LEAF_CRITIC_GAMMA` | 空 ⇒ 用 ckpt 的 `gamma`（0.98） | 覆盖折扣 |
| `AZAI_LEAF_CRITIC_HP_SCALE` | `1.0` | 1 单位 critic 输出 = 多少 HP |

## 3. 默认路径逐位不变（自检）

**做法**：`_selftest_leaf_src.py --hash-only` 用**真引擎 + 真 `search()`** 在 18 个
（seed × 回合数 × 座位）决策点上跑 legacy 路径，把「候选束列表 + 每个候选分（`repr(float)`）」
做 sha256；`git stash`（只 stash `flat_rollout_greedy.py` + `az_bridge_ai.py` 两个**已跟踪**文件）
再跑一次，比对。

```
after = 18 条指纹 / before = 18 条指纹
Compare-Object ⇒ 无差异
⇒ ✅ 默认路径逐位不变（18/18 指纹相同，含候选集与浮点分的 `repr`）
```

**为什么这比"我读了一遍 diff"强**：走的是真 `build_engine()`（真值网、真 PPO 菜单、真 rollout
随机种子），比较的是**决策输出**而不是代码形态。

### 3.1 两臂 smoke（`code/test_match/_smoke_arm.sh`）

```
$ bash code/test_match/_smoke_arm.sh code/test_match/az_bridge_ai_m52_criticleaf.py 0 11
[arm] M52 criticleaf MODE=pos-only POSPIN=ppo PPO_CKPT=training_history/ppo_v3_e3_long/iter0150.pt
      TOPK=1 LEAF_SRC=critic LEAF_CRITIC_CKPT=training_history/ppo_v3_m14_g098_vsep/iter0080.pt
      EXPECT_MECH='cand_fn,leaf_critic'
[azai] [leaf] LEAF_SRC=critic CKPT=…\ppo_v3_m14_g098_vsep\iter0080.pt critic=vsep
       params=31,457 gamma=0.9800 hp_scale=1 term=hp_diff 口径: hp_now + gamma^Δ·V(leaf)
[azai] [mech] armed={'pospin': True, 'cand_fn': True, 'leaf_critic': True}
[azai] [leaf] 统计: … n_states=64 forward_s=0.04 dec_n=1 ms/叶=0.602
✅ 通过（启动断言 + 1 个真实决策 + 计数器）   rc=0、dec_max=0.17s

$ bash code/test_match/_smoke_arm.sh code/test_match/az_bridge_ai_ppo_e3.py 0 11
[arm] M43 E3+top1 … EXPECT_MECH='cand_fn'          # 没动过
[azai] [mech] ✓ 期望机制都被读到：{'cand_fn': 1}    # 没有 [leaf] 行（LEAF_SRC 不设 ⇒ 零日志）
✅ 通过   rc=0、dec_max=2.88s（首决策含首个大值网前向的预热）
```

⇒ A 臂的启动打印里**能直接看到 `LEAF_SRC=critic` 与 critic ckpt 路径**；
两臂 `_smoke_arm.sh` 都过（`[mech]` 行在、无 `[FATAL]`、真实决策跑过）。

## 4. 单元自检：legacy vs critic 的叶子打分**排序是否不同**（任务书 ④）

`python code/test_match/_selftest_leaf_src.py`（`--mode candidates`，默认）：

* 取 **18 个真实中局决策点**（seed 11/12/13 × 回合 80/160/240 × 座位 0/1），每个局面**手工枚举
  一组混合候选**（HOLD / 建塔最多 6 格 / 降级 2 / 升级 2），**候选集两种口径完全一样**；
* 每条候选按**现役 flat rollout 的同一口径**（同一随机出招、同一 `f(FLAT_SEED, 决策序号, 候选序号,
  采样序号)` 种子、H=16、`player==1` 先补一次 `advance_round`）生成 8 个叶子
  ⇒ **两种打分吃的是同一批叶子状态**；
* 同一批叶子分别用 `_leaf_values_with`（legacy：值网 + tanh）与 `CriticLeaf.values`
  （critic：`hp_now + γ^Δ·V`，HP）打分。

结果：

| 读数 | 值 |
|---|---|
| 决策点 | 18（候选集 18/18 相同） |
| **选中项（argmax bundle）与 legacy 不同的比例** | **10/18 = 55.6%** |
| 候选分 Spearman（中位 / min / max） | **+0.500** / −1.000 / +1.000 |
| 逐叶 Spearman（legacy vs critic 的**未来部分** γ^Δ·V） | **+0.4875** |
| 叶子符号不一致（`legacy>0` vs `γ^Δ·V>0`） | 268/784 = **34.2%** |
| legacy 叶子均值 ×20 | **+0.79 HP**（std **3.42 HP**） |
| critic 叶子均值（含 `hp_now`） | **−0.11 HP**（std **3.92 HP**） |

⇒ **排序不是完全相同**（否则必须判定"改动没生效"）。两个 HP 量纲后的**标准差只差 13%**
（3.42 vs 3.92 HP）⇒ "legacy 的 1 单位 = 20 HP"这个换算系数是**量级正确**的。

集成层面的同一件事（`--mode search`，真 `search()` 两次，`_decision_idx` 归零 ⇒ 同一批 rollout）：

| 读数 | 值 |
|---|---|
| 决策点 / 候选集相同 | 18 / **18** |
| 选中项不同 | **5/18**（其中 9 个决策点 `n_cand>1` ⇒ 在有选择余地的点上 **5/9 = 55.6%** 不同） |

（`n_cand=1` 的 9 个点两种口径**按构造**不可能不同，别把它们算进分母。）

## 5. 镜像 A/B（16 局，8 并发）

```
bash code/run_logged.sh m52_criticleaf \
  D:/anaconda3/envs/pytorch-gpu/python.exe -u _tmp_ladder.py --tag=M52_CRITICLEAF \
  --jobs=8 --retry-invalid 1 --final-sweep \
  --ai0=code/test_match/az_bridge_ai_m52_criticleaf.py \
  --ai1=code/test_match/az_bridge_ai_ppo_e3.py \
  7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r
```

* A（挑战）= critic 叶；B（对照）= legacy 叶（M44 口径，**一行没改**）；
* 座位约定：token 不带 `r` ⇒ A 坐 P0；带 `r` ⇒ A 坐 P1；
* Δhp = `hp_A − hp_B`（同一局里两臂各自的终局基地血）⇒ **正 = 挑战臂更好**。

### 5.1 胜负 / 配对 / 分座位 / Δhp

| 读数 | 值 |
|---|---|
| 有效局（`verdict=engine`） | **16/16**（`--retry-invalid 1 --final-sweep` 未触发重跑；墙钟 **2021 s**） |
| **A 胜 / B 胜** | **4 / 12 = 25.0%**（B 75.0%） |
| Wilson 95%CI | **[10.2%, 49.5%]**（二项双侧 p = 0.077） |
| 配对（A 2-0 / 1-1 / 0-2） | **0 / 4 / 4**（镜像配对分均值 0.500、方差 0.250） |
| Δhp(A−B) | **−4.31 ± 2.66**（se, n=16），median −4.0，range [−25, +19]，95%CI [−9.52, +0.90] |
| Δhp 按 seed 配对（n=8） | **−4.31 ± 2.17**，**t = −1.99**（逐 seed：−6, −8, −0.5, −15, −5, −5, −1, **+6**） |
| 分座位：A 坐 P0 | **2W-6L = 25.0%**（n=8），Δhp −5.50 ± 2.61 |
| 分座位：A 坐 P1 | **2W-6L = 25.0%**（n=8），Δhp −3.12 ± 4.80 |
| 硬断言 | `illegal=0`（两侧全部 16 局，`RESULT` 行的 `illegal=0`）、`mismatch=0`、`verdict=engine` 16/16 |
| 护栏 | A 的 16 个进程**全部**有 `[leaf] LEAF_SRC=critic` + `[mech] armed={… 'leaf_critic': True}`，`[FATAL]` **0** 次；B 的 16 个进程**没有**任何 `LEAF_SRC` 行（默认路径没被碰） |

### 5.1.1 机制读数（本实验真正有用的产出）

| | A（critic 叶） | B（legacy 叶） | 差 |
|---|---|---|---|
| 非空操作 / 局 | **104.6** | 78.9 | **+32.6%** |
| 建塔 / 局 | **48.8** | 37.7 | +29.5% |
| 降级 / 局 | **42.2** | 27.6 | **+53%** |
| 闪电 / 局 | 13.6 | 13.6 | **0（逐位相同）** |
| 建塔落点（座位归一）x=4 占比 | 16.9% | 17.9% | ≈同 |

⇒ critic 叶**没有**改变"位置偏好"，而是把它推成"**更爱花钱**"：建塔/降级都变多，
闪电（唯一有固定 90 币门槛的 op）一次不差。这个方向与"它更差"一致
（M24 已实测：降级套现是当前策略的**主要失误来源**）。

### 5.2 每决策耗时（**比赛 10 s 上限**）

由 `python code/test_match/_m52_criticleaf_time.py --tag=M52_CRITICLEAF` 从每个 AI 进程的
`决策耗时: n=… p50=… p95=… max=…`（收尾行；被 bridge 硬杀时用最后一次"每 25 决策"的累计行）聚合：

| 臂 | 局 | 决策数 | p50（中位） | p95（中位） | 单局 max（中位） | 全局 max | ≥10 s 条数 |
|---|---|---|---|---|---|---|---|
| A（critic 叶） | 16 | 8008 | **0.48 s** | **3.05 s** | **3.77 s** | **4.19 s** | **0** |
| B（legacy 叶） | 16 | 8009 | 0.57 s | 3.74 s | 5.07 s | 5.39 s | **0** |
| 相对 | | | **−15.8%** | **−18.4%** | −25.6% | −1.20 s | |

* 收尾行完整度：`决策耗时` 的**最终行** A 8/16、B 7/16 个进程（bridge `terminate()` 常常打断
  atexit；其余用最后一次"每 25 决策"的累计行兜底，最多少最后 <25 个决策）⇒ 表里的数不是缺数据，
  而是"每个进程取 n 最大的那一行"。`illegal=0` 以 **`RESULT` 行**为准（16/16 局、两侧都是 0）。
* critic 叶子自身的成本（A 臂 `[leaf] 统计` 行；**8/16 个进程**有这行，另外 8 个被 bridge 硬杀在
  atexit 之前 —— 与 `决策耗时` 收尾行的缺失是同一件事）：
  **736,664 个叶子 / 0.75 ms 每叶**（31,457 参数的小 CNN，`forward_s` 累计 552 s）。
  单进程示例（seed10 P1，430 决策）：`n_states=52,433 forward_s=42.24 ⇒ 122 叶/决策、0.81 ms/叶`
  ⇒ **critic 前向在一局里只花 ~42 s，占该局 430 个决策总耗时的一小部分**。
  legacy 是 4.5 M 参数的 `posnet_A_k5_m32` 的 `value_state`，同一批叶子要贵一个量级
  （它的叶子耗时没有单独日志行，只能从总决策耗时看：p50 差 **+0.09 s**、p95 差 **+0.69 s**）。
* **两臂 `≥10 s` 都是 0 条**（每个进程的最后一条 `dec_ge10=0`），离 10 s 红线还远；
  单局 max 从 5.39 s（legacy）降到 4.19 s（critic）。

### 5.3 判定（按任务书预注册判据）

| 判据 | 结果 |
|---|---|
| A ≥58%（≥10/16） | ❌ **25.0%**（4/16） |
| Δhp 显著为正（`Δhp + se > 0`） | ❌ `−4.31 + 2.66 = −1.65 < 0`（按 seed 配对 t = **−1.99**，方向是**负**） |
| **结论（旧公式）** | **旧公式 + 该 critic 的组合明显更差 ⇒ 当时不进 BASE**；修正公式后需重测，不能由本行否定 critic 叶路线。 |

**必须一起读的三点**：

1. 判据是单向的（"更好"）。本批落在**反向**：25%、Δhp −4.31、t≈−2.0（n=16 的二项双侧 p=0.077）
   ⇒ 说"它更差"是**有信号的方向**，但"差多少 HP"不稳（se 2.66）;
2. **只代表这一个 critic**（M14 F 臂的 vsep，γ=0.98，`explained_var≈0.45`），
   E3 线**没有** critic 可测（§1.3）⇒ "PPO critic 当叶子"这个更宽的命题仍未验证；
3. 耗时那一半是**稳的**：31k 参数的 critic 比 4.5 M 的值网便宜，p50/p95/max 全部更低，
   而且 `≥10 s` 一条都没有 ⇒ "**想省时间可以换小评估器**"这条成立，代价是强度。

## 6. 复现

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ① 单元自检（同局面同候选，排序是否不同）
$P code/test_match/_selftest_leaf_src.py --seeds 11,12,13 --rounds 80,160,240 \
   --json training_history/m52_selftest.json
# ② 集成自检（真 search 跑两次）
$P code/test_match/_selftest_leaf_src.py --mode search --seeds 11,12,13 --rounds 80,160,240
# ③ 默认逐位不变（改代码前后各跑一次 `--hash-only` 比对）
$P code/test_match/_selftest_leaf_src.py --hash-only --seeds 11,12,13 --rounds 80,160,240
# ④ 两臂 smoke
bash code/test_match/_smoke_arm.sh code/test_match/az_bridge_ai_m52_criticleaf.py 0 11
bash code/test_match/_smoke_arm.sh code/test_match/az_bridge_ai_ppo_e3.py 0 11
# ⑤ 镜像 16 局 + 读数
bash code/run_logged.sh m52_criticleaf $P -u _tmp_ladder.py --tag=M52_CRITICLEAF --jobs=8 \
  --retry-invalid 1 --final-sweep \
  --ai0=code/test_match/az_bridge_ai_m52_criticleaf.py \
  --ai1=code/test_match/az_bridge_ai_ppo_e3.py 7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r
$P code/test_match/_m51_tiebreak_ab.py --tag=M52_CRITICLEAF \
  --a=az_bridge_ai_m52_criticleaf --b=az_bridge_ai_ppo_e3     # 胜负/配对/座位/Δhp
$P code/test_match/_m52_criticleaf_time.py --tag=M52_CRITICLEAF   # 每决策耗时
$P code/test_match/_m52_opmix.py --run training_history/runs/20261123_105940_m52_criticleaf
                                                              # 动作混合（§5.1.1）
```

（`_m51_tiebreak_ab.py` 是**同一份日志解析器**（RESULT 行 + 逐回合 `p0(...)/p1(...)` 反查座位），
名字里带 M51 只是因为它是那次实验写的；本批只用了它的胜负/配对/座位/Δhp 那一半读数。）

## 7. 未覆盖 / 已知边界（**必须一起读**）

1. **不是任务书指定的 critic**：`ppo_v3_e3_long/iter0150.pt` 没有 value 头（§1.3）⇒ 用的是 M14 F 臂的
   vsep critic。**"E3 的 critic 当叶子"仍未验证**（不存在该 ckpt）。
2. **V 是策略相关的**：M14 F 臂的行为策略 ≠ 现役搜索策略 ⇒ 严格说 V 是 off-policy 估计；
   它的 `explained_var≈0.45` 是在**自己的**数据上算的，迁移到搜索的叶子上没有验证。
3. **`hp_now` 对排序无影响**（同决策常数）。所以本实验实际比较的是
   「`tanh(终局血差/20)`」vs「`γ^Δ·V^π`」——语义对齐只在"量纲/可读性"上成立。
4. **A 臂的 PPO 类先验/位置层**与 B 完全相同（同一个 E3 ckpt、同 `s1hp`），所以差异只来自叶子。
5. **n=16**：胜率 ±1.96se ≈ ±24.5pp ⇒ 只有 Δhp 的配对检验有一点分辨力（本批的 se 见 §5.1）。
6. **critic 只吃 42 维 stats + board**（与 legacy 同一编码器）；`AZAI_FEAT_FIREABLE=1`（66 维）时
   两者都会因为维度不符而 raise（本实验没开）。
