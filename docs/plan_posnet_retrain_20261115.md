# 计划：位置网重训（RNG 重掷平均的位置标签）

日期：2026-11-15（v2 修订：标签口径改为「重掷引擎 RNG 的期望效应」，并新增 RNG 可靠性前置探针）
状态：待开工（**第 0a 步「RNG 重掷可靠性」只读，必须先做**）
定位：独立于 PPO 也必做的一条支线（`docs/plan_rl_pipeline_20261115.md` §1.1）；也是「搜索+蒸馏」里
唯一被实测证明"搜索能带来强度"的轴（`docs/alphazero_auto_iteration_design_20261107.md:35`）。

---

## 0. 现状与历史（为什么以前重训不涨）

### 0.1 现役位置网 `posnet_A_k5_m32.pt`（`docs/position_net_recall_history_20261029.md`，口径 B）

| 动作类 | @1 | @4 | @24 | 随机基线 @1/@4/@24 |
|---|---|---|---|---|
| 总体 | 7.9% | 22.7% | 81.3% | 3.4 / 13.3 / 74.9 |
| 建塔 | **14.0%** | 35.6% | 91.4% | 3.2 / 12.7 / 73.9 |
| 闪电 | 1.9% | 11.5% | 48.1% | 0.5 / 1.9 / 11.5 |
| 降级 | n=2 ⚠ 不可评 | | | 50 / 100 / 100 |

口径 A（亚军实际走法）：**闪电 @24 = 随机 7–9 倍（唯一真强信号）**；建塔 @1 只 = 随机 1.5–2.9 倍。

### 0.2 三条历史结论

1. **12 个训练配方里 11 个把建塔 @1 压低**（14.0% → 10.5~13.7%），同时把 @24 抬高 ⇒ 头部钝、整体名次好；
2. **建塔位置图 vs 1-ply 优势 Spearman 仅 +0.046（≈随机）**，闪电 +0.738（`docs/findings_flat_rollout_vs_tree.md:140-147`）；
3. **代理指标三次与棋力脱钩**（`prior_ceiling_20261026.md:235-248`，其中一次反向：离线 recall 最高 → 实战 28.1%）。

历史归因（`prior_candidate_fix_research_20261029.md` §A.3）：主因是下游 78% 决策被钉成 HOLD（位置网没上场）；
次因是教师与「赢」不对齐 + 建塔通道无可学信号。**⚠️「78% 钉 HOLD」这条在 decode 修复 + unified 之后要重测。**

### 0.3 正面证据

反事实落点探针（`docs/counterfactual_probe_20261112.md` §11）：**posnet argmax 落点 = +3.724 HP**，
已榨到「随机 → 最优」的 **84%** ⇒ 闪电落点基本不是瓶颈，但**位置轴确实能造出 HP 差异**，只是各类大小不同。

---

## 1. 为什么必须「重掷引擎 RNG」（v2 核心改动）

### 1.1 引擎随机性的实测事实（`docs/engine_rng_survey.md`）

- 唯一随机源 = 48-bit LCG `rng_state`（`s ← 25214903917·s+11 mod 2^48`），**单一状态**；
- **85–89% 的抽样来自「每只蚂蚁每回合的走位 softmax 抽签」**（`game.cpp:1217`），其余是刷怪/传送/武器漂移/魅惑；
- 一条 440 回合真实对局共抽 **5344 次（12.2 次/回合）**；
- `m1_support.cpp:414` clone 连 `rng_state` 一起 clone ⇒ **同起点+同动作序列 ⇒ 同一条 RNG 流 ⇒ 同一个叶子**
  （这正是 `flat_rollout_greedy.py:66-69` 里"idle 模式 samples=1/16/64 分数逐位相同"的根因）。

⇒ **终局血差里有大量成分是「蚂蚁走位抽签」在 200+ 回合上的累积**，那是环境噪声，不是位置效应。
而且它是**确定性**的 ⇒ **重复跑同一个 rollout 完全无法降它**（重复给同一个数）。

### 1.2 正确做法：把环境随机性**采样出来**，而不是冻住

引擎暴露 `get_rng_state / set_rng_state`（rng-variant 构建：`code/cpp_engine/probe_rng/build_probe_pyd.py`、
`code/my_ai/az_intent/rng_engine.py`；已在用：`code/test_match/probe_engine_rng.py:524`）。
⇒ 在决策点把 `rng_state` 重掷成不同值，**跑 K 次取平均**，等价于对环境随机性做蒙特卡洛，噪声方差降 √K。

### 1.3 「重掷 RNG 在真实游戏里不会发生」——分布问题怎么算

**这不是问题，因为我们要估的量本来就不是"这一条 RNG 流下的反事实"。**

| 估计量 | 含义 | 能不能学 |
|---|---|---|
| **定流反事实**（现役 idle rollout 就是） | "在这一条具体 RNG 流下，A 格比 B 格好多少" | ❌ 它是流实现的混沌结果，**从棋盘特征不可预测** ⇒ 对网络就是纯标签噪声 |
| **期望效应**（重掷平均） | "在环境随机性的所有实现下，A 格平均比 B 格好多少" | ✅ 这才是我们要的「位置好坏」 |

- 真实游戏里你只能观察**一条**流，所以「同一局面换一条流」确实不可发生——**但这正是"噪声"的定义**：
  我们想要的信号是「跨流的期望效应」，而单条流的实现是实现噪声；
- 做法在 RL 里是标准操作：随机环境里评估动作价值，用的是**对环境随机性的期望**，不是单条采样的实现
  （MCTS 在随机环境里也是取期望；完全信息蒙特卡洛对随机发牌也是"多次决定性化 → 取平均"）；
- 分布上：`rng_state` 是 LCG 的**状态**（对状态空间是置换），从任意点往后看抽出的均匀数近似 iid；
  真实局面上的 `rng_state` 本身也是"任意一点"，所以**均匀重掷与"从真实状态继续"在后续抽签分布上等价**
  （`docs/engine_rng_survey.md:52` 也确认 clone 就是一次 64-bit 拷贝、`set_rng_state` 只改这一个状态）。
  ⚠️ 两个**不受**影响的东西：信息素（`_init_pheromone(seed)` 建局时定，属棋盘状态，clone 会带走）、
  以及"每回合抽多少次"（由局面决定，不由流决定）—— 所以重掷只换"抽出来的值"，不换"抽多少"。

### 1.4 硬约束（写死）

> **重掷只能用于标定/采集标签，绝不能进搜索 rollout。**
> `docs/engine_rng_survey.md:441` 明确：一旦在 rollout 里 `set_rng_state`，该 rollout 的局面在这个 seed 下**永远不会出现**
> ⇒ 会破坏搜索的局面一致性与缓存键假设（`flat_rollout_greedy.py` 的 `rollout_rng_key="state"` 就是为此设计的）。

---

## 2. 第 0a 步：RNG 重掷**可靠性**探针（先做，纯只读）

目的：在花大成本采集标签之前，先证明「重掷」这个工具可用、并且量化它的噪声量级。

| # | 检验 | 做法 | 判据 |
|---|---|---|---|
| R1 | **可复现** | 同一 `rng_state` 设两次 → 终局摘要逐位相同 | 必须 100% 同 |
| R2 | **多样性** | 同一 (决策, 格) × K=16 个不同 rng_state → 终局 HP 的分布 | 分布非退化（不是全同一个数）；记录 std |
| R3 | **重掷是否主导** | 同决策点：**within-cell across-stream** std vs **between-cell** std（K=8/格） | 若 within ≫ between ⇒ 终局标签在该类上不可用 |
| R4 | **收敛** | 同一格 mean Δ over K = 2/4/8/16/32 的稳定性（SE） | 找到"够用的 K"（SE ≲ 0.3·between-cell std） |
| R5 | **排序稳定性** | 同决策点内，用流 A 排的格序 vs 流 B 排的格序 Spearman；再 vs "K 次平均"的排序 | 单流排序不稳 ⇒ 支持用平均 |
| R6 | **对照 idle** | 不重掷（现役确定性 idle）算出的 Δ，落在"单流分布"的什么位置 | 若它是离群实现 ⇒ 现役标签本身就是坏实现 |
| R7 | **成本** | 每格实测 ms：H=16/32/64/终局 × 是否带 value 前向 | 用于定 H、K 与总预算 |
| R8 | **部署链可用性** | 确认 `set_rng_state` 在**部署用 pyd** 上可用（`code/test_match/smoke_rng_perturb_deploy.py` 有先例），以及是否要切 rng-variant 构建 | 不可用则本计划整体要改（退回短视界 + 多局面） |

规模：3-5 个决策点 × 2 个类（建塔/闪电，各 ~10 格）× K=16 ⇒ 几百次 rollout，**分钟级**。

---

## 3. 第 0b 步：视界扫描 + 方差分解（= 真正的「天花板」）

对每个类，抽样决策点 × 每合法格 × K 次 RNG 重掷，在 H = 16 / 32 / 64 / 终局 四个视界上各算一遍：

```
within-cell 方差  V_win  = mean_cell Var_over_streams( Δ )
between-cell 方差 V_bet  = Var_cell( mean_over_streams( Δ ) )
SNR = (V_bet − V_win/K) / V_win        # 扣掉残余噪声后的信号/噪声
spread = max_cell E[Δ] − min_cell E[Δ]  # 该类位置效应到底能差多少 HP
```

**判据**：
- `spread ≲ 1HP` 且 `SNR ≲ 1` ⇒ 该类位置**没有可学信号**（跟网络无关），不训；
- 否则按 `SNR` 从高到低排序，只训有信号的类；同时用 **H 扫描**决定：哪个最便宜视界与终局的排序一致性够高
  （`Spearman(E[Δ_H], E[Δ_terminal]) ≳ 0.7`）。

预期（待验）：闪电 spread 大（已知 +3.7~4.4 HP 量级）、建塔 ❓、降级 ❓（历史支撑集只有 2 格 ⇒ 大概率不可评）。

---

## 4. 标签设计（v2）

### L1 主标签：H 回合 × K 次 RNG 重掷的**期望 Δ**（由 0b 定 H、由 0a 定 K）
- `Δ(cell) = mean_{k=1..K} [ V(s_H(cell, stream_k)) − V(s_H(HOLD, stream_k)) ]`
  （或终局口径；两者由 0b 的 horizon sweep 决定用哪个）；
- **归一化：类内 per-decision z-score**：`(Δ − mean_cells Δ) / std_cells Δ`
  ⇒ 每决策点等权、自动消掉"减不减 HOLD"的问题（差一个常数被 z 消掉）、消掉类的量纲差；
- target clip ±3σ（防单点异常主导梯度）；
- ⚠️ 不再需要专门减 HOLD（排序损失下无意义；回归口径下减决策点均值等价）。

### L2 对照标签：192 局 dump 的 `n_visits` 蒸馏（成本 0）
- 现役搜索自己的位置偏好；**必须先做一致性检查**（visit 分布 vs L1 的 E[Δ] 排序相关，≈0 则弃用）。

### L3 仅作对照：值网 rollout 排序（历史教师）——已证与棋力脱钩，不作主标签。

---

## 5. 数据采集（复用 + 升级 `collect_pos_rollout_teacher.py`）

现状已能对「每类每合法格」打 rollout 分（安静 rollout，256 回合），并已修掉两个真 bug（局面不推进、坐标轴序）。要升级：

1. **支持 RNG 重掷 × K**：每格跑 K 条流（`set_rng_state` 由 `(decision_id, cell, k)` 确定性派生，保证可复现）；
2. **同时记录 HOLD 基线**（同 K 条流）⇒ 直接产出 Δ；
3. **多视界落盘**：H=16/32/64/终局各自的值（或至少 H 与终局两个），供 0b 的 horizon sweep 与训练期选口径；
4. **超武类 17–20 的位置口径**：历史坑——类 18 的 op 位置字段不适用 `_op_matches_cell`（271 格全判"位置不符"）
   ⇒ 先只训 0–16 经济类；
5. **升级类（12）跳过**：`arg0 = tower_id` 不是坐标 ⇒ 位置轴对它无意义（要做得单独立档「选哪座塔升」）。

规模：pilot 30 局 / 8 workers；按 0b 结果决定扩到 90–200 局。

---

## 6. 训练与验收

**训练**：只训 `pos_state`（trunk 冻结起步）；损失 = **软 listwise CE（带温度 τ）**
`CE( softmax(z(Δ)/τ), softmax(pred/t) )`，τ 扫 0.2/0.5/1.0；
⚠️ **禁止 MSE/Pearson**——历史 12 个配方里 11 个把建塔 @1 从 14.0% 压到 10.5~13.7%，就是这类损失钝化头部。

**监控指标（不看值网 recall）**：`argmax 格的 Δ 分位`、`Spearman(pred, E[Δ])`、`top-1 = 最优格的比例`。

**验收三层**：

| 层 | 内容 | 判据 |
|---|---|---|
| ① 离线 | 每类 `Spearman(pred, E[Δ])` + argmax Δ 分位 | 显著优于 incumbent（同口径） |
| ② 搜索内（只读） | 装进搜索，用 `counterfactual_posnet_*` 框架量落点 HP | 落点提升（闪电基线 +3.724） |
| ③ 镜像 A/B | `posnet_new vs posnet_A`，**只改 posnet**，32 局 `--paired-sides` | 胜率 >50% 或 Δhp > 0；并读「能放就放释放率 / 闪电·局」 |

**② 不过不许上 ③**（历史上"离线变好实战不涨"的坑）。

---

## 7. 已知坑

1. **坐标轴序**：`mask[ch, x, y]`，npz 的 `cell` 存 `(row, col) = (y, x)`（`collect_pos_rollout_teacher.py` 头部 + `train_pos_rollout.py:13-14`）；
2. **类 18 的位置字段**不适用旧匹配器；
3. **升级类的位置是 tower_id**，不是格子；
4. **训练易钝化头部**（建塔 @1 14%→10.5%）⇒ 用「argmax Δ 分位」当主指标；
5. **下游上场率**：若仍 78% 决策钉 HOLD，位置网提升带不来强度（decode 修复后需重测）；
6. **RNG 重掷绝不能进搜索 rollout**（§1.4）；
7. **K 太小会引入"平均不收敛"的偏置**：0a 的 R4 要先定 K。

---

## 8. 顺序

| 步 | 内容 | 备注 |
|---|---|---|
| **0a** | **RNG 重掷可靠性探针**（R1~R8） | 只读；决定这条路是否成立 |
| **0b** | **视界扫描 + 方差分解**（每类 SNR / spread） | 决定"训哪些类、用哪个 H、K 取多少" |
| 1 | 采集升级（RNG 重掷 × K、HOLD 基线、多视界）→ pilot 30 局 | 复用 `collect_pos_rollout_teacher.py` |
| 2 | L1 标签 + 训 `pos_state`（head-only，软 CE） | 主指标 argmax Δ 分位 + Spearman |
| 3 | 离线闸门 ① → 搜索内落点探针 ② | ② 不过不许上 A/B |
| 4 | 镜像 A/B ③（32 局，只改 posnet） | 胜率/Δhp/释放率/闪电·局 |
| 5 | 若 L1 成立 → 试 L2（visit 蒸馏）对照 | 先做一致性检查 |

---

## 9. 参考

- **RNG 事实**：`docs/engine_rng_survey.md`（消费点、12.2 次/回合、clone 连 rng_state 一起克隆、重掷的边界）；
  `docs/engine_rng_impl.md`（`set_rng_state` 构建与 parity）；
- 历史 recall：`docs/position_net_recall_history_20261029.md`；
- 「重训不涨」归因：`docs/prior_candidate_fix_research_20261029.md` §A；
- 教师与棋力脱钩：`docs/prior_ceiling_20261026.md`、`docs/day_summary_20261027.md`；
- 建塔通道无信号：`docs/findings_flat_rollout_vs_tree.md:140-147`；
- 落点反事实：`docs/counterfactual_probe_20261112.md` §11；
- 脚本：`code/my_ai/az_intent/collect_pos_rollout_teacher.py`、`train_pos_rollout.py`、`code/my_ai/az_intent/rng_engine.py`。
