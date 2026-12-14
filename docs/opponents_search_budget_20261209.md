# 冠军 / 亚军 一次决策的搜索预算量化（只读源码 + 只读历史日志）

> **这篇管什么**：回答"冠军（ant-war2-magica-v3）与亚军（cpp_lure_v4）在一次决策里到底做多少次
> rollout / 搜索、搜索多深、分支多宽、有没有模拟对手"，并与我们自己的 `s1hp` / `flat rollout` / 旧 UCB 对比倍率。
>
> **做法与纪律**：全程**只读**（grep/read 源码、读已有 `match_results/` 历史日志），
> **未编译、未跑对局、未改动 `其他版本ai/` 与 `Ant-Game/`**。
>
> **关键结论先说**（详见 §1/§4）：
> 1. **亚军是"极宽 × 浅"**：每决策实测 **平均 13,558 次 rollout**（中位 14,250，最大 21,350），
>    每次只推 **8 回合**（闪电臂 10 回合）⇒ 约 **10.8 万回合模拟/决策**；
>    而且**模拟对手**（敌方蚂蚁按行为分布随机采样）。它比我们 flat 的 rollout 数多 **~212×**，
>    但深度只有我们的 **1/2（对 flat）/ 1/4（对 s1hp）**。
> 2. **冠军是"极窄 × 深 9 回合 × 50 次树搜索"**：`max_simulations=50`、`max_round=root+9`，
>    但实测每个节点只展开 **平均 1.27 个孩子（最大 8）**，叶值用**纯手工启发式**（**没有任何随机 rollout**，
>    `kDefaultRolloutHorizon=40` 是死代码）。**不模拟对手**（`player_to_act` 从不翻转）。
> 3. 强度**不能**只用搜索量解释：亚军的量级（~10 万回合）确实碾压我们；冠军的量级反而**比我们小**，
>    它的强度来自"每个节点一次完整 planner 重规划 + 分蚁分解 + 手工估值"，以及**~5 s/决策**的墙钟投入。

---

## §1 结论表

| 维度 | **冠军** `ant-war2-magica-v3` | **亚军** `cpp_lure_v4` | **我们 s1hp** | **我们 flat rollout** |
|---|---|---|---|---|
| 搜索形态 | **真 MCTS**（PUCT，`pb_c_base=19652`, `pb_c_init=1.25`），树内按"回合 → 目标敌蚁 → 候选 arrangement"逐层展开 | **无树**：模板候选（base×lure×lightning 叉积去重）上的**扁平 UCB bandit** + 浅随机 rollout + 手工启发式 | 预筛 top-K + 逐格 `clone` 单步反事实 | 扁平随机 rollout + 叶值网（可选稀疏 UCB） |
| 每决策模拟次数 | **上限 50**（`request.max_simulations = 50`）；实测 25.3% 用满 50，19.9% 落在 1~49（其中被 5 s 截断的 `[MCTS:TimeLimit]` 行共 1,508 条 ≈ 16.8%，截断时中位 33 次），54.8% 在 sim=0 就早退（根全 pass）；日志均值 18.7 | **动态，实测平均 13,558 / 中位 14,250 / 最大 21,350**；单臂目标 125 次，闪电组总额 600 次 | **1 + K 次 clone**（`K = TOPK_DEFAULT 24`，部署常用 8）⇒ **9 ~ 25 次** | **64 次**（`AZAI_FLAT_ROLLOUTS=64`） |
| 深度 H | **9 回合**（`max_round = root_round + 9`），不迭代加深 | **8 回合**（`long_eval_horizon=8`）/ 闪电臂 **10 回合**（`lightning_horizon=10`），中途 4 回合取一次 mid-eval，不迭代加深 | **32 回合**（`H_DEFAULT=32`） | **16 回合**（`AZAI_FLAT_HORIZON=16`） |
| 分支 | MCTS 理论上限 32（`kMagicaMctsMaxExpansionProposals`），**实测每节点 1.27 个孩子（中位 1，p90 2，最大 8）**；闪电另走独立模块，候选 ≈ `7 × 敌方战斗蚁数 + 1` 格 | 臂数 = 候选 plan 数，**实测中位 190（4 ~ 337）**；闪电臂只取"距棋盘中心 hex ≤ 5"的 **91 格** | 闪电：271 格预筛到 **top-K(8~24)**；建塔：~31.5 合法格全估 | 候选 `k=24`（部分配置 48） |
| 是否模拟对手 | **否**。树里只有我方落子（`acting_player = parent.player_to_act`，根固定为我方，从不翻转；`OpponentOf()` 定义了但**零调用**），对手在模拟里等于"不出招" | **是（简化版）**：`simulate_round()` 让**双方所有蚂蚁**都按行为分布随机采样移动；但 `ignore_enemy_spawns = true`（对手不再刷蚂蚁） | **否**（`clone` 后**双方 idle** 推进 H 回合） | **是**（对手随机动作 + 衰减）；也可 `rollout_mode=idle` |
| 时间预算 | `kMagicaV2MctsBudgetMs = 5000`（减掉 thunder 预算后取 max(2000, 剩余)）；**实测截断点 ≈ 5.0 s** | `action_time_budget_ms = 6000` 硬顶 + `action_target_time_ms = 4500` 软目标；**实测平均 1.4 s、最大 3.0 s ⇒ 预算从未打满** | **无时间预算/无秒表**（成本 = K+1 次 clone × H=32，只按 K 控；`light_s1hp.py` 里 `t_roll_ms` 只记不判） | `max_total_rounds = 39_000 ≈ 2.45 s`（62.7 µs/回合）；旧 UCB ≈ **5.9 s/决策** |
| 超限降级 | `status != ok` 且无可用根孩子 ⇒ **只保留 thunder/pre-thunder 动作 + 否则 pass**；有可用根孩子则降级继续用 best-visit 孩子 | `over_budget()` 到点 **break**，剩余臂少采样，但仍按已有均值排序输出 | — | — |
| 官方单回合上限 | 10 s（`Ant-Game/README.md:19`） | 同 | 同 | 同 |

---

## §2 冠军证据（`其他版本ai/ant-war2-magica-v3/main.cpp`，25,671 行，单文件）

> 该文件 1.48 MB，**未整份读**；全部用 grep 定位。行号对应当前仓库版本。

### 2.1 是 MCTS，不是 rollout / 贪心

- `main.cpp:16113` `constexpr int kMagicaMctsMaxNodes = 100000;` —— 树节点池上限。
- `main.cpp:23645-23649` `class MagicaMcts final { MagicaMcts() : nodes_(kMagicaMctsMaxNodes) {} ... }`
- `main.cpp:24030-24031` 主循环：`for (int simulation_index = 0; simulation_index < request.max_simulations; ++simulation_index)`，
  循环内第一件事就是 `if (IsSearchTimeLimitExceeded(request, search_start)) break;`（时间截断）。
- `main.cpp:24055` 每次模拟 `Env simulation_env = root_env_.Clone();`，然后
  `24062` 选择/下降、`24075`+`24489-24511` PUCT 选孩子、`24603-24610` `BackupValue`（值统一存"根视角"，不翻符号）。
- 选孩子的探索项：`main.cpp:24496` `pb_c = log((parent_visits + pb_c_base + 1)/pb_c_base) + pb_c_init`，
  `24503` `exploration = pb_c * child.prior * sqrt(parent_visits) / (1 + child.visit_count)` —— 标准 PUCT。
  `pb_c_base=19652.0f`、`pb_c_init=1.25f` 见 `main.cpp:16218-16219`。

### 2.2 每决策模拟次数 = 50（上限）

- `main.cpp:26821-26826`（唯一下发搜索请求的地方）：
  ```cpp
  magica::MagicaSearchRequest request{};
  request.max_simulations = 50;
  request.max_round = root_env.RoundIndex() + 9;
  request.max_search_time_ms = ComputeMagicaV2MctsBudgetMs(thunder_elapsed_ms);
  ```
- `main.cpp:26829` `const magica::MagicaSearchResult result = mcts_.Search(request);`
  （注意 `main.cpp:26766` 那行日志文本写的是 `max_sim=20`，是**过时的日志字面量**，实际值以 26822 的 50 为准。）
- **实测**（只读日志 `match_results/us_vs_external/_stale/NONHOLD_VS_CHAMPION_A_20261030_101733/*.log`，
  48 个文件 / **8,973 次决策**，解析 `[Policy] Collect: mcts_search returned status=… sims=N`）：

  | sims | 次数 | 占比 |
  |---|---|---|
  | 0（根全 pass，早退） | 4,917 | 54.8% |
  | 50（用满） | 2,273 | 25.3% |
  | 1 ~ 49（多数是被 5 s 截断） | 1,783 | 19.9% |

  均值 **18.7**，中位 0（因为一半以上决策根本不用搜）。
- **时间截断的实证**：同批日志有 **1,508** 条 `[MCTS:TimeLimit] round=… sim=… elapsed_ms=… limit_ms=…`；
  截断时 `elapsed_ms` **中位 5,046 ms、p95 5,359 ms**（均值 11,573 ms 被下面那条离群值拉高，不用），
  `limit_ms` 绝大多数落在 4,825 ~ 4,999（= 5000 − thunder 耗时）；截断时 `sim` **中位 33、均值 32.6、最大 49**。
  ⇒ **"50 次"是软目标，真实代价约 5 s**；由截断样本反推 **一次模拟 ≈ 150 ms**
  （5 s ÷ 中位 33 次；而能跑满 50 次的决策说明 5 s ÷ 50 = 100 ms 是**下界**）⇒ 估 **100~150 ms/次**，
  远贵于一次随机 rollout（见 §4.2 的单位成本表）。
  （有 1 条 `elapsed_ms=4,876,130` 的离群值，疑似进程被挂起/时钟异常，已排除。）

### 2.3 深度 = 9 回合

- `main.cpp:26823` `request.max_round = root_env.RoundIndex() + 9;`
- 判定在 `main.cpp:23743-23752` `IsHorizonCutoffLeaf()`：`env.RoundIndex() >= request.max_round` 即视为 horizon 叶。
- 树的一层不是"一个动作"，而是**同一回合内的一个目标敌蚁**：`main.cpp:24540-24564`
  用 `parent.target_count / target_offset` 在**同一回合**内逐只敌蚁推进，只有 `child_round_end` 为真时才
  `mcts_round++` 并 `StepRound()`（`24589`/`24599`）。
  ⇒ 语义上是 **≤9 个整回合 × 每回合 ≤ `target_count` 只目标敌蚁** 的链。
- **无迭代加深**：`max_simulations` 固定 50，`max_round` 固定 +9，代码里没有"逐步加宽/加深重跑"的结构。

### 2.4 分支 = 每节点实测 1~2 个（上限 32）

- 上限：`main.cpp:16116` `constexpr int kMagicaMctsMaxExpansionProposals = 32;`
  超限直接报错：`main.cpp:24515-24517`（`expansion.proposals.size() > 32 ⇒ kEvaluatorFailed`）。
- 候选生成：`main.cpp:22862` `AppendPlannerResult(sim_value_arranger_.GenerateArrangement(context, target_ant_ids, target_offset))`
  ——**只针对当前这一只目标敌蚁**生成 arrangement；`22871-22874` 那句 "root candidate count exceeded legacy threshold 32"
  只是**告警**，不是截断。
- **实测分支因子**（同批日志 `[MCTS:ExpandResult] … child_count=N`，**145,067 条展开**）：

  | child_count | 1 | 2 | 3 | 4 | 5~8 |
  |---|---|---|---|---|---|
  | 次数 | 109,735 | 31,717 | 2,841 | 746 | 28 |

  均值 **1.27**、中位 1、p90 = 2、最大 **8**。
  ⇒ 冠军的树**极窄**：绝大多数节点是独苗，只在少数分叉点做二选一（"32 上限"从未被逼近）。

### 2.5 叶值 = 纯手工启发式，**没有随机 rollout**

- `main.cpp:22611-22618`：回合末节点直接用
  `expansion.root_value = ComputeRoundBoundaryRootValue(*planning_env, self_player, distance_matrix_asset_, …)`，
  `RootValueKind::kReal`；否则（同回合中间节点）`24230-24237` 退化为"取本回合根节点的均值"。
- `ComputeRoundBoundaryRootValueForMcts` 见 `main.cpp:23547-23554`，是**静态评估函数**，不含抽样。
- `kDefaultRolloutHorizon = 40`（`main.cpp:2065`）**是死代码**：`ResolveRolloutHorizonFromEnv()`（`14699`）
  除声明（`2082`）与定义外**零调用**，`EnvCreateOptions::rollout_horizon`（`5749`）也没被任何地方设过。
  ⇒ **冠军没有"推 40 回合"的 rollout**（这点容易误读，特此标注）。
- 估值是**对称的手写局面分**：`main.cpp:16056-16065` `ComputeStateValue()`
  → `16040-16054` `ComputeStateValueBreakdown()`：`state_value = my.state_score − enemy.state_score`（`16052`），
  两侧用同一个 `ComputePlayerStateScoreBreakdown(...)`；再叠加 `17926` 的 `FutureStateExtraValue(env, self_player)`。
  其中 `ComputeEffcoValue()`（`main.cpp:17901`，声明 `17120`）把"金币 + 最优拆塔回收"折成 effco 参与打分。
  ⇒ 全套是**确定性函数**，没有抽样、没有值网。
- 补充证据（深度 9 的第二个来源）：搜索后的顺序优化默认值也是 9 ——
  `main.cpp:16092-16096` `AnalyzeOrderOptimizationPhase1(..., int horizon_rounds = 9)`。

### 2.6 不模拟对手

- `main.cpp:24473` `root.player_to_act = root_player_;`（= 我方）
- `main.cpp:24550` `child.player_to_act = parent.player_to_act;` —— **只继承，从不翻转**。
- `main.cpp:24583` `const uint8_t acting_player = parent.player_to_act;` 后
  `24592` `ApplySearchMove(env, acting_player, sm)` ⇒ 树里**只会施加我方的 Operation**。
- `main.cpp:23739-23741` `OpponentOf()` 有定义，但**全文 0 次调用**。
- 对手唯一的"存在感"是引擎自己在 `StepRound()` 里推进（`24589`/`24599`），即对手**不出招**（pass）。

### 2.7 时间上限与降级

- `main.cpp:24901` `constexpr int64_t kMagicaV2MctsBudgetMs = 5000;`
- `main.cpp:24902` `constexpr int64_t kMagicaV2MctsMinimumBudgetMs = 2000;`
- `main.cpp:24914-24917` `ComputeMagicaV2MctsBudgetMs(thunder_elapsed_ms)`
  = `max(2000, floor(5000 − thunder_elapsed_ms))` ⇒ **闪电（thunder）先花，剩下的给 MCTS**。
- 判超时：`main.cpp:23721-23730` `IsSearchTimeLimitExceeded()`（`max_search_time_ms < 0` 表示不限）。
- **降级策略**（`main.cpp:26845-26900`）：
  - `degraded_mcts_result = result.status != kOk`；
  - 若**没有**可用根孩子（`26846`）：`EmitDecisionSnapshot(...)`，
    然后**只输出 pre-thunder / thunder 的动作**，都没有就 pass（`26870-26875`）；
  - 若**有**可用根孩子（`26882`）：记一条 `SearchDegradedContinue` 后**继续用 best-visit 孩子**决策。

### 2.8 闪电（"thunder"）分支：**不进 MCTS，独立做 5 回合前瞻 × 少量候选格**

这是冠军侧"按动作类型分预算"的全部答案（对应我们的 s1hp / 271 格问题）：

- **候选格怎么筛**（`main.cpp:25316-25364` `CollectThunderV2CandidateCells`）：
  - 对**每只敌方战斗蚁**，取 `hex_distance ≤ kThunderV2CombatCandidateRadius = 1` 的所有格（`25326-25332`）
    ⇒ 每只敌蚁贡献 ≤7 格，全集去重；
  - 对全体敌方 worker，扫全盘找"半径 `kThunderV2WorkerCandidateRadius = 3` 内 worker 数最多"的**单个**格（`25338-25359`）
    ⇒ **只加 1 格**。
  - ⇒ 候选数 ≈ `7 × 敌方战斗蚁数 + 1`（10 只战斗蚁 ⇒ ≤71 格），**不是全盘 271/361 格**。
- **每个候选做一次确定性前瞻**（`main.cpp:25425-25448` `EvaluateThunderV2Candidate`）：
  `clone → AppendDraftOperation(kUseLightningStorm, x, y) → AdvanceThunderV2Rounds(kThunderV2ForecastRounds - execute_round)`
  → `TryComputeThunderV2ThunderValue`。
  其中 `kThunderV2ForecastRounds = 5`（`main.cpp:24905`），`kThunderV2MaxExecuteRound = 1`（`24904`）
  ⇒ 执行回合 0/1 × 候选格 各一次 ≈ `2 × (7N+1)` 次 5 回合前瞻。
- **预算是"先扣时"**：整个 thunder 阶段在 MCTS 之前同步跑完，实测耗时从 5000 ms 里扣
  （`main.cpp:24914-24917`；日志里有 `thunder calc elapsed time` 字段，`26801-26802`）。
- ⚠️ 这里的"前瞻"是**确定性**的（只 `StepRound`，双方不出招），不是随机 rollout
  ⇒ 与 §2.5 的结论不冲突：**随机 rollout 在冠军里确实不存在**。
- 没找到：候选格实际数量和该阶段耗时（日志开关被编死，见 §5.8）。

---

## §3 亚军证据（`其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/`）

> 目录确认：`其他版本ai/CLAUDE.md` 明说 `saiblo-30th-AI\Game1` 是亚军 ai；历史文档
> `docs/always_hold_ab_20261029.md:16` 与 `docs/champ_ladder_plan.md:117` 都把
> `cpp_lure_v4/build/ai_cpp_lure_v4.exe` 当"亚军本体"。
> 参数集中在 `include/antgame_ai/lure_strategy_v4_params.hpp`（134 行，已整份读）。

### 3.1 搜索形态：无树的扁平 UCB bandit + 浅随机 rollout

- 决策入口 `include/antgame_ai/lure_strategy_v4_decision.hpp:24-34`：
  ```cpp
  rs::DefenseSimulator defense_root = rs::make_defense_simulator(state, context.simulator, context.player);
  defense_root.ignore_enemy_spawns = true;                       // :29
  const RootPlanSet root_plans = generate_root_plans(state, &defense_root, context.player);   // :30
  const std::vector<EvaluatedPlan> evaluated =
      evaluate_root_plans(state, defense_root, context.player, serial, root_plans);          // :33-34
  ```
  `:45` `final_ops = evaluated.front().plan.ops;` —— 直接取排序第一的 plan，**没有第二层搜索**。
- UCB 主循环：`include/antgame_ai/lure_strategy_v4_evaluation.hpp:286-332` `run_ucb_group(...)`，
  UCB 公式 `evaluation.hpp:310-315`：`ucb = mean + exploration * sqrt(log(max(2, n+1)) / arm.samples)`。
- 候选 plan 是模板叉积去重：`include/antgame_ai/lure_strategy_v4_root_plans.hpp:202-278` `add_plan(...)`
  （同一个 `canonical key` 只保留 heuristic 更高的那份），组装见 `:285-467`（base / lure / lure_sell×base /
  base_recycle+lure / lightning_center / recycle+lightning_center）。**无树、无迭代加深**。

### 3.2 每决策模拟次数

参数（`lure_strategy_v4_params.hpp`）：

| 行 | 常量 | 值 | 含义 |
|---|---|---|---|
| 11 | `action_target_rollouts_per_action` | **125** | 每个普通臂的目标样本数（**上限的乘数**） |
| 12 | `action_max_rollouts_per_batch` | 100 | 单批最多 100 次 |
| 10 | `action_probe_min_samples` | 5 | 每臂先探测 5 次，用来估 µs/sample |
| 8 | `action_target_total_multiplier` | 1.25 | 动态总量 = ceil(估出的可跑量 × 1.25) |
| 7 | `action_target_time_ms` | 4500 | 软时间目标（只用于"还能跑多少"的外推） |
| 13 | `action_time_budget_ms` | 6000 | **硬预算**（`over_budget()` 直接 break） |
| 20 | `lightning_ucb_total_rollouts` | **600** | **闪电组总额**（不是每臂） |
| 21 | `lightning_ucb_batch_rollouts` | 2 | 闪电组每批 2 次 |
| 22 | `lightning_ucb_exploration` | 300.0 | 闪电组 UCB 探索系数 |
| 6 | `action_ucb_exploration` | 600.0 | 普通组 UCB 探索系数 |

- **普通臂的预算逻辑**（`evaluation.hpp:344-460` `run_budgeted_action_group`）：
  1. 每个普通臂先跑 `probe_per_action = 5` 次（`:354-367`）；
  2. 用探测耗时算 `us_per_sample`（`:377`），把"到 4500 ms 还剩多少"折算成 `estimated_additional_samples`（`:380-381`）；
  3. `dynamic_target_total = ceil(effective_base_total × 1.25)`（`:386-387`），但被
     `per_action_target_total = 125 × normal_arm_count`（`:388`）**夹住**：`:411-412`
     `normal_target_total = max(group_samples, min(dynamic_target_total, per_action_target_total))`；
  4. 每批 `normal_batch_size = min(100, effective_base_total / normal_arm_count)`（`:383-384`）；
  5. 循环里 **`over_budget()` 就 break**（`:426`），`over_budget` 定义在 `:390-392`（`elapsed_ms() >= 6000`）。
- **闪电臂的预算**（`evaluation.hpp:335-339`）：
  `lightning_target_total = ceil(600 / 2) × 2 = 600`，**由所有闪电臂共享**，每批 2 次。
- **单决策理论上限**：`125 × 普通臂数 + 600`。

**实测（只读历史日志，4096 次决策 / 8 局，AI0 = 亚军本体 exe）**
（`match_results/ladder_logs/ABL5_LINEAR/stderr/ai1_ai3_linear_seed70*.stderr.log`，日志格式见
`lure_strategy_v4_decision.hpp:128-141` 的 `{"kind":"decision",…}`）：

| 指标 | 均值 | 中位 | p95 | 最大 |
|---|---|---|---|---|
| `total_rollouts` | **13,558** | 14,250 | 17,600 | **21,350** |
| `plans_total`（臂数） | 157.0 | 190 | — | **337** |
| `elapsed_us`（**整决策**，含候选生成） | **1,395 ms** | 1,467 ms | 2,226 ms | **3,023 ms** |

- 平均每臂 `13,558 / 157 ≈ 86.4` 次（＜125，因为 UCB 把样本倾斜给好臂）。
- **`elapsed >= 4500 ms` 占比 0.0%，`>= 6000 ms` 占比 0.0%** ⇒ **预算从未打满，真正绑定的是"125×臂数"这个常数上限**。
  这也意味着代码里那套"按机器速度折算次数"的自适应**实际上没被触发过**（机器足够快）。

### 3.3 深度 = 8 回合（闪电 10 回合）

- `lure_strategy_v4_params.hpp:24` `int long_eval_horizon = 8;` → 普通 plan 的 `horizon`
  （`root_plans.hpp:306,331,350,368,395,425` 都传 `long_eval_horizon`）。
- `lure_strategy_v4_params.hpp:26` `int lightning_horizon = 10;` → 闪电 plan 的 `horizon`
  （`root_plans.hpp:441,462`）。
- `lure_strategy_v4_params.hpp:23` `int mid_eval_horizon = 4;` + `:25` `mid_eval_weight = 0.0`
  ⇒ 第 4 回合取一次 mid-eval，但**权重 0**，最终只用终局评估。
- 推进循环 `include/antgame_ai/lure_strategy_v4_rollout_score.hpp:103-160`：
  ```cpp
  simulate_rollout_round(simulator, rng, first_round_forced_moves);   // :112  第 1 回合
  while (step < plan.horizon && !simulator.terminal) {                // :139
      … followup 或 reactive 操作 …
      simulate_rollout_round(simulator, rng);                         // :146
      ++step;
  }
  ```
  合计 `simulate_round` 调用 = `plan.horizon` 次 ⇒ **普通 8 回合、闪电 10 回合**；`kMaxRound` 到顶则提前 terminal
  （`rollout_score.hpp:21-25` `mark_rollout_max_round_terminal`）。**无迭代加深**。

### 3.4 分支（臂数）

- 臂 = 去重后的候选 plan：`root_plans.hpp:202-278`（key 去重）+ `:285-467`（六类组合）。
- **闪电的预筛**（对应我们"271 格 → top-8~24"的那一步）：
  `include/antgame_ai/lure_strategy_v4_plan_types.hpp:74-77`
  ```cpp
  inline bool is_lightning_center_candidate(int x, int y) {
      return is_valid_pos(x, y) &&
             hex_distance(kEdge - 1, kEdge - 1, x, y) <= v4_lure_config().lightning_center_radius;
  }
  ```
  其中 `kEdge = 10`、`kMapSize = 2*kEdge-1 = 19`（`antgame_cpp_sdk/include/antgame_sdk/sdk.hpp:19-20`），
  中心 = `(9,9)`，`lightning_center_radius = 5`（`params.hpp:29`）。
  按 `sdk.hpp:248-261` 的 `hex_distance` 逐格枚举：**hex 距离 ≤ 5 的格子恰好 91 个**（19×19 全在盘内）。
  ⇒ **闪电候选 91 格**（我们那边是全 271 格再预筛），再加上"拆塔+闪电"组合
  （`root_plans.hpp:445-466`，每个 `combat_adjacent_tower` × 91）。
- 其余（建塔/升级/降级/lure）由 `base_plans.hpp`（27 KB）/`lure_plans.hpp` 的模板生成，**不做位置穷举**。
- **实测臂数**：中位 **190**、最大 **337**、最小 4（早期回合没有闪电时常见 74）。

### 3.4b 按动作类型分预算（关键）

**亚军**——只有**闪电**被单独分组，其余动作**共享同一池**：

| 动作类 | 预算 | 证据 |
|---|---|---|
| **闪电** | **独立组**，全组共享 **600 次**（每批 2 次，探索系数 300），候选先限到 91 格 ⇒ 每格平均只 ~6.6 次 | `params.hpp:20-22`；`evaluation.hpp:176-189, 335-339`；`plan_types.hpp:74-77` |
| **建塔 / 升级 / 降级 / lure** | **不分组**：都是"普通臂"，按 `125/臂` × `1.25` 动态总量、由 UCB 抢样本（好臂拿得多）⇒ 某类动作实际拿多少，取决于它**进了多少候选 plan**，不是定值 | `params.hpp:6-13`；`evaluation.hpp:344-460` |
| **反应式操作**（被打时的即时应对） | 不进臂、不占预算：在 **rollout 内部**执行并计入 `reactive_operation_penalty` | `rollout_score.hpp:139-148` |

> 三者对"闪电要试几格"的答案差别很大：
> **我们 s1hp** = top-8~24 格 × **32 回合**；
> **亚军** = **91 格**（盘心 hex≤5）× **全组 600 次**（摊到每格仅 ~6.6 次）× **10 回合** ⇒ 格数比我们多 4~11 倍、每格样本少 4~5 倍；
> **冠军** = **≈7N+1 格**（N=敌方战斗蚁数，10 只 ⇒ ~71 格）× **每格 1 次** × **5 回合确定性前瞻**，且**完全绕开 MCTS**。

**冠军**——**闪电根本不进 MCTS**：

| 动作类 | 处理方式 | 证据 |
|---|---|---|
| **闪电 / EMP** | MCTS **之前**独立跑 `EvaluateThunderV2Phase1`：候选 = 敌方战斗蚁半径 1 内所有格 + 唯一 worker 热点格（≈`7N+1` 格），每格一次 **5 回合确定性前瞻**，耗时从 5000 ms 里先扣掉 | `main.cpp:26793-26807`、`25316-25364`、`25425-25448`、`24905-24907`、`24914-24917` |
| **建塔 / 升级 / 降级** | 走 MCTS 节点展开（`GenerateArrangement`，按"目标敌蚁"分解决策）；另有 forced-downgrade / forced-giveup 预处理在展开内 | `main.cpp:22862`、`18108-18205`、`18239-18252` |

⇒ 冠军的"按类型分预算"实际是**"闪电绕开搜索"**，而不是"闪电少采样"。

### 3.5 模拟对手：**是**（但简化）

- `rs::DefenseSimulator::simulate_round()`（`antgame_cpp_sdk/include/antgame_sdk/random_search_baseline.hpp:3527-3571`）
  依次 `tower_attack_phase → move_phase → teleport_phase → decay_pheromone → manage_ants → spawn_enemy_ant → …`。
- `move_phase`（同文件 `:3187-3268`）**遍历 `ants` 里的所有蚂蚁，不分阵营**：
  `Random`/`Bewitched` 行为用 `random_legal_move(ant, rng)`（`:3230`），其余用 `sample_move(ant, rng, true)`（`:3239`）。
  ⇒ **对手蚂蚁是按行为分布随机采样的**（不是 idle、也不是最优应对）。
- 简化：`lure_strategy_v4_decision.hpp:29` `defense_root.ignore_enemy_spawns = true;`
  ⇒ 模拟里**对手不再刷新蚂蚁**（`random_search_baseline.hpp:3538` 的 `if (!ignore_enemy_spawns)`）。
- 随机源：`rollout_score.hpp:111` `rs::FastRng rng(rollout_seed)`，种子由 `plan_rollout_seed(state.seed, serial, root_index, sample_index, horizon)` 派生
  （`lure_strategy_v4_core_format.hpp:57-75`）⇒ **可复现、按 seed 配对**（这点和我们 s1hp 的 CRN 思路一致）。

### 3.6 时间上限与降级

- `action_time_budget_ms = 6000`（`params.hpp:13`）：`evaluation.hpp:390-392` `over_budget()`，在
  `:401`（普通臂保底分配后）与 `:426`（UCB 主循环内）两处 **直接 break**。
- `action_target_time_ms = 4500`（`params.hpp:7`）：只用于算"还能跑多少样本"（`evaluation.hpp:378-382`），不强制。
- 计时起点是 `evaluation_begin`（`evaluation.hpp:101`），**不含** `generate_root_plans`（候选生成）的耗时；
  但日志里的 `elapsed_us`（`decision.hpp:65-66`）是从 `decision_begin` 起算的**整决策**耗时。
- 降级形态：**没有 fallback 动作集**——超时就是"少采样、按已采样的均值排序输出"（`evaluation.hpp:464-485`）。
  另外 `decision.hpp:40-43` 在 `evaluated.empty()` 时返回空操作（= pass），并记 `no_evaluated_plan`。
- 官方上限：`Ant-Game/README.md:19` "规定AI每回合运行时间上限为 **10 秒**"。

---

## §4 与我们差多少倍

### 4.1 单位换算（先统一口径）

- **"rollout 数"** = 一次独立采样（亚军：一次 8 回合 rollout；我们 flat：一次 16 回合 rollout；我们 s1hp：一次 clone 打分）。
- **"回合模拟数"** = rollout 数 × 深度 H（更可比，消除深度差异）。
- 我们 s1hp 的 `K`：代码默认 `TOPK_DEFAULT = 24`（`code/my_ai/az_intent/light_s1hp.py:53`），
  部署常见 `KPOS=8`（`docs/battle_config_registry.md:26-28`），故给 8 和 24 两档。

| | rollout 数/决策 | 深度 H | 回合模拟数/决策 | 对手模拟 |
|---|---|---|---|---|
| **亚军** | **13,558**（最大 21,350） | 8（闪电 10） | **≈ 108,500** | ✅ 有（简化） |
| **冠军** | **50**（上限；实测均值 18.7） | 9 | ≈ 450（且每步 ≈100~150 ms） | ❌ 无 |
| 冠军 · 闪电模块（单列） | **2×(7N+1)** 次前瞻（N=10 ⇒ ≈142） | 5 | ≈ 640~710 | ❌ 无（确定性） |
| 我们 s1hp（K=24） | 25（1 HOLD + 24 候选） | 32 | 800 | ❌ 无（双方 idle） |
| 我们 s1hp（K=8） | 9 | 32 | 288 | ❌ 无 |
| 我们 flat | 64 | 16 | 1,024 | ✅ 有（随机+衰减） |
| 我们旧 UCB（稀疏，v1） | **64 × 候选数**（每候选一棵树，`k=24~48` ⇒ 约 1.5k~3k） | 16 | ≈ 25k~50k | ✅ 有 |

### 4.2 倍率

| 比较 | rollout 数倍率 | 回合模拟数倍率 | 深度倍率 |
|---|---|---|---|
| **亚军 / 我们 flat** | 13,558 / 64 = **212×** | 108,500 / 1,024 = **106×** | 8 / 16 = **0.5×**（更浅） |
| **亚军 / 我们 s1hp(24)** | 13,558 / 25 = **542×** | 108,500 / 800 = **136×** | 8 / 32 = **0.25×** |
| **亚军 / 我们 s1hp(8)** | 13,558 / 9 = **1,507×** | 108,500 / 288 = **377×** | 0.25× |
| **冠军 / 我们 flat** | 50 / 64 = **0.78×**（更少） | 450 / 1,024 = **0.44×** | 9 / 16 = 0.56× |
| **冠军 / 我们 s1hp(24)** | 50 / 25 = **2.0×** | 450 / 800 = **0.56×** | 9 / 32 = 0.28× |
| 旧 UCB 耗时参照 | 每决策 ≈ **5.9 s**（`docs/SEARCH_PIPELINE_README.md:373`；`docs/search_variants_archaeology_20261119.md:36` 记 "每候选 361 ms / 整决策 5.9 s，N=64"） | | |

**顺带一个"单位成本"对比**（更能说明差距的性质）：

| | 单次 rollout 成本 | 依据 |
|---|---|---|
| 亚军（C++ `DefenseSimulator`，8 回合） | **≈ 103 µs**（1,395 ms / 13,558 次） | 实测日志 |
| 冠军（C++ `Env` + 完整 planner） | **≈ 100~150 ms**（5 s ÷ 50 次为下界，÷ 中位 33 次为 151 ms） | 实测截断点 |
| 我们 flat（Pybind 引擎，16 回合） | **≈ 62.7 µs/回合 × 16 ≈ 1.0 ms** | `code/my_ai/az_intent/flat_rollout_greedy.py:20`（"39,000 回合 ≈ 2.45 s"）|
| 我们旧 UCB | ≈ 5.9 s / (64×k) ⇒ **2~4 ms/次** | 同 5.9 s 出处 |

⇒ 亚军能做到 1.4 s 内跑 1.4 万次，靠的是 **①每次只 8 回合 ②C++ 单回合约 13 µs（我们 Python 侧约 62.7 µs/回合，慢 5×）**。
换句话说：**它的"多"是拿"浅 + 快"换来的，不是拿更多墙钟换来的（它只用了 1.4 s，比我们旧 UCB 的 5.9 s 还少）。**

### 4.3 一句话回答"对手的搜索量是我们的几倍？深度几倍？是否模拟对手？"

- **亚军**：**量级 ~100–540×**（按 rollout 数）或 **~106–377×**（按回合模拟数），但**深度只有我们的 0.25–0.5×**；
  **模拟对手**（敌方蚂蚁按行为分布随机，不刷兵）。它赢在"**用极廉价的 8 回合采样把 190 个候选全部覆盖、
  并且让对手在采样里动起来**"，不是赢在深搜。
- **冠军**：**搜索量反而比我们小**（0.44–0.78× 回合模拟数；rollout 数 0.78–2×），**深度 9 回合 ≈ 我们的 0.28–0.56×**；
  **不模拟对手**。它的墙钟投入是我们的 ~2×（5.0 s vs 2.45 s），因为**每次模拟 ≈100~150 ms**
  （每展开一个节点就重跑一次完整 planner），换来的是**每步都经过完整重规划 + 分蚁分解**，而不是更多采样。

### 4.4 "它们的强度是否可以用更大的搜索量解释？"

**部分是，但不够；而且两个对手的答案相反。**

1. **亚军：可以解释一部分。** 它的采样量（~10.8 万回合/决策）是我们 flat 的 **106×**。
   我们自己的实验里，"加宽/加采样"是明确有效的（`docs/experiment_log.md:11825`：h16 与 h64 打平 ⇒
   有值网时**加深**收益饱和，预算该买**采样**）；而亚军恰好把预算**全买了采样**（8 回合 × 1.4 万次）。
   但同一个 log 也说明：我们 s1hp 的 32 回合深度**已经超过**亚军的 8 回合 ⇒ **单纯"再深"不是差距来源**，
   差距在 **①采样量 ②对手模拟 ③候选覆盖宽度（190 臂 vs 我们 24 格）**。
2. **冠军：不能。** 它每决策只有 50 次 MCTS 展开、分支实测 1.27、深度 9 回合、**不模拟对手**——
   搜索量比我们还小。它的强度必须由**每节点的 planner 质量**（`GenerateArrangement` 分蚁分解、建塔/闪电/升级
   各自的规则与估值）、以及 5 s 预算下"每步 ≈100~150 ms 的重规划"来解释。**这提示我们：继续加采样/加深不是
   追冠军的路径，提升叶值与候选生成质量才是。**
3. 另外要诚实标注：冠军 vs 亚军本身 ~50:50（`docs/champ_ladder_plan.md:21`，9 局 4:5 全打满 512 回合），
   而两者搜索形态**完全相反**（50 次窄树 vs 1.4 万次扁平分带）⇒ **"搜索量"不是这个游戏的胜负主轴**。

---

## §5 不确定 / 没找到的地方（如实记录）

1. **冠军的日志来自"日志还开着"的旧构建，与当前源码不完全对得上。**
   当前 `main.cpp:25911-25914` 的 `ShouldEmitDebugRoundLog()` **恒返回 false**，
   `main.cpp:14756/14761-14763` 的 `MagicaLogEnabled()`/`LogStream()` 也恒返回 false / `NullLogStream()`，
   按理 `[Policy] Collect: mcts_search returned …`（`main.cpp:26838`）**根本不会打印**。
   但历史日志里确实有这行（4,512 KB 的日志里 48 条）。
   ⇒ 证据链是"**exe 的常量与源码一致**"（日志里 `sims` 最大恰好 50、`limit_ms` 恰好落在 5000−thunder 的区间、
   截断时 `elapsed_ms`≈5.0 s，三点都与 `26822`/`24901`/`24914` 吻合），**但不能 100% 断言该 exe 与当前
   源码逐字节同版本**。若需要铁证，得看 `magica_v3_O0.exe` 的构建时间戳/构建脚本（本次未查，也未反编译）。
2. **冠军没有"每决策耗时"的全量统计。** 只有"被 5 s 截断"的那 1,508 条能反推 ≈5.0 s；
   用满 50 次而**没**被截断的决策耗时**未记录**（`mcts total elapsed time` 只在 `detailed_timing_round` 打，
   当前源码该开关也编死）。所以"一次模拟 ≈100~150 ms"是**反推估计**（5 s ÷ 50 次 = 100 ms 为下界；
   被截断的决策 5 s 只做完中位 33 次 ⇒ 151 ms），并非直接计时。
3. **冠军的树深到底是"9 回合"还是"9 回合 × 多只敌蚁"**：`max_round` 是回合维度（`main.cpp:23743-23752`），
   但同一回合内还会沿 `target_ant_ids` 逐只敌蚁分叉（`24540-24564`）。日志里没有直接的"路径长度/回合"分布，
   所以**每决策实际展开的回合数**没有实测值，只能说**上限 9 回合**。
4. **亚军的闪电臂数没在日志里直接看到。** `{"kind":"plan",…}` 明细行默认不开（`decision.hpp:68-69` 只在
   `debug_mode() != None` 时打）。"91 格"是我按 `plan_types.hpp:74-77` + `sdk.hpp:19-20/248-261`
   **枚举算出来的**，不是日志实测。`plans_total` 的 4~337 里哪部分是闪电臂**未拆分**。
5. **亚军 `ignore_enemy_spawns = true` 的影响没有量化**（它会让模拟里的对手比真实弱，长期 horizon 偏差更大）。
   另外 `move_phase` 的 `sample_move(ant, rng, true)` 具体分布（行为权重、塔路径）我没有逐行读完
   （`random_search_baseline.hpp` 3,600+ 行，只读了 `simulate_round`/`move_phase` 两段），
   所以"对手是按行为分布随机"这句是**结构级结论**，不是分布级。
6. **"我们旧 UCB ≈ 5.9 s/决策"是 2026-11-07 的历史口径**（`docs/SEARCH_PIPELINE_README.md:373`、
   `docs/search_variants_archaeology_20261119.md:36`），本次**未复测**（任务禁止跑对局）。
   当年那台机器/那批配置与现在未必可比。
7. **比赛评测机的速度未知。** 亚军那套 `action_target_time_ms=4500` 的自适应是"按当机 µs/sample 外推"，
   在慢机器上会**自动减少次数**（而我们看到的日志是本机 16 核、1.4 s 就结束），
   所以"13,558 次"是**快机器上的观测值**，慢机器上可能显著下降。
8. **冠军 thunder（闪电）分支：规则找到了，数量/耗时没实测到。**
   `EvaluateThunderV2Phase1`（`main.cpp:26796`）在 MCTS **之前**跑：候选 = 敌方战斗蚁半径 1 内所有格 +
   唯一 worker 热点格（`25316-25364`），每格一次 5 回合确定性前瞻（`25425-25448`、`kThunderV2ForecastRounds=5`，`24905`）。
   但**每回合实战中敌方战斗蚁有几只**、这套推理**花掉多少 ms**，都**没有实测**——
   日志里对应的 `thunder calc elapsed time`（`26801-26802`）同样被编死的日志开关挡住。
   所以"≈7N+1 格 / ≈640~710 回合模拟"是**按规则推算**，不是观测值。

### 查过但没找到 / 明确不存在的

- `N_SIM` / `ITER` / `PLAYOUT` / `budget`（冠军文件里 grep 无命中；`budget` 只出现在
  `ComputeMagicaV2MctsBudgetMs` 这个名字里）。
- 冠军的**迭代加深**：不存在（`max_simulations`/`max_round` 一次写死，`main.cpp:26822-26823`）。
- 亚军的**树/迭代加深**：不存在（`evaluate_root_plans` 只有一层臂，`evaluation.hpp:90-486`）。
- 亚军的**每次决策时间分布（含 root plan 生成）**：日志只有总 `elapsed_us`，没有分阶段拆分
  （`UcbEvaluationTrace` 里有 `action_probe_elapsed_us` 等字段，但 `trace == nullptr` 时不填，
  `decision.hpp:33-34` 传的就是 `nullptr`）。

---

## 附：本文所有实测数字的取数命令（可复现，只读）

```powershell
# 冠军：每次决策的 sims 分布（8,973 次决策）
$files = Get-ChildItem "match_results/us_vs_external/_stale/NONHOLD_VS_CHAMPION_A_20261030_101733/*.log"
foreach($f in $files){ Get-Content $f.FullName |
  Select-String "mcts_search returned status=(\d+) sims=(\d+)" }   # 取 Group[2]

# 冠军：每次展开的分支因子（145,067 条）
Get-Content $_.FullName | Select-String 'ExpandResult\].*child_count=(\d+)'

# 亚军：每次决策的 rollout / 臂数 / 耗时（4,096 次决策）
Get-ChildItem "match_results/ladder_logs/ABL5_LINEAR/stderr/*.log" |
  ForEach-Object { Get-Content $_ | Select-String '"kind":"decision"' } |
  ForEach-Object { $_.Line | ConvertFrom-Json }     # total_rollouts / plans_total / elapsed_us
```

> 注意：`ABL5_LINEAR` 那批的 AI0 是 `cpp_lure_v4/build/ai_cpp_lure_v4.exe`（见同目录 `700.log` 第 1 行），
> AI1 是我们自己的 `ai3_linear.exe`；`{"kind":"decision"}` 这个 JSON 格式是 v4 独有的
> （`lure_strategy_v4_decision.hpp:128-141`），我方代码里 grep 不到 `v4_emp_used`。
