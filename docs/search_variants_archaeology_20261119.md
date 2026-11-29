# 考古：第二阶段搜索的**所有实现版本**（重点：稀疏树 UCB）

- 日期：2026-11-19
- 性质：**只读考古**（未改代码、未跑对局、未起子进程、未训练）
- 任务来源：父 agent `session-05383a6f-a59c-4ffc-95ad-5fbbe950fab8`
- 用户原话（逐字）："其实 `s1hp` 是一种相当弱的搜索，只不过快，完全可以接上更强的版本，你可以再让 subagent 考古一下原来搜索的几种不同的版本，我印象中应该最好使的是一种**稀疏树 ucb 搜索**，不过这玩意只在 **unified 候选生成模式**下测过，没在 **pin** 模式下测过。"
- 承接：`docs/find_pin_search_config_20261119.md`（pin 侧考古）、`docs/plan_hybrid_policy_search_20261119.md`（混合方案设计稿）

---

## 0. 五句话结论（先读这个，否则第 3 节的数字会读错）

1. **"稀疏树 UCB 搜索"确实存在，有两代，都在 `code/my_ai/az_intent/sparse_ucb.py`（类 `SparseUcbTree`）**：
   - **v1 = per-candidate**（`AZAI_FLAT_SPARSE_UCB=1`，2026-11-07）：**每个候选各跑一棵** PUCT 树；
   - **v2 = per-decision**（`+ AZAI_SPARSE_UCB_PERDECISION=1`，2026-11-08）：**一棵树跨候选**，根的动作池 = 全部候选。
2. ⚠️ **它不是 `AZAI_SEARCH` 的一个取值**：稀疏 UCB 是 **`AZAI_SEARCH=flat` 内部阶段 2 的评估器替换**（`flat_rollout_greedy.py:802-916`）。而 **`AZAI_SEARCH` 只有三个取值**：`flat` / `unified` / 其它→`BundleMCTS`（`az_bridge_ai.py:1417,1474,1506`）。
3. 🔴 **用户的记忆完全成立，而且比记忆更严格**：我查遍了 7 个 A/B 脚本 + 全部相关文档 + `experiment_log.md`，
   **稀疏 UCB 的每一个 A/B 臂的候选生成都是 `AZAI_CAND_MODE=unified` 或 `unified_single`**；
   `pin` 只作为**对手臂**出现过（P1 / P2 / P1-B 的 B 臂）。**"稀疏 UCB + pin 候选生成" = 无记录。**
4. 🔴 **"最好使"这一点与历史读数相反**：同批次、同 seeds、同 harness 打部署 pin，**flat = 75.0%（12-4）vs 稀疏 UCB = 50.0%（8-8）⇒ flat 高 25pp**（`docs/sparse_ucb_ladder_ab_20261107.md:200-210`）。
   稀疏 UCB 唯一"赢"的读数是**自己人打自己人**（per-decision 68.8% vs per-candidate），而那正是文档自己警告"会低估劣势"的镜像口径（同文 `:212-215`）。
5. **成本上它并不便宜**：与 flat 同阶（每决策 ≈ 5.9 s vs flat 7.5 s，N=64/48 候选，`docs/sparse_ucb_impl_20261107.md:167-174`）⇒
   **比 s1hp 贵约 1000×**（s1hp 中位 4.6 ms/决策，`docs/ppo_v3_m10_h2h_20261118.md:32`）⇒ **训练期直接用它不可行**（详见 §4.2）。

---

## 1. 全量版本清单

### 1.0 先看这张总表

| # | 版本 | 激活方式（env） | 模块:行 | 类 | 预算是"什么" | 单决策成本 | 最佳历史读数（对手 / 局数） |
|---|---|---|---|---|---|---|---|
| ① | **BundleMCTS**（M6c 系） | `AZAI_SEARCH=mcts`（**默认**，即 else 分支） | `bundle_mcts.py:354` | `BundleMCTS` | `iterations` × 每迭代 1 次 `net_fn` | `AZAI_ITERS=256`/`DEPTH=4` ⇒ **257 次 net_fn、2.45 s** | vs rule_v4 **A1 42-22=0.656 / A2 43-21=0.672**（64 局，2026-10-21） |
| ② | **UnifiedActionSearch** | `AZAI_SEARCH=unified` | `unified_action_search.py:50` | `UnifiedActionSearch` | 每候选 1 rollout，剩余预算复评 top-8；总回合预算 39000 | **≈2.45 s**（39000 回合 × 62.7 µs） | **无对局读数记录**（只在 `idea_unified_bandit_search.md` 有设计） |
| ③ | **FlatRolloutGreedy**（现役） | `AZAI_SEARCH=flat` | `flat_rollout_greedy.py:65` | `FlatRolloutGreedy` | 候选 × N 次 h 回合 rollout，总回合 ≤ `AZAI_FLAT_ROUNDS` | 部署口径（k48/N64/h16/49152 回合）**≈3.1-3.4 s**；早期 1.01-2.0 s | vs rule_v4 **A4 63-1-0**（64 局，已打折）；**内部镜像 86W-14L=86.0%（n=100）击败 M6c-ROOT** |
| ④ | **稀疏 UCB · per-candidate** | `AZAI_FLAT_SPARSE_UCB=1`（在 flat 内） | `sparse_ucb.py:118` | `SparseUcbTree` | 每候选一棵树，N=`AZAI_FLAT_ROLLOUTS` | **每候选 361 ms / 整决策 5.9 s**（N=64） | 镜像 **L1 50.0%**（16 局）；打 pin **P1 50.0%**（16 局）；打 pin + fireable **P2 31.2%** |
| ⑤ | **稀疏 UCB · per-decision** | `+ AZAI_SPARSE_UCB_PERDECISION=1` | `sparse_ucb.py`（`_Node.cand_root`）+ `flat_rollout_greedy.py:889-911` | 同上 | **一棵树跨候选**，总迭代 = n_cand×64 | 中位 **512 迭代/决策**；比 per-candidate **0.59×** | **镜像 11W-5L = 68.8%，Δhp +7.25±2.11**（16 局，2026-11-08，**显著**） |
| ⑥ | **mc_quiet**（阶段 1 类仲裁，非候选选择器） | `AZAI_POSPIN=mc_quiet` | `mc_quiet.py:166` | `mc_quiet_choose` | 菜单 ~7 项 × N 次采样 | 批量值函数后 **0.33 s**（原 0.82 s） | **类维价值 +64.9pp**（关掉 ⇒ 0.0312 vs 0.6797） |
| ⑦ | **light_s1hp**（位置层，PPO 在用的） | `AZAI_PPO_V3_POS_SOURCE=s1hp`（PPO）/ `AZAI_CAND_LIGHT_S1HP`·`_BUILD_S1HP`（部署搜索） | `light_s1hp.py:9` | `score_cells_s1hp` | H 回合静默推进 × top-K 格 | **107 ms（建）/ 67 ms（闪）**；实跑中位 **4.6 ms/决策** | 建塔 **83.6%** / 闪电 **75.0%** vs 规则（n=256）；位置层值 **+14.66 HP** |
| ⑧ | **qmlp_leaf**（叶子值附加项） | `AZAI_QMLP_LEAF_K=λ`（λ 默认 0） | `qmlp_leaf.py:1` | `QMlpLeafNet` | 66→128→128→1，~25k 参数 | 每动作节点 1 次小 forward | 蒸馏目标 = 搜索 Q（`search_q_distill_20261114.md`）；**λ=0 默认关** |
| ⑨ | **UnifiedCandidateGen**（阶段 1 类 UCB **bandit**，非树） | `AZAI_CAND_MODE=unified` | `unified_cand.py:1-48` | `UnifiedCandidateGen` / `UnifiedCandFlatSearch` | 类 UCB + 位置游标，产出 K=48 条候选 | 阶段 1 很便宜（CPU 侧），大头在阶段 2 | 这就是"**亚军的扁平 UCB bandit**"结构（`flat_rollout_greedy.py:5`） |
| ⑩ | **az_depth0_greedy**（历史 depth-0） | **无 env**，独立脚本 | `az_depth0_greedy.py:1` | 函数式 | 每候选打一手 + 直接值网 | 每候选 1 次 advance | **无对局读数记录**（`docs/az_depth0_greedy.md` 是设计） |

**已废弃的备份**：`code/test_match/_flat_rollout_greedy_presourceucb.py` 是"加 resource-UCB **之前**"的快照备份，
文件内**没有任何** `*_RESOURCE_UCB` 实现的活代码路径（grep 已确认：`flat_rollout_greedy.py` 里只有 sparse UCB，没有 resource UCB）⇒ **不算一个版本**。

---

### 1.1 ① BundleMCTS（`AZAI_SEARCH=mcts`）

- **路径/类**：`code/my_ai/az_intent/bundle_mcts.py:354` `class BundleMCTS`
- **`AZAI_SEARCH` 取值**：`mcts`（**任何非 `flat`/`unified` 的字符串都落到这里**，`az_bridge_ai.py:1506-1507` 的 else 分支）
- **算法一句话**：树的节点 = **动作束（≤3 op 的完整动作组）**；每回合 2 层（P0 束 → P1 束 → 结算），
  PUCT 选路，候选靠"温度采样 + 解码"生成（`sample_mult=15`），叶节点用**值网**评估。
- **关键参数（默认值）**：`iterations=64`（部署 `AZAI_ITERS=256`）、`max_depth_rounds=3`（部署 `AZAI_DEPTH=4`）、
  `k=24`、`c_puct=1.25`、`t_class=1.0`、`t_pos=1.0`、`sample_mult=15`、`cands_mode="sample"`、`cands_prior="uniform"`、
  `visit_rank=1`（`bundle_mcts.py:355-391`）
- **成本**：**257 次 `net_fn`/决策、2.45 s/决策**，net 占 81.8%（`flat_rollout_greedy.py:4-6`）
- **历史读数**：
  - vs rule_v4：**A1（every5）42-22 = 0.656**、**A2（every1）43-21 = 0.672**（各 64 局，2026-10-21，`docs/findings_flat_rollout_vs_tree.md:79-80`、`docs/experiment_log.md:11660`）
  - 被判为"弱"的直接对照：同批 ③ flat **A3 0.891 / A4 63-1-0**（`:81-82`）⇒ **flat 比 mcts +23.5pp**
  - 内部对打：flat **86W-14L = 86.0%（n=100，t≈7.2）** 击败 M6c-ROOT（`docs/project_history.md:138`、`findings_flat_rollout_vs_tree.md:41-48`）
  - ⚠️ **类头坍缩制度下测的**（2026-10 早期，见 §3.2）

### 1.2 ② UnifiedActionSearch（`AZAI_SEARCH=unified`）

- **路径/类**：`unified_action_search.py:50` `class UnifiedActionSearch(FlatRolloutGreedy)`
- **算法**：不做类仲裁，**直接枚举原子动作**（建塔/升级/降级/闪电/HOLD），类网 softmax 只负责"给哪个类分多少候选预算"，
  阶段 1 每候选 1 次 rollout，阶段 2 剩余预算复评 top-k；argmax。
- **参数**（`az_bridge_ai.py:1487-1499`）：`horizon=32`（`AZAI_UNI_HORIZON`）、`candidate_cap=256`、`reeval_topk=8`、
  `total_rounds=39000`、`min_samples_per_candidate=30`、`max_lightning=32`
- **成本**：39000 回合 ≈ **2.45 s**（`DEFAULT_TOTAL_ROUNDS` 注释）
- **历史读数**：**未找到任何对局读数**。它只有设计文档（`docs/idea_unified_bandit_search.md`）与代码。
  （`az_bridge_ai.py:1474-1505` 的日志串会打印它，但没有对应的 `match_results/` 记录被文档引用。）
- **地位**：**这条路径基本是死支** —— 它被 ③（flat，候选来自类仲裁）取代了。

### 1.3 ③ FlatRolloutGreedy（现役，`AZAI_SEARCH=flat`）

- **路径/类**：`flat_rollout_greedy.py:65` `class FlatRolloutGreedy(BundleMCTS)`
- **算法**：**根节点一次 net_fn 出 k 个候选**（走 `BundleMCTS._expand`，候选集与 M6c 完全相同）→
  **每候选跑 N 次「h 回合真实引擎 rollout」**（对手随机建塔/降级 churn）→ 叶子值网评估 → 取均值 → **argmax**。
- **与 ① 的唯一差别 = 只换评估器**（`flat_rollout_greedy.py:15-17`）⇒ 干净的"树 vs 扁平等预算"消融。
- **参数**（`az_bridge_ai.py:1432-1453` 默认 / 部署 `_us_vs_external.sh:68`）：
  `rollouts_per_candidate=16` → 部署 **64**；`horizon=64` → 部署 **16**；`value_batch=32`；
  `max_total_rounds=39000` → 部署 **49152**；`rollout_mode=idle` → 部署 **random**；
  `rollout_prob_mode=const` → 部署 **decay（C=1.0, K=3.0）**；`rollout_share_prefix=0` → 部署 **1**；
  `rollout_seed` 部署 **53**；`k` 部署 **48**
- **成本**：部署口径 **≈3.1-3.4 s/决策**（49152 回合 × 62.7 µs + MC 仲裁，`find_pin_search_config_20261119.md:187`）；
  早期配置 1.01-2.0 s（`findings_flat_rollout_vs_tree.md:52-58`）
- **历史读数**：
  - **内部镜像（最干净的读数）**：flat 86W-14L = **86.0%（n=100）** 击败 M6c-ROOT（`project_history.md:138`）
  - vs rule_v4：A4 = **63-1-0**（64 局）、A3 = 57-7 = 0.891（64 局）；⚠️ **A4 的 1.000 已被内部对打打折到 53.1%**（`findings_flat_rollout_vs_tree.md:98-110`）
  - vs 亚军本体：**同族配置 0W-16L / 1W-31L / 4W-11L**（`find_pin_search_config_20261119.md:215-220`）⇒ 对强对手并不强

### 1.4 ④⑤ 稀疏 UCB —— 见 §2（专章）

### 1.5 ⑥ mc_quiet（阶段 1 类仲裁）

- **路径**：`mc_quiet.py:166` `mc_quiet_choose` / `:46` `quiet_value`
- **`AZAI_SEARCH`**：无关；由 `AZAI_POSPIN=mc_quiet` 激活（`bundle_mcts.py:695-912` 的 pos-only 路径）
- **算法**：菜单 = `{闪电?} ∪ {HOLD} ∪ {(经济类, 位置图最热 4 格)} ∪ {(经济类, 我方每座塔格)}`；
  每项：clone → 打这一手 → **双方都不出招**推进 `MC_HORIZON` 回合 → 批量值网均值（`MC_SCORE=net`）或终局 HP 差（不设 `MC_SCORE`，`mc_quiet.py:46-74`）
- **参数**：`AZAI_MC_HORIZON=16`（部署；`az_bridge_ai.py:1312` 默认 100；**历史 A4 = 256**）、
  `AZAI_MC_NET_SAMPLES=4`、`AZAI_MC_EVERY=1`、`AZAI_MC_ROOTONLY=1`、`AZAI_MC_CELLS=4`
- **成本**：`mc_score=net` 挂批量值函数后 **0.82 → 0.33 s/决策**（`az_bridge_ai.py:1351-1353`）
- **历史读数（价值，不是胜率）**：类维 **+64.9pp**（`MC_EVERY=100000` ⇒ `p̂=0.0312` vs 0.6797）；
  位置维 **+13.3pp**（`CANDS=topk`+`CANDS_K=1`+`SKIP1` ⇒ `p̂=0.5469`）（`actionnet_retrain_summary.md:341-344`）

### 1.6 ⑦ light_s1hp（PPO 现在用的"弱搜索"）

- **路径**：`light_s1hp.py:9` `score_cells_s1hp` / `score_cells_s1hp_with_meta`
- **算法**：① HOLD 基线（双方 idle 推进 H 回合读 `hp_us`）② 预筛 top-K 格（半径内敌蚁数降序）③ 逐候选 clone+apply+推进 H 回合读 `hp_us(cell)` ⇒ **Δhp**。
  全程只用 `clone / apply_operation_list / advance_round`，**不碰 RNG** ⇒ 天然 CRN 配对（`light_s1hp.py:19-23`）
- **参数**：`H=32`（`AZAI_S1HP_H`）、`top-K=24`（`AZAI_S1HP_TOPK`）
- **成本（实测）**：C++ facade **107 ms（建塔）/ 67 ms（闪电）**；Python 引擎 3812/2278 ms（**37×，已被硬 raise 禁止**）；
  真跑中位 **4.6 ms/决策**（`ppo_v3_m10_h2h_20261118.md:32`；因为只有类 0/17 才付这笔钱）
- **历史读数**：建塔 **83.6%** vs 规则、闪电 **75.0%** vs 规则（各 n=256/组，paired sides，2026-11-17）；
  位置层整体 **+14.66 HP**（`plan_hybrid_policy_search_20261119.md:22,46,71`）
- ⚠️ **作者自评的局限**：`light_s1hp.py:25-26` 原文"这个分数是**短视且有偏**的估计……它不是'真实标签'"；
  `ppo_v3_pos.py:191-192` 还说 **"`catalog` vs `s1hp` 从未直接比过 ⇒ s1hp 作为默认是未验证的选择"** ⇒ **用户的直觉（"相当弱"）方向是对的**。

### 1.7 ⑧ qmlp_leaf（叶子值附加项，不是独立搜索）

- `qmlp_leaf.py:1` `QMlpLeafNet`：`stats42 + action24 → 128 → 128 → 1`，~25k 参数，**无 board CNN**。
- 由 `AZAI_QMLP_LEAF_K=λ` 接到 ④⑤ 的叶子上：`leaf_v += λ · Σ_{路径上 root_player 动作节点} Q_mlp(...)`（`sparse_ucb.py:65-83`）
- **λ 默认 0 ⇒ 零开销、零影响**。

### 1.8 ⑨ UnifiedCandidateGen（阶段 1 的"扁平 UCB bandit"）

- `unified_cand.py:1-48`：**类 UCB**（利用项 = 玻尔兹曼加权平均 `Q[c]=Σᵢwᵢxᵢ`，`β=3`；探索项 `c·√(log N / n)`，`c=1.0`）
  + **位置游标**（按 bundle 形状索引的混合进制推进）。
- **参数**：`AZAI_CAND_BETA=3.0`、`AZAI_CAND_UCBC=1.0`、`AZAI_CAND_STEPS=12`、`AZAI_K=48`、`AZAI_CAND_POOL=1.5`、`AZAI_CAND_TAU=1.0`
- **重要**：这是**扁平 bandit（无树、无 backprop 深度）**，与 ④⑤ 的**树**是两回事。文档明确它只用了"一小部分预算"生成候选（`unified_cand.py:45-47`）。

---

## 2. 重点：**稀疏树 UCB 搜索**

### 2.1 它是什么 / 怎么激活

| 项 | 内容 |
|---|---|
| 模块 | `code/my_ai/az_intent/sparse_ucb.py`（1489 行） |
| 核心类 | `SparseUcbTree`（`sparse_ucb.py:118` 导出表）+ `_Node` |
| 激活 | **不是 `AZAI_SEARCH`**。`AZAI_FLAT_SPARSE_UCB=1`（总开关）+ 可选 `AZAI_SPARSE_UCB_PERDECISION=1` |
| 接线点 | `flat_rollout_greedy.py:802-916`：`_sparse_ucb_value()`（v1，`:581`）/ `_sparse_ucb_perdecision()`（v2，`:607`）**替换掉每候选的 N 条随机 churn** |
| 设计文档 | `docs/plan_sparse_ucb_rollout_20261107.md`（§2.1 回合顺序、§3.4 已定参数）、`docs/plan_sparse_ucb_perdecision_20261107.md`、`docs/sparse_ucb_impl_20261107.md` |

### 2.2 实现要点（回答"节点是什么 / 为什么叫稀疏 / UCB 公式 / 叶子评估"）

**(a) 节点是什么？**

- **树在"类"这一轴上分支**（不是"类+位置"）：每个节点的动作池 = **24 个类**（`N_CLASS = 24`：0-15 塔型 / 16 降级 / 17-20 超武 / 21-22 基地 / 23 HOLD，`sparse_ucb.py:127-128`）；
- **位置不进行树搜索**：选定类后，位置在**合法格里均匀随机采样**（"v1"设计，`sparse_ucb.py:21`）；
- **根的两种形态**：
  - v1（per-candidate）：**每个候选一棵独立的树**，根 = 该候选施加后的局面；
  - v2（per-decision）：**一棵树**，根的动作池 = **全部候选（48 个 bundle）**，`_Node.cand_root=True`；每条候选边施加整个 bundle（`sparse_ucb_perdecision_ab_20261107.md:37-54`）。

**(b) 为什么叫"稀疏"？**

因为**只在稀疏回合上"双方各出一手"，其余回合双方 HOLD**：

```
方案：候选 → 只在稀疏回合（默认 {1,4,8}）双方各出一手 → 其余回合双方 HOLD（只 advance_round()）
     → 16 回合末叶子 V 网 → backprop 累积 Q(s,a) = W/N
```
（`sparse_ucb.py:12-13`；`AZAI_SPARSE_UCB_ROUNDS` 默认 `"1,4,8"`，1-based）

**动机（原文）**：现役阶段 2 的"对手随机建塔/降级 churn"会把**一次性效果稀释掉**（闪电清场后敌蚁/塔被 1:1 补回）
⇒ 稀疏回合让"闪电那一手的效果"活到叶子（`sparse_ucb.py:9-11`）。

**回合内是顺序决策、不是同时**（`sparse_ucb.py:25-32`）：每个决策回合 = 两层 ply，`(r,P0) → (r,P1)`，
默认 3 个稀疏回合 = **6 层**。`rounds_done` 有明确记账规则（`:34-39`），叶子统一推进到 `horizon` 回合末
⇒ **与 flat 的叶子同口径可比**（`:38-39`）。

**(c) UCB 公式与常数（这是 PUCT，不是经典 UCB1）**

```
a* = argmax_a [ Q(s,a) + c_puct · P_mlp(a|s) · sqrt(N(s)) / (1 + N(s,a)) ]
```
（`sparse_ucb.py:16`）

| 常数 | 默认 | env | 出处 |
|---|---|---|---|
| `c_puct`（内部节点） | **1.0** | `AZAI_SPARSE_UCB_C_PUCT` | `sparse_ucb.py:55,347` |
| `c_puct`（**根**，v2 用 2.0） | **2.0** | `AZAI_SPARSE_UCB_ROOT_C_PUCT` | `sparse_ucb.py:375`；扫描结论 `root_c_puct=2.0` 3/3 全对（`sparse_ucb_perdecision_ab_20261107.md:21`） |
| `P_mlp` 先验 | stats-only 小 MLP（42→24） | `AZAI_SPARSE_UCB_PRIOR_CKPT` | 默认 `training_history/qnet_action/stats_mlp_bce_e30.pt`（`:57,130`） |
| 先验归一化 | **只在合法类上归一化** | `AZAI_SPARSE_UCB_PRIOR_MODE=prob` | `:58` |
| 合法类来源 | `fireable_features(mode=1)` | `AZAI_SPARSE_UCB_MASK=fireable` | `:59` |
| `min_visit`（首采轮） | **1**（= 只强制首采一轮；扫描结论 k=1 最好） | `AZAI_SPARSE_UCB_MINVISIT` | `:376`；`:273-274` |
| `firstvisit` | **1** | `AZAI_SPARSE_UCB_FIRSTVISIT` | `:374` |
| 对手节点 | **negamax（最小化我方叶子值）** | `AZAI_SPARSE_UCB_OPP_MINIMAX=1` | `:60,353` |
| 成本 mitigation | `topk=0`（不截断；建议 8~16） | `AZAI_SPARSE_UCB_TOPK` | `:62` |
| HOLD 保护 | topk 时强制保留 HOLD=1 | `AZAI_SPARSE_UCB_KEEP_HOLD` | `:63` |

**(d) 预算参数**

- v1（per-candidate）：**每候选**迭代数 = `AZAI_FLAT_ROLLOUTS`（部署 64）⇒ 每决策总迭代 = `n_cand × 64`（48 候选 = **3072**）
- v2（per-decision）：**一棵树、总迭代 = `n_cand × 64`**，与 v1 **同成本**（`sparse_ucb_perdecision_ab_20261107.md:44,54`）
- **每条迭代 = 一次 PUCT 选路 + 1 个新节点（clone+apply）+ 1 次叶子（tail advance + V 网）**（`sparse_ucb.py:43`）

**(e) 叶节点评估用什么？** —— **值网**，不是 rollout Δhp

- 叶子 = 值网 `posnet_A_k5_m32` 的 `value_state`（部署口径）；由 `leaf_fn` 注入（`sparse_ucb.py:88-91`）
- 可用 `AZAI_SPARSE_UCB_LEAF_CKPT` 换成 66 维 fireable 网（`auto` = 按 `AZAI_FEAT_FIREABLE` 选）
- **叶子值按节点缓存**（`_Node.leaf_v`）⇒ 引擎 `advance_round` 确定性 ⇒ 重复访问只花记账时间；**本模块不消费引擎 RNG**（`sparse_ucb.py:45-47`）
- 可选加 `qmlp_leaf` 的 `λ·ΣQ`（λ 默认 0，见 §1.7）
- ⚠️ **内部节点不加 Q 网**，只做 P/N/W 记账（`:44`）

### 2.3 三版谱系（v1/v2/v3 是**同一个开关的迭代**，`sparse_ucb_perdecision_ab_20261107.md:25-31`）

| 版本 | 内容 | 结果 | 地位 |
|---|---|---|---|
| v1 | 一棵树 + 均匀先验 + `c_puct=1.0` | **0W-13L** | ❌ 有 bug（探索项太小 ⇒ 47/48 候选零样本） |
| v2 | + 首采一轮 + `root_c_puct=2.0` | 8W-3L | ❌ 仍有 P0-1 回合顺序 bug |
| v3 | + P0-1 修复 + P1 批次 | **11W-5L = 68.8%** | ✅ 干净对照 |

### 2.4 成本（实测，不是估算）

`docs/sparse_ucb_impl_20261107.md:167-174`（`smoke_sparse_ucb.py` C 段，16 决策点 × 2 臂 × 2 次，N=64，取中位）：

| 口径 | 现役 flat | 稀疏 UCB | 倍数 |
|---|---|---|---|
| **每候选 wall** | 384.8 ms | **361.2 ms** | 0.94× |
| **整决策 wall** | 7489 ms | **5875 ms** | **0.78×** |
| 48 网络候选（部署最常见） | 357~418 ms/候选 | 278~461 ms/候选 | 0.70~1.11× |
| 4 候选 × N=64 | 429 ms | 461 ms | 1.07× |
| 4 候选 × N=32 | 217 ms | 241 ms | 1.11× |
| 4 候选 × N=16 | 106 ms | 139 ms | 1.31× |

**分项（80 棵树/组，N=64）**：叶子值网前向（batch=1）**61%**、叶子 tail `advance_round` **30%**、
新节点 clone+apply **5%**、PUCT 选路 **3.5%**（`sparse_ucb_impl_20261107.md:178-183`）。

**为什么没变慢**：PUCT 的叶子分布在各层 ⇒ 总 `advance_round` 只 16 590~24 674 次（flat 是 49 152 次），
正好抵掉"没有前缀树跨条共享"的损失（`:185-188`）。代价项是 **叶子前向 batch=1（~5 ms/叶）vs 现役 batch=32（~2.4 ms/叶）**
⇒ 还有 ~2× 优化空间（`:189-190`）。

**v2（per-decision）的成本**：`n_nodes` 0.76× / `n_leaf_evals` 0.76× / `n_advances` 0.75× ⇒ **"更快 0.59×"**
但**有效不同样本少约 24%** ⇒ "同算力"成立、"同信息量"不成立（`sparse_ucb_perdecision_ab_20261107.md:18`）。
每决策总迭代**中位 512**（min 64 / max 3072）（`:216`）。

### 2.5 ⭐ 历史读数（全部带出处、局数、日期）

> 统计力警告（原文明写）：每档只有 **16 局** ⇒ 胜率 2SE ≈ **±25pp**、Δhp 的 t95 宽 **±6~14** ⇒ 只能读"方向/量级"（`sparse_ucb_ladder_ab_20261107.md:25-28`）。

**A. 镜像 A/B：稀疏 UCB（A）vs flat rollout（B）—— 两臂只差 `AZAI_FLAT_SPARSE_UCB`**

| 档 | 两臂共用的候选生成 | 稀疏 UCB 胜率 | 配对 Δhp（A−B） | n | 日期 |
|---|---|---|---|---|---|
| **L0** | `AZAI_CAND_MODE=unified` | **8W-8L = 50.0%** | +1.81 ± 2.88 | 16 | 2026-11-07 |
| **L1** | `unified_single` | **8W-8L = 50.0%** | +3.31 ± 4.90 | 16 | 2026-11-07 |
| **L2** | L1 + `FORCE_SALVAGE_LIGHT=2` | **5W-11L = 31.2%** | −5.44 ± 2.71 | 16 | 2026-11-07 |
| **L3** | L2 + `CAND_LIGHT_HOLD_ONLY=1` | **6W-10L = 37.5%** | −3.81 ± 2.51 | 16 | 2026-11-07 |
| **L4** | L3 + `QNET_S2_MIX=0.3` | **7W-9L = 43.8%** | −4.19 ± 2.97 | 16 | 2026-11-07 |

出处：`docs/sparse_ucb_ladder_ab_20261107.md:14-23`（表）、`:91-99`（L0 明细）、`:122-131`（L1）、`:136-143`（L2）、`:147-154`（L3）、`:158-167`（L4）。
跨档合并：**无强制拆塔 L0+L1 = 16W-16L = 50.0%**；**有强制拆塔 L2+L3+L4 = 18W-30L = 37.5%**（`:32-37`）。

**B. 打部署 `pin`（绝对强度标尺）—— ⭐ 这是最关键的一张表**

| 臂 | 配置 | 胜率 vs pin | 配对 Δhp（vs pin） | t95 | n | 日期 |
|---|---|---|---|---|---|---|
| **P1** | **L4 + 稀疏 UCB** | **8W-8L = 50.0%** | −2.31 ± 3.02 | [−9.28, +4.65]（**含 0**） | 16 | 2026-11-07 |
| **P2** | P1 + fireable 66 维值网 | **5W-11L = 31.2%** | −6.00 ± 1.83 | [−10.22, −1.78]（**不含 0**） | 16 | 2026-11-07 |
| **P1-B** | **L4 + flat rollout**（同批次对照） | **12W-4L = 75.0%** | **+9.38 ± 2.02** | [+4.70, +14.05]（**不含 0**） | 16 | 2026-11-07 |

出处：`docs/sparse_ucb_ladder_ab_20261107.md:171-198`（P1 / P1-B）、`:217-231`（P2）、`:200-210`（**同批次定量：flat − 稀疏 = +25.0pp / +11.69 hp**）。

⇒ **同批次、同 seeds（100-107 × 2 座位）、同 harness：flat 75.0% vs 稀疏 50.0% ⇒ 稀疏 UCB 打 pin 掉了 25pp。**
且 P1-B 的 75% 与历史 `force_salvage_lhsq vs pin` 的 75% 完全对得上 ⇒ harness/批次可比，**这 25pp 是真掉了**（`:208-210`）。

**C. per-decision（v3）vs per-candidate —— 唯一"稀疏 UCB 赢"的读数**

```
16 局，有效 16/16：A（per-decision）11W-5L = 68.8%
配对 Δhp（A−B，n=8 seeds）= +7.25  se 2.11  t95 [+2.27, +12.23]  ← 不含 0（显著）
逐 seed：+17 / +3.5 / +14 / +1.5 / +3.5 / +10 / +1 / +7.5
P0 座位 6W-2L、P1 座位 5W-3L（对称）
```
出处：`docs/sparse_ucb_perdecision_ab_20261107.md:181-202`；日期 **2026-11-08**；commit **`5a41dff`（P0-1 修复）**（`:20`）。
候选生成 = `AZAI_CAND_MODE=unified`（`code/test_match/_sparse_ucb_perdecision_ab.sh:30`）。

⚠️ **这条读数是"镜像 A/B"：两臂都是稀疏 UCB，只差树的形态**。同文 `sparse_ucb_ladder_ab_20261107.md:212-215` 明确警告：
> "同配置下'稀疏 vs flat 直接对打'（L4）只有 6pp 差（43.8%），但'各自打 pin'却差 **25pp**。
> 合理解释：L4 是镜像对局（两臂同风格，差异互相抵消）…… ⇒ **用镜像 A/B 会低估稀疏 UCB 的劣势**。"

⇒ **68.8% 不能读成"per-decision 稀疏 UCB 比 flat 强 18.8pp"**，它只说明"一棵树跨候选 > 每候选一棵树"。

**D. 其它相关读数（不是对局）**

- 动作价值判据（`exp_sparse_ucb_value.py`，20 个"能放闪电"决策点）：稀疏 PUCT 在"闪电 top-1"等判据上**没变好**（`sparse_ucb_impl_20261107.md:192`、`:300`）
- 候选访问分布（v2，5483 决策）：头号候选吃 **中位 28.9%** 迭代、`max÷min` 中位 **2.8×**、`argmax(Q)==argmax(访问)` **98%** ⇒ 动态分配真的发生了（`sparse_ucb_perdecision_ab_20261107.md:212-222`）
- ⚠️ **病态锁定**：`seed102 r180 p0` 前 300 次迭代里 **47/48 候选一次都没被访问**，真赢家在 48/150/300 次时访问数是 **0/0/0**（`:231-245`）
- 后续（2026-11-14）在 `AZAI_CAND_MODE=unified + CAND_RESAMPLE=1` 的上下文里，文档把 **"阶段 2（per-decision 稀疏 UCB）"称为"当前瓶颈"**（`docs/plan_light_prior_probe_20261114.md:7`）⇒ 说明 v2 一度是部署候选，但 `_us_vs_external.sh:68` 的 `BASE` **不含** `AZAI_FLAT_SPARSE_UCB` ⇒ **在 A/B 脚本里它始终是实验臂**。

### 2.6 🔴 确认用户的记忆："是否只在 unified 候选生成下测过？"

**结论：是的。`pin` 候选生成下的稀疏 UCB = 无记录。**

我做的检索（可复现）：

```bash
grep -n "CAND_MODE\|SPARSE_UCB" code/test_match/_sparse_ucb*.sh code/test_match/_ab_*.sh
grep -n "AZAI_FLAT_SPARSE_UCB" code/test_match/*.sh            # 非下划线开头的脚本：0 命中
grep -n "AZAI_FLAT_SPARSE_UCB" code/test_match/_us_vs_external.sh   # BASE 里没有
grep -n "SPARSE_UCB" docs/experiment_log.md                     # 0 命中（这批实验没进实验日志）
grep -rn "CAND_MODE" docs/sparse_ucb_*.md
```

证据链：

1. `_sparse_ucb_ab.sh:42` — `COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1"`；`:45` A 臂 = 该 COMMON + `AZAI_FLAT_SPARSE_UCB=1`
2. `_sparse_ucb_ladder_ab.sh:37-45` — L0=`unified`、L1/L2/L3/L4/P1/P2/P1-B **全部** `unified_single`
3. `_sparse_ucb_perdecision_ab.sh:30` — `COMMON="...AZAI_CAND_MODE=unified...;AZAI_FLAT_SPARSE_UCB=1"`
4. `pin` 只出现在**对手臂**：`sparse_ucb_ladder_ab_20261107.md:65` 原文"**B = 部署 pin**（`$BASE` 原样，`AZAI_CAND_MODE` 默认 `pin`、无优化）"（P1/P2/P1-B）
5. `_us_vs_external.sh:68` 的现役 `BASE` **不设** `AZAI_FLAT_SPARSE_UCB`（grep 0 命中）⇒ 部署口径从来不是稀疏 UCB
6. `docs/experiment_log.md` 里 **一条 `sparse_ucb` 相关条目都没有**（这批 2026-11-07/08 的实验只写进了 `docs/*.md`，没走 `run_logged.sh`）

⚠️ **一个容易读错的点**：`az_bridge_ai.py:1385-1389` 有一条硬约束 ——
"`AZAI_CAND_MODE=unified|shape_pin|...` **只与 `AZAI_SEARCH=flat` 组合**；其它 `AZAI_SEARCH` ⇒ **忽略、按 pin 跑**"。
这**不**构成"稀疏 UCB 在 pin 下测过"的证据（它管的是 `AZAI_SEARCH`，而稀疏 UCB 走的是 `AZAI_SEARCH=flat`）。

---

## 3. 对比表（按强度 / 成本排序）

### 3.1 排序表

| 排名 | 版本 | **最佳历史读数**（对手 / 局数 / 日期） | 单决策成本 | 读数是否"干净" |
|---|---|---|---|---|
| **1** | ③ flat（`AZAI_SEARCH=flat`） | **内部镜像 86.0%（n=100）击败 M6c-ROOT**；vs rule_v4 63-1-0（64 局，已打折到 53.1%） | 3.1-3.4 s（部署） | ✅ 内部对打干净；⚠️ 对 rule_v4 要打折 |
| **2** | ① BundleMCTS（`mcts`） | vs rule_v4 **0.656 / 0.672**（各 64 局，2026-10-21） | 2.45 s（257 net_fn） | ⚠️ **类头坍缩制度**（§3.2） |
| **3** | ⑤ 稀疏 UCB per-decision | **镜像 68.8%（16 局，2026-11-08）**；**打 pin 无读数** | 中位 512 迭代；比 v1 快 0.59× | ⚠️ **镜像口径（会低估劣势）**；且**从未在 pin 候选下测** |
| **4** | ④ 稀疏 UCB per-candidate | 镜像 50.0%（16 局）；**打 pin 50.0%（16 局，2026-11-07）** | 5.9 s（vs flat 7.5 s，N=64） | ✅ 打 pin 那批与 P1-B 同批次可比（**结论明确**） |
| **5** | ⑦ light_s1hp（位置层） | **+14.66 HP**（位置层消融）；建 83.6% / 闪 75.0% vs 规则（n=256） | **107 / 67 ms，实跑中位 4.6 ms** | ✅ 但**短视有偏**（作者自评） |
| **6** | ⑥ mc_quiet（阶段 1） | **类维 +64.9pp / 位置维 +13.3pp** | 0.33 s | ✅ 价值消融干净 |
| **—** | ② UnifiedActionSearch | **无对局读数** | ≈2.45 s | 死支 |
| **—** | ⑩ az_depth0_greedy | **无对局读数** | 每候选 1 次 advance | 死支（设计稿） |

**性价比读法**：
- **要"强度"** ⇒ ③ flat 是**唯一有干净内部证据**的强评估器；④ 稀疏 UCB **明确不如它**（+25pp 差距，同批次）。
- **要"便宜"** ⇒ ⑦ s1hp（4.6-107 ms）比所有树/rollout 方案便宜 **2-3 个数量级**。
- **稀疏 UCB 的位置**：**强度不如 flat、成本与 flat 同阶** ⇒ **在"强度/成本"这条前沿上它不在任何位置**（这是这份考古最反直觉、也最重要的发现）。

### 3.2 ⚠️ 哪些读数要打折（"类头坍缩制度"，`docs/actionnet_retrain_summary.md:330`）

原文（`:330-333`）：
> "§10 结论 3 里'搜索增益 100% 在位置维'来自**旧制度**（类头坍缩到闪电、掩码后 91% 回合 HOLD，
> 见 `az_action_factorization_idea.md` L75/L90/L177/L227-239）✗ ⇒ **不可迁移到现在**：现行制度下类维归 MC 仲裁，
> 而实测'有仲裁 0.6797 vs 无仲裁 0.0312（+64.9pp）' ⇒ **类维才是主战场** ✓。"

| 读数 | 是否在坍缩制度下 | 处理 |
|---|---|---|
| ① BundleMCTS 的 A1 0.656 / A2 0.672（2026-10-21） | ⚠️ **是**（早期规则化制度、类头坍缩、91% 回合 HOLD） | **打折**：类维那时几乎不工作，"搜索"测的主要是位置维 |
| ③ flat 的 A3 0.891 / A4 1.000（2026-10-21） | ⚠️ **同上**，且**已被内部对打打折到 53.1%** | **双重打折** ⇒ 不要当"flat 打 rule_v4 有 89-100%"用 |
| ④⑤ 稀疏 UCB 全部读数（2026-11-07/08） | ✅ **否**（`AZAI_MODE=pos-only` + `POSPIN=mc_quiet` + `CAND_MODE=unified`，已是"类仲裁 + 统一候选"新制度） | 可读，但仍受 16 局样本量限制 |
| ⑦ s1hp / ⑥ mc_quiet 的价值消融（2026-11-17） | ✅ 否 | 可读 |
| "位置搜索值 +13.3pp"（`actionnet_retrain_summary.md:335-344`） | ⚠️ **部分是**（2026-10-12，旧制度） | 作者原文已把它标为"旧制度"的更正对象 |

---

## 4. 可行性：把更强的搜索接到 PPO 上

### 4.0 先问一个前提问题（必须诚实提出）

**"稀疏树 UCB 更强"这个前提本身在历史数据里不成立**（§2.5-B：同批次打 pin，稀疏 50.0% vs flat 75.0%）。
所以下面按**两种情况**给建议：**(i) 如果只想换掉 s1hp 的位置层**（低风险，仍值得做）；
**(ii) 如果想用稀疏 UCB 替换掉"类 + 位置"两层**（高风险，且历史证据不支持）。

### 4.1 接口：`ppo_v3_pos.step_decision` 的位置层是怎么接的

**现役路径**（`code/my_ai/az_intent/ppo_v3_pos.py`）：

```
step_decision(state, player, cls, *, av, macro, allowed, pos_fn)          # :565
  └─ assert_cpp_engine(...)                                              # :577（只许 C++ facade）
  └─ available_classes(...)  → 可用类集（精确且便宜，不跑 s1hp）           # :470-540
  └─ decode_action(state, player, cls, pos_fn=pos_fn)                     # :585
       ├─ cls == 0  (BUILD)    → _pos_build(...)      # :246
       │     score_cells_s1hp(state, player, cells, horizon=32,
       │                     make_op=make_build_op, prescreen=False)
       │     → {(x,y): Δhp}  → max(...)                                    # :254-260
       ├─ cls == 17 (LIGHTNING)→ _pos_lightning(...)  # :262
       │     score_cells_s1hp(state, player, posmask[17], horizon=32)
       │     → {(x,y): Δhp}  → max(...)                                    # :269-274
       └─ 其余类 → catalog 的朴素打分（亚毫秒）
```

**所以现役"第二阶段"的实际签名是**：

```
(state, player, cells: ndarray[bool] | list[(x,y)], make_op?) → {(x,y): float}
```

即 **"给定一个类 + 它的合法格集合，给每个格打一个分"** —— 注意这是 **"打分 + argmax"**，不是"选 op"。

**稀疏 UCB 需要的签名**（`sparse_ucb.py:85-93`）：

```python
tree = SparseUcbTree(root_state, root_player=0, horizon=16, cfg=cfg, seed=123,
                     leaf_fn=lambda sts: value_of_states(sts))
out  = tree.run(64)
# out["value"] = W/N（根）；out["root_children"] = 每类的 N/W/Q/P
```

v2（per-decision）还多一个 `candidates=` 参数（候选 bundle 列表，`_Node.cand_root`）⇒
**它能直接吃"任意候选清单"，返回"每条候选一个 Q"** —— **这一点是最关键的适配机会**：

| 需求 | 能否直接满足 |
|---|---|
| `(state, player, cells) → {cell: score}` | ✅ **可以**：`cells` 转成"单类 + 各格"的候选清单（1 个类 × n 格），调 `SparseUcbTree(candidates=[...])`，把 `root_children[i].Q` 当分数返回。**这就是一个 drop-in 替换 `score_cells_s1hp` 的函数**，签名完全一致。 |
| `(state, player, cls) → (op, score)` | ✅ 可以（包一层 argmax），但**只覆盖类内位置**，**不覆盖"类选择"** ⇒ 拿不到稀疏 UCB 真正的跨类能力 |
| **跨类重排**（替换 PPO 的类选择） | ❌ **不行**：PPO 的 logπ 需要"采样到的类"的 log 概率；若搜索改类，`step_decision` 的 B3 守卫会 `raise DecodeMismatchError`（`ppo_v3_pos.py:581-589`）⇒ 必须重新设计为"搜索当教师/当行为策略"，不是"包一层"。 |

**现有代码里最接近的适配层**（可以直接抄，不要新写）：

| 适配层 | 位置 | 为什么最接近 |
|---|---|---|
| `FlatRolloutGreedy._sparse_ucb_value()` | `flat_rollout_greedy.py:581-605` | **已经把 `SparseUcbTree` 包成"一个候选 → 一个分数"**，含 terminal 处理、leaf_fn 注入、`AZAI_SPARSE_UCB_LEAF_CKPT` |
| `FlatRolloutGreedy._sparse_ucb_perdecision()` | `flat_rollout_greedy.py:607-625` | **已经把 `SparseUcbTree(candidates=bundles)` 包成"一批候选 → 一批分数"** ⇒ 这正是 PPO 位置层需要的东西 |
| `UnifiedCandFlatSearch` / `make_unified_searcher_class()` | `unified_cand.py` | 现成的"候选生成 + 统一评分"两阶段装配；`az_bridge_ai.py:1429-1431` 用它换掉 `_searcher_cls` |
| `sparse_ucb.config_from_env()` | `sparse_ucb.py:335-377` | 所有 `AZAI_SPARSE_UCB_*` 已解析好，不用重写 |

**具体接法（最小改动版，约 30 行）**：

```python
# 新文件 code/my_ai/az_intent/pos_ucb.py（或直接塞进 ppo_v3_pos.py 的一个 pos_fn）
def score_cells_ucb(state, player, cells, *, horizon=16, n_iters=None, make_op=None):
    from my_ai.az_intent.sparse_ucb import SparseUcbTree, config_from_env
    cfg = config_from_env(horizon=horizon)
    bundles = [(make_op(x, y) if make_op else None, (x, y)) for (x, y) in cells]   # 单 op 候选
    tree = SparseUcbTree(state, root_player=player, horizon=horizon, cfg=cfg,
                         seed=cfg.seed, leaf_fn=<部署值网>, candidates=bundles)
    out = tree.run(n_iters or cfg.n_rollouts)
    return {pos: float(ch.Q) for ch, pos in zip(out["root_children"], [b[1] for b in bundles])}
```
⇒ 然后 `ppo_v3_pos._pos_build` 里把 `score_cells_s1hp` 换成 `score_cells_ucb` 即可（签名逐字相同），
`decode_action` / `step_decision` / 采集器 / 训练循环**一行都不用改**。

⚠️ **必须先解决的两个不一致**：
1. **叶子评估口径不同**：s1hp 的分数 = **Δhp（值网之外的物理量）**，稀疏 UCB 的分数 = **值网输出（tanh 后 ±1）**
   ⇒ 若混用（比如 s1hp 给建塔、UCB 给闪电），两个类的分数**量纲不同、不可比**，而 `decode_action` 只在本类内 argmax ⇒ 暂时无害，但**不能跨类比较**。
2. **引擎 RNG**：稀疏 UCB **不消费引擎 RNG**（叶子确定性、按节点缓存）；s1hp 也不消费 ⇒ 两者都不破坏 CRN 配对，这点没问题。

### 4.2 成本：训练会慢多少（把数字算出来）

**已知量**：
- PPO 训练：**64 局/iter ⇒ 决策/iter = 55,488~56,199**（`docs/ppo_v3_m18_wide_20261119.md:48-53`，与父 agent 说的 55k 一致）
- 8 workers 并行（`--workers 8`），**rollout wall = 29.7 s/iter**（`:55-56`）
- s1hp 实跑中位 **4.6 ms/决策**（`ppo_v3_m10_h2h_20261118.md:32`）；触发时 107 ms（建）/ 67 ms（闪）
- 稀疏 UCB **每决策 ≈ 5.875 s**（N=64、~20 候选；`sparse_ucb_impl_20261107.md:170`）
  —— 若按部署口径（48 候选 × 64 迭代 = 3072 迭代），量级只会更大，取 **5.9 s** 作下限估计

**估算（8 workers 并行）**：

| 第二阶段 | 每决策 | rollout wall/iter = 55.8k × t / 8 | 相对现役（29.7 s） | 一个 iter 总时长 | 100 iter |
|---|---|---|---|---|---|
| **s1hp（现役）** | 4.6 ms | **32.1 s** | **1.08×** | ≈38.6 s | **≈1.1 h** |
| 稀疏 UCB（乐观，N=16/4 候选，139 ms/候选 ⇒ 0.56 s） | 0.56 s | **3,905 s = 65 min** | **132×** | ≈66 min | **≈110 h** |
| **稀疏 UCB（部署口径，5.9 s）** | 5.9 s | **41,150 s = 11.4 h** | **1,386×** | ≈11.4 h | **≈48 天** |
| 假设压到 300 ms（`plan_hybrid_policy_search:37` 的成本判据） | 0.30 s | **2,092 s = 35 min** | **70×** | ≈35 min | **≈58 h** |

**⇒ 训练期直接跑稀疏 UCB：不可行**（即使压到 300 ms/决策，也要 58 h/100 iter vs 现役 1.1 h）。

**⇒ 只在评测/部署时用：可行，但有两个代价**
1. **评测**：单局从 13-18 s（s1hp）涨到 **~30-40 min/局**（按 5.9 s/决策、~400 决策/局）⇒ 64 局评测从 ~15 min 涨到 **1-2 天**（`JOBS=6`）。
2. **部署（比赛）**：单步决策 5.9 s —— 需要先确认**引擎单步超时**是多少（未查，标为**未确认项**）；
   历史 pin+flat 的 3.1-3.4 s/决策是"能跑对局"的实测口径 ⇒ 5.9 s 属于**同一量级但约 2×**，风险中等。

### 4.3 train-test mismatch 风险

**风险成立，而且是双向的**：

1. **训练用 s1hp、部署用 UCB ⇒ 类选择被"弱第二阶段"优化**。
   PPO 的 logπ 是在"类 c 的位置层会把这一手落在 s1hp 选的那一格"这个前提下的回报上估的。
   换成 UCB 后，同一类的执行效果变了 ⇒ **`A(s, c)` 的估计失配**，`clip_frac` / advantage 全都会偏。
   `docs/plan_hybrid_policy_search_20261119.md:98` 已把这个列为一号风险（"先验失配"）。
2. **反向也成立**：如果离线验证显示"UCB 重排更强"，那说明**训练目标本身次优** ⇒ 应该在**训练里也放宽位置层**，
   否则网络会学成"专门配合弱位置层的类分布"，而不是"最好的类分布"。
3. **缓解手段**（按便宜程度）：
   - **温度平滑**：位置分 z-score 后用 `τ` 调平（`plan_hybrid_policy_search_20261119.md:99`）；
   - **只换"建塔/闪电"两类**（s1hp 本来只覆盖这两类）⇒ 失配面最小；
   - **蒸馏**：用 UCB 的分数当位置头的标签（老路 `collect_pos_rollout_teacher.py` / `train_pos_distill.py` 已有），
     训练期仍用便宜头，部署时可选强搜索。

### 4.4 ⭐ 最便宜的验证方式（不用跑一局对局）

**"离线重排探针"** —— 已有现成模式，**直接抄 `probe_stage1_gap.py` 的结构**（commit `d157a85`，2026-11-19 刚做过同一件事）：

```
输入：一小批真实决策（从 eval 日志 / replay dump 取，~200-500 个决策就够）
对每个决策 d：
  c* = PPO 采样的类
  positions = mask(c*) 的合法格
  a_s1hp = argmax score_cells_s1hp(d, positions)
  a_ucb  = argmax score_cells_ucb(d, positions)
  记录：两者是否一致；Δhp_s1hp(a_ucb) − Δhp_s1hp(a_s1hp)（用 s1hp 当**共同的**度量，保证可比）
输出：一致率 + Δhp 后悔分布（均值 / t / 正负比例）
判据（看数据前写死）：
  一致率 ≥ 90%  ⇒ UCB 在这条路径上**没有增益空间**，直接放弃（省掉后续所有开销）
  一致率 60-90% 且中位后悔 > 0  ⇒ 值得跑 32 局镜像 A/B
  一致率 < 60% 且后悔 ≤ 0      ⇒ UCB 更差，记录否决理由
```

**成本**：纯 CPU、单进程、**0 局对局、0 训练**；每个决策 ~0.11 s（s1hp 建塔） + ~5.9 s（UCB）⇒
**500 个决策 ≈ 50 min**（可缩到 100 个决策 ≈ 10 min 先看方向）。
**风险**：s1hp 当共同度量 ⇒ **偏向 s1hp**（这是有意为之：若 UCB 在"s1hp 的度量"下都赢，那更强）。

**已有的同型脚本（可直接复用，不要新写）**：
`code/test_match/probe_stage1_gap.py`（一阶段 gap）、`probe_s1hp_h_agreement.py` / `probe_s1hp_h_noise.py`（s1hp 自身噪声）、
`code/test_match/counterfactual_probe.py`（47 KB，离线重跑搜索的通用框架）、
`code/my_ai/az_intent/probe_k_iters.py`（预算扫描）。

### 4.5 建议的实验顺序（3 步，按性价比排序）

| 步 | 做什么 | 判据（看数据前写死） | 成本 | 为什么排这个位置 |
|---|---|---|---|---|
| **1** | **离线重排探针**（§4.4）：s1hp vs 稀疏 UCB 在同一批真实决策上的重排结果 | **一致率 ≥ 90% ⇒ 停**（无增益空间）；否则看中位 Δhp 后悔 | **~10-50 min**，0 对局 | **最便宜、最快能"杀死"这条线**；如果一致率高，后面两步全免 |
| **2** | 若 ①通过 ⇒ **32 局镜像 A/B**：**训练不变**（s1hp），**只评测侧**把位置层换成 UCB。A = UCB，B = s1hp，`ab_search_modes.py --paired-sides` | **A 胜率 > 50% 或 Δhp(A−B) > 0**（配对，n=32 ⇒ 2SE ≈ ±18pp ⇒ 最好配 Δhp 读） | **~2-4 h**（32 局 × 30-40 min / JOBS=4~6 ≈ 3-4 h 墙钟） | 这是**唯一能证伪"UCB 更强"**的对局口径；且**不动训练**⇒ 零风险 |
| **3** | 只有当 ② 显示正收益 ⇒ **把 UCB 的分数蒸馏进位置头**（`collect_pos_rollout_teacher.py` + `train_pos_distill.py` 老路），训练期仍用便宜头 | 蒸馏后的头 vs s1hp：镜像 A/B ≥ +5pp | **~6-10 h**（采集 + 训练 + 评测） | 因为**训练期不可能直接跑 UCB**（§4.2）⇒ 蒸馏是唯一能把"UCB 的强度"带进训练的通路 |

⚠️ **不要做的两件事**（会浪费一整天）：
1. **不要**直接用"稀疏 UCB 替换 PPO 的类选择" —— 会撞 `DecodeMismatchError`（B3 守卫），且 PPO 的 logπ 没有定义；
2. **不要**因为"per-decision 68.8%"就认为 UCB 更强 —— 那是镜像口径，同文自己说"会低估劣势"（`sparse_ucb_ladder_ab_20261107.md:212-215`），而打 pin 的直接对照是 **50.0% vs flat 75.0%**。

---

## 5. 未确认项与检索方法

### 5.1 未确认（明确标注，不要当结论用）

1. **`AZAI_SEARCH=unified`（`UnifiedActionSearch`）的对局读数 = 无记录**。只在设计文档与代码里存在；
   `match_results/` 里没有文档引用它的批次。
2. **`az_depth0_greedy` 的对局读数 = 无记录**（`docs/az_depth0_greedy.md` 是设计稿）。
3. **稀疏 UCB 在 `AZAI_CAND_MODE=pin` 下的读数 = 无记录**（这是本报告的核心确认项，§2.6）。
4. **比赛的"单步决策超时"是多少 = 未查**。这决定 §4.2 的"部署可行性"（5.9 s/决策是否可接受）。
5. **`AZAI_FLAT_SPARSE_UCB` 有没有进过 `experiment_log.md` = 没有**（0 命中）⇒ 这批 2026-11-07/08 的实验
   **没走 `run_logged.sh`**，所以没有自动记录的 commit/dirty 信息。commit 只能从文档正文取：
   `32b0849`（阶梯方案定稿）、`5a41dff`（P0-1 修复）、`c074bcf`+`74687c8`（per-decision 方案）、`7870ade`/`e1cb6e7`（s1hp）。
6. **`sparse_ucb.py` 的 `AZAI_SPARSE_UCB_HORIZON`**：两个脚本设了它（`analyze_q_vs_real16.py:231`、`train_td_residual_mlp.py:143`），
   但 `sparse_ucb.py` 的 `config_from_env()` 里**没有读这个变量**（horizon 由调用方传）⇒ 疑似**过时/无效 env**。

### 5.2 本次检索的命令（可复现）

```bash
# 版本枚举
ls code/my_ai/az_intent/*.py | grep -E "search|mcts|ucb|tree|s1hp|mc_|leaf"
grep -n "AZAI_SEARCH" code/test_match/az_bridge_ai.py        # 3 个取值：1417 flat / 1474 unified / 1506 else→BundleMCTS
grep -n "^class \|def __init__" code/my_ai/az_intent/{mcts,bundle_mcts,flat_rollout_greedy,unified_action_search,sparse_ucb}.py

# 稀疏 UCB 参数
sed -n '49,64p'  code/my_ai/az_intent/sparse_ucb.py          # env 表
sed -n '335,377p' code/my_ai/az_intent/sparse_ucb.py         # config_from_env 默认值
grep -n "AZAI_SPARSE_UCB" code/my_ai/az_intent/sparse_ucb.py | wc -l   # 60+ 处

# "是否只在 unified 下测过"
grep -n "CAND_MODE\|SPARSE_UCB" code/test_match/_sparse_ucb*.sh
grep -n "AZAI_FLAT_SPARSE_UCB" code/test_match/*.sh          # 非 _ 开头：0 命中
grep -n "SPARSE_UCB" docs/experiment_log.md                  # 0 命中

# 读数
sed -n '8,50p'    docs/sparse_ucb_ladder_ab_20261107.md      # L0-L4 + P1/P2/P1-B 总表
sed -n '171,231p' docs/sparse_ucb_ladder_ab_20261107.md      # P1/P1-B/P2 明细 + 25pp 定量
sed -n '11,31p;180,222p' docs/sparse_ucb_perdecision_ab_20261107.md   # v1/v2/v3 谱系 + 68.8%
sed -n '161,192p' docs/sparse_ucb_impl_20261107.md           # 成本实测表 + 分项

# 打折判据
sed -n '318,335p' docs/actionnet_retrain_summary.md

# PPO 接口与成本
sed -n '565,590p' code/my_ai/az_intent/ppo_v3_pos.py          # step_decision
sed -n '176,275p' code/my_ai/az_intent/ppo_v3_pos.py          # 位置层（_pos_build / _pos_lightning）
sed -n '43,60p'   docs/ppo_v3_m18_wide_20261119.md            # 55.5k 决策/iter、38.6-58.1 s/iter
sed -n '25,35p'   docs/ppo_v3_m10_h2h_20261118.md             # s1hp 中位 4.6 ms/决策
sed -n '581,625p' code/my_ai/az_intent/flat_rollout_greedy.py # 现成适配层
```

### 5.3 局限（如实记）

- 所有读数**采信文档记录**，**未逐局重算 `match_results/` 里的 RESULT 行**（只读考古 + 时间预算 45 min）。
  若要复核 P1 的 8-8，路径是 `match_results/sparse_ucb_p1_vs_pin_20261107/`。
- 稀疏 UCB 各档只有 **16 局** ⇒ **所有结论都只能读方向**；本报告在"结论"处一律标注了样本量。
- 未跑任何对局、未训练、未起多进程；检索期间机器上若有训练在跑，**未对其造成影响**。
