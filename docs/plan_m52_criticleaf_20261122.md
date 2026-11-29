# 计划 · M52 —— 叶子评估器换成 PPO critic（γ=0.98 的 V^π，语义对齐 `hp_now + γ^Δ·V`）

> **2026-11-28 事后审计**：此文保留 11 月 22 日的原始计划，但标题中的“语义对齐”判断是错的。计划把 `hp_now` 指定为搜索**根节点**血差，漏掉根到叶期间已实现的 HP 变化。现行代码对非终局叶使用 `hp_diff(leaf)+γ^Δ·V(leaf)`，终局叶用真血差；M52 原始 4/16 不能判断修正后的路线。见 `docs/m52_criticleaf_20261122.md` 顶部修正说明。

写于动手前（2026-11-22）。交付报告：`docs/m52_criticleaf_20261122.md`。

## 0. 任务（用户原话摘要）

搜索（`az_bridge_ai*`，现役 = M44 口径 `az_bridge_ai_ppo_e3.py`）的叶子评估器现在是
**老值网**（`checkpoints/posnet_A_k5_m32.pt` 的 value 支路，标签 = 终局血差 MC 回报）。
要测的替代方案：**PPO 的 critic（bootstrap 的 V^π，γ=0.98）当叶子**，并且把叶子分数改成
`叶子得分 = 当前 hp 差 + γ^剩余 · V(leaf)` 的**语义对齐版**。

硬要求：默认行为逐位不变（新开关 `AZAI_LEAF_SRC`，默认 `legacy`）；两臂逐字相同；单元自检要报
两种打分的**排序是否不同**；然后跑镜像 16 局（8 并发）。

## 1. 先确认现役口径（读代码，不猜）

### 1.1 现役叶子值（legacy）

调用链（现役 `AZAI_SEARCH=flat` + `AZAI_CAND_MODE=pin`）：

```
az_bridge_ai.build_engine()
  → FlatRolloutGreedy(net_fn, value_model=load_three_models(ckpt)[2], feature_extractor=feat, ...)
      → search() → 每候选 N 条 rollout（`_tree_rollout_value` 前缀树）
          → _leaf_values(leaf_states, player)                       # flat_rollout_greedy.py:498
              → _leaf_values_with(value_model, feat, states, player) # :511
                  raw = value_of(value_model(board, stat))          # 三网 dict["value"]
                  if self.value_tanh: raw = torch.tanh(raw)         # AZAI_VALUE_TANH 默认 1
      候选分 = mean(叶子值)；叶值量纲 ≈ [-1, 1]
```

**输出口径（以代码为准）**：

* 值网训练目标 = `clip((hp_us − hp_opp)/20, ±1)`（`code/my_ai/train_value_net.py:19,58,100`、
  `code/my_ai/value_network.py:13`；`docs/alphazero_auto_iteration_design_20261107.md:32` 同口径），
  损失 `MSE(tanh(v), target)`；
* 部署时 `tanh(raw)` ⇒ **1.0 个单位 ≈ 终局血差的 20 HP**（HP = 20 × v）；不做反归一化。

⇒ **legacy 的 HP 换算系数 = 20**（仅用于报告里的量纲对照；legacy 臂**不改**任何数值）。

### 1.2 PPO critic（本任务要接的）

* `code/my_ai/az_intent/ppo_v3_collect.py` 的奖励口径：`r_env(t) = diff_p(t+1) − diff_p(t)`，
  `diff_p = hp_us − hp_opp`（**原始 base_hp**，未归一化），按 `(game_id, seat)` 分轨迹；
* `code/my_ai/az_intent/ppo_v3.py:compute_gae/compute_returns`：λ=1 ⇒ `V` 的回归目标是
  `G_t = Σ_k γ^k r_{t+k}`（**HP 单位**），γ 按**该座位的每个决策**打折（= 每回合一次）；
* 训练侧 **不做 ret_norm** 时（`ret_norm` 缺省 0）⇒ 没有 σ 缩放 ⇒ **V 的量纲就是 HP**。

⇒ `V_critic` 单位 = HP，**不需要 ×20**；它表示"从此刻起**未来还能拿到多少** HP 差"，
不是"终局总额"⇒ 与 legacy 差一个"当前 hp 差"的常数项 + 折扣项 ⇒ 这就是语义对齐版要补的。

### 1.3 ⚠️ 任务书指定的 ckpt **没有 critic**（必须写清）

`training_history/ppo_v3_e3_long/iter0150.pt` 的 `critic="none"`、`policy_state` 里**没有任何
`value_head.*` 键**（实测，见报告 §1.3）。E1/E2/E3 三条 PPO 线都没训过 critic。

本仓库**存在** critic 的 ckpt 只有 M14 四臂（`training_history/ppo_v3_m14_*`）。其中
**γ=0.98 + 独立骨干 critic（vsep）** 的唯一一个是
`training_history/ppo_v3_m14_g098_vsep/iter0080.pt`（`spec.critic=vsep`、`gamma=0.98`、
`gae_lam=1.0`、`explained_var≈0.45`、31,457 参数），而且它**已经被本项目当值网用过**
（`docs/ppo_v3_pos_scorer_referee_20261120.md:114`）。

⇒ **决策**：把 critic 路径做成**通用加载器**（`AZAI_LEAF_CRITIC_CKPT`），默认值指向
`ppo_v3_m14_g098_vsep/iter0080.pt`；**加载不到 value 头就 raise**（绝不静默退回 legacy）。
报告里明确写"未能用任务书指定的 E3 ckpt（它没有 critic）"。
等以后 E3 线训出 critic，只改一个环境变量即可复用本机制。

## 2. 实现（最小改动，默认路径一个字节都不碰）

### 2.1 新模块 `code/my_ai/az_intent/critic_leaf.py`

* `load_critic_leaf(ckpt, feat, ...)`：`ppo_v3_train.load_ckpt` 读 ckpt（**只取 `policy.value_head`**），
  断言 `value_head is not None`；读 `gamma`；包成 `CriticLeaf`；
* `CriticLeaf.values(states, root_player, root_round, hp_now)`：
  * 终局叶：`score = diff(leaf) = hp_us − hp_opp`（真·终局总额，HP）；
  * 非终局叶：`score = hp_now + gamma^(round_index(leaf) − root_round) · V(leaf)`（HP，**不 tanh**）；
  * 前向 = 与现役同一套 `feature_extractor.encode_observation` + 分批（`AZAI_FLAT_BATCH`）；
* `describe()` 一行：ckpt / critic 类型 / γ / 换算系数 / 参数量（供启动日志）。

### 2.2 `flat_rollout_greedy.py`：一个受保护的提前 return

`__init__` 加 `self.critic_leaf = None`（默认 ⇒ 后面那个 `if` 恒 False，**数值路径与改动前逐位相同**）。
`_leaf_values_with()` **开头**：

```python
if self.critic_leaf is not None and value_model is self.value_model:
    return self.critic_leaf.values(states, root_player,
                                   root_round=self._critic_root_round,
                                   hp_now=self._critic_hp_now)
```

`search()` 里**只在 `critic_leaf is not None` 时**写这两个上下文变量（默认不写 ⇒ 连属性都不多设）。
`value_model is self.value_model` 这个额外条件保证**稀疏 UCB 臂**（传另一个值网）不会被劫持。

### 2.3 `az_bridge_ai.py`：读开关 + 构建 + 一条日志

* `AZAI_LEAF_SRC`（默认 `legacy`；`critic` 才切）。不认识的取值 ⇒ 打日志并按 legacy（与既有风格一致）；
* `AZAI_LEAF_CRITIC_CKPT`（默认 M14 F 臂）、`AZAI_LEAF_CRITIC_GAMMA`（默认取 ckpt 的 gamma）、
  `AZAI_LEAF_CRITIC_HP_SCALE`（默认 1.0，= 每 1 单位 critic 输出多少 HP）；
* 只在 `AZAI_LEAF_SRC` **非空**时打一行 `[leaf] LEAF_SRC=... CKPT=... GAMMA=...`（默认不设 ⇒ 零日志）。

### 2.4 新臂 `code/test_match/az_bridge_ai_m52_criticleaf.py`

与对照臂 `az_bridge_ai_ppo_e3.py` **逐字相同**，只多两组 env：
`AZAI_LEAF_SRC=critic`、`AZAI_LEAF_CRITIC_CKPT=...`；并加启动断言（防静默回退）+ 打印
`LEAF_SRC=critic CKPT=...`（`_smoke_arm.sh` 要能看到）。

## 3. 自检（三件，缺一不可）

1. **默认逐位不变**：同一进程内、同一局面/同一组候选，`AZAI_LEAF_SRC` 不设 vs 设 `legacy`
   ⇒ 叶子分逐位相同；再用 `git stash` 前后同一脚本的搜索结果 hash 比对（证明改动本身是 no-op）。
2. **单元自检（任务书 ④）**：同一个局面、同一组候选，分别用 legacy 与 critic 算叶子分，
   报 argmax 是否不同 / 分数排序的 Spearman / 逐决策"排序不同"的比例。
   若 100% 相同 ⇒ 说明改动没生效，必须在报告里明说。
3. **两臂 smoke**：`bash code/test_match/_smoke_arm.sh <arm>` 都过，且 A 臂启动打印里有
   `LEAF_SRC=critic` 与 critic ckpt 路径。

## 4. 镜像 A/B（16 局，8 并发）

```
python -u _tmp_ladder.py --tag=M52_CRITICLEAF --jobs=8 --retry-invalid 1 --final-sweep \
  --ai0=code/test_match/az_bridge_ai_m52_criticleaf.py \
  --ai1=code/test_match/az_bridge_ai_ppo_e3.py \
  7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r
```

* A（挑战）= critic 叶 / B（对照）= legacy 叶；座位约定：A 胜率 >50% 或 Δhp(A−B)>0 ⇒ 挑战臂更好；
* 判据：A ≥ 58%（即 ≥10/16）或 Δhp 显著为正 ⇒ 有信号；≈50% ⇒ 无差别；
* **必报每决策耗时**（p50/p95/max；比赛 10 s 上限，现役 max 已 ~4 s）。

## 5. 风险 / 未验证项

1. critic 的 ckpt 不是任务书指定的那个（E3 无 critic）⇒ 结论只能代表"这个 critic"；
2. V 是**策略相关**的：M14 F 臂的行为策略与现役搜索策略不同 ⇒ 严格说 V 是 off-policy 估计；
3. `hp_now` 在同一决策内是**常数** ⇒ 对排序无影响（报告里会写明：真正的差异项是 `γ^Δ·V`）；
4. 16 局的分辨率有限（A 胜率的 95% 区间约 ±25pp）⇒ 只能用"≥58%/≤42%"这种粗判据。
