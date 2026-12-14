# C031：M52 rollout 策略对 C027 实战反事实的离线校准计划

## 研究问题与范围

比较 M52 固定候选评分器（C002 的 H16/N64/G99 CriticLeaf）在不同 rollout 行为下，对真实同局动作替代结果的排序能力。当前只做离线回放与模拟，不启动 live match，也不据此直接改部署默认值。

主样本是 C027 预先标记的 12 个终局根（BUILD、LIGHTNING、DOWNGRADE-veto 各4）；同根候选固定为源对局实际 C002 stock 动作、C027 ordinary-menu runner-up、C027 outside-menu 动作。另在同样的36根上评分，结合已记录 H48 branch 作为次级描述。C027 的历史终局只用作评价标签，不用于改根、候选、调度、模型或阈值。

## 预检查与标签

- 读取 C027 `roots.json`、72行 `raw/branch_results.jsonl`、原始源局及分支 trace。要求36根、每族12；所有72分支 `valid`、动作前缀精确、root action 与指定三元组相同、illegal=0、seed/seat 与 root 匹配。终局行必须 verdict=engine、terminal=True；H48非终局截断行允许 `hp_tiebreak` 且 rounds 恰等于预定 cutoff。只有预选的12根×2 alternatives 是计划终局运行，这24分支必须真实终局。stock 来源完整对局终局有效。
- 按 C027 的 C++ replay 重建每个根，重新检查 `state_fingerprint` SHA256+engine RNG、源 action、三候选操作三元组和 dry/cold 合法性；不匹配根拒绝进入评分并明确记录。候选列表顺序固定 `[stock, menu_runner_up, outside_menu]`。
- primary 真实标签为各分支终局 `C002-perspective HPdiff(branch) − HPdiff(source stock)`，stock 标签固定0。只对分支 `|ΔHP|≥3` 的配对统计主要符号命中，较小幅度和 HP 平局另列。胜负/tiebreak 不混入 HP 标签，单独报告。
- 次级标签为 C027 原始 H48 `delta_hp_h48_vs_source`，36根所有有数据分支。它不替代主终局结果，也不参加 go/no-go。

## 固定评分与 rollout 对照

三种 rollout 均用同一个 FlatRolloutGreedy、候选操作、引擎、CriticLeaf、H=16、每候选N=64、`hp_diff(leaf)+0.99^Δ V(leaf)`、HP scale 1.0、相同完整引擎推进规则；取消所有额外 bonus/UCB。正式诊断关闭 prefix-tree 缓存，使 B/C 的调用与操作频率按每条 N64 trajectory 精确计数；它不改变样本或叶值。Smoke 要求 A 的 direct 与 canonical prefix-tree searcher 对三个候选分数逐位相同；报告的 direct 墙钟成本不当作部署缓存路径延迟。候选和 rollout 复核流采用固定 salts `[53,59,61]`，所有候选/rollout臂用相同 seed、root decision index 及候选顺序；主评分取三个salt的候选均值，不调参。对三个固定候选执行所有三种 arm 内的全部三对比较，不能只报告相对 stock 的 pair。

- **A：C002 canonical**：C002 原 opponent-only random build/downgrade churn，decay C=1,k=3，保持 H16/N64/G99。
- **B：scheduled random control**：双方只在 rollout 相对round `[0,4,8,12]` 获得行动机会；每边每 slot 同一个 p=0.6 gate，动作沿用 C002 随机 build(0.7)/downgrade 规则。B/C分别使用独立的slot-action RNG，gate及action-seed通过相同保留流生成，因此两 arm 的机会数配对，不因策略内部消耗随机数而漂移。它隔离“动作频次/侧数”的影响。
- **C：scheduled PPO**：双方使用已核对 checkpoint `checkpoints/ppo_cls_prior_statsmlp_distilled.pt`（stats42 MLP）并复用 `adaptive_rollout_policy.choose_action(select_mode='sample')`，在完全相同的 `[0,4,8,12]` rollout slots 和 p=0.6 gate 后采样合法 class/操作，位置从均匀合法操作中抽取，不用 S1HP。它用 B 作机会匹配的策略对照，A 作当前部署口径对照。B/C 给每个可行动的 side 同一个 gate draw 及独立 action seed；如同一rollout round中P0实际出招，则用克隆状态应用其op后再为P1采样/判合法。候选根动作之后不得让同一玩家在 advance 前再次行动：P0 根的round0 rollout slot只允许P1行动；P1根按canonical子状态先advance，再进入后续slots。

所有候选在一次 `only_extra` search 中按固定次序评分，stock、menu runner-up、outside-menu 使用 index0/1/2；每个 arm/salt 都重建相同 C002 engine。记录每根/候选/arm/salt的 HP分、rollout数、模拟advance/轮数、prefix节点、时间、双方policy调用数、随机有效操作数、PPO接受动作/hold数。严格核对每个搜索都完成N64/H16上限（终局提前停止例外），任何 arm 使用相同预算定义。

## 主读数与先验继续门槛

主统计用12个终局根里 stock/menu/outside 的全部三种两两组合（总36 pairs）的真实分差；父审计预期有24个 informative pairs 满足 `|ΔHP|≥3`（BUILD6/LIGHTNING11/DOWNGRADE-veto7），HP exact/near ties另列并报告各候选组合数。对真实差 `|ΔHP|≥3` 的 pairs 比较预测ΔQ符号，给出严格符号准确率和预测平局按0.5计的 correct-pair equivalents；根级按三个Q均值选 top action，报告相对可达真实最佳候选的终局HP regret、选中操作的terminal winner/tiebreak结果。所有区间/敏感性按 seed 簇，不把同seed两侧当独立样本。

仅当预先指定的 C scheduled PPO (1) 相对 A canonical 在三候选全部两两比较所得的24个 informative pairs 上提升至少3个 correct-pair equivalents，(2) 根级平均终局HP regret 至少降低0.75 HP，且(3) 对六个 seed 逐一留一重算时两项改进方向均仍成立，才建议另行开展独立验证或 mirror；这只是后续研究门槛，不能视作胜率证据。主12根来自6个distinct seeds、P0/P1各6根，按family预选且样本少，不做总体胜率推断。B只解释schedule/frequency confounding，不用于另行挑参数。H48与分类/座位切片描述性呈现，不触发门槛。

## 运行、产物和局限

先跑一个 terminal root smoke，核验 replay fingerprint、C002 critic和budget、三个candidate mapping、两种 scheduled rollout slot、P0首轮保护、B/C matching gates及统计数组。正式采集按36根运行以同时评估H48 secondary，最多8个 worker，每个Torch线程1；产物放 `training_history/c031_rollout_policy_terminal_calibration_20261210/`。不修改 `Ant-Game` 或生产AI源文件。完成后写结果文档并更新实验日志，代码与结果分 scoped commits。

终局子样本仅12根、6个seed，按家族预选且非独立，也可能存在分支续局中的运行时差异；固定H16反事实rollout与整局实战动作变化并不等同。该校准只能判断本次固定设置下是否值得独立复验。

## 数据来源

- [C027结果](c027_c002_same_state_branch_results_20261209.md)
- 根与分支：[roots.json](../training_history/c002_runnerup_same_state_branch_20261209/roots.json)、[branch_results.jsonl](../training_history/c002_runnerup_same_state_branch_20261209/raw/branch_results.jsonl)
- scorer：[flat_rollout_greedy.py](../code/my_ai/az_intent/flat_rollout_greedy.py)、[critic_leaf.py](../code/my_ai/az_intent/critic_leaf.py)
- scheduled policy：[adaptive_rollout_policy.py](../code/my_ai/az_intent/adaptive_rollout_policy.py)、`checkpoints/ppo_cls_prior_statsmlp_distilled.pt`
