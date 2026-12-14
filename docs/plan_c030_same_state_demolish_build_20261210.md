# C030 离线同局“拆 BASIC 并新建”对照计划

## 问题

检验在同一个 C002 决策状态下，把己方一座 BASIC 塔降级拆除并在另一格建 BASIC（两操作组）是否比最佳单操作更有叶值。评估只用于决定是否开展后续 live continuation；此阶段不启动实战分支，也不改变部署代码。

## 数据与根抽样

- 从 C028 使用的两组 G99 C002-versus-RU 完整日志重放：`E3_G99_CRITICLEAF_VS_RUNNERUP_16` 与 `C002_M52_RU_15_22_J8_20261203`，共 32 个 seat/game logs。先核验双方标签、完整引擎终局、零非法及 C002 环境，再用原生 C++ facade 按 logged action rounds 重放。
- 候选根只取 C002 实际 HOLD、单 BUILD 或 DOWNGRADE 决策，且局面至少有一座己方 BASIC、拆后另有可用己方高地建格。样本目标 72–96 个 unique `(seed, seat, round)` 根，跨 32 局尽量均匀、覆盖 early/mid/late；所有 C002 源动作家族都保留，记录可用总数及各家族的自然分母。
- 按拆 BASIC 后是否解锁建塔购买力分层：`unlock` 表示初始金币不足以按当前塔数购买、但拆塔退款后能按减少后的塔数购买；`already_legal` 表示至少一个候选格拆前即能合法购买。目标在两层间尽量均衡，再按源动作家族、时段及局做确定性 round-robin 选取。只用状态/合法性和 fixed salt 选根，不读取源胜负或未来结果；不足时记录缺口并在另一层或家族中补足。
- 源日志中的胜负只用于事后描述，不参与根挑选。每局最多三根为目标；如池子限制了均匀度，报告实际 game/seed/seat 覆盖。

## 每根的候选与合法性

- 先用标准 C002 完整菜单运行一次，保留其全部 ordinary bundles、每个分数、实际 stock argmax，并要求 stock action 与源日志一致；不匹配根不进入主分析并记录原因。后续把 stock action 与整份 ordinary shortlist 都纳入共同随机数对照，避免只和容易的单操作比较。
- 生成最多两个 plausible BASIC 拆除候选：若 stock 本身拆 BASIC，优先保留该塔；其余位置按现有 H32 S1HP 单塔拆除评分确定顺序。对每个拆除后的状态用现有 BUILD S1HP 给合法格打分，取前 2–4 格，且格子必须不同于被拆塔原位置。
- 对每个拆除×落点组，依原顺序逐个 op 执行 dry legality（`pending` 传此前已接受 op）和 C++ cold legality；两者全通过后才在 clone 上对完整 op 列表调用一次 `apply_operation_list`。这避免拆塔与建塔分开调用造成同回合 tower-id/金币口径绕过。无效组不评分，只保存拒绝原因。
- 同根比较 HOLD、每个拆塔单操作、拆前合法的 shortlist BUILD 单操作、完整 ordinary C002 菜单（含实际 stock action）与全部通过合法性的拆+建组。组内必须拆一座 BASIC、在另一格建塔。

## 同分数与独立复核

- 评分统一复用 canonical C002 `FlatRolloutGreedy.search`/critic 叶路径：H16、N64、G99 CriticLeaf iter0050、gamma .99、HP scale 1.0、random rollout、仅对手侧动作、decay(C=1,K=3)、不加 bonus。每个候选作为单独 `only_extra=True` 候选调用，重置相同 `decision_idx`、rollout seed、候选 index 0，使同一根的候选共享 64 条随机流；P1 的组动作一次应用后由搜索器按 C002 规则 advance。
- Salt 53 用作候选发现：对全部单操作、普通菜单项和合法两操作组打分，选择发现阶段最高组、最高单操作、最高 ordinary 菜单操作及 C002 原 stock action。其余预先固定 salts 54、55、56 只评价这些锁定 finalist 与发现阶段最佳组的两个组成单操作；不得按复核结果重新挑选候选。所有盐下候选仍用相同 stream index 配对。
- 保存每个 finalist 每个 salt 的 HP 分数、操作、菜单来源、费用/退款/购买力、根指纹、合法性证据、耗时及唯一搜索读取数；逐根和按 seed cluster 汇总。

## 预先定义的 live go/no-go 规则

只有发现阶段锁定的最佳拆+建组，在 salts 54–56 平均相对“最佳合法单操作”（salt53 选出的最佳单操作）至少 +2 HP，且至少 60% 根的复核均值为正、seed-cluster 95% bootstrap 下界大于 0，才建议继续 live continuation。判定可由全体根或 `unlock` 子组单独通过；unlock 子组至少要有 20 根、覆盖至少 8 个 seed 才可单独触发 go。还将报告最佳拆+建组复核收益 ≥+2 HP 的根占比；已能单独建塔与其他家族结果为描述性结果。未满足规则则不开展正式 live 分支；阈值只作筛查门槛，不等同于实战收益。根挑选和 go/no-go 都不使用源对局终局胜负。

## 运行与交付

- 先跑一根 smoke：重现 logged C002 stock，验证一组拆+建 dry/cold 及整组应用、HP 评分有限且维度 H16/N64/G99 正确，并确认单独拆/建候选对照存在。
- 正式离线采集通过 `code/run_logged.sh`，单进程调度最多 8 个 worker，每个 torch 线程 1；原始小数组写入 `training_history/c030_same_state_demolish_build_20261210/`。不编辑 `Ant-Game`，不进行实战运行。
- 完成后用脚本校验所有 NPZ/元数据 finite、合法组确为两 op、各盐候选顺序一致、P1 round advance 及最终样本根数；把结果与不足/局限写入独立结果文档及 `docs/experiment_log.md`，单独提交。

## 来源

- C028 同局分支代码与两组日志清单：`code/test_match/c002_quick_sniper_branches.py`、`match_results/ladder_logs/E3_G99_CRITICLEAF_VS_RUNNERUP_16/`、`match_results/ladder_logs/C002_M52_RU_15_22_J8_20261203/`。
- C002 same-state strict replay/分支解析：`code/test_match/branch_c002_vs_runnerup.py`、`code/test_match/c002_branch_common.py`。
- G99 H16 depth scorer/critic：`code/test_match/collect_m52_critic_depthwise.py`、`code/my_ai/az_intent/flat_rollout_greedy.py`。
- BUILD/DOWNGRADE S1HP helpers：`code/my_ai/az_intent/ppo_v3_pos.py`、`code/my_ai/az_intent/light_s1hp.py`。
