# 专家单动作补充提案器：数据审计与预注册方案（2026-12-10）

## 目标与范围

用最近 64 局 C002 对亚军/冠军的有效终局对局，训练一个小型监督模型，只为当前 M52/C002 提供额外的 **单操作 BUILD 或 DOWNGRADE** 候选。现有搜索菜单和 H16/N64/G99 评分器仍负责最终选择；模型不能改写 C002 已选动作，也不能用多操作束、半个 bundle 或 HOLD 作为学习标签。此阶段只做离线数据集与固定 K 候选覆盖审计，不做 GPU 训练、镜像对战或外部对战。

本计划的目标是验证“当前对局分布里，可否便宜地补出 C002 原菜单没覆盖的专家式 BUILD/DOWNGRADE 候选”。专家标签只是行为克隆目标，不代表最优动作；候选召回或覆盖提升不等于 AI 强度提升。

## 数据源与有效性门槛

使用 `code/test_match/c032_lightning_timing.py::_games()` 的同一 64 局来源：

- `match_results/ladder_logs/E3_G99_CRITICLEAF_VS_RUNNERUP_16`（亚军，seed 7–14，16 局）；
- `match_results/ladder_logs/C002_M52_RU_15_22_J8_20261203`（亚军，seed 15–22，16 局）；
- `match_results/ladder_logs/C002_M52_CHAMP_15_30_J8_20261203`（冠军，seed 15–30，32 局）。

这些来源已由当前任务独立用原生 C++ 引擎重放并核对 64/64 完整终局 HP/胜者；正式抽取仍须在 dataset manifest 记录逐局 verdict、非法动作数、C++ 终局与源日志终局一致性，以及日志/引擎/特征器代码哈希。任一局不能精确对齐则整局排除并说明原因，不从不完整或只靠推测状态的旧日志补数。

现有专家动作库存摘要为亚军 16,338 个决策（1,717 个单操作、1,752 个多操作），冠军 16,263 个决策（3,639 个单操作、2,424 个多操作）。标注只采用专家实际执行、恰好一个操作且类型属于 BUILD 或 DOWNGRADE 的决策。记录并公布其余单操作类型、HOLD、所有多操作束、以及两位专家各自的拒收数量；不拆分多操作束来伪造标签。

### Seed 分组与固定切分

切分单位是基础 seed。相同 seed 下的不同对手、P0/P1 座位、重试 token 或相邻来源必须全部进入同一 fold，杜绝同图/同 seed 轨迹泄漏。以对手和座位作约束，固定分层分配约 60% seed 组 train、20% validation、20% locked test；分配算法和 seed 列表写进 manifest 后锁定。每个 split 都列出亚军/冠军、P0/P1 和 BUILD/DOWNGRADE 标签计数；若某个稀有类别的 test 样本过少，照实报告，不因结果移动 seed 或反复重切分。

## 特征与标签

从原生 C++ 引擎沿有效日志逐操作重放，在每个专家决策点的动作执行前提取状态。采用 player-relative 的现有 `FeatureExtractor` 28 通道 board 与 42 维 stats；对目标玩家视角编码，保留可还原 seat、round、专家身份、资源/冷却和状态来源的元数据，但不把 game/seed/token 当模型输入。实施中优先复用 `code/my_ai/fireable_features.py`、`code/my_ai/az_intent/pos_geo.py` 与现有 action-map 模型约定。

监督样本只含 BUILD `(class=BUILD_BASIC, x, y)` 或 DOWNGRADE `(class=DOWNGRADE, x, y)` 的真实单操作标签。若 C++ operation 在动作前状态下不能 dry/cold 合法应用，则视为解析/对齐错误，停止该局并审计；不把它转成 HOLD。动作标签按玩家相对坐标体系无损保留。

同时缓存 C++ 引擎在每个状态上可执行的合法 BUILD 位置、合法 DOWNGRADE 对象/位置，并记录原生操作三元组。模型输出仅在这些合法动作上归一化/排序；非法位置不得进入 top-K。合法性在模型打分后仍由引擎复核。

## 模型与固定预算候选

训练一个适度小型 CNN policy head（最多 4–6 个 32-channel 卷积块，stats 使用小 MLP），共享 encoder，BUILD 与 DOWNGRADE 使用独立位置 logits。模型只按 expert 单操作决策训练；不将 HOLD/多操作拆成位置目标。避免把多数 HOLD 混进条件策略后让模型只学会 HOLD；所有结果同时报告按全部 expert 决策归一的动作发生率与按 eligible 单操作归一的条件召回率。

训练目标为 train split 的合法位置 masked cross-entropy；masked logits 只覆盖对应动作类别的引擎合法位置。模型选择仅使用 train/validation；locked test 不用于调架构、温度、类别权重、K 或 gate。若实现需要类别平衡，权重只从训练 split 计算，主报告另给未经重加权的行为克隆基线，避免通过人为稀有动作加权掩盖自然频率。

固定提案预算 `K=1, 2, 4`，主要候选预算为每个目标类别各最多 1 个 extra op（合计不超过 2 个），并单独报告 K 曲线。每个模型候选须与 C002 的 ordinary menu 去重；在菜单中已有的动作不算新增覆盖。对每个状态保存：

1. `expert_single`：符合 BUILD/DOWNGRADE 单操作条件的专家标签；
2. `C002 ordinary`：由相同 C++ 状态及 M52/C002 scorer 重建的原始合法普通菜单；
3. `C002 heuristic extra`：若预算允许，从所有未进 ordinary menu 的合法动作中，以 incumbent 的 S1HP/位置 heuristic 评分取 top-K 的基线补充动作；
4. `learned extra`：模型在同一合法动作全集中取 top-K、排除 ordinary menu 后的补充动作；
5. `gated learned extra`：一个预注册的置信度 gate 变体，仅在 validation 上一次性定阈值；locked test 中不改 gate。

匹配 candidate budget：learned extra 与 heuristic extra 每状态各占相同最多 K 个槽位；如果候选与 ordinary menu 重叠，则用同一套预注册的下一名补位规则，预算不得暗中增加。若 C002 只能对某些类别/状态合法地产生 heuristic proposal，记录 unavailable；比较以两者共同可用的状态为主，并另外给全量覆盖率。

## 评估读数与判定

本阶段主结果是 **locked test 的候选覆盖/行为拟合诊断**，不作强度判定：

- BUILD、DOWNGRADE 分开报告 top-K expert-label recall、precision、MRR；统计时同时给 eligible expert single-action 分母和所有 expert decisions 分母。
- 分开报告 ordinary menu 已覆盖的 expert 标签、learned/heuristic extra 新增覆盖的标签、两者重叠与独有新增覆盖；给出 coverage∩expert-label 和 coverage∩C002-menu，避免把 menu 已有动作包装成模型收益。
- 按对手、玩家座位、round 段、金币/合法候选数分层；已知 HOLD 与多操作决策作为“无监督标签/自然缺席”切片单列，不把它们当负样本或推断为模型失败。额外列出每个切片的基数。
- 报告模型候选在 C002 评分下相对原 ordinary menu 与等预算 heuristic extra 的分数、名次和新候选比例；分数是 search heuristic 诊断，不是终局质量标签。
- 所有统计按 seed 组 bootstrap；同一 seed 的 opponent/seat/game 不作为独立样本。报告逐 seed 配对差和区间。

仅当 locked test 上模型在 C002 ordinary menu 之外有可重复的增量 expert-label coverage，且等预算 heuristic extra 基线没有相同增益，才建议另行登记一个真实镜像挑战配置。该门槛只批准后续 strength test，不表示提案动作更优。

## 后续强度验证（本计划不执行）

若离线审计过门槛，另写实施计划、登记新 battle ID，再做单变量 M52/C002 mirror A/B：A=带 learned supplemental proposal 的挑战臂，B=现役 C002；仅额外候选提案来源不同，rollout 数、H16/N64/G99、菜单既有项、预算、执行接口和座位随机化固定。必须加入同预算的 incumbent S1HP/position heuristic extra 对照；如样本预算允许，使用随机合法额外动作作候选价值安慰剂。先做 paired-seed 32 局，按 seed 计算 ΔHP/胜率和区间；若没有方向性与可复现改善则停止。只有通过 mirror 后才值得分别对亚军和冠军进行独立外部对战，不能混合两位对手，也不能把 expert action coverage 当胜率。

## 关键风险与解释限制

- **Teacher-policy mismatch**：实际比赛专家动作是在专家自身策略与状态分布中产生；我们的模型部署在 M52 状态分布，状态覆盖、候选/菜单约束、资源轨迹可能不同。玩家相对特征降低 seat 差异但不能消除分布偏移。
- **行为不等于价值**：专家单操作可能是多操作计划的片段，也可能因协议/阶段而非最优；排除多操作会偏向孤立 BUILD/DOWNGRADE，且不会学习它们的组合收益。
- **高 HOLD/多操作比例**：条件召回只描述 eligible 子集；总体贡献必须乘以真实发生率，并与 C002 已有菜单覆盖联合解释。
- **专家差异和随机性**：亚军与冠军政策不同，冠军还存在已知 oracle 自洽问题；此数据只来自实际比赛 replay 行为，不用旧 oracle 查询输出补标签。模型必须按专家分层报告，不能把二者当同一个 teacher。
- **覆盖不是强度**：本轮只回答候选能否被找到/提议；C002 scorer 可能低估候选，分高也可能与真实终局反向。强度只能由之后独立的镜像 A/B 与分开的外部比赛验证。

## 预期实现锚点与产物

- 64 局来源、状态重放与解析入口：`code/test_match/c032_lightning_timing.py`、`code/test_match/branch_c002_vs_runnerup.py`；不能修改官方 `Ant-Game`。
- action map/特征：`code/my_ai/fireable_features.py`、`code/my_ai/az_intent/pos_geo.py`、现有 `code/my_ai/az_intent/train_pos_rng.py` / `posnet` wrapper 模式。
- 训练与分析建议新建 `code/test_match/collect_expert_single_actions.py`、`code/my_ai/az_intent/train_expert_proposals.py`、`code/test_match/eval_expert_proposals.py`；落盘至 `training_history/expert_single_actions_20261210/`，保存逐局清单、特征/标签 NPZ、fold manifest、训练日志和 locked-test 报表。
- 原始 64 局胜负/动作库存和当前 replay 验证结果与正式数据集 hash 应写入本实验结果文档；本计划不宣称重跑日志或开始采集。
