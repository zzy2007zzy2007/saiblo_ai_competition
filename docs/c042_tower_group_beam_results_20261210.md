# C042 有序塔操作组：锁定集原生 beam 评估

## 评估范围

冻结模型为 [C042 正式训练](../training_history/c042_tower_group_training_20261210/formal/proposal.pt) 选出的 epoch 8。只在正式采集清单的 locked-test 正例组上做原生回放，共 764 个组根：冠军 481、亚军 283。评估时逐根重放 C++ 状态，并断言按原特征提取器重编码的 board/stats 与 NPZ 的 float16 数据逐值相等；专家实际组也逐步通过 `can_apply_cold` 且整组 `apply_operation_list` 接受。

模型自由组 beam 先取组操作顺序头得分最高的 4 个多步顺序类，再对每个顺序用宽度 4 的位置 beam；位置概率在该有序前缀当前合法的位置集合上归一化，并与顺序 log-probability 相加。对整个生成集合按联合分数排序，报完整组精确 Top-1/Top-4。它是正例根上的条件候选质量指标，不代表对所有决策都开放该组动作。另单独报未条件化的顺序 argmax 是否触发组类；全锁定集的触发 precision/recall 取正式 trainer 的独立锁定评估。

位置对照也固定专家真实顺序，分两种：模型在同一序列下做宽度 4 的有序位置 beam；S1HP H32 逐步贪心地选择落点，每一步先把已选前缀应用到 clone，再对当前序列步的所有合法位置用项目的 `score_cells_s1hp`（HP leaf、`topk=0`）打分。后者是 oracle-order 诊断，不能直接作为自由动作策略。附加廉价对照是在同样的真实顺序下，每步取 `prefix_candidates` 的第一个合法位置。

## 结果

| 指标 | 冠军 n=481 | 亚军 n=283 | 合计 n=764 |
| --- | ---: | ---: | ---: |
| 未条件化顺序 argmax 为多步组类 | 65 (13.5%) | 5 (1.8%) | 70 (9.2%) |
| 未条件化顺序 argmax 与专家顺序相同 | 13 (2.7%) | 4 (1.4%) | 17 (2.2%) |
| 未条件化 gate 后完整组精确 | 3 (0.6%) | 0 | 3 (0.4%) |
| 真实顺序在全部标签头 Top-4 | 167 (34.7%) | 235 (83.0%) | 402 (52.6%) |
| 真实顺序在多步组类 Top-4 | 363 (75.5%) | 275 (97.2%) | 638 (83.5%) |
| 自由组 beam 完整组 Top-1 | 39 (8.1%) | 6 (2.1%) | 45 (5.9%) |
| 自由组 beam 完整组 Top-4 | 108 (22.5%) | 37 (13.1%) | 145 (19.0%) |
| 固定专家顺序 + 模型位置 beam Top-1 | 94 (19.5%) | 12 (4.2%) | 106 (13.9%) |
| 固定专家顺序 + 模型位置 beam Top-4 | 226 (47.0%) | 52 (18.4%) | 278 (36.4%) |
| 固定专家顺序 + S1HP H32 贪心位置，完整组精确 | 73 (15.2%) | 13 (4.6%) | 86 (11.3%) |
| 固定专家顺序 + 首个合法位置，完整组精确 | 65 (13.5%) | 6 (2.1%) | 71 (9.3%) |

自由组 beam 生成 9,357 个组，全部通过逐步 `can_apply_cold` 及原生整组提交（9,357/9,357）。固定真实顺序的模型位置 beam 生成 2,931 个，合法率同为 100%。按项目当前 S1HP H32 实现，共 1,660 个位置打分调用，平均 67 ms/步；总运行 136 秒。自由模型 beam 平均 11.4 ms/根，固定真实顺序模型 beam 平均 3.3 ms/根。

正式 locked-test 全决策上的顺序头 gate 读数也很低：冠军 precision 12.1%、recall 13.5%；亚军 precision 21.7%、recall 1.8%（见正式训练 `metrics.json`）。所以 83.5% 的「真实顺序落在多步类 Top-4」并不等同于可部署覆盖：它只是在多步类内部选出的 Top-4；把所有动作类放回排序时，真实顺序只有 52.6% 位于总 Top-4，而顺序 argmax 只在 9.2% 的正例根触发多步类。

在同一真实顺序条件下，学习的位置 beam Top-1/Top-4 总体高于 S1HP 贪心位置；但冠军与亚军差异大，亚军的自由 gate 尤其稀少。自由组 beam Top-1 只有 45/764，Top-4 为 145/764。当前结果支持继续拆开评估顺序 gate 和位置头，不支持把 C042 自由组候选直接接入实战策略或宣称强度提升。Top-4 位置结果也要注意它允许在每步保留多个前缀，而 S1HP 对照是逐步贪心。

## 复现

- 实现：[evaluate_c042_tower_group_beam.py](../code/test_match/evaluate_c042_tower_group_beam.py)。Smoke 使用 smoke checkpoint 与单局 smoke shard，已验证根特征完全一致、组重建正确、模型 beam 组合法。
- 正式数据：`training_history/c042_expert_tower_groups_20261210/formal/manifest.json`；只选 `locked_test` 且多步受支持的专家正例。
- 正式权重：`training_history/c042_tower_group_training_20261210/formal/proposal.pt`（epoch 8）。
- 正式结果：`training_history/c042_tower_group_training_20261210/formal/beam_locked_eval_v2.json`；run_logged 输出 `training_history/runs/20261210_144313_c042_tower_group_beam_locked_v2_20261210/output.log`。单 CPU 线程，136 秒。S1HP 源于 `my_ai.az_intent.light_s1hp.score_cells_s1hp`；顺序候选与前缀来自 `collect_expert_tower_groups.prefix_candidates`。

## 限制

这是专家组的模仿/候选覆盖诊断，不是收益或胜率测试。训练锁定划分按基础 seed 分组，但锁定集仅 8 个 seed 根簇，按上表的率不应视为精确强度差。S1HP baseline 知道专家真实操作顺序，并且每个位置使用 H32 HP 回放；它不是与自由组 beam 的等资源端到端策略对照。模型 beam 的自由排序只在预测的前 4 个组顺序类内生成位置组，另外报告全标签 gate 和顺序覆盖以揭示这个限制。
