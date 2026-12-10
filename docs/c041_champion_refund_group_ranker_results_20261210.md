# C041: 冠军退款升级组内排序离线结果

## 结果

按预先固定的四折 seed 分组评估，94 个 C040 精确正例均成功重放，且冠军实际的「拆除 BASIC + 将另一 BASIC 升为 QUICK」操作组均出现在 C034 原生候选集合中。共有 16 个基础 seed（15–30）；每个 seed 的两个座位在同一折。89 个局面有至少两个候选，5 个只有一个候选；候选数分布为 56 个有 2 组、4 个有 4 组、29 个有 6 组。

| 排序方法 | 精确操作组 Top-1 | 目标塔 Top-1 | 精确组 Recall@2 |
| --- | ---: | ---: | ---: |
| 退款最少（生成器顺序破平） | 32.6% (29/89) | 37.1% | 74.2% |
| C040 Quiet H16 | 52.8% (47/89) | 62.9% | 82.0% |
| 线性组 softmax | 57.3% (51/89) | 64.0% | 79.8% |
| 线性组 softmax + Quiet | 58.4% (52/89) | 65.2% | 82.0% |

线性+Quiet 相对 Quiet 的精确组 Top-1 点差为 +5.6 个百分点（5 个根）。按 seed 聚类、对每个 seed 的根平均后进行 20,000 次 bootstrap，95% 区间为 −2.9 至 +20.8 个百分点。线性臂对应点差 +4.5pp，区间 −3.7 至 +20.0pp。区间宽，不能据此确认学习器胜过 Quiet。预案门槛是至少 +10pp，当前点估计也未达到。

结果说明学习排序有小幅的留出改进信号，但 89 个有选择的专家根、16 个 seed 不足以支撑部署结论。线性+Quiet 只有 52/89 精确命中，且该离线任务是模仿冠军在其自身决策状态下选哪组操作；它没有检验这些组在我方状态下的价值，也没有检验后续对局强度。不要将此结果解释成胜率增益。

## 固定方法与复现

- 计划：[plan_c041_champion_refund_group_ranker_20261210.md](plan_c041_champion_refund_group_ranker_20261210.md)。输入标签为 `training_history/c040_expert_refund_frequency_20261210.json` 中 `c040_exact_pair=true` 的 94 行；源局面从 `c032_lightning_timing._games()` 映射，使用 `branch_c002_vs_runnerup.replay_decisions` 重建 C++ 状态，由 `collect_c034_refund_quick.refund_groups` 重新枚举候选。
- Quiet 对照使用 C002 G99 critic `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`，N64/H16 的 `searcher.idle_rollout_values`，对同一候选组评分。
- 两个学习臂是固定的线性组内 softmax（L2=0.05，Adam 500 步，学习率 0.03）。特征标准化仅用每折训练 seed；输入为拆除塔/目标塔相对坐标、距离、血量比例、退款、到己方基地距离、两塔半径 4 内敌蚂蚁数量和血量。第二臂另加 Quiet 分数。未输入 seed、时间、对局结果等元数据。参数未按留出折调优。
- 脚本：[analyze_c041_champion_refund_group_ranker.py](../code/test_match/analyze_c041_champion_refund_group_ranker.py)。执行：`D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/analyze_c041_champion_refund_group_ranker.py`。正式运行经 `code/run_logged.sh c041_champion_refund_group_ranker_20261210 ...` 记录，用时 22 秒，单线程；原始逐根数据与完整排名存于忽略目录 `training_history/c041_champion_refund_group_ranker_20261210/`。
- 同一基础 seed 的 P0/P1 同折；排序 seed 为 15–30，折号为排序索引模 4。区间先按 seed 聚合命中率差，再重采样 16 个 seed，因而是 seed 等权区间；点估计按 89 个根等权。该选择及样本量限制应随数字一并解读。

下一步如要继续，优先补充更多独立 seed，并在我方状态做候选组的共同随机数价值排序；不要将这个专家模仿头直接接入生产动作选择。
