# Q 位置蒸馏的教师 top-1 辅助损失（2026-12-06）

## 方案

在历史 Q 软标签交叉熵上增加固定权重 0.25 的辅助项：对每条训练样本，取精确 float32 Q 值并列最高的所有合法位置组成正集，最小化网络分配给该集合的总概率质量的负对数。损失为 `Q_CE + 0.25 × -log(sum(policy(top-Q positions)))`。没有搜索权重。

训练数据、网络、随机初始化种子 20261130、类平衡抽样、优化器与历史配方一致：iter 1–8 训练（120,562 条），iter 9–11 验证（50,517 条，其中闪电 4,634 条），12 epochs。控制臂用同一 seed 新鲜重训，原始历史 Q checkpoint 也作背景参照。checkpoint 选择按原规则最小化 balanced validation CE；Recall@24 不参与选 epoch。固定 epoch 6 另列训练侧诊断指标。

## 结果

正式留出评估器按搜索 Q 精确并列最高的任一合法位置计算命中。表中 top-24 Q recall 是主要指标，top-24 Q3 recall 是搜索前三任一位置命中。

| 闪电，n=4,634 | 选中 epoch | 验证 balanced CE | Q Recall@24 | Q3 Recall@24 | @24 平均 Q 遗憾 |
|---|---:|---:|---:|---:|---:|
| 同 seed 控制 Q 臂 | 6 | 4.0371 | 52.81% | 78.94% | 0.253 HP |
| top-1 辅助，权重 0.25 | 5 | 4.0407 | 52.68% | 78.18% | 0.263 HP |
| 历史扩充 Q 基线 | 6 | — | 52.96% | 78.79% | — |

同一 4,634 条决策逐项配对：控制臂命中 2,447 条，辅助臂命中 2,441 条；267 条由控制转成辅助命中，273 条反向。差值（辅助−控制）为 −0.13 个百分点；按 192 局分层 bootstrap 的 95% 区间为 [−1.11, +0.85] 个百分点。样本计数和区间见 `training_history/top1_position_distill_20261206/paired_lightning_recall24.json`。

固定 epoch 6 训练侧摘要的 Recall@24 为控制 52.81%、辅助 53.39%（+0.58pp）；但辅助臂按 balanced validation CE 选出的 epoch 5 在正式评估上为 52.68%，不高于控制臂。这个差异说明结果对 epoch 有波动，不能把固定 epoch 的正向差读成稳健提升。

## 结论与限制

权重 0.25 的 top-1 辅助损失没有改善按历史规则选出的 checkpoint 的闪电 Recall@24。逐局配对区间同时覆盖小幅负向和正向效果；本轮不支持宣称提升。指标反映对搜索教师的离线预筛召回，不代表真实对局棋力。只测了一个辅助权重和一个时间留出集。

## 复现产物

- 训练实现与参数：`code/my_ai/az_intent/train_adaptive_position_distill.py`、`docs/plan_top1_position_distill_20261206.md`
- 控制模型：`training_history/top1_position_distill_20261206/control_repro/position_q.pt`
- 辅助模型：`training_history/top1_position_distill_20261206/aux025/position_q.pt`
- 正式逐决策评估：`training_history/top1_position_distill_20261206/eval.json`
- 原始逐 epoch 输出：`training_history/runs/20261206_110658_top1distill_q_control_repro/output.log`、`training_history/runs/20261206_110341_top1distill_q_top1_aux025/output.log`
- 正式评估输出：`training_history/runs/20261206_110958_top1distill_q_top1_aux025_official_eval/output.log`

早期错误 seed 20261201 的控制尝试在发现 seed 不匹配后停止，不用于比较；一个 WindowsApps/WSL Bash 调用只运行到 Python 路径解析失败。训练使用 GPU，每个训练进程设置 2 个 torch CPU 线程，正式 Q 臂训练依次运行。
