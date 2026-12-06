# 计划：位置 Q 蒸馏加入教师最高格辅助损失（2026-12-06）

## 目的

在历史 rollout-Q 位置蒸馏方案上，只增加一个辅助目标：提高网络对搜索教师最高 Q 合法位置的概率质量；重点比较扩充集闪电类留出数据的 tie-aware Recall@24。

## 方法

- 复用 `train_adaptive_position_distill.py` 的数据解析、网络、训练/验证切分、类平衡抽样、初始化、优化器及 12 epoch 训练规则。
- 仅 Q 臂启用辅助损失，固定权重 0.25：对 float32 Q 完全相等的所有最高 Q 合法格求网络概率总质量，辅助项为其负对数。权重在跑数前固定，不扫参。
- 原 Q 软标签 CE 及默认训练行为保持不变；增加 tie-aware Recall@K 指标。对比基线与辅助臂均用同一 seed、iter 1–8 训练、iter 9–11 验证。以历史规则按 balanced validation CE 选 checkpoint，同时报告 epoch 12 的固定结果。
- 主要比较指标为闪电留出集 Recall@24（网络 top-24 合法格与教师最高 Q 同分集合相交即命中）；同时记录 CE、@8、@24、regret 和每 epoch 指标。

## 产物与资源

- 代码变更限于 `code/my_ai/az_intent/train_adaptive_position_distill.py`；实验报告写入 `docs/`，原始模型和日志写入 `training_history/`。
- 使用 `code/run_logged.sh` 记录正式训练；torch CPU 线程保持 2，不启动并行训练进程。
- 不改 `Ant-Game/`，不改默认的 Q/N 训练结果或现役配置。

## 判读限制

只做一次固定权重比较；同局样本相关，验证数据负责历史一致的 checkpoint 选择，不能视为独立泛化证明。留出集指标是对搜索教师的离线拟合，不代表真实棋力。
