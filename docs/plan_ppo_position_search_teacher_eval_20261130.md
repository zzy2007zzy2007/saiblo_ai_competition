# 历史 PPO 位置网对搜索教师的同集离线评估（2026-11-30）

## 问题

用 `checkpoints/ppo_position_e3_iter0150.pt`（历史独立 PPO 位置网）在当前 adaptive critic/K8/β5 的留出 iter 4 侧车上测与 Q/N 蒸馏网相同的搜索教师指标。历史 PPO 网是 board-only、24×19×19，小 CNN 架构与 Q/N 网一致；三者都在侧车给出的同一类合法候选上排序。PPO 网未见过该批数据，但训练时类网/选位策略不同，存在分布差异；此实验只说明离线搜索 Q 对齐程度，不替代已做的对局评测。

## 方法

扩展现有 `code/test_match/eval_adaptive_position_recall.py`，加载 `ppo_independent_position/1` checkpoint，沿用相同 64 局/15,316 条建塔与超武样本（闪电 1,673 条）、合法位置 mask、Q 最优同分规则。报告建塔/闪电 Q @1/@8/@24、前 K 最高 Q 遗憾、随机 K 格对照；闪电另报“包含 Q 前 3 任一格”的 @8/@24，以及达到 90/95/99% 的最小 K。Q 前 3 恰取三个位置，同分按候选枚举顺序。三网使用同一段评估代码，不重新训练、不触碰正在采样的 PPO。输出独立 JSON，`run_logged.sh` 留原始日志，结果写入文档。
