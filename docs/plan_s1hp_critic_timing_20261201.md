# s1hp 的 HP / critic 叶值测速计划（2026-12-01）

取 PPO E3 真实对局中的建塔与闪电决策点，固定每个决策的合法候选、闪电原有 top-24 预筛和 H=32 静默推进。HP 臂按现有 s1hp 读取叶子基地血量；critic 臂在相同叶子局面批量计算 `hp_diff(leaf)+gamma^32 V(leaf)`，checkpoint 用 E3 vsep critic iter50。两臂都做同样的 HOLD 基线与候选模拟；叶值差只影响评分，不影响本次采样状态。

先预热引擎与网络，再交错测多次，分别记录叶子数量、clone/advance 阶段耗时、叶子读取或推理耗时、完整决策耗时。报告建塔/闪电分开统计及倍数，说明批量推理的口径。实验通过 `run_logged.sh` 留存原始 JSON 和输出日志。
