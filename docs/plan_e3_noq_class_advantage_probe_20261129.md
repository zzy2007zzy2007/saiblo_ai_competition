# E3 无 Q 奖励续训：按动作类检查原始优势（2026-11-29）

## 问题与口径

`train.jsonl` 只保留每类次数和整批优势统计，不能从现有日志直接还原每类的优势符号。要回答升级、EMP 等少见动作的 `A_t=G_t−V(s_t)` 正负比例，重采固定种子的训练批次，按实际执行的 `macro_id` 分组；只统计实际执行，不把“合法但未选中”算进去。

当前配方为 `critic=vsep, gamma=0.99, gae_lam=1, aux_lambda=0`。用当前批次采集前的 checkpoint 计算 `V(s_t)`，按 `(game_id, seat)` 分轨迹倒序求 `G_t`，报告归一化**前**的 `A_t`。按类输出样本量、均值、中位数、正/负/零占比；小样本只作描述，不推断类本身好坏。

## 执行

等待原 50 iter 训练退出，避免并行多进程。用 `iter0030.pt` 和 `iter0040.pt` 各自 `--iters-mode total --iters 31/41 --collect-only --save-buffer`，维持原环境变量、seed=31、64 局、8 worker、s1hp 随机平局、max-rounds=512、无 Q 奖励。两次分别对应原训练的第 31、41 个采集批次。用 `code/run_logged.sh` 记录。

先核对重采结果与原 `train.jsonl` 对应行的决策数、每类直方图及环境奖励汇总。全部吻合才将其称为原批次的复现；不吻合则仅称为同 checkpoint 的新采样，不冒充原始批次。用 `code/test_match/report_ppo_class_advantage.py` 离线计算并写出 JSON/Markdown，原始 buffer 暂留以供复核。

首次执行发现本次续训的中间 checkpoint 没有 `explore_state`；训练本身的探索 β 和 goal bias 都是 0，因此不影响配方，但 `--iters-mode total` 无法从该字段恢复迭代索引，直接重采会用错游戏种子。增加只在 `--collect-only` 且恢复对应 checkpoint 时可用的 `--collect-iter-index`，显式指定 `it=30/40`，并校验 checkpoint 的 `iter` 字段匹配。仍需给 `--resume-allow-missing-explore-state 1`；实际复现以决策数、类直方图和奖励汇总三项对照为准。
