# E3/M48 动作类 PPO 续训：γ=0.99 + vsep + s1hp 随机平局

日期：2026-11-28。状态：待执行。

## 目标

从 `checkpoints/ppo_e3_s1hp_mlp_iter0150.pt` 续训动作类策略 50 iter，每 iter 64 局，位置仍由 s1hp 决定。验证较长回报视界和独立 critic 是否改善动作类策略。s1hp 的**精确同分**位置改为按固定种子随机选择，避免按 x 排序造成固定偏向。

## 配方与控制

- 策略：`arch=small`、`head-mlp=64`，从 E3 继续更新完整策略；`critic=vsep` 新建独立 value CNN，不共享策略参数。
- `gamma=0.99`、`gae-lam=1.0`。E5a 从 E3 接 `vsep` 用过 λ=1.0；M14 的 λ=0.95 臂后来取消，因为 γλ=0.9405，有效视界仅约 17 决策。λ=1 时 critic 只作状态基线，待 critic 学稳后再考虑另做 λ 消融。
- 保持 E3 的 `aux-lambda=0.1`；不启用后续的探索、目标偏置或 L2 辅助奖励。原 checkpoint 无 `explore_state`，显式允许缺失；这些新机制的系数保持默认 0。
- `AZAI_S1HP_TIEBREAK=random`、`AZAI_S1HP_TIEBREAK_SEED=53`。动作类的采样方式按 PPO 原逻辑；位置平局随机只作用于 s1hp 分数精确相等的候选。训练种子 31。
- 64 局/iter、8 workers、GPU、`minibatch=4096`、`max-rounds=512`、每 10 iter 存档。`--iters-mode relative` 表示从 E3 再增加 50 iter，新 run 中的 checkpoint 编号是 10～50。
- `AZAI_PPO_V3_POS_MAX_MS=1500`，沿用 E5a 对 s1hp 的耗时容限。

## 执行与监测

通过 `code/run_logged.sh` 启动，输出到 `training_history/ppo_e3_vsep_g99_tierandom_50x64_20261128/`。逐 iter 检查非法动作、update 前 logp 对齐、KL/clip、entropy、HOLD/各类占比、critic 的 explained variance，以及训练速度和内存。异常时停止、诊断并从最近 checkpoint 续训；不与其他多进程评测重叠。

训练完成后记录最终 checkpoint、训练曲线与对 E3 的镜像对照。镜像 A 为新策略，B 为 E3；双方动作类采用同一种采样方式，双方位置均使用相同的 s1hp 随机平局规则。胜率和 Δhp 是强度主判据，局长只作辅助指标。

## 解释边界

这次同时改变 γ、critic、每 iter 局数与 s1hp 平局规则，不能从单次结果归因到任一因素；结果若值得追踪，再做单变量消融。
