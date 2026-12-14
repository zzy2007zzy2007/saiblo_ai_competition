# E3 动态 critic K8 β5 位置器：PPO 12 iter 试训（2026-11-30）

## 目标与起点

从 `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt` 独立续训 **12 个新 iter**，观察使用动态全合法位置搜索采集时，E3 动作类网与 critic 的更新是否稳定，以及游戏长度、回报和动作构成是否持续变化。历史 M52 criticleaf 固定位置方案在刚完成的 16 局镜像中以 11:5 胜动态 β5；本训练是探索能否通过 on-policy 更新适应新位置器，不能把训练指标上升直接当成实战棋力提升。

本次不接续 1 iter 吞吐冒烟 checkpoint，重新从同一 E3 iter50 起点开始，输出到独立目录，便于复现与对照。此前用户要求撤掉 Q 网辅助奖励；1 iter 冒烟曾用 `--aux-lambda 0.1`，本次明确改为 **`--aux-lambda 0`**。除此以外训练超参数及位置搜索配置沿用冒烟。

## 固定配置

- PPO：`small` 骨干、`head-mlp 64`、`critic vsep`、`gamma .99`、`gae-lam 1.0`、64 局/iter、8 workers、512 回合上限、minibatch 4096、seed 31、CUDA 更新、每 iter 存 checkpoint。`--iters 12 --iters-mode relative`。重启时先核对 checkpoint 的 `iters_done` 和日志，避免重复采集或跳 iter。
- 位置：`adaptive_flat`，PPO 先抽合法动作类，只对该类**全部合法操作**选位置；E3 iter50 critic 叶按 `hp_diff(leaf)+γ^Δ·V(leaf)` 评价，静默首访并入均值。`B=16m`、cap1024、每格 2 次随机保底、β5、叶值批量 K8、视界 16。稀疏随机回合 1/4/8、双方均可随机出招、`AZAI_FLAT_ACT_PROB=1` 且常数概率、full 前缀缓存 cap100000、优化 clone 引擎。
- 输出 `training_history/ppo_e3_adaptive_critic_k8_beta5_noq_12iter_20261130`。通过 `code/run_logged.sh` 启动并保留原始输出、Git 状态和命令；结束后补 `docs/experiment_log.md` 的 result。

## 运行检查

开跑前核对外接供电、磁盘、目标 checkpoint 存在、当前无其他多进程训练/对局。预计约 59 分钟/iter，12 iter 约 12 小时；随策略变化可能偏离。运行中逐 iter 查 64/64 局、非法动作 0、rollout 与更新墙钟、决策数、KL/clip/ratio、critic explained variance、游戏长度与动作类分布、checkpoint 实际写出。如果发生异常，先保留完整日志与最后一个完整 checkpoint，再按明确原因修复或从该 checkpoint 续跑剩余 iter，不静默更换算法参数。

完成后报告总时长、各 iter 核心指标趋势、最终 checkpoint，以及训练前后与历史数据可比的局长变化；若要声称棋力提升，另做正式换边对局，不以训练曲线单独判断。
