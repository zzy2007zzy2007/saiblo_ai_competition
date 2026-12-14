# Hybrid PPO 真实训练轨迹的 L2 合法机会回放计划

日期：2026-12-03

## 目标与边界

从最近五段 hybrid PPO 训练中各重采一轮原始 rollout，统计每个 PPO 决策前是否至少存在一个 `target_type >= 10` 的合法升级，并按当前母塔类型拆分。每个决策只计一次；另外记录合法候选操作数和实际执行的 L2 升级数。该任务只运行 `--collect-only`，不做 PPO update，不修改生产代码。

## 原训练日志的全段统计

原始 `train.jsonl` 记录了逐决策金币直方图与实际升级的 `upg_trans_hist`。金币达到 200 是升 L2 的必要条件，所以这一列是合法机会数的上界。全段日志缺少金币、现有塔型与升级可用性在同一次决策上的交叉记录。

| 配方 | 零基 iter | 决策 | 金币 ≥200 | 实际升 L2 |
|---|---:|---:|---:|---:|
| catalog λ=.95 / mb128 | 0–49 | 1,213,028 | 16,317 | 0 |
| catalog λ=1 / mb128 | 0–49 | 1,150,406 | 1,857 | 0 |
| catalog λ=1 / mb2048 | 0–49 | 1,114,328 | 2,731 | 0 |
| s1hp λ=1 / mb2048 | 50–59 | 309,134 | 2,005 | 0 |
| s1hp λ=1 / mb1024 | 60–99 | 1,251,090 | 1,107 | 0 |

两段 s1hp 的源日志都含 iter60，复用了同一 checkpoint 与种子，决策数、动作分布、金币直方图和升级流水相同。上表在 mb1024 段计入这一轮。

## 样本

固定使用原 run 的 seed `20261202` 和 `--collect-iter-index` 对应零基 iter，恢复该轮采样时的 checkpoint。catalog λ=.95 特意采 iter 25：原日志该轮有 648 个金币 ≥200 的决策，iter45 只有43个；这是高金币定向样本，不能外推到全段。另两种 catalog 配方采 iter 45；s1hp/mb2048 采 iter 55；s1hp/mb1024 采 iter 95。每样本 32 局、沿用原位置来源和训练参数，逐批串行执行、每批 6 workers。

| 配方 | 采样 iter | checkpoint | 原位置来源 |
|---|---:|---|---|
| catalog λ=.95 / mb128 | 25 | `training_history/ppo_hybrid_b3_catalog_32g50i_20261202/iter0025.pt` | catalog |
| catalog λ=1 / mb128 | 45 | `training_history/ppo_hybrid_b3_catalog_lam1_32g50i_20261202/iter0045.pt` | catalog |
| catalog λ=1 / mb2048 | 45 | `training_history/ppo_hybrid_b3_catalog_mb2048_32g50i_20261202/iter0045.pt` | catalog |
| s1hp λ=1 / mb2048 | 55 | `training_history/ppo_hybrid_b3_s1hp_resume_mb2048_32g_total100_20261202/iter0055.pt` | s1hp |
| s1hp λ=1 / mb1024 | 95 | `training_history/ppo_hybrid_b3_s1hp_resume_mb1024_32g_total100_20261202/iter0095.pt` | s1hp |

## 方法与验收

用训练器已支持的 `--collect-only --collect-iter-index I --iters-mode total --iters I+1 --resume checkpoint --save-replays` 重采并写 RPLS。按训练器的迭代 seed 派生规则，这会复现原训练该零基 iter 的 32 个 game seeds。回放每个 C++ 状态，在对应 PPO 行动前枚举我方 `level==1` 塔及 `TOWER_UPGRADE_TREE` 中值 `>=10` 的子类型，通过 `GameStateFacade.can_apply_operation` 判定合法；Producer 的 41/42/43 目标单独记账，避免动作类 13 的双重映射混淆。

先对照原 `train.jsonl` 的 decisions、`class_hist`、金币直方图和 `upg_trans_hist`。若关键汇总不一致，该批只标记为近似重采，不称作历史轨迹精确复现。有效批次报告：决策点数、至少一个合法 L2 的决策数、候选操作数、父塔/目标类型分布、实际 L2 执行数、按局分布和回放一致性。

## 结果

五批重采的 `decisions`、`class_hist`、`coins_hist`、`upg_trans_hist`、`upg_l1`、`upg_l2` 和 `upg_producer_root` 都与原 `train.jsonl` 一致。每批 32 局经 C++ 引擎重放均到达终局。按操作重建的决策数、金币直方图、动作类直方图、升级流水和 L2 数也与训练日志相符。

| 配方 / iter | 决策数 | 金币≥200 | 有任一 L1 | 金币≥200 且有 L1 | 有合法 L2 的决策 | 合法候选操作数 | 实际 L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| catalog λ=.95 / mb128 / 25 | 27,874 | 648 | 1,054 | 0 | 0 | 0 | 0 |
| catalog λ=1 / mb128 / 45 | 26,750 | 38 | 1,510 | 0 | 0 | 0 | 0 |
| catalog λ=1 / mb2048 / 45 | 27,284 | 108 | 561 | 0 | 0 | 0 | 0 |
| s1hp λ=1 / mb2048 / 55 | 31,002 | 105 | 1,403 | 0 | 0 | 0 | 0 |
| s1hp λ=1 / mb1024 / 95 | 30,960 | 49 | 1,013 | 0 | 0 | 0 | 0 |
| **合计** | **143,870** | **948** | **5,541** | **0** | **0** | **0** | **0** |

这些样本里金币达到 200 的决策均没有己方 L1 母塔，因此所有母塔族（HEAVY、QUICK、MORTAR、PRODUCER）都没有合法 L2 候选，不能从样本估计各母塔族的升级倾向。catalog λ=.95 样本特意选取高金币 iter25（该轮 648 个金币≥200，iter45 为 43），只用于增加机会观察量，不代表该配方的典型轮次。上表五个点位也不替代前面的全训练段金币上界统计。

各批原始收集和回放文件见 `docs/experiment_log.md` 中对应条目及其 `training_history/hybrid_l2_replay_*` 目录。
