# s1hp 叶值：E3 critic 对 HP，64 局镜像评测

2026-12-01，计划见 [plan_s1hp_critic_match_20261201.md](plan_s1hp_critic_match_20261201.md)。A 为 E3 critic 叶值（挑战臂），B 为原 HP 叶值（对照臂）。32 个 seed，各交换座位一次，共 64 局；8 并发，全部 `verdict=engine`。

## 配置

- 双方动作类均由 `checkpoints/ppo_e3_s1hp_mlp_iter0150.pt` top1 选择。
- 双方位置均为 s1hp，H=32，建塔全部合法候选，闪电按原逻辑预筛 top24，平局随机规则相同。
- A 的叶值为 `hp_diff(leaf) + gamma^Δ V_E3(leaf)`，用 `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`；B 为 `hp_diff(leaf)`。只影响 s1hp 处理的建塔、闪电位置选择。其他动作类的位置逻辑相同。
- 运行命令、Git 版本和完整输出见 [experiment_log.md](experiment_log.md) 中 `s1hp_critic_vs_hp_64_20261201` 一节；[逐局日志](../training_history/s1hp_critic_vs_hp_64_20261201/_progress.json) 及同目录的 `seed*_p*.log` 可复核。

## 结果

| 指标 | A：critic 叶值 | B：HP 叶值 |
| --- | ---: | ---: |
| 胜局 | 42/64（65.6%） | 22/64（34.4%） |
| A 在 p0 座位 | 18/32 | 14/32 |
| A 在 p1 座位 | 24/32 | 8/32 |
| 平均终局血量差 A−B | +4.89 | −4.89 |

按 seed 配对：A 双胜 14 组，双方各胜一局 14 组，A 双负 4 组。A 在 p0 时平均血量差 +1.69，在 p1 时 +8.09。平均局长 504.3 回合；49 局走满 512 回合。64 局非法动作合计为 0，均为有效引擎判定。

这个结果支持在本配置下用 E3 critic 替代 HP 作为 s1hp 叶值。座位拆分差异较大，且多数局走满回合上限；若要确定稳定收益，宜追加不同 seed 的配对局，或与实际搜索配置对战。本实验不能单独说明对外部 AI 的提升。
