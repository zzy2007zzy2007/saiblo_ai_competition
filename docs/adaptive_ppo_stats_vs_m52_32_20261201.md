# C007 自适应 MLP 对 C002/M52 固定搜索：32 局镜像测试

## 结论

在固定同一批 16 个 seed、交换座位共 32 局的镜像里，C007（PPO stats42-MLP 决定 rollout
动作类，位置由 adaptive-flat 动态分配）与 C002/M52（E3 top-1，s1hp 候选 + 固定 64 次 flat，
critic 叶）基本打平。

- 31 个有效局：**15 胜 16 负，胜率 48.4%**。
- 另有 1 局 `seed8206015_p1` 在重试后仍以 `no_result` 结束，未计入胜负。
- 有效局平均 `Δhp(C007 - M52) = -0.29 HP`，范围 -32 到 +32 HP。
- 座位差异明显：C007 执 P0 为 6 胜 10 负；执 P1 的有效局为 9 胜 6 负。

这不是一个能区分两套配置强弱的样本量；它说明 C007 没有明显输给现役 M52，值得继续拿外部
亚军做真实标尺。该测试也不能把 MLP 类策略、动态预算和前缀树缓存拆成独立贡献。

## 配置

- A/C007：动作类 `checkpoints/ppo_e3_s1hp_mlp_iter0150.pt`，top-1；位置源
  `adaptive_flat`；双方在 1/4/8 回合以手工随机建塔/拆塔出招；rollout 动作类由 MLP 在合法类中
  抽样；`B_per_cand=16`、cap 1024、`β=5`、batch 8、完整前缀树。
- B/C002：动作类 E3 top-1；s1hp 最多 8 格位置候选；固定 64 次 flat rollout；叶值使用 E3
  γ=.99 iter50 critic，按 `hp_diff(leaf) + γ^ΔV(leaf)`。
- seed：`8206000..8206015`，每个 seed 交换座位。

完整环境变量见运行目录的 `cmd.txt`。实验结果位于：

- `training_history/runs/20261201_203233_adaptive_ppo_stats_vs_m52_32_20261201/output.log`
- `training_history/adaptive_ppo_stats_vs_m52_32_20261201/`
- 逐局 A 臂日志：`match_results/ai*_ppo_v3_ai_seed8206*_mlpm52_p*.stderr.log`

## 排名稳定诊断

本批同时启用了自适应 rollout 的排名 trace。建塔类 top-1 最后变化时刻中位 438、p90 522
（预算中位 528）；闪电类中位 686、p90 998（预算 1024）。建塔有 40.3%、闪电有 22.1% 的
决定在预算最后 10% 中 top-1 仍变化。详见
[`adaptive_q_rank_stability_20261201.md`](adaptive_q_rank_stability_20261201.md)。
