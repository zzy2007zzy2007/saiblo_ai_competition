# 自适应 flat：全 16 回合低概率随机对手 A/B

2026-12-01，计划见 [plan_adaptive_all_rounds_prob_ab_20261201.md](plan_adaptive_all_rounds_prob_ab_20261201.md)。A（挑战）允许对手在 16 个模拟回合以 `p=3/16` 尝试随机动作；B（对照）仅在第 1、4、8 回合以 `p=1` 尝试。两者每条随机轨迹的触发门期望均为 3，实际非空动作会受局面影响。共同配置为相同 E3 iter150 top-1 动作类、E3 iter50 critic 叶、全合法位置、β5、K8、B=16m/cap1024、H16、full prefix cap100000；无位置先验。32 个 seed 换边，共 64 局、8 并发。

小样本冒烟在相同的建塔、拆塔、闪电局面上确认配置生效且搜索返回合法位置。K8 三个局面的非空随机动作数/随机轨迹：A 为 2.46–3.00，B 为 2.38–2.53。原始结果：`training_history/adaptive_allround_p01875_smoke_20261201.json` 与 `training_history/adaptive_sparse148_p1_smoke_20261201.json`。

| 指标 | A：全回合 p=3/16 | B：1/4/8 回合 p=1 |
| --- | ---: | ---: |
| 胜局 | **30/64（46.9%）** | 34/64（53.1%） |
| A 在 P0 / P1 | 11/32、19/32 | 21/32、13/32 |
| 平均终局血量差 A−B | −0.53 | +0.53 |

32 个配对 seed 中，A 双胜 7、双方各胜一局 16、A 双负 9。平均局长 494.7 回合，其中 41 局走满 512 回合。64 局均为 `verdict=engine`，非法动作与影子局面 mismatch 均为 0。整批墙钟 4294 秒。完整命令、版本和输出在 [experiment_log.md](experiment_log.md) 对应条目；[进度元数据](../training_history/adaptive_allround_p01875_vs_sparse148_64_20261201/_progress.json) 和同目录的逐局日志可复核。

本批没有显示 A 的棋力提升；30:34 和很小的血量差不足以断言 A 略弱。两臂触发门期望相同，不代表实际动作类型、出招时机或缓存形状相同。本实验只比较这两种完整的 rollout 随机时序。
