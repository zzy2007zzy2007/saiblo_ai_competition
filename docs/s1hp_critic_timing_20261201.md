# s1hp HP 与 critic 叶值耗时（2026-12-01）

在 PPO E3 seed 7000003 的真实对局中取建塔和闪电各 3 个决策点（早、中、晚期），每点 HP/critic 交错测 3 次。固定 H=32、合法候选、闪电敌蚁预筛 top24，HOLD 与每个候选各静默推进一条相同的路径。HP 臂读我方基地血量；critic 臂批量读 `hp_diff(leaf)+gamma^Δ V(leaf)`，使用 `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`、CPU 单线程、批次 64。网络已在计时前预热。

| 决策 | 候选数 | HP 完整决策中位 | critic 完整决策中位 | 中位比值 | critic 叶评估中位 |
|---|---:|---:|---:|---:|---:|
| 建塔 | 32–33 | 103.3 ms | 120.2 ms | 1.164× | 16.2 ms |
| 闪电 | 24 | 71.7 ms | 83.6 ms | 1.167× | 12.1 ms |

9 次测量的均值：建塔 HP 117.9 ms、critic 138.9 ms（1.178×）；闪电 HP 72.7 ms、critic 84.8 ms（1.166×）。建塔有一次 critic 评估耗时 52.6 ms，平时约 16 ms，所以中位数更能代表这批局面的常态。模拟阶段耗时两臂接近，增加的约 12–16 ms 是特征编码及 critic 推理。若不做批量推理，耗时可能明显更高，本实验不外推到逐候选单次推理。

这是固定局面的微基准，测的是**改动 s1hp 叶值后的决策耗时**；没有测替换叶值后的选点质量、对局强度或整局总时间。critic 语义采用叶子节点 HP 差，而非根节点 HP 差。原始数据：`training_history/s1hp_hp_vs_critic_timing_20261201.json`；输出：`training_history/runs/20261201_142133_s1hp_hp_vs_critic_timing_20261201/output.log`。
