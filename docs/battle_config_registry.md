# 对战配置登记表

从 2026-12-01 起维护。**一个编号对应一套行为固定的我方对战配置**；换 checkpoint、搜索预算、模拟动作策略或叶值口径就新增编号，不复用旧编号。表内只写辨识所需的差异，完整环境变量、版本、seed 和结果以所链实验日志/文档为准。`★` 标记关键基线或值得持续跟踪的候选。镜像 A/B 按 [AGENTS.md](../AGENTS.md) 约定：A 是挑战臂，B 是对照臂。

| 编号 / 名称 | 标记 | 动作类；位置与模拟；叶值 | 已有对战与详细记录 |
| --- | --- | --- | --- |
| **C001 · M48-E3-旧叶** | ★ 历史基线 | E3 iter150 top-1；s1hp 至多 8 格 + 固定 64 次 flat，H16，对手随机衰减；M48 旧值网 | seed 7–14 对亚军 8/16（M48）、对冠军 4/16（M49）；[历史对战](SEARCH_PIPELINE_README.md#15-当前最强外部配置2026-11-22m48打平亚军本体-816) |
| **C002 · M52-E3-critic-固定** | ★ 固定搜索 critic 参照 | 与 C001 同动作类和固定位置搜索；叶改 E3 γ=.99 iter50 critic，`hp_diff(leaf)+γ^ΔV(leaf)` | 对亚军 [seed 7–14 为 11/16](plan_e3_critic_leaf_vs_runnerup_20261128.md)，[seed 15–22 为 6/16](../training_history/runs/20261203_085834_c002_m52_runnerup_seed15_22_16g_jobs8_20261203/output.log)，合计 17/32；[对冠军 seed 15–30 为 8/32](../training_history/runs/20261203_095256_c002_m52_champion_seed15_30_32g_jobs8_20261203/output.log)；[协议脚本](../code/test_match/az_bridge_ai_m52_criticleaf.py) |
| **C003 · AF-对手148-β5K8** | ★ 动态基线 | E3 iter150 top-1；全合法位置，自适应 `min(16m,1024)`、β5/K8；模拟仅对手在 1/4/8 回合手工随机；E3 iter50 critic | 对 C002 为 5/16；[动态对照](plan_adaptive_critic_k8_vs_e3_criticleaf_20261130.md) |
| **C004 · AF-对手全回合-p3/16** | 变体 | C003 改模拟为 16 回合各以 3/16 概率触发对手手工随机 | 对 C003 为 30/64；[记录](adaptive_all_rounds_prob_ab_20261201.md) |
| **C005 · AF-双方148-p0.5** | 变体 | C003 改双方 1/4/8 回合手工随机，触发门次数期望匹配，仅 P0 根首回合对手 p=1 | 对 C003 为 37/64；[记录](adaptive_both_sides_matched_ab_20261201.md) |
| **C006 · AF-双方148-手工p1** | 对照 | C003 改双方 1/4/8 回合均以 p=1 用手工随机建塔/拆塔 | 对 C007 为 17/64；[记录](adaptive_ppo_stats_both_vs_random_both_20261201.md) |
| **C007 · AF-双方148-PPOstats** | ★ 当前候选 | C006 改模拟动作类为蒸馏 PPO stats42-MLP，在合法类按分数抽样，位置均匀随机；其余搜索同 C003 | 对 C006 为 **47/64**；对 C002 为 **15 胜 16 负、1 无效（有效局 48.4%，Δhp −0.29）**；[内部对照记录](adaptive_ppo_stats_vs_m52_32_20261201.md)、[对 C006 记录](adaptive_ppo_stats_both_vs_random_both_20261201.md)。对 RU-CPP 32 局已启动 |
| **C008 · AF-对手148-PPOstats** | 中止试探 | C003 改仅对手的模拟动作类为蒸馏 PPO stats42-MLP，位置均匀随机 | 用户明确改为双方版本后停止，已完成局不混入 C007 统计；[计划修订](plan_adaptive_ppo_stats_rollout_20261201.md) |
| **C009 · C007-静默前16-原预算** | 挑战臂 | C007 全合法位置先各做一次 H16 静默 critic 评估；只给静默前 16 名分配随机 rollout，随机总预算仍按原候选数计算；其余同 C007 | [方案](plan_c007_quiet_top16_adaptive_20261202.md)；待与 C007 换边 64 局 |
| **C010 · H-B3-L095-M128** | ★ 训练配方基线 | hybrid B3 action-class argmax；catalog 位置与共享 step_decision；无搜索、无叶值；GAE λ=.95, minibatch 128 final iter50 | [配方与镜像评测](plan_ppo_hybrid_recipe_mirror_20261202.md)；C011 对 C010：A 32/64、Δhp 0；C012 对 C010：A 32/64、Δhp 0 |
| **C011 · H-B3-L100-M128** | 挑战臂 | 与 C010 同 hybrid B3/catalog/argmax；GAE λ=1.0, minibatch 128 final iter50 | [配方与镜像评测](plan_ppo_hybrid_recipe_mirror_20261202.md)；C011 对 C010：A 32/64、Δhp 0；C012 对 C011：A 32/64、Δhp 0 |
| **C012 · H-B3-L100-M2048** | 挑战臂 | 与 C011 同 hybrid B3/catalog/argmax；minibatch 2048 final iter50 | [配方与镜像评测](plan_ppo_hybrid_recipe_mirror_20261202.md)；C012 对 C010：A 32/64、Δhp 0；C012 对 C011：A 32/64、Δhp 0 |
| **C013 · H-B3-L100-M1024-S1HP-I100** | 挑战臂 | hybrid B3 argmax；BUILD/LIGHTNING s1hp H32，upgrade/downgrade catalog；GAE λ=1, minibatch 1024；continued final iter100 | [C013 vs C014 protocol](plan_ppo_hybrid_s1hp_resume_m1024_vs_m2048_20261202.md)；vs C014: 36W/28L, Δhp +1.81; P0 11/32, P1 25/32；[vs C015 E3](../training_history/runs/20261202_235711_ppo_hybrid_C013_s1hp_iter100_vs_C015_E3_s1hp_iter150_64g_20261202/output.log)：21W/43L, Δhp −6.91; P0 4/32, P1 17/32 |
| **C014 · H-B3-L100-M2048-S1HP-I50** | 对照臂 | C012 iter50 权重，评测位置由 catalog 改为 BUILD/LIGHTNING s1hp H32、upgrade/downgrade catalog；argmax | [C013 vs C014 protocol](plan_ppo_hybrid_s1hp_resume_m1024_vs_m2048_20261202.md)；vs C013: 28W/36L, Δhp −1.81 |
| **C015 · E3-S1HP-MLP-I150** | 对照臂 | E3 iter150 action-class top-1；BUILD/LIGHTNING s1hp H32，upgrade/downgrade catalog；no search/critic | [C013 vs C015 mirror](../training_history/runs/20261202_235711_ppo_hybrid_C013_s1hp_iter100_vs_C015_E3_s1hp_iter150_64g_20261202/output.log)；vs C013: 43W/21L, Δhp +6.91; B P0 15/32, P1 28/32 |
| **C016 · E3-Small-H16-CF20** | 挑战臂 | E3 small CNN top-1；BUILD/LIGHTNING s1hp H32、升降级 catalog；续训 20 iter，5% actor 损失由短分支反事实优势驱动 | 对 C017 28W–36L，ΔHP −0.80；[训练与对战](plan_ppo_counterfactual_small_ab_20261203.md) |
| **C017 · E3-Small-GAE20** | 对照臂 | 与 C016 使用相同起点和对战逻辑；续训 20 iter，actor 全用 GAE，含 5% 抽样行损失 | 对 C016 36W–28L，ΔHP +0.80；[训练与对战](plan_ppo_counterfactual_small_ab_20261203.md) |

外部对手在实验记录中用 `RU-CPP` 表示亚军 C++ 本体，具体可执行文件见 [C002 对亚军记录](plan_e3_critic_leaf_vs_runnerup_20261128.md)。若后续配置只在实验局部临时使用，也应在启动正式对战前登记；结果出来后更新相应行。训练 checkpoint 单独继续维护 [checkpoints.md](checkpoints.md)。
