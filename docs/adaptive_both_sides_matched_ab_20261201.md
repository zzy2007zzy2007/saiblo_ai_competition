# 自适应 flat：双方随机、触发次数期望匹配 A/B

2026-12-01，计划见 [plan_adaptive_both_sides_matched_ab_20261201.md](plan_adaptive_both_sides_matched_ab_20261201.md)。A（挑战）和 B（现役对照）都只在 rollout 的第 1、4、8 回合允许随机动作。B 只有对手以概率 1 尝试；A 双方各以概率 0.5 尝试。P0 根的第 1 模拟回合已由候选动作占据 P0 的出手门，所以 A 在该回合将 P1 概率设为 1：P0 根期望 `1+4×0.5=3`，P1 根期望 `6×0.5=3`，与 B 的 3 次一致。静默首访不含随机动作；此期望指 Bernoulli **触发门**，实际非空动作受局面制约。

新增可选参数 `AZAI_PPO_V3_ADAPTIVE_SPARSE_ROOT_OPP_PROB`，只在双方随机且 P0 根的第 1 模拟回合覆盖对手概率；不设置时旧行为不变。P0/P1 门次数测试、现有 adaptive 测试和真实建塔/拆塔/闪电局面冒烟通过。三局面 K8 冒烟中 A 的非空动作/随机轨迹约 2.08–2.58；B 在对应三局面为 2.38–2.53。原始 A 冒烟见 `training_history/adaptive_both_matched_smoke_20261201.json`，B 见 `training_history/adaptive_sparse148_p1_smoke_20261201.json`。

两臂共同使用 E3 iter150 top-1 动作类、E3 iter50 critic 叶、全合法位置、β5、K8、B=16m/cap1024、H16、full prefix cap100000，无位置先验。32 个新 seed 各换边一局，共 64 局，8 并发。

| 指标 | A：双方随机、期望匹配 | B：仅对手随机 |
| --- | ---: | ---: |
| 胜局 | **37/64（57.8%）** | 27/64（42.2%） |
| A 在 P0 / P1 | 14/32、23/32 | 18/32、9/32 |
| 平均终局血量差 A−B | +3.28 | −3.28 |

32 个配对 seed 中，A 双胜 11、双方各胜一局 15、A 双负 6。平均局长 493.5 回合，37 局走满 512 回合。64 局均为 `verdict=engine`，非法动作及影子局面 mismatch 均为 0；128 份 AI stderr 未见 traceback、FATAL、`error_hold>0` 或 `illegal_self>0`。整批墙钟 4485 秒。完整命令、版本和输出见 [experiment_log.md](experiment_log.md) 对应条目；[进度元数据](../training_history/adaptive_both_matched_vs_opp148_64_20261201/_progress.json) 和同目录逐局日志可复核。

A 的点估计较好，但 37/64 的 95% Wilson 区间约 45.6%–69.1%，不能据此确认稳定胜率超过 50%。三个真实局面的 K8 搜索冒烟累计墙钟 A 4.195 秒、B 3.467 秒（A 约慢 21%，样本很小且跨进程）；整批墙钟 A/B 同场无法分开，且与另一批不同 seed 的整批时间不能严格比较。若要确定是否替换现役模拟策略，应追加独立 seed 的配对局，并记录逐决策耗时。

另一个独立实验 [全 16 回合低概率、仅对手随机](adaptive_all_rounds_prob_ab_20261201.md) 对同一现役配置为 30:34、血量差 −0.53。两实验使用不同 seed，不能把 37:27 与 30:34 直接当作两挑战臂的同场对战。
