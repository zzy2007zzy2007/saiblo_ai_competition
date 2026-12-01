# 自适应 flat rollout：蒸馏 PPO stats-MLP 决定模拟动作

2026-12-01。目标是在现有 `adaptive_flat` 的 H=16、允许随机出招的模拟回合 1/4/8，试用 `checkpoints/ppo_cls_prior_statsmlp_distilled.pt`（stats42→128→128→24）代替“70% 优先建塔，否则拆塔”的手工随机动作器。PPO 根节点动作类与候选、动态访问分配、critic 叶、K8、β5 和前缀缓存不变。设置独立的可选动作来源开关，默认仍走旧手工动作器，保持旧配置行为。

在每个允许出招的模拟节点，由同一份 `FeatureExtractor.encode_stats(state, side)` 形成 42 维输入；网络输出 24 个 Sigmoid 分数，先用 `available_classes(state, side)` 精确过滤合法类，再只在合法类内归一化。若选到 HOLD，则该侧空过；建塔、升级、拆塔和超武从 `_random_candidate_ops` 给出的候选随机排列中取首个 `can_apply_operation` 通过的动作，这等价于对合法位置均匀抽样；基地升级直接构造对应无位置操作。若输出无有限正权重或合法类与候选不一致，显式报错，不静默改变搜索语义。模型只在 worker 内惰性加载一次，CPU 单线程推理。

本轮采用“仅对手 + 按合法类概率抽样”，与现役 `1/4/8, p=1` 做 32 seed 换边 64 局，隔离动作策略来源；双方网络和 top-1 留作后续独立对照。验收先覆盖 P0/P1、HOLD、各类合法操作与真实建塔/拆塔/闪电局面，记录类分布、实际出手数、单搜索耗时和非法/异常，再跑对局。重要实验用 `run_logged.sh` 归档并回填实验日志。
