# 自适应 flat rollout：全回合低概率随机对手 A/B 计划

目标是只改变随机对手在 rollout 里的出招时序。A（挑战臂）在 16 个模拟回合均可尝试随机动作，每回合 Bernoulli 概率 `3/16=0.1875`；B（对照臂）保持现役仅第 1、4、8 回合、各以概率 1 尝试。两者每条随机轨迹的**触发门期望**均为 3 次。实际非空动作次数会随金币、塔、提前终局和局面路径变化，不能保证相等；静默首访不计在内。

现有 `adaptive_flat` 支持通过 `AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS=1,...,16` 和 `AZAI_FLAT_PROB_MODE=const;AZAI_FLAT_ACT_PROB=0.1875` 设置 A，无需改搜索代码。B 保持 `SPARSE_ROUNDS=1,4,8`、`ACT_PROB=1`。双方 `SPARSE_BOTH=0`，仍只有对手随机。其余共同配置：E3 iter150 top-1 动作类、E3 iter50 critic 叶、全部合法位置、B=16m/cap1024、β5、K8、H16、full 前缀缓存 cap100000、同一引擎。两臂均不启用位置网先验。

先在相同真实局面上冒烟，核对两臂的稀疏回合集、候选、预算、`sparse_ops` 和合法选位，再用 `ab_search_modes.py --paired-sides`、32 个独立 seed 换边共 64 局、8 jobs。A=全回合 p=.1875，B=现役 1/4/8 p=1。只计 `verdict=engine`，汇总胜负、座位、配对、终局血量差、局长、非法和错误回退。用 `code/run_logged.sh` 记录命令与日志；实验结果回填 `docs/experiment_log.md`。
