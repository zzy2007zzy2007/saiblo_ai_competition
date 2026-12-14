# 双方 MLP 自适应 flat 对历史 11:5 配置

2026-12-01。A 为本日 `C007` 双方 stats-MLP 模拟动作的自适应 flat（E3 iter150 top-1 动作类、E3 iter50 critic 叶、全合法位置、β5/K8、`min(16m,1024)`、模拟 1/4/8 回合双方出招）；B 为 `C002` 历史 `E3_G99_CRITICLEAF_VS_RUNNERUP_16` 原配置（`az_bridge_ai_m52_criticleaf.py`、相同 E3 类网和 critic、s1hp 最多 8 位置、每候选固定 64 次 flat、H16、模拟仅对手随深度衰减）。B 的 critic checkpoint 显式指定为 `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`。这是一场完整位置方案镜像对照，不声称能隔离各搜索部件。

采用 16 个新 seed，各换座位一次，共 32 局，8 并发，完整正式引擎。A=挑战、B=历史 11:5 配置；判据是 `verdict=engine`、非法和 mismatch 都为 0。对局由 `ab_search_modes.py --paired-sides` 驱动，给它加两个可选脚本参数，让 A/B 可以用不同协议 AI 脚本，默认仍沿用旧的共同脚本。先做 2–4 回合协议冒烟，核对两侧实际加载的类网、critic、搜索来源与叶值公式，再启动正式对局。启用 `MVS_STDERR_SUFFIX=1`，避免配对换边覆盖 stderr。

同时给 A 的自适应 flat 加可选 Q 排名诊断，不影响正常模式。每个选位决策从静默首访、每候选两次热身后，在 K8 每批回填完成时记录 top-1、top-3 集合、全排序与 Q 差；每次决策只向 stderr 输出一行汇总（各排名最后变化的累计随机 rollout 数、总预算、候选数、座位、类、回合）。高预算参照另用 [Q 排名计划](plan_adaptive_q_rank_stability_20261201.md) 的重放脚本独立计算，避免把短时间排名不变误判成预算足够。先用真实建塔、拆塔、闪电状态确认启用诊断前后选位和 Q 完全相同，再开 32 局。

实验用 `run_logged.sh` 记录命令、版本和输出；完成后分析分座位胜局、配对血差、Q 排名稳定点分布及类/候选数分层，并更新 [对战配置登记表](battle_config_registry.md)。
