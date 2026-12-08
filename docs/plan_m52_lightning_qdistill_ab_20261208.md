# M52 闪电 Q-Top24 预筛镜像评测（2026-12-08）

## 目标与登记

评估位置 Q 网 Top-24 闪电预筛能否改善 M52。配置先登记为候选 **C020 · M52-QTop24-S1HP**；A 是挑战臂 C020，B 是 C002 对照臂。

## 唯一变量

两臂都使用 `code/test_match/az_bridge_ai_m52_criticleaf.py`，保持该脚本的 C002 `BASE`：E3 iter0150 action-class top-1 与 PPO top-1 类菜单；KPOS=8；BUILD 路径及其他类来源不变；flat 64 次随机 rollout、H16、batch32、share-prefix、对手侧衰减；E3 γ=.99 iter0050 critic，`hp_diff(leaf)+γ^ΔV(leaf)`。

- **A/C020**：唯一额外环境变量 `AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT=checkpoints/position_q_distill_expanded_20261201.pt`。闪电合法格先按该 Q 网稳定选 Top-24，再由现有 S1HP/H32 在 24 格上重排至 KPOS=8，交给原 flat 阶段。
- **B/C002**：该变量为空；闪电仍走原 S1HP ant-density Top-24，再 S1HP/H32 重排至 KPOS=8。

两臂共用 `AZAI_LEAF_CRITIC_CKPT=checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`、`AZAI_LEAF_CRITIC_GAMMA=0.99`、`AZAI_LEAF_CRITIC_HP_SCALE=1.0`。设 stderr 与进度后缀避免覆盖旧诊断文件。

## 对局

使用 `ab_search_modes.py --paired-sides`，16 个固定 seed、每个换座位一次，共 32 局，8 个并发 jobs，`--retry-invalid 1`、单局 watchdog 5400 秒。输出写入新目录 `training_history/m52_lightning_qdistill_top24_ab_20261208/`，整批用 `code/run_logged.sh` 包装记录。检查 A/B 启动行的预筛来源、两臂 critic 配置、逐局 verdict 和非法操作。结果按 A−B 报胜率与 Δhp；只在挑战臂优于对照时报告正向。

本次不改 C002 默认配置，不据离线 Recall@24 推断对局强度；结果回来后补表并记录区间与局有效性。
