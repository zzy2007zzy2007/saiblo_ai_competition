# M52 critic 逐深度打分采集计划（2026-12-08）

## 目标

从既有 C002 replay 决策点采集 BUILD、LIGHTNING、DOWNGRADE 的 rollout 逐深度 CriticLeaf 分数：每点至多 16 个位置候选，每候选 512 条随机轨迹，H=32，另记 depth 0。计划选每类 8 点（共 24 点），尽量跨 game/seat 分层。保存 compact NPZ 和 JSON 元数据。

## 口径

- BUILD/LIGHTNING 候选复用部署 `PpoMenu.positions`：BUILD 对合法格做 H32 S1HP 全量排序取前 16；LIGHTNING 先敌蚁密度 top24，再用 H32 S1HP 重排取前 16。两类取样点由既有 120 点 M52 样本中的声明候选家族确定。
- DOWNGRADE 不做 S1HP 排序。枚举 `state.can_apply_operation` 通过的全部降级 op；先保留 PPO catalog 返回的顺序，再以 tower_id 顺序补入 catalog 未列出的合法塔。记录候选总数和来源。
- rollout 复用 M52 的 H32、512 samples、random/opponent/decay(1,3)、seed=53、前缀树键、候选位置索引与采样索引 seed。对每个候选单独建前缀树，按深度对唯一节点调用 M52 的 `CriticLeaf.values`，设置决策 root_round/root_hp。
- 深度0是候选操作已施加、且 P1 已按 M52 规则 advance_round 后的根子节点；随后每个深度是在一次 `_decide_actions` 和 `advance_round` 后。每个样本保存 actual_depth 和逐层有效 mask；终局后填充最终分数但将后续 mask 标为 false。
- GPU 用于 CriticLeaf 的批量 forward 时保持 `CriticLeaf.values` 作为调用入口；状态特征仍逐节点从 C++ facade 编码。按候选逐一处理，限制内存。

## 验证与执行

- 小样本 smoke 用既有 H16/512 原始叶值，对 BUILD/LIGHTNING 及一个有重叠合法降级塔的决策点，比对新树在 depth16 的 512 分数；要求数组精确相等，候选前缀/seed 对齐。检查 terminal mask、round offset、H32 和分数形状。
- 完成 smoke 后，用 `bash code/run_logged.sh` 采集全部 24 点，命令、日志、commit/dirty 自动记录。

## 限制

这是对既有 replay 状态的离线叶值剖面，不是对战强度评测。DOWNGRADE 的全合法集合及补入顺序是本实验定义；若单点合法塔少于 16 个则全部使用，不复制候选补足。
