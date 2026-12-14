# M52 critic 逐深度采集扩展计划（2026-12-08）

## 目标

把已验证的 BUILD、LIGHTNING、DOWNGRADE 逐深度数据从每类 8 点扩到每类 24 点（总计 72）。保留首批 24 点原始文件不变，只对新增 48 个点运行采集；每个位置 512 条轨迹、H32、depth0，沿用原 M52 replay、CriticLeaf 评分、seed 与终局语义。

## 选点与采集

- 首批 `training_history/m52_critic_depthwise_20261208/metadata.json` 是已完成点的唯一 provenance；从原始 120 决策点中按 family 补充，排除重复 `(game, seat, round, family)`，优先轮转不同 game 和 seat。DOWNGRADE 在不破坏分散度时优先取多个合法降级目标的点。先确认三类各有至少 16 个可用新增点；否则从既有 source replay logs 扩充候选池并说明来源。
- 复用 `collect_m52_critic_depthwise.py` 的隐藏 `--target-file` 和 8 个 CPU worker，固定 512/H32。每类只新增 16 点。BUILD/LIGHTNING 沿用 H32 S1HP top16；DOWNGRADE 采全部实际合法拆塔目标。
- 新数据放在 `training_history/m52_critic_depthwise_72_20261208/`，六至八个 shard；顶层 manifest 同时引用首批和新增点的相对 NPZ 路径，避免复制旧数据。
- 运行通过 `code/run_logged.sh` 记录；采集结束后逐个打开 72 个 NPZ，核对 shape、有限值、valid-depth 前缀 mask、terminal padding、round offsets、候选数及唯一点键，再写结果和数量汇总。

## 验收边界

总 manifest 应包含 72 点且每类 24 点、48 个新增点无重复、与首批 24 点集合不相交；保持候选 seed/index 的原有确定性。它是离线 replay critic 诊断，不构成强度评测。

## 结果

- 正式运行由 `training_history/runs/20261208_225741_m52_critic_depthwise_72_20261208/` 记录，exit 0，用时 854 秒；8 个 CPU worker，每个 Torch 单线程。首个 run_logged 启动尝试使用 WindowsApps WSL bash 找不到 Windows Python（exit 127），没有开始采集；正式重跑使用 Git for Windows bash，commit/dirty 信息正确。
- 新增 48 点（每类 16 点），和首批 24 点组合为 72 个唯一 `(game, seat, round, family)`。共 24 个 source game，P0 35 点、P1 37 点；每类 24 点。全部来自原 120 决策点池，降级选择优先考虑多合法目标；合并降级候选 31 个，分布为 19 点各 1 个、3 点各 2 个、2 点各 3 个。
- 统一 manifest：`training_history/m52_critic_depthwise_72_20261208/metadata.json`。旧 24 点以相对路径引用 `../m52_critic_depthwise_20261208/`，新 48 点位于本目录 `part_00..part_07/`；没有复制首批 NPZ。新数据另有 `new_metadata.json`。
- 全部 72 个 NPZ 均验证通过：共 799 个候选数组（BUILD 384、LIGHTNING 384、DOWNGRADE 31）、409,088 条轨迹、10,269,860 个唯一前缀节点；每数组 shape `(候选数,512,33)`、分数有限，valid-depth mask 为真实深度前缀，终局填充和 P1 depth0 round offset 符合定义，路径和点键均唯一。
