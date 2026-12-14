# M52 critic 逐深度打分采集计划（2026-12-08）

## 目标

从既有 C002 replay 决策点采集 BUILD、LIGHTNING、DOWNGRADE 的 rollout 逐深度 CriticLeaf 分数：每点至多 16 个位置候选，每候选 512 条随机轨迹，H=32，另记 depth 0。计划选每类 8 点（共 24 点），尽量跨 game/seat 分层。保存 compact NPZ 和 JSON 元数据。

## 口径

- BUILD/LIGHTNING 候选复用部署 `PpoMenu.positions`：BUILD 对合法格做 H32 S1HP 全量排序取前 16；LIGHTNING 先敌蚁密度 top24，再用 H32 S1HP 重排取前 16。两类取样点由既有 120 点 M52 样本中的声明候选家族确定。
- DOWNGRADE 不做 S1HP 排序。枚举 `state.can_apply_operation` 通过的全部降级 op；先保留 PPO catalog 返回的顺序，再以 tower_id 顺序补入 catalog 未列出的合法塔。记录候选总数和来源。
- rollout 复用 M52 的 H32、512 samples、random/opponent/decay(1,3)、seed=53、前缀树键、候选位置索引与采样索引 seed。对每个候选单独建前缀树，按深度对唯一节点调用 M52 的 `CriticLeaf.values`，设置决策 root_round/root_hp。
- 深度0是候选操作已施加、且 P1 已按 M52 规则 advance_round 后的根子节点；随后每个深度是在一次 `_decide_actions` 和 `advance_round` 后。每个样本保存 actual_depth 和逐层有效 mask；终局后填充最终分数但将后续 mask 标为 false。
- CriticLeaf 批量 forward 仍通过 `CriticLeaf.values`；状态特征由 C++ facade 逐节点编码。smoke 对比了 CPU/GPU；本机小批量下 GPU 没有速度优势，正式收集用 CPU 单线程 worker。

## 验证与执行

- 小样本 smoke 用既有 H16/512 原始叶值，对 BUILD、LIGHTNING、DOWNGRADE 各一个决策点，比对新树在 depth16 的 512 分数；CPU `CriticLeaf.values` 与历史叶值最大绝对误差小于 1e-4 HP，候选前缀/seed 对齐。检查 terminal mask、round offset、H32 和分数形状。
- 完成 smoke 后，用 `bash code/run_logged.sh` 采集全部 24 点，命令、日志、commit/dirty 自动记录。

## 限制

这是对既有 replay 状态的离线叶值剖面，不是对战强度评测。DOWNGRADE 的全合法集合及补入顺序是本实验定义；若单点合法塔少于 16 个则全部使用，不复制候选补足。

## 结果

- 记录运行：`training_history/runs/20261208_222737_m52_critic_depthwise_20261208/`，exit 0，用时 584 秒，6 个 CPU worker，每个 Torch 单线程；完整输出目录：`training_history/m52_critic_depthwise_20261208/`。实际使用 Git Bash 调用 `code/run_logged.sh` 的 LF 临时副本。
- 共 24 点，每类 8 点，覆盖 8 个源游戏和 P0/P1 各 12 点。候选数组共 265 个：BUILD 128、LIGHTNING 128、DOWNGRADE 9（7 点各 1 个、1 点 2 个）；降级候选数低反映这些 replay 局面只有少数实际合法拆塔目标。总计 135,680 条候选轨迹、3,458,376 个唯一前缀节点分数。
- 每个 NPZ 的 score 形状均为 `(候选数,512,33)`；所有值有限，valid mask 是前缀形，P1 深度 0 的 round offset 为 +1；终局填充分与 mask、每深度节点数以及 root round 均通过独立核验。共 17,408 条轨迹在 H32 前终局。
- H16/512 smoke 每类取一个首候选。CPU 新评分对历史 M52 原始叶分的最大绝对误差分别为 BUILD `4.71e-7`、DOWNGRADE `1.04e-6`、LIGHTNING `9.54e-7` HP；关闭 TF32 后 GPU 对 CPU 的逐深度最大差为 `3.82e-6` HP。
- 数据分片位于 `training_history/m52_critic_depthwise_20261208/part_00..part_05/`，合并清单为 `metadata.json`；smoke 文件在 `smoke_cpu/`、`smoke_gpu/`。实现提交：`1aff355`；本结果和实验日志后续单独提交。
