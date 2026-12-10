# 专家补充提案器：受控离线训练与锁定集评估计划（2026-12-10）

## 范围

承接 [数据集计划](plan_expert_single_action_proposal_20261210.md) 和 [已提取数据](expert_single_action_dataset_20261210.md)，只训练一个从状态提案单动作 BUILD/DOWNGRADE 位置的轻量模型，并在锁定留出集上做行为覆盖评估。本轮不修改 C002 部署、不重建或完整评分 C002 ordinary menu、不训练 Lightning、不进行新对局。当前 expert 状态与 C002 自身状态分布有差异；locked-test 行为覆盖不等于提高胜率。

## 数据、切分与特征不变量

- 只读 `training_history/expert_single_actions_20261210/` 的全量 64 局、4,204 行样本。重新核对 manifest SHA256、64/64 终局验证、NPZ 行数和之前固定 seed 切分；发现不一致就停止，不重切。
- split 按基础 seed 固定为 train/validation/locked-test，各 14/5/5 个 seed 组；相同 seed 的冠亚军来源、P0/P1、重试 token 必须留在同一 split。locked test 在任何 epoch、阈值或 checkpoint 选择中不可读取标签。
- 输入使用固定 player-relative 的 `(28,19,19)` board 与 `(42,)` stats；空间索引约定为 `[x,y]`。样本 raw op `(type,arg0,arg1)` 必须与 action map 坐标逐行一致。BUILD 使用 `(arg0,arg1)`；DOWNGRADE 的 raw `arg0=tower_id` 必须在动作前状态映射到唯一塔坐标，然后与保存坐标/mask 对齐。
- 42 stats 末尾 20 维由 SDK 原版 stats 扩展得到；其中 index 36–39 编码绝对 player 和 to-play one-hot。训练与推理都将这四维规范成“当前 acting/owned player = relative self” `[1,0,1,0]`，让同一个 player-relative board 不因它在 P0/P1 而改变 actor-id 通道；index 40–41 的“action 是否结算/对手是否已行动”阶段特征保留。输入 pipeline 必须断言存储位与 `player` metadata 一致后再规范化。
- 对每样本两类位置分别用保存的原生 C++ dry/cold legal mask 屏蔽非法 logits；chosen label 必须在相应 mask 内。归一化只在所属动作类的合法格内做。mask 为空、shape/finite/hash 不符均 hard fail。

## 模型与训练

一个共享的小 CNN encoder：4 层 32-channel 3×3 convolution + ReLU；stats 通过小型 MLP 投影为 32 维并广播拼接；1×1 输出头生成两个 `(19,19)` logits map（BUILD、DOWNGRADE）。总容量保持小型，不引入 pretrained trunk、额外几何图或外部标签。每个样本只对其真实单操作家族计算 masked cross-entropy；不把 HOLD、多操作 bundle 或未标注动作当负样本，不切分/拼接多操作标签。

固定训练种子 `[17,31,47]`，每个最多 40 epoch，batch 128，AdamW `lr=1e-3`、weight decay `1e-4`、梯度裁剪 1.0。每 epoch 在 validation 计算四个相同权重单元的平均 top-1 recall：`BUILD×RU`、`BUILD×champion`、`DOWNGRADE×RU`、`DOWNGRADE×champion`；只据此 early stop（patience 6，最小提升 0.001）。所有种子的候选权重/epoch 仍只用 validation 选择：取该 macro-recall 最大的单一 epoch/checkpoint；平局依次选较早 epoch、较小训练 seed。top-4 recall 为次要选择外读数。保存每 epoch train loss/validation metrics、early-stop 原因和最终选出的单一 checkpoint；该 checkpoint 只作研究候选，不复制到 `checkpoints/`。

## 固定 baseline 与 locked-test 读数

所有 baseline 使用与模型完全相同的 locked-test sample、各行动家族合法 mask 和 top-K `K∈{1,2,4}`：

1. **Uniform legal**：精确的随机合法 top-K 命中期望 `min(K,n_legal)/n_legal`；并可用固定 seed 实际抽样复核期望。
2. **Train-only position frequency**：每个行动家族仅由 train 的 `(x,y)` 标签计数；validation/test 时在该样本合法 mask 内按频数降序取 top-K，固定 `(x,y)` 作平局键。不得用 validation/test 标签估频。
3. **ActionCatalog simple proposal**：对相同状态重放 C++ facade，以现有官方 `ActionCatalog` 对 BUILD / DOWNGRADE 生成简单候选和分数；仅将操作按 `[x,y]` 映射后与样本原生 legal mask 取交集，再按 score 排序。它只生成这两个位置候选作低成本 heuristic 对照；不调用 C002 S1HP、M52 flat rollout、critic 或 ordinary menu 搜索。记录此 heuristic 无候选的比例。
4. **Learned proposal**：每家族对合法位置 logits 排序取 top-K。

本次报告每个 `family×opponent` 单元的 micro recall/precision/MRR，四单元等权 macro recall@1/@2/@4，按全体 expert 决策数归一的覆盖率，以及 eligible 标签行数、合法位置数、menu/teacher 状态分层。按 seed 聚类给区间/逐 seed 读数；locked test 的 RU 有 3 个 seed cluster、champion 有 4 个；区间只作不确定性描述，不以普通逐样本置信区间夸大有效样本量。凡无菜单快照的状态，ordinary menu 重叠率与 outside-menu 增量写为 `unknown / not measured`；测试候选覆盖限于“模型 top-K 是否命中已发生的 expert BUILD/DOWNGRADE 单操作标签”。

若新提取 Catalog baseline 所需的 state replay 与运行时预算超过当前约一分钟量级，先停止并报告，不转为 C002 全量菜单评分。本轮只对合法位置做对齐和轻量候选生成。

## 成功判据、失败判据与解释

- **模型可用性门槛**：所有 masks、坐标映射和 split 断言通过；模型在 locked test 的 `family×opponent` macro top-1 recall 高于 uniform expected baseline。若未高于 train-only frequency 或 Catalog baseline，结论为当前模型尚无增量行为覆盖证据，不继续登记部署候选。
- 越过上述门槛只证明可重复地提议更多专家标注位置，不说明这些动作提高终局 HP 或胜率。仍须单独编写后续 mirror 计划，以固定额外候选槽位和 incumbent S1HP heuristic 对照测试。
- 冠军/亚军、训练状态分布、行动频率与标签噪声有差异；宏平均和分家族结果与 micro 汇总同时给出。专家单操作占比分别低于全决策，HOLD 和多操作状态未保存空间样本，因此不得把 eligible 子集准确率当完整政策准确率。

## 运行资源、日志与产物

只启动一个 Python 训练进程，Torch intra/inter-op 与 OMP/MKL 均为 1 线程。默认 CPU；若任务开始前 `nvidia-smi` 明确显示没有其他训练进程且 GPU 无占用，可显式选择 CUDA，并设确定性 cuDNN/关闭 TF32。不能与其他训练并行，重查 host CPU 与 GPU 后再启动。最多 3 个训练 seed 顺序执行，不并发。通过 `bash code/run_logged.sh expert_proposal_train_20261210 <命令...>` 记录训练、配置、commit/dirty 和 raw 输出。产物放 `training_history/expert_proposal_training_20261210/`，包括 catalog-expanded dataset/manifest、逐 epoch JSONL、baseline/locked-test JSON/Markdown、单一 provisional checkpoint 与 SHA256。训练结果文档链接本计划、数据集结果、命令和日志。若模型不满足上面的可用性门槛，不更新 battle registry、不复制到重要 checkpoints，也不启动 mirror。


## 实现审计补充（训练前修复）

首轮执行后发现验证评估调用把 train split 数据对象与 validation row index 混用，导致实际验证分数错误偏高；因此该轮 validation checkpoint 与 locked-test 指标均作废，不能用于选择模型或作结论。修复后 _train_one 显式接收独立 validation 数组，并在入口断言 split 标签、seed 组不交叠及行索引完整；训练、checkpoint 选择和锁定集读取顺序及超参数保持不变。用新输出目录完整重跑。此前已观察到的无效 locked-test 结果不会作为正式结果复用。
