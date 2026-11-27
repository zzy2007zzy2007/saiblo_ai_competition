# 独立位置网的 PPO 训练方案（待审阅，未实现）

> 2026-11-28。目标是训练一个**独立、从零初始化、整网更新**的位置策略。动作类网络固定为 M48 使用的 E3 checkpoint；两网只复用小 CNN 的架构思路，**不共享任何权重或优化器**。本文是实现前的方案，不含训练结果。

## 1. 为什么做、怎样判定

M48 的 E3 PPO 只负责提出 top-1 动作类；建塔和闪电的候选落点由 s1hp 排序，随后 flat rollout 在候选与 HOLD 之间选择。现有 PPO v3 的训练采集也只把**类**的 `logp_old` 写入 buffer，落点由 `rule_position` 决定，位置不受这条 PPO 梯度训练。参见 `code/my_ai/az_intent/ppo_v3_collect.py` 的 `collect_game`、`code/test_match/pos_menu_ppo.py` 和 `docs/m48_lineage_20261127.md`。

目标网络输入 `board (28,19,19)`，输出 `action_map (24,19,19)`。第 `c` 通道只在已选动作类 `c` 的合法位置间比较分数。**24 是接口宽度，不代表 24 类都有位置，也不代表未被采样的通道已学好。** 无落点的类 21、22、23 不产生位置损失。

最终判据不是位置损失下降，而是同一个固定类 checkpoint 下，替换位置层后是否改善真实对局的胜率、配对 `Δhp`、合法率和耗时；接入 M48 后还需单独验证搜索候选质量与外战。历史小位置网直接 argmax 对 s1hp 为 0/16，老位置网为 1/16（`docs/posnet_vs_s1hp_20261121.md`），所以这是有价值但门槛不低的实验。

## 2. 网络与参数边界

| 组件 | 方案 |
|---|---|
| 固定类策略 | 加载 `training_history/ppo_v3_e3_long/iter0150.pt`（备份 `checkpoints/ppo_e3_s1hp_mlp_iter0150.pt`）；`eval()`、`requires_grad=False`，保存文件哈希并在每轮验证参数逐张量不变。训练时保留 E3 的**合法类 masked softmax 采样**，部署时另测 M48 top-1 分布。 |
| 新位置策略 | 从零初始化，单独 checkpoint；`28→32`、6 层 `3×3` 卷积（ReLU、无 BN），最后从**池化前**的 `(32,19,19)` 特征接 `1×1` 卷积到 24 通道。可复用 `code/my_ai/az_intent/train_pos_rng.py:make_small_posnet` 的结构/工厂，或提取为单一实现；**全部卷积层和输出头参加 PPO 更新**。 |
| 几何特征 | 首个受控实验先用 28 通道 board；若空间感知不足，再单独测已有 `pos_geo.build_geo_v2` 的 12 张几何图（输入 40 通道），不把有/无几何与其他改动混在一臂。几何图需保持训练、评测同源。 |
| 价值基线 | 第一版沿用 E3 的 `critic=none`、折扣回报与 batch 优势归一化；若位置梯度方差过大，再单独研究**独立** critic，不让类/位置骨干共享。 |

这里的“参考 M48 small”指卷积宽度、深度和无 BN 约束。`code/my_ai/az_intent/ppo_v3_arch.py:SmallPolicyNet` 在空间特征后做全局平均池化，只适合输出类 logits；不能把池化后的向量直接接成位置图。现有 `make_small_posnet` 已能输出 `(24,19,19)`，工程上从它起步更直接。

## 3. 动作与位置的条件分布

固定类网给 `π_cls(c|s)`；位置网给 `π_pos(x,y|s,c,legal)`。训练采样顺序：

1. 用 E3 checkpoint、原有类可用集及同一份 `masked_log_softmax` 抽类 `c`。类网不更新。
2. 若 `c` 是本阶段启用的位置类，从**实际可执行操作**构造该类的 `(19,19)` 合法 mask。取 `action_map[c]`，只在合法格上做 softmax（设独立温度 `T_pos`），采样一个 `(x,y)`；由同一份候选表映射为引擎 op。此步不能再交给 s1hp/catalog 选格。
3. 若 `c` 尚未纳入位置训练，继续沿用原来的 s1hp/catalog；该决策仍留在整局奖励轨迹中，但**不产生位置 PPO 损失**。21、22、23 永远无位置损失。
4. 每一步用 C++ facade 的 `can_apply_operation` 验证 op；合法集为空、坐标映射不唯一或执行动作与记录动作不符时**报错**，不能静默回退，否则位置 `logp_old` 不再对应真实动作。

**首批可训练类建议 `0=BUILD_BASIC`、`17=LIGHTNING`**：这两类正是 s1hp 当前负责的主要落点，能做最干净的位置层 A/B。网络仍输出 24 通道。后续再扩到 1–16、18–20，并逐类量采样次数；扩类不应把“没训过的通道”直接部署。升级/拆塔的输出格必须一一映射到塔 ID 和目标子类型，类 13 还要处理 PRODUCER 语义。`decoder.make_position_masks` 是候选参考，不能直接作为所有升级类的权威合法集：它的费用/升级口径存在历史争议；以**官方 C++ 源码规则 + facade 的 can_apply**为准。

## 4. 采集、buffer、损失

### 4.1 采集必须记录的列

逐决策保留已有 `board/stats/seat/game_id/round/reward` 等字段，新增：`pos_active`、`pos_class`（实际取图的通道）、`pos_xy`、**所选类的** `pos_legal_mask (19,19)`、`pos_logp_old`。只对 `pos_active` 行存位置 mask；可用 bit-pack 压缩，更新前解包。`pos_logp_old` 必须来自 rollout 时真正用于采样的那次前向，不能训练时从 checkpoint 猜回去。若 board 用 fp16 存储，rollout 前向也必须吃同一份 fp16→fp32 值，沿用现有 `quantize_board` 纪律。

整局**所有**决策（含无位置类）都保留给回报计算；仅对 `pos_active` 行计算位置损失。按 `(game_id,seat)` 算 return，不能把不同玩家的血差奖励串在一条轨迹上。

### 4.2 PPO 目标

对位置有效行 `i`，用同一合法 mask 重算：

```text
logp_new_i = log softmax(mask(action_map_new[s_i, c_i]) / T_pos)[x_i,y_i]
ratio_i    = exp(logp_new_i - pos_logp_old_i)
L_pos      = -mean_i min(ratio_i A_i, clip(ratio_i,1-ε_pos,1+ε_pos) A_i)
             - ent_coef_pos · mean_i H(π_pos(·|s_i,c_i,legal_i))
```

初版只优化新位置网的参数；**不加类 PPO 损失，也不把类 logp 与位置 logp 相加后共用一个 ratio**。类策略固定时，这相当于优化条件策略 `π_pos`。位置概率只在合法格上归一化；不能 rollout 用合法格、update 却用全图 361 格。旧实验曾因此严重失配，也曾在联合位置 ratio 中遇到 KL 爆炸（`docs/ppo_position_optimization.md`、`docs/ppo_position_true_optimization.md`）。这些旧实验不直接否定本独立网络方案，但要求第一轮小规模检查位置 ratio、KL、entropy 与梯度。

`T_pos`、`ε_pos`、学习率先用**保守值做冒烟标定**，固定后再跑有判据的对战；不根据某批对战结果反复挑值。位置网使用 `eval()` 做 rollout 和 update（dropout 关闭），与 PPO v3 类网的单样本/批量一致性纪律相同。

### 4.3 奖励口径

先沿用 E3/M48 的引擎血差奖励、`γ=0.98`、`critic=none`，**不启用**为 L2 探索加入的 goal-bias、稀有类奖励、coin shaping、ban 等开关。E3 原命令还设 `--aux-lambda 0.1`，它是按**动作类**给的 `Q(s,c)-mean Q`，不看同一类的落点。为忠实复现 E3，第一批保留 `0.1`；但必须另做 `λ=0` 的小型对照，确认类辅助项没有给位置优势引入无关噪声。两臂除此之外共享采集规则与评测种子。原 E3 命令见 `docs/experiment_log.md:16919-16927`。

## 5. 训练分布与部署分布

训练时固定 E3 类网按 masked softmax **采样**，以保证建塔/闪电等类有训练样本；M48 部署时用类网 **top-1**，flat rollout 还能改选 HOLD。因此“位置网纯 PPO 自对弈变强”并不自动等于“M48 搜索变强”。必须保留两级评测：

1. **纯 PPO 位置层镜像**：固定相同 E3 类 checkpoint，A=新位置网、B=s1hp（未接管的类相同），双座位配对；报告每类有效样本数、位置熵、非法数、胜率、配对 `Δhp`。可从 `code/test_match/eval_ppo_v3_vs_ppo.py` 的位置开关扩展，不用外部 AI 入口混测。
2. **M48 候选层镜像**：若第 1 关有希望，把网络分数用作建塔/闪电的 top-K 候选先验，保留原 flat 评估、HOLD、KPOS、叶值网与预算，仅换位置排序；A=新网，B=M48 s1hp，走 `code/test_match/ab_search_modes.py --paired-sides`。不能拿“网络直接 argmax”与“M48 完整搜索”比后归因给位置网。
3. **外战**：镜像通过后再用 `code/test_match/match_via_sdk.py` 对真亚军和其他外部 AI 验证，并量每决策延迟。旧监督位置网直接 argmax 对 s1hp 为 0/16，说明要靠外战确认任何替换收益。

首个训练实验可让一侧使用“固定 E3 类网 + 可训练位置网”，另一侧使用“固定 E3 类网 + s1hp”；每个 seed 换座位。这样对手位置质量稳定，避免两边随机位置网同时演化造成互相适应。采集仍是 on-policy：训练侧每个 iter 使用当时的位置网采样，更新前冻结该批 `pos_logp_old`。若对固定对手过拟合，再增加不同固定对手，而不是第一版同时改类网或奖励。

## 6. 实现顺序与停机条件

1. **先做模型与动作接口**：新位置网独立 spec/checkpoint；位置候选的唯一映射与 C++ 合法性断言；新路径默认关闭。核对类网与现有路径在关闭时逐位不变。
2. **再做数据和 PPO 更新**：一个位置决策的 old/new logp 逐位对齐；`ratio@epoch0≈1`；非法格概率为 0；无位置行梯度为 0；类网参数与优化器状态不变；不同座位回报不串线。特别检查 `pos_class` 是**实际执行动作**的通道。
3. **小规模冒烟**：几局、单/少量 worker，确认位置类样本非零、mask 非空、采样合法、位置梯度与 KL 稳定，并记录原始日志。只为修机制，不用它选赢家。
4. **正式训练与验收**：计划先写入 `docs/`，按 `bash code/run_logged.sh <实验名> <命令...>` 跑；CPU worker 保持 8–12、不要同时运行多条多进程训练。记录模型 spec、类网哈希、位置网哈希、随机种子、每类位置样本数和每轮完整日志。重要 checkpoint 复制到 `checkpoints/` 并登记 `docs/checkpoints.md`。

**停机/返工条件**：任一非法 op；epoch0 位置 ratio 不接近 1；位置 KL/entropy 持续失控；固定类网发生参数变化；主要位置类几乎没有样本；位置网只学到一个固定坐标；纯 PPO 位置镜像明显弱于 s1hp且随训练无改善。对局胜率的正读数若样本很小，只当晋级信号，不当已证明提升。

## 7. 审阅时需要先定的两项

1. 第一批位置类是否按上文从 **0、17** 起步，再扩到 1–16、18–20？这是为了先拿到与 s1hp 可归因的结果；24 通道的接口始终保留。
2. 第一批奖励是否严格沿用 E3 的 `aux_lambda=0.1`，并做 `0` 的对照？两者都不包含近期 L2 专项奖励。

本文只规定实施和验收口径；未经审阅不改现有 PPO 代码、不启动训练。
