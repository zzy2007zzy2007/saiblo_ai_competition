# 专家补充提案器：修复后离线结果（2026-12-10）

本结果取代同日 11:42 的无效训练读数。审计发现首轮 `_train_one` 把 train 数组与 validation 行索引混用；validation/checkpoint/locked-test 数字均作废。修复后训练器显式接受独立 validation 数组，入口检查 split 标签、seed 组无交叠、行索引覆盖。原计划和原参数未根据锁定集反馈调整。

## 运行与选择

- 计划：[受控离线训练计划](plan_expert_proposal_training_20261210.md)；数据：[expert replay 数据集](expert_single_action_dataset_20261210.md)。
- 命令：`D:/anaconda3/envs/pytorch-gpu/python.exe -u code/my_ai/az_intent/train_expert_proposals.py --data-dir training_history/expert_single_actions_20261210_catalog --out-dir training_history/expert_proposal_training_fix_20261210 --device cuda`。
- 日志：`training_history/runs/20261210_114714_expert_proposal_train_fix_20261210/output.log`；run_logged 记录环境为 commit `e8335e1`，dirty tracked files 12。
- 三个训练种子依次运行，最多40 epoch、patience6。validation 四单元 macro Recall@1：seed17 epoch6=`0.4579`，seed47 epoch8=`0.4493`，seed31 epoch8=`0.4485`；只选择 seed17/epoch6。
- provisional checkpoint：`training_history/expert_proposal_training_fix_20261210/best_validation_provisional.pt`，SHA256 `aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e`。尚未复制至 checkpoints/ 或加入 battle registry。

## 锁定集指标

每格 recall/precision/MRR 是该 family×opponent 的逐样本 micro 值；macro 对四格等权。top-K 是候选覆盖，不能解释为策略准确率或动作价值。共 1,016 条 eligible expert 单操作标签（BUILD/RU 115，BUILD/champion 402，DOWNGRADE/RU 105，DOWNGRADE/champion 394）。

| 方法 | 四格 macro R@1 | R@2 | R@4 | weighted micro R@1 |
|---|---:|---:|---:|---:|
| Learned CNN | 0.4476 | 0.6563 | 0.7766 | 429/1,016 = 0.4222 |
| Uniform legal expected | 0.2833 | 0.4834 | 0.5630 | 0.2623 |
| Train-only position frequency | 0.3691 | 0.6078 | 0.6976 | 0.3396 |
| ActionCatalog simple | 0.1204 | 0.1593 | 0.2460 | 0.1299 |

| Family × opponent | n | Learned R@1/2/4 | Uniform R@1 | Frequency R@1 | Catalog R@1 |
|---|---:|---:|---:|---:|---:|
| BUILD::runnerup | 115 | 0.270/0.339/0.470 | 0.031 | 0.261 | 0.043 |
| BUILD::champion | 402 | 0.303/0.443/0.637 | 0.032 | 0.152 | 0.152 |
| DOWNGRADE::runnerup | 105 | 0.705/0.990/1.000 | 0.594 | 0.571 | 0.162 |
| DOWNGRADE::champion | 394 | 0.513/0.853/1.000 | 0.477 | 0.492 | 0.124 |

## 不确定性与解释

- Seed-cluster bootstrap 95% recall@1 区间：BUILD/RU `[0.244, 0.316]`（3 cluster）；BUILD/champion `[0.269, 0.344]`（4）；DOWNGRADE/RU `[0.684, 0.718]`（3）；DOWNGRADE/champion `[0.468, 0.552]`（4）。cluster 数太少，区间仅描述这批留出 seed 的不确定性。
- 相对 train-only frequency，模型每格 R@1：BUILD/RU `+0.009`，BUILD/champion `+0.152`，DOWNGRADE/RU `+0.133`，DOWNGRADE/champion `+0.020`。BUILD/RU 的绝对覆盖仍低（0.270），DOWNGRADE/RU 的基线本已高（0.571），所以证据支持 BUILD/champion 和 downgrades 的补充候选审计，不支持部署结论。
- Train→validation macro top-1 为 0.458，locked test 0.448；没有首轮错误制造的虚高。ActionCatalog 为低成本对照，模型整体高于它。
- split 固定为 14 train / 5 validation / 5 locked-test 基础 seed 组；冠军与亚军单元分别有4和3个 locked seed cluster。当前统计的 micro 行来自少数基础 seed clusters，不是1,016个独立状态。
- 收集的是专家实际发生的 single-op BUILD/DOWNGRADE；HOLD、多操作 bundle 与所有状态菜单未保存成模型输入。teacher 候选标签未证明动作好坏。C002 ordinary-menu 重叠、固定额外槽位收益、状态分布增益和胜率均未测，不能宣称强度提升。下一步应在固定 locked-state 子样本与同一 legal mask 上比较 C002 菜单、模型额外1槽及等预算的 incumbent S1HP/位置 heuristic。
