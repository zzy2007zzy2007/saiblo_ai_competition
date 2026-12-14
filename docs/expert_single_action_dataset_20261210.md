# 专家单操作 BUILD/DOWNGRADE 数据集与覆盖基线（2026-12-10）

## 结果

按 [预注册计划](plan_expert_single_action_proposal_20261210.md)，从 `c032_lightning_timing.py::_games()` 的 64 局当前 C002-vs-expert 完整日志，通过原生 C++ facade 逐操作重放并提取实际专家决策前的状态特征。64/64 局都精确匹配日志终局 base HP 与 winner；总计 32,601 个专家决策，其中 HOLD 23,069、多操作 4,176、单操作 5,356。专家单操作中 4,204 条是 BUILD（2,106）或 DOWNGRADE（2,098），另有其他操作类型 1,152 条。

| 专家 | 全部决策 | HOLD | 单操作 | 多操作 | Eligible BUILD | Eligible DOWNGRADE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冠军 | 16,263 | 10,200 | 3,639 | 2,424 | 1,516 | 1,531 |
| 亚军 | 16,338 | 12,869 | 1,717 | 1,752 | 590 | 567 |
| 合计 | 32,601 | 23,069 | 5,356 | 4,176 | 2,106 | 2,098 |

BUILD/DOWNGRADE 标签均经动作前状态的 C++ dry/cold 合法性复核，并通过对应引擎合法位置 mask；feature、label、raw chosen operation 和每个样本两类合法 mask 均保存。64 个源日志、引擎扩展、facade、feature extractor 和数据集输出的 SHA256 与配置记录在数据 manifest。HOLD 与多操作动作只进入分层 census，不存其 board/stats。提取按单进程、OMP/MKL 单线程运行，没有启动训练或对战。

## 固定切分和候选覆盖基线

按基础 seed 固定分组；同 seed 的 opponent、P0/P1 和日志 token 均在同一 split。train 有 14 个 seed、validation 5 个、locked test 5 个。Champion/RU 在每个 split 都有样本。locked test 包含冠军 796 条 eligible 标签（BUILD 402、DOWNGRADE 394）和亚军 220 条（BUILD 115、DOWNGRADE 105）；这份 locked test 仅用于将来模型评估，不得用于训练或调参。

合法位置 census 给出了候选提案难度和统一随机合法动作基线：BUILD 平均约 32 个可建位置，均匀合法 top-1 命中 expert BUILD 标签约 3.1%；DOWNGRADE 平均约 1.9–2.4 个合法塔，top-1 随机命中约 47.7%–59.4%。这些值是行为标签的条件覆盖率，不能解释为动作质量。此阶段没有训练模型、重建 C002 ordinary menu 或运行 S1HP heuristic；当前结果不包含 learned-vs-C002 menu coverage，也不构成 strength evidence。

## 复现和产物

```powershell
D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/collect_expert_single_actions.py `
  --out-dir training_history/expert_single_actions_20261210
```

脚本会拒绝覆盖已有输出目录。首次实现另以 `--limit-games 1 --phase-test` 做单局 smoke，随后完整 64 局成功。完整日志为 `training_history/expert_single_actions_20261210_extraction.log`；逐局特征和标签、census、固定 split 与输入哈希为 `training_history/expert_single_actions_20261210/`。NPZ 共 4,204 行，目录约 4.1 MB。训练、C002 菜单候选补充和任何 mirror 评测仍需另行执行与记录。
