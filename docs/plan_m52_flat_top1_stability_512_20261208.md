# M52 逐候选 512 rollout 稳定性补采计划（2026-12-08）

## 目标

在原 120 个分层决策点上，把每个候选的有序 rollout 样本从 256 扩充至 512，用于后续更稳健的离线分析。结果写入独立的 `training_history/m52_flat_top1_stability_n512_20261208/`，不触碰官方引擎或模型配置。

## 方法与校验

- 复用 `probe_m52_flat_top1_stability.py` 的固定日志、目标决策点、seed、候选顺序和 replay。
- 为采样数增加参数，默认仍为 256；512 实验显式传 `--rollouts 512`。保留 131072 总轮 cap，足以覆盖最多 9 个候选各 512 个样本（73728）。
- 原始样本按顺序保留。与既有 256 样本文件逐点比较候选列表、前 256 个叶值和 prefix-64 argmax，确认扩容没有改变历史前缀。
- 运行前先做单点 smoke；正式采集经 `bash code/run_logged.sh` 记录。单进程运行，避免和同时进行的离线模拟争抢 CPU。

## 限制

该采样沿用既有 replay 决策点，是离线稳定性补充，不是新的对战强度评测。候选之间的样本仍有共享随机序列/模拟上下文，不能把叶值当作独立真实对局。

## 结果

- 运行：`training_history/runs/20261208_201431_m52_flat_top1_stability_n512_20261208/`，exit 0，用时 841 秒。实际使用 Git Bash 调用 `code/run_logged.sh` 的 LF 临时副本；WindowsApps 的 `bash` shim 把首次尝试送入 WSL，未启动采集。成功命令：
  `D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/probe_m52_flat_top1_stability.py --phase collect --rollouts 512 --limit 120 --out-dir training_history/m52_flat_top1_stability_n512_20261208`
- 样本：120 个分层决策点，111 多候选、9 单候选，覆盖 29 个 seed/座位。raw JSONL 含 610 个候选数组，全部恰好 512 项；最大 9 个候选 × 512 × 16 回合 = 73,728，低于 131,072 cap。均值和 `last_scores` 一致的多候选点为 111/111；prefix-64 选项匹配历史行动 111/111。
- 与原 256 文件逐点比较：120/120 候选顺序一致；所有候选的前 256 个原始叶值数组完全一致；prefix-64 argmax 和 256 样本 argmax 均 120/120 一致。比较脚本读取 JSONL 后只做列表相等比较，未对浮点数容差放宽。
- 512 汇总重新生成时保留原始 raw JSONL 不动，新增预算动态字段 `agreement_rate_512`、`n_stable_by_512` 和 `n_unstable_by_512`；同时明确提供 `agreement_rate_vs_256`。raw 记录里的 `agrees_with_full` 比较当前完整预算（此运行即 512），`argmax_256` 保留前 256 的基线选择。
- 产物：`training_history/m52_flat_top1_stability_n512_20261208/raw.jsonl`、`summary.json`、`smoke.json`。代码和计划变更提交：`fef8dd6`；预算字段修正与结果记录随后单独提交。
