# M52 离线 UCB1 固定预算分配模拟计划（2026-12-08）

## 目标

在上次 120 点 M52/C002 原始 rollout 样本上，比较固定每候选 rollout 与 UCB1 自适应分配能否用相同总预算更常选中高值菜单动作。每个决策点单独作为一个多臂问题，保留真实有序候选菜单，不跨决策共享信息；不跑 live match。

## 预注册口径

- 每点候选臂为 `ordered_candidates`；每臂有固定的 256 个有序 leaf values。只纳入 111 个多候选点。
- 用两个 128 样本方向分割：Fold A 在线只读前 128、在后 128 上评估；Fold B 在线只读后 128、在前 128 上评估。在线策略最多消耗每臂 128 个值；达到上限后不得重用，记录饱和决策比例。
- 比较均匀前缀 K={8,16,32,64}（总预算 m×K）与 UCB1 `mean_i + c*sqrt(log(T)/n_i)`，相同预算。UCB 初始按候选顺序给每臂 warm visits={1,2,4}；c∈{0.1,0.2,0.5,1.0} HP。主要预先关注 c=0.2,warm=4，完整网格作为敏感性分析，不按 heldout 指标挑唯一参数。
- UCB index 只用于决定下一次采样分配；预算用尽后，以访问过的候选样本均值 argmax 作为最终推荐，平局取原菜单中靠前候选。
- 额外模拟 K={8,16,32,64}、warm=4、c=0.2 的 batch-8 变体：批内使用 pending virtual counts 降低被重复分配的探索奖励，批末才揭示/累积 leaf values。明确标成 batched heuristic，和顺序 UCB1 分开报告；特别比较 K=32 半预算 batched UCB 与 K=64 均匀前缀。
- 主指标：被选候选在独立 128 样本 reference 上的 Top-1 agreement 与 HP regret（reference 最佳候选均值减所选候选均值）。同时报告对完整 256 均值的敏感性、每决策分配是否撞到 128 cap、按动作家族结果。通过 `game_log` 聚类做 paired bootstrap；折叠方向作为敏感性，不把两个 fold 当独立决策。

## 执行

新增离线模拟脚本，先做小输入 smoke，再用 `bash code/run_logged.sh` 跑全部 111 个多候选点。原始叶值与菜单只读；代码、计划和汇总写入仓库，仿真详情留在 `training_history/m52_flat_top1_stability_20261208/`。检查随机种子固定、总预算对齐、sample cap 和日志结果，之后提交本任务的代码/文档。

## 结果

三个全量 `run_logged` 执行均成功，最终实现对 111 点、29 个 `game_log` cluster 做两个 128/128 方向折叠。所有方法均按每点 `m×K` pulls 比较；UCB 和 batch8 的所有策略在两折内只读各自 128 个在线样本，参考段不参与分配。均匀前缀预算使用率 100%；顺序 UCB K32/K64 分别有 45.0%/52.7% 的决策至少一臂触及 128 样本 cap，但仍用满总预算（此时转向其它未封顶候选）。

预先关注的 sequential UCB（c=0.2 HP、每臂 warm=4；最终按观察均值选臂）与等预算均匀前缀的两折平均结果：

| 每臂 K | 均匀 agreement / regret HP | UCB agreement / regret HP | UCB cap-hit |
| ---: | ---: | ---: | ---: |
| 16 | 67.1% / 0.0410 | 71.2% / 0.0354 | 0% |
| 32 | 68.9% / 0.0336 | 73.0% / 0.0252 | 45.0% |
| 64 | 69.8% / 0.0296 | 73.4% / 0.0254 | 52.7% |

逐折方向上，UCB K32 agreement/regret 为 75.7%/0.0208 HP 与 70.3%/0.0297 HP；均匀 K32 为 69.4%/0.0299 HP 与 68.5%/0.0373 HP。以 `game_log` 为 cluster、2000 次 paired bootstrap，K32 UCB−均匀 regret 差为 −0.00832 HP，95% 区间 [−0.01523, −0.00068]；agreement 差 +4.05 pp，95% 区间 [−0.87, +9.41] pp。此结果只针对预先指定的 c/warm 组合，未对完整 c/warm sweep 做多重比较校正。

K32 的 c 敏感性（warm=4）在前/后两折没有严格单调排序：c={0.1,0.2,0.5,1.0} 的 agreement 分别为 73.9/75.7/73.9/74.8% 与 70.3/70.3/71.2/71.2%；点估计差异小于折间波动。warm=1/2/4 的 sweep 和所有 K/c/warm 组合保存在 summary JSON 中。

Batch8 pending-virtual-count heuristic 的 K32 两折平均 agreement/regret 为 73.9%/0.0274 HP（相同预算 uniform K32 为 68.9%/0.0336 HP）。拿它与双倍预算 uniform K64 比，agreement/regret 为 73.9%/0.0274 HP vs 69.8%/0.0296 HP；按 game_log 聚类 bootstrap，差值分别 +4.05 pp（95% [−1.82,+10.00]）与 −0.00227 HP（95% [−0.01114,+0.00737]），不确定区间包含零。K8 batch8 两折平均 agreement 66.7%、regret 0.0394 HP；它比 K8 均匀前缀的 66.2%/0.0608 HP 略低 regret，但两折方向不一致。

以共享 256 样本均值作为事后敏感性参考（会与在线段重叠，偏乐观）：K32 UCB agreement/regret 为 79.3%/0.0147 HP，均匀为 75.2%/0.0217 HP。独立 heldout 参考仍是主读数。整个候选菜单、seed/决策点均为离线固定历史样本；按动作家族分层抽样不代表自然实战决策比例，也没有验证实际改变每臂 rollout 预算会提升胜率。

输出：`training_history/m52_flat_top1_stability_20261208/ucb_simulation_summary.json` 和 `ucb_simulation_detail.jsonl`。`run_logged` 日志分别为 `training_history/runs/20261208_200603_m52_offline_ucb_allocation_20261208/output.log`、`20261208_200726_m52_offline_ucb_allocation_batch8_20261208/output.log`、`20261208_200908_m52_offline_ucb_batch32_clusterboot_20261208/output.log`。

## 扩展到 512 样本的分割支持

脚本新增 `--online-cap`，默认仍为 128，因此原来的 256 样本输入、两个 128/128 折叠和输出文件名保持兼容。对每候选 512 样本输入，可用 `--online-cap 256` 做前 256 在线/后 256 参考及反向折叠；脚本要求每臂至少 `2×online-cap` 个样本。该模式默认写入 `ucb_simulation_detail_cap256.jsonl` 与 `ucb_simulation_summary_cap256.json`，不覆盖既有 128/128 结果。此代码改动只增加模拟器的分割容量，不代表 512 样本模拟结果已经计算或形成结论。

## 512 条补采后的复测

对同一批 111 个多候选决策，前后各 256 条叶分轮流用于分配和独立评分。UCB1 仍用 c=0.2 HP，每候选先采 4 次。

| 分配 | 每候选平均预算 | 命中独立参考第一名 | 平均叶评分损失 | 任一候选达到采样上限 |
|---|---:|---:|---:|---:|
| 均分 | 32 | 67.6% | 0.0234 HP | 0% |
| 逐条更新的 UCB1 | 32 | 69.8% | 0.0202 HP | 9.5% |
| 批量 8 的 UCB1 | 32 | 70.7% | 0.0187 HP | 9.5% |
| 均分 | 64 | 74.3% | 0.0148 HP | 0% |

批量 8 的 UCB1 用一半预算时，首选命中相对固定 64 次低 3.60 个百分点，按局配对 95% 区间为 [−7.98,+0.84] 个百分点。平均叶评分损失多 0.00384 HP，区间为 [−0.00017,+0.00794] HP。更长的独立参考下，两项点估计均偏向固定 64 次。结论限于 M52 原菜单和分层回放样本。

补采和逐值校验见 [512 条补采记录](plan_m52_flat_top1_stability_512_20261208.md)。模拟数据在 `training_history/m52_flat_top1_stability_n512_20261208/ucb_simulation_summary.json` 和 `ucb_simulation_detail.jsonl`。
