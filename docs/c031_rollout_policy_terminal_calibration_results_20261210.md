# C031：rollout 策略与 C027 真实分支终局的离线校准

## 结论

终局样本只含12根、6个不同 seed，按 BUILD/LIGHTNING/DOWNGRADE-veto 各4根预选。C scheduled PPO 在24个 `|真实 HP 差|≥3` 的三候选 pair 比较中正确15对；canonical C002 为14对，matched random-both control 为16对。C 相对 A 只增加 **1/24** 个正确配对，未达到预先登记的 +3 门槛。

按 H16/N64 分数从 stock/menu runner-up/outside 三动作里选出的根级 terminal HP regret，A/B/C 分别为 **6.83 / 6.67 / 4.58 HP**；C−A 为 −2.25 HP。C−A 配对 seed-cluster 95% 区间仍跨零：正确率差的 bootstrap 95% 区间为 **[−19.05,+24.00] 个百分点**，regret 差（C−A）为 **[−7.33,+3.08] HP**。留一 seed 后，regret 方向在六次分析里都更低，但正确配对差在去掉 seed15 时为0，在去掉 seed20 时变成−1；因此也没有通过预先定义的稳定性条件。此结果不支持据此启动 mirror/live 复验。

## 主终局结果

| rollout scoring arm | informative pair 命中 | seed-cluster 95% CI | 根级平均 regret HP | seed-cluster 95% CI | top-pick 终局胜场 |
|---|---:|---:|---:|---:|---:|
| A canonical C002 | 14/24 (58.3%) | [41.2%,73.1%] | 6.83 | [3.00,11.46] | 6/12 |
| B scheduled random-both | 16/24 (66.7%) | [52.2%,85.0%] | 6.67 | [1.77,12.18] | 6/12 |
| C scheduled PPO-both | 15/24 (62.5%) | [47.1%,76.7%] | 4.58 | [0.92,9.25] | 7/12 |

三个候选每根有三种 pair，共36个终局比较；其中24个满足 `|ΔHP|≥3`，6个 HP 精确相同，其余差值不足3 HP，不进入主符号命中数。预测平局按半个 correct-pair equivalent 计；本样本的 informative Q 对没有预测平局。候选顺序固定 stock、ordinary-menu runner-up、outside-menu；stock 的真实相对结果为0。根级 regret 是可选三个真实终局 HP 标签中的最佳值减去模型 top-pick 实际标签。

| root family | A 命中 | B 命中 | C 命中 | C 平均 regret HP |
|---|---:|---:|---:|---:|
| BUILD (6 informative pairs) | 4/6 | 3/6 | 3/6 | 4.50 |
| LIGHTNING (11) | 8/11 | 9/11 | 8/11 | 2.50 |
| DOWNGRADE-veto (7) | 2/7 | 4/7 | 4/7 | 6.75 |

A/B/C 在 P0 的命中分别为5/13、7/13、8/13；P1 为9/11、9/11、7/11。该 seat 切片同样只有六个 seed，不作推断。候选中至少有一个实际获胜分支的根为9/12；A/B/C top pick 对应实际 C002 胜场为6/12、6/12、7/12。源 stock 自身胜6/12，ordinary runner-up 分支7/12，outside 分支5/12。

## H48 次级读数

在全部36根可用的 H48 分支上，有31个 pair 满足 `|ΔHP|≥3`。相对 C027 H48 标签的预测命中为A 12/31 (38.7%)、B 18/31 (58.1%)、C 18/31 (58.1%)；H48 根级 regret 为1.83、1.19、1.39 HP。该结果只作描述：它没有触发阈值，也不替代12根的真实终局评价。C027 终局/中途标签本身显示 H48 与终局可能反向。

## 评分方法与计算成本

- A 使用原 M52 C002 rollout：只让对手按 decay(C=1,k=3) 随机建塔/降级。B/C 在相同相对 round `[0,4,8,12]`、相同 p=0.6 gates 中双方各有行动机会；B 沿用随机 build(0.7)/downgrade，C 用 stats42 MLP checkpoint `ppo_cls_prior_statsmlp_distilled.pt` 采样合法类别，再从合法操作中均匀采样位置。三 arm 的 gate/action RNG 由保留流隔离，B/C 的 gate 完全一致。
- 每 arm、每根用固定 salts 53/59/61 重复3次，根内候选顺序、root decision index、H16/N64、G99 critic 和 engine 完全匹配；按三个 salt 的 Q 均值排序，没按标签调参。P0 根在同一 round 已经行动，因此 rollout round0 不允许 P0 再动；P1 根按 canonical 子状态先 advance。若同一模拟 round P0 行动，P1 后续 policy sampling 在包含该 P0 操作的克隆状态进行。
- Prefix-tree cache 在校准评分中关闭，以便准确计数每个 rollout 的 simulated policy slots；双 seat smoke 验证 canonical C002 的直接路径与原 shared-prefix 路径在三候选上的最大绝对分差为0。故本段墙钟只表示 direct diagnostics 的运算成本，不当作部署 latency。每 arm 共108次三候选搜索、20,736个 candidate rollouts，推进328,896个模拟 rounds。每次三候选搜索的中位墙钟 A/B/C 为0.99/1.04/1.77秒；八个单线程 worker 总墙钟74秒。
- 全 run 中 B/C matched gates 都通过93,220次，B执行89,049个操作；C执行69,170个操作并采到24,050个 HOLD。A执行71,988个对手随机操作。C 的实际算力成本更高，但动作策略分数并未比 matched random control 增加 informative-pair 命中。

## 数据完整性与限制

C027 的36根、72个 ordinary/outside 分支、源局终局、seed/seat、72条 root 前 action prefix、操作 trace 和 C++ fingerprint/RNG 均重新核验；24个预选 terminal branch 是完整 engine 终局且 illegal=0，其余 H48 截断允许 `hp_tiebreak` 结果并核对 cutoff。评分器在每根都核验 H16/N64/G99，候选全部可执行；最终36个 NPZ 的 numeric arrays 均 finite，形状为 `[3 rollout arms,3 salts,3 candidates]`。

根按历史分层选择，终局标签在同 seed 两 seat 间相关，且样本只有六个 seed；cluster bootstrap 区间很宽。固定 H16 的 simulated opponent/policy churn 不等同于实际全局对弈策略；根 Q 也不是 absolute terminal HP。C 使用的是 stats42 rollout MLP+uniform legal positions 的隔离部件，不代表完整 C007 部署配置。结论只适用于本次固定根、候选、checkpoint和预算，不能外推为其他 rollout 调度无效。

## 产物

- 预注册计划：[plan_c031_rollout_policy_terminal_calibration_20261210.md](plan_c031_rollout_policy_terminal_calibration_20261210.md)
- Collector：[collect_c031_rollout_policy_terminal_calibration.py](../code/test_match/collect_c031_rollout_policy_terminal_calibration.py)
- 原始评分与汇总：`training_history/c031_rollout_policy_terminal_calibration_20261210/`
- run_logged 输出：`training_history/runs/20261210_102931_c031_rollout_policy_terminal_calibration_20261210/output.log`
