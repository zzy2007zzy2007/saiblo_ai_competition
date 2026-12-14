# C029：C002 SNIPER 叶值奖励诊断结果

## 结论

在 C028 的 15 个 QUICK→SNIPER 分支根上，C029 在强制 SNIPER 升级之后，对“非终局且己方仍有任意 SNIPER”的叶节点加 +100 HP。所有 15 局都有效到达终局，前缀和 SNIPER 操作均通过验证，0 非法操作。C029 首个升级后决策有 12/15 从 C028 的 DOWNGRADE 改为 HOLD；但原 SNIPER 均未保留到终局，15 局都先发生了塔类型变化，终局时原塔 id 均已不存在。

C029 的终局胜场为 10/15，C028 route 为 12/15。配对终局 HP 差（C029−C028 route）均值 −3.73 HP，15 个根中 5 正、2 平、8 负；按 12 个种子簇重采样的 95% 区间为 [−8.13,+0.93] HP。样本较小且来源于 C028 中基线胜场占优的 15 个既有根；此诊断不能证明 +100 奖励会提高实战表现。

## 实际运行与一致性

- 命令：`D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/c002_sniper_leaf_bonus_c029.py --phase run --workers 8`
- `run_logged` 输出：`training_history/runs/20261210_082222_c029_c002_snipe_leaf_bonus_20261210/output.log`；原始分支及汇总：`training_history/c002_sniper_leaf_bonus_c029_20261210/`。
- 实际设置：canonical C002、H16/N64、G99 CriticLeaf（gamma 0.99、HP scale 1.0，iter0050 checkpoint）、15 个 route 分支、8 个并行 worker。运行 2,559 秒，退出码 0。
- 15/15 复现了历史介入前动作前缀；15/15 的 QUICK→SNIPER 两步操作均合法应用。与 C028 route 轨迹比较，每局到强制 SNIPER 操作为止均无动作分歧。每局终局轮数均为 512；非法数为 0。

## 终局配对结果

| 对照臂 | C029−对照平均 HP | 正 / 平 / 负 | 种子簇 bootstrap 95% 区间 | C029 / 对照胜场 |
|---|---:|---:|---:|---:|
| C028 route | −3.73 | 5 / 2 / 8 | [−8.13,+0.93] | 10 / 12 |
| C028 QUICK-only | −3.40 | 5 / 0 / 10 | [−8.72,+3.08] | 10 / 13 |
| C028 stock | −2.60 | 4 / 2 / 9 | [−6.94,+2.67] | 10 / 13 |

C029 相对 C028 route 的胜负翻转仅有两局，均为 C028 route 胜、C029 负（s14 P0 与 s15 P1）；没有反向翻转。区间按 12 个 seed cluster 做有放回重采样，每次重采样后汇总该种子包含的根，以适配同一 seed 的多个 seat/root。

## 奖励触发与动作

- C029 15 局共记录 3,921 次升级后的己方搜索；其中 1,376 次至少有一个符合奖励条件的叶节点。奖励覆盖 128,142 个叶状态、跨 11,700 次 critic scorer 调用。每局均确认奖励开关在升级后启动。
- 升级后的 3,921 个己方决策中，HOLD 3,068 次，选择 DOWNGRADE 的决策 367 次；对目标塔 id 的 DOWNGRADE 操作为 40 次。首个升级后决策在 12/15 局将 C028 的 DOWNGRADE 改为 HOLD；另外两局仍选同一 DOWNGRADE，有一局两臂均选 HOLD。
- 原目标塔离开 SNIPER 类型时，15/15 首次状态均为 `type_changed`。目标塔以 SNIPER 身份进入了合计 1,393 个 round-resolution，单局中位数 85；以 cooldown 从小于 2 变为 2 且 resolution 后 SNIPER 仍存在计数，确认射击重置 100 次。此值是下界代理，不能等同于真实攻击总数。15 局均没有出现 cooldown 未满时塔在同一 resolution 消失的未观测可能射击。终局时原塔 id 均不存在。

奖励会改变升级后初期的选择，但随机 rollout 中 SNIPER 叶节点能否存活并不保证实战里这座塔能存活；本样本显示的叶值改变不足以证明能保住投资。这是刻意放大的 +100 HP 诊断参数，不是可部署建议，也没有调参以追逐本结果。

## 产物与范围

- 实现与预注册方案：`code/my_ai/az_intent/flat_rollout_greedy.py`、`code/test_match/az_bridge_ai.py`、`code/test_match/c002_sniper_leaf_bonus_c029.py`、[C029 计划](plan_c029_c002_snipe_leaf_bonus_20261210.md)。
- 逐局、叶值触发、动作轨迹及 SNIPER 状态：`training_history/c002_sniper_leaf_bonus_c029_20261210/comparison_summary.json`、`run_summary.json` 与 `raw/`。
- 代码提交：`7e8e1cc`；正式运行日志由 `run_logged` 自动追加至 `docs/experiment_log.md`。

研究限制：根样本不是随机抽取的全局局面集，而是 C028 已筛选出的 15 个可执行升级机会，12 个种子、P0/P1 为 4/11；历史 C028 stock 胜场为 13/15。因此结果主要描述这些既有根中改变叶值后续决策的效果，不能外推为普遍胜率或普遍塔寿命结论。
