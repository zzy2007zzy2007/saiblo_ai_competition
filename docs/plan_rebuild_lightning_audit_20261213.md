# C055–C057 拆建与闪电经济复核

依据[闪电预留方案](plan_m52_lightning_reserve_20261212.md)，用单线程脚本按 seed 和座位对齐两组 SDK 日志。对每局核验原生终局、逐步合法、整组接受数、双基地血量、赢家，以及部署采用动作与 SDK 的一致性。C057 额外用原生副本复算选中组的金币、预留门槛和是否拒绝。默认要求全部结果，快照模式仅跳过尚无终局的配对并列出缺口。

比较双方第一次操作分歧及其归属，单列前 161 回合一致的样本。按 SDK 零基回合 161 到较短局结束前统计两臂同长度窗口的冷却就绪、缺钱、可放、实放、单建与拆建净耗，另列各自完整后段。以 8751000–03 双座 C056 fast 对 C055 的现有逐局诊断交叉核对，检查不完整快照及错误日志的处理。原始日志只读。

## 用法与首批核验

```bash
python code/test_match/audit_rebuild_lightning_economy.py \
  --candidate-dir match_results/ladder_logs/c056_joint_build_fast_champion_8751000_20261213 \
  --baseline-dir match_results/ladder_logs/c055_joint_build_champion_8751000_20261212 \
  --seed-start 8751000 --seed-count 4 \
  --out training_history/c056_joint_build_dev_20261212/c056_first_wave_replayed.json
```

默认 stderr 位于 match_results，以对局目录名为 tag。加 `--live` 后，`compared_pairs` 按两个配置均有有效终局的 seed 和座位组合计数，`complete_seeds` 仅列先后手均齐的种子。共同窗口的金币为逐决策操作前余额之和，除以 decisions 得均值。reserve_checks 包含通过保留门槛后在复评中落选的提案，reserve_veto 只计金币门槛拦截。

每次门槛拒绝均核对 SDK 实际执行项与原首选一致。被挡后执行 HOLD 与单拆的次数分别列为 reserve_veto_to_hold 和 reserve_veto_to_downgrade。actual_hold 包括所有真实空操作，rebuild 只计 SDK 实际拆建。

首批 8 对的逐窗计数、首个不同动作、冠军首分歧时的限时记录与旧诊断一致。共同窗口各 2,220 次决策，C056 和 C055 实放闪电 8 和 42 次。缺少一个 seed 双座的快照正确标记为 2/4。用真实拆建根构造 C057 拒绝、放行和金币记录错误，前两种通过，错误记录被拒绝。C057 实际终局待对局完成后另验。
