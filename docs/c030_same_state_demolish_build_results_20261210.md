# C030 同局“拆 BASIC 并新建”离线结果

## 结论

这批同局叶值没有达到预先登记的 live go 门槛，因此本阶段不启动 live continuation。96 个根上，发现阶段选出的最佳“拆+建”组在独立 salts 54–56 的平均分数相对 salt53 选出的最佳合法单操作仅高 **0.0008 HP**（中位 −0.0063；45 正、3 平、48 负；seed-cluster bootstrap 95% CI [−0.0834,+0.0943]）。没有根达到 +2 HP。预设门槛要求均值至少 +2 HP、至少 60% 根为正、且 seed-cluster CI 下界大于 0；总体和 unlock 子组均未通过。

unlock 子组 48 根、15 个 seed，组相对最佳单操作均值 +0.101 HP（27 正、1 平、20 负；CI [−0.014,+0.228]），没有根达到 +2 HP。already-legal 子组均值 −0.099 HP（18 正、2 平、28 负；CI [−0.164,−0.027]）。拆+建相对拆塔单操作均值 +0.445 HP（80 正、3 平、13 负；CI [+0.321,+0.581]），说明建回一塔通常优于只拆除，但它没有优于包含 HOLD、建设、拆除及 C002 完整普通菜单的最强单动作基线。相对实际 C002 stock action 均值 +0.109 HP；相对完整 ordinary shortlist 最优项均值 +0.099 HP，幅度都很小。

## 采样和核验

从 C028 的 32 份 C002-vs-RU 完整日志中按实际根状态、金币解锁、源动作家族及阶段筛选。原生引擎严格 dry/cold 审核后有 11,569 个唯一根可用：10,030 个已可单独建设，1,539 个需要拆塔退款解锁。抽取 96 根，包含 48/48 个 unlock/already-legal 根、16 个 seed、48/48 个 P0/P1 根和 early/mid/late 28/33/35 个根。源动作家族为 HOLD 83、BUILD 2、DOWNGRADE 11；BUILD 少是该筛选帧中的自然分布，并非抽样时补造。

每根完整复现 C002 原菜单和 stock 动作，96/96 与已记录动作一致。总共评分 982 个唯一操作，其中 509 个通过严格 dry/cold 的两操作组。组中每个操作都按 pending 顺序通过两种合法性检查，再以单次 `apply_operation_list` 应用；全部组都由不同格拆 BASIC 并新建 BASIC。评分使用同一个 C002 H16、每候选 N64、G99 CriticLeaf 路径和相同根级随机流；salt53 只负责选择候选，锁定的 finalist 在 salts54–56 上独立复核，不在复核数据上重选。所有 96 个 NPZ 有限、数组形状正确；没有无效根。单根 salt53 候选扫描中位约 3.73 秒，独立复核中位约 3.48 秒；8 个单线程 worker 总墙钟 130 秒。

## 限制

这衡量的是固定状态的 H16/N64 C002 叶值，不是将该动作注入整局后的胜负或长期经济效果；没有进行 live continuation。发现阶段在同一组随机流上对候选取最大值，因此分数预期有选择偏差，独立 salts 复核降低但不消除该偏差。样本集中于 HOLD（83/96），且来自 16 个 seed；bootstrap 以 seed 为簇。结果不支持当前固定候选与评分配置下开展 live 实验，也不能证明其他顺序、位置生成器、预算或长时策略无效。

## 产物

- 计划：[plan_c030_same_state_demolish_build_20261210.md](plan_c030_same_state_demolish_build_20261210.md)
- Collector：[collect_c030_demolish_build_offline.py](../code/test_match/collect_c030_demolish_build_offline.py)
- 原始结果：`training_history/c030_same_state_demolish_build_20261210/`
- run_logged 输出：`training_history/runs/20261210_093940_c030_same_state_demolish_build_offline_20261210/output.log`
