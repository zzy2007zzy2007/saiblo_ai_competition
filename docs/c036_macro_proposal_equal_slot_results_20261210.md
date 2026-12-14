# C036 宏动作补位镜像结果（2026-12-10）

## Phase 1：预定的前四个种子对

比较固定为 C036-A（学习模型排序的合法类别）对 C036-B（BUILD 优先类别）。两臂继续使用相同 C002/M52 包装、E3 类策略 iter150、标准 HOLD、KPOS8、S1HP/H32、flat N64/H16、E3 G99 critic iter50；类别提案模型 SHA-256 为 `09b3957aa35e9ef0ca572855466fac6a0fe245cba72651d13f5a8d612efa2bd1`。只有补位类别顺序不同。固定 seed 为 8730000–8730003，每个 seed 交换两个座位；没有根据中期胜负调整配置。

| Seed | A=P0（结果，A−B HP，回合） | A=P1（结果，A−B HP，回合） | 配对 A−B HP |
|---:|---|---|---:|
| 8730000 | 负，−37，234 | 胜，+34，369 | −3 |
| 8730001 | 负，−33，297 | 胜，+41，329 | +8 |
| 8730002 | 胜，+39，297 | 胜，+34，324 | +73 |
| 8730003 | 负，−18，447 | 负，−29，414 | −47 |

8/8 局均为完整 `verdict=engine` 终局，`illegal=0`，无重试。A 总计 **4 胜 4 负**，无平局，先手 1–3、后手 3–1。逐局 A−B HP 合计 +31，均值 +3.875。表中每个 seed 的血差为换座两局之和，供逐种子核对。四个种子对的胜负平衡，样本只作运行与方向性检查。剩余固定 seed 继续进入预注册 phase 2。

启动及完整终端记录：

- `training_history/runs/20261210_133444_c036_macro_proposal_phase1_g99_20261210/output.log`
- `training_history/c036_macro_proposal_phase1_g99_20261210/seed8730000_p0.log` 至 `seed8730003_p1.log`
- 对应逐 AI 配置、模型 SHA、gamma、illegal 汇总位于 `match_results/ai{0,1}_az_bridge_ai_m52_criticleaf_seed873000{0..3}c036_phase1_20261210_p{0,1}.stderr.log`

两侧启动日志都核实 `cand_fn,leaf_critic` 已挂载，critic 为 `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`、gamma 0.9900，flat N64/H16，类网为 E3 iter150/top-1/KPOS8。四个 seed 的两个 C036 mode 均在启动行确认，模型 SHA 与锁定值一致。全部 16 个 AI stderr 文件的 illegal 汇总均为 0。

## Phase 2

预注册剩余 seed 8730004–8730015 的 24 局已全部通过原生终局审计，零非法。学习臂 **9 胜 15 负，平均 ΔHP −5.33**。合并两阶段的 32 局后，学习臂 **13 胜 19 负，平均 ΔHP −3.03**，先手 5/16、后手 8/16。按种子双座位均值重采样，胜率 95% 区间 [25.0%,56.25%]，血差区间 [−13.41,+7.75] HP。64 份我方启动日志的座位、具体提案模式、模型 SHA 和固定 M52 配置均通过复查。该实验没有显示学习排序胜过 BUILD 优先排序。[逐局审计](../training_history/c036_macro_proposal_phase2_g99_20261210/audit_native_all.json) · [第二阶段原始日志](../training_history/runs/20261210_142155_c036_macro_proposal_phase2_g99_20261210/output.log)
