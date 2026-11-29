# 计划：`light_s1hp_ab` 的「落点覆盖率」诊断（2026-11-17）

## 背景（要解释的现象）

`light_s1hp_ab`（闪电落点 = 决策时现算 Δhp_us@32 vs 现役 posnet 落点）完整搜索 A/B 32 局：

| 读数 | 值 |
|---|---|
| A 胜率 | **62.5%**（20W-12L，Wilson [45.3, 77.1]，含 50% ⇒ 不显著） |
| 配对 Δhp(A−B) | **+4.94 HP/局**（CI 不含 0，12/16 seed 为正） |
| 座位分层 | seat0 **8W-8L = 50%**、seat1 **12W-4L = 75%** |
| 隔离实验（只闪电不建塔，同一改动 vs 规则） | **75.0%**（n=256） |

⇒ 完整搜索里优势被**稀释**了。怀疑对象：s1hp 只换阶段 1 的格分值，**阶段 2 的 flat rollout
会重新打分**，落点可能被改掉（接线冒烟里 `build_chosen_s1hp` 只有 1/8，同型现象）。

## 判据（先写死，避免事后解释）

| 观察 | 结论 | 动作 |
|---|---|---|
| 覆盖率低（<30%）**且**候选里只有 1 种落点 | "生成器的落点压根没进候选" = **接线缺陷** | 修接线 |
| 覆盖率低（<30%）**但**候选有多种落点 | 真的是**阶段 2 在重评** | 回答"重评后的落点是不是更好"（比阶段 2 分） |
| 覆盖率高（>70%） | 落点**生效了**；A/B 稀释 = 完整搜索里收益本来就小 | 座位不对称另查 |

## 做法

### A. 补决策级覆盖率字段（stderr，不改行为）

`light_chosen_s1hp` 现在只在 `last_cand_stats` 里，dump schema 不含。在
`code/my_ai/az_intent/unified_cand.py` 的 verbose 块里，`AZAI_CAND_LIGHT_S1HP>0` 时
**每决策**多打一行好 grep 的 `[cand] s1hp_cov ...`：

* `gate`：本决策闪电门控是否开着（`pmask[17]` 非空 ⟺ `cd_light==0 ∧ coins≥90`）；
* `chosen`：`light_chosen_s1hp`（-1 没选闪电 / 0 落点≠argmax / 1 ==）；
* `argmax` / `pos` / `rule`：s1hp / posnet / **规则** 三个基准落点；
* `hit_pos` / `hit_rule`：选中落点是否 == posnet / 规则 argmax；
* `n_light_cand` / `n_cell` / `cells`：候选里含闪电的条数 + **不同落点种数**。

同时为了让 `rule` 有值，在 s1hp 分支里顺手用 `light_rule_vals` 算规则 argmax（**只写读数
dict**，不碰 `vals`/候选格集合/`light_rule_argmax`）。

**纪律**：默认（`AZAI_CAND_LIGHT_S1HP` 未设）时这些代码一行都不执行 ⇒ 日志逐字不变；
零影响用 `probe_light_s1hp_wiring.py --diff`（11 个真 dp、9 个严格字段）对拍。

### B. 用探针量覆盖率（不跑完整对局）

`code/test_match/probe_light_s1hp_wiring.py --coverage`：

1. 从 `training_history/collect_v3_full` 的 192 局里挑 **≥60 个"闪电实际被选中"** 的决策点
   （`az_selfplay_seed*.replay.json` 的 `steps[].op0/op1` 里找 `op_type==21`，与 dump 的
   `cands[].chosen.bundle` 是同一份真值；用 `ents.jsonl` 逐 dp 对拍状态）；
2. `counterfactual_probe.Replayer` 重放这些 dp（与 `probe_critic_residual_r2.py` 同一条路）；
3. 在**部署装配路径**（`az_bridge_ai.build_engine` + flat + unified + K=48/steps_total=1024）
   上跑 off（现役）/ on（`AZAI_CAND_LIGHT_S1HP=32 topk=24`）两臂；
4. 报：覆盖率、候选落点种数、改后来源（规则/posnet/其它候选）、分座位、分
   `s1hp argmax == 规则 argmax`；off 臂作对照（现役落点分布 + 阶段 2 自己会不改落点）；
5. 预算**两档**都跑并记录：`cheap`（rollouts=1/idle，主样本）与 `deploy`
   （rollouts=64/random/opponent/decay(1.0,3.0)/seed=53，= A/B 的 flat 参数）。
   **探针预算 ≠ 部署预算** ⇒ 另用 `analyze_light_s1hp_ab_coverage.py` 直接读 A 臂
   stderr（真部署预算、10641 个决策）给出同一个读数。

## 产出

* `unified_cand.py`：`[cand] s1hp_cov` verbose 行 + s1hp 分支里的规则 argmax 读数；
* `probe_light_s1hp_wiring.py --coverage` / `--report-cov`；
* `analyze_light_s1hp_ab_coverage.py`（读 A/B A 臂 stderr）；
* `docs/light_s1hp_coverage_diagnosis_20261117.md`（现象 / 方法 / 覆盖率 / 候选多样性 /
  改后来源 / 判据结论 / 局限）；
* 三个 commit（统计字段 → 探针 → 文档）。

## 纪律

* 进程 ≤2、`torch.set_num_threads(1)`、不跑完整对局（探针只跑决策点）；
* 不改 `Ant-Game`/引擎/pyd、不改正在用的 A/B 驱动；
* 默认路径逐字不变（零影响对拍为准）。
