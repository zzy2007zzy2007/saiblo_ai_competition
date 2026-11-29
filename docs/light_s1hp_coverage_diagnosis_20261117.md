# 闪电落点 s1hp：完整搜索 A/B 的「覆盖率」诊断（2026-11-17）

计划：`docs/plan_light_s1hp_coverage_20261117.md`
上游：`docs/lightning_s1hp_vs_rule_20261117.md`（隔离实验 75.0%）、
`docs/light_s1hp_wiring_20261117.md`（接线 / 零影响 / 冒烟）
代码：`code/my_ai/az_intent/unified_cand.py`（stderr 统计字段）、
`code/test_match/probe_light_s1hp_wiring.py --coverage / --report-cov`（探针）、
`code/test_match/analyze_light_s1hp_ab_coverage.py`（读 A/B 的 A 臂 stderr）

> **一句话**：完整搜索 A/B 里 s1hp 落点**确实生效**了 —— 部署预算下覆盖率
> **P(选中落点 == s1hp argmax | 选了闪电) = 93.3%**（A/B A 臂 119 个真决策），
> 探针在 128 个真决策点上复现 **92.6%**（Wilson [85.4, 96.3]），并额外量到
> **Δ 最优率 96.8%**（改掉的落点里 4/7 与 argmax 的 Δhp **并列**）。
> 所以「优势被稀释」**不是**落点没生效（判据第三条）。真正的稀释机制是**曝光**：
> 闪电门控（`cd_light==0 ∧ coins≥90`）在完整搜索里**只有 2.08% 的决策开着**
> ⇒ 每局每座位只有 ~3.4–3.7 次闪电，而隔离实验是 **13.3 次** ⇒ 干预能生效的窗口少 ~4 倍。
> 座位不对称（seat0 50% vs seat1 75%）**不能**由覆盖率解释（探针里两座位覆盖率
> 94.9% vs 90.9%，方向还相反），要另查。

---

## 1. 现象与问题

`light_s1hp_ab`（A = 部署 BASE + `AZAI_CAND_MODE=unified` + `AZAI_CAND_LIGHT_S1HP=32`，
B = 只有 unified）跑了 32 局：

| 读数 | 值 |
|---|---|
| A 胜率 | **62.5%**（20W-12L，Wilson [45.3, 77.1]，含 50% ⇒ 未显著） |
| 配对 Δhp(A−B) | **+4.94 HP/局**（= +9.88/seed，CI95 [1.39, 18.36]，12/16 seed 为正） |
| 座位分层 | seat0 **8W-8L = 50%**、seat1 **12W-4L = 75%** |
| 隔离实验（只闪电不建塔，同一改动 vs 规则，n=256） | **75.0%**、Δhp +7.00±0.78 |

同一个"落点改动"在隔离实验里值 75%，在完整搜索里只剩 62.5%。怀疑对象（`light_s1hp_wiring_20261117.md`
§7 局限 3）：s1hp 只换**阶段 1** 的格分值，**阶段 2** 的 flat rollout 会重新打分，
落点可能在阶段 2 被改掉（接线冒烟里 `light_chosen_s1hp` 不是 100%）。

**先写死的判据**（计划文档里，事后不改）：

| 观察 | 结论 |
|---|---|
| 覆盖率 <30% **且** 候选里只有 1 种落点 | 生成器压根没把 s1hp 落点放进候选 = **接线缺陷**，要修 |
| 覆盖率 <30% **但** 候选有多种落点 | 真是**阶段 2 在重评** ⇒ 要回答"改后的落点是不是更好" |
| 覆盖率 >70% | 落点**生效了**；A/B 稀释 = 完整搜索里收益本来就小（座位不对称另查） |

---

## 2. 方法（三个独立数据源，不跑完整对局）

### 2.1 A. 补决策级覆盖率字段（stderr，不改行为）

`light_chosen_s1hp` 原来只在 `last_cand_stats` 里，dump schema 不含 ⇒ A/B 跑完也没法读。
现在 `AZAI_CAND_VERBOSE=1` **且** `AZAI_CAND_LIGHT_S1HP>0` 时，每个决策多打**一行**：

```
[cand] s1hp_cov gate=1 chosen=1 argmax=(11, 7) pos=(9, 8) rule=(10, 9) \
       hit_pos=0 hit_rule=0 n_light_cand=1 n_cell=1 cells=[(11, 7)]
```

| 字段 | 含义 |
|---|---|
| `gate` | 本决策**闪电门控**开没开（`pmask[17]` 非空 ⟺ `cd_light==0 ∧ coins≥90`）；0 ⇒ 本决策 s1hp 一行都没算 |
| `chosen` | `light_chosen_s1hp`：`-1` 没选闪电 / `0` 落点≠argmax / `1` ==（= 覆盖率的分子分母原料） |
| `argmax` / `pos` / `rule` | s1hp Δhp argmax / posnet argmax / **规则**（半径内敌蚁数）argmax |
| `hit_pos` / `hit_rule` | 选中落点是否 == posnet / 规则 argmax（`-1` = 没选闪电） |
| `n_light_cand` / `n_cell` / `cells` | 候选里含闪电的**条数** / **不同落点种数** / 落点列表 |

为了让 `rule` 有值，`_reset_decision` 的 s1hp 分支里顺手用 `light_rule_vals` 算规则 argmax ——
**只写读数 dict `light_s1hp["rule_argmax"]`**，不碰 `vals` / 候选格集合 `xs/ys` /
`light_rule_argmax`（后者的语义属于 `light_rule` 那条轴）。

**默认关 ⇒ 日志逐字不变**：所有新代码都在 `if self.cand_gen.light_s1hp_h > 0` 分支内。
零影响对拍的读数（K=48 / `steps_total=1024`，11 个真 dp）：

```
改动前 _tmp/s1hp_zi_final.json  vs  改动后 _tmp/s1hp_cov_zi_after.json
严格 9 字段（action_map / bundles / scores / chosen / root_value / 闪电格与分值 sha）：
11/11 dp 差异 0  ⇒ ✅ 零影响
```

### 2.2 B. 探针量覆盖率（`--coverage`）

`code/test_match/probe_light_s1hp_wiring.py --coverage`：

1. **挑 dp**：读 `training_history/collect_v3_full` 里 192 局的
   `az_selfplay_seed*.replay.json`，`steps[].op0/op1` 里出现 `op_type==21`（闪电）⇒
   `(seed, round, player)`。这份 `op0/op1` **就是** dump 里 `cands[].chosen.bundle`
   的同一份真值，两层对拍：
   * `ents.jsonl`（与 dump 的 `root_state` 同一时刻写出）逐 dp 比
     `hp_us / hp_opp / coins / len(towers) / len(ants) / cd_light` ⇒ 本次 **128/128 全等**；
   * `--xcheck-files 1` 扫 1 个 dump 文件（3 GB、7568 个决策行、其中 70 行
     `chosen.bundle` 含闪电），按 `(round, player, 落点)` 逐行反查回 replay：
     **65/70 唯一命中、0 个查不到、5 个多局歧义**（同一 `(round,player,格)` 在
     两局都出现）⇒ **两种"找 chosen"的方式指同一批决策点**。
   192 局里共有 **1298 个**"闪电被选中"的决策点（= 6.76/局 = 3.38/座位/局）。
2. **重放**：`counterfactual_probe.Replayer`（与 `probe_critic_residual_r2.py` 同一条路径）。
   对拍：`ents.jsonl` 的 `hp_us / hp_opp / coins / len(towers) / len(ants) / cd_light`
   与重放状态 **128/128 逐项相同**。
3. **两臂**：`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` + `AZAI_CAND_MODE=unified`
   （= 部署装配路径），off = 现役，on = `AZAI_CAND_LIGHT_S1HP=32 topk=24`；
   `AZAI_K=48`、`AZAI_CAND_STEPS_TOTAL=1024`（= 部署宽度的候选）。
4. **预算两档**（都写进 JSON，报告里逐条打印）：
   * `cheap`：`rollouts=1 horizon=16 batch=16 idle/opponent const(0.6,3.0) seed=0 share_prefix=0`
     —— 主样本 n=128（**便宜但不等于部署**）；
   * `deploy`：`rollouts=64 horizon=16 batch=32 random/opponent decay(1.0,3.0) seed=53
     share_prefix=1` —— **逐项复刻 A/B 的 flat 参数**，n=24 子集（同一批 dp 的前 24 个）。
   ⚠️ **探针预算 ≠ 部署预算**（§8 局限 1）；所以另有一条**真部署**数据源（§2.3）。
5. **Δ 名次**（`--rank-changed`）：对"选了闪电"的每个 dp 重放 + 用**同一份**
   `score_cells_s1hp_with_meta` 重算 Δ 表，报"改后落点的 Δ 名次 / Δ 差"，
   以及 **Δ 最优率** P(Δ(选中) == 该 dp 最大 Δ，**允许并列**)。

### 2.3 C. 真对局 A/B 的 A 臂 stderr（**部署预算**、无探针近似）

`code/test_match/analyze_light_s1hp_ab_coverage.py` 直接读
`match_results/ai*_lights1hp_*.stderr.log`（32 个 A 臂文件，**10641 个决策**，
`rollouts=64 horizon=16 random/opponent decay(1.0,3.0) seed=53 k=48`），
解析每个决策的 `[cand] 闪电s1hp落点=32 ... 选中同s1hp=` 行。
这是**真部署**读数（不经过探针），和 §3.1 互为独立验证。

---

## 3. 覆盖率

### 3.1 探针（`cheap`，n=128；`deploy`，n=24 子集）

| 读数 | `cheap` n=128 | `deploy` n=24 | 真 A/B A 臂（部署） |
|---|---|---|---|
| 决策点 | 128（128 局，每局 1 个） | 24 | 10641（32 个座位-局） |
| 闪电门控开着 | 128/128 = 100%（**按构造**：挑的就是"闪电被选中"的 dp） | 24/24 = 100% | **221/10641 = 2.08%** |
| 选了闪电（分母） | 94/128 = 73.4%（off 臂 88/128） | 19/24 = 79.2%（off 19/24） | 119/10641 = 1.12% |
| **覆盖率** P(选中落点==s1hp argmax \| 选了闪电) | **87/94 = 92.6%**<br>Wilson [85.4, 96.3] | **17/19 = 89.5%**<br>[68.6, 97.1] | **111/119 = 93.3%**<br>[87.3, 96.6] |
| 落点被改掉 | 7/94 = 7.4% | 2/19 = 10.5% | 8/119 = 6.7% |
| **Δ 最优率**（允许并列） | **91/94 = 96.8%** [91.0, 98.9] | **19/19 = 100%** | —（日志没有 Δ 表） |

三个数据源（两个探针预算 + 真部署）都在 **89–93%**，合并 104/113 = **92.0%** [85.6, 95.8]；
**Δ 最优率 97.3%**（110/113 [92.5, 99.1]）。⇒ **判据第三条**（§7）。

### 3.2 分组：按座位

| 数据源 | seat0 | seat1 |
|---|---|---|
| 探针 `cheap` n=128 | 37/39 = **94.9%** [83.1, 98.6] | 50/55 = **90.9%** [80.4, 96.1] |
| 探针 `deploy` n=24 | 5/5 = 100% | 12/14 = 85.7% |
| **真 A/B A 臂** | 51/57 = **89.5%** [78.9, 95.1] | 60/62 = **96.8%** [89.0, 99.1] |

⚠️ **两个方向**：A/B 里 seat1 覆盖率更高（96.8% vs 89.5%），探针里 seat1 更低
（90.9% vs 94.9%）——CI 大幅重叠、7–8 个改点里 seat 分布是 2–6 个，**统计上分不开**。
⇒ **座位不对称不能用覆盖率解释**（A/B 的 seat0 50% / seat1 75% 要另查）。

### 3.3 分组：按 `s1hp argmax` 是否 == 规则 argmax

探针 n=128：`s1hp argmax == 规则 argmax` 只有 **15/128 = 11.7%**
（`== posnet argmax` 只有 7/128 = 5.5% ⇒ s1hp 落点确实既不是规则也不是现役的落点）。

| 分组 | 覆盖率 |
|---|---|
| `argmax == 规则 argmax`（n=13 选了闪电） | 12/13 = **92.3%** |
| `argmax != 规则 argmax`（n=81） | 75/81 = **92.6%** |

⇒ **没有交互**：s1hp 落点"碰巧等于规则"时覆盖率不更高（本来也不该：覆盖率量的是
"阶段 2 会不会改掉阶段 1 的落点"，与落点是谁无关）。7 个改点里只有 **1 个**落在
"规则 argmax"上 ⇒ 改后落点不是"退回规则"。

---

## 4. 候选里到底有几种不同的闪电落点（阶段 2 到底有没有得选）

分母 = 候选里出现过闪电的 dp（on 臂 n=127；off 臂 n=128）：

| 臂 | `n_cell` 分布（1 / 2 / 3 / 4 种落点） | 只有 1 种落点 | 含闪电的候选条数 |
|---|---|---|---|
| on（`cheap` n=127） | 98 / 24 / 4 / 1 | **77.2%** | 均值 3.10、max 21 |
| off（n=128） | 105 / 21 / 1 / 1 | **82.0%** | 均值 3.06、max 23 |
| on（`deploy` n=24） | 20 / 3 / 1 / 0 | 83.3% | — |

**怎么读**：

* **77–86% 的决策，候选里只有 1 种闪电落点 ⇒ 阶段 2 根本无从改**，覆盖率由阶段 1 决定
  （阶段 2 只是给同一个落点打分，落点必然是它）；
* 剩下 14–23% 有 2–4 种落点（真的在重评），覆盖率 92.6% 里有 7 个改点全部来自这部分；
* **为什么天然只有 1 种**（代码级解释，`unified_cand.py:_positions_for`）：位置游标按形状
  独立推进，第 t 步取 `kth_cell(t)`；一个决策里同一形状往往只被提议 1 次（t=0 = 全体
  argmax）⇒ 所有"含闪电"的形状（`[闪电]`、`[建塔,闪电]`、`[降级,闪电]`…）各自 t=0，
  **都拿同一个落点**。只有某个形状的游标推进到 t≥1 时，才会出现第 2 种落点。
  ⇒ "候选落点只有 1 种"**不是接线缺陷**，而是"阶段 1 只提议了 argmax 那一格"的结构。
* `n_light_cand` 均值 3.1 而 `n_cell` 中位 1 ⇒ **同一落点多条候选**（闪电单独 / 闪电+建塔 /
  闪电+降级…）；所以"含闪电候选很多"不等于"落点有很多种"。

---

## 5. 落点被改掉时，改去了哪 / 是不是更好

`cheap` n=128：**7/94 = 7.4%** 的闪电决策落点 ≠ s1hp argmax。逐条（`--rank-changed`）：

| dp | s1hp argmax | 选中落点 | 来源 | Δ 名次 | Δ(选中)−Δ_max | 阶段 2 分（选中 − 含 argmax 的候选最高分） |
|---|---|---|---|---|---|---|
| seed9000415 r59 p1 | (8,8) | (6,7) | 其它候选落点（Δ 次优） | 2/24 | **−1.0** | +0.0126 |
| seed9000423 r302 p0 | (11,7) | (11,8) | **规则 argmax** | 2/24 | **±0.0（并列）** | +0.0192 |
| seed9000459 r78 p1 | (14,7) | (6,10) | 其它候选落点（Δ 次优） | 2/24 | −1.0 | +0.0261 |
| seed9000475 r39 p1 | (4,7) | (5,7) | 其它候选落点 | 2/24 | **±0.0** | +0.0969 |
| seed9000479 r143 p1 | (10,12) | (11,11) | 其它候选落点 | 4/24 | −1.0 | +0.0039 |
| seed9000518 r128 p1 | (6,10) | (7,7) | 其它候选落点 | 2/24 | **±0.0** | +0.0595 |
| seed9000521 r167 p0 | (7,3) | (7,6) | 其它候选落点 | 2/24 | **±0.0** | +0.0296 |

`deploy` n=24 的 2 个改点（seed9000400 r308 p1、seed9000404 r128 p1）同样：
Delta 名次 2/24、**Δ 差 ±0.0（并列）**、阶段 2 分 +0.0030 / +0.0012。

**结论（按来源分类）**：

* **posnet argmax：0/9** —— 改后落点**从不**退回现役网络落点；
* **规则 argmax：1/9**（且是 Δ 并列的那一格）；
* **"其它候选落点"：8/9** —— 全部来自**阶段 1 用同一张 s1hp Δ 表排出来的第 2/第 4 名**
  （位置游标 t=1/t=3），既不是随机、也不是 posnet；
* **Δ 质量**：**6/9 与 argmax 的 Δhp 完全并列（±0.0）**、3/9 只差 1 HP ⇒
  覆盖率 92.6% **低估**了"落点按 s1hp 生效"的程度，**Δ 最优率 96.8%** 更贴目标；
* **阶段 2 自己的分**：9/9 都高于"含 s1hp argmax 的候选里最高分"（+0.001…+0.097）。
  但幅度很小（`deploy` 档 +0.001/+0.003），**没有 CI**，不能断言"改后真的更好"——
  只能说**阶段 2 认为它更好**，而 s1hp 的 Δ 认为两者并列/略差 1 HP。两个目标函数都只是
  代理指标，**谁更接近真实收益，本诊断判不了**。

---

## 6. off 臂对照（现役落点 = posnet）

| 读数 | `cheap` n=128 | `deploy` n=24 | 说明 |
|---|---|---|---|
| 选了闪电 | 88/128 = 68.8% | 19/24 | 与 on 臂同量级 ⇒ 落点改动**没有**明显改变"放不放闪电" |
| 落点 == **posnet** argmax | 80/88 = **90.9%** | 18/19 = 94.7% | 现役自己也有 **5–9%** 的落点被阶段 2 改掉 |
| 落点 == **规则** argmax | 5/88 = 5.7% | 1/19 = 5.3% | 现役落点远不是规则 |
| 两臂都选闪电的 dp | 74 | 16 | — |
| 其中**落点不同** | 69/74 = **93.2%** | 16/16 = 100% | 干预确实把落点换了 |
| `n_cell` 只有 1 种 | 82.0% | 87.5% | 与 on 臂同构 |

⇒ **off 臂的"阶段 2 覆盖率"（90.9%）与 on 臂（92.6%）几乎一样**：
阶段 2 改落点的比例（现役 9.1% vs s1hp 7.4%）**没有变高**。
所以"覆盖率 <100%"是**阶段 2 的常规行为**（游标给出 2–4 种落点时它会重评），
**不是** s1hp 特有的接线问题。

---

## 7. 判据结论

| 判据 | 实测 | 落在哪 |
|---|---|---|
| 覆盖率 <30% 且候选只有 1 种落点 ⇒ 接线缺陷 | 覆盖率 **92.6% / 93.3%** | ❌ 不成立 |
| 覆盖率 <30% 但候选有多种落点 ⇒ 阶段 2 在重评 | 覆盖率 **≈92%**、候选多种只占 14–23% | ❌ 不成立（作为"稀释主因"） |
| **覆盖率 >70% ⇒ 落点生效了** | **89–93%（三个数据源）**，Δ 最优率 **96.8–100%** | ✅ **成立** |

**结论**：`light_s1hp_ab` 的稀释**不是**"阶段 2 把落点改掉了"。落点几乎完全按 s1hp 生效
（77–86% 的决策里候选只有 s1hp argmax 这一种落点，剩下的也有 93% 覆盖率、97% Δ 最优率）。

**那稀释是什么**（本诊断顺带量到的、比落点更重要的机制）——**曝光**：

1. 候选生成里闪电的合法格掩码是**空的**，除非 `cd_light==0 ∧ coins≥90`
   （`decoder._check_super_weapon_valid`；闪电 `SUPER_WEAPON_STATS` 的 cost=90、cd=35）。
   真 A/B A 臂 **10641 个决策里只有 221 个（2.08%）** 门控开着
   （A 臂 dump 交叉验证：`cd_light==0 ∧ coins≥90` = 14/655 = **2.14%**；
   其中 `cd_light==0` 占 371/655 = 56.6%、`coins≥90` 只占 23/655 = **3.5%**
   ⇒ **绑定的约束是金币**，不是冷却）。
   ⇒ **98% 的决策上，s1hp 这条干预连一次打分都没发生**（A 臂 stderr 里
   `argmax=None` 占 97.9%）。
2. 因此完整搜索里闪电只放 **3.4–3.7 次/座位/局**
   （`collect_v3_full` 192 局共 1298 次闪电决策 = 3.38/座位/局；A/B A 臂 119 次 /
   32 座位-局 = 3.72），而**隔离实验是 13.3 次/座位/局**（只闪电不建塔 ⇒ 金币全存着，
   一有 90 就放）⇒ **能生效的窗口少 ~4 倍**。
3. 隔离实验的 75% 是"闪电**每一次**都由 s1hp 定落点"条件下的效应量；完整搜索里
   同一个落点改动只作用在 1/4 的闪电上，且那些决策的"落点值多少 HP"本身也不同
   （金币被建塔/升级花掉 ⇒ 闪电机会更少、局面更偏"钱不够"的状态）。
   ⇒ 62.5% 与 75% 的差**不需要**用"落点没生效"解释。
4. **座位不对称**（seat0 50% / seat1 75%）与覆盖率**方向相反**（§3.2），
   本诊断不解释它 ⇒ 另查（候选：座位级位置网差异 / 先手后手 / 样本量，见 §8）。

---

## 8. 局限

1. **探针预算 ≠ 部署预算**（最重要）：主样本用 `cheap`（`rollouts=1`、idle），
   只为"能跑动"；`deploy` 档才是 A/B 的参数（`rollouts=64 random/opponent decay(1.0,3.0)`）。
   两者覆盖率 92.6% vs 89.5%，与**真部署**的 93.3% 同量级 ⇒ 本轴对预算不敏感
   （因为 77–86% 的 dp 候选里只有 1 种落点，阶段 2 预算再大也没得选）。
   但"阶段 2 分差 +0.001/+0.003"这类读数**依赖预算**，不能外推。
2. **dp 是挑选的、不是分布抽样**：从 192 局里挑"闪电实际被选中"的决策点（1298 个里抽
   128 个）⇒ 只代表"闪电已经合法且被选中"的条件分布，**不能**用来估计
   "任意决策点上闪电该不该放"。门控曝光（2.08%）是从 A 臂全量 stderr 量的，不受此影响。
3. **collect_v3_full 的 dp 来自现役自对弈**（`AZAI_FLAT_SPARSE_UCB=1` 的采集臂），
   不是 A/B 的 A 臂；不过本诊断只用它当"真局面"，落点读数是在**部署 flat 搜索**上重跑的。
4. **Δ 表是短视代理**（双方 idle、只看 H=32 回合内基地掉血），阶段 2 分也是 16 回合
   rollout 的代理；两者都不等于真实收益 ⇒ "改后是不是更好"只能给"两个代理各自的判断"，
   不能给真值。另外 H=32 的 Δ 在顶部并列很多（6/9 改点与 argmax 并列），
   所以"覆盖率"本身受 `(x,y)` 字典序 tie-break 影响 ⇒ 才另报 Δ 最优率。
5. **A/B A 臂的日志没有 `rule` 字段**（跑的时候还没有 §2.1 的新行）⇒ 真部署那 8 个
   改点的"来源分类"做不了，只能用探针的 9 个改点（`cheap` 7 + `deploy` 2）。
6. **只有 9 个改点** ⇒ 来源分布/Δ 差是描述性的，不做显著性断言。
7. **没跑完整对局**（按纪律）：本次不重跑 A/B，也不测"把门控放开（比如降低闪电门槛 /
   强制存钱）会不会把 75% 拿回来"—— 那是**新实验**（见 §9）。

---

## 9. 下一步（本诊断直接推出的两个实验）

1. **曝光实验**：A/B 里把闪电的**金币门槛**拿掉（例如 `intent_decoding=True` 的掩码，
   或给闪电单独放宽 cost 判断），让门控从 2% 提到隔离实验那种 ~13 次/局 ⇒ 直接检验
   "稀释 = 曝光不足"这条。⚠️ 这会改引擎语义（`can_apply` 仍会拒），要先在探针上对拍。
2. **座位不对称**：seat0 50% / seat1 75% 与覆盖率无关；下一刀查座位级差异
   （位置网在两个座位的 argmax 分布 / 先手后手 / 32 局下 seat0 8W-8L 的 Wilson 区间
   与 seat1 12W-4L 是否真的分得开），已有工具：`probe_light_prior.py`、
   `probe_light_rule_wiring.py` 的按座位读数。

---

## 10. 复现

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"

# ① 零影响（改代码前后各跑一次；本次用 _tmp/s1hp_zi_final.json 当 before）
$env:AZAI_K = "48"; $env:AZAI_CAND_STEPS_TOTAL = "1024"
& $py -u code/test_match/probe_light_s1hp_wiring.py --out _tmp/s1hp_cov_zi_after.json
& $py -u code/test_match/probe_light_s1hp_wiring.py --diff _tmp/s1hp_zi_final.json _tmp/s1hp_cov_zi_after.json

# ② 新 stderr 行（每决策一行）
$env:AZAI_CAND_VERBOSE = "1"
& $py -u code/test_match/probe_light_s1hp_wiring.py --s1hp 32 --out _tmp/s1hp_cov_on32.json 2> _tmp/s1hp_cov_on32_v.log
Select-String -Path _tmp/s1hp_cov_on32_v.log -Pattern "s1hp_cov"

# ③ 覆盖率探针（cheap 主样本 n=128；deploy = A/B 的 flat 参数，n=24 子集）
& $py -u code/test_match/probe_light_s1hp_wiring.py --coverage --n 128 --phase2 cheap `
      --k 48 --steps-total 1024 --h 32 --out _tmp/s1hp_cov_cheap128.json
& $py -u code/test_match/probe_light_s1hp_wiring.py --coverage --n 24 --phase2 deploy `
      --k 48 --steps-total 1024 --h 32 --out _tmp/s1hp_cov_deploy24.json

# ④ 读写数（覆盖率 / 候选落点种数 / 改后来源 / 分座位 / 分规则同异 / off 对照 / Δ 名次）
& $py -u code/test_match/probe_light_s1hp_wiring.py --report-cov `
      _tmp/s1hp_cov_cheap128.json --rank-changed
& $py -u code/test_match/probe_light_s1hp_wiring.py --report-cov `
      _tmp/s1hp_cov_deploy24.json --rank-changed

# ⑤ 真 A/B A 臂 stderr（部署预算；10641 决策）
& $py -u code/test_match/analyze_light_s1hp_ab_coverage.py
```

本次读数（`_tmp/`，未入库）：`s1hp_cov_zi_after.json` / `s1hp_cov_on32.json` /
`s1hp_cov_on32_v.log` / `s1hp_cov_cheap.json`（n=64）/ `s1hp_cov_cheap128.json` /
`s1hp_cov_deploy24.json` / `s1hp_cov_report2.txt` / `s1hp_cov_rank128.txt` /
`s1hp_cov_rank24.txt`。
