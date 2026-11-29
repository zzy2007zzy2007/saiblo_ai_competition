# 闪电落点「现算 Δhp_us@H」（s1hp）接进部署搜索的候选生成 —— 接线 / 零影响对拍 / 冒烟 / 耗时

日期：2026-11-17
上游证据：`docs/lightning_s1hp_vs_rule_20261117.md`（commit `7870ade`/`e1cb6e7`）
代码：`code/my_ai/az_intent/light_s1hp.py`（**单一实现**）+ `code/my_ai/az_intent/unified_cand.py`
（env 分支）+ `code/test_match/lb_lightning_s1hp.py`（臂改成 import 同一个 helper）+
`code/test_match/probe_light_s1hp_wiring.py`（零影响对拍 / 冒烟）

**一句话：把「闪电落点 = 决策时现算的 `Δhp_us@H` 最大格」接进了阶段 1 候选生成，
env-gated（`AZAI_CAND_LIGHT_S1HP=<H>`，**空 = 关**，默认关）⇒ 不设 env 时同一批 dp 的
`action_map / bundles / scores / chosen / root_value` **逐位不变（11/11 dp、9 个严格字段 0 差异）**；
打开后闪电落点确实换了（argmax 变化 11/11 dp、选中束落点变化 8/8 dp）、候选 `can_apply` 全过
（0/824 拒绝）、单决策 s1hp 耗时 **mean 118.1 / p50 127.1 / p95 162.2 / max 166.4 ms**
（11 dp、24 个 clone/决策）。好坏不下结论 —— 那要等镜像 A/B（父会话跑）。**

> ⚠️ 本文只报**接线与读数**。上游 n=256 的 A/B 是「只闪电不建塔」的**纯前向臂**对比；
> 接进搜索后落点会改变阶段 1 分 ⇒ 改变 top-k ⇒ 阶段 2 重评，落点优势能不能活到最终选中
> **只能靠真对局 A/B 判**（§9 的局限 3 就是这条）。

---

## 1. 为什么接这条轴（与 `light_rule` 那次的区别）

上游真对局 A/B（n=256，只闪电不建塔、唯一差异 = 落点）：

| 臂 | 胜率 | Wilson 95%CI | Δhp(A−B) 配对 | 单决策耗时 |
|---|---|---|---|---|
| A = `s1hp32`（clone → 双方 idle 推进 32 回合 → Δhp 最大格） | **75.0%** | [69.4%, 79.9%] | **+7.00 ± 0.78 HP** | 70.1 ms |
| B = 规则（半径 3 内敌蚁最多格） | 24.9% | — | — | ~0 |
| 参照：`s1hp32` vs `s1hp8` | 81.2% | [76.0%, 85.6%] | +9.77 ± 0.97 | — |

两条落点轴的关系（**别混**）：

* `AZAI_CAND_LIGHT_RULE=1`（`docs/light_rule_wiring_20261117.md`）= 上游 B 臂（**规则**，0 成本）；
* `AZAI_CAND_LIGHT_S1HP=<H>`（本文）= 上游 A 臂（**现算 rollout**，贵 ~100 ms/决策，但上游赢 75%）。
* 两者**都只换类 17 的 `_ClassCells.vals`**（格分值），候选格集合 `xs/ys` 一个都不动。
  两个 env 同时开时 **s1hp 分支后执行 ⇒ 覆盖 light_rule**（代码上就是两个独立的 `if`，后者写 `vals`）。

## 2. 接线点

### 2.1 先抽成单一实现（`light_s1hp.py`）

原来打分逻辑长在 `code/test_match/lb_lightning_s1hp.py` 里（harness 专用）。现在**一份代码两处用**：

| 文件 | 角色 |
|---|---|
| `code/my_ai/az_intent/light_s1hp.py` | **唯一实现**：`enemy_count_grid`（半径内敌蚁数网格）/ `rollout_hp_us`（clone + idle 推进 H）/ `score_cells_s1hp_with_meta`（预筛 top-K + 逐候选 CRN 配对 Δhp）/ `score_cells_s1hp`（纯函数版，只要 `{(x,y): Δ}`）/ `argmax_cell` |
| `code/test_match/lb_lightning_s1hp.py` | A/B 臂的**壳**：`choose_cell` = `score_cells_s1hp_with_meta` + `C.pick_best_cell`；`enemy_count_grid` / `rollout_hp_us` 直接从 helper import（`lb_lightning_s1hp_ab.py` / `lb_lightning_s1hp_sweep.py` 的 `s1.make_arm` 接口不变） |
| `code/my_ai/az_intent/unified_cand.py` | 部署搜索的阶段 1 候选生成（只换 `vals`） |

为什么半径不再硬编码：helper 用 `lightning_radius()` = `SUPER_WEAPON_STATS[LIGHTNING_STORM].attack_range`
（当前 = 3）。`lb_lightning_s1hp.py --verify` 在 30 个真局面、720 次标量抽查上断言
向量化网格 ≡ `C.enemy_ants_in_range` / 规则臂 `scores`，**mismatch = 0**（重构后复跑，读数与重构前一致）。

### 2.2 `unified_cand.py` 的改动点

| 位置 | 作用 | 改动 |
|---|---|---|
| `unified_cand.py:66` | `from my_ai.az_intent.light_s1hp import score_cells_s1hp_with_meta` | **新增**（顶层 import，helper 本身只依赖 numpy，无环） |
| `unified_cand.py:454-469` | 构造参数 `light_s1hp_h`（默认 `0` = 关）/ `light_s1hp_topk`（默认 24）+ 口径注释 | 新增 |
| `unified_cand.py:502-511` | `_reset_state`：`light_s1hp_argmax` + `self.light_s1hp` 读数 dict（默认全 None/0） | 新增 |
| `unified_cand.py:553-596` | **唯一落点接线点**（`_reset_decision` 里构造 `cells[ch]` 的地方）：`if self.light_s1hp_h > 0 and ch == 17:` ⇒ `vals = Δhp`（非候选 = `-inf`）+ 400 ms warning | **改这里** |
| `unified_cand.py:310-333` | `_s1hp_stat_fields()`：把读数摊成 `last_stats` 的 7 个 key | 新增 |
| `unified_cand.py:992-993`、`1280-1283` | `last_stats`（空池早退 + 正常路径）各加 7 个字段（恒存在） | 新增 |
| `unified_cand.py:1397-1401` | env 读取：`AZAI_CAND_LIGHT_S1HP` / `AZAI_CAND_LIGHT_S1HP_TOPK`（在 `make_unified_searcher_class`） | 新增 |
| `unified_cand.py:1445-1450` | `[unified] engine=flat ...` 行末尾多 ` light_s1hp=32(topk=24)`（A/B 日志能确认这一臂开没开） | 新增 |
| `unified_cand.py:1326-1332` | verbose 的 `[cand] gen ...` 末尾多 ` 闪电s1hp落点=32(posnet..→s1hp.. 改动.. 打分24格 ..ms)` | 新增 |
| `unified_cand.py:1650-1660`、`1687-1696` | `last_cand_stats["light_chosen_s1hp"]`（本决策选中束的落点是否 == s1hp argmax）+ verbose 一行 | 新增 |
| `unified_cand.py:187-190` | `_ClassCells.kth_cell` 的 docstring 补一句 s1hp 的语义 | 注释 |

**下游一行没改**（所以"只换落点值"是**结构**保证的，不是约定保证的）：
`_ClassCells.argmax_cell`（并列按 `(x,y)` 字典序）/ `kth_cell`（第 k 名）/
`_positions_for`（位置游标）/ `_shape_pin_topk` / `_decode_group` / `_emit` / 阶段 2 的
`FlatRolloutGreedy.search()` 全部自动继承新的 `vals`。

### 2.3 搜索里的 `state` 是什么（能不能 clone / advance）

`UnifiedCandFlatSearch._expand` 拿到的 `node.state` 来自 `FlatRolloutGreedy.search()` 的
`root = BundleNode(state=state.clone(), ...)`，也就是 **`GameStateFacade`（pybind C++）的 clone**。
它与 harness（`code/test_match/lb_lightning_common.new_state`）用的是**同一个类** ⇒
`clone / apply_operation_list / advance_round / can_apply_operation / bases / ants` 全部同一套 API。
helper 只用这 6 个成员，因此 harness 与搜索**逐位同源**。

三个硬约束（都在代码里）：

1. **绝不在主状态上推进**：helper 里只有 `state.clone()` 的副本被 `apply/advance`
   （`unified_cand` 传进去的是 `self.state` = root 的 clone，也只读）；
2. **不调 `set_rng_state` / `consume_rng`**（`docs/engine_rng_survey.md:441-443`）：
   HOLD 基线与每个候选都从**同一个 clone 起点**出发 ⇒ 天然 CRN 配对；
   "clone rollout 不污染主状态 RNG"在 `docs/lightning_s1hp_vs_rule_20261117.md` §2.1 已实测
   （seed 41000/41001 逐字相同；`--workers 2` 重跑逐位复现）；
3. **每决策只在闪电门控开着时算**：接线点在 `if not bool(self.pmask[ch].any()): continue`
   之后，`pmask[17]` 非空 ⟺ `cd_light == 0 ∧ coins ≥ 90`（`make_position_masks(..., intent_decoding=False)`）
   ⇒ 放不出闪电的决策**一次 clone 都不做**。

## 3. 零影响对拍（不设 env ⇒ 逐位不变）

### 3.1 框架

`code/test_match/probe_light_s1hp_wiring.py`：**直接 import** `probe_light_rule_wiring.py` 的
对拍框架（`DPS` / `_load_dp_states` / `_one_dp` / `_stats` / `_digest` / `STRICT_KEYS`，不复制口径），
走同一条部署装配路径（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` + `AZAI_CAND_MODE=unified`
= `UnifiedCandFlatSearch`），在 **11 个真对局 dp** 上跑 `search()`，dump 成 JSON
（浮点用 `float.hex()` ⇒ 字符串逐位可比）。

**严格判据 = `STRICT_KEYS`（9 个字段，与 light_rule 那条轴**同一套**）**：
`action_map` 摘要、候选 `bundles`、每条候选的阶段 2 分 `scores`、`chosen_index`、`chosen_bundle`、
`root_value`、闪电合法格数 / 格集合 sha / 格**分值** sha。

### 3.2 读数（改动前后各跑一次，两次都不设 env）

配置：`AZAI_K=48`、`AZAI_CAND_STEPS_TOTAL=1024`（= 部署宽度的候选）、`AZAI_FLAT_ROLLOUTS=1
horizon=16`、`rollout_mode=idle`、`AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt`。

```
seed=9000000 r=116/128/163/165/219/223/224/264/266/267/307（p=0/0/1/0/0/0/1/1/0/0/0）
严格 9 字段：11/11 dp 差异 0 个        ← ✅ 零影响
信息性差异：无（新字段只在 env 开时才非 None；`p1_ms`/`ms` 计时噪声不在严格集合里）
```

**这个对拍是"有牙齿"的**：同一批 dp、同一套严格字段，只把 `AZAI_CAND_LIGHT_S1HP=32` 打开，
严格集合上就有 **47 个字段变化**（11 dp：`bundles` 10 dp、`chosen_bundle` 8 dp、`root_value` 8 dp、
`scores` 10 dp、`light_vals_sha` 11 dp）⇒ dump 看得见改动的，不是"dump 太钝"。

### 3.3 附带的两条回归（都在同一批 dp 上）

| 回归 | 读数 |
|---|---|
| **harness 抽 helper 前后**（旧实现 = `git show HEAD:code/test_match/lb_lightning_s1hp.py` 存成 `_tmp/s1hp_ref_impl.py`，新实现 = import helper）：两个 `S1HpArm(32,24)` 在同一局面 clone 上 `choose_cell` | **选中格 11/11 逐位相同**；`snapshot()` 里除计时外**全部**统计（`n_dec/n_scored_cand/apply_fail/n_same_rule/n_tie_max/n_tie_all/d_mean/d_sd/d_min/d_max/d_best_mean/d_nonzero/d_n`）**11/11 逐位相同** |
| **`light_rule` 路径未受影响**：`probe_light_rule_wiring.py --rule`（K=48/1024）改动前的 dump vs 改动后 | 严格 9 字段 **11/11 dp 差异 0**（只有 `p1_ms` 计时噪声） |
| **A/B 驱动 `lb_lightning_s1hp_ab.py --selftest`**（重构后复跑，12.9 s） | `decisions 2020 / fired 56 / same8 12 / same32 8 / diff_8_32 46 / illegal 0 / reject 0 / apply_fail 0` —— 与上游文档 §2.4 记的**逐项相同**（`same_rate` 21.4% / 14.3%、"46/56 次 H=8 与 H=32 不同"）；`ms_mean` 20.8 / 75.0（上游 19.3 / 70.0，差的是机器负载） |

## 4. 开启后的冒烟（`AZAI_CAND_LIGHT_S1HP=32`，11 个真 dp）

11 个 dp 都是**闪电门控开着**的真决策点：每 dp 271 个闪电合法格、24 个候选被 clone 打分
（预筛 top-K=24，全部 `can_apply` 通过 ⇒ `apply_fail=0`）。

### 4.1 落点确实换了

| 读数 | 值 |
|---|---|
| s1hp argmax ≠ posnet argmax 的 dp | **11/11** |
| **选中束**的闪电落点变化的 dp（配对：至少一臂选中了闪电） | **8/8** |
| 候选集 `bundles` 有变化的 dp | **10/11** |
| **选中动作** `chosen_bundle` 有变化的 dp | **8/11** |
| `root_value` 有变化的 dp | 8/11（信息） |
| `light_s1hp_changed` 与 `(argmax ≠ posnet argmax)` 自洽 | 11/11 |
| 进 top-k 的闪电候选条数 | off 18 → on **19** |

补充一条**直接证据**：那 47 个严格字段差异里 **`light_cells_sha` / `light_n_cells` 一次都没变**
（只有 `light_vals_sha` 变）⇒ 闪电的**合法格集合 `xs/ys` 一格都没动**，变的自始至终只是"哪一格排第一/第 k 名"。

选中动作对照（`[op_type,arg0,arg1]`，`21` = 闪电；`11` = 建塔、`12` = 升级、`13` = 降级、`23` = HOLD）：

| dp | off（现役 posnet 落点） | on（s1hp 落点） |
|---|---|---|
| r116/p0 | `[[11,7,8]]` | 同（该 dp 落点不是决定项） |
| r128/p0 | `[[12,19,1]]` | 同 |
| r163/p1 | `[[12,25,4]]`（升级） | `[[21,11,7]]`（纯闪电） |
| r165/p0 | `[[13,32,-1],[21,11,13]]` | `[[12,32,4]]`（升级） |
| r219/p0 | `[[11,6,14],[11,5,7],[13,50,-1]]` | `[[21,3,12]]`（纯闪电） |
| r223/p0 | `[[11,4,16],[13,50,-1],[21,7,13]]` | `[[11,6,11],[13,50,-1],[21,5,13]]` |
| r224/p1 | `[[11,12,9],[13,25,-1],[21,6,9]]` | `[[11,12,9],[13,25,-1],[21,8,8]]` |
| r264/p1 | `[[11,9,16],[13,70,-1],[21,6,12]]` | `[[21,12,10]]`（纯闪电） |
| r266/p0 | `[[11,4,3],[11,6,4]]` | 同 |
| r267/p0 | `[[11,4,3],[13,85,-1],[21,8,5]]` | `[[13,85,-1],[21,7,3]]` |
| r307/p0 | `[[11,4,16],[23,12,17]]` | `[[13,103,-1],[21,4,11]]` |

⇒ s1hp **不只是"把闪电挪个格子"**：它也会改变"这回合该不该放闪电 / 该不该先建塔"
（r163 从升级变纯闪电、r219 从建塔+降级变纯闪电、r165 从降级+闪电变升级）。
**方向是好是坏本文不判。**

### 4.2 单一实现是真的"同一份"（跨路径对拍）

在同样这 11 个 dp 上，**harness 臂**（`S1HpArm(32,24).choose_cell`，输入掩码 =
`make_position_masks(..., intent_decoding=True)[17]`）选出的格 vs **部署搜索**（输入掩码 =
`intent_decoding=False[17]`）的 `light_s1hp_argmax`：

```
harness (5,10) (8,7) (11,7) (0,8) (3,12) (5,13) (8,8) (12,9) (6,6) (7,3) (4,11)
search  (5,10) (8,7) (11,7) (0,8) (3,12) (5,13) (8,8) (12,9) (6,6) (7,3) (4,11)
⇒ mismatch = 0 / 11
```

（两个掩码在门控开着时是同一个集合 = 271 个非 VOID 格 ⇒ 预筛、Δ 表、并列 tie-break 全同。）

### 4.3 合法性

| 读数 | 值 |
|---|---|
| 候选 op 逐条 `can_apply_operation`（按束内顺序、空 pending 起） | **824 条 / 0 拒绝** |
| clone 上 `can_apply` 失败（helper `meta.apply_fail`） | **0**（11 dp × 24 候选 = 264 次 clone 试落） |
| 闪电候选落点越界（不在闪电合法格里） | 0 |
| **其它类（≠17）的 `cells[ch].vals` == `action_map[ch]`（逐位）** | **0 个通道不一致**（11 dp × 18–19 个通道 = **208 个通道-格集**，另跑一次 K=16/`steps_total=192` 的便宜配置） |

### 4.4 单决策耗时（本次唯一"贵"的地方）

| 读数（11 dp，H=32，topk=24） | 值 |
|---|---|
| **s1hp 单决策耗时**（`light_s1hp_ms`，包住 helper 整段） | **mean 118.1 / p50 127.1 / p95 162.2 / max 166.4 / min 41.6 ms** |
| 每决策打分候选数（= clone 次数） | 24（= 预筛 top-K） |
| 预筛（网格 + lexsort）占比 | **0.13–0.16 ms**（helper `meta.t_pre_ms`） |
| 独立口径交叉验证：harness 臂在同一批 dp 上的 `t_ms_mean` | 76–136 ms（mean ≈ 99） |
| 上游 A/B 真对局读数（同 H、完整对局） | 70.1 ms（p50 72.0 / p95 79.7 / max 124.5） |
| **耗时保护**：H=128 实测（应触发 warning） | 464–469 ms ⇒ 打出 `[cand] ⚠️ 闪电 s1hp 单决策耗时 469 ms > 400 ms ... —— 只报警，不改行为`，搜索照常返回 |

> 本文的 118 ms 比上游的 70 ms 高：① 探针跑的是**中后期局面**（蚂蚁/塔更多 ⇒ clone 更大）；
> ② 跑这批读数时**机器上还有别的实验在跑**（父会话的采集/训练）。同批 dp 上 harness 的独立读数
> 76–136 ms 说明这就是量级，不是接线开销。**空载按上游 70 ms 估**。

**每局增量的口径（重要）**：s1hp 只在「闪电门控开着」的决策点算。上游那个 A/B（完整真对局、
full-width 决策）里 `gate_open` = **13.3 次/局/座位**（= 闪电次数，转换率 100%）⇒
每局每座位增量 ≈ 13.3 × 70 ms ≈ **0.93 s**（空载）/ 13.3 × 118 ms ≈ **1.6 s**（本机满载读数）。
参照：不跑 rollout 的 `net` vs `rule` 那种局是 229 ms/局 ⇒ 这是把一局从 ~0.23 s 拉到 ~1.2–1.8 s。
**没有测协议时限**（本次只测离线决策点），接进正式对局前要单独核一次。

### 4.5 Δ 表的形状（为什么"落点变化率 11/11"可信）

同一批 dp、H=32、topk=24 的完整 Δ 表（降序，单位 HP）：

| dp | HOLD hp@32 | Δ（24 个候选，降序） |
|---|---|---|
| r116/p0 | 28 | 3, 2×5, 1×11, 0×6 |
| r128/p0 | 26 | 4, 3×8, 2×2, 1×5, 0×5, −1 |
| r163/p1 | 20 | 7, 6, 5×3, 4×2, 3×13, 2×2 |
| r165/p0 | 21 | 4×5, 3×11, 1×5, 0×3 |
| r219/p0 | 4 | 7×2, 6, 5×9, 4×10, 3×5, 2 |
| r223/p0 | 3 | 7×3, 6×2, 5×9, 4×9, 2×3 |
| r224/p1 | 13 | 6, 5×5, 4, 3×7, 2×11, 1×2 |
| r264/p1 | 9 | 9, 8×4, 7×4, 6×5, 5×3, 4×4, 3×4 |
| r266/p0 | 0 | 5×2, 4×7, 3×4, 2×6, 1×4, 0 |
| r267/p0 | 0 | 6×2, 4×3, 3, 2×18 |
| r307/p0 | 0 | **0×24（完全无信息）** |

两条要记住的结构：

1. **最大 Δ 并列 5/11 dp**（r165/r219/r223/r266/r267）⇒ 这 5 个决策是 `(x,y)` 字典序在定落点
   （与上游 H=32 的"66% 决策最大 Δ 并列"同向）。tie-break 没扫（上游 §6 局限 4 同）。
2. **`hold_hp = 0` 不等于"无信息"**：r266/r267 的 HOLD 世界 32 回合内基地就空血了，但**落闪电能
   救回 5–6 HP**（Δ = hp_with_lightning − 0）—— 这正是该目标函数最想抓的情形；
   而 **r307 是 24 个候选全 0**（放哪都救不回来）⇒ 目标在该决策上无区分度，
   argmax 退化成"预筛第 0 名 = 规则 argmax"。**这解释了 `light_s1hp_changed` 为什么不是 11/11 全变**
   （那次恰好也变了，因为 posnet argmax ≠ 规则 argmax）—— 但"全 0 ⇒ 退化成规则"这条退化
   是这次接线的**真实**行为，别把"变化率"当成"信息量"。

## 5. 统计字段（给 A/B 读日志用）

`UnifiedCandidateGen.last_stats`（每决策；`AZAI_CAND_VERBOSE=1` 时会打 `[cand] gen ...`）：

| 字段 | 含义 | 默认（关） |
|---|---|---|
| `light_s1hp_h` | 本次决策用的 H | `0` |
| `light_s1hp_ms` | 本决策 s1hp 打分墙钟（ms） | `None` |
| `light_s1hp_argmax` | Δhp 最大的格 `[x,y]`（并列 ⇒ `(x,y)` 最小） | `None` |
| `light_s1hp_changed` | 该 argmax 是否 ≠ posnet argmax（`0/1`） | `0` |
| `light_s1hp_n_scored` | 实际克隆打分的候选数 | `0` |
| `light_s1hp_hold_hp` | HOLD 基线 `hp_us@H` | `None` |
| `light_s1hp_apply_fail` | clone 上 `can_apply` 失败的候选数 | `0` |

`UnifiedCandFlatSearch.last_cand_stats` 另有决策级覆盖率 `light_chosen_s1hp`
（`-1` = 本决策没选闪电；`0/1` = 选了闪电，落点 ≠ / == s1hp argmax）。

日志里怎么确认这一臂开没开：

* `[unified] engine=flat ... light_s1hp=32(topk=24)`（无条件打，`AZAI_CAND_VERBOSE` 不用开）；
* `[cand] gen ... 闪电s1hp落点=32(posnet(..)→s1hp(..) 改动1 打分24格 127ms)`（verbose 才打）；
* `[cand] 闪电s1hp落点=32(topk=24) argmax=(..) posnet=(..) 改动=1 打分=24格 耗时=127.1ms 选中同s1hp=1`（verbose 才打）；
* `[cand] s1hp_cov gate=1 chosen=1 argmax=(..) pos=(..) rule=(..) hit_pos=0 hit_rule=0 n_light_cand=2 n_cell=1 cells=[..]`
  （verbose 才打；2026-11-17 补的**决策级覆盖率**行：`gate` = 本决策闪电门控开没开、
  `n_cell` = 候选里**不同落点种数**。读数见 `docs/light_s1hp_coverage_diagnosis_20261117.md`）；
* 单决策 > 400 ms ⇒ **无条件**一条 warning（不用 verbose）。

## 6. 怎么开 / 怎么回滚

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"

# 开（只在 AZAI_CAND_MODE=unified + AZAI_SEARCH=flat 下有效；H 自选，上游只读了 8/32）
$env:AZAI_CAND_LIGHT_S1HP = "32"

# 预筛候选数（可不设，默认 24 = 上游 / harness 的默认）
$env:AZAI_CAND_LIGHT_S1HP_TOPK = "24"

# 回滚：删环境变量即可（代码里默认 h=0 ⇒ 那一段 if 一行都不执行）
Remove-Item Env:\AZAI_CAND_LIGHT_S1HP
Remove-Item Env:\AZAI_CAND_LIGHT_S1HP_TOPK
```

代码层等价开关：`UnifiedCandidateGen(light_s1hp_h=32, light_s1hp_topk=24)`
（构造参数，env 只是它的默认值来源）。**没有全局状态 / 没改引擎 / 没新建 pyd**；
`Ant-Game/`、`code/test_match/` 里已有的 A/B 驱动一行未改（新增的只有探针脚本）。

## 7. 局限（别把本文读成"更好"）

1. **没跑镜像 A/B**。本文只证明"接线正确 + 默认零影响 + 落点确实换了 + 候选合法 + 耗时量级"。
   好坏必须由 `ab_search_modes.py --paired-sides` 判（A = 开 env，B = 现役）。
2. **H 没定**。上游只读了 H ∈ {8, 32}：H=8 输给规则（29.3%），H=32 赢（75.0%）——
   **H 是唯一被证明有效的旋钮**（H 扫描另在做）。本 env 直接拿 H 当参数（默认关），
   没有替用户选 H；接进部署前必须等 H 扫描的结论，否则可能在用一个"错的 H"。
3. **搜索里阶段 2 可能修正落点**（本文最重要的局限）：上游 A/B 是"落点直接下发"；
   这里落点只影响**阶段 1 的 `vals`** ⇒ 影响游标提议顺序 / top-k 排序 ⇒ 阶段 2 的 flat rollout
   会**重新打分**，最终选中未必是 s1hp argmax 那一格（冒烟里 r264 的 `light_s1hp_argmax=[12,9]`
   但选中束落点是 `[12,10]`）。**所以上游 75% 的效应量不能直接搬到这里**。
4. **dp 只有 11 个**（seed 9000000 的 11 个回合），且都是 `collect_v2_s1` 里**现役 AI 走到**的局面
   ⇒ 只代表"现役会遇到的闪电决策点"，不是分布上的无偏抽样。变化率（11/11、8/8）只能当
   "接线是活的"的证据，不能当 A/B 的预期效应量。
5. **探针配置不是部署配置**：`AZAI_FLAT_ROLLOUTS=1 / horizon=16 / eval=net`，
   阶段 2 预算远小于部署 ⇒ §4.1 的"选中动作变化 8/11"不能外推成"实战里 73% 的决策会变"。
6. **只接了 unified 路径**：`AZAI_CAND_MODE=pin`（桥接默认）仍按 `action_map[17]` 取格
   ⇒ 这个 env 在 pin 模式下**静默失效**（与 `light_rule` 同）。
7. **只作用于闪电类（17）**。建塔/升级/18-20/21-22 仍走 posnet —— 本次直接测过：s1hp 开着时
   11 dp、**208 个其它通道-格集**的 `cells[ch].vals` 与 `action_map[ch]` **逐位相同（0 个不一致）**。
8. **目标是短视且有偏的**：双方 idle、只看 H 回合内基地掉血 ⇒ 忽略 H 之后的收益
   （上游 §6 局限 2/3）。§4.5 的 r307（24 个候选全 0）就是"该目标在这个决策上没有信息"的实测。
9. **耗时是线性的、且是本轴唯一的成本**：24 个 clone × H 回合/决策 ≈ 0.93–1.6 s/局/座位；
   H 加倍 ⇒ 时间加倍（H=128 实测 464–469 ms/决策，已越过 400 ms 阈值）。
   **没测协议时限**。
10. **并列率很高**（5/11 dp 的最大 Δ 并列）⇒ `(x,y)` 字典序在真参与决策；换 tie-break 结论可能变。

## 8. 复现

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:AZAI_K = "48"; $env:AZAI_CAND_STEPS_TOTAL = "1024"     # 部署宽度的候选

# ① 零影响：改动前后各跑一次（改动前用 git stash push -- code/my_ai/az_intent/unified_cand.py）
& $py -u code/test_match/probe_light_s1hp_wiring.py --out _tmp/s1hp_zi_before.json
& $py -u code/test_match/probe_light_s1hp_wiring.py --out _tmp/s1hp_zi_after.json
& $py -u code/test_match/probe_light_s1hp_wiring.py --diff _tmp/s1hp_zi_before.json _tmp/s1hp_zi_after.json

# ② 接线是活的（只翻 env）
& $py -u code/test_match/probe_light_s1hp_wiring.py --s1hp 32 --out _tmp/s1hp_on32.json
& $py -u code/test_match/probe_light_s1hp_wiring.py --diff _tmp/s1hp_zi_after.json _tmp/s1hp_on32.json --expect-diff

# ③ 冒烟读数（落点变化率 / 耗时 / can_apply / light_s1hp_changed；配对读 off↔on）
& $py -u code/test_match/probe_light_s1hp_wiring.py --report _tmp/s1hp_zi_after.json _tmp/s1hp_on32.json

# ④ harness 抽 helper 的逐位对拍（旧实现从 git 里取）
cmd /c "git show HEAD:code/test_match/lb_lightning_s1hp.py > _tmp\s1hp_ref_impl.py"
& $py -u _tmp/probe_s1hp_refactor.py

# ⑤ 自检（网格 ≡ 引擎口径）
& $py -u code/test_match/lb_lightning_s1hp.py --verify --h=32
```

本次读数（`_tmp/`，未入库）：`s1hp_zi_before.json` / `s1hp_zi_after.json` / `s1hp_on32.json` /
`lrz_k48_on3.json`（light_rule 回归）/ `s1hp_refactor_diff.json`。

## 9. 下一步（A/B 由父会话启动）

镜像 A/B 的建议口径（本轴只改一个变量）：

```
A 臂（挑战）= 部署 BASE + AZAI_CAND_MODE=unified + AZAI_CAND_LIGHT_S1HP=<H>
B 臂（对照）= 部署 BASE + AZAI_CAND_MODE=unified
```

* 跑之前先确认 **`AZAI_CAND_MODE=unified` + `AZAI_SEARCH=flat`**（否则 env 静默失效，A 臂 = B 臂）；
* 跑完先查 A 臂 stderr 有没有 `light_s1hp=<H>(topk=24)` 那一段，再判胜负（座位约定 A = 被测试臂）；
* 读法：A 胜率 > 50%（Wilson CI 下界 > 50% 更好）、Δhp(A−B) > 0 为正 = s1hp 落点更好；
* 顺带能读的行：`light_s1hp_changed`（落点是否真被改）、`light_chosen_s1hp`（实际落点覆盖率）、
  `light_s1hp_ms`（每决策耗时）、`light_s1hp_hold_hp`（HOLD 基线，`0` ⇒ 该决策可能是退化决策）。
* ⚠️ **先等 H 扫描的结论**，否则 A 臂可能在用一个"错的 H"（H=8 是明确的反例）。
