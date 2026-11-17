# 建塔落点「现算 Δhp@H」（`build_s1hp`）接进部署搜索的候选生成 —— 接线 / 零影响对拍 / 冒烟 / 耗时

日期：2026-11-17
上游证据：`docs/build_s1hp_vs_rule_20261117.md`（commit `d3417c2`/`be12316`）
代码：`code/my_ai/az_intent/unified_cand.py`（env 分支）+ `code/my_ai/az_intent/light_s1hp.py`
（**单一实现**，加了两个**默认不变**的参数）+ `code/test_match/probe_build_s1hp_wiring.py`
（零影响对拍 / 配对读数 / 独立复算冒烟）
套路来源：闪电版 `docs/light_s1hp_wiring_20261117.md` + 建塔规则版
`docs/build_rule_wiring_20261117.md`（**与两者完全同构**，只是换了类号、落子 op 和分值来源）

**一句话：已把「建塔落点 = 决策时现算的 `Δhp_us@H` 最大格」接进阶段 1 候选生成，
env-gated（`AZAI_CAND_BUILD_S1HP=<H>`，**空 = 关**，默认关）⇒ 不设 env 时同一批 dp 的
`action_map / bundles / scores / chosen / root_value / build_cells_sha` **逐位不变（11/11 dp、
9 个严格字段 0 差异）**；打开后建塔落点确实换了（Δhp argmax 变化 **11/11 dp**、选中束落点变化
**6/9 dp**）、候选 `can_apply` 全过（**0/602 拒绝**）、单决策 **151.5 ms**（mean，31.6 个候选 ×
32 回合 clone-rollout）。好坏不下结论 —— 那要等镜像 A/B（父会话跑）。**

> ⚠️ 上游 n=128/组 的 A/B 是「只建塔 + HOLD」的**纯前向**臂对比（唯一差异 = 落点）；
> 接进搜索后落点只影响**阶段 1 的 `vals`** ⇒ 改游标提议顺序 / top-k 排序 ⇒ 阶段 2 的 flat rollout
> 会**重新打分**，落点优势能不能活到最终选中**只能靠真对局 A/B 判**（§8 局限 3）。

---

## 1. 为什么接这条轴

上游真对局 A/B（n=128/组、paired sides，只建塔 + HOLD、唯一差异 = 落点；A = 挑战臂）：

| 组 | A 胜率 | Wilson 95%CI | Δhp(A−B) 配对 | 单决策 |
|---|---|---|---|---|
| **`bs1hp32` vs `rule`（战略序首个合法格）** | **83.6%** | [76.2, 89.0] | **+4.45 ± 0.98** | 169 ms |
| **`bs1hp32` vs `e3`（同一标签训出来的网）** | **92.2%** | [86.2, 95.7] | **+7.47 ± 0.88** | 164 ms |
| `bs1hp64` vs `rule` | 66.4% | [57.9, 74.0] | +2.02 ± 1.10 | 273 ms |
| `bs1hp32K8` vs `rule` | 66.4% | [57.9, 74.0] | +2.19 ± 0.99 | 1400 ms |
| 参照：`e3` vs `rule`（训练成网） | 41.0% | [35.2, 47.1] | −1.24 ± 0.64 | — |

三条读数定住了这次接线的选择：

1. **同一个标签，"训练成网" 41.0% vs "决策时现算" 83.6%**（差 42.6 pt）⇒ 部署要选**现算**；
2. **H=64 明显更差**（83.6% → 66.4%，机制 = HOLD rollout 撞终局被截断）、**K=8 也更差**
   （单流噪声在候选间是共模的，K>1 平均掉的是真信号）⇒ **只接 K=1、H 由 env 指定（推荐 32）**；
3. **候选 = 全部合法建塔格（31.5 个/决策），不需要预筛**（闪电那套"半径内敌蚁数 top-K"是给
   271 个候选设计的；建塔用它会引入无关排序，且规则的对照臂是**战略序**不是敌蚁数）。

两条"建塔落点"轴的关系（**别混**）：

* `AZAI_CAND_BUILD_RULE=1`（`docs/build_rule_wiring_20261117.md`）= 上游的 **`rule` 臂**（战略序，0 成本）；
* `AZAI_CAND_BUILD_S1HP=<H>`（本文）= 上游的 **`bs1hp` 臂**（现算 rollout，贵 ~150 ms/决策，上游赢 83.6%）；
* 两者**都只换类 0 的 `_ClassCells.vals`**，候选格集合 `xs/ys` 一个都不动。
  两个 env 同时开 ⇒ **`build_s1hp` 优先**（`build_rule` 的分支不执行，见 §2.3）。

## 2. 接线点

### 2.1 先让"单一实现"能服务建塔（`light_s1hp.py`，**默认行为逐位不变**）

原来 `score_cells_s1hp_with_meta` 硬编码"落子 = 闪电 op 21"+"半径内敌蚁数预筛 top-K"。
这次**不写第二份 Δhp 机制**，只给那一份实现加两个**带默认值**的参数：

| 位置 | 新增 | 默认 | 作用 |
|---|---|---|---|
| `light_s1hp.py:70` | `make_build_op(x, y)` | — | `Operation(BUILD_TOWER=11, x, y)`；与 `lb_build_common.make_build_op` 同一表达式 |
| `light_s1hp.py:157-159` | `score_cells_s1hp_with_meta(..., make_op=None, prescreen=True)` | `None` / `True` | `make_op=None` ⇒ `make_lightning_op`（闪电 op 21，**行为不变**）；`prescreen=True` ⇒ 原"敌蚁数 top-K"分支（**行为不变**） |
| `light_s1hp.py:207-221` | `prescreen=False` 分支 | — | 候选 = **全部合法格**，顺序 = `np.nonzero` 的 `(x,y)` 字典序；**连 `enemy_count_grid` 都不算**（省一次网格） |
| `light_s1hp.py:245-247` | `score_cells_s1hp(..., make_op=None, prescreen=True)` | 同 | 纯函数版原样透传 |

`rollout_hp_us` / `rollout_hp_us_after` / `argmax_cell` **一行没改**（还是那一份 clone → 落子 →
双方 idle 推进 H → 读 `hp_us` 的循环；`enemy_count_grid` 只在 `prescreen=True` 时走）。

**闪电侧没被伤到的证据**：默认参数下走的是原来的两个分支 ⇒ 逐位不变；
`lb_lightning_s1hp.py --verify` 复跑 **`mismatch = 0`（6 局面 / 720 格标量对拍）**，与
`docs/light_s1hp_wiring_20261117.md` §2.1 记的读数一致。

### 2.2 `unified_cand.py` 的改动点（行号 = 本次 commit）

| 位置 | 作用 | 改动 |
|---|---|---|
| `unified_cand.py:68` | `from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp_with_meta` | 多 import 一个 `make_build_op` |
| `unified_cand.py:395-415` | `_build_s1hp_stat_fields()`：读数摊成 `last_stats` 的 7 个 key（与闪电版同构，前缀 `build_s1hp_`） | 新增 |
| `unified_cand.py:447` | 构造参数 `build_s1hp_h: int = 0`（**默认 0 = 关**） | 新增 |
| `unified_cand.py:584-591` | `self.build_s1hp_h` + **两 env 同开的 warning**（打一次） | 新增 |
| `unified_cand.py:640-646` | `_reset_state`：`build_s1hp_argmax` + `self.build_s1hp` 读数 dict（默认全 None/0） | 新增 |
| `unified_cand.py:740` | **`build_rule` 分支加一个前置条件** `self.build_s1hp_h <= 0`（= s1hp 优先） | 改 1 行 |
| **`unified_cand.py:753-783`** | **唯一落点接线点**（`_reset_decision` 里构造 `cells[ch]` 的地方）：`if self.build_s1hp_h > 0 and ch == 0:` ⇒ `vals = Δhp`（非候选 = `-inf`）+ 600 ms warning | **改这里** |
| `unified_cand.py:1188`、`:1507` | `last_stats`（空池早退 + 正常路径）各加 7 个 `build_s1hp_*` 字段（恒存在） | 新增 |
| `unified_cand.py:1569-1578`、`:1707-1718` | verbose 的 `[cand] gen ...` 末尾 / **无条件**的 `[unified] engine=flat ...` 末尾多 `建塔s1hp落点=32(...)` / `build_s1hp=32` | 新增（只在开时打） |
| `unified_cand.py:1925-1927`、`:1987-1996` | 决策级 `last_cand_stats["build_chosen_s1hp"]` + verbose 一行 | 新增（只读） |
| `unified_cand.py:1654` | env 读取 `AZAI_CAND_BUILD_S1HP`（`_env_int`，**空/未设 ⇒ 0**） | 新增 |
| `unified_cand.py:199-203` | `_ClassCells.kth_cell` docstring 补一句建塔 s1hp 的语义 | 注释 |

**下游一行没改**（所以"只换落点值"是**结构**保证的，不是约定保证的）：
`_ClassCells.argmax_cell`（并列按 `(x,y)` 字典序）/ `kth_cell`（第 k 名）/ `_positions_for`（位置游标）/
`_shape_pin_topk` / `_decode_group` / `_emit` / 阶段 2 的 `FlatRolloutGreedy.search()` 全部自动继承新 `vals`。

### 2.3 两个 env 同时开 ⇒ `build_s1hp` 优先（打 warning）

```python
if self.build_rule and self.build_s1hp_h > 0:
    print("[cand] ⚠️ AZAI_CAND_BUILD_RULE=1 与 AZAI_CAND_BUILD_S1HP=32 同时开 ⇒ 建塔落点用 "
          "build_s1hp（**优先**）：build_rule 的 `vals` / `build_argmax_rule` 被忽略"
          "（`last_stats.build_rule` 仍报 1），其余字段/日志照旧", file=sys.stderr)
```

代码上就是 `build_rule` 那个 `if` 多一个 `and self.build_s1hp_h <= 0`。
**实测（§5.5）：两个 env 同开与只开 `build_s1hp` 的严格 9 字段 11/11 dp 逐位相同** ⇒
优先级不是靠"后执行覆盖"的巧合，而是 `build_rule` 分支真的不跑。

### 2.4 搜索里的 `state` 能不能 clone / advance

与闪电版同一结论（`docs/light_s1hp_wiring_20261117.md` §2.3）：`_reset_decision` 收到的
`state` 就是 `FlatRolloutGreedy.search()` 里 `root.state`（`GameStateFacade` 的 clone），
与 harness（`lb_build_common.new_state`）同一个类 ⇒ `clone / apply_operation_list / advance_round /
can_apply_operation / bases` 全部同一套 API，**harness 与搜索逐位同源**。

三个硬约束（都在代码里）：

1. **绝不在主状态上推进**：helper 里只有 `state.clone()` 的副本被 `apply/advance`；
2. **不调 `set_rng_state` / `consume_rng`**：HOLD 基线与每个候选从**同一个 clone 起点**出发
   ⇒ 天然 CRN 配对（`docs/build_s1hp_vs_rule_20261117.md` §1.1）；
3. **每决策只在建塔门控开着时算**：接线点在 `if not bool(self.pmask[ch].any()): continue`
   之后 ⇒ `pmask[0]` 为空（买不起 / 没空格）的决策**一次 clone 都不做**。

## 3. 口径（锁死）

1. **落子 op = `OperationType.BUILD_TOWER = 11`**（`make_build_op`）；
   **位置网类通道 = 0**（`CLASS_BUILD`）。⚠️ 两者别混 —— 这是已经出过一次事故的坑
   （`docs/build_s1hp_vs_rule_20261117.md` §1.1）；本文件用 `BUILD_CLS = 0` / `BUILD_OP = 11`
   两颗常量区分。
2. **候选 = 全部合法建塔格**（`prescreen=False`）：仍 = `make_position_masks(state, player,
   intent_decoding=False)[0]`（我方 highland 上 **空格 ∧ 付得起**）；实测 31–33 格/决策。
   **不做任何预筛**，也不引入 `enemy_count_grid`。
3. **分值 = `Δhp_us@H = hp_us(落这格) − hp_us(HOLD)`**，双方 idle 推进 H 回合；
   并列按 `(x,y)` 字典序（`_ClassCells.argmax_cell` 的现成口径，不是新规则）。
4. **非候选格 = `-inf`**：本口径下只有"clone 上 `can_apply` 失败"会缺分（实测 0 次）⇒
   实际上**全部合法格都有有限分**（冒烟断言 `n_finite == n_legal`，11/11）。
   空 dict（异常）⇒ 全 `-inf`，不崩。
5. **合法格集合一格不动**：冒烟断言 `cells[0].xs/ys` ≡ `make_position_masks[0]`（11/11 dp），
   零影响对拍里 `build_cells_sha` 11/11 dp 相同。
6. 其它类（1-15 升级 / 16 降级 / 17-20 超武 / 21-22 基地升级 / 23 HOLD）**完全不动**：
   冒烟逐通道逐位核对 `cells[ch].vals == action_map[ch]`（0 个通道不一致）。
7. **H 只是参数**（env 给多少用多少，`<= 0` = 关）；代码里不替用户选 H，**推荐 32**
   （上游只扫了 32/64，见 §8 局限 1）。
8. **耗时保护**：单决策打分 > **600 ms** ⇒ 无条件打一条 warning，**不改行为**
   （实测触发：H=256 ⇒ 769 / 798 ms 两 dp，搜索照常返回）。

## 4. 零影响对拍（不设 env ⇒ 逐位不变）

### 4.1 框架

`code/test_match/probe_build_s1hp_wiring.py`：**直接 import** 建塔规则版的框架
（`DPS` / `STRICT_KEYS` / `_one_dp` / `_load_dp_states`，那个脚本本身又 import 闪电版
`probe_light_rule_wiring.py` 的 `_digest/_stats/_diff`），不复制一份口径；走同一条**部署装配路径**
（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` + `AZAI_CAND_MODE=unified`
= `UnifiedCandFlatSearch`），在 11 个**真对局 dp** 上跑 `search()`，dump 成 JSON
（浮点用 `float.hex()` ⇒ 字符串逐位可比）。

**严格判据 = `STRICT_KEYS`（9 个字段，与建塔规则/闪电两条轴**同一套**）**：
`am`（`action_map` 摘要）、`bundles`、每条候选的阶段 2 分 `scores`、`chosen_index`、
`chosen_bundle`、`root_value`、`build_n_cells` / `build_cells_sha`（建塔**合法格集合**）/
`build_vals_sha`（建塔格**分值**）。

配置：`AZAI_K=48`、`AZAI_CAND_STEPS_TOTAL=1024`（= 部署宽度的候选）、`AZAI_FLAT_ROLLOUTS=1
horizon=16`、`rollout_mode=idle`、`AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt`。

### 4.2 读数（`git stash` 掉两个文件的改动跑一次 = 改动前，`git stash pop` 后再跑一次）

```
seed=9000000 r=0/37/134/158/184/204/225/244/260/278/296（p=0/0/0/0/0/0/0/0/1/0/0）
严格 9 字段：11/11 dp 差异 0 个        ← ✅ 零影响
信息性差异：只有 p1_ms（计时噪声，不在严格集合里）+ 新增的 build_s1hp_* 字段（恒 None/0）
```

**这个对拍是"有牙齿"的**：同一批 dp、同一套严格字段，只把 `AZAI_CAND_BUILD_S1HP=32` 打开，
严格集合上就有 **44 个字段变化**：

| 字段 | 变化 dp |
|---|---|
| `build_vals_sha`（**分值** sha） | **11/11** |
| `bundles`（候选集） | **11/11** |
| `scores`（阶段 2 分） | **11/11** |
| `chosen_bundle`（**选中动作**） | 6/11 |
| `root_value` | 4/11 |
| `am` / `build_n_cells` / **`build_cells_sha`** / `chosen_index` | **0/11**（一次都没变）|

⇒ 变的确实只是"哪一格排第一 / 第 k 名"，**不是"能放哪"**（建塔合法格集合与 `action_map` 逐位不变）。

## 5. 开启后的冒烟（`AZAI_CAND_BUILD_S1HP=32`）

11 个 dp = seed 9000000 的 round 0/37/134/158/184/204/225/244/260/278/296（含 p0/p1 各一），
都是**建塔门控开着**的真决策点：每 dp 31–33 个建塔合法格，场上 0–2 座塔。

### 5.1 落点确实换了

| 读数 | 值 |
|---|---|
| **Δhp argmax ≠ posnet argmax** 的 dp | **11/11 = 100%** |
| **选中束**的建塔落点变化的 dp（配对：至少一臂建了塔的 9 个 dp） | **6/9** |
| 候选集 `bundles` 有变化的 dp | 11/11 |
| **选中动作** `chosen_bundle` 有变化的 dp | 6/11 |
| `root_value` 有变化的 dp | 4/11（信息） |
| `build_s1hp_changed` 与 `(Δhp argmax ≠ posnet argmax)` 自洽 | 11/11 |
| 进 top-k 的建塔 op 条数 | off 313 → on **427** |
| 决策级 `build_chosen_s1hp`（8 个"真建了塔"的 dp） | **1/8** == Δhp argmax（`-1`×2 是没建塔） |

落点对照（`posnet argmax → Δhp argmax`，坐标是**通道 0 的合法格**；选中束落点用 `(x,y)` 列）：

| dp | posnet → Δhp argmax | 单决策 ms | 选中建塔落点 off → on | Δ不同值 / 最大Δ并列格数 |
|---|---|---|---|---|
| r0/p0 | (5,11) → **(4,2)** | 87 | {(5,11),(6,1)} → {(5,11),(8,2)} | 3 / 17 |
| r37/p0 | (6,9) → **(4,9)** | 185 | 没建塔 | 5 / 2 |
| r134/p0 | (5,3) → **(6,4)** | 161 | 没建塔 | 4 / 1 |
| r158/p0 | (5,3) → **(6,9)** | 180 | {(7,10)} → {(5,11)} | 4 / 2 |
| r184/p0 | (7,13) → **(6,9)** | 168 | {(7,13)} → {(6,14)} | 5 / 1 |
| r204/p0 | (6,17) → **(7,8)** | 200 | {(5,12)} → {(5,12)} | 5 / 1 |
| r225/p0 | (6,4) → **(8,7)** | 133 | {(7,17)} → {(5,12)} | 8 / 1 |
| r244/p0 | (7,10) → **(6,9)** | 150 | {(4,9)} → {(6,9),(7,10)} | 4 / 1 |
| r260/p1 | (10,8) → **(11,14)** | 155 | {(12,7)} → {(12,7)} | 5 / 1 |
| r278/p0 | (6,14) → **(4,2)** | 148 | {(4,16)} → {(6,2)} | 4 / 2 |
| r296/p0 | (4,3) → **(4,2)** | 106 | {(5,3)} → {(5,3)} | 1 / **31（全并列）** |

⇒ 建塔 s1hp **不只是"挪个格子"**：r0 从 `(6,1)` 搬到 `(8,2)`、r225 从 `(7,17)` 搬到 `(5,12)`、
r244 多出一条 `(6,9)` 建塔候选。**方向是好是坏本文不判。**

### 5.2 Δ 表很"钝"但信号是真的（并列率是重点）

| 读数（11 dp，H=32，31–33 候选） | 值 |
|---|---|
| 每 dp 的 Δ **不同值个数** | **1–8 个**（r296 只有 1 个 ⇒ 完全无信息；r225 有 8 个） |
| **最大 Δ 并列 ≥2 格** 的 dp | **5/11**（r0 并列 **17** 格、r296 并列 **31** 格 = 全部） |
| HOLD 基线 `hp_us@H` | [49, 41, 28, 22, 15, 8, 9, 3, 10, **0**, **0**] |

与上游同向（上游 H=32 的最大 Δ 并列率 63.1%、每次决策只有 5.3 个不同值）：
**`(x,y)` 字典序在真参与决策**。r296 的 31 格全并列 = "放哪都救不回来" ⇒ 该决策上目标函数
**没有分辨率**（上游 §3.2 的同一个现象）；两个 `HOLD=0` 的 dp 同理（HOLD 世界 32 回合内基地就空了，
Δ 只能 ≥ 0）。**别把"变化率 11/11"读成"信息量 11/11"。**

### 5.3 合法性（全 0）

| 读数 | 值 |
|---|---|
| 候选 op 逐条 `can_apply_operation`（按束内顺序、空 pending 起） | **602 条 / 0 拒绝** |
| clone 上 `can_apply` 失败（helper `meta.apply_fail`） | **0**（11 dp × 31.6 候选 = 348 次 clone 试落） |
| 建塔候选落点越界（不在建塔合法格里） | **0** |
| 其它类（≠0）的 `cells[ch].vals` == `action_map[ch]`（逐位） | **0 个通道不一致** |
| `n_scored`（每决策 clone 打分数） | **31–33（= 全部合法格，mean 31.6）** |

### 5.4 单决策耗时（本轴唯一的成本）

| 读数（11 dp，H=32，不预筛） | 值 |
|---|---|
| **`build_s1hp_ms`**（包住 helper 整段） | **mean 151.5 / p50 156.3 / p95 192.5 / min 89.0 / max 202.1 ms** |
| **整条决策 `decide_ms`**（含阶段 1 + 阶段 2） | off **269.8** → on **486.4 ms**；**配对 Δ mean +216.6 / median +208.0 / min +161.6 / max +316.2** |
| `p1_ms`（⚠️ **不含** `_reset_decision`，见下） | 255.7 → 319.8（**+64**） |
| 上游同口径（完整对局、H=32、31.5 候选） | 168.9 ms（单决策） |
| **耗时保护**：H=256 实测（应触发 600 ms warning） | **769 / 798 ms** ⇒ 打出 `[cand] ⚠️ 建塔 s1hp 单决策耗时 769 ms > 600 ms ... —— 只报警，不改行为`，搜索照常返回 |

> ⚠️ **`p1_ms` 的口径坑**：`generate()` 里的 `p1_ms` 计时器 **在 `_reset_decision` 之后**才启动
> ⇒ 它**不含** s1hp 打分本身（那 151 ms），只含"打分之后游标/去重的连锁后果"（+64 ms）。
> 所以本文的耗时结论用 **`build_s1hp_ms` + `decide_ms`（整条决策）** 两个数，别用 `p1_ms` 归因。
> （建塔**规则**那条轴的 `+27% p1_ms` 是干净的单因子，因为规则打分只有 14 µs；本轴不是。）

**每局增量的口径**：s1hp 只在「建塔门控开着」的决策点算。上游那个 A/B（完整真对局）里
`gate_open` = **24.5 次/局/座位**（= 建塔次数，转换率 100%）⇒ 每局每座位增量 ≈
24.5 × 151 ms ≈ **3.7 s**（本机读数；上游 169 ms 时是 4.14 s/局，同量级）。
这是把"一局"从亚秒级拉到数秒级 —— **部署前要单独核一次协议时限**（本文没测）。

### 5.5 两个 env 同开 ⇒ 与只开 `build_s1hp` 逐位相同（优先级是结构性的）

同配置（K=16/192）跑两次，只有 `AZAI_CAND_BUILD_RULE` 一个不同：

```
A = _tmp/bs1_k16_build.json      (AZAI_CAND_BUILD_S1HP='32' AZAI_CAND_BUILD_RULE='')
B = _tmp/bs1_k16_both_rule.json  (AZAI_CAND_BUILD_S1HP='32' AZAI_CAND_BUILD_RULE='1')
严格 9 字段：11/11 dp 差异 0 个     ← ✅ build_rule 被完全忽略
stderr 里只有一条：⚠️ AZAI_CAND_BUILD_RULE=1 与 AZAI_CAND_BUILD_S1HP=32 同时开 ⇒ ...
```

### 5.6 与闪电 `s1hp` 同时开时的总耗时

闪电门控与建塔门控在**建塔那 11 个 dp 上基本不同时开**（建塔 dp 集里闪电类不可用 ⇒
`light_s1hp` 一次都没算）。所以这一项在**闪电那套 dp 集**上量（`--dps light`，11 dp，K=16/192，
两套 s1hp 在 **11/11 决策点上都算**）：

| 配置 | 整条决策 `decide_ms` mean / p50 | 说明 |
|---|---|---|
| off | 176.3 / 190.7 | 基线 |
| 只开 `build_s1hp=32` | **344.3 / 387.4** | +168（`build_s1hp_ms` 实测 163.5） |
| `build_s1hp=32` + `light_s1hp=32(topk=24)` | **465.9 / 515.7** | 再加 +122（`light_s1hp_ms` 实测 117.2） |

⇒ **两个 s1hp 同时开 ≈ 每决策 +290 ms（176 → 466 ms，2.65×）**，且两笔开销**近似可加**
（建塔 31.6 格 × 32 回合 + 闪电 24 格 × 32 回合，都是线性于"候选数 × H"）。
每局增量按门控次数算：建塔 24.5 次/局/座位 × 151 ms ≈ 3.7 s，闪电 13.3 次 × 117 ms ≈ 1.6 s
⇒ **两轴同开 ≈ +5.3 s/局/座位**（与"只有一条轴"的实验对比时要知道这层）。

## 6. 统计字段（给 A/B 读日志用）

`UnifiedCandidateGen.last_stats`（每决策；`AZAI_CAND_VERBOSE=1` 时打 `[cand] gen ...`）：

| 字段 | 含义 | 默认（关） |
|---|---|---|
| `build_s1hp_h` | 本次决策用的 H | `0` |
| `build_s1hp_ms` | 本决策 s1hp 打分墙钟（ms） | `None` |
| `build_s1hp_argmax` | Δhp 最大的格 `[x,y]`（并列 ⇒ `(x,y)` 最小） | `None` |
| `build_s1hp_changed` | 该 argmax 是否 ≠ posnet argmax（`0/1`） | `0` |
| `build_s1hp_n_scored` | 实际克隆打分的候选数（= 全部合法格） | `0` |
| `build_s1hp_hold_hp` | HOLD 基线 `hp_us@H`（`0` ⇒ 该决策可能退化） | `None` |
| `build_s1hp_apply_fail` | clone 上 `can_apply` 失败的候选数 | `0` |

`UnifiedCandFlatSearch.last_cand_stats` 另有决策级覆盖率 **`build_chosen_s1hp`**
（`-1` = 本决策没建塔；`0/1` = 建了塔，落点 ≠ / == Δhp argmax）。

日志里怎么确认这一臂开没开：

* `[unified] engine=flat ... build_s1hp=32`（**无条件**打，`AZAI_CAND_VERBOSE` 不用开）；
* `[cand] gen ... 建塔s1hp落点=32(posnet(..)→s1hp(..) 改动1 打分32格 150ms)`（verbose 才打）；
* `[cand] 建塔s1hp落点=32(不预筛) argmax=(..) posnet=(..) 改动=1 打分=32格 HOLD基线=22 耗时=150.3ms 选中同s1hp=0`（verbose 才打）；
* 单决策 > 600 ms ⇒ **无条件**一条 warning（不用 verbose）。

## 7. 怎么开 / 怎么回滚

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"

# 开（只在 AZAI_CAND_MODE=unified + AZAI_SEARCH=flat 下有效；H 自选，上游只读了 32/64 ⇒ 推荐 32）
$env:AZAI_CAND_BUILD_S1HP = "32"

# 回滚：删环境变量即可（代码里默认 0 ⇒ 那一段 if 一行都不执行）
Remove-Item Env:\AZAI_CAND_BUILD_S1HP
```

代码层等价开关：`UnifiedCandidateGen(build_s1hp_h=32)`（构造参数，env 只是它的默认值来源）。
**没有全局状态 / 没改引擎 / 没新建 pyd**；`Ant-Game/`、`code/test_match/` 里已有的 A/B 驱动
一行未改（新增的只有探针脚本 `probe_build_s1hp_wiring.py`）。

## 8. 局限（别把本文读成"更好"）

1. **H 只扫了 32 / 64**（上游），**没扫 24/40/48**。H=64 明显更差（66.4%），H=32 最好；
   本 env 把 H 交给用户，**没有替用户选 H**。上线前必须等 H 扫描的结论。
2. **并列率很高、`(x,y)` 字典序在真参与决策**：本批 5/11 dp 的最大 Δ 并列（r0 17 格、
   r296 **全部 31 格**）；上游 A/B 是 **63.1%** 的决策靠字典序破并列。tie-break 没扫；
   注意字典序在**并列时偏向 x 小的格**，而 x 小只对 p0 是"靠己方"（上游 §7 局限 2 的座位不对称）。
   读成"分辨率不足"，别读成"字典序也是好策略"。
3. **搜索里阶段 2 会重评落点**（本文最重要的局限）：上游 A/B 是"落点直接下发"；这里落点只影响
   **阶段 1 的 `vals`** ⇒ 影响游标提议顺序 / top-k 排序 ⇒ 阶段 2 的 flat rollout **重新打分**。
   冒烟里的直接证据：8 个"真建了塔"的 dp 里，最终选中落点 == Δhp argmax 的只有 **1/8**。
   **所以上游 83.6% 的效应量不能直接搬到这里。**
4. **这个 env 不是"只换落点"的干净单变量**（与 `build_rule` 同一个副作用，机制相同）：
   同一个 `steps_total=1024` 预算下，r0 与 r225 两个 dp 的**候选池 13 → 24**（关时 652/653 步就
   早停，开时用满 1024 步）⇒ 阶段 2 候选更多、单决策更慢（`p1_ms` +64 ms 就是这一层）。
   候选都过 `can_apply`、建塔候选全在合法格里 ⇒ 不是 bug，但 A/B 的效应里混了"候选更多"这一层。
5. **dp 只有 11 个**（seed 9000000 的 11 个回合），都是现役 AI 走到的建塔决策点
   ⇒ 变化率（11/11、6/9）只当"接线是活的"证据，不是分布上的无偏抽样，更不是效应量。
6. **探针配置不是部署配置**：`FLAT_ROLLOUTS=1 / horizon=16 / eval=net`，阶段 2 预算远小于部署
   ⇒ §5.1 的"选中动作变化 6/11"不能外推成"实战里 55% 的决策会变"。
7. **只接了 unified 路径**：`AZAI_CAND_MODE=pin`（桥接默认）仍按 `action_map[0]` 取格
   ⇒ 这个 env 在 pin 模式下**静默失效**（与 `light_rule` / `build_rule` 同）。
8. **目标是短视且有偏的**：双方 idle、只看 H 回合内我方基地掉血 ⇒ 忽略塔存活/经济/危险区封锁/
   H 之后的收益，也忽略"落子花掉的金币"的长期机会成本（后者在 argmax 里对所有候选是同一常数，
   抵消）。§5.2 的两个 `HOLD=0` dp 与 r296（31 格全并列）就是"该目标在这个决策上没有信息"的实测。
9. **耗时是线性的、且是本轴唯一的成本**：31.6 个 clone × H 回合/决策；**两个 s1hp 同开 ≈ +290 ms/决策**
   （§5.6）。**没测协议时限**。
10. **`p1_ms` 不含 s1hp 打分**（§5.4 的口径坑）⇒ 任何"A/B 里 p1_ms 只涨了多少"的读数都**不能**
    用来估计本轴的成本，要用 `build_s1hp_ms` / `decide_ms`。
11. **只建 BASIC 塔（通道 0）**：升级（1-15）/降级（16）/超武（17-20）/基地升级（21-22）仍走 posnet。

## 9. 复现

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:AZAI_K = "48"; $env:AZAI_CAND_STEPS_TOTAL = "1024"     # 部署宽度的候选

# ① 零影响：改动前后各跑一次（改动前用 git stash push -- code/my_ai/az_intent/unified_cand.py `
#    code/my_ai/az_intent/light_s1hp.py；跑完 git stash pop）
& $py -u code/test_match/probe_build_s1hp_wiring.py --out _tmp/bs1_zi_before.json
& $py -u code/test_match/probe_build_s1hp_wiring.py --out _tmp/bs1_zi_after.json
& $py -u code/test_match/probe_build_s1hp_wiring.py --diff _tmp/bs1_zi_before.json _tmp/bs1_zi_after.json

# ② 接线是活的（只翻 env）
& $py -u code/test_match/probe_build_s1hp_wiring.py --s1hp 32 --out _tmp/bs1_on32.json
& $py -u code/test_match/probe_build_s1hp_wiring.py --diff _tmp/bs1_zi_after.json _tmp/bs1_on32.json --expect-diff

# ③ 配对读数（落点变化率 / 单决策耗时 / can_apply / 并列率 / build_s1hp_changed）
& $py -u code/test_match/probe_build_s1hp_wiring.py --report _tmp/bs1_zi_after.json _tmp/bs1_on32.json

# ④ 独立复算冒烟（生成器 vals ≡ 另一次独立调用；argmax / 其它类 / 合法性 / 耗时）
& $py -u code/test_match/probe_build_s1hp_wiring.py --s1hp 32 --smoke --out _tmp/bs1_smoke.json

# ⑤ 两个 env 同开 ⇒ 必须与只开 s1hp 逐位相同
$env:AZAI_CAND_BUILD_RULE = "1"
& $py -u code/test_match/probe_build_s1hp_wiring.py --s1hp 32 --out _tmp/bs1_both_rule.json
& $py -u code/test_match/probe_build_s1hp_wiring.py --diff _tmp/bs1_smoke.json _tmp/bs1_both_rule.json
Remove-Item Env:\AZAI_CAND_BUILD_RULE

# ⑥ 两个 s1hp 同开的总耗时（在**闪电那套 dp 集**上量：建塔 dp 里闪电门控基本不开）
$env:AZAI_CAND_LIGHT_S1HP = "32"
& $py -u code/test_match/probe_build_s1hp_wiring.py --dps light --s1hp 32 --out _tmp/bs1_light_both.json
Remove-Item Env:\AZAI_CAND_LIGHT_S1HP

# ⑦ 耗时保护（H 拉大 ⇒ 必须打 >600 ms warning 且照常返回）
& $py -u code/test_match/probe_build_s1hp_wiring.py --s1hp 256 --out _tmp/bs1_h256.json

# ⑧ 闪电侧默认路径未变（默认参数 ⇒ 原分支）
& $py -u code/test_match/lb_lightning_s1hp.py --verify
```

本次读数（`_tmp/`，未入库）：`bs1_zi_{before,after}.json` / `bs1_on32.json` / `bs1_smoke.json` /
`bs1_k16_{off,build,both,both_rule}.json` / `bs1_light_{off,build,both}.json` / `bs1_h256.json`。

## 10. 下一步（A/B 由父会话启动）

镜像 A/B 的建议口径（本轴只改一个变量）：

```
A 臂（挑战）= 部署 BASE + AZAI_CAND_MODE=unified + AZAI_CAND_BUILD_S1HP=32
B 臂（对照）= 部署 BASE + AZAI_CAND_MODE=unified
```

* 跑之前先确认 **`AZAI_CAND_MODE=unified` + `AZAI_SEARCH=flat`**（否则 env 静默失效，A 臂 = B 臂）；
* 跑完先查 A 臂 stderr 有没有 `build_s1hp=32` 那一段，**且没有** `⚠️ ... 同时开` 的 warning
  （有 warning ⇒ `build_rule` 也在开，A 臂不是纯 s1hp）；
* 读法：A 胜率 > 50%（Wilson CI 下界 > 50% 更好）、`Δhp(A−B)` > 0 为正 = `build_s1hp` 落点更好；
* 顺带能读的行：`build_s1hp_changed`（落点是否真被改）、`build_chosen_s1hp`（实际落点覆盖率）、
  `build_s1hp_ms`（每决策耗时）、`build_s1hp_hold_hp`（HOLD 基线，`0` ⇒ 该决策可能退化）；
* ⚠️ 记得 §8 局限 4：A 臂的候选池/建塔候选数会变多、单决策更慢 ⇒ 如果要分离"落点"与
  "候选更多"，需要另做一个只换落点、不改候选数的臂（例如把 `AZAI_CAND_STEPS_TOTAL` 压到两边都不早停）。
* ⚠️ 同时开闪电 `s1hp` 时 A 臂每决策多 ~290 ms（§5.6），CPU 预算要留够。
