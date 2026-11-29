# 建塔落点规则（`STRATEGIC_BUILD_ORDER` 首个合法格）接进部署搜索的候选生成 —— 接线 / 零影响对拍 / 冒烟

日期：2026-11-17
计划：`docs/plan_build_rule_wiring_20261117.md`
上游证据：`docs/build_landing_ab_20261117.md`（commit `9db6b11`/`b049e31`）
代码：`code/my_ai/az_intent/unified_cand.py` + `code/test_match/probe_build_rule_wiring.py`
套路来源：闪电版 `docs/light_rule_wiring_20261117.md`（**完全同构**，只是换了类号和分值来源）

**一句话：已把「建塔落点 = `STRATEGIC_BUILD_ORDER[player]` 首个合法格」接进阶段 1 候选生成，
env-gated（`AZAI_CAND_BUILD_RULE`，默认 `0`）⇒ 默认路径逐位不变；打开后规则 argmax
**11/11 dp = 100%** 命中战略序第一个合法格，落点 11/11 dp 全都变了。
好坏不下结论 —— 那要等镜像 A/B。**

> ⚠️ 上游那条 A/B（只建塔 + HOLD）是**纯前向**的两个臂；接进搜索后会与闪电/升级/降级同台竞争，
> 而且**还会改变候选池大小**（见 §5.3），所以"规则落点 +3.11 HP"不能直接搬到搜索里。

---

## 1. 为什么接这条规则

上游真对局 A/B（n=128~512，只建塔 + HOLD、唯一差异 = 落点；A = 挑战臂）：

| 组 | A 胜率 | Wilson 95%CI | Δhp(A−B) 配对 |
|---|---|---|---|
| **`rule`（战略序首个合法格） vs `inc`（现役 posnet `action_map[0]` argmax）** | **77.3%** | [69.4, 83.7] | **+3.11 ± 0.69** |
| `e3`（E3 小位置网） vs `inc` | 73.4% | [67.7, 78.5] | +2.20 ± 0.53 |
| `e3` vs `rule` | 41.0% | [35.2, 47.1] | −1.24 ± 0.64 |

⇒ 建塔落点该用**战略序**，不是位置网（E3 赢现役、但输给 35 行常量表）。
本接线就是把搜索阶段 1 里**通道 0**（建 BASIC 塔）的格分值/名次/argmax 换成这张表。

## 2. 接线点（唯一改动点仍在「格分值」这一层）

| 位置 | 作用 | 本次是否改动 |
|---|---|---|
| `unified_cand.py:679-682`（`_reset_decision` 里构造 `cells[ch]` 的那几行） | **全类唯一的格分值来源**：默认 `vals = action_map[ch][xs, ys]` | **改这里**（只对 `ch == 0` 且 env 开时换 `vals`） |
| `unified_cand.py:158`/`:184` `argmax_cell` / `kth_cell` | 取第一名 / 第 k 名（并列按 `(x,y)` 字典序） | 不改（自动继承规则） |
| `unified_cand.py:703` `_positions_for` | 位置游标（步 0 = 全体 argmax，之后按名次推进） | 不改（自动继承规则） |
| `unified_cand.py:820` `_shape_pin_topk` | `shape_pin` 模式按同一条 `kth_cell` 枚举位置 | 不改（自动继承规则） |
| `unified_cand.py:87-88` | 新常量 `BUILD_CLS = 0` / `BUILD_OP = 11`（**通道号 ≠ op 类型号**） | 新增 |
| `unified_cand.py:323-380` | 新函数 `build_rule_order()` / `build_rule_vals()` | **新增** |
| `unified_cand.py:540`（`__init__`）+ `_reset_state` | 构造参数 `build_rule=False`；每决策的 `build_{posnet,rule}_argmax` | 新增 |
| `unified_cand.py:1529` | `AZAI_CAND_BUILD_RULE=1` 的 env 读取（默认 `"0"`） | 新增 |
| `unified_cand.py:1383-1392` / `:1451` | `last_stats.build_*` 统计字段 + verbose 日志 | 新增（只读） |
| `unified_cand.py:1791` / `:1840` | 决策级覆盖率 `build_chosen_posnet` + 逐决策 verbose 行 | 新增（只读） |

**另一条 posnet 选位置的路（本次没接，只记录）**：`bundle_mcts._topk_candidates`（`bundle_mcts.py:575-578`）
在 `AZAI_CAND_MODE=pin`（桥接默认）下按 `action_map[类]` 排序取格。**本 env 只在
`AZAI_CAND_MODE=unified`（`UnifiedCandFlatSearch`）路径生效**，pin 模式下静默失效。

## 3. 口径

1. **顺序只读常量表** `SDK.utils.constants.STRATEGIC_BUILD_ORDER[player]`（35 格）。
   `rank.setdefault(cell, k)`：同一格重复出现时取**最早**下标（照抄 A/B 臂 `lb_build_rule._rank`，
   保证与真对局实验**同一口径**）。
2. **分值 = `-rank`** ⇒ `argmax_cell()` / `kth_cell(0)` = **战略序第一个合法格**；
   `kth_cell(k)` = 第 k+1 个合法格（游标因此从"贴基地的战略空格"开始逐格外扩）。
3. **合法格集合一格不动**：仍是 `make_position_masks(state, player, intent_decoding=False)[0]`
   （= 我方 highland 上**空格 ∧ 付得起**；实测 `pmask[0]` 里**永远没有已占格**：
   `upgrade_step(*, BASIC)` 对已是 BASIC/高级塔都返回 `None` ⇒ 解码层也只会出 `BUILD_TOWER`）。
   ⚠️ 通道号 **0**（建 BASIC）≠ op 类型号 **11**（`OperationType.BUILD_TOWER`），别混。
   （上游文档 §1.2 记录过一次"把 11 当通道号"的口径事故，本次特意用 `BUILD_CLS = 0`。）
4. **不在战略序里、却合法的格**（本机实测**一次都没出现**，见 §5.2，但必须显式定义）：
   给**低于任何战略序格**的分数 `-(L + 1 + k)`（L = 战略序长度），`k` = 它们之间按
   **`action_map` 降序、并列按 `(x,y)` 字典序**的名次。
   ⇒ 退化时第一选择仍是"战略序里最靠前的合法格"；只有**战略序的格一个都不合法**时，
   第一选择才落到"网络最看好的那个合法格"（= 比现在的状态更保守，不会乱选）。
   实现用 `np.lexsort((下标, -action_map))`：`xs/ys` 来自 `np.nonzero` ⇒ 下标升序本身就是
   `(x,y)` 字典序，所以次键用下标即可。
   **与 A/B 臂的一处已知偏差**：`lb_build_rule` 的后备顺序是 `HIGHLAND_CELLS[player]`，
   本接线按任务要求用 `action_map` 降序 —— 只在"战略序全不合法"这条退化路径上可见。
5. **分值严格互不相同**（战略序格 `-0..-(L-1)`、后备格 `≤-(L+1)`）⇒ `kth_cell` 不进并列分支，
   没有闪电规则那边"整数并列要 lexsort"的开销（冒烟断言 `no_ties = 11/11`）。
6. 其它类（1-15 升级 / 16 降级 / 17-20 超武 / 21-22 基地升级 / 23 HOLD）**完全不动**：
   冒烟逐通道逐位核对 `cells[ch].vals == action_map[ch]`（0 个通道不一致）。

## 4. 零影响对拍（不设 env ⇒ 逐位不变）

脚本 `code/test_match/probe_build_rule_wiring.py`（框架/工具函数直接 import 闪电版
`probe_light_rule_wiring.py` 的 `_digest / _stats / _load_dp_states / _argmax_cell_ref / diff`）：
走**部署装配路径**（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` +
`AZAI_CAND_MODE=unified`），在 11 个**真对局 dp** 上跑 `search()`，dump：

**严格判据（9 个字段）**：`action_map` 摘要、候选 `bundles`、每条候选的阶段 2 分 `scores`、
`chosen_index`、`chosen_bundle`、`root_value`、建塔合法格数 / 格集合 sha / 格**分值** sha。

做法：`git stash` 掉 `unified_cand.py` 的改动跑一次（= 改动前），`git stash pop` 后再跑一次，
两次都**不设** `AZAI_CAND_BUILD_RULE`。配置：
`AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt`、`AZAI_K=48`、`AZAI_CAND_STEPS_TOTAL=1024`
（= 部署默认候选宽度/步数预算）、`AZAI_FLAT_ROLLOUTS=1 horizon=16`（只为跑快）、`rollout_mode=idle`。

**读数（11 dp，K=48）：**

```
seed=9000000 r=0/37/134/158/184/204/225/244/260/278/296 (p=0/0/0/0/0/0/0/0/1/0/0)
严格 9 字段：11/11 dp 差异 0 个      ← ✅ 零影响
信息性差异只有：新增的 build_* 统计字段、p1_ms（计时噪声，不在严格集合里）
```

**这个对拍是"有牙齿"的**：同一批 dp、同一套严格字段，只把 `AZAI_CAND_BUILD_RULE=1` 打开，
严格集合上就有 **42 个字段变化**（`bundles` 11/11 dp 变、`chosen_bundle` 5/11、`root_value` 4/11）
⇒ 该 dump 能看见建塔格分值的改动。**同时建塔合法格集合本身一次都没变**
（`build_cells_sha` 11/11 dp 相同）⇒ 变的确实只是"排序"，不是"能放哪"。

## 5. 开启后的冒烟读数（`AZAI_CAND_BUILD_RULE=1`）

11 个 dp = seed 9000000 的 round 0/37/134/158/184/204/225/244/260/278/296
（含 p0/p1 各一），都是**建塔门控开着**的真决策点：每 dp 31–33 个建塔合法格、场上 0–2 座塔。

### 5.1 落点确实换了（且**100%** 命中战略序首个合法格）

| 读数 | 值 |
|---|---|
| **规则 argmax == 战略序第一个合法格** | **11/11 dp = 100%** ✅（任务硬要求） |
| 战略序首个合法格 | **9/11 dp 是 `(4,9)`**（序里 rank 1；rank 0 的 `(2,9)` 是**基地格**、永远不合法）；r204 是 `(5,9)`（rank 2，因为 `(4,9)` 已建塔）；p1 的 r260 是 `(14,9)`（rank 1） |
| 生成器建塔分值 == 参考实现（逐位） | **11/11 dp，坏格 0 个** |
| 生成器**全部名次**（`kth_cell(0..n-1)`）== (战略序 rank 升序, 后备 am 降序/(x,y)) | **11/11 dp，0 个错格** |
| 分值无并列 | **11/11 dp** |
| **落点变化率**（posnet argmax ≠ 战略序首个合法格） | **11/11 dp = 100%** |
| 每 dp 的"不在战略序里的合法格"数 | **0**（11/11 dp）⇒ 后备分支在真实局面上**没被触发**，由单元自检覆盖（§5.4） |
| 其它类（≠0）分值 == `action_map`（逐位） | **0 个通道不一致** |

### 5.2 候选/选中动作真的会变（K=48，未加任何强制）

| 读数 | off | on |
|---|---|---|
| top-k 里建塔 op 条数（11 dp 合计） | 313 | **435** |
| 建塔落点 == **规则**（战略序首个合法格）的候选 | — | **26** 条 |
| 候选集 `bundles` 有变化的 dp | — | **11/11** |
| **选中动作 `chosen_bundle` 有变化的 dp** | — | **5/11** |
| `root_value` 有变化的 dp | — | **4/11** |

选中动作对照（`[op_type,arg0,arg1]`，`11` = 建塔、`13` = 降级）：

| dp | off（现役 posnet 落点） | on（战略序落点） |
|---|---|---|
| r0/p0 | `[[11,6,1],[11,5,11]]` | `[[11,5,3],[11,5,11]]` |
| r184/p0 | `[[11,7,13]]` | `[[11,6,14]]` |
| r225/p0 | `[[11,7,17]]` | `[[11,5,12]]` |
| r244/p0 | `[[11,4,9],[13,75,-1]]` | `[[11,6,9],[11,7,10],[13,75,-1]]` |
| r260/p1 | `[[11,12,7],[13,83,-1]]` | `[[11,13,9],[13,83,-1]]` |

决策级覆盖率 `build_chosen_posnet`（选了建塔的 9 个 dp 里，落点 == posnet argmax 的只有 **2/9**；
其余 7 个 dp 都搬到了战略序的格上）。

### 5.3 ⚠️ 一个**必须知道**的副作用：候选池大小也会变

同一个 `steps_total=1024` 预算下，开规则后**候选池在 2 个 dp 上明显变大**：

| dp | 候选池 off → on | 缓存命中 | 步数 | 早停 |
|---|---|---|---|---|
| r0/p0 | **13 → 28** | 640 → 997 | 652 → 1024 | off 早停 / on 用满预算 |
| r225/p0 | **13 → 26** | 641 → 999 | 653 → 1024 | off 早停 / on 用满预算 |
| 其余 9 dp | 27–50 → 34–48（小增） | — | 1024 → 1024 | 两边都用满 |

* 关规则时这两个 dp 在 652/653 步就**触发早停**（连续 48 次尝试没有新 bundle），开规则后用满 1024 步
  ⇒ 池更大。**这是游标顺序改变的直接后果**（游标的推进顺序变了 ⇒ 去重/早停的耦合跟着变），
  不是 bug：所有候选都过 `can_apply`（§5.4），建塔候选全在合法格里。
* 代价：这两个 dp 的**阶段 2 候选数**变多 ⇒ 单决策 `p1_ms` 中位 **248.0 → 314.9 ms**（+27%），
  也就是**这条 env 不只改"落在哪一格"，还会改候选池大小**。镜像 A/B 读的时候要知道这一层
  （它不是"同候选集、只换落点"的干净单变量）。
* 另外 top-k 里建塔 op 从 313 涨到 435，也是同一个原因（池大 ⇒ 建塔候选多）。

### 5.4 合法性 + 额外耗时（< 0.1 ms ✅）

| 读数 | 值 |
|---|---|
| 候选 op 逐条 `can_apply_operation`（按束内顺序、空 pending 起） | **616 条 / 0 拒绝** |
| 建塔候选落点不在建塔合法格里的条数 | **0** |
| 单 dp 新增计算（规则分值 + 两次 argmax，中位，单测 31 次） | **13.9–14.7 µs**（远小于 0.1 ms） |
| 同进程配对 `p1_ms`（off vs on 交替） | 中位 248.0 → 314.9 ms（差 **+27%**，来自 §5.3 的候选池变大，**不是**规则计算本身） |
| 后备排序单元自检（合成格：战略序外 3 格，其中 2 格同分） | **全过**：分值逐位等于参考、全序正确、无并列、后备格全部低于战略序格 |

## 6. 统计字段（给 A/B 读日志用）

`UnifiedCandidateGen.last_stats`（每决策；`AZAI_CAND_VERBOSE=1` 时打 `[cand] gen ...`）：

| 字段 | 含义 |
|---|---|
| `build_rule` | `1/0`（恒存在，默认 0） |
| `build_argmax_posnet` | `action_map[0]` 在建塔合法格上的 argmax（`[x,y]`；off ⇒ `None`） |
| `build_argmax_rule` | 战略序第一个合法格（off ⇒ `None`） |
| `build_argmax_changed` | 上面两个是否不同（`0/1`；off ⇒ 0） |
| `build_cand_n` / `build_cand_posnet_n` | 进 top-k 的候选里 `op 11` 条数 / 其中落点 == posnet argmax 的条数（off ⇒ 0/0） |

`UnifiedCandFlatSearch.last_cand_stats["build_chosen_posnet"]`：`-1` = 本决策没建塔；
`0/1` = 建了塔，落点 ≠ / == posnet argmax。

另：`AZAI_CAND_BUILD_RULE=1` 时 `[unified] engine=flat ...` 行尾多 `build_rule=1`；
`AZAI_CAND_VERBOSE=1` 还会多一行
`[cand] 建塔规则落点=1 posnet_argmax=… 战略序首个合法格=… 改动=… 候选同posnet=n/m 选中同posnet=-1/0/1`
⇒ **A/B 日志里能直接确认这一臂开没开**。

## 7. 局限（别把本文读成"更好"）

1. **没跑镜像 A/B**。本文只证明"接线正确 + 默认零影响 + 100% 命中战略序首个合法格 + 候选合法 + 便宜"。
2. **dp 只有 11 个**（seed 9000000 的 6 个回合），都是现役 AI 走到的局面 ⇒ 变化率只当"接线是活的"的证据。
3. **探针配置不是部署配置**（`FLAT_ROLLOUTS=1 / horizon=16`、`AZAI_CAND_VERBOSE=0`）。
4. **候选池大小会变**（§5.3）⇒ 这个 env 不是"只换落点"的干净单变量，A/B 的效应里混了"候选更多"这一层。
5. **只接了 unified 路径**：`AZAI_CAND_MODE=pin` 仍按 `action_map[0]` 取格。
6. 上游 A/B 是"只建塔 + HOLD"的隔离协议（无闪电/升级/降级/EMP/偏转/闪避）⇒ 塔位与这些动作的交互
   （闪电打塔、EMP 禁建区、生产塔分支）没测过，接进搜索后价值可能不同。
7. **后备分支（战略序外的合法格）在真实局面上没被触发过**（11/11 dp 的合法格全在战略序内），
   它的正确性只由合成格单元自检保证；语义上与 A/B 臂也不同（A/B 臂用 `HIGHLAND_CELLS` 顺序）。

## 8. 怎么开 / 怎么回滚

```powershell
# 开（只在 AZAI_CAND_MODE=unified + AZAI_SEARCH=flat 下有效）
$env:AZAI_CAND_BUILD_RULE = "1"
# 回滚：删环境变量（代码里默认 False ⇒ 一行都不执行）
Remove-Item Env:\AZAI_CAND_BUILD_RULE
```

代码层等价开关：`UnifiedCandidateGen(build_rule=False)`。
未改 `Ant-Game` / 引擎 / pyd；`code/test_match/` 里只新增了一个探针脚本（未改任何 A/B 驱动）。

## 9. 复现

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:AZAI_K="48"; $env:AZAI_CAND_STEPS_TOTAL="1024"      # 部署候选宽度

# ① 零影响：改动前后各跑一次（改动前用 git stash push -- code/my_ai/az_intent/unified_cand.py）
& $py -u code/test_match/probe_build_rule_wiring.py --out _tmp/bz_before.json
& $py -u code/test_match/probe_build_rule_wiring.py --out _tmp/bz_after.json
& $py -u code/test_match/probe_build_rule_wiring.py --diff _tmp/bz_before.json _tmp/bz_after.json

# ② 接线是活的（只翻 env）
& $py -u code/test_match/probe_build_rule_wiring.py --rule --out _tmp/bz_on.json
& $py -u code/test_match/probe_build_rule_wiring.py --diff _tmp/bz_after.json _tmp/bz_on.json --expect-diff

# ③ 冒烟（落点 / 100% 命中战略序首个合法格 / 合法性 / 其它类 / 耗时 / 后备单元自检）
& $py -u code/test_match/probe_build_rule_wiring.py --rule --smoke --out _tmp/bz_smoke.json
```

本次读数（日志/JSON 在 `_tmp/`，未入库）：`_tmp/bz_{before,after,on,smoke}.json`。

## 10. 下一步（A/B 由父会话安排）

镜像 A/B 的建议口径（本轴只改一个变量）：

```
A 臂（挑战）= 部署 BASE + AZAI_CAND_MODE=unified + AZAI_CAND_BUILD_RULE=1
B 臂（对照）= 部署 BASE + AZAI_CAND_MODE=unified
```

* 跑前确认 **`AZAI_CAND_MODE=unified` + `AZAI_SEARCH=flat`**（否则 env 静默失效、A = B）；
* 跑完先查 A 臂 stderr 有没有 `build_rule=1`，再判胜负（座位约定 A = 被测试臂）；
* 读的时候记得 §5.3：A 臂的候选池/建塔候选数会变多，**单决策更慢**；如果要归因"落点"与"候选更多"，
  需要另做一个只改落点、不改候选数的臂（例如 `AZAI_CAND_STEPS_TOTAL` 压小到两边都不早停）。
