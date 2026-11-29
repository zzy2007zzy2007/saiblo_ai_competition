# 闪电落点规则（半径 3 内敌蚁最多）接进部署搜索的候选生成 —— 接线 / 零影响对拍 / 冒烟

日期：2026-11-17
计划：`docs/plan_light_rule_wiring_20261117.md`
上游证据：`docs/lightning_landing_net_vs_rule_20261117.md`（commit `c2a9047`/`27a944e`）
代码：`code/my_ai/az_intent/unified_cand.py` + `code/test_match/probe_light_rule_wiring.py`

**一句话：已把「闪电落点 = 半径内敌蚁最多格」接进阶段 1 候选生成，env-gated
（`AZAI_CAND_LIGHT_RULE`，默认 `0`）⇒ 默认路径逐位不变；打开后闪电的落点/名次/候选**确实**
被换成规则。好坏不下结论 —— 那要等镜像 A/B（父会话跑）。**

> ⚠️ 本文只报**接线与读数**。上游那条 A/B（只闪电不建塔、规则臂 67.2%）是两个**纯前向**臂的
> 对比；接进搜索后多出"规则落点 ⇒ 阶段 1 分变化 ⇒ top-k 变化 ⇒ 阶段 2 rollout 重评"这整条链，
> 落点优势会不会被搜出来、会不会被建塔/升级的竞争吃掉，**只能靠真对局 A/B 判**。

---

## 1. 为什么接这条规则

上游真对局 A/B（n=256，只闪电不建塔、唯一差异 = 落点）：

| 臂 | 胜率 | Wilson 95%CI | Δhp(A−B) 配对 |
|---|---|---|---|
| A = net（`action_map[17]` argmax，**现役搜索阶段 1 的做法**） | 32.8% | [27.4%, 38.8%] | −3.20 ± 0.76 HP |
| B = rule（半径 3 内敌蚁最多格） | **67.2%** | — | — |

闪电次数两臂相同（12.79 vs 12.81、转换率 100%）⇒ 差异纯来自**落点**；机制 = 规则每发多命中
（2.34 → 3.15 只）⇒ 多击杀 ⇒ 多金币 ⇒ 更多闪电（正循环）。所以把**部署搜索里类 17 的落点**
从 posnet argmax 换成这条规则，是上游文档 §7 明确列出的下一步。

## 2. 接线点（唯一改动点在「格分值」这一层）

`unified_cand.UnifiedCandidateGen` 里**所有**落点相关的东西都只吃一份数据：`_ClassCells.vals`
（每类 = 该通道在合法格上的**分值**）。所以只换 `vals` 就够，下游：

| 位置 | 作用 | 本次是否改动 |
|---|---|---|
| `unified_cand.py:498-502`（`_reset_decision` 里构造 `cells[ch]` 的那几行） | **全类唯一的格分值来源**：默认 `vals = action_map[ch][xs, ys]` | **改这里**（只对 `ch == 17` 且 env 开时换 `vals`） |
| `unified_cand.py:158` `_ClassCells.argmax_cell` | 取第一名（并列按 `(x,y)` 字典序，因为 `np.nonzero` 出的是 x 主序） | 不改（自动继承规则） |
| `unified_cand.py:184` `_ClassCells.kth_cell` | 取第 k 名（`np.partition` + 并列 `(x,y)` 字典序） | 不改（自动继承规则） |
| `unified_cand.py:703` `_positions_for` | 位置游标：按混合进制每步取各槽的**第 k 名**，步 0 = 全体 argmax | 不改（自动继承规则） |
| `unified_cand.py:820` `_shape_pin_topk` | `shape_pin` 模式按同一条 `kth_cell` 枚举位置 | 不改（自动继承规则） |
| `unified_cand.py:220-303` | 新函数：`light_rule_radius()` / `_hex_dist_np` / `enemy_ant_counts()` / `_counts_to_rank_vals()` / `light_rule_vals()` | **新增** |
| `unified_cand.py:426` | 构造参数 `light_rule`（默认 `False`） | 新增 |
| `unified_cand.py:1283` | `AZAI_CAND_LIGHT_RULE=1` 的 env 读取（在 `make_unified_searcher_class` 里） | 新增 |
| `unified_cand.py:1175-1185` | 统计字段（`light_*`）+ verbose 日志 | 新增 |
| `unified_cand.py:1519-1526` | 决策级覆盖率：选中束的闪电落点是否 == posnet argmax | 新增（只读） |

**另一条 posnet 选位置的路（本次没接，只记录）**：
`bundle_mcts.py:550 _topk_candidates` 在 `AZAI_CAND_MODE=pin`（桥接默认）下按
`action_map[类]` 降序取格（`bundle_mcts.py:577` `order = sorted(..., key=(-vals, x, y))`）；
`AZAI_MODE=pos-only` / `AZAI_POSPIN=*` 只钉**类**（`bundle_mcts.py:991` 等 `argmax(head_logits)`），
位置仍走这条路。**本 env 只在 `AZAI_CAND_MODE=unified`（`UnifiedCandFlatSearch`）路径生效** ——
pin 模式下它被**静默忽略**（部署 A/B 用的是 unified，所以不影响本轴）。
若哪天要在 pin 上验这条轴，得单独在 `_topk_candidates` 里加第二个 `if`，不要指望这个 env。

## 3. 口径（半径不硬编码、距离用引擎同一个函数）

1. **半径**：`light_rule_radius()` = `int(SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].attack_range)`
   （当前 = 3，但**查表**，改引擎数值会自动跟随）。
2. **命中判据 ≡ 引擎**：引擎的伤害步是
   `engine.py:_apply_lightning_effect` → `WeaponEffect.in_range(ant.x, ant.y)`
   → `hex_distance(center, ant) <= SUPER_WEAPON_STATS[weapon_type].attack_range`（`model.py:411`）。
   `enemy_ant_counts()` 用**同一条判据**：只数 `player != 我` 且 `is_alive()` 的蚂蚁，
   `hex_distance <= radius`。
3. **距离实现是向量化的 `hex_distance`**（`_hex_dist_np`，按 19×19 格 × 蚂蚁数广播）——
   不是为了"更快换个口径"：冒烟里对 **19×19 全格对 = 130,321 对**逐点断言与引擎
   `SDK.utils.geometry.hex_distance` **逐位相等（0 个不一致）**。
4. **并列按 `(x,y)` 字典序**：`_ClassCells.argmax_cell` / `kth_cell` 本来就是这个口径
   （`np.nonzero` 出 x 主序 ⇒ `np.argmax` 取到的是 `(x,y)` 最小的极大）⇒ 规则也是**确定性**的。
   实现上还多做了一步**等价改写**：规则分值是整数、并列极多（典型局面 211/271 个格子都是「0 只」），
   而 `kth_cell` 遇到并列要把整撮 `lexsort` 一遍（实测每次取格多 ≈2 µs、一个决策累计可到
   0.3–0.4 ms）。因为 `xs/ys` 本来就已按 `(x,y)` 排好，`_counts_to_rank_vals` 把并列序**编码进
   分数**：`score = count − i×1e-9`（`i` = 该格在 `(x,y)` 序里的下标）。排序结果与
   `(count 降序, (x,y) 升序)` **完全等价**（count 是整数、1e-9 ≫ float64 分辨率），但不再有并列
   ⇒ 那 0.3–0.4 ms 直接消失。**等价性不是靠推理保证**：冒烟对**全部名次**
   （`kth_cell(0..n-1)`，271 个名次 × 11 dp）逐格与「引擎口径命中数 + `(x,y)` 字典序」对拍（§5.1）。
5. **只动类 17**：合法格集合 `xs/ys` 一个都不动（仍是 `make_position_masks(..., intent_decoding=False)[17]`
   = 全部非 VOID 格 ∧ `cd_light==0 ∧ coins≥90`），变的只是"哪一格排第一/第 k 名"。
   建塔/升级/降级/18-20/21-22 仍走 `action_map`（冒烟逐通道逐位核对，见 §5）。
6. 与上游规则臂的唯一差别：上游是"全部非 VOID 格"（`intent_decoding=True`），搜索里是"买得起时的
   全部非 VOID 格"——**在门控开着（`cd==0 ∧ coins≥90`）的决策点上两者是同一个集合**（271 格），
   所以落点选择域一致。

## 4. 零影响对拍（不设 env ⇒ 逐位不变）

脚本 `code/test_match/probe_light_rule_wiring.py`：走**部署装配路径**
（`az_bridge_ai.build_engine` → `AZAI_SEARCH=flat` + `AZAI_CAND_MODE=unified` +
`UnifiedCandFlatSearch`），在 11 个**真对局 dp** 上跑 `search()`，把下面这些 dump 成 JSON
（浮点用 `float.hex()` ⇒ 字符串逐位可比）：

**严格判据（`STRICT_KEYS`，9 个字段）**：`action_map` 摘要、候选 `bundles`、每条候选的阶段 2 分
`scores`、`chosen_index`、`chosen_bundle`、`root_value`、闪电合法格数 / 格集合 sha / 格**分值** sha。

做法：`git stash` 掉 `unified_cand.py` 的改动跑一次（= 改动前），`git stash pop` 后再跑一次
（= 改动后），两次都**不设** `AZAI_CAND_LIGHT_RULE`。

配置：`AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt`、`AZAI_K=48`、`AZAI_CAND_STEPS_TOTAL=1024`
（= 部署默认的候选宽度/步数预算）、`AZAI_FLAT_ROLLOUTS=1 horizon=16`（只为跑快，不影响"逐位相同"这个判据）、
`rollout_mode=idle`（确定性）。

**读数（11 dp，K=48，部署宽度）：**

```
seed=9000000 r=116/128/163/165/219/223/224/264/266/267/307 (p=0/0/1/0/0/0/1/1/0/0/0)
严格 9 字段：11/11 dp 差异 0 个      ← ✅ 零影响
信息性差异只有：新增的 light_* 统计字段、p1_ms（计时噪声，不在严格集合里）
```

（首轮在 `AZAI_K=16`/`steps_total=192` 上也对过一次，同样 11/11 dp 全同。）

**这个对拍是"有牙齿"的**：同一批 dp、同一套严格字段，只把 `AZAI_CAND_LIGHT_RULE=1` 打开，
严格集合上就有 **40 个字段变化**（K=48；K=16 那个便宜配置是 19 个）⇒ 该 dump 能看见闪电格分值的
改动，不是"dump 太钝"。

## 5. 开启后的冒烟读数（`AZAI_CAND_LIGHT_RULE=1`）

11 个 dp = seed 9000000 的 round 116/128/163/165/219/223/224/264/266/267/307（player 0/1 混合），
都是**闪电门控开着**（`cd_light==0 ∧ coins≥90`）的真决策点：每 dp 271 个闪电合法格、5–10 只敌蚁。

### 5.1 落点确实换了

| 读数 | 值 |
|---|---|
| 规则 argmax ≠ posnet argmax 的 dp | **10/11** |
| posnet argmax 在**规则排序**里的名次 | `[0, 2, 3, 6, 21, 23, 31, 35, 41, 101, 108]`（中位 23） |
| 生成器闪电分值 ≡ 引擎口径命中数（差 ≤3e-7 = 并列序编码那点 `i×1e-9`） | **11/11 dp，坏格 0 个** |
| 生成器**全部名次**（`kth_cell(0..270)`）== `(命中数降序, (x,y) 升序)` | **11/11 dp，271 个名次里 0 个错** |
| 生成器 `argmax_cell()` / `kth_cell(0)` == 规则 argmax | **11/11 dp** |
| 其它类（≠17）的 `cells[ch].vals` == `action_map[ch]`（逐位） | **0 个通道不一致**（每 dp 18–19 个通道） |

**并列编码的等价性还有一条直接证据**：同一批 dp、同一 K，把规则分值写成**纯整数命中数** vs
写成 `命中数 − i×1e-9`（= 加并列编码），`bundles` / `scores` / `chosen(_index/_bundle)` /
`root_value` **11/11 dp 逐位相同**，唯一不同是 `light_vals_sha`（分值本身差了 `i×1e-9`）。
⇒ 这个编码只是把「并列按 (x,y)」从 `kth_cell` 的运行时排序挪进了数值里，不改变任何候选。

### 5.2 候选/选中动作真的会变（K=48，未加任何强制）

| 读数 | off | on |
|---|---|---|
| top-k 里闪电 op 条数（11 dp 合计） | 18 | 19 |
| 闪电落点 == posnet argmax 的候选 | （off 时无 posnet 基准字段） | **2/19**（两条都落在唯一那个 rule==posnet 的 dp 上） |
| 闪电落点 == **规则** argmax 的候选 | — | **18/19** |
| 候选集 `bundles` 有变化的 dp | — | **9/11** |
| **选中动作 `chosen_bundle` 有变化的 dp** | — | **6/11** |
| `root_value` 有变化的 dp | — | **6/11** |

几个 dp 的选中动作对照（`[op_type,arg0,arg1]`，`21` = 闪电）：

| dp | off（现役） | on（规则落点） |
|---|---|---|
| r165/p0 | `[[13,32,-1], [21,11,13]]`（降级 + 闪电） | `[[12,32,4]]`（升级） |
| r219/p0 | `[[11,6,14], [11,5,7], [13,50,-1]]` | `[[21,10,10]]`（纯闪电） |
| r223/p0 | `[[11,4,16], [13,50,-1], [21,7,13]]` | `[[11,6,11], [13,50,-1], [21,7,12]]` |
| r224/p1 | `[[11,12,9], [13,25,-1], [21,6,9]]` | `[[11,12,9], [13,25,-1], [21,5,8]]` |
| r264/p1 | `[[11,9,16], [13,70,-1], [21,6,12]]` | `[[21,12,10]]`（纯闪电） |
| r267/p0 | `[[11,4,3], [13,85,-1], [21,8,5]]` | `[[11,6,4], [13,85,-1], [21,6,6]]` |

⇒ 规则不只是"把闪电挪个格子"：它也会改变**回合该不该放闪电 / 该不该先建塔**（r165 从"降级+闪电"
变成"升级"；r219/r264 从"建塔+降级+闪电"变成"纯闪电"）。**方向是好是坏本文不判**（§7）。

### 5.3 合法性（一条没漏）

| 读数 | 值 |
|---|---|
| 候选 op 逐条 `can_apply_operation`（按束内顺序、空 pending 起） | **824 条 / 0 拒绝**（K=48 未强制） |
| 同上（`AZAI_CAND_LIGHT_HOLD_ONLY=1` 强制每决策都是闪电候选） | **173 条 / 0 拒绝**（173 条全是 `op 21`） |
| 闪电候选落点不在闪电合法格里的条数 | **0** |

### 5.4 单 dp 额外耗时（< 0.5 ms ✅）

新增计算 = ① 每决策一次 `light_rule_vals`（271 格 × 蚂蚁数，向量化）+ 两次 `argmax`；
② 游标取格的**并列排序**（规则分值是整数 ⇒ 大量并列，`kth_cell` 本要多排一撮 —— 已用
「并列编码」消掉，见下）。

| 读数（11 dp） | 值 |
|---|---|
| ① 每决策新增计算（规则分值 + 两次 argmax，中位，单测 31 次） | **45–77 µs**（K=48）/ 44–80 µs（强制闪电） |
| ② `kth_cell` 每次多花（规则分值与 posnet 分值对比，A/B 交替 9 批取 min） | **−1.26 … +1.09 µs（≈0，噪声内）** |
| ② 实际闪电槽步数（本决策游标） | 84–153 步（K=48）/ 70–133 步（强制闪电） |
| ② 实际增量 = 每次 × 闪电槽步数 | **≤ 0.111 ms**（只剩噪声） |
| ①+② 合计 | **≤ 0.19 ms / 决策**（远小于 0.5 ms） |
| 同进程配对 `p1_ms`（off vs on 交替，11 dp） | 中位 478.8 → 482.1 ms，配对差 −55.2 … +26.6 ms（**噪声内，测不出**） |

> ② 之所以是 0：规则分值原本是整数、并列极多（211/271 格都是「0 只」），`kth_cell` 要对整撮
> `lexsort` ⇒ **改之前实测**每次多 ≈+2 µs、一个决策累计 **0.32–0.44 ms**（本机两次复跑 0.342 /
> 0.444 ms）。把「并列按 (x,y)」编码进分数（`_counts_to_rank_vals`，§3 第 4 条）后这层消失。
>
> `p1_ms` 本身被 1024 步的位置游标 + 阶段 2 候选 rollout 主导（≈0.5 s），本文新增的量级
> （≤0.19 ms = 0.04%）在配对比较里被机器噪声（本机当时还在跑 192 局采集）淹掉 ⇒
> **以单测数字为准**：新增计算 < 0.2 ms。

## 6. 统计字段（给 A/B 读日志用）

`UnifiedCandidateGen.last_stats`（每决策，`AZAI_CAND_VERBOSE=1` 时会打 `[cand] gen ...`）：

| 字段 | 含义 |
|---|---|
| `light_rule` | `1/0`（恒存在，默认 0） |
| `light_argmax_posnet` | 闪电合法格上 `action_map[17]` 的 argmax（`[x,y]`；off ⇒ `None`） |
| `light_argmax_rule` | 规则（半径内敌蚁数）的 argmax（off ⇒ `None`） |
| `light_argmax_changed` | 上面两个是否不同（`0/1`；off ⇒ 0） |
| `light_cand_n` | 进 top-k 的候选里闪电 op 条数（off ⇒ 0） |
| `light_cand_posnet_n` | 其中落点 == `light_argmax_posnet` 的条数（off ⇒ 0） |

`UnifiedCandFlatSearch.last_cand_stats` 里另有 **决策级覆盖率** `light_chosen_posnet`
（`-1` = 本决策没选闪电；`0/1` = 选了闪电，落点 ≠ / == posnet argmax）：
本次 K=48 的 11 个 dp 里 5 个 dp 选中了闪电，**0/5** 落在 posnet argmax 上。

另：`AZAI_CAND_LIGHT_RULE=1` 时 `[unified] engine=flat ...` 那行的末尾会多 `light_rule=1`
（`AZAI_CAND_VERBOSE=1` 还会多一行 `[cand] 闪电规则落点=1 posnet_argmax=… 规则argmax=… 改动=…
候选同posnet=n/m 选中同posnet=-1/0/1`）⇒ **A/B 日志里能直接确认这一臂开没开**。

## 7. 局限（别把本文读成"更好"）

1. **没跑镜像 A/B**。本文只证明"接线正确 + 默认零影响 + 落点确实换了 + 候选合法"。
   好坏（胜率 / Δhp）必须由 `ab_search_modes.py --paired-sides` 判（A = 开 env，B = 现役）。
2. **dp 只有 11 个**（seed 9000000 的 6 个回合），且都是 `collect_v2_s1` 里**现役 AI 走到**的局面
   ⇒ 只代表"现役会遇到的闪电决策点"，不是分布上的无偏抽样。落点变化率（10/11）和候选变化率
   （9/11）都只该当"接线是活的"的证据，不能当 A/B 的预期效应量。
3. **探针配置不是部署配置**：候选阶段用 `FLAT_ROLLOUTS=1 / horizon=16`、dp 只有 11 个、
   `AZAI_CAND_VERBOSE=0`。`K=48 / steps_total=1024` 是按部署默认设的，但阶段 2 的预算远小于部署
   ⇒ §5.2 的"选中动作变化 6/11"不能外推成"实战里 55% 的决策会变"。
4. **只接了 unified 路径**：`AZAI_CAND_MODE=pin`（桥接默认）仍按 `action_map[17]` 取格（§2 末）。
5. 上游 A/B 是**只闪电不建塔**的单变量隔离，去掉了闪电与塔的协同/对抗（闪电第 5/10/15 回合对范围内
   塔 3 点伤害、塔的击杀也和闪电抢金币）。接进搜索后这条规则会与建塔/升级同台竞争，
   价值可能不同（甚至可能因为"为了打蚂蚁放弃堵家门口"而变差）。
6. 规则本身仍是**贪心一拍**（数当前蚂蚁数），没有考虑蚂蚁行进方向/下一回合位置；
   上游文档 §7 也提到"把敌蚁数当显式通道喂位置网"才是更长期的路。

## 8. 怎么开 / 怎么回滚

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"

# 开（只在 AZAI_CAND_MODE=unified + AZAI_SEARCH=flat 下有效）
$env:AZAI_CAND_LIGHT_RULE = "1"

# 回滚：删环境变量即可（代码里默认 False ⇒ 一行都不执行）
Remove-Item Env:\AZAI_CAND_LIGHT_RULE
```

代码层等价开关：`UnifiedCandidateGen(light_rule=False)`（构造参数，env 只是它的默认值来源）。
**没有任何全局状态 / 没有改引擎 / 没有新建 pyd**；`Ant-Game/`、`code/test_match/` 里的 A/B 驱动、
`code/test_match/lb_lightning_*.py` 一行未改。

## 9. 复现

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"
# 部署宽度的候选（K=48 / 1024 步）
$env:AZAI_K="48"; $env:AZAI_CAND_STEPS_TOTAL="1024"

# ① 零影响：改动前后各跑一次（改动前用 git stash push -- code/my_ai/az_intent/unified_cand.py）
& $py -u code/test_match/probe_light_rule_wiring.py --out _tmp/zi_before.json
& $py -u code/test_match/probe_light_rule_wiring.py --out _tmp/zi_after.json
& $py -u code/test_match/probe_light_rule_wiring.py --diff _tmp/zi_before.json _tmp/zi_after.json

# ② 接线是活的（只翻 env）
& $py -u code/test_match/probe_light_rule_wiring.py --rule --out _tmp/on.json
& $py -u code/test_match/probe_light_rule_wiring.py --diff _tmp/zi_after.json _tmp/on.json --expect-diff

# ③ 冒烟（落点/合法性/其它类/耗时）
& $py -u code/test_match/probe_light_rule_wiring.py --rule --smoke --out _tmp/smoke_k48.json

# ③b 强制"每决策都是闪电候选"的冒烟（K=16 更便宜）
Remove-Item Env:\AZAI_K; Remove-Item Env:\AZAI_CAND_STEPS_TOTAL
$env:AZAI_CAND_LIGHT_HOLD_ONLY="1"
& $py -u code/test_match/probe_light_rule_wiring.py --rule --smoke --out _tmp/smoke_hold.json
```

本次实际读数（日志/JSON 都在 `_tmp/`，未入库）：
`_tmp/zi_k48_{before,after}.json`、`_tmp/lrz_k48_on2.json`、`_tmp/lrz_smoke_k48.json`、
`_tmp/lrz_smoke_hold.json`。

## 10. 下一步（A/B 由父会话启动）

镜像 A/B 的建议口径（本轴只改一个变量）：

```
A 臂（挑战）= 部署 BASE + AZAI_CAND_MODE=unified + AZAI_CAND_LIGHT_RULE=1
B 臂（对照）= 部署 BASE + AZAI_CAND_MODE=unified
```

* 跑之前先确认 **`AZAI_CAND_MODE=unified` + `AZAI_SEARCH=flat`**（否则 env 静默失效，A 臂 = B 臂）；
* 跑完先查 A 臂 stderr 有没有 `light_rule=1`，再判胜负（座位约定 A = 被测试臂）；
* 读法：A 胜率 > 50%（Wilson CI 下界 > 50% 更好）、Δhp(A−B) > 0 为正 = 规则落点更好；
* 顺带能读的行：`light_cand_posnet_n/light_cand_n`（规则把候选搬离 posnet 多远）、
  `light_chosen_posnet`（实际落点覆盖率）、`light_argmax_changed`（规则是否真在改落点）。
