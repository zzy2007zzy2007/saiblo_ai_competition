# 稀疏 UCB 的搜索树 dump：格式 + 怎么开 + 一个示例决策点（2026-11-07）

> 动机（用户 2026-11-07）：A/B 只看胜率不够——要看"每回合的搜索树 + 每个节点的 Q/N + 每个叶子的 V"，
> 才能回答"闪电 vs 建塔在树里到底怎么记的"。
> 实现：`code/my_ai/az_intent/sparse_ucb.py` 的 `payload()` / `dump_decision()`；
> 开关 `AZAI_SPARSE_UCB_DUMP`（**默认 0**）；主 A/B 的 A 臂已开（`match_results/sparse_ucb_vs_unified_ab_20261107/dump/`）。

## §0 一句话

**JSONL、一决策一行**（`kind=decision`），行里带"若干候选树"：每棵树的 `nodes`（`ply`/`rounds_done`/`mover`/
`n`/`w`/`Q=W/N`/`leaf_v`）、`edges`（`cls`/`op`/`n`/`Q`）、`leaves`（每个被 V 网打分的叶子）。
**实测成本 0.76 ms/决策行**（`payload` 0.19 + `json.dumps` 0.39 + 落盘 0.18），相对 6~19 s 的决策
= **0.004%~0.01%**；默认关时**一个字节都不多写、搜索逐位不变**（§4.3 有三条证据）。

---

## §1 格式

文件：`<AZAI_SPARSE_UCB_DUMP_PATH>/sparse_ucb_dump_p<pid>.jsonl`（一进程一文件 ⇒ 8 jobs 并发不互相踩；
路径以 `.jsonl` 结尾时按文件用）。**追加写**、每行 `flush()` ⇒ 对局进行中就能 `tail`。

### 1.1 第一行：`kind=header`（每个文件一行）

```json
{"kind":"header","v":1,"pid":24000,"time":"2026-11-07T23:40:12","path":".../sparse_ucb_dump_p24000.jsonl",
 "cfg":{"rounds":[1,4,8],"horizon":16,"c_puct":1.0,"prior_mode":"prob",
        "prior_ckpt":"training_history/qnet_action/stats_mlp_bce_e30.pt","mask_mode":"fireable",
        "opp_minimax":true,"topk":0,"leaf":"caller(AntWarNetwork)","dump_cands":"chosen+hold",
        "dump_every":1,"dump_max":0,"dump_min_round":0,"dump_cd0":false},
 "note":"..."}
```

`v` = 格式版本（`DUMP_VERSION`，字段变动就 +1）。`cfg.leaf` 标明叶子值网是谁（`caller(...)` / `ckpt(...)`）。

### 1.2 每个决策点：`kind=decision`

```json
{"kind":"decision","v":1,
 "decision": 1,                  // 该 bridge 进程内的第几个决策（= FlatRolloutGreedy._decision_idx）
 "round": 155, "player": 0,      // 回合号（引擎 round_index）、我方座位（叶子值/Q 的视角）
 "n_iters": 64,                  // 每候选的 PUCT 迭代数（= AZAI_FLAT_ROLLOUTS）
 "chosen_index": 7,              // 本决策选中的候选下标（在 bundles 里）
 "root_state": {...},            // 见 §1.3
 "cands": [ {...}, {...} ]       // 每个被 dump 的候选一棵树（默认：选中的 + HOLD 候选）
}
```

`cands[i]` 的字段：

| 字段 | 含义 |
|---|---|
| `cand_index` | 该候选在 `bundles` 里的下标 |
| `chosen` | 是不是本决策被选中的那个 |
| `bundle` | 该候选的 op 列表 `[[op_type,arg0,arg1], ...]`（空 = HOLD） |
| `classes` | `bundle` 的 op_type 序列（方便按类聚合） |
| `score` | 该候选最终拿到的分（= 根 `W/N`；整个搜索就是按它 argmax） |
| `root_value` / `root_n` | 同上（冗余，方便只看标量） |
| `root_classes` | 根节点**合法类**列表（动作池，配 `prior_vec.p` 看先验） |
| `root_children` | 根节点每个**已建边**的 `{cls, prior, n, w, q, op}`（`op=null` = 该类还没被展开过） |
| `n_nodes` / `n_leaves` / `n_advances` / `n_illegal` | 这棵树建了多少节点 / 叶子评估几次 / `advance_round` 次数 / 非法 op 退化次数 |
| `tree` | `{nodes, edges, leaves}`（§1.4） |
| `prior_vec` | `{"p": [...]}`：根节点每个合法类的先验（与 `root_classes` 对齐） |

### 1.3 `root_state`（决策时刻的局面摘要，**我方视角**）

```json
{"round_index":155,"coins":[106,20],"cd_light":[0,21],"n_towers":[1,2],"n_ants":[4,9],
 "can_light":true,"base_hp":[31,37],"terminal":false}
```

`coins`/`cd_light`/`n_towers`/`n_ants`/`base_hp` 都是 `[P0, P1]`；`cd_light` = **闪电冷却**（`weapon_cooldowns[p][1]`，
0 = 可用）；`can_light` = `fireable_features(state, player, 1)[17] > 0`，即"我方此刻**能**放闪电"。

### 1.4 `tree`

`nodes`（DFS 编号，`id=0` 是根）：

```json
{"id":7,"parent":3,"in_cls":17,      // parent=父节点 id；in_cls=从父节点走下来的那条边的类
 "ply":1,"rounds_done":0,"mover":0,  // ⚠️ 见下"口径"
 "n":27,"w":-12.7952,"q":-0.473896,  // q = w/n（root_player 视角）；n=0 时 q=null
 "leaf_v":-0.473896}                 // 该节点**被当作叶子评估过**时的 V 网值；null=没当叶子过
```

`edges`：

```json
{"parent":3,"cls":17,"op":[[21,7,17]],"n":27,"w":-12.7952,"q":-0.473896,"child":7}
```

`leaves`（只列"真的被 V 网打过分"的节点；`n_leaves` = 它的长度）：

```json
{"node":7,"ply":1,"rounds_done":0,"leaf_v":-0.473896}
```

**口径**（读之前必须知道，否则会误读）：

* `ply`：树里第几层（`0..2K-1`；`ply//2` = 第几个稀疏回合，`ply%2` = 0:P0 / 1:P1）。
* `rounds_done`：该节点"已结算了几个回合"（相对 rollout 窗口起点）；叶子 = 从这里 `advance_round()`
  到 `horizon` 回合后的局面。
* `mover`：**在該节点做决策的一方**（0/1）。`Q` 恒为 **root_player 视角**（对手节点内部选路时取负，
  但 dump 里存的是原始 W/N，不做符号翻转）。
* `q = w/n` 就是 PUCT 里的 `Q(s,a)`（未访问 = null）；`n` 是访问数。
* `leaf_v` 是**同一个**叶子评估器（`_leaf_values_with`：`tanh` / `AZAI_LEAF_COIN_ALPHA` / terminal 全同口径），
  所以 `q` 在数值上 = 该子树所有 `leaf_v` 的均值（因为每条迭代给路径上每条边 +1 访问、+v 价值）。
* 根节点（`id=0`）的 `leaf_v` 一般非 null：第 1 条迭代走到根就停了（稀疏回合为空/终局）。

---

## §2 怎么开

| env | 默认 | 说明 |
|---|---|---|
| `AZAI_FLAT_SPARSE_UCB` | `0` | 稀疏臂总开关（dump 只在稀疏臂里有意义） |
| `AZAI_SPARSE_UCB_DUMP` | `0` | **dump 总开关**（`1` 才写） |
| `AZAI_SPARSE_UCB_DUMP_PATH` | `match_results/sparse_ucb_dump` | 目录（一进程一文件）或以 `.jsonl` 结尾=直接当文件 |
| `AZAI_SPARSE_UCB_DUMP_CANDS` | `chosen` | 落哪些候选：`chosen`（每决策 1 棵）/ `chosen+hold`（+HOLD 候选那棵，**看"闪电 vs 建塔"必开**）/ `all`（48 棵，慎用） |
| `AZAI_SPARSE_UCB_DUMP_EVERY` | `1` | 每 k 个决策落一行 |
| `AZAI_SPARSE_UCB_DUMP_MAX` | `0` | 每进程最多落多少行（0 = 不限） |
| `AZAI_SPARSE_UCB_DUMP_MIN_ROUND` | `0` | 只落 `round_index >= N` 的决策（跳过开局） |
| `AZAI_SPARSE_UCB_DUMP_CD0` | `0` | `1` ⇒ 只落"`can_light=true`"的决策（闪电决策专项） |
| `AZAI_SPARSE_UCB_DUMP_TREES` | `1` | `0` ⇒ **只记候选清单**（`bundle`/`classes`/`score`/`root_value`），不序列化树。配 `_DUMP_CANDS=all` + `_DUMP_CD0=1` 可看"阶段1 到底给了哪些候选"而不爆盘（见 `analyze_sparse_ucb_cand_light.py`） |

典型用法：

```powershell
# 主 A/B 的 A 臂（现在就是这么跑的）
$env:AZAI_FLAT_SPARSE_UCB="1"
$env:AZAI_CAND_MODE="unified"
$env:AZAI_SPARSE_UCB_DUMP="1"
$env:AZAI_SPARSE_UCB_DUMP_PATH="match_results/sparse_ucb_vs_unified_ab_20261107/dump"
$env:AZAI_SPARSE_UCB_DUMP_CANDS="chosen+hold"

# 只看闪电决策（体积再小一个量级）
$env:AZAI_SPARSE_UCB_DUMP_CD0="1"     # 或 MIN_ROUND=100 + EVERY=2
```

读一行看树（不用写脚本）：

```powershell
Get-Content .../dump/sparse_ucb_dump_p<pid>.jsonl -TotalCount 2 | Select-Object -Last 1 |
  & "D:/anaconda3/envs/pytorch-gpu/python.exe" -c "import json,sys; d=json.load(sys.stdin); print(d['round'], [(c['bundle'], c['score']) for c in d['cands']])"
```

`AZAI_SPARSE_UCB_DUMP_CANDS=chosen+hold` 的理由：**每候选各建一棵树 ⇒ 没有一棵树的根上同时有
"闪电 / 建塔 / 降级 / HOLD"四个候选**（候选是分开评的）。但 **HOLD 候选那棵树的根**就是**原局面**
（HOLD 不改变状态），它的根子正好是"这一回合能做哪些动作 + 每个动作的 Q/N" ⇒ 想比较"闪电 vs 建塔"
就看这一棵（§3 的例子）。

---

## §3 一个示例决策点（`round=155, player=0`，真实中局）

> 出处：`BASELINE_REP/71.log` 重放到第 155 回合的 P0 决策（离线单点复现，**与 A 臂同一条代码路径、
> 同一套 env**；A/B 对局里的 dump 是同一格式）。摘录见 `training_history/logs/_dump_example/`。

根状态（`root_state`）：`coins=[106,20]`、`cd_light=[0,21]`（我方闪电**可用**、对手在冷却 21）、
`n_towers=[1,2]`、`n_ants=[4,9]`、`base_hp=[31,37]`、`can_light=true`。

**HOLD 候选（未选中）那棵树的根子**（= 原局面的动作池，`n_iters=64`，树 60 节点 / 60 叶子）：

| 类 | 动作（op） | 先验 P | N | W | **Q=W/N** |
|---|---|---|---|---|---|
| **闪电 17** | `USE_LIGHTNING_STORM(21, 7,17)` | **0.4450** | **27** | −12.7952 | **−0.4739** |
| **建塔 0** | `BUILD_TOWER(11, 5,6)` | 0.3447 | 20 | −9.5956 | **−0.4798** |
| 降级 16 | `DOWNGRADE_TOWER(13, 19,-1)` | 0.1646 | 11 | −5.0017 | −0.4547 |
| HOLD 23 | （无 op） | 0.0277 | 1 | −0.4746 | −0.4746 |
| 升 HEAVY 1 | `UPGRADE_TOWER(12,19,1)` | 0.0052 | 1 | −0.5334 | −0.5334 |
| 升 QUICK 5 | `UPGRADE_TOWER(12,19,2)` | 0.0028 | 1 | −0.4778 | −0.4778 |
| 升 MORTAR 9 | `UPGRADE_TOWER(12,19,3)` | 0.0046 | 1 | −0.5076 | −0.5076 |
| 偏转 19 / 闪避 20 | `(23,…) / (24,…)` | 0.0041 / 0.0014 | 1 / 1 | −0.4928 / −0.5091 | −0.4928 / −0.5091 |

叶子 V（`tree.leaves`）：**n=60，mean=−0.4737，min=−0.5431，max=−0.3818，std=0.0346**；
按根类拆子树（每条边的 Q 应该 = 该子树叶子均值）：

| 根类 | 子树叶子数 | 叶子 V 均值 | min | max |
|---|---|---|---|---|
| 闪电 17 | 23 | **−0.4708** | −0.5133 | −0.3925 |
| 建塔 0 | 20 | **−0.4798** | −0.5431 | −0.4271 |
| 降级 16 | 11 | −0.4547 | −0.5061 | −0.3818 |

同时**被选中**的候选是 `[[11,4,9],[13,19,-1],[21,13,10]]`（三 op 组合：建塔+拆塔+升速），
`score=−0.3495`（明显高于 HOLD 候选的 −0.4748）；它的树只有 2 个根类（钱花光了）：
`降级 Q=−0.3852 (N=11)` / `HOLD Q=−0.3420 (N=53)`。

### 怎么读这组数

1. **树里确实把闪电算成"略优于建塔"**：`Q(闪电)=−0.4739` vs `Q(建塔)=−0.4798`，差 **+0.0059**；
   访问数 27 vs 20（先验 0.4450 vs 0.3447 —— **这一局面 cd==0 ∧ coins≥90，stats MLP 把闪电的先验
   顶到最高**，这也是"MLP 学到了时机"的直接证据）。
2. **但两者的绝对值都远低于"三 op 组合"那一手（−0.3495）** ⇒ 在**这一个决策点**上，搜索最后选了
   花钱组合而不是闪电。也就是说"闪电 Q 比建塔高一点点"并不足以让它被选（还有第三个更强的候选）。
3. **降级的 Q（−0.4547）比闪电/建塔都高**（n=11，样本少，噪声大）——这正是"闪电 vs 建塔"这种
   **差 0.006 的排序不可信**的原因：同一棵树的边之间 Q 的噪声量级就有 0.01~0.03（叶子 V 的 std=0.035，
   且每条边只 1~27 个样本）。
4. 离线判据实验（`docs/sparse_ucb_impl_20261107.md` §3.4）里 `Q(闪)−Q(建)` 的均值是 **+0.03（8-9/13 局面为正）**，
   本例 +0.006 与之同向但更小 ⇒ 与"这个信号很弱"一致。

---

## §4 体积与开销

### 4.1 每行多大

| 内容 | 体积 |
|---|---|
| 一棵树（≈48~60 节点 / 边 / 叶子，`h=16`、`N=64`） | **≈10~16 KB** |
| 一行 `chosen+hold`（2 棵树） | **17~32 KB**（离线实测平均 17.0；主 A/B 跑了 8 局后实测平均 **19.7 KB/行**） |
| 一行 `chosen`（1 棵树） | ≈9~14 KB |

一个 bridge 进程 = 一个座位 ⇒ 一局 400~450 回合 ≈ **400~450 个决策/进程**。
主 A/B 实测（2026-11-08 0:00，8 局进行到 ~round 90）：**717 决策行 / 13.8 MB**，
按此推算 **≈8~9 MB/局**、16 局 A 臂合计 **≈130~140 MB**（`match_results/` 是 gitignore，不入库）。

要更小：

* `AZAI_SPARSE_UCB_DUMP_CANDS=chosen`（砍一半）；
* `AZAI_SPARSE_UCB_DUMP_EVERY=2`（再砍一半）；
* `AZAI_SPARSE_UCB_DUMP_MIN_ROUND=100`（跳过开局：开局塔少、可选项少，信息量最低）；
* `AZAI_SPARSE_UCB_DUMP_CD0=1`（只留"闪电可放"的决策，最省，专供闪电分析）。

### 4.2 额外开销（实测，不含搜索）

```
payload()      0.19 ms   # 48 节点/边/叶子 走一遍
json.dumps()   0.39 ms   # 28.4 KB
write+flush    0.18 ms
--------------------------------
合计           0.76 ms / 决策行
```

相对**一次决策 6~19 s**（部署 N=64）⇒ **0.004%~0.01%**，可以认为免费。
（⚠️ 别拿"开/关 dump 各跑一次的决策墙钟"去估这个成本：机器上并发 8 局时墙钟抖动 ±20~35%，
远大于 dump 本身。）

### 4.3 三条"dump 不改搜索行为"的证据

1. **树级**：dump 改动前后（`code/test_match/_sparse_ucb_predump.py` = 改动前逐字拷贝）在 9 个
   (局面 × 候选) 上跑同一棵树的 `run(32)`：`root value`、**叶子值序列**、`n_nodes`/`n_advances`/`n_illegal`
   **逐位相同**（`code/test_match/smoke_sparse_ucb_dump.py` 的 A 段，全 ✅）。
2. **搜索级**：`AZAI_SPARSE_UCB_DUMP` 不设 vs `=1`，同一个局面同 seed 跑 `search()` ⇒
   `last_scores` 的 `float64` **逐字节相同**、选中候选相同（B 段，全 ✅）。
3. **结构性**：dump 的写入发生在 `best` 确定**之后**（`search()` 末尾），且不读也不写任何决策量；
   `_dump_ok=False`（默认）时连 `payload()` 都不会被调用（`run()` 里那句 `if self.cfg.dump` 直接跳过），
   `SparseUcbTree._root` 也不会保留。

（上面三条只在 A 臂上开 dump 时生效；B 臂（plain unified）根本没有稀疏树，也从不写 dump。）

---

## §5 复现 / 工具

```powershell
$P = "D:/anaconda3/envs/pytorch-gpu/python.exe"

# 零影响三条证据 + dump 成本（`_sparse_ucb_predump.py` = dump 改动前的逐字拷贝）
& $P -u code/test_match/smoke_sparse_ucb_dump.py

# 把 dump 读成人看的表（本文 §3 的数字就是这么来的）
& $P -u code/test_match/show_sparse_ucb_dump.py --path training_history/logs/_dump_example
& $P -u code/test_match/show_sparse_ucb_dump.py `
      --path match_results/sparse_ucb_vs_unified_ab_20261107/dump --limit 1 --light --max-decisions 5

# 只重跑本文 §3 那个示例决策点（落 training_history/logs/_dump_example/）
& $P -u code/test_match/show_sparse_ucb_dump.py --path training_history/logs/_dump_example --round 155

# A/B（A 臂自带 dump）→ match_results/sparse_ucb_vs_unified_ab_20261107/dump/
bash code/test_match/_sparse_ucb_ab.sh
```

`show_sparse_ucb_dump.py` 的开关：`--path`（文件或目录）、`--limit`（目录取前 N 个文件）、
`--max-decisions`、`--round`、`--light`（只看 `can_light=true`）、`--no-leaves`。

---

## §6 v3（2026-11-13）：每候选**叶子值分布** `cands[].leaf_n / leaf_mean / leaf_std`

开关：**`AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1`**（默认 **0**；还要求 `AZAI_SPARSE_UCB_DUMP=1`）。
默认 0 时 dump 与 v2 **逐字节相同**（三个字段根本不出现），搜索也零开销
（`SparseUcbTree._leaf_by_cand is None` ⇒ `run()` 里那段不执行）。

| 字段 | 含义 |
|---|---|
| `leaf_n` | 该候选名下收集到的叶子值个数（= 该候选在根上被访问的次数；实测 `leaf_n == n_visits`） |
| `leaf_mean` | 这些叶子值的均值 |
| `leaf_std` | **总体**标准差（`ddof=0`：这 N 个数就是该候选的全部迭代，不是抽样）；**N<2 ⇒ `null`** |

口径：

* 叶子值 = 每次 PUCT 迭代 `_leaf_value()` 的返回（含 `AZAI_LEAF_*` 各项加成后的最终值）；
* 归属**只按候选层**：per-decision 形态（`AZAI_SPARSE_UCB_PERDECISION=1`）记到"这次迭代从根上
  走出的那个候选"名下；per-candidate 形态（每候选一棵树）整棵树 = 一个候选，只有一个桶；
* **树的内部节点不单独统计**（只落 `nodes[].leaf_v` 那个逐节点的瞬时值），避免 3000 节点 × 64 值的内存/写盘；
* `cands[i]` 的三列与 `cands[i].n_visits` 同一行对齐 ⇒ 可以直接拿 `leaf_mean/leaf_std` 和 `score`
  （=根 W/N）做"不确定性 vs 搜索 Q"的诊断。

header 的 `cfg` 里多一个 `dump_leaf_stats`（0/1），`v` 从 2 升到 **3**。

```jsonc
// header（片段）
"cfg":{"...": "...", "dump_trees":true, "perdecision":true, "dump_leaf_stats":true}
// cands[i]（片段；仅 LEAF_STATS=1 时有这三列）
{"cand_index":0,"chosen":true,"bundle":[],"classes":[],"score":0.081246,
 "n_visits":68,"leaf_n":68,"leaf_mean":0.081246,"leaf_std":0.018571}
```

体积：每候选多 ~50 字节（相对整棵树 ~1 MB/决策可忽略）。采集侧的实测外推见
`docs/collect_v3_full_runner_20261113.md` §1.4。
