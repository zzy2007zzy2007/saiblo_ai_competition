# 192 局完整数据采集（collect_v3_full）：脚本 + 两个新数据字段 + 冒烟

日期：2026-11-13 / 2026-11-14（**只准备，不启动**——等 lightning_k 第二批跑完由人手动启动）
计划：`docs/plan_collect_192_full_20261113.md`（定稿）
采集器：**`code/my_ai/az_intent/az_selfplay.py`**（就是采 `collect_v2_s1` 那个 unified selfplay 采集器，没换）

---

## §0 一句话

`bash code/run_logged.sh collect_v3_full_192 bash code/test_match/_collect_v3_full_192.sh`
⇒ 192 局 unified selfplay（96 seed × 2 批）、`.npz` + `.ents.jsonl` + `.cand.jsonl` + `.replay.json` 对齐
`collect_v2_s1`，另加 **`kills_me`/`kills_opp`（逐决策击杀数）** 和 **dump 的 `cands[].leaf_mean/std`
（每候选叶子值分布）**。

---

## §1 三个改动（代码）

### 1.1 dump 新字段：每个候选的叶子值分布（`cands[].leaf_mean` / `leaf_std` / `leaf_n`）

**位置**：`code/my_ai/az_intent/sparse_ucb.py`

| 位置 | 改动 |
|---|---|
| `SparseUcbConfig.__init__` / `__slots__` | 新增 `dump_leaf_stats`（env `AZAI_SPARSE_UCB_DUMP_LEAF_STATS`，默认 0） |
| `config_from_env()` | 读上面那个 env |
| `SparseUcbTree.__init__` | `self._leaf_stats = bool(cfg.dump and cfg.dump_leaf_stats)`；`self._leaf_by_cand = {} if self._leaf_stats else None`（**默认 None ⇒ `run()` 里那段不执行，零开销**） |
| `SparseUcbTree.run()` | 每次迭代拿到 `v = self._leaf_value(node)` 之后：**按"这次迭代从根上走出的那个候选"记一笔**（per-decision：`path[0].edge.cls` = 根上候选下标；per-candidate：一棵树 = 一个候选，桶键 `None`） |
| `run()` 的返回 | `out["cand_leaf"] = [leaf_stat_summary(...)]`，与 `cand_n`/`cand_q` **逐条对齐** |
| `leaf_stat_summary()`（新函数） | `{"n", "mean", "std"}`；`std` 用**总体标准差**（`ddof=0`：这 64 个数是该候选的全部迭代，不是抽样）；**叶子值 <2 个 ⇒ `std = None`**（1 个样本的 std 不能写 0.0 伪装"很稳"） |
| `dump_decision()` | 新增入参 `cand_leaf`（per-decision 专用：一棵树覆盖全部候选 ⇒ `outs[i]` 全是 None）；开关开时给 `cands[i]` 加 `leaf_n`/`leaf_mean`/`leaf_std` |
| `get_dump_writer()` header | `cfg.dump_leaf_stats` |
| `DUMP_VERSION` | 2 → **3** |

**归属口径**（重要）：只对**候选层**收集——per-decision 时是"根的第 1 层（候选）子树里的全部叶子值"，
**树的内部节点不单独收集**（否则 3000 个节点各存一份 64 值列表，内存/开销都不值）。
⇒ 每个候选拿到的叶子值个数 = 该候选在根上被访问的次数（实测 **`leaf_n == n_visits`，786/786 全等**，
因为一次访问必到一个叶子）——所以"每个候选 64 个叶子值"在 48 候选 × 64 迭代的 per-decision 预算下
就是"每候选平均 64 个"（PUCT 会动态分配，实际 30~90 个/候选）。

**零开销**：`AZAI_SPARSE_UCB_DUMP_LEAF_STATS` 不设/设 0 ⇒ `_leaf_by_cand is None` ⇒ `run()` 里
连 `if` 都进不去，`out` 里**没有** `cand_leaf`，dump 里**没有** `leaf_*` 三个字段（与 v2 逐字节一致）。
另外 dump 总开关 `AZAI_SPARSE_UCB_DUMP=0` 时也不收集（`_leaf_stats` 要求 `cfg.dump`）。

**唯一非叶子值的附加成本**：本来 `run()` 每迭代就有一次 `float(v)`，现在多一次 `dict.get` + `list.append`。

**接线**：`code/my_ai/az_intent/flat_rollout_greedy.py` 的 per-decision dump 分支把
`self.last_perdec["cand_leaf"]` 透传给 `dump_decision(cand_leaf=...)`；per-candidate 分支不用改
（`outs[i]` 里已经带 `cand_leaf`，`dump_decision` 自己取 `[0]`）。

### 1.2 采集字段：逐决策击杀数（我方 / 敌方）

**位置**：`code/my_ai/az_intent/az_selfplay.py`

* `_ant_kill_snapshot(state)` → `(P0 蚁表, P1 蚁表, P0 基地血, P1 基地血)`，蚁表 = `{ant_id: (kind, age)}`；
  **只读、不 clone 状态**（比 `state.clone()` 便宜，且不持有引擎对象）。
* `_kills_from_snapshot(snap, after, victim)` → `victim` 方蚂蚁在「快照 → after」之间**被击杀**的数量。
  **口径逐字照 `sparse_ucb.SparseUcbTree._kills_between`**：

  ```
  消失 = 击杀 + 老死(工蚁 kind==0 且 age>=65) + 抵达基地(victim 基地血下降数)
  ⇒ 击杀 = len(消失) − 老死 − 抵达        （下界 0；不数"受伤"，不数"新生成"）
  ```

* 窗口 = **本回合结算后**（`advance_round()` 之后）的状态：

  | 列 | 含义 |
  |---|---|
  | `kills_me` | 我方击杀的敌方蚁数 = `_kills_from_snapshot(snap, end_of_round, victim=1-player)` |
  | `kills_opp` | 敌方击杀的我方蚁数 = `_kills_from_snapshot(snap, end_of_round, victim=player)` |

  ⚠️ 为什么不用"只 apply 我方 op 之后"：闪电是 apply 时结算的，但**塔/蚁的战斗发生在
  `advance_round()`**，只算 apply 那一步几乎恒为 0（实测：闪电 apply 后 1 只，再 advance 后 2 只）。
  一个回合里 P0 的窗口 = [P0 决策 → 回合末]、P1 的窗口 = [P1 决策 → 回合末]，两列各自不重复计数。

* 落盘：`*.npz` 新字段 **`kills_me` / `kills_opp`，`int16`，shape `(N,)`**（N = 该局决策点行数，与
  `board`/`stats` 逐行对齐）。`.ents.jsonl` / `.cand.jsonl` **格式不动**（旧消费者不受影响）。
* 每局还会在 stdout 打一行：`[collect] seed=... samples=... kills_me=.. kills_opp=.. -> xxx.npz`。

### 1.3 采集脚本（复用现有采集器）

`code/test_match/_collect_v3_full_192.sh`。要点：

* **配置 = `_us_vs_external.sh` 的 `BASE` 逐字全量**（用户 2026-11-13 拍板：不精简、不删，防隐式依赖；
  脚本里按 **✅ 起作用 / ❌ 历史遗留** 逐项标注了），只在 BASE 上**叠加**：
  `AZAI_CAND_MODE=unified`、`AZAI_FLAT_SPARSE_UCB=1`、`AZAI_SPARSE_UCB_PERDECISION=1`、
  **`AZAI_SPARSE_UCB_PRIOR_MODE=uniform`**（树内部不用 stats_mlp 先验 ⇒ 蒸馏「搜索 Q」更纯粹；
  `cand_root` 本来就硬编码均匀），以及 dump 那几项。
* **192 局 = 96 seed × 2 批**：批 A `9000400..9000495`、批 B `9000500..9000595`。
  ⚠️ 实测既有语料用的是 **`9000000..9000255`**（`training_history/collect_v2_s1`，`fireable_v1` 同源），
  所以**不能**从 9000200 起（会和它重叠 ~56 局）；新范围从 **9000400** 起，与既有语料零重叠。
  自对弈每局**同时覆盖两个座位**（P0/P1 都是我们的搜索，逐决策都落盘）⇒ "96 seed × 2 座位"
  落地为两批各 96 局。
* 采集器参数逐字沿用 `collect_v2_s1` 那次：`--iterations 256 --max-depth-rounds 4 --k 24
  --native-engine --skip-single-candidate --search unified --write-npz --cand-k 48 --flat-rollouts 64
  --flat-horizon 16 --flat-batch 32 --flat-mode random --flat-random-side opponent --flat-prob-mode decay
  --flat-decay-c 1.0 --flat-decay-k 3.0 --flat-share-prefix 1 --flat-seed 53 --search-total-rounds 49152
  --dump-cand 1 --dump-replay 1`。
* **断点续采**：脚本先扫 `$OUT/az_selfplay_seed*.npz`，只把缺的 seed 用
  （新加的）`--seeds 9000400,9000401,...` 传给采集器 ⇒ 同一条命令原样再敲就只补没采完的局。
* `--seeds` 是这次给 `az_selfplay.py` 新加的参数（`--seed/--games` 的 `seed*10000+g` 规则默认不变，
  逐位兼容）；`mp.Pool(workers)` 的并行方式不变。
* 并发 `WORKERS=8`（总进程数 ≤ 16 的纪律），每批输出 `tee` 到 `$OUT/logs/block_<批>_<时间>.log`。

**用法**：

```bash
# 正式采集（192 局；等 lightning_k 跑完再敲）
bash code/run_logged.sh collect_v3_full_192 bash code/test_match/_collect_v3_full_192.sh

# 冒烟（1 局、40 回合、1 进程、写到 training_history/_smoke_collect_v3/）
SMOKE=1 MAX_ROUNDS_SMOKE=40 bash code/test_match/_collect_v3_full_192.sh

# 改规模 / 改抽样
GAMES=48 SEED_A=9000600 SEED_B=9000700 WORKERS=6 bash code/test_match/_collect_v3_full_192.sh
DUMP_EVERY=4 bash code/test_match/_collect_v3_full_192.sh        # 体积 /4
```

### 1.4 体积（**实测外推**，不是拍的）

`AZAI_SPARSE_UCB_DUMP_EVERY=1`（用户 2026-11-13 拍板：每决策都 dump）：

| 量 | 值 | 来源 |
|---|---|---|
| 每迭代 dump 字节 | **410 B/迭代** | 真实中局 dump：`match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk050/dump_a`（137 决策：中位 183 KB / p90 823 KB / max 2 MB；`n_cand=48` ⇒ 1.3 MB） |
| 每决策迭代数 | `n_cand × 64` | per-decision：总迭代 = 候选数 × 每候选迭代 |
| `n_cand` 分布 | 均值 **12.5** / 中位 8 / p90 31 / max 48 | `collect_v2_s1` 的 60 局真实 npz |
| 每局决策点 | **684** | 同上（60 局 41,054 个） |
| ⇒ 每决策 dump | 均值 **0.33 MB** | —（本次冒烟实测 135 KB 中位 /1.3 MB max，均值 0.33 MB） |
| ⇒ 每局 dump | **~224 MB** | 684 × 0.33 MB |
| ⇒ **192 局 dump** | **~43 GB** | D 盘剩 150 GB，够；脚本里带剩余空间预检（<60 GB 会警告） |

嫌大：`DUMP_EVERY=2` ≈ 22 GB、`=4` ≈ 11 GB。`.npz` 本身 ~1.4 GB（按 collect_v2_s1 的 1.92 GB/256 局折算）。

---

## §2 冒烟结果（2026-11-14 00:26，1 局 40 回合，1 进程）

```
SMOKE=1 MAX_ROUNDS_SMOKE=40 bash code/test_match/_collect_v3_full_192.sh
  [collect] seed=9000400 samples=80 kills_me=7 kills_opp=7
  [cost] 回合=40 决策=80 总=5.0 min | 每决策 中位 1794 ms p95 13053 ms
  npz: 1 / replay: 1 / cand: 1 / dump: 1 个文件 26 MB, 81 行
```

| 检查 | 结果 |
|---|---|
| dump 落盘 | ✅ 1 个文件 81 行 = 1 header + **80/80 决策**（`every=1` 全覆盖） |
| header `cfg` | ✅ `v=3`、**`prior_mode=uniform`**（叠加生效）、`dump_leaf_stats=true`、`perdecision=true`、`dump_cands=chosen`、`dump_every=1` |
| `cands[].leaf_mean/leaf_std` | ✅ **786 个候选，0 个缺字段**；`leaf_n == n_visits` **786/786 全等**；`leaf_std` 中位 0.038（范围 0.012~0.110，全部非 null） |
| `kills_me`/`kills_opp` | ✅ `int16 (80,)`；sum 7/7、**6 个决策非零**、单决策 max 2 |
| 旧格式兼容 | ✅ 13 个旧 npz 字段**一个不缺**；`build_value_cache_from_npz.py --src <冒烟目录>` 正常建出 80 行 cache |
| replay 可重放 | ✅ `verify_replay.py`：`1/1 通过，ok=True mismatches=0` |
| `AZAI_SPARSE_UCB_DUMP_LEAF_STATS=0` 零开销 | ✅ 单元级验证（`_leaf_by_cand is None`；`out` 无 `cand_leaf`；dump 里**没有** `leaf_*` 字段） |

另外两个**独立单元级**冒烟（不依赖假数据，直接打真引擎）：

* **击杀口径**（`_ant_kill_snapshot`/`_kills_from_snapshot`）：220 回合纯 `advance_round` 里
  P0 击杀 35 / P1 击杀 35（对称，合理）、抵达 44/44、老死 0，且**每一回合**都满足恒等式
  `消失 == 击杀 + 老死 + 抵达`；闪电落点实验里 kills_me = 1（apply 后）→ 2（advance 后）✅。
* **叶子值分布字段**：per-decision（2 候选 × 32 迭代 → `cand_leaf` 逐条对齐、总数 64）、
  per-candidate（长度 1）、开关关（无字段）三种形态全过。

---

## §3 数据清单（对应方案 §2）

| 方案编号 | 数据 | 本次落在哪 |
|---|---|---|
| A1 | 引擎状态序列 | `*.replay.json`（`verify_replay.py` 逐位校验过格式） |
| A2/A3/A4 | board/stats/player、chosen 动作、value_target | `*.npz`（与 collect_v2_s1 同字段） |
| **A5** | **击杀数逐决策** | `*.npz` 的 **`kills_me`/`kills_opp`**（新增） |
| B1/B2/B6 | 候选清单（bundle/class/score/prior）+ n_visits + Q + 阶段 1 bandit | dump `cands[]` 的 `bundle/classes/score/q/n_visits` + `root_state` |
| **B3** | **叶子值分布** | dump `cands[].leaf_mean/leaf_std/leaf_n`（新增） |
| B4/B5 | 根状态摘要、叶子细节 | dump `root_state`、`cands[].tree.nodes[].s` / `leaves[].info(+kills/builds/lightnings)` |
| B7 | 中选候选完整树 | dump `cands[chosen].tree`（`DUMP_CANDS=chosen`） |
| **B8** | **采样批动作路径** | `code/test_match/extract_action_paths.py`（**已实现**，见 §4） |

---

## §4 B8「动作路径」（搜索计划）—— 已实现 + 一个 TODO

**已实现**：`code/test_match/extract_action_paths.py`（只读 dump）。口径：

* per-decision 的树**第 1 层是候选**（根上每条的 `op` = 整个候选 bundle、`cls` = 候选下标，
  **不是**动作类）；**第 2 层起**才是 24 类动作（`cls` 0..23 + 真实 op 落点）；
* 路径终点 = **没有已展开子节点**的节点（⚠️ 不是"有 `leaf_v`"：树里每个节点首次被访问时都会被
  当叶子估一次值，按 `leaf_v` 判会把所有路径截在深度 1 —— 踩过）；
* 每条路径给 `weak_n`（路径上最弱一环的访问数）、`top_n`、`leaf_v`、终点局面 `leaf_s`；
* 每个决策额外给 **`pv`**（主变例 = 每层走访问数最大的子边，最像"搜索认定的主线"）。

```bash
$PY code/test_match/extract_action_paths.py --dump training_history/collect_v3_full/dump \
    --pick 200 --max-paths 20 --out training_history/collect_v3_full/paths_sample.jsonl
# 分三批（闪电 / 建塔 / 深局）：
$PY ... --require-can-light 1 --pick 50 --out .../paths_light.jsonl
$PY ... --require-class 0    --pick 50 --out .../paths_build.jsonl
$PY ... --round-min 120      --pick 50 --out .../paths_deep.jsonl
```

实测输出（冒烟 40 回合的那棵真树）：

```
round=0 p1 cand#1[11,11] tree=1217节点
  PV = cand#1(n86) → HOLD(n43) → DOWNGRADE(n21) → DOWNGRADE(n10) → BUILD_BASIC(n3) → BUILD_BASIC(n1)
```

**TODO（备选口径，不阻塞本次采集）**：本脚本吃的是 `DUMP_CANDS=chosen` 的 dump。虽然 payload 里
**每个候选的子树其实都在**（只是 `cands[]` 记录只有中选那条挂了 `tree`），但若以后想要
"**每个**决策点 × **每个**候选的完整树"（而不是每决策一棵），可以单独小规模采 ~10 局
`AZAI_SPARSE_UCB_DUMP_CANDS=all`（体积 ×候选数，只适合 10 局量级）再抽 200 个决策点；
两条口径一致，取舍只在"成本 vs 覆盖"。

---

## §5 复现

```powershell
$P = "D:/anaconda3/envs/pytorch-gpu/python.exe"

# 冒烟（~5 min 单核；产物在 training_history/_smoke_collect_v3/）
bash -lc 'cd /d/2026智能体大赛_新2_distill && SMOKE=1 MAX_ROUNDS_SMOKE=40 bash code/test_match/_collect_v3_full_192.sh'

# 验收
& $P code/test_match/verify_replay.py --dir training_history/_smoke_collect_v3 --glob "*.replay.json" --quiet
& $P code/test_match/extract_action_paths.py --dump training_history/_smoke_collect_v3/dump --pick 3 --summary

# 正式采集（192 局）—— **现在别跑**，等 lightning_k 第二批结束
bash code/run_logged.sh collect_v3_full_192 bash code/test_match/_collect_v3_full_192.sh
```
