# E26：平局键 `random` vs `x` —— 采集分布 A/B + **部署推理侧平局审计**（2026-11-26）

> **一句话**：先查了"部署时位置平局怎么处理"（任务①）——**部署侧根本就是同一份 s1hp 平局键代码、
> 同一个默认值 `x`**（`pos_menu_ppo.py:181-184`），只是它只决定 top-8 名单，最后还要过阶段 2 的
> 64 次 rollout 搜索（那里退化成 `np.argmax` = 取第一个候选）。所以"训练偏、推理不偏"这个假设
> **不成立**；真正的不一致是**平局键的作用面**（训练 = argmax 直接定落点；部署 = top-8 + 搜索投票），
> 外加 catalog 那一路确实训练/部署各用一套键。
>
> **A/B（5 iter，其余全同 E25a）**：`random` 把**采集**分布真的摊平了 —— 建塔落在"贴自家那一列"
> （`dx=0`）的比例 **43.94% → 14.21%**、最热单格占比 **11.09% → 2.50%**、座位归一后的**有效落点数
> `exp(H)` 29.57 → 46.04**；而两臂的训练读数**同量级**（`upg_l1` 1433 vs 1364 +5.1%、`entropy`
> 0.498 vs 0.496、`hold_pct` 65.58 vs 66.56、`coins_p50` 67.1 vs 69.2、`clip_frac` 0.0090 vs 0.0105、
> gates 6/6 全过）⇒ **不伤训练，分布确实变了（§3–§4）**。
>
> **可复现性：✅ 同 seed 逐位相同**（8 workers，两次 1-iter 跑：`train.jsonl` 除计时字段全同、
> **2654/2654 条逐决策落点记录全同**、csv sha256 相同、ckpt 的**权重 + Adam 动量张量全同**）
> ⇒ `random` 的随机源本来就是"局面指纹派生"的纯函数，**不是全局 `np.random`，不需要修种子**（§5）。
>
> **建议**：采集侧可以切 `random`，但必须**同时**在部署 bridge 开同一个 env；`CATALOG_TIEBREAK=random`
> **不建议**设成默认（部署侧没有对应实现，单切会新增不一致）。本实验**没有改任何默认值**（§6）。

---

## 0. 背景与任务

用户关心的是：训练采集时位置由 `AZAI_PPO_V3_POS_SOURCE=s1hp` 选，它的平局键
`AZAI_S1HP_TIEBREAK` 默认 `x` ⇒ 同分恒取 `-x`（更靠**我方**基地的格子）；而部署时位置由搜索/网络选，
**不用** s1hp 的平局键 ⇒ 担心"这是系统性偏向一类格子 ⇒ 训练分布 ≠ 推理分布"。

已知证据（`docs/m51_tiebreak_random_20261122.md`）：建塔决策里 **78.3%** 的最高分被 ≥2 个格共享，
34.3% 的决策所有候选分都是 0；现役破平键 `(Δhp, −x, −y)` ⇒ 平局恒取 x 最小。M51 已加开关
`AZAI_S1HP_TIEBREAK`（`x` = 现状逐位不变 / `random` = 同分里均匀随机、同 seed 可复现），并在
**部署镜像 16 局**里测过：A(random) 让"落在最小 x"从 20.7% 降到 13.2%（B 坐 P0 有 40.3% 的建塔压在
x=4，A 只有 17.9%），强度上 56.2% W-L 不显著变差。

**本实验（E26）**补的是另外两件事：
1. **推理侧到底怎么破平**（本文件 §1，决定"要不要改"）；
2. **采集分布**（不是部署分布）在 random 下是否真的散开 —— 5-iter 训练 A/B + 逐决策平局明细
   （§3–§4），以及 random 是否**按 seed 可复现**（§5）。

---

## 1. 任务①：部署推理侧的平局处理（**file:line 证据 + 结论**）

### 1.1 部署链路（M43 臂 = 现役评测口径）

`code/test_match/az_bridge_ai_ppo_e3.py:23-42` 的 `BASE` 字典钉死了这条链：

| env | 值 | 含义 |
|---|---|---|
| `AZAI_MODE` | `pos-only` | 位置由规则/搜索选，类由网络选 |
| `AZAI_POSPIN` | `ppo` | 阶段 1 的候选菜单 = **PPO 类先验菜单** |
| `AZAI_POSPIN_PPO_KPOS` | `8` | 每个类最多进 **8 个位置**候选 |
| `AZAI_POSPIN_PPO_BUILD_SCORE` | `s1hp` | 建塔那 8 个格**由 s1hp 打分排序** |
| `AZAI_SEARCH` | `flat` | 阶段 2 = `FlatRolloutGreedy`（64 次 rollout/候选） |

接线：`code/test_match/az_bridge_ai.py:1391-1406`（`POSPIN=ppo` ⇒ `make_ppo_menu_fn`，
`_pospin_eff="argmax"`）⇒ `code/test_match/pos_menu_ppo.py:225-282` 的 `__call__` 就是阶段 1 的
`candidate_fn` ⇒ `code/my_ai/az_intent/bundle_mcts.py:733-752`（**接管就完全跳过策略采样**，
菜单先验 = 均匀 `1/len(ext)`）⇒ 阶段 2 `flat_rollout_greedy.py:749-1126`。

### 1.2 三层平局，逐层给证据

**第 1 层：哪些格进 top-8 —— 就是 s1hp 的平局键（和训练同一份代码、同一个默认值）**

`code/test_match/pos_menu_ppo.py:174-194`（`PpoMenu.positions`，类 0 建塔 / 类 17 闪电）：

```python
179:  # **M51**：平局键（`AZAI_S1HP_TIEBREAK`，默认 `x` = 现状逐位不变）。
181:  if s1hp_tiebreak() == "random":
182:      order = order_cells_s1hp(scores, state=state, player=player, cls=cls)
183:  else:
184:      order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
190:  for (x, y), _v in order[: self.k_pos]:
```

⇒ **部署侧读的是同一个环境变量 `AZAI_S1HP_TIEBREAK`、默认也是 `x`**（`s1hp_tiebreak()` 见
`code/my_ai/az_intent/light_s1hp.py:103-108`）。所以"部署不用 s1hp 的平局键"这个前提**不成立**：
M43 口径的部署菜单**就是** s1hp 排序 + `x` 破平。

**第 2 层：8 个候选里选哪个 —— 连续分数 argmax，精确并列时"取第一个"**

`code/my_ai/az_intent/flat_rollout_greedy.py:1069-1077`：

```python
1070:  if not np.isfinite(_selection).any() or np.nanmax(_selection) - np.nanmin(_selection) < 1e-9:
1071:      best = int(np.argmax(priors)) if priors.size else 0
1072:  else:
1073:      best = int(np.nanargmax(np.where(np.isfinite(_selection), _selection, -np.inf)))
```

* `_selection` = 每候选的 rollout 均值（连续） ⇒ 现实里**几乎不会有真平局**；
* 真退化（全 NaN / 极差 < 1e-9）⇒ `np.argmax(priors)`。菜单路径的先验是**均匀的**
  （`bundle_mcts.py:737` `pri = 1.0/len(ext)`）⇒ `np.argmax` 返回**下标 0**，即
  **菜单第一条 = s1hp 排序的第一名 = 并列里 x 最小的那格**；
* `flat_rollout_greedy.py:1058-1077` 的 Q 网混合（`AZAI_QNET_S2_MIX`，默认 0）也走同一条 argmax。

这条"取第一个"在文件里自己写着：`flat_rollout_greedy.py:726-727`
"`argmax` 在多份相同分数上是任意取的（`np.argmax` 取第一个，其实还好）"。

**第 3 层：兜底路径（菜单为空 / 其它搜索器）—— 同样是"取第一个"**

| 位置 | 逻辑 | 平局行为 |
|---|---|---|
| `code/my_ai/az_intent/bundle_mcts.py:1373` | `chosen = int(np.argmax(visits))`（MCTS 访问数） | first |
| `code/my_ai/az_intent/bundle_mcts.py:1398` | `policy[int(np.argmax(visits))] = 1.0` | first |
| `code/my_ai/az_intent/bundle_mcts.py:660` | `AZAI_CANDS=topk` 时候选排序 `(-am[c][x,y], x, y)` | **(x,y) 字典序** |
| `code/test_match/pos_menu_ppo.py:221` | catalog 类的位置排序 `(-score, y, x)` | **(y,x) 字典序**（注意不是 x 优先，且**忽略** `AZAI_PPO_V3_CATALOG_TIEBREAK`） |
| `code/my_ai/az_intent/ppo_v3_pos.py:677-679` | `_pos_super_fallback`（18-20 兜底）注释"(x,y) 字典序（确定性）" | 字典序 |

> 注：`pos_menu_ppo.py:195-203` 里 21/22（基地升级）和 16/18/19/20 走 `_catalog_positions`，
> 建塔/闪电走 s1hp；所以 M43 口径下**位置层只有 0/17 是 s1hp**，其余是 catalog 系。

### 1.3 训练的平局处理（对照）

| 位置 | 类 | 键 | 默认 |
|---|---|---|---|
| `code/my_ai/az_intent/ppo_v3_pos.py:590-594`（`_pos_build`） | 0 建塔 | `max(key=(Δhp, −x, −y))` / `order_cells_s1hp(...)[0]` | `x` |
| `code/my_ai/az_intent/ppo_v3_pos.py:612-616`（`_pos_lightning`） | 17 闪电 | 同上 | `x` |
| `code/my_ai/az_intent/ppo_v3_pos.py:738-768`（`_pos_catalog`） | 1-16/18-20 | `>` 严格比较 ⇒ **枚举顺序第一个**（`return ties[0]`，:768）；`AZAI_PPO_V3_CATALOG_TIEBREAK=random` 时均匀抽（:765-767） | `first` |
| `code/my_ai/az_intent/light_s1hp.py:149-190`（`order_cells_s1hp`） | 0/17（M51 唯一实现） | 同分 `==` 段 `random.Random(局面指纹)` 打乱 | `x` |

### 1.4 结论：训练 / 推理**在哪里**一致、**在哪里**不一致

| 维度 | 训练（`--pos-source s1hp`） | 部署（M43：`POSPIN=ppo`+`SEARCH=flat`） | 一致？ |
|---|---|---|---|
| 建塔/闪电的**平局键** | `(Δhp, −x, −y)`（`AZAI_S1HP_TIEBREAK`，默认 `x`） | **同一个函数、同一个 env、同一个默认值**（`pos_menu_ppo.py:181-184`） | ✅ **一致** |
| 平局键的**作用面** | argmax：**平局键直接决定执行哪一格**（`_pos_build` 只取第 1 名） | 只决定 **top-8 的成员与顺序**；最终由 64 次 rollout 的连续分数 argmax 决定 | ❌ **不一致**（训练里平局键 100% 决定落点；部署里只是短名单） |
| 候选宽度 | 每类只执行 **1 格**（argmax） | 每类 **8 格**进搜索 + HOLD | ❌ 不一致（训练永远看不到第 2..8 名） |
| 真并列（连续分数相同）的兜底 | 不存在（键是字典序/derived RNG） | `np.argmax` ⇒ **first**（`flat_rollout_greedy.py:1070-1073`；`bundle_mcts.py:1373/1398/660`） | — |
| catalog 类（1-16/18-20） | `first` = **枚举顺序第一个**；`AZAI_PPO_V3_CATALOG_TIEBREAK=random` 可换成抽签 | `(-score, y, x)` **字典序**，且**不读** `AZAI_PPO_V3_CATALOG_TIEBREAK`（`pos_menu_ppo.py:221`） | ❌ 两套键（见 §7 边界 1） |

**所以**：用户的担心**部分成立**——落点分布确实被平局键系统性压在一列上，而且**训练侧被压得更硬**
（argmax 直接落子）。但"改成 random ⇒ 训练分布不再等于推理分布"这个推论是**反的**：
只要**两侧一起**开 `AZAI_S1HP_TIEBREAK=random`（bridge 读同一 env，M51 已有 `az_bridge_ai_m51_tierandom.py`
这种开法），两边的短名单生成规则就仍然一致，而且**都不会**再被 `−x` 压在一列；
只改训练侧（本次 A 臂的 `AZAI_PPO_V3_CATALOG_TIEBREAK=random` 就是这种）才会**新增**偏差。

---

## 2. 任务②：A/B 设置

| | 臂 | 开关 | out-dir |
|---|---|---|---|
| **A（挑战）** | `AZAI_S1HP_TIEBREAK=random` + `AZAI_PPO_V3_CATALOG_TIEBREAK=random` | 两个平局键都随机 | `training_history/_e26_tiebreak_random` |
| **B（对照）** | 默认（`x` / `first`） | 现状 | `training_history/_e26_tiebreak_x` |

其余**逐字同 E25a**（`training_history/runs/20261126_124915_e25a_g995/cmd.txt`）：

```
--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0
--gamma 0.995 --iters 5 --games-per-iter 32 --workers 8 --minibatch 4096
--ckpt-every 20 --seed 0 --device cuda
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0
--goal-bias-eta-end 0.2 --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8
--goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1
--goal-bias-table code/test_match/goal_bias_table_a1.json
```

外加（**只观测、不改决策**）：

```
AZAI_PPO_V3_POS_MAX_MS=2000                 # 同 E25a
AZAI_S1HP_TIE_REC=1                         # 逐决策"平局明细"（新增，默认关）
AZAI_S1HP_TIE_REC_DIR=<out-dir>/_tie_rec    # 每局落 jsonl（按 pid 分文件）
```

**两臂串行**（一次只跑一个 8-worker 任务；E25a 训练期间不起臂），每条命令都过
`bash code/run_logged.sh`。

### 2.1 为什么需要"逐决策平局明细"（`AZAI_S1HP_TIE_REC`）

要证明"random 真的改变了**采集**分布"，只看落点 x 直方图不够——还得知道**这一步的最高分被几格共享、
随机后选中的是并列里的第几格**。这两件事只有打分函数当下知道，所以记录点放在
`code/my_ai/az_intent/ppo_v3_pos.py:590-594 / 612-616`（`_pos_build` / `_pos_lightning`，
两臂**共用**这段），累加器在 `code/my_ai/az_intent/light_s1hp.py:188-238`（`record_choice` /
`drain_tie_rec`），落盘在 `code/my_ai/az_intent/ppo_v3_collect.py:1274-1315`（`_play_games` 调
`_dump_tie_rec`，worker 每局 drain 一次）。默认（env 未设）⇒ 一次 `os.environ.get` + 立刻返回，**行为零变化**
（自检见 §2.2）。

单条记录：`cls, player, x, y, n_cand, n_tied, rank, top, s1hp_tiebreak, seed, game_id`，
其中 **`rank` = 选中格在"分数完全相等"的那组里、按 `(x, y)` 升序（= 旧平局键 `−x,−y` 的优先序）的下标**。
⇒ `x` 臂恒为 0；`random` 臂应当铺开在 `0..n_tied−1`。

### 2.2 自检（都在跑臂之前过）

```
$ python code/test_match/_e26_tie_rec_unit.py
✅ 全部通过（14/14）        # 默认关零记录 / n_tied+rank 语义 / drain / x⇒rank0 / random⇒rank>0 / 同 seed 可复现
                            # 顺带打印 HIGHLAND_CELLS：P0 x∈[4,8]、P1 x∈[9,14]（⇒ dx=x−min_x 的基准）

$ python code/test_match/_e26_tie_rec_smoke.py
✅ 全部通过（14/14）        # 真引擎：初始局面建塔 n_cand=33、n_tied=28（28 格并列 0.0！）
                            # x 臂 rank=0 选 (4,2)；random 臂 rank=1 选 (4,3) ⇒ 平局键真的换了格
```

### 2.3 管线小试（不是实验数据；2 workers × 8 games × 1 iter × 2 次）

正式臂之前先用 `--workers 2 --games-per-iter 8 --iters 1` 跑两遍
（`training_history/_e26_pilot_a|b`），确认"env 能不能从 spawn worker 里生效 + 四类产物齐备 +
复现比对脚本能出结论"。结果见 §5.2（**同 seed 逐位可复现**，连 Adam 动量都一致）⇒ 正式臂只差"跑满 5 iter"。

### 2.4 纪律（这次踩到的）

**8-worker 的训练臂同一时刻只能跑一条**。本次 14:14:44 起 A 臂（起臂前确认 python 进程数 = 2，
符合"≤6"），42 秒后 E25d 被别人拉起 ⇒ 两条 8-worker 训练并跑 7 分钟。实测代价：A 臂
**~2 min/iter vs E25a 的 110 s/iter ≈ 1.1–1.2×**，`POS_MAX_MS` 护栏（单次 s1hp > 2000 ms 才 raise，
而 s1hp 单次是 107/67 ms ⇒ 需要 **~19×** 变慢）没有被触发，但这属于"运气"：`POS_MAX_MS` 是**墙钟**
守卫，任何把单次决策拖到秒级的因素（休眠、内存交换、更多并发）都可能误杀整臂。
⇒ 起臂前的检查清单是两条：**① python 进程数 ≤ 6；② 没有别的 8-worker 训练在跑**。
本条按用户裁决执行：**E26 停下等 E25d 跑完再跑**（A 臂 3 iter 的半成品改名
`training_history/_e26_tiebreak_random_aborted_20261126_1422` 留证，不参与任何统计）。

---

## 3. 任务② 结果：逐 iter + 5 iter 合计（训练读数）

批次有效性：

| 项 | A（random） | B（x） |
|---|---|---|
| `run_logged` 目录 | `training_history/runs/20261126_162142_E26_tiebreak_random` | `training_history/runs/20261126_163253_E26_tiebreak_x` |
| 墙钟 | 669 s（134 s/iter，**独占**） | 963 s（193 s/iter，期间有 E25e 在跑） |
| exit / iter | 0 / 5 | 0 / 5 |
| gates | **6/6 全过**（每 iter 都是 6） | **6/6 全过**（每 iter 都是 6） |
| 起跑时的 HEAD | `4295c7b`（dirty_tracked=10） | `4295c7b`（dirty_tracked=10） |
| 逐决策平局记录 | 12499 条（建塔 12394 / 闪电 105） | 11941 条（建塔 11851 / 闪电 90） |

> 两臂同一 commit + 同一份未提交改动（本实验的 3 个**默认关**观测钩子）；
> ⚠️ B 臂墙钟更长只是因为期间有 E25e 并发 —— 采集数据由 `(seed, game_id)` 决定，
> 墙钟不影响任何决策（§5 的两次复现实验墙钟 223/229 s 而产物**逐位相同**，即是反证）。

### 3.1 逐 iter

| iter | 臂 | decisions | `upg_l1` | `upg_l2` | entropy | hold% | coins_p50 | coins_p90 | ratio_p99 | clip_frac |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **A** | 16250 | 205 | 6 | 0.5091 | 62.82 | 63.7 | 128.6 | 1.215 | 0.01614 |
| 0 | B | 16190 | 221 | 8 | 0.5079 | 62.88 | 64.2 | 128.5 | 1.213 | 0.01892 |
| 1 | **A** | 16120 | 242 | 17 | 0.4426 | 70.09 | 79.8 | 164.4 | 1.070 | 0.00155 |
| 1 | B | 15790 | 266 | 24 | 0.4614 | 71.29 | 89.1 | 190.3 | 1.112 | 0.00401 |
| 2 | **A** | 16150 | 297 | 14 | 0.4771 | 68.26 | 70.2 | 136.3 | 1.196 | 0.01263 |
| 2 | B | 16250 | 240 | 18 | 0.4642 | 69.88 | 69.2 | 138.9 | 1.214 | 0.01591 |
| 3 | **A** | 16680 | 332 | 14 | 0.5173 | 63.92 | 60.7 | 129.7 | 1.134 | 0.00507 |
| 3 | B | 16330 | 292 | 17 | 0.5162 | 65.04 | 65.6 | 145.0 | 1.126 | 0.00904 |
| 4 | **A** | 16680 | 357 | 8 | 0.5442 | 62.82 | 61.0 | 121.7 | 1.176 | 0.00982 |
| 4 | B | 16870 | 345 | 14 | 0.5300 | 63.69 | 57.8 | 124.7 | 1.077 | 0.00477 |

### 3.2 5 iter 合计 / 均值

| 指标 | A（random） | B（x） | A−B |
|---|---|---|---|
| `decisions` 合计 | 81884 | 81420 | +0.6% |
| **`upg_l1` 合计** | **1433** | **1364** | **+5.1%** |
| `upg_l1` / 1k 决策 | 17.50 | 16.75 | +4.5% |
| **`upg_l2` 合计** | **59** | **81** | **−27.2%** |
| `upg_producer_root` 合计（0→4 那一跳，不计入 l1/l2） | 314 | 385 | −18.4% |
| 升级类总命中（l1+producer_root+l2） | 1806 | 1830 | **−1.3%**（总量几乎不变） |
| **`entropy` 均值** | 0.4980 | 0.4959 | +0.4% |
| **`hold_pct` 均值** | 65.58 | 66.56 | −1.5% |
| **`coins_p50` 均值** | 67.08 | 69.16 | −3.0% |
| **`coins_p90` 均值** | 136.1 | 145.5 | −6.4% |
| `ratio_p99` 最大值 | 1.2153 | 1.2140 | +0.1% |
| **`clip_frac` 均值 / 最大** | 0.00904 / 0.01614 | 0.01053 / 0.01892 | **−14% / −15%** |
| `build_per_game` 均值 | 77.46 | 74.07 | +4.6% |
| `lightning_per_game` 均值 | 0.656 | 0.563 | +16.7% |

**怎么读这张表**：

* **没有任何一项朝"训练变差"的方向走**：`entropy` +0.4%、`hold_pct` −1.5pp、`coins` −3~−6%、
  `clip_frac` 反而更低（−14%）、`ratio_p99` 基本相同、gates 两臂都 6/6 全过；
* `upg_l1` +5.1% / `upg_l2` −27.2% 看着反差大，但**升级类总量几乎没变**（1806 vs 1830，−1.3%）：
  变化是**组成位移**（0→4 那条 producer_root 少 71 次，l1 多 69 次），不是"升级变多/变少"。
  而且 `upg_l2` 是个位数~两位数的小计数（6–24/iter），5 iter 下单靠它就下结论是过度解读；
* `build_per_game` +4.6%（77.5 vs 74.1）与 M51 在**部署**镜像里看到的"A 多建 9.6%"同向
  —— 位置变了 ⇒ 进 top-k / 被选中的回合变了 ⇒ 下游建塔频率跟着动。这不是"只动位置"的干净干预
  （M51 §6 保留意见 2 同样指出过）。

---

## 4. 任务② 结果：**位置分布** + 同一分数下的格子多样性（直接证据）

数据源 = `AZAI_S1HP_TIE_REC=1` 的逐决策记录（§2.1），**两臂各 5 iter / 32 局/iter**。
`dx = x − min_x(player)`（P0 `min_x=4`、P1 `min_x=9`，见 HIGHLAND_CELLS）⇒
**`dx=0` 就是"贴着自家基地那一列" = 旧平局键 `−x` 系统性偏向的位置**；
`xmir` = 座位镜像坐标（P1 取 `17−x`），用于横跨整盘的闪电。

### 4.1 建塔（类 0，n = 12394 vs 11851）

| 指标 | A（random） | B（x） | A−B |
|---|---|---|---|
| 落点 `x` p10 / p50 / p90 | 5 / 9 / 13 | 4 / 9 / 12 | +1 / 0 / +1 |
| **`dx` p10 / p50 / p90** | 0 / **2** / 4 | 0 / **1** / 3 | 0 / +1 / +1 |
| `dx` 均值 | **2.30** | **1.23** | **+1.07** |
| **`dx=0` 占比（贴自家那一列）** | **14.21%** | **43.94%** | **−29.7pp** |
| `dx` 直方图（%） | 0:14.2 1:16.2 2:24.4 3:21.0 4:19.4 5:4.8 | 0:**43.9** 1:20.1 2:16.0 3:11.6 4:6.5 5:1.9 | — |
| 分座位原始 x（P0） | 4:15.4 5:17.9 6:**26.6** 7:21.6 8:18.4 | 4:**44.9** 5:20.2 6:17.3 7:11.8 8:5.8 | — |
| 分座位原始 x（P1） | 9:13.0 10:14.4 11:**22.1** 12:20.5 13:20.3 14:9.7 | 9:**43.0** 10:19.9 11:14.7 12:11.4 13:7.2 14:3.8 | — |
| **有效落点数 `exp(H)`（原始坐标）** | **64.05** | **42.06** | **+22.0** |
| **有效落点数 `exp(H)`（座位归一）** | **46.04** | **29.57** | **+16.5** |
| 出现过的不同格数 | 66 | 66 | 0 |
| **最热单格占比** | **2.50%** | **11.09%** | **−8.6pp** |

### 4.2 闪电（类 17，n = 105 vs 90）

| 指标 | A（random） | B（x） | A−B |
|---|---|---|---|
| 落点 `x` p10 / p50 / p90 | 3 / 7 / 13 | 2.9 / 7 / 11 | +0.1 / 0 / +2 |
| `xmir` p10 / p50 / p90 | 4 / 8 / 14 | 4 / 8 / 13 | 0 / 0 / +1 |
| `xmir` 均值 | 8.51 | 8.04 | +0.47 |
| `n_cand` 中位数（预筛 top-24） | 24 | 24 | 0 |
| **有效落点数 `exp(H)`（座位归一）** | **55.81** | **49.16** | **+6.7** |
| 出现过的不同格数 | 75 | 66 | +9 |
| 最热单格占比 | 4.76% | 3.33% | +1.4pp |

> 闪电的样本小（105/90 次）且**早期训练几乎不用闪电**（`lightning_per_game` 0.56–0.66），
> 所以这一块只能当"方向一致"的辅证；主证据是建塔。

### 4.3 **同一分数下的格子多样性**（这是"random 是否真改了采集分布"的核心读数）

| 读数 | A（random） | B（x） | 说明 |
|---|---|---|---|
| **`tie_top_pct`**（最高分被 ≥2 格共享的决策占比） | **67.75%** | **67.96%** | 平局密度**由打分函数决定**，两臂相同 ✅（说明干预只动了破平，没动打分） |
| `n_tied` 中位数 / 均值 | 3 / 6.50 | 3 / 6.40 | 同上 |
| **`rank0_pct_of_tied`**（并列里选中"第一个"的占比） | **25.52%** | **100%** | `x` 臂按定义恒取第一；`random` 臂 ≈ 均匀抽签的期望 `E[1/n_tied]` |
| `rank/(n_tied−1)` 均值 | **0.493** | 0 | 0.5 = 完全均匀 ⇒ **抽签是均匀的，没有残余偏向** |
| **"random 与 x 会选到不同格"的决策占比** | **74.5%**（= 100 − 25.5） | 0（定义如此） | 这是"随机真的换了落点"的直接比例 |

**结论（预登记判据逐条对照）**：

| 预登记判据 | 结果 |
|---|---|
| 建塔 `dx=0` 占比下降 | ✅ 43.94% → 14.21%（−29.7pp） |
| `n_tied≥2` 里 `rank==0` 占比从 100% 降到 ~`1/n_tied` | ✅ 100% → 25.52%（实测均匀） |
| `exp(H)`（有效落点数）上升 | ✅ 29.57 → 46.04（+56%） |
| 训练读数同量级（`upg_l1`/`entropy`/`hold`/`coins`） | ✅ 全部同量级，gates 6/6 |
| `clip_frac`/`ratio_p99` 不恶化 | ✅ `clip_frac` −14%、`ratio_p99` +0.1% |

**逐 iter 稳定性**（`dx=0` 占比 / `exp(H)` / `rank0%`，建塔）：

| iter | A（random） | B（x） |
|---|---|---|
| 0 | 13.6% / 45.57 / 24.9% | 45.3% / 28.26 / 100% |
| 1 | 14.1% / 46.00 / 25.0% | 43.7% / 28.66 / 100% |
| 2 | 13.7% / 45.45 / 24.4% | 44.8% / 28.99 / 100% |
| 3 | 15.0% / 45.02 / 26.7% | 45.0% / 28.42 / 100% |
| 4 | 14.5% / 45.61 / 26.3% | 41.1% / 31.44 / 100% |

⇒ **每一 iter 都是同一个结论**（不是某一 iter 的偶然），A 的 `dx=0` 稳定在 13.6–15.0%、
B 稳定在 41.1–45.3%。

---

## 5. 任务③：可复现性（**逐位验证**）

### 5.1 8 workers 正式验证（A 口径：两个平局键都 random，1 iter × 2 次）

```
$ python code/test_match/_e26_repro_cmp.py --a training_history/_e26_repro_a \
                                           --b training_history/_e26_repro_b

① train.jsonl（除计时/吞吐字段）
   （已跳过计时/吞吐字段 31 个键值对）
   ⇒ ✅ 逐位相同
② 逐决策落点记录（tie_rec）
   逐决策记录条数: A=2654 B=2654
   逐条比较：2654/2654 相同
   ⇒ ✅ 逐位相同
③ 其它落盘文件（csv 比 sha256；pt/ckpt 比内容）
   ✅ goal_bias_classes.csv: ae94d843a85faf55
   ✅ goal_bias_games.csv: 2281d421a5026e64
   ✅ iter0001.pt: 权重/动量张量全同（跳过 1 个计时子树键：('log',)）
结论：✅ 同 seed 可复现（逐位）
```

* 两次跑的墙钟不同（223 s vs 229 s，`run_logged` 的 meta 有），**产物逐位相同** ⇒
  吞吐差异不污染数据；
* `iter0001.pt` 里比的是 `policy_state`（全部权重）+ `opt_state`（Adam 动量）——
  **张量全部 `torch.equal`** ⇒ 连"训练更新路径"都可复现，不只是采集；
* 唯一跳过的是 ckpt 内嵌的 `log` 子树（= 该 iter 的 jsonl 记录，含计时字段），按定义不该比。

### 5.2 2 workers 小试（先做的，同结论）

`training_history/_e26_pilot_a|b`（8 games × 1 iter × 2 次）：`train.jsonl` 除计时全同、
**624/624** 条逐决策记录全同、csv sha256 相同、ckpt 权重/动量全同。

### 5.3 为什么天然可复现（代码层面）

| 随机源 | 实现 | 是否与调用次数/顺序有关 |
|---|---|---|
| s1hp 平局（`random`） | `light_s1hp.tie_rng()` = `random.Random(SHA256(seed｜player｜cls｜round｜coins｜hp｜towers))`（`light_s1hp.py:123-146`） | ❌ 纯函数（每决策独立派生） |
| catalog 平局（`random`） | `ppo_v3_pos._random_rng()` = `np.random.default_rng(SHA256(seed｜game｜player｜cls｜round｜coins｜ntower｜nants))`（`ppo_v3_pos.py:451-470`） | ❌ 纯函数 |
| 采集动作采样 | 每局 `torch.Generator().manual_seed(seed)`（`ppo_v3_collect.py:655`），`seed = args.seed*1e6 + it*1000 + i`（`ppo_v3_train.py:3424`） | ❌ 每局独立 |

⇒ **没有用全局 `np.random` / 没有计数器流** ⇒ **不需要修成"每 worker 派生 (seed,gid)"，也不需要改默认值**。
（唯一的"副作用"是：**同一局面重复问两次会给同一个答案**（§7 边界 4），这对复现是必要条件。）

---

## 6. 建议

> **2026-11-26 18:30 补记（重要）**：本节 (a) 里那句"强度上没变差"**只是借的 M51 的 16 局镜像**，
> 本实验**没有**在 M48 现役部署口径下做过强度验证。原计划要补的两次对局
> （部署侧 `random` vs 现役的**镜像 32 局** + 打**亚军 16 局**）
> **已经在 2026-11-26 18:05 起跑后被用户叫停**（理由：用户认为没必要为这一步再跑对局），
> 见 `docs/deploy_tiebreak_random_20261126.md`。
> ⇒ **部署侧换 `random` 后的强度：未验证；按用户决定不再测。**
> 下面的 (a) 请按"**未做强度验证**"来读，别读成"已验证无害"。

### 6.1 默认值要不要切？

**（a）`AZAI_S1HP_TIEBREAK`：建议采集侧切到 `random`，但必须两侧一起切。**

* 采集侧：`x` 让 **43.94%** 的建塔压在"贴自家那一列"（最热单格 11.09%），随机后是 14.21% / 2.50%
  —— 这正是用户担心的"系统性偏向一类格子"，而且**只在采集数据里被固定放大**（训练直接落 argmax）；
* 部署侧：**必须一起开**（bridge 读同一个 env，M51 的 `az_bridge_ai_m51_tierandom.py` 就是这种开法），
  因为部署的阶段 1 短名单用的**就是** s1hp 排序（`pos_menu_ppo.py:181-184`）：
  只切训练 ⇒ 训练按"随机并列"产数据、部署仍按"x 最小"出短名单 ⇒ **新增**一处不一致；
* 强度：A 臂 5 iter 训练读数不差（§3），M51 在**旧口径（M44）**下的部署镜像 16 局也不差
  （56.2%、Δhp +4.38±2.89）；**M48 现役口径下的强度验证未做（用户决定不测）**⇒
  只能说"没有变弱的证据"，**不能说"已验证无害"**。

**（b）`AZAI_PPO_V3_CATALOG_TIEBREAK`：不建议设成默认 `random`。**

* 部署侧 catalog 类的位置排序写死在 `pos_menu_ppo.py:221`（`(-score, y, x)` 字典序），
  **完全不读**这个 env，也没有"random"分支 ⇒ 只切训练侧会让 catalog 类（1-16/18-20）
  的训练数据与部署短名单**进一步**分叉；
* 本 A/B 的 A 臂**同时**开了两个键，所以"catalog 那份功劳"无法单独归因（§7 边界 2）；
* 若要统一，得先在部署侧实现同一个键（本次没做，属于下一步）。

**（c）本实验没有改任何默认值**：新增的 `AZAI_S1HP_TIE_REC` / `AZAI_S1HP_TIE_REC_DIR`
默认关（不设 = 一次 `os.environ.get` 后立刻返回），`AZAI_S1HP_TIEBREAK` 的默认仍是 `x`。

### 6.2 切了之后要不要重跑关键臂？

* **要**，如果打算把 `random` 设为**新的默认采集口径**：至少用 random 口径重跑**一条长臂**
  （建议 40 iter、其余全同 E25a `training_history/ppo_v3_e25a_g995`）作为新基线，
  否则以后所有"跨臂比较"都会横跨两套位置口径；
* **不必**重跑，如果只是"下一次采集时用 random"：历史臂的结论（e.g. "L2 出不来"被 γ=0.995 修好）
  仍然成立，但**必须在文档里标注口径**（`x` vs `random`），并且不要跨口径做位置类指标的对比；
* 本 5-iter A/B 的**分辨力只够说"不变差"**（n=5 iter × 32 局；`upg_l2` 59 vs 81 这种计数太薄），
  要判"更好"得 20+ iter 或镜像对局量级。

### 6.3 一句话给用户

> 你担心的"训练偏、推理不偏"**不成立**（两边是同一份平局键代码）；真正的问题是
> **训练把平局键当唯一裁决（argmax），部署只把它当候选筛选**。所以把平局键改成 random
> 这件事**本身是对的**，但要**两边一起改**，否则改完反而多出一处不一致。

---

## 7. 未覆盖 / 已知边界

1. **catalog 类是两套键**：训练 `first`（枚举顺序，`ppo_v3_pos.py:738-768`）/
   `random`（可开）；部署 `(-score, y, x)` 字典序且**不读该 env**（`pos_menu_ppo.py:221`）。
   本次没有统一，也没有测"两套键给出的格是否不同"。
2. **A 臂同时改了 s1hp + catalog 两个平局键** ⇒ 归因不清。要拆干净得再跑一个
   `AZAI_S1HP_TIEBREAK=random` 单开的臂（本次没跑）。
3. **闪电（类 17）样本小**（105 vs 90 次）：早期策略几乎不放闪电 ⇒ 该结论只是方向性辅证。
   而且类 17 的合法格横跨整盘 ⇒ `dx`（相对 HIGHLAND 的 min_x）对它没有"贴自家"的含义，
   所以 §4.2 主要看 `xmir`（P1 取 `17−x`）。
4. **随机源是"局面指纹派生"**：同一局面重复问两次给同一答案 ⇒ 它不增加"同一局面多试几次"的探索，
   只消除"系统性偏向一列"。若将来要"真随机 + 可复现"，得把"决策序号"也放进指纹（本次不改）。
5. **训练与部署的另一处不一致没动**：训练每类只执行 1 格（argmax），部署每类 8 格进搜索
   （`AZAI_POSPIN_PPO_KPOS=8`）。这比平局键影响更大，但不在本次任务范围内。
6. **部署侧的强度没有验证**：本次只做了代码级审计；M51 的 16 局镜像是**旧口径（M44）**的。
   M48 现役口径下的镜像 32 局 + 打亚军 16 局**已起跑但被用户叫停**
   （`docs/deploy_tiebreak_random_20261126.md`）⇒ 没有可用的新数字。
7. **并发**：B 臂跑的时候 E25e 在跑（墙钟 193 vs 134 s/iter）⇒ 两臂墙钟不同；数据不受影响（§5）。
   `AZAI_S1HP_TIE_REC` 的记录本身有 ~1.2 MB/iter 的落盘开销（只在开记录时）。

---

## 8. 复现命令

```bash
# 两个臂（串行；起跑前确认 ①python 进程数 ≤6 ②没有别的 8-worker 训练在跑）
bash code/run_e26_ab.sh ab        # 内含 A(random) → B(x)，各自过 run_logged.sh

# 复现自检（A 口径、1 iter、同 seed 两次）
bash code/run_e26_ab.sh repro

# 汇总（重算 §3/§4 的每个数字）
python code/test_match/_e26_tiebreak_ab.py --json training_history/_e26_ab.json

# 复现比对（§5）
python code/test_match/_e26_repro_cmp.py --a training_history/_e26_repro_a \
                                         --b training_history/_e26_repro_b

# 观测钩子自检（不用跑训练）
python code/test_match/_e26_tie_rec_unit.py      # 14/14
python code/test_match/_e26_tie_rec_smoke.py     # 14/14（真引擎）
```

> 管线小试（§2.3 / §5.2）就是同一条 `ppo_v3_train.py` 命令加 `--workers 2 --games-per-iter 8 --iters 1`，
> 跑两次；不需要保留独立脚本。

产物：

| 路径 | 内容 |
|---|---|
| `training_history/_e26_tiebreak_random/` | A 臂：`train.jsonl`（5 iter）、`goal_bias_*.csv`、`iter0005.pt`、`_tie_rec/`（12499 条逐决策记录） |
| `training_history/_e26_tiebreak_x/` | B 臂：同上（11941 条） |
| `training_history/_e26_repro_a|b/` | 复现自检（各 1 iter，2654 条记录） |
| `training_history/_e26_pilot_a|b/` | 2-worker 管线小试 |
| `training_history/_e26_tiebreak_random_aborted_20261126_1422/` | 撞车被叫停的 A 臂半成品（3 iter，**不参与任何统计**） |

