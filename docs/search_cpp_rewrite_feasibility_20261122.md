# 搜索 AI 重写成 C++ 的可行性：先把每决策拆成 引擎 / torch / 纯 Python

> 调查日期：2026-11-22（数据实测于 2026-11-23）。
> 只读 + 一次轻量 profiling：**没有训练、没有跑对局、没有改任何既有文件**，只新增本文 +
> 1 个 profiling 脚本 `code/test_match/_prof_search_breakdown.py`。
> 所有数字都是本机实测（同一台机器上 PPO 训练同时在跑，`LoadPercentage ≈ 59%`，见 §1.5 的口径说明）；
> 无法测的部分明确写「未测」。
> 引用格式 `<文件>:<行号>`，行数为 `wc -l` 实测。

---

## 0. 一句话结论

**不值得把搜索逻辑重写成 C++。** 部署臂每决策的时间 **≈70% 花在 `native_game` 引擎**
（`advance_round` + `deep_clone`，本来就是 C++），**torch 前向只占 6.4%**，
**整个"纯 Python"（候选生成 + rollout 决策 + 特征编码）加起来 23%** ——
其中能被"把搜索搬进 C++"吃掉的部分只有 **11.8%**（另 11.5% 是 SDK 的特征编码器，
搬它是另一件事）。上限就是把 p95 3.05 s 压到 ~2.7 s。

**真正的杠杆在别处**（都是小改动、零/低风险，见 §4）：
1. **每决策成本 ∝ 候选数 n_cand**（0.30 ms/步 × n_cand×64×16）。n_cand=1 → 0.30 s，
   n_cand=9 → 2.76 s ⇒ **p50/p95 的双峰完全由"PPO top-1 是 HOLD 还是 BUILD"决定**。
   只要把 `AZAI_FLAT_ROLLOUTS` 从 64 降下来（或按 n_cand 归一预算），p95 直接进 1 s 档，
   **0 行代码**。
2. **`deep_clone` 每决策被调 938 次、每次 61.5 µs ⇒ 17.4% 的决策时间**。它比"把所有 Python 逻辑
   搬进 C++"（11.8%）还值钱，而它只是引擎里一个函数（`binding.cpp:102` → `Game::deep_clone`）。
3. **特征编码 `encode_board` 0.46–0.62 ms/次、每决策 66–578 次 ⇒ 11.5%**，
   而它只有 ~90 行 Python（`Ant-Game/SDK/utils/features.py:161-214`）。

---

## 1. 方法与口径

### 1.1 被 profile 的对象 = **部署臂本体**，不是复刻

脚本 `code/test_match/_prof_search_breakdown.py` 的做法：

```text
import az_bridge_ai_m52_criticleaf   # ← 只跑模块级代码：设 env（= ladder 用的那套 BASE）
import az_bridge_ai; az_bridge_ai.build_engine(seed, player)   # ← 部署时同一个构造函数
```

⇒ 候选生成（`pos_menu_ppo.PpoMenu`）、阶段 2（`FlatRolloutGreedy`）、叶子评估器（M52 critic）
**全都是部署时那套对象**（`az_bridge_ai.py:1271-1682` 的 `build_engine`），没有一行复刻。

部署配置（`code/test_match/az_bridge_ai_m52_criticleaf.py:35-57`）：

| 项 | 值 | 出处 |
|---|---|---|
| 搜索器 | `FlatRolloutGreedy`（`AZAI_SEARCH=flat`） | `az_bridge_ai.py:1553-1595` |
| 阶段 1 菜单 | `PpoMenu`（`AZAI_POSPIN=ppo`，topk_cls=1、k_pos=8、build_score=s1hp） | `az_bridge_ai.py:1391-1406` |
| 阶段 2 | 每候选 64 条 × 16 回合随机 rollout，前缀树复用 | `az_bridge_ai.py:1569-1587` |
| 叶子 | PPO critic（`AZAI_LEAF_SRC=critic`，31,457 参数） | `az_bridge_ai.py:1600-1612` |
| torch | **CPU、`torch.set_num_threads(1)`**（`az_bridge_ai.py:1276`） | — |

⚠️ **`mc_quiet` 不在部署路径上**：`pos_pin=ppo` 时 `candidate_fn is not None`，
`bundle_mcts.py:733-752` 拿到非空菜单就直接建子节点并 `return` ⇒ **只要菜单非空就永远走不到**
`:792` 的 `mc_quiet` 分支（只有菜单生成失败/为空时才落回采样路径，护栏计数器是
`PpoMenu.n_empty`，`pos_menu_ppo.py:276-277`）。`AZAI_MC_*` 那批 env 仍然被读进构造函数、
`mc_score=net` 那行"已挂批量值函数"也照样打日志（`az_bridge_ai.py:1490-1502`），
但那条分支在本配置下**对耗时零贡献** —— 读日志时别把它算成成本。

### 1.2 局面怎么来（**唯一的近似**）

不跑对局：用引擎 + 一个便宜的脚本策略（有钱就建塔 / 偶尔拆塔 / 能放闪电就放）把局面从
第 0 回合推到目标回合 ⇒ **真实的中局局面**（有塔、有 9–18 只蚂蚁、金币有分布、hp 已掉）。
每步只花 `advance_round` + 至多 1 个 `apply_operation_list`。

目标回合：`40, 70, 100, 130, 160, 190, 220, 260`（seed=732，决策方 = P0）。
**260 那个局面是终局**（hp=[0,8]）⇒ `n_cand=0`、0.2 ms，统计时剔除（有效决策 = 7 个）。

剩下的近似只有"局面分布由脚本策略决定，而不是冠军策略" —— §1.4 用真实对局日志做了对账。

### 1.3 三段计时怎么做（口径明确、可复算）

| 桶 | 怎么测 |
|---|---|
| **(a) 引擎** | `perf_counter` 包住 `GameStateFacade` 的 4 个入口：`advance_round`、`clone`、`apply_operation_list`、`can_apply_operation`（`game_state_facade.py:164-184`）。这 4 个就是 `native_game` 的 C++ 入口 |
| **(b) torch** | 包住 **最外层** `torch.nn.Module.__call__`（带深度守卫 ⇒ 子模块不重复计）。部署里所有 torch 计算都在 module 调用里 |
| **(c) 纯 Python** | `总时长 − (a) − (b)`；再把 `FeatureExtractor.encode_observation` 单独量出来单列（`(c1)` 特征编码 / `(c2)` 其它） |

另跑一轮 `cProfile`（同局面、同配置）出热函数清单。
**每个计时前清 `PpoMenu._cache`** —— 真对局每回合的局面指纹都是新的，不清缓存会把阶段 1
系统性低估（实测差 10–180 ms/决策，第一版就踩了这个坑，脚本里 `clear_menu_cache()` 有注释）。

### 1.4 与生产读数的对账（这一步决定数据能不能用）

真实对局日志（`match_results/ladder_logs/M52_CRITICLEAF/stderr/ai0_*.stderr.log`，
8 局 × 500 决策，取每局最后一条 `⏱️ 决策耗时` 行）：

| seed | p50 | p95 | max |
|---|---|---|---|
| 7 | 0.41 | 3.23 | 3.80 |
| 8 | 0.41 | 3.08 | 3.75 |
| 9 | 0.50 | 3.12 | 4.00 |
| 10 | 0.48 | 3.08 | 3.75 |
| 11 | 0.31 | 2.28 | 3.66 |
| 12 | 0.58 | 3.02 | 3.94 |
| 13 | 0.53 | 2.70 | 3.56 |
| 14 | 0.59 | 3.11 | 3.94 |
| **中位** | **0.48** | **3.05** | **3.77** |

本 profile 的逐决策读数（部署臂 m52）：

| 局面 | n_cand | 本 profile 单决策 |
|---|---|---|
| 5 个 n_cand=1 | 1 | **0.290–0.303 s** |
| 2 个 n_cand=2 | 2 | **0.523 / 0.673 s** |
| 1 个 n_cand=9（PPO top-1 = BUILD） | 9 | **2.765 s** |

⇒ 生产的 p50 0.48 s 落在"n_cand=1~2"，p95 3.05 s 落在"n_cand=9"，**差的那 ~0.2–0.3 s 是
bridge 侧开销**（`decide()` 里的 `_legal_check(..., "decide_final")`、`[act]`/状态日志、
`AZAI_TRACE` 的 JSONL 写盘等，`az_bridge_ai.py:3143-3245`），本 profile 不含这些
（**未测**其占比）。结论：**成本结构对得上，数据可用**。

### 1.5 局限 / 口径警告（必须跟着数字一起读）

1. **机器在跑 PPO 训练**（`LoadPercentage=59%`）。同一个 `advance_round` 的单点成本在本次
   调查里测到 **68 µs（隔离、热态、N=4000）～192 µs（搜索内、冷内存）**，跨批次波动 ±2×。
   ⇒ **占比（百分比）是稳的，绝对值只能当量级用**。§1.4 的生产读数与本次实测同机同负载，
   所以对账是"同口径对同口径"。
2. 局面是脚本策略走出来的（§1.2）。它影响的是 **n_cand 的分布**，而 n_cand 是阶段 1
   （PPO 类先验）的输出 —— 所以"每档 n_cand 花多少时间"是准的，"每局里各档占多少比例"
   要回到生产日志看（已用 p50/p95 对上）。
3. **bridge 侧开销、日志写盘、`_legal_check` 未测**（不在本 script 的计时范围内）。
4. `AZAI_DEVICE` 在这个臂里没用到（模型 `map_location="cpu"`，`az_selfplay.py:256`），
   所以 **本 profile 全程不碰 GPU，没有抢 PPO 的显存**。

---

## 2. ① 时间花在哪

### 2.1 逐决策分解（部署臂 = M52 critic 叶；7 个有效决策）

`ms` 为单决策绝对值，括号为占该决策的比例。

| 回合 | n_cand | rollout 回合 | **总计** | (a) 引擎 | (b) torch | (c1) 特征编码 | (c2) 其它 Python | 阶段1(菜单) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 1 | 1024 | **297** | 205 (69.2%) | 22.3 (7.5%) | 34 (11.5%) | 35 (11.8%) | 17.4 |
| 70 | 1 | 1024 | **290** | 194 (67.1%) | 20.3 (7.0%) | 36 (12.5%) | 39 (13.3%) | 13.8 |
| 100 | **9** | 9216 | **2765** | 2009 (72.7%) | 89.2 (3.2%) | 310 (11.2%) | 357 (12.9%) | **196.1** |
| 130 | 2 | 2048 | **523** | 365 (69.9%) | 27.7 (5.3%) | 65 (12.4%) | 65 (12.4%) | 14.5 |
| 160 | 1 | 1024 | **297** | 206 (69.4%) | 19.6 (6.6%) | 38 (12.7%) | 34 (11.3%) | 13.3 |
| 190 | 2 | 2048 | **673** | 492 (73.2%) | 28.1 (4.2%) | 73 (10.9%) | 79 (11.8%) | 13.2 |
| 220 | 1 | 1024 | **303** | 216 (71.4%) | 19.2 (6.4%) | 34 (11.3%) | 33 (11.0%) | 13.0 |

**占比中位（n=7）：引擎 69.9% / torch 6.4% / 特征编码 11.5% / 其它 Python 11.8%。**

阶段 1（`PpoMenu` 冷启动）只在 **PPO top-1 = BUILD/闪电** 时才贵：`2.0–2.6 ms`（HOLD，命中即返回）
vs **`172.6 ms`**（BUILD ⇒ `score_cells_s1hp` 对 ~30 个高地格各跑 H=32 回合，
`pos_menu_ppo.py:159-194` → `light_s1hp.py:290`）。占该决策 7.1%，不是大头但不是零。

### 2.2 对照臂（M44 = legacy 值网叶，4.5M 参数）—— torch 会变重

| 回合 | n_cand | **总计** | (a) 引擎 | (b) torch | (c1) 编码 | (c2) 其它 py |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | 1 | **441** | 208 (47.2%) | 157.4 (**35.7%**) | 37 (8.4%) | 38 (8.7%) |
| 100 | 9 | **4090** | 2108 (51.5%) | 1292.1 (**31.6%**) | 333 (8.2%) | 357 (8.7%) |
| 220 | 1 | **474** | 242 (51.0%) | 158.9 (**33.6%**) | 40 (8.5%) | 33 (6.9%) |
| **中位** | | **473** | **49.2%** | **33.6%** | 8.4% | 8.7% |

⇒ **叶子评估器换掉，torch 占比从 33.6% 掉到 6.4%**（M52 的 critic 只有 31k 参数）。
也就是说：如果哪天要论证"换推理后端（libtorch/ONNX）值得"，适合它的目标是 **M44 那种大值网**，
不是现在的部署臂。

### 2.3 每次决策的**调用次数**（中位 / min–max）

| 调用 | m52（部署） | m44 | 说明 |
|---|---|---|---|
| `advance_round` | **938**（783–8425） | 938（783–8750） | = rollout 回合数（前缀树去重后） |
| `clone` | **943**（788–7433） | 943（788–7758） | ≈ 1 clone / 步（**前缀树复用只有 8.6–13.4%**：1024 步里只省了 87–137 个 `clone+advance`，因为 `decay C=1.0,k=3.0` 下每回合几乎都有随机出招 ⇒ 分支从一开始就分开） |
| `apply_operation_list` | 166（122–1198） | 166（122–1179） | 每步 ~0.16 个（`rng.random() ≥ p` 时不出招） |
| `can_apply_operation` | 9（7–52） | 9（7–52） | 只在菜单的"第二道防线"里 |
| **torch 前向（最外层）** | **6**（6–22） | 6（6–22） | 叶子批量评估 ⌈叶/32⌉ + PPO 菜单 1 + 根 1 |
| `encode_observation` | **66**（66–578） | 66（66–578） | ≈ 叶子数（每叶一次特征编码！） |

**这三行是关键**：
* 引擎调用次数 = **rollout 回合数**（不是候选数），完全由 `n_cand × rollouts × horizon` 决定
  （`flat_rollout_greedy.py:894-895` 的预算公式）；
* torch 前向只有 **6 次**（批量了），而特征编码是 **66 次**（逐叶、没批）⇒ **torch 便宜不是偶然，
  是"批了"；编码贵也不是偶然，是"没批"**。
* `clone` 次数 ≈ `advance` 次数 ⇒ 前缀树记忆化在这个配置下**基本没起作用**（共享率≈0），
  这条可以复查（`docs/empirics` 里"共享率 decay(1,3) 43%"的旧读数对应的是别的 C/k）。

### 2.4 微基准（无插桩、单点单价）

| 局面 | 塔 | 蚁 | 菜单冷启动 | advance_round | clone | encode_observation | can_apply_dry | 叶评估(batch16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r=40 | 3 | 11 | 2.4 ms | 111 µs | 38.6 µs | 617 µs | 1.03 µs | 12.5 ms |
| r=70 | 2 | 18 | 2.6 ms | 131 µs | 46.2 µs | 482 µs | 0.98 µs | 10.9 ms |
| r=100 | 2 | 18 | **172.6 ms** | 112 µs | 55.2 µs | 481 µs | 1.05 µs | 10.7 ms |
| r=190 | 5 | 14 | 2.2 ms | 169 µs | 48.6 µs | 448 µs | 1.08 µs | 9.8 ms |
| r=220 | 6 | 9 | 2.0 ms | 165 µs | 49.6 µs | 457 µs | 1.06 µs | 10.0 ms |

**隔离口径**（另起进程、N=4000、热态、无插桩）拿到的最小值：
`advance_round = 68.6 µs`（cpu 66.4）、`clone = 58.4 µs`、
`clone+advance 每步 = 133.5 µs`、`advance(warm) = 68–77 µs`。
⇒ 代码注释里那句"`advance_round ≈ 62.7 µs`"（`flat_rollout_greedy.py:51`）**在隔离口径下是对的**；
搜索内之所以看到 140–190 µs，是"每步都在刚 clone 出来的冷内存上跑 + 同时保留上千个节点状态 +
机器上有训练在抢 CPU"的叠加（实测保留 1200 个状态会让每步从 135 → 177 µs，+31%）。
**⚠️ 因此 `DEFAULT_MAX_TOTAL_ROUNDS = 39_000`（`flat_rollout_greedy.py:52`，注释按 62.7 µs 算成 2.45 s）
在真实条件下对应 ~5–9 s。当前 `AZAI_FLAT_ROUNDS=49152` 没被触发（n_cand≤9 时只要 9216 回合），
但一旦候选数涨上去（例如 `AZAI_POSPIN_PPO_KPOS=24`），预算公式就会把单决策推到 10 s 线附近。**

### 2.5 热模块清单（cProfile，7 个决策共 5.194 s，按 cumulative 排序）

| # | 函数 | cumtime | 占比 | 文件行数 |
|---:|---|---:|---:|---:|
| 1 | `flat_rollout_greedy.py:749` `search()` | 5.195 s | 100% | **1126** |
| 2 | `flat_rollout_greedy.py:395` `_tree_rollout_value()`（前缀树 rollout 主循环） | 4.539 s | 87.4% | 1126 |
| 3 | `game_state_facade.py:172` `advance_round` → `native_game.advance_round` | 2.596 s | **50.0%** | 411 |
| 4 | `flat_rollout_greedy.py:506/519` `_leaf_values(_with)` → `critic_leaf.py:134 values()` | 1.181 s | 22.7% | 1126 / **261** |
| 5 | `features.py:260` `encode_observation`（其中 `:161 encode_board` 0.795 s、`:215 encode_stats` 0.226 s、`:89 summarize` 0.197 s） | 1.026 s | **19.8%** | **309** |
| 6 | `game_state_facade.py:164` `clone` → `native_game.clone` | 0.715 s | **13.8%** | 411 |
| 7 | `bundle_mcts.py:714` `_expand()`（根展开 + candidate_fn） | 0.279 s | 5.4% | **1415** |
| 8 | `torch/nn/modules/module.py:1774` `_wrapped_call_impl`（其中 `torch.conv2d` 0.188 s） | 0.228 s | 4.4% | — |
| 9 | `pos_menu_ppo.py:225` `PpoMenu.__call__` | 0.189 s | 3.6% | **309** |
| 10 | `light_s1hp.py:290` `score_cells_s1hp`（→ `:258 rollout_hp_us` 0.165 s） | 0.168 s | 3.2% | **398** |

（"占比"的分母是 cProfile 记录的 5.194 s，与 7 个决策的实际墙钟之和 5.15 s 只差 1%
⇒ 这次 cProfile 失真很小，因为绝大部分时间在 C++ 里。）

补充读数：`game_state_facade.py:255 pheromone` 被调用 **795,644 次**（= 每次 `encode_board`
访问 ~722 次）—— 这是"编码器是逐格 Python 循环"的直接证据；`hex_distance`
（`Ant-Game/SDK/utils/geometry.py:21`）36,458 次。

### 2.6 成本模型（可直接用来做预算）

由 §2.1 的两点拟合（1024 步 = 297 ms，9216 步 = 2765 ms）：

```
每决策墙钟 ≈ 0.30 ms × (n_cand × 64 × 16) + 阶段1
阶段1 ≈ 2.3 ms            （PPO top-1 = HOLD；命中候选只有 HOLD+1 条）
阶段1 ≈ 173–196 ms        （PPO top-1 = BUILD ⇒ s1hp 对 ~30 格各跑 32 回合）
```

0.30 ms/步 的构成：`advance_round ≈ 0.14–0.18 ms` + `clone ≈ 0.05–0.06 ms`
+ 特征编码 `≈0.03 ms` + torch/其它 `≈0.03 ms`。

---

## 3. ② C++ 重写的收益与成本

### 3.1 上限算术：三种"重写"分别能省多少

| 重写内容 | 直接吃掉的比例（部署臂） | p95 3.05 s → | 备注 |
|---|---:|---:|---|
| **只搬搜索逻辑**（rollout 循环 + 候选/打分/选择，即 `(c2) 其它 Python`） | **11.8%** | ~2.69 s | 引擎和特征编码照样跨语言往返 |
| ＋把 `encode_board` 搬进 C++（`(c1)`） | **23.3%** | ~2.34 s | 需与 SDK 官方编码器**逐位**一致（它是值网/策略网的输入口径） |
| ＋换推理后端（libtorch/ONNX，只吃 `(b)`） | **29.7%** | ~2.14 s | 部署臂 torch 只有 6.4%；**m44 才 33.6%** |
| （参考）优化 `deep_clone` | **17.4%** | ~2.52 s | 不是"重写搜索"，是引擎里一个函数 |
| （参考）降 `AZAI_FLAT_ROLLOUTS` 64→16 | **~71%** | ~0.88 s | 0 行代码，但**是行为变更**，要做 A/B |

⇒ **"搜索重写成 C++"的理论上限是 11.8%（p95 3.05 → 2.69 s）**，而单靠"少采样几条 rollout"
就能拿 ~71%（p95 → 0.88 s）。这就是 §0 结论的全部依据。

**为什么"引擎占 70%"意味着重写收益小**：那 70% 已经是 C++ 了（`native_game.pyd`，
`code/cpp_engine/src/game.cpp` 2852 行 + `binding.cpp` 103 行）。Python 侧再怎么优化，
也只能动剩下 30%。

### 3.2 若真要做：要重写哪些文件、各多少行

**部署路径上的文件（按"热"排序）**

| 文件 | 行数 | 在部署路径上的作用 | 搬 C++ 的收益归属 |
|---|---:|---|---|
| `code/my_ai/az_intent/flat_rollout_greedy.py` | **1126** | 阶段 2 全部：预算、rollout 循环、前缀树、叶评估批处理、选择 | (c2) |
| `code/my_ai/az_intent/bundle_mcts.py` | **1415** | 根展开 `_expand`、`candidate_fn` 通道、掩码/解码调用 | (c2)（部署只用 `_expand` 那一小段） |
| `code/test_match/az_bridge_ai.py` | **3432** | 协议壳 + `build_engine` + `decide()` + 各种开关 | 不建议搬（I/O 与日志为主） |
| `code/test_match/pos_menu_ppo.py` | **309** | 阶段 1 菜单（PPO 类分布 + 位置候选 + 合法性） | (c2) 的一小部分 |
| `code/my_ai/az_intent/light_s1hp.py` | **398** | BUILD/闪电的位置打分（H=32 回合 rollout） | 自身 3.2%；真正的成本是它调的 `advance_round` |
| `code/my_ai/az_intent/critic_leaf.py` | **261** | 叶子评估（含逐叶特征编码） | 编码 (c1) + torch (b) |
| `Ant-Game/SDK/utils/features.py` | **309** | **特征编码器**（`encode_board:161`、`encode_stats:215`、`summarize:89`） | **(c1) 11.5%** |
| `code/my_ai/fireable_features.py` | **296** | 部署用的 `FeatureExtractor`（只覆盖 `encode_stats`） | 同 (c1) |
| `code/my_ai/decoder.py` | **529** | 掩码/解码（部署只调 `make_class_mask`/`make_position_masks`） | (c2) 的一小部分 |
| `code/my_ai/network.py` | **494** | 网络结构（若要 libtorch 则要重写这 494 行的等价物） | (b) |
| `code/my_ai/az_intent/pmulti_net.py` | **439** | 多网门面（PPO/critic 加载） | (b) |

**不在部署路径上但被点名过的文件**（评估"如果换回旧配置"才用得上）：
`sparse_ucb.py` 1527 行、`mc_quiet.py` 274 行、`unified_cand.py` 2116 行、
`mcts.py` 422 行、`menu3_candidates.py` 91 行。

**引擎侧（已存在，重写时直接用）**：`cpp_engine/binding.cpp` 103 行暴露 23 个入口
（`:42-102`，含 `advance_round`→`Game::next_round`、`clone`→`Game::deep_clone`、`can_apply_dry`），
`cpp_engine/src/*.cpp` 共 **4776** 行（`game.cpp` 2852）、`include/*.h(pp)` 共 **933** 行（不含 `json.hpp` 24600）。

⇒ **一个"搜索搬 C++"的最小可行集 ≈ 1100（flat）+ 350（菜单）+ 300（s1hp）≈ 1750 行 C++ 新代码**，
外加要把 Python 侧的随机数序列（`np.random.default_rng(seed)` 的**精确**抽样顺序）、
候选去重顺序、`argmax` 的 NaN 语义全部逐位复刻。

### 3.3 依赖

| 依赖 | 现状 | 备注 |
|---|---|---|
| pybind11 | ✅ **有**（`D:\anaconda3` base env，3.0.4）；⚠️ **不在 `pytorch-gpu` 训练 env 里**（`import pybind11` 失败） | `build.sh:11-16` 就是靠 base env 的 header |
| g++ / MinGW | ✅ `C:\mingw64\bin\g++.exe` | `build.sh:12`、`build_rng_variant.py:37` |
| torch C++ API（libtorch） | ❌ 未测（本机未装 libtorch 独立包） | 若只跟 `torch` Python 包里的 `torch.utils.cpp_extension` 走则要用 MSVC（与 MinGW 冲突） |
| ONNX Runtime | ❌ 未测（未装） | 需要先把三网/critic 导出 ONNX；`torch 2.12.0.dev+cu128` 的导出兼容性未验证 |
| Linux 交叉编译 | ❌ 未做 | AAArena 服务端是 **Debian 13 x86-64 / cp310**（`docs/aaarena_survey_20261122.md:14-18`），当前 `.pyd` 是 Windows/MinGW/cp311 |

### 3.4 数值一致性风险（按风险从高到低）

1. **同一个 ckpt 在 libtorch 上与 Python 前向的逐位接近** —— 这是"换推理后端"路线的硬门槛。
   仓库里已有可用的验收口径与量级参考：`docs/e5a_critic_noq_20261122.md:148-149`（buffer 11 列
   与 109 个数值字段**逐位相同**）、`docs/ppo_v3_m1_20261118.md:25,153,245`
   （eval 模式复算 **1.19e-07**、float32 `2.384e-07`、float16 `4.530e-06`）。
   ⇒ 目标应定成"**单样本 |Δlogit| ≤ 1e-6、且 top-1 决策 100% 一致**"，
   而不是"看起来差不多"。**未测**：libtorch 在本机能不能到 1e-6。
2. **搜索→C++ 的随机性复刻**：rollout 的随机出招序列由
   `np.random.default_rng((seed*1000003 + dec_idx)*100003 + cand*101 + k)` 决定
   （`flat_rollout_greedy.py:992-994`），前缀树缓存键里还带 `rng_state`
   （`:443-449`）。用 `std::mt19937_64` 替 `PCG64` ⇒ **同 seed 的整局行为会变**，
   所有 A/B 基线要重跑。要"逐位不变"就必须在 C++ 里实现 PCG64 + numpy 的
   `integers/random` 取数顺序（可行但琐碎）。
3. **引擎的浮点编译口径本身就不统一**：`cpp_engine/build.sh:26-28` 的注释说
   "**-O0** matches the official Makefile flags"，但 `:29` 实际用的是 **`-O2`**
   （`build_rng_variant.py:9` 也写"与 build.sh 完全一致 = -O2"）。
   ⇒ 在任何"C++ 重写"之前，先把这个口径**定下来并写进文档**，否则"与官方二进制一致"是无主的。
4. **特征编码器一致性**：把 `encode_board` 搬 C++ 时，`pheromone`（795,644 次/次 profile）、
   `hex_distance`、`int` 截断顺序都必须一致；这是**值网输入的语义**，偏差会直接变成决策差。
5. 工程风险：MinGW 扩展**与 Python 3.13 ABI 不兼容**（`build.sh:3-4`）⇒ 云端/本地必须锁定 cp310/311。

---

## 4. 比"重写搜索"更划算的三条路（按 收益/成本 排序）

| # | 动作 | 预期收益 | 成本 / 风险 | 需要什么验证 |
|---|---|---|---|---|
| **P1** | **压 rollout 预算**：`AZAI_FLAT_ROLLOUTS` 64→16（或按 n_cand 归一：`max_total_rounds / n_cand`） | p95 3.05 → **~0.8–1.0 s**；p50 0.48 → ~0.2 s | **0 行代码**（env 已有，`az_bridge_ai.py:1569`） | 一次镜像 A/B（`ab_search_modes.py --paired-sides`）+ 强度回归。⚠️ 会改变行为，不能白拿 |
| **P2** | **`deep_clone` 提速**（`binding.cpp:102` → `Game::deep_clone`）：改成"字段级拷贝/状态池"或"save-restore 复用同一对象" | **17.4%**（每步 61.5 → 目标 <10 µs） | C++ 侧 ~50–150 行；**不影响搜索语义**（clone 语义必须仍等价） | 克隆后再跑 N 回合与原状态并行比对（旧研究已把这条列为必测项：`docs/cpp_engine_rewrite_research.md:§8`） |
| **P3** | **`encode_board` 下沉 C++**（`features.py:161-214`，~90 行 Python） | **11.5%** | ~150–250 行 C++ + pybind 一个函数；风险=编码器逐位一致 | 随机 1000 个局面：C++ 编码 vs Python 编码 `max|Δ| ≤ 1e-6`，且三网输出 top-1 全一致 |

三条加起来（P1 之外）≈ **29%**，比"把搜索搬 C++"的 11.8% 多一倍以上，而且都不碰搜索语义。

**"云端编译"这个动机要拆开看**（这是本文最容易被误解的一点）：
* "想在云端编译" —— 当前真正的阻塞是 **Windows `.pyd` → Linux `.so`**（cp310），
  与"搜索是否 C++"**无关**。C++ 重写反而**多一个**必须交叉编译的扩展。
  见 `docs/aaarena_survey_20261122.md:14-18`（Debian 13 x86-64）。
* "想更快" —— 上限 11.8%（§3.1）。

---

## 5. ③ 结论与分批路径

### 5.1 结论

**不值得把搜索重写成 C++。** 数值依据：
* 引擎（已是 C++）70% / torch 6.4% / 特征编码 11.5% / 其它 Python 11.8%；
* 搜索界面的"Python 逻辑"绝对值只有 **38.6 ms/决策（中位）**，即使全部归零，
  p95 也只从 3.05 s 降到 ~2.69 s；
* 重写要动 ~1750 行、复刻 PCG64 与 numpy 抽样顺序、并解决 Linux 交叉编译与浮点口径
  —— 成本远大于 11.8%。

**如果目标只是"比赛里不吃 3 s 的亏/拿耗时分"**：改 `AZAI_FLAT_ROLLOUTS`（或按 n_cand 归一预算）
就能把 p95 打进 1 s 档，且 **0 行代码**（只需要一次 A/B 证明强度不掉）。

### 5.2 建议的分批路径（若仍想投 C++，按这个顺序）

**第 0 批（0.5 天，零代码）—— 先把"时间账"变成"配置账"**
1. 跑 P1：`AZAI_FLAT_ROLLOUTS=16` vs 64 的镜像 A/B（16 局 × 2 座位），
   记录胜率/Δhp + p50/p95/max（口径同 `docs/m52_criticleaf_20261122.md:235-240`）。
2. 同步把"预算公式"从"回合数"改成"毫秒"：按**实测** 0.30 ms/步反推
   `max_total_rounds`，并把 `flat_rollout_greedy.py:51` 那句 62.7 µs 的注释更新为实测区间
   （68 µs 隔离 / 140–190 µs 搜索内）。
3. 落一条**每决策耗时上界**自动化检查：p95 ≤ 3.0 s、`dec_ge3s` 占比打印（现在只有 10/20/30 s 档，
   `az_bridge_ai.py:3180-3182`）。

**第 1 批（1–2 天，纯 C++，不碰语义）—— 把最贵的"非搜索"打掉**
4. `deep_clone` 提速（P2）。目标：61.5 → <10 µs/次 ⇒ 省 17%。
   验收：clone 后并行推 200 回合与原状态逐字段相同；+ 8 个真实局面的决策逐位不变（`RESULT`/op sha256）。
5. 复测 §2 的三桶占比 —— 这一步之后"引擎 70%"应该降到 ~52%。

**第 2 批（2–3 天）—— 把 `encode_board` 搬 C++**
6. 先写一致性单测（Python 参考实现 vs C++ 实现，随机 1000 局面，`max|Δ| ≤ 1e-6` + 三网 top-1 一致）。
7. 只替换 `FeatureExtractor.encode_board`，其余不动 ⇒ 省 11.5%。
   风险点：`pheromone` / `hex_distance` / `summarize` 的截断顺序。

**第 3 批（只在"要换推理后端"时才做）**
8. libtorch/ONNX 只对 **m44 那种大值网**有意义（33.6%）；对当前 critic 叶只有 6.4%，
   **建议不做**。若将来叶子换回 4.5M 值网，再按 §3.4 的一致性口径评估。

**"搜索循环搬到 C++"不列入分批路径**（收益 11.8%、成本最高、随机性复刻风险最大）。
若一定要做，最小可行形态是：**只在 C++ 里做 rollout 内层（clone→apply→advance→存叶状态），
把叶子特征编码也一起搬进去**，Python 侧每决策只跨界 1 次 —— 否则每叶一次的跨界调用
（66–578 次 × ~1.5 µs = 0.1–0.9 ms，可忽略，但**编码本身仍在 Python 里**，等于没搬到东西）。

---

## 6. 复现方式

```powershell
# 部署臂（M52 critic 叶）：8 个中局局面 × 2 次 + 微基准 + cProfile
D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/_prof_search_breakdown.py `
    --arm m52 --states 8 --reps 2 --json "$env:TEMP\prof_m52.json"

# 对照臂（M44 legacy 值网叶）
D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/_prof_search_breakdown.py `
    --arm m44 --states 8 --reps 2 --json "$env:TEMP\prof_m44.json"
```

脚本会在 stdout 打：逐决策三桶分解 + 调用次数 + 微基准表 + cProfile 前 35（self/cumulative）+ 汇总；
`--json` 另存逐决策读数。**不写仓库内文件、不碰 GPU、不跑对局。**

## 7. 未测 / 待复核

1. **bridge 侧开销**（`decide()` 里的 `_legal_check`、日志、`AZAI_TRACE` 写盘）占比 ——
   已知它让生产 p50 比本 profile 高 0.2–0.3 s，但没单独测。
2. **libtorch / ONNX Runtime 的实际数值一致性与速度**（本机未装）。
3. **Linux 上的 `native_game` 编译与 `.so` 性能**（未做；服务端是 Debian 13 / cp310）。
4. **`rollout_share_prefix` 的共享率在当前 C/k 下≈0**（由 `clone 次数 ≈ advance 次数` 反推）——
   如果换成更小的 `AZAI_FLAT_DECAY_C/K`，前缀树会重新有用，每决策的 `clone/advance` 次数会显著下降。
   这条只是从计数推断，**没有单独扫过 C/k**。
5. 本文的绝对值都在"机器上有训练在跑（load 59%）"下测得；**生产同龄口径**（同一批日志）
   量级一致，但如果要在干净机器上复核，重跑 §6 即可。
