# flat rollout 耗时四分项剖析 + 特征编码优化（2026-12-12）

对象：现役 **C002 · M52-E3-critic-固定**（`docs/battle_config_registry.md:8`，本轮**未改动**）。
`AZAI_LEAF_SRC=critic`、`N=64`、`H=16`、`KPOS=8`/`TOPK=1`/`BUILD_SCORE=s1hp`、`FLAT_SEED=53`、
`AZAI_FLAT_BATCH=32`、`MODE=pos-only`、`POSPIN=ppo`、决策点 `AZAI_DEVICE=cpu`。

- 计划：`docs/plan_search_flat_rollout_feature_encoding_20261212.md`
- 剖析脚本（临时，不进任何入口）：`code/test_match/_tmp_profile_flat_rollout.py`、
  `code/test_match/_tmp_bench_encode_insitu.py`、`code/test_match/_tmp_verify_fast_board.py`
- 原始数据：本次运行的 trace / 剖析 json / 两局日志在 `match_results/feature_profile_20261212/`
  （**`match_results/` 是 gitignore 的，未入库**；用下面的命令可逐位重生成 —— trace 只依赖
  `seed=7` 与 C002 的配置，对局逐位可复现）
- 实现：`code/my_ai/az_intent/fast_board.py`（新）+ `code/my_ai/fireable_features.py:305`
  （`FeatureExtractor.encode_board` 开关式覆盖，**默认关**）

---

## §1 结论

1. **flat rollout 一个决策的时间基本都是引擎的**。9 个真实决策（建塔 / 拆塔 / 闪电各 3 个）合计
   11.90 s：

   | 分项 | 占比 | 说明 |
   |---|---|---|
   | ① 回合推进 `advance_round` | **64.3%** | 0.9~1.5 s/决策，与基线"引擎 ~70%"同量级 |
   | ② `clone` | **4.6%** | 前缀树每新建节点一次（不是每 rollout 一次） |
   | ③ **特征编码**（board+stats+张量装配） | **14.1%** | 单个叶 0.49 ms；**比纯前向贵 4.1×** |
   | ④ 网络纯前向（critic + 根） | **4.2%** | 叶批次 32，逐叶折算仅 0.12 ms |
   | ⑤ 其它 | **13.0%** | 其中**候选生成（`_expand` 减去根前向）6.4%**、`_decide_actions` 2.5%、叶值折算/记账 ~4% |

2. **按动作类型**（各 3 个真实决策）：建塔 / 闪电的候选菜单都是 `8 位置 + HOLD = 9`，
   拆塔只有 `1~2` 个候选 ⇒ 真正决定耗时的是**候选数（= 菜单宽度）**，不是动作类本身：

   | 动作类 | 候选 | ① 回合 | ② clone | ③ 编码 | ④ 前向 | ⑤ 其它 |
   |---|---|---|---|---|---|---|
   | 建塔 (class 0) | 9 / 2 / 9 | 65.3% | 4.0% | **13.9%** | 4.2% | 12.6% |
   | 拆塔 (class 16) | 2 / 2 / 2 | 59.7% | 5.2% | **15.3%** | 6.4% | 13.5% |
   | 闪电 (class 17) | 9 / 9 / 9 | 64.5% | 4.8% | **13.7%** | 3.8% | 13.1% |

3. **特征编码 ∝ rollout 数（= 候选数 × N），不 ∝ 候选格数、也不 ∝ 回合数**。
   实测每个 9 候选决策的编码调用恒为 **578 = 9×64 + 2 次固定开销**（2 候选决策为 130 = 2×64+2），
   与"闪电 271 格 / 建塔 31 格"完全无关 —— 因为 271/31 只影响 **S1HP 预筛**（`AZAI_S1HP_H=32`、
   `AZAI_S1HP_TOPK=24`），而现役 `AZAI_S1HP_LEAF_SOURCE` 默认 `hp`（`light_s1hp.py:419`）
   ⇒ 预筛只在引擎里推进 HP，**不编码**。
   回合数（H=16）只通过"叶子局面内容"间接影响**单次编码成本**（蚂蚁/塔/超武效果越多越贵）。

4. **特征编码是 Python 侧最大的可优化项，但它只有 14%（优化后 3.7%）**；其中 **86% 的时间是官方实现的
   纯 Python 19×19 双循环**（`Ant-Game/SDK/utils/features.py:164-176` 与 `:207-212`）。
   已实现向量化版并在开关后默认关：**单叶 486.7 µs → 116.5 µs（4.2×）**，
   **单决策省 165~293 ms（8%~15%，9 个决策合计 −11.5%，x1.13）**，
   9/9 决策的 `last_scores` 与 `chosen_index` **逐位相同**，真实对局 32 回合操作**逐条相同**。

5. 编码优化到位后，剩下的编码只有 **3.7%**（fast board 2.0% + `encode_stats` 1.7%），**不值得再继续优化**（见 §6）。

---

## §2 任务 1：flat rollout 四分项（真实局面）

### 2.1 口径

- 局面来源：**1 局真实对局** `C002 vs 亚军(cpp_lure_v4)`、`seed=7`、120 回合。
  用 `match_via_sdk.py --ai0=code/test_match/az_bridge_ai_m52_criticleaf.py --rounds=120
  --dump-round=99999:...` 取出 `ops_history`（`seed` + 双方每回合 ops）。
- 局面重建：`GameStateFacade.initial(seed=7)` 逐回合 `apply(p0 ops) → apply(p1 ops) →
  advance_round()`。**校验**：重放完整 120 回合后 `base_hp=[38,41]`、`coins=[110,203]`，
  与对局 RESULT 行**逐位相同** ⇒ 决策点局面是真实的。
- 决策点：trace 里该侧**实际选中**单条 `BUILD(11)` / `DOWNGRADE(13)` / `LIGHTNING(21)` 的回合，
  各取 3 个（p0 有 6/5/3 个，p1 有 7/7/1 个）。`_decision_idx` 设为 `round`（与真实对局同一条
  rollout RNG 流），`candidate_fn` 的候选缓存每个 rep 前清空（真实对局每回合都是新状态）。
  ⇒ 9 个决策里 **8 个的搜索选择与对局 trace 完全相同**；第 9 个（`r28p1`，只有 2 个候选）
  在进程内选了另一臂，属 2 候选的近同分抖动，不影响耗时口径（开关 A/B 时它的分数仍逐位相同）。
- 计时：`time.process_time()` 在本机 Windows 上分辨率 **15.6 ms**（5 ms 的纯 CPU 循环测出 0.0），
  因此全部用 `perf_counter`；每个决策跑 3 次取**总时间最小**的那次及其分项。
- 归属：①②③④ 由薄 wrapper 打点（`advance_round` / `clone` / `encode_board` / `encode_stats` /
  `encode_observation` / `forward_value` / 根 `net_fn` / `np.stack` / `torch.from_numpy`），
  ③ 还含 `np.stack+from_numpy+.float()` 装配；⑤ = 总 − ①−②−③−④（再用 `last_timing['expand_s']`
  把"候选生成"从 ⑤ 里拆出来）。wrapper 自身开销 ~0.2 µs/调用，对 2 s 级决策可忽略。

### 2.2 逐决策明细（off = 现役官方编码）

| 局面 | 动作类 | 候选 | rollouts | 总 ms | ①adv | ②clone | ③enc | ④fwd | ⑤其它 | **③占** | **enc/rollout** | **总/rollout** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r25p0 | 建塔 | 9 | 576 | 1911.8 | 1254.0 | 75.4 | 281.3 | 76.7 | 224.4 | 14.7% | 0.488 ms | 3.32 ms |
| r29p0 | 建塔 | 9 | 576 | 2059.1 | 1358.0 | 83.6 | 271.2 | 79.7 | 266.7 | 13.2% | 0.471 ms | 3.58 ms |
| r28p1 | 建塔 | 2 | 128 | 443.8 | 269.9 | 19.7 | 60.8 | 28.6 | 64.8 | 13.7% | 0.475 ms | 3.47 ms |
| r26p0 | 拆塔 | 2 | 128 | 380.3 | 224.3 | 15.1 | 64.0 | 26.4 | 50.5 | 16.8% | 0.500 ms | 2.97 ms |
| r32p0 | 拆塔 | 2 | 128 | 430.2 | 260.9 | 19.5 | 64.0 | 27.7 | 58.0 | 14.9% | 0.500 ms | 3.36 ms |
| r33p1 | 拆塔 | 2 | 128 | 427.5 | 253.3 | 29.6 | 61.0 | 24.9 | 58.7 | 14.3% | 0.476 ms | 3.34 ms |
| r33p0 | 闪电 | 9 | 576 | 1782.4 | 1094.3 | 80.6 | 286.8 | 82.1 | 238.6 | 16.1% | 0.498 ms | 3.10 ms |
| r68p0 | 闪电 | 9 | 576 | 2208.1 | 1461.8 | 103.5 | 279.2 | 79.5 | 284.1 | 12.6% | 0.485 ms | 3.83 ms |
| r103p0 | 闪电 | 9 | 576 | 2257.3 | 1475.3 | 117.9 | 288.1 | 78.6 | 297.3 | 12.8% | 0.500 ms | 3.92 ms |

（ms；`enc/rollout` = ③ ÷（候选×N）。9 候选决策每决策 **578 次编码**，2 候选 130 次。
③ 列在本表只含 `encode_board`+`encode_stats`；**张量装配**（`np.stack`+`from_numpy`+`.float()`）
实测 5.3 ms/决策，约 **+0.26pp**（见 §2.4 的 ③c）——§1 的 "③ 14.1%" 含装配。）

### 2.3 按动作类型汇总（同类型 3 个决策按时间加权）

| 动作类 | 决策 | 合计 ms | ① 回合推进 | ② clone | ③ 特征编码 | ④ 纯前向 | ⑤ 其它 |
|---|---|---|---|---|---|---|---|
| **建塔 (0)** | 9/2/9 候选 | 4414.7 | **65.3%** | 4.0% | **13.9%** | 4.2% | 12.6% |
| **拆塔 (16)** | 2/2/2 候选 | 1238.0 | **59.7%** | 5.2% | **15.3%** | 6.4% | 13.5% |
| **闪电 (17)** | 9/9/9 候选 | 6247.9 | **64.5%** | 4.8% | **13.7%** | 3.8% | 13.1% |
| 全部 9 个 | — | 11900.6 | **64.3%** | 4.6% | **13.9%** | 4.2% | 13.0% |

**为什么三类几乎一样**：三类的④/③都不看"这一类有多少合法格"，只看**最终候选菜单宽度**
（C002 统一 `KPOS=8`+HOLD）。拆塔的③/④占比略高，纯粹因为它的总时间小（2 候选），
固定开销（根前向、候选生成、叶批次边界）被摊薄得少。

### 2.4 9 候选决策的细分（合计 10 218.8 ms，n=5）

| 项 | ms | 占比 |
|---|---|---|
| ① `advance_round`（7 385~8 687 次/决策） | 6643.4 | 65.01% |
| ② `clone`（1 559~8 687 次/决策，树节点数） | 461.0 | 4.51% |
| ③a `encode_board`（578 次） | 1220.7 | 11.95% |
| ③b `encode_stats`（578 次） | 186.0 | 1.82% |
| ③c 张量装配 `np.stack`+`from_numpy`+`.float()` | 26.7 | 0.26% |
| ④a critic `forward_value`（18 批×32） | 342.7 | 3.35% |
| ④b 根 `net_fn`（类/位置头，1 次） | 53.9 | 0.53% |
| ⑤a **候选生成 `_expand`（减根前向）** | 657.7 | **6.44%** |
| ⑤b `_decide_actions`（每回合抽样双方动作） | 257.9 | 2.52% |
| ⑤c 叶值折算（`gamma^Δ`/`hp_diff`/`np.mean` 记账） | ~45.7 | 0.45% |
| ⑤d `terminal` 属性 + `apply_operation_list` | 54.3 | 0.53% |
| ⑤e 残余（含共租户抢占噪声） | ~270 | ~2.6% |

**⑤a 的来源**：建塔/闪电的候选菜单要跑 **S1HP 预筛**（建塔：全部合法格 ~31 个 × H32 推进；
闪电：ant-density top-24 × H32），这是 **README 口径的引擎成本**（各 ~1 000 次 `advance_round`），
不是编码成本。**⑤b 的来源**：`rollout_mode=random` + `share_prefix`，每个树节点抽一次双方动作。

### 2.5 每 rollout 摊销

- 9 候选决策：**总 3.10~3.92 ms / rollout**，其中 ①占 2.0~2.6 ms、③占 **0.47~0.50 ms**、
  ②占 0.13~0.20 ms、④占 0.06~0.15 ms。
- 2 候选决策：**总 2.97~3.47 ms / rollout**，③ 0.48~0.50 ms。

也就是说：**每一条 rollout 的边际成本 ≈ 2.0~2.6 ms 引擎 + 0.5 ms 编码 + 0.2 ms 克隆 + 0.1 ms 前向。**

### 2.6 特征编码 ∝ 什么（定量）

| 变量 | 实测证据 | 结论 |
|---|---|---|
| **编码次数** | 9 候选决策 578 次、2 候选决策 130 次；`578 ≈ 9×64`、`130 ≈ 2×64`（+2 固定） | **∝ rollout 数 = 候选数 × N** |
| 合法落点数（闪电 271 / 建塔 31） | 两者编码次数**都是 578**；S1HP 预筛走 `hp` 叶（`light_s1hp.py:419`）⇒ 不编码 | **∝ 0**（只影响引擎侧的预筛推进） |
| 回合数 H（=16） | 编码次数与 H 无关；H 只改变"叶状态长什么样" | **次数 ∝ 0；单次成本间接相关** |
| 状态内容（效果/蚂蚁/塔） | 官方：无效果 375~386 µs、有 1 个效果 519~563 µs（**+150~180 µs/效果**）；fast 版 41~59 µs 且对效果不敏感 | **单次成本 ∝ 实体数 + 效果数** |

（最后一行的分组来自 `_tmp_verify_fast_board.py` 对 240 个真实重放局面的逐状态计时；
`eff=0 ants<=10: n=38 → 375.4 µs`、`eff=1 ants<=10: n=28 → 563.1 µs`、
`eff=0 ants<=20: n=91 → 386.0 µs`、`eff=1 ants<=20: n=63 → 519.4 µs`；fast 版 41.0/52.7/52.3/58.8 µs。）

⇒ 用户假设的"闪电 271 格 vs 建塔 31 格 ⇒ 编码成本可能差很多"**在本配置下不成立**：
候选菜单被 `KPOS=8` 截平（都是 9 个候选），而 271/31 的差别落在**引擎**的 S1HP 预筛上
（⑤a 6.4%），不在编码上。真正让单次编码变贵的是**场上有超武效果**（+40~50%），
而 C002 的 H=16 叶子里效果出现率很低（9 候选决策的 64 个首批叶子里 `effects_in=0`）。

---

## §3 特征编码现状：慢在哪（file:line）

### 3.1 调用链（一个决策 = 578 次编码）

```
FlatRolloutGreedy.search
 ├─ _expand(root, k)                        flat_rollout_greedy.py:1103   ← 1 次根前向 + 候选生成
 └─ 每个候选: for k in range(n_rollouts):   flat_rollout_greedy.py:1330
        clone → (随机双方动作) → H×advance_round                    :1331-1354
    → _leaf_values(leaves, player)          flat_rollout_greedy.py:1356
        → CriticLeaf.values(states, …)      critic_leaf.py:135
            for chunk of 32:               critic_leaf.py:166
                obs = feature_extractor.encode_observation(st, pl, zeros)   critic_leaf.py:170
                b = torch.from_numpy(np.stack(boards)).float()             critic_leaf.py:173
                vals = policy.forward_value({"board": b, "stats": s})      critic_leaf.py:176
```

- `CriticLeaf.values` 的入口参数就是 **9 候选 × 64 = 576** 个叶状态（实测 `leaf_states=576`）。
- 前缀树（`rollout_share_prefix=True`）按 `(父节点, 本回合 ops)` 复用**中间节点**，
  但**叶状态不去重**：`_leaf_values(leaf_states)` 前没有 `set(id)` 去重
  （`flat_rollout_greedy.py:565` 注释 "不缓存重复叶推理"）。实测重复率很低：
  **576 → 536~573 unique（0~7%）**，因为 rollout 随机动作让每个 rollout 的末状态几乎都不同。

### 3.2 每次编码干了什么

官方 `encode_board`（`Ant-Game/SDK/utils/features.py:161`，**不能改**）：

| 位置 | 做了什么 | 单叶成本（实测） |
|---|---|---|
| `features.py:163` | `np.zeros((28,19,19), float32)`（40 KB） | ~2 µs |
| `features.py:164-176` | **361 次 Python 循环**：`MAP_PROPERTY[x][y]` 查表 + 4 支 if + pheromone 2 次标量除法 | **~341 µs** |
| `features.py:177-196` | 塔（≤48）/蚁（数十）逐实体循环 | ~10 µs |
| `features.py:197-212` | 每个 `active_effect` **再 361 次 Python 循环** + 每次 `effect.in_range()`（`hex_distance` 函数调用） | **+150~180 µs / 效果** |
| `features.py:215-258` | `encode_stats`：`summarize` 里的 `tower_spacing_score` 是 **O(T²)**、`nearest_ant_distance`/`arc_coverage` 每蚁/每塔一次 `hex_distance`、`np.mean(list)` | **~55 µs** |
| `critic_leaf.py:173` | `np.stack(32×40 KB)` + `torch.from_numpy` + `.float()`（float32 上 `.float()` 是 no-op，无拷贝；CPU 上**无设备搬运**） | ~8 µs/叶 |

实测拆分（`_tmp_bench_encode_insitu.py`，真实叶状态，冷缓存、含 `clone`）：

```
clone 5.6 µs | 派生视图(C++→Python marshalling: pheromone_flat/tower_details/ant_details) 34.4 µs
官方 encode_board 381.4 µs | fast encode_board 48.0 µs
官方 encode_stats  59.0 µs
官方 encode_observation 462.8 µs → fast 104.7 µs（4.4×）
```

### 3.3 回答四个问题

**① 是否每次重建整张 28 通道？能否增量更新/缓存不变通道？**
是，每次 `np.zeros(28,19,19)` 后全量重写。但**大部分通道本来就每回合都变**（14/15 pheromone、
6-9 塔属性、10-13/16-19 蚁、20-27 效果）；真正"不变"的只有 **0-3 地形 4 个通道**（每玩家常量）。
⇒ 正确的做法不是"增量更新"，而是**把 4 个地形通道从常量掩码整块赋值**（已实现：省掉 361 次
`MAP_PROPERTY[x][y]` 查表与 4 支 if）。

**② 是否每次都 `np.zeros` / `torch.from_numpy` / `.float()` / 设备搬运？能否复用缓冲？**
- `np.zeros`：是（~2 µs/叶，578 次 = 1.2 ms/决策，0.06%）。**不值得**复用缓冲——`encode_observation`
  的返回值会被上层 `np.stack` 收集，复用同一块 buffer 会静默别名（`_leaf_values_with` 与
  `critic_leaf` 都是先收集后 stack）。
- `torch.from_numpy(np.stack(...))`：是，但 `.float()` 在 float32 上 no-op、`from_numpy` 零拷贝（只是视图），
  真实成本是 `np.stack` 的一次 1.3 MB 拷贝（~8 µs/叶，0.26%）。
- **设备搬运：没有**。C002 的 critic 用 `load_ckpt(..., device="cpu")` 加载
  （`critic_leaf.py:234`），`critic_leaf.py:173-176` 里没有任何 `.cuda()`/`pin_memory` ⇒ 无可省。

**③ 是否有 Python 层逐格循环（应向量化）？**
**是，而且是主要成本**：`features.py:164-176` 的 361 次循环（~341 µs）+ `features.py:207-212`
每个效果再 361 次（~150-180 µs）。已向量化（§5）。
`encode_stats` 里还有 `tower_spacing_score` 的 O(T²) 双循环与每蚁 `hex_distance` 循环，
但它们合计只有 ~55 µs/叶，且**改它会改浮点累加顺序** ⇒ 只写建议（§4-4）。

**④ 一个决策内是否对同一状态重复编码？**
**有，但很少**：`_leaf_values` 的输入里 `576 → 536~573` unique（0~7%），
来源是前缀树里两个 rollout 恰好停在同一个叶节点。可 memo（按 `id(state)`），
预计省 0~7% 的编码 = **0~20 ms/决策（0~1%）**，且要给 `CriticLeaf.values` 加去重层。
**收益/风险比不划算，不做**（数据见 §4-2）。

### 3.4 为什么"编码"比"网络纯前向"还慢

同一批真实叶状态、C002 的 9 候选决策：

| | 每叶 | 每决策（578 叶） |
|---|---|---|
| ③ 特征编码（board+stats+装配） | **487 µs** | 282 ms |
| ④ critic 纯前向（batch=32） | **118 µs** | 68 ms |

**编码是前向的 4.1 倍**。原因很具体：前向是"32 张图一次矩阵乘"（BLAS 摊薄，31 457 参数的小 CNN），
而编码是**逐叶、纯 Python 解释执行**的 361~722 次循环 + 数十次 pybind 取值 —— 解释器开销
（每步 ~0.5-1 µs）完全无法摊薄。这也是"把 28×19×19 拼装搬到 C++/向量化"能立竿见影的原因。

---

## §4 优化方案（按风险排序，含预计收益）

> 单位换算：9 候选决策 ≈ 578 次编码、总 ~1.9-2.3 s；"占比"按 §2.4 的 10 218.8 ms 基准。

### 低风险（不改数值，逐元素/逐位可验证）

| # | 方案 | 预计收益 | 状态 |
|---|---|---|---|
| 1 | **向量化 `encode_board`**：地形 4 通道用常量掩码整块赋值；pheromone 整块除法；超武效果用一次性 `(19,19,19,19)` `hex_distance` 查表 + `np.maximum(..., where=mask)`（替代 361 次 `in_range()`）；塔/蚁循环**保持原样**（累加顺序敏感） | 381→48 µs/叶（**−87%**）；**单决策 −165~−293 ms（−8~−15%）**；编码占比 13.8% → **3.7%** | **已实现**（`AZAI_FEAT_FAST_BOARD`，默认关），见 §5 |
| 2 | 同决策内**重复叶编码 memo**（按键 `id(state)` 复用已编码数组，batch 内容不变） | 叶去重率实测仅 0~7% ⇒ **0~20 ms/决策（0~1%）** | **测过，不做**：要动 `CriticLeaf.values` 的循环，收益/风险比差 |
| 3 | 编码直接写进预分配的 `(B,28,19,19)` 缓冲，省 `np.stack` 的 1.3 MB 拷贝 | `np.stack` 实测 23.2 ms / 5 决策 = **4.6 ms/决策（0.23%）** | **测过，不做**：要改 extractor API，收益太小 |
| 4 | `encode_stats` 的 O(T²) `tower_spacing_score` / 每蚁 `hex_distance` 向量化 | 55 µs/叶，若 2× 提速 ⇒ **16 ms/决策（0.8%）** | **只写建议**：会改 `np.mean`/浮点累加顺序，不是"不改数值" |

### 中风险（可能改浮点顺序/改变量语义）

| # | 方案 | 预计收益 | 判断 |
|---|---|---|---|
| 5 | `AZAI_FLAT_BATCH` 32→64（前向批 18→9 次） | forward 68 ms → 估计 50-60 ms，**0.3~0.5%** | 只建议：批组合变化可能让 CNN 最后一两位不同（严格来说是配置变更，不是纯优化） |
| 6 | 叶值折算改成 float32/向量化（`gamma^Δ` 逐叶 Python） | ~45 ms / 10 218 ms（0.45%） | 只建议：改数值 |

### 高风险 / 结构性（跨模块）

| # | 方案 | 预计收益 | 判断 |
|---|---|---|---|
| 7 | 把"填 28×19×19"搬进 `code/cpp_engine` binding（一次 C++ 调用填 pheromone+塔+蚁+效果，直接产出 `(28,19,19) float32`） | 省掉 34 µs 的 C++→Python marshalling + ~10 µs 实体循环 ⇒ **~23 ms/决策（1.2%）** | 属于 `cpp_engine`（另一个 agent 的区域）+ 需要新 binding 与位级对拍；编码优化完之后收益已不大 |
| 8 | 用"引擎 HP 差"替代远端叶的 critic 评估 | 省 ③+④ 的 18% | **改估计器/改决策**，不是优化，不在本轮范围 |

---

## §5 已实现的优化：改了什么 + 等价证据 + 加速倍数

### 5.1 改了什么

| 文件 | 改动 |
|---|---|
| `code/my_ai/az_intent/fast_board.py`（**新增**） | `fast_encode_board(state, player)`：与官方 `encode_board` 逐元素相同的向量化实现；`hex_distance_table()` 生成 `(19,19,19,19)` int8 距离表；地形/P0 高地/P1 高地/BARRIER/VOID 常量掩码；`AZAI_FEAT_FAST_BOARD` 开关（默认 `0`=关） |
| `code/my_ai/fireable_features.py:305` | `FeatureExtractor` 新增 `encode_board` 覆盖：开关关 ⇒ **原样调用 SDK 官方实现**（一个字节都不变）；开 ⇒ 走 `fast_encode_board`。`_fast_board_impl()`（`:88`）惰性导入，导入失败按"关"处理 |
| `code/test_match/_tmp_profile_flat_rollout.py`（新增，临时） | 四分项剖析 + 交替 A/B |
| `code/test_match/_tmp_bench_encode_insitu.py`（新增，临时） | 真实叶状态上的编码微基准 + 逐元素对拍 |
| `code/test_match/_tmp_verify_fast_board.py`（新增，临时） | 距离表/逐元素/张量/按规模分组 的对拍 |

**没有改**：`Ant-Game/`、`其他版本ai/`、任何生产入口（`az_bridge_ai*.py`）、`mcts.py`、
`flat_rollout_greedy.py`、`critic_leaf.py`、`pos_menu_ppo.py`、`light_s1hp.py`。

等价性为什么成立（三条，都可机械验证）：
1. 地形通道每格的取值只由 `(MAP_PROPERTY[x][y], player)` 决定 ⇒ 是**常量表**；
2. pheromone 是同一个表达式、同一个除数（`float(12*PHEROMONE_SCALE)`）、同一个 float32 落位
   （round-to-nearest-even），只是从标量循环改成整块 numpy 除法；
3. `effect.in_range(x,y)` 就是 `hex_distance((ex,ey),(x,y)) <= attack_range`
   （`game_state_facade.py:137`），而 `max(f32, f64)` 的落位 ≡ `max_f32(f32, f32(f64))`
   （float32 单调 + f32 值精确可表示）⇒ `np.maximum(..., where=mask)` 逐位相同。
   塔/蚁的逐实体 `+=` 循环**原样保留**（累加顺序敏感，不动）。

### 5.2 等价证据（协议 ①②）

**① 张量逐元素相等**

| 检查 | 规模 | 结果 |
|---|---|---|
| `hex_distance` 查表 vs 标量 `hex_distance` | 全 19⁴ = 130 321 个点 | **0 处不等** |
| 真实 trace 重放局面（stride=1，120 回合 × 双方） | **240 局面 × 2 玩家 = 480 张 board**，其中 **91 个局面带 active effects** | `np.array_equal` 全等、`dtype` 均 float32、`shape` 均 (28,19,19) ⇒ **0 处不等** |
| 真实搜索叶状态（`CriticLeaf.values` 抓的叶批次：r25p0、r33p0 两批） | 3 批 × 64 叶 × 2 玩家 = **384 张 board** | **0 处不等** |
| 合成局面（空 / 塔 / 蚁 / Deflector / Evasion 4 种超武效果） | 5 局面 × 2 | **0 处不等** |
| **喂给网络的整批张量** `torch.from_numpy(np.stack(boards)).float()` | **(240, 28, 19, 19)** | `torch.equal=True`，`dtype` float32/float32，`device` cpu/cpu |

**② 搜索输出（候选排序 + 最终选择）完全相同**

9 个决策点、开关关/开各跑 3 次（交替进行，同一 `_decision_idx`、每 rep 清空候选缓存）：

```
speedups  [1.095, 1.214, 1.082, 1.165, 1.159, 1.197, 1.173, 1.102, 1.093]
eq_scores_all=True   eq_choice_all=True
```

`last_scores` 是 float64 逐元素 `==` 比较（不是 round），`chosen_index` 也完全相同 ⇒
**候选排序与最终选择逐位一致**。

**③ 端到端（真实对局）**：用 `--ai0-env=AZAI_FEAT_FAST_BOARD=1` 重跑 `seed=7` 真实对局 32 回合，
与参考局（开关关）**逐回合 ops 完全相同（32/32，逐 op 差异 0）**。

**生产默认行为**：开关不设/为 0 时 `FeatureExtractor.encode_board` 直接调
`_SDKFeatureExtractor.encode_board`（与改动前同一条语句），只多一次 `os.environ.get`（~0.1 µs/次）。

### 5.3 加速倍数（墙钟，≥7 局面）

同一 9 个决策点，交替 A/B、每臂 3 次取最小：

| 统计量 | 值 |
|---|---|
| 单决策加速比 | **1.08 ~ 1.21（中位 1.16）** |
| 逐决策省时 | r25p0 **−165 ms**、r29p0 **−291 ms**、r33p0 **−293 ms**、r68p0 −205 ms、r103p0 −192 ms；2 候选决策 −33~−67 ms |
| 9 个决策合计 | 11 900.6 ms → 10 531.4 ms，**x1.130，共省 1 369 ms** |
| 编码段（9 候选） | **486.7 µs/叶 → 116.5 µs/叶（4.2×）**；每决策 281→65 ms |
| 其中 fast board 本身 | 48~62 µs/叶 —— 含 **34 µs 的 C++→Python 派生视图构建**（`pheromone_flat`/`tower_details`/`ant_details`，未变）与 5.6 µs `clone`；**真正被向量化掉的那段只剩 ~8 µs** |
| 编码占决策比 | **13.8% → 3.7%**（其中 fast board 2.0%、`encode_stats` 1.7%；后者未优化） |

方差/口径说明：本机当时有另一个 agent 的 8 进程对战梯在跑（`_tmp_ladder.py` C055 ×8），
绝对 ms 会被共租户抢占抬高（同一决策的"关"臂在两次运行间可差 10~15%），所以
**占比与"每叶 µs"是稳的，绝对 ms 只作量级参考**；加速比用交替 A/B + 每臂取最小来抵消。
（`docs/engine_round_cost_20261210.md` 的 62.7 µs/回合也是同机同负载口径下的历史读数。）

复现（`match_results/` 是 gitignore 的，下面命令会重新生成本次用到的 trace / json）：
```bash
# 取 trace（1 局真实对局，约 4 min，≤2 局限制内）
python code/test_match/match_via_sdk.py \
  --ai0=code/test_match/az_bridge_ai_m52_criticleaf.py --rounds=120 \
  --dump-round=99999:match_results/feature_profile_20261212/c002_trace_s7.json 7
# 四分项 + 交替 A/B（9 个真实决策，约 4 min）
python code/test_match/_tmp_profile_flat_rollout.py \
  --trace match_results/feature_profile_20261212/c002_trace_s7.json \
  --out /tmp/prof_ab_s7.json --repeat 3 --ab-fast-board
# 逐元素 / 张量 / 按规模分组（约 3 min）
python code/test_match/_tmp_verify_fast_board.py \
  --trace match_results/feature_profile_20261212/c002_trace_s7.json \
  --stride 1 --max-round 120 --out /tmp/verify_trace_s7.json
# 真实叶状态微基准
python code/test_match/_tmp_bench_encode_insitu.py \
  --trace match_results/feature_profile_20261212/c002_trace_s7.json --round 25 --player 0
# 端到端等价（32 回合，开关开 vs 关，逐 op 对比）
python code/test_match/match_via_sdk.py \
  --ai0=code/test_match/az_bridge_ai_m52_criticleaf.py \
  --ai0-env=AZAI_FEAT_FAST_BOARD=1 --rounds=32 \
  --dump-round=99999:/tmp/c002_trace_s7_fast32.json 7
```

---

## §6 建议下一步

**值得做**
1. **打开 `AZAI_FEAT_FAST_BOARD`**（或按登记规则新增一个配置编号，如 C057 = C002 + fast board，
   因为它只是"等价实现"、不改行为，也可以直接在现役默认里开；两种都不影响数值）。
   收益：单决策 −8~−15%（中位 −13%），对"3 s/手"预算的贡献是实打实的。
2. **把剖析口径固化**：`_tmp_profile_flat_rollout.py` 的四分项 + 交替 A/B 是本项目后续任何
   搜索侧改动的通用验收工具（比只看总时间更能定位回归）。
3. 想再往下压，只剩**引擎**（①占 64%，属 `docs/plan_engine_optimization_study_20261212.md` 那条线）
   和**候选生成 ⑤a 6.4%**（S1HP 预筛的 ~1 000 次 `advance_round`，也是引擎成本）。

**不值得做**
4. 编码再优化：编码到位后只剩 **3.7%**（`encode_stats` 1.7% + fast board 2.0%）。§4 的第 2/3 项（叶 memo、预分配缓冲）合计 <1.3%，
   第 4 项（`encode_stats` 向量化）<0.8% 且会改浮点顺序。
5. 把 `encode_board` 搬进 C++ binding（§4-7）：最多 1.2%，还要改 `cpp_engine` 并做位级对拍。
6. 调 `AZAI_FLAT_BATCH`（§4-5）：<0.5% 且会改批组合 ⇒ 归类为"配置变更/可能改数值"，不是优化。

**不要做**
7. 任何"用 HP 差替代 critic 叶"、"按 rollout 数截断叶评估"的做法 —— 那是改估计器（改决策），
   不属于本轮"不改数值"的范围；如果要做，应作为新配置编号单独预注册并对战。

---

## 附：本轮没有重复证明的既有结论

- C002 固定 N=64/H=16、7 个真实局面：引擎 ~70%、编码 ~12%、前向 ~6%；单决策 2.77 s
  = 引擎 2.01 s + 特征 310 ms + 前向 89 ms（另一会话的剖析，作为对照基线）。
  本轮独立复现出同量级：**引擎 64.3%、编码 13.8%（281 ms）、前向 3.9%（80 ms）**，
  差异来自对局/局面不同（本 trace 只有 0-2 座塔、5-9 只蚁）与共租户负载。
- 动态 rollout（C007 β=5/K8）的 59.5%/2.5%/31.8% 结构不在本轮范围内。
