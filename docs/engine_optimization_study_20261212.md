# 引擎性能系统剖析与可落地优化清单（2026-12-12）

> 对象：`code/cpp_engine/`（官方 C++ 引擎的 pybind 封装；`src/*.cpp` 与 `Ant-Game/game/src/*.cpp`
> 逐字节相同，仅 `main.cpp` / `comm_judger.cpp` 为适配改动，故官方源码即基准）
> 硬约束：**任何优化都必须位级等价**（同 seed + 同 ops ⇒ 逐位相同结局）。
> 本轮性质：研究 + 最小验证；生产路径（`code/my_ai/`、`code/test_match/`）未改，`Ant-Game/` 未改。
>
> 相关计划：`docs/plan_engine_optimization_study_20261212.md`
> 相关前作：`docs/engine_round_cost_20261210.md`（单回合成本订正）、`docs/clone_engine_optimization_research_20261129.md`（clone 成本）

---

## §1 结论

### 1.1 热点排序（实测，两个盘面）

剖析用独立 harness（`code/cpp_engine/prof/profile_phases.cpp`，直接链接 `src/*.cpp`，
`-DANT_PROFILE_PHASES` 在 `next_round()` 每个相位前后打 TSC 时间戳），跑**确定性脚本对局**，
分相位统计。两个工作负载：

- **P = 生产相似负载**：把 20-seed 等价验证用的那套随机 ops 脚本（`verify_equiv.py --dump-script`）
  喂进 harness。均 10.2 蚁 / 0.7 塔 / 1959 回合。
- **T = 塔多的脚本对局**：确定性 bot 按"到敌营距离"顺序建塔+升级，覆盖前/中/后盘。
  均 12.6 蚁 / 5.5 塔 / 1357 回合。

| 相位 | P: µs/回合 | P 占比 | T: µs/回合 | T 占比 |
|---|---:|---:|---:|---:|
| `attack_ants` | 0.22 | 0.2% | 1.16 | 0.3% |
| `move_ants` → **`begin_move_phase`（增强移动缓存重建）** | **73.2** | **57.5%** | **207.3** | **58.4%** |
| `move_ants` → 每蚁循环 | 8.3 | 6.6% | 39.3 | 11.1% |
|   └ 其中 `choose_ant_move`（每蚁打分+softmax） | 7.5 | 5.9% | 37.1 | 10.4% |
|   └ 其中 `resolve_ant_step` | 0.34 | 0.3% | 0.71 | 0.2% |
| `teleport_ants`（内部又触发缓存重建） | 6.4 | 5.1% | 20.7 | 5.8% |
| `update_pheromone`（全图扩散 + 每蚁沉积） | **1.11** | **0.9%** | **1.91** | **0.5%** |
| `manage_ants`（**Output JSON 录像**） | **35.9** | **28.2%** | **81.2** | **22.9%** |
| `generate_ants` | 1.80 | 1.4% | 3.16 | 0.9% |
| `increase_ant_age` | 0.08 | 0.1% | 0.19 | 0.1% |
| `update_coin` | 0.02 | 0.0% | 0.05 | 0.0% |
| `update_items` | 0.11 | 0.1% | 0.22 | 0.1% |
| **合计** | **127.2** | 100% | **355.2** | 100% |

（绝对值跨进程会话有 ±20% 漂移，**占比是稳定的**；表内为同一批次内测得。）

**直接回答题目里的两个问题**

- `choose_ant_move` 占 **5.9%（P）/ 10.4%（T）**：0.65–1.81 µs/蚁次，10–13 蚁次/回合。
- `update_pheromone` 占 **0.9%（P）/ 0.5%（T）**：约 1–2 µs/回合。
  **"全图扩散"根本不是瓶颈**：`Map::next_round()` 是 19×19×2 = 722 次整数运算
  （`aco.cpp:116`），整张 `Map` 只有 11.6 KB（`point` 32 B × 361），常驻 L1；
  每蚁沉积的 O(L²) 去重（`aco.cpp:76`）只在蚂蚁死亡那一回合发生。
  两者相差 **7–20 倍**，"优化信息素"是伪热点。

**随规模增长的趋势（关键）**

- 回合成本随**塔数**线性涨，与蚂蚁数弱相关：
  `begin_move_phase` 每次重建要跑 `4 + T` 次单源 Dijkstra
  （每方：worker 计划 + combat-base 计划；外加**每个敌方塔**各一次，
  `game.cpp:464-509`），`T` = 全场存活塔数。
  实测 `plans/round` = 5.35（T=0.7）→ 10.98（T=5.5），**每计划 11.5–18 µs**。
  于是 **缓存成本 ≈ (4 + T) × 11.5~18 µs**：T=0 → ~60 µs；T=10 → ~160 µs；T=30 → ~400 µs。
- 蚂蚁数只线性影响 `choose_ant_move`（0.65–1.81 µs/只）与 `manage_ants`（0.3–1.6 µs/只，录像）。
- 分阶段（T 负载）：早期(1–40) 252 µs、中期(41–120) 275 µs、后期(121+) 461 µs —— 后期变贵**几乎全部**
  来自塔数上升带来的缓存重建，而不是蚂蚁变多。

### 1.2 推荐做的前 3 项（收益/风险）

| # | 优化 | 实测/预计省 | 等价风险 | 状态 |
|---|---|---:|---|---|
| 1 | **嵌入式路径关掉 Output JSON 录像**（`record_output`） | **P: −45.6 µs/回合（−36%）**；T: −81 µs | **极低**（录像对状态只写不读） | ✅ 已实现并验证 |
| 2 | **编译开关 `-O3 -flto -ffp-contract=off`** | **再 −14.8 µs/回合（−18%）**（1.56× → 1.91×） | **低**（不改浮点语义；已 20 seed 验证） | ✅ 已验证（未改 `build.sh`，见 §6） |
| 3 | **`refresh_static_risk_fields` 不再每回合无条件重建** | 3–8 µs/回合（≈1.4 µs/塔），T 大时 ~4–12% | 低（需按"有道具激活/塔变化"精确门控，见 §3-#3） | ⬜ 清单（本轮未落代码） |

合并 #1+#2 的实测总收益（20 seed × 4911 回合，同一会话内 A/B）：
**126.8 µs → 66.4 µs/回合 = 1.91×**（中局/整局同口径，见 §4）。
相当于把"整局平均 ~150 µs"压到 **~70–80 µs**。

---

## §2 剖析方法（A 的完整口径）

### 2.1 harness 结构

| 文件 | 作用 |
|---|---|
| `code/cpp_engine/prof/ant_prof.h` / `ant_prof.cpp` | 计数器声明/定义（独立 TU）；`__rdtsc` + `atomic_signal_fence` 打点 |
| `code/cpp_engine/prof/profile_phases.cpp` | 独立 harness（自带 `main`），链接 `src/*.cpp` + `m1_support.cpp`，**不碰 pybind** |
| `code/cpp_engine/src/game.cpp` | 仅 `#ifdef ANT_PROFILE_PHASES` 下插入相位打点；**默认编译与原来逐字节等价** |
| `code/cpp_engine/prof/analyze_profile.py` | CSV → µs/p50/p90/占比/按蚁数、塔数分桶 |
| `code/cpp_engine/prof/build_variants.ps1` | 构建 base / opt / opt3 三套 `native_game.pyd`（互不覆盖，不进仓库） |

**为什么用 TSC 而不是 `steady_clock`**：Windows 上 `steady_clock` 只有 ~100 ns 粒度，
而 `attack_ants`/`pheromone` 这类相位只有 0.2–2 µs，用 chrono 测会被量化噪声吞掉。
改用不变的 TSC（本机 2.495 GHz，harness 启动时用 300 ms 与 `steady_clock` 对表，输出 `# tsc_hz=`），
并在每次读表前后加 `atomic_signal_fence`，防止编译器把引擎工作跨越打点重排
（这个坑真实踩到过：没有 fence 时 `update_items` 的时间戳会落到 `update_coin` 之前）。

**开销**：每回合 11 个相位打点 + 每蚁 4 次打点 ≈ 0.5 µs/回合（<1%），A/B 两侧同构。

### 2.2 脚本对局（可重复）

`profile_phases.cpp` 内置确定性 bot（无自身随机数）：

- 建塔格来自 `map.cpp` 的 `tower_blocks` 两张表（每方 33 格，写死在 harness 里），
  按"到敌营距离"升序建 → 前线先起塔 → 有塔被拆、有缓存失效，接近真实对局；
- 偶数回合建塔、奇数回合升级（升级类型由 `id % 4` / `id % 3` 决定，确定性）；
- 固定回合升基地（3/9 蚁、15/21 兵营）、固定回合放技能（%13 闪电、%17 EMP、%19  deflector、%23 闪避）；
- 引擎 RNG 只由 seed 决定 ⇒ 整局逐位可复现（同 seed 两次运行的 `rng_state` 完全一致，已验证）。

另支持 `--ops FILE`：直接吃 `verify_equiv.py --dump-script` 生成的随机 ops 脚本，
这样"生产相似负载"与"等价验证"用的是**同一份 ops**，口径可对齐。

### 2.3 相位打点与拆分

`next_round()`（`game.cpp:1936`）依次打点：`ENTER / ATTACK / CACHE / MOVE_LOOP / TELEPORT /
PHEROMONE / MANAGE / GENERATE / AGE / COIN / ITEMS`；`move_ants` 内部再用累加器把
`choose_ant_move` 与 `resolve_ant_step` 分开，并计数
`prepare_enhanced_move_cache` 的重建次数、`reverse_weighted_plan` 的调用数、堆 push/pop 数。

得到：`cache = CACHE−ATTACK`，`moveloop = MOVE_LOOP−CACHE`，`teleport = TELEPORT−MOVE_LOOP`，…

### 2.4 缓存相位内部再分解（回答"到底贵在哪"）

| 缓存相位成分 | P（T=0.7） | T（T=5.5） |
|---|---:|---:|
| `refresh_static_risk_fields`（静态风险场全图重建） | 2.95 µs（1.02 次/回合） | 7.79 µs（1.11 次/回合） |
| `compute_enhanced_traffic_field`（全图清零 + 每蚁 7 格） | 0.99 µs | 1.11 µs |
| `reverse_weighted_plan` Dijkstra × (4+T) | ~61.5 µs | ~198 µs |
| 其中：计划数/回合 | 5.35 | 10.98 |
| 其中：每计划 pop 数（= push 数） | 173.5 | 174.5 |
| 其中：每计划耗时 | 11.5 µs | 18.0 µs |

⇒ **缓存相位的 ~90% 就是那串 Dijkstra**，而每个 Dijkstra 只有 ~174 次堆操作 + ~1000 次邻居松弛，
平均 ~200 cycles/pop，已经接近该算法在 -O2 下的"自然成本"（详见 §3-#2 的实测：换更硬的堆实现只快 0–2%）。
**唯一有量级意义的杠杆是减少计划数**，而计划数是行为的一部分（见 §5）。

### 2.5 复现命令

```powershell
# 1) 建剖析 harness（注意 TMP 必须指向 ASCII 路径，见 §6 卡点）
$env:TMP="C:\gcc_tmp"; $env:TEMP="C:\gcc_tmp"
g++ -std=c++17 -O2 -DANT_PROFILE_PHASES -I code/cpp_engine/include -static `
    code/cpp_engine/src/{game,ant,map,building,coin,item,operation,aco,comm_judger,output}.cpp `
    code/cpp_engine/m1_support.cpp code/cpp_engine/prof/ant_prof.cpp `
    code/cpp_engine/prof/profile_phases.cpp -o _tmp/prof/profile_opt.exe

# 2) 跑（脚本对局 / 生产相似负载）
.\_tmp\prof\profile_opt.exe --seed 1 --rounds 512 --out _tmp/prof/a.csv
python code/cpp_engine/prof/verify_equiv.py --pyd-dir _tmp/prof/build/opt/code/cpp_engine `
    --out _tmp/prof/eq_opt.json --seeds 20 --rounds 250 --dump-script _tmp/prof/ops
.\_tmp\prof\profile_opt.exe --seed 1 --rounds 250 --ops _tmp/prof/ops/ops_seed1.json --out _tmp/prof/b.csv

# 3) 分析
python code/cpp_engine/prof/analyze_profile.py _tmp/prof/b.csv
```

---

## §3 逐项优化清单（file:line / 现状 / 改法 / 收益 / 等价风险）

> "风险"= 破坏位级等价的风险。已标注 ✅ 的是本轮已验证过的。

### ① `choose_ant_move`（每蚁一次打分 + softmax）

现状（`game.cpp:1069` `choose_ant_move_enhanced`，`game.cpp:961` legacy 版）：

| 子项 | 位置 | 现状 | 可改法 | 收益 | 风险 |
|---|---|---|---|---|---|
| 候选枚举返回 `std::vector<tuple>` | `game.cpp:213` `legal_move_candidates` | 每蚁每调用一次堆分配（≤6 元素） | 改成栈上定长数组 / `static thread_local` 复用 | ~0.05–0.1 µs/蚁 ≈ 1% | **低**（顺序不变） |
| `crowding_penalty` O(蚂蚁数) | `game.cpp:685`，被 `game.cpp:1138` 每候选调一次 | worker 蚁每回合最多 6×(N) 次 `distance()`，N=蚁数 | 用"占用格计数网格"（dist 0/1 两档）替代线性扫描 | 0.2–0.5 µs/蚁，蚁多时 ~3–5% | **中**（浮点累加顺序会变："1.0×k + 0.35×m" 与逐只加不等价） |
| 敌方塔列表每蚁重建 | `game.cpp:1149-1152` | 每个 combat 蚁一次 `vector` 构建 + 堆分配 | 每相位构建一次（塔在移动相位内可能被拆，需按失效重建） | ~0.1 µs/combat 蚁 | 低-中（要保证"拆塔后重建"时序一致） |
| `tower_plan_for` 线性查找 | `game.cpp:566` | 每候选取每个敌方塔都线性扫 `enhanced_tower_plans` | 建 `tower_id → plan*` 哈希/数组索引 | 小 | **低** |
| softmax 每候选一次 `exp` | `game.cpp:1243` | 6 次 `std::exp` / 蚁 | **不能**查表或换近似 | — | **高（禁止）** |
| 是否每蚁重算 BFS/最短路 | — | **没有**：最短路已上移到 `begin_move_phase` 每回合一次 | — | — | — |

### ② `update_pheromone` / `map.next_round()`（全图扩散）

| 子项 | 位置 | 现状 | 可改法 | 收益 | 风险 |
|---|---|---|---|---|---|
| 全图衰减 | `aco.cpp:116` `Map::next_round` | 无条件 19×19×2 = 722 次整数运算，~0.5 µs | 理论上可只更新"有蚁/有变化格"，但衰减是**全局乘法**，每格每回合都必须更新 | ~0 | 改不得（≠等价） |
| 每蚁沉积去重 | `aco.cpp:70-80` | `std::find` O(L²)，只在蚁死亡回合 | 用 19×19 bool 访问表 → O(L) | 只在死亡回合省几十 µs 的 1/回合 ≈ 0.2% | 低 |
| `get_pheromone()` 每回合拷贝 | `map.h:74`，`output.cpp` 里序列化 | 仅 judger 路径 | 嵌入式路径已随录像一起关掉 | 已包含在 #1 | — |

**结论：整条信息素链路 0.5–0.9%，不值得动。**

### ③ `refresh_static_risk_fields`（静态风险场）

| 现状 | 位置 | 说明 |
|---|---|---|
| 每回合全量重建 | `game.cpp:249`，被 `update_items()` 末尾 `mark_risk_fields_dirty()`（`game.cpp:1467`）无条件置脏 | 代价 = 2×361 清零 + Σ塔 (361 × `distance()`) + 道具 3×361；实测 **1.4 µs/塔/回合**（T=5.5 → 7.8 µs；T=20 → ~28 µs） |
| 改法 | 只在该真会变的回合置脏：`drift_items()` 只在"有道具在生效"时移动道具；`update_items` 的 duration 递减也只在有道具有效时改变风险场。把 `mark_risk_fields_dirty()` 改成"本回合开始前存在 duration>0 的道具 或 塔集合发生增删改" | |
| 收益 | 3–8 µs/回合（P/T），塔多时 4–12%；**不随蚁数增长** | |
| 等价风险 | **低**（要小心 1→0 那一回合：必须在递减**之前**判断，否则会漏掉"道具消失"的场变化） | |

### ④ `attack_ants` / `manage_ants`

| 子项 | 位置 | 现状 | 可改法 | 收益 | 风险 |
|---|---|---|---|---|---|
| `manage_ants` 写录像 | `game.cpp:1752` `output.add_ant` | 每蚁每回合构造一个 nlohmann::json 对象（≈10 次堆分配） | 嵌入式路径跳过（`record_output`） | **P: −45.6 µs（−36%）** | **极低** ✅ |
| `manage_ants` 两趟 erase | `game.cpp:1746-1802` | 先删 Success/Fail，再删 TooOld | 合并成一趟（注意 `judge_base_camp()` 的中断时序） | ~0.1 µs | **中**（中途 return 的时序必须一致） |
| `attack_ants` 塔×蚁二重循环 | `game.cpp:1481-1561`、`building.cpp:30` | 每塔 `find_attack_target` 扫全部蚁；AOE 再扫一遍 | 预建"每格蚁表" | T×N 次距离计算 ≈ 0.2 µs（P） | 中（选择目标时的 tie-break 依赖遍历顺序） |
| `output.add_tower`（塔被拆时） | `game.cpp:2205` | 每拆一塔一次 json | 同 #①（`record_output` 门控） | 已含 | 极低 |

### ⑤ `generate_ants`

| 子项 | 位置 | 现状 | 可改法 | 收益 | 风险 |
|---|---|---|---|---|---|
| `choose_spawn_cell` 6 方向 × `crowding_penalty` | `game.cpp:1613` | 每次生成 6×O(N) 距离 | 与 ①同源的占用网格 | ~0.1 µs/生成 | 中 |
| `ants` 容器无 reserve | `game.hpp:78`，`game.cpp:1655` `push_back` | 扩容时要拷贝 `Ant`（含 `trail_cells` vector） | `init_game` 里 `ants.reserve(512)` | 小（每局几十次扩容） | **极低**（不改变任何行为） |
| 每塔 6 方向扫描 + 抽签 | `game.cpp:1681-1743` | 已经是 O(1)/塔 | 可缓存"塔邻格"表（塔不动） | 很小 | 低 |

### ⑥ 编译选项

| 项 | 实测 | 说明 |
|---|---|---|
| `-O3 -flto -ffp-contract=off`（无 `-march`） | **1.56× → 1.91×**（再省 18%） | ✅ 已 20 seed 验证逐位相同，见 §4 |
| `-march=native`（配 `-ffp-contract=off`） | 无增益（78.7 vs 79.8 µs，噪声内） | 不建议：绑定本机 CPU 且没收益 |
| `-march=native` 单独用 | **危险** | gcc 默认 `-ffp-contract=fast`，有 FMA 时会做 `a*b+c → fma`，**改变浮点结果** |
| `-ffast-math` / `-fassociative-math` / `-freciprocal-math` | **禁止** | 重排浮点、改 `exp`/除法的语义 |
| 当前 `build.sh` | `-O2 -fPIC -shared`，**无 `-g`** | 官方 Makefile 是 `-g` 无优化；两边浮点结果仍一致（x86-64 SSE2 + 无 fast-math），已由历史 `test_official_consistency.py` 验证 |

### ⑦ 数据结构 / 冗余拷贝

| 子项 | 位置 | 现状 | 可改法 | 收益 | 风险 |
|---|---|---|---|---|---|
| `Map::point` 32 B，`map[19][19]` = 11.6 KB | `map.h:42` | L1 友好，`next_round` 顺序访问 | 无需改 | — | — |
| `PathPlan` 5.8 KB 按值返回 + 赋值 + `push_back` | `game.cpp:373,464-509` | 每计划约 3 次 5.8 KB 拷贝（~23 KB/计划，~250 KB/回合） | 改成 `std::unique_ptr`/引用输出/预分配槽位 | ~1–3 µs/回合（cache 的 1–4%） | **低**（纯数据搬运，不改语义） |
| `directional_field_scores` 每次分配 2×`int[19][19]` + 3 个 vector | `game.cpp:589` | **仅 legacy 策略**会走 | legacy 若还要用，至少改成 `thread_local` 复用 | legacy 专属 | 低 |
| `deep_clone` | `m1_support.cpp:405` | 已优化过（跳过派生缓存），~19–22 µs | 见 `docs/clone_engine_optimization_research_20261129.md` | 不在 `next_round` 内 | — |

---

## §4 已验证的优化（C 的硬要求）

### 4.1 改了什么

**优化 A：嵌入式路径跳过 Output JSON 录像**（唯一进入代码的行为改动）

- `include/game.hpp:104` 新增 `bool record_output = true;`（默认 true = 原行为）+ `set_record_output()`
- `src/game.cpp:1651/1664/1676`（`generate_ants` ×3）、`game.cpp:1752`（`manage_ants` ×1）：
  `output.add_ant(...)` → `if (record_output) output.add_ant(...)`
- `m1_support.cpp:61`：`init_game()` 里 `record_output = false`（并把该字段加进克隆构造函数）

**为什么可以关**：`Output` 是回放/网页录像器，**对引擎状态只写不读**。
判题路径（`Game::init()` → `round_read_from_judger` → `dump_round_state`）会用到它，
而 `output.next_round()` 只在 `game.cpp:2590`（`dump_round_state`）里调用；
嵌入式路径（`init_game` + `advance_round`）**永远不调用** `dump_round_state`，
于是 `cur["ants"]` 只增不减、越写越大（512 回合 = 数千个 json 对象），纯浪费。
判题路径的默认行为保持原样（`record_output` 默认 true）。

**优化 B（编译开关）**：`-O3 -flto -ffp-contract=off`。

### 4.2 位级等价证据

协议：同 seed + **同一份 ops 脚本**，把两套 `native_game.pyd` 分别跑一遍，逐回合算
SHA-256 指纹（覆盖 `rng_state`、双方基地 HP/金币/基地等级、双方武器 CD、
**全部塔字段**、**全部蚁字段**、**信息素的 IEEE-754 原始位**、`is_ended`、`winner`），
再逐回合比对。

```powershell
python code/cpp_engine/prof/verify_equiv.py --pyd-dir <DIR> --out eq.json --seeds 20 --rounds 250
python code/cpp_engine/prof/compare_equiv.py eq_base.json eq_opt.json --labels base,opt
```

| 对比 | seeds | 回合数 | 指纹不一致 | 结论 |
|---|---:|---:|---:|---|
| base（官方源码，-O2）vs **opt**（+优化 A） | 20 | 4911 | **0** | 逐位等价 ✅ |
| base vs **opt3nm**（优化 A + `-O3 -flto -ffp-contract=off`） | 20 | 4911 | **0** | 逐位等价 ✅ |
| base vs opt3（再加 `-march=native`） | 20 | 4911 | **0** | 逐位等价 ✅（但不建议用，见 §3-⑥） |
| **外部锚点**：官方源码编译的 `main.exe` vs 我们的 pyd（`test_official_consistency.py`，30 回合） | 1 | 30 | 0 | 一致 ✅ |

说明：`test_official_consistency.py` 的官方可执行文件 `Ant-Game/game/output/main.exe` 在本机不存在，
本轮把 `Ant-Game/game/src/*.cpp`（**只读**）编译到 `_tmp/official/main.exe`，用同一脚本跑通 30 回合，
因此"官方源码 ⇒ 我们的 pyd"这条锚点仍然成立；opt 与本锚点之间由"opt ≡ base"传递。

### 4.3 实测加速（同会话、背靠背，20 seed × 4911 回合）

| 构建 | µs/回合 (mean) | sd | p50 | vs base |
|---|---:|---:|---:|---:|
| base（-O2，原始源码） | 126.78 | 9.80 | 117.5 | 1.00× |
| **opt**（+A，-O2） | **81.17**（复测 80.34） | 6.96 | 74.2 | **1.56×**（复测 1.58×）（配对中位数 1.556×，逐 seed Δ=45.6±8.5 µs） |
| **opt3nm**（+A，-O3 -flto -ffp-contract=off） | **66.36** | 4.89 | 60.5 | **1.91×**（配对中位数 1.904×，Δ=60.4±7.8 µs） |

> 注：不同会话之间 base 的绝对值会漂到 142 µs（±12%），所以**倍数**只在同一批次内可比。
> `-march=native` 那版（opt3）在同批次为 79.8 µs，比 opt3nm 略慢 → 不采纳。

### 4.4 被否掉的实验（诚实记录）

- **手写堆替掉 `std::priority_queue<tuple>`**（用同一套 `std::push_heap/pop_heap` + 等价的
  四元字典序比较器，理论可证 pop 顺序完全相同）：
  交替重复 6 次测量，`us/plan` 13.76 → 13.90（P 负载）、14.61 → 14.35（T 负载）
  ⇒ **在噪声内，无收益**。已**回滚**，不进入代码。结论：Dijkstra 的堆不是瓶颈，
  ~174 次 pop/计划的成本已经贴住算法下界。
- `-march=native`：无增益（见 §3-⑥）。

### 4.5 生产 pyd A/B 实测（2026-12-13，接入路径验证）

上面 §4.3 是"独立可执行 + 三种构建"的数字。这一节是把优化**真的编成 pyd**、与**仓库里在用的旧 pyd**
（`code/cpp_engine/native_game.pyd`，2026-11-29 22:40，sha256 `3488389…e957`）做同窗口 A/B 的结果。

| 项 | 旧 pyd | 新 pyd | 倍数 |
|---|---|---|---|
| 源码状态 | `bb79380`（无优化） | 本轮 + `record_output` 门控（含 `game.cpp:2205`） | — |
| 编译 | `-O2` | `-O3 -flto -ffp-contract=off`（`build.sh` 默认；`-march=native` 已排除） | — |
| sha256（前 7 位） | `3488389` | `f7b024c` | — |
| **纯引擎 µs/回合**（20 seed × 4911 回合，`advance_round` 计时） | **98.69**（sd 5.81） | **58.07**（sd 6.19） | **1.70×**（配对中位 1.74×，Δ=40.6±6.3 µs） |
| 位级等价 | — | 逐回合 SHA-256 **0/4911 不一致** | — |
| 官方 `main.exe` 锚点（30 回合，判题路径） | 通过 | 通过 | — |

**s1hp 决策级等价 + 成本**（`_tmp_bench_s1hp_topk.py`，H=32，20 个真实闪电决策点，reps=2，同 seed）：

| 项 | 旧 pyd | 新 pyd | 倍数 |
|---|---|---|---|
| 20 个决策点的选格（K=8 pick / K=24 pick / 全量 best 格）序列 | — | **逐项相同**；`round/player/n_legal/hold_hp/best_full_dhp`、每点候选列表也全同（0 处不一致） | — |
| K=8 ms/决策（median） | 32.8 | **22.4** | **1.46×** |
| K=24 ms/决策 | 91.7 | **61.8** | **1.48×** |
| 全量 271 格 ms/决策 | 1016.7 | **667.2** | **1.52×** |
| 整局 wall（seed 8300000 / 8300001） | 35.8 s / 77.5 s | 17.3 s / 45.9 s | 2.07× / 1.69× |

**flat rollout 64 × H16**（`_tmp_profile_flat_rollout.py` + `c002_trace_s7.json`，9 个真实决策，3 reps 取 min）：

| 项 | 旧 pyd | 新 pyd | 倍数 |
|---|---|---|---|
| 9 个决策合计 | 14994 ms | **10326 ms** | **1.45×**（配对中位 1.43×，区间 1.19–1.59×） |
| 其中 `advance_round`（引擎） | 9435 ms | **5653 ms** | **1.67×** |
| `advance_round` 占总耗时比例 | 64.3% | **54.7%** | — |
| 编码 + 装配（board+stats+encobs） | 4505 ms | 4364 ms | 1.03×（本次未动） |
| 新 pyd 的分项占比 | — | adv 54.7% / encobs 21.3% / board 18.3% / clone 8.1% / expand 5.6% / other 10.6% | — |

**为什么决策级只有 1.45–1.52×，而不是引擎的 1.70×**：单次决策 = 引擎 rollout + 一批**不随引擎变快**的
固定开销（候选生成、特征编码、网络前向、Python 记账）。由
`1/D = f/E + (1−f)`（E=1.70、D=1.46…1.45）反解出**引擎占决策成本 f ≈ 75–76%**
⇒ 决策级加速的上限就是 `1/(0.76/1.70+0.24) ≈ 1.45×`。s1hp 与 flat 两条路径独立反解出的 f 一致，
说明这个口径自洽。想把决策级做到 1.6× 以上，必须动那 24%（= 搜索侧编码，见 S1 开关）。

> 口径说明：本次 A/B 期间机器上有 3 个 `match_via_sdk` + 1 个 8 进程 ladder 在跑，
> **绝对 ms 被抬高**，但新旧两版是**同窗口配对**测的，倍数可用。

复现：

```powershell
pwsh -File code/cpp_engine/build.ps1 -Out _tmp/pyd_new/native_game.pyd   # -O3 -flto -ffp-contract=off
python code/cpp_engine/prof/verify_equiv.py --pyd-dir _tmp/pyd_new --out _tmp/prof/eq_new.json --seeds 20 --rounds 250
python code/cpp_engine/prof/compare_equiv.py _tmp/prof/eq_old.json _tmp/prof/eq_new.json --labels old,new
python code/cpp_engine/prof/run_with_pyd.py --pyd-dir _tmp/pyd_new `
    --script code/test_match/_tmp_bench_s1hp_topk.py -- --target-points 20 --max-games 2 --json out_new.json
python code/cpp_engine/prof/run_with_pyd.py --pyd-dir _tmp/pyd_new `
    --script code/test_match/_tmp_profile_flat_rollout.py -- --trace match_results/feature_profile_20261212/c002_trace_s7.json
```

---

## §5 明确**不要做**的（会破坏位级等价）

1. **换 `exp` 实现 / 查表 / 近似 softmax**（`game.cpp:1243`、`game.cpp:1054`）：
   softmax 的 `exp` 结果直接决定采样阈值比较，任何近似都会改结局。
2. **改浮点运算顺序或类型**：把 `double` 改 `float`、把 `a*b+c` 拆/合成 FMA、
   把 `1.0 + w1*x1 + w2*x2 - w3*x3` 重排成别的结合顺序（`game.cpp:445`、`game.cpp:1054`、
   `game.cpp:1243`）。特别注意 **gcc 默认 `-ffp-contract=fast`**：
   只要目标支持 FMA（`-march=native`/`-mavx2 -mfma`），就会自动融合 → 必须显式 `-ffp-contract=off`。
3. **改 48-bit LCG 的抽取次数/顺序**（`game.cpp:179-194`）：
   包括"少抽一次""提前 return 而不抽""把 `random_index(n)` 换成别的取模方式"。
   注意 `resolve_random_move_steps`（`game.cpp:1324`）里 `random_index(3)` 与
   `choose_random_legal_move` 的抽取次序也是行为的一部分。
4. **`-ffast-math` / `-Ofast` / `-fassociative-math` / `-freciprocal-math`**。
5. **改 Dijkstra 的计划数/源点集合**（例如"只给最近的 3 个塔建计划"、
   "没有 combat 蚁就不建塔计划"、"跨回合复用旧计划"）：
   计划值直接进打分（`game.cpp:1177-1187`），少算/复用都会改移动决策。
6. **把 `teleport_ants` 里的"每步 invalidate → 下一步全量重建"改成"批量后只重建一次"**
   （`game.cpp:1327` `invalidate_enhanced_move_cache()`）：
   看起来是纯浪费（teleport 相位 5–8% 都在重建缓存），但中间态缓存会改变后续蚂蚁的候选分数
   → 行为改变。要做只能作为**另一条臂**，用强度测试而不是等价验证来验收。
7. **改 `crowding_penalty` 的求和方式**（`k×1.0 + m×0.35` 的单次乘加 ≠ 逐只累加，
   见 §3-①）——除非用"同序、只跳过 0 项"的实现（如每格维护有序邻蚁 id 列表），
   否则只是"看起来等价"。
8. **改移动策略本身**（`MovementPolicy::Enhanced` 的任何权重/温度/阈值常数）：
   这不是性能优化，是行为改动，必须走对战略评测。

---

## §6 风险、落地建议与卡点记录

### 6.1 可以直接进生产（低风险）

1. **优化 A（`record_output`）**：已 20 seed × 4911 回合逐位等价 + 官方锚点通过。
   落地动作：重跑 `bash code/cpp_engine/build.sh`（源码已改，Pyd 仍是旧的二进制）。
   ⚠️ 仓库里的 `code/cpp_engine/native_game.pyd` 是 **git 跟踪的二进制**，本轮**故意没有覆盖它**
   （避免提交 1.2 MB 二进制、也避免其他正在跑的实验被换库惊到）。
2. **编译开关**：在 `build.sh` 第 40 行的 `"$GXX" -std=c++17 -O2 -fPIC -shared \`
   改成 `-std=c++17 -O3 -flto -ffp-contract=off -fPIC -shared`。
   已 20 seed 验证（opt3nm）。前提：**必须带 `-ffp-contract=off`**，且**不要**加 `-march=native`
   （无收益 + 绑机器）。

### 6.2 需要单开一臂验证强度（不能只验等价）

- 减少 Dijkstra 计划数 / 跨回合复用计划 / 增量修复计划：预计能把剩余的 ~82% 缓存成本砍一半以上
  （T=10 时 160 µs → 80 µs），但**行为会变**，必须用 `code/test_match/ab_search_modes.py --paired-sides`
  做镜像 A/B（A=挑战臂），看胜率/Δhp 是否掉。
- 批量 teleport 重建（§5-6）：同上。

### 6.3 本轮的卡点（如实记录）

| 卡点 | 现象 | 处理 |
|---|---|---|
| MinGW 汇编器在非 ASCII 的 TEMP 下失败 | `can't create C:\Users\曾子岩\AppData\Local\Temp\cc*.o` | `$env:TMP=$env:TEMP=C:\gcc_tmp`（`build_variants.ps1` 里已写死） |
| `g++`/`ld` 无法把**绝对**中文路径当 `-o` | `cannot open output file D:\2026…\native_game.pyd` | 从仓库根用**相对**路径编译（脚本已改） |
| `git archive \| tar` 在 PowerShell 里管道损坏 | `Damaged tar archive` | 先 `-o` 落到 tar 文件再 `tar -xf` |
| `pwsh` 不是命令（是 `powershell` 5.1） | — | 脚本用 `& script.ps1` 直接调用；`$ErrorActionPreference=Stop` 时原生 stderr（LTO 警告）会中止脚本 → 局部改 `Continue` |
| 独立 exe 缺 MinGW DLL | `STATUS_ENTRYPOINT_NOT_FOUND (0xC0000139)` | harness 用 `-static`；pyd 把 3 个 DLL 拷到同目录 |
| `steady_clock` 粒度 100 ns | 相位时间被量化成 0/100/200 ns，且无 fence 时前后乱序 | 改 `__rdtsc` + `atomic_signal_fence` |
| 官方 `main.exe` 不存在 | `test_official_consistency.py` 直接 FileNotFound | 只读官方 `src/` 编到 `_tmp/official/main.exe`（未改 `Ant-Game/`） |

---

## §7 一句话

引擎的回合成本形状是 **"每回合 4+T 次单源加权 Dijkstra" + "每蚁一次 softmax 打分" + "每蚁一次 JSON 录像"**；
本轮把最后一项整条删掉（-36%）再叠 `-O3/-flto`（-18%），做到 **1.91×** 且逐位不变；
剩下的 ~82% 全在那串 Dijkstra 上，**在"位级等价"的约束内基本到顶**，再想快一倍必须放宽等价（换一条臂验证）。
