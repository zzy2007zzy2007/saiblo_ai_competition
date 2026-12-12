# 计划：引擎（code/cpp_engine）性能剖析 + 低风险优化 + 位级等价验证（2026-12-12）

## 0. 背景与本轮范围

已确认事实（不重复论证）：
- 我们自己的引擎副本 = `code/cpp_engine/`，`src/*.cpp` 与官方 `Ant-Game/game/src/*.cpp` **逐字节相同**
  （只有 `main.cpp`、`comm_judger.cpp` 为 pybind/stdio 适配改动过），故官方源码即基准。
- 单回合成本：空局 76 µs、中局 115 µs、整局平均 ~150 µs（见 `docs/engine_round_cost_20261210.md`）。
- 相位入口：`code/cpp_engine/src/game.cpp:1882` `Game::next_round()`。

本轮只做**研究 + 最小验证**：
- 不改生产路径（`code/my_ai/`、`code/test_match/`）。
- 不改 `Ant-Game/`、`其他版本ai/`。
- 所有改动只落在 `code/cpp_engine/` 的**新文件**或**编译开关**，且**默认关**（原行为为默认）。

## 1. 交付物

1. `code/cpp_engine/prof/ant_prof.h` + `ant_prof.cpp`：剖析计数器的声明/定义（独立 TU，不进生产 pyd）。
2. `code/cpp_engine/prof/profile_phases.cpp`：**独立剖析 harness**（自带 main，链接 `src/*.cpp`），
   脚本化对局（双方确定性规则出招）→ 每回合每相位 steady_clock ns → CSV。
3. `code/cpp_engine/src/game.cpp`：仅在 `-DANT_PROFILE_PHASES` 下插入相位打点（默认编译与原来完全一致）。
4. `code/cpp_engine/prof/verify_equiv.py`：两套构建（baseline / optimized）逐回合指纹对比（≥20 seed）。
5. `code/cpp_engine/prof/build_variants.ps1`：分别构建 baseline / profiling / optimized 版本的 pyd。
6. `docs/engine_optimization_study_20261212.md`：最终研究报告。

## 2. 剖析口径

相位划分（严格对应 `next_round` 的调用顺序）：
`attack_ants / move_ants(begin_move_phase 建缓存 → 每蚁 choose+resolve → end_move_phase) /
teleport_ants / update_pheromone(map.next_round + 每蚁沉积) / manage_ants / generate_ants /
increase_ant_age / update_coin / update_items`

`move_ants` 内部额外用累加器把 `choose_ant_move`（每蚁一次 softmax 采样 + 打分）与
`resolve_ant_step` 分开统计，并计数 `prepare_enhanced_move_cache` 的重建次数
（回合内塔被打掉会 `invalidate_enhanced_move_cache()` → 下一次 choose 全量重建）。

统计：每相位 µs/回合（mean / p50 / p90）、占比、以及按蚂蚁数 / 塔数的趋势。

## 3. 脚本化对局（可重复）

- 双方使用**确定性规则**出招（无随机数），op 序列写死在 harness 内：
  按"到敌营距离"排序的可建塔格列表顺序建塔（`Basic`）→ 逐级升级到 2 级（类型由塔 id 决定）；
  固定回合升级基地（Ant/Barrack）；固定回合放技能（Lightning/EMP）。
- 引擎内 RNG 只由 seed 决定，因此整局逐位可重复。
- 覆盖前/中/后盘：记录每回合的蚂蚁数、塔数，事后按阶段分桶。

## 4. 位级等价验证协议

- **判据**：同 seed + 同 ops 序列 ⇒ 逐回合 `(rng_state, base_hp×2, coin×2, base_levels×2×2,
  weapon_cds, tower_details 全字段, ant_details 全字段, pheromone 的 double 位模式)` 完全一致，
  且终局 `(winner, round)` 一致。
- **规模**：≥20 个 seed × ≥200 回合。
- 做法：同一脚本分别用两套 `native_game.pyd` 跑，导出 JSON 指纹，逐字节 diff。
  另加官方一致性测试 `code/cpp_engine/test_official_consistency.py`（官方 `main.exe` 对照）作为外部锚点。

## 5. 优化候选（先测再动）

优先级假设（待 A 阶段数据证实/推翻）：
1. `Output` JSON 录像在嵌入式路径下**从未被读取**（`output.next_round()` 只在 judger 路径调用），
   但 `manage_ants`/`generate_ants` 每蚁每回合都在写 json → 纯浪费，且 `cur["ants"]` 无界增长。
   若成立，加开关跳过（默认仍录像）→ 位级等价风险极低。
2. `choose_ant_move_enhanced` 内 `crowding_penalty` 为 O(蚂蚁数)，每蚁每候选调一次。
3. `prepare_enhanced_move_cache` 的 Dijkstra 重建（含回合内失效重建）。
4. 编译开关（-O3 / -march=native **+ -ffp-contract=off** / -flto）。
5. 容器 reserve、每回合临时 vector 复用。

## 6. 纪律

- 生产默认行为不变；所有优化都必须能通过 §4 的 20-seed 指纹对比，否则只写进清单不落代码。
- 卡住/失败如实记录在最终文档 §6。
