# 回合级续跑可行性调研（2026-11-02）

调研对象：`code/test_match/match_via_sdk.py`（裁判）、`code/test_match/az_bridge_ai.py`（我方 AI）、
`code/cpp_engine/binding.cpp` + `m1_support.cpp`（pybind 重包装引擎，源码同 `Ant-Game/game/src/game.cpp`）、
`_tmp_ladder.py`（对局驱动）。**未改任何代码。**

## §1 引擎能否导出/恢复完整局面

**没有现成接口。** `binding.cpp` 只暴露：`init_game` / `apply_operation_list`(恒走冷路径) / `advance_round` /
`clone` / `can_apply_dry|cold`，以及只读 getter：`round` `is_ended` `winner` `base_hp` `base_levels` `coin`
`weapon_cds` `tower_details`(11字段) `ant_details`(12字段) `pheromone_flat` `active_effects`(5字段)
`super_weapon_usage` `rng_state_now`(只读)。没有 `get_state/set_state/save/load/to_dict/from_dict`。

**完整局面需要的字段**（从 `m1_support.cpp:402-457` 拷贝构造函数枚举的 live state）：
round/winner/is_end、id 计数器(ant_id/barrack_id/tower_id)、random_seed + rng_state、map(格子归属+
base_camp*/tower* 指针 + 信息素)、双方 player(coin / super_weapons_usage / ant_target)、基地(hp/两个等级)、
`item[2]`(4 超武的 cd/duration/x/y)、towers(11字段 + changed/destroy)、ants(12字段)、movement_policy/cold 配置。
派生缓存(risk field / enhanced_* move cache)每次 move phase 无条件重算，**不需要存**。

**卡点**：rng_state 只有读(`rng_state_now`)没有写；三个 id 计数器也没暴露。手动"拼 set_state"要改 C++
并重编 `native_game.pyd`，且有漏字段→静默分歧的风险。

**但根本不需要**：引擎是**完全确定性**的。唯一随机源是单一 LCG
`rng_state=(25214903917*rng_state+11)&(2^48-1)`，`init_game` 时由 `random_seed` 决定
(`game.cpp:174-177 / 1376`)，移动/战斗/超武/bewitch 全走它。⇒ 给定 (seed, movement_policy="enhanced",
cold, op历史) 的局面**唯一确定**。**replay（从 round 0 重放 op 历史）就是精确恢复**，`advance_round ≈ 62.7µs/次`
（`bench_rollout_cost.py` 中局实测）⇒ 重放 250 回合 ≈ 15ms，可忽略，零 C++ 改动。

## §2 checkpoint 方案

- **内容**：`{seed, runnerup_first, cold, ops_history[0..R-1]}`——每回合双方 op 列表。因为引擎确定，
  op 历史**就是**完整局面，不必存塔/蚁/金币（`_OPS_HISTORY` 已在存，`--dump-round` 也在存 state，可复用）。
- **插哪**：`run_match` 循环里 `advance_round()` 之后（第 807 行后），每回合追加一行 JSON + flush；
  顺带记 `state_to_text(state)` 或 `rng_state_now()` 当校验指纹，resume 时比对确认 replay 一致。
- **频率/体积**：每回合，~几十字节/回合 ⇒ 512 回合 < 50KB，成本≈0。
- **存哪**：`match_results/ladder_logs/<tag>/<token>.ckpt.jsonl`（与 progress 同处，看门狗/重试都能读到）。
- **resume 触发**：`_tmp_ladder.py` 的 `--retry-invalid`/`--final-sweep`/`--watchdog-stall-min` 判无效后，
  重跑带 `--resume-from=<ckpt>`（而不是现在从 round 0 整局重跑）。`match_via_sdk` 读 ckpt →
  `GameState.initial(seed)` → 逐回合 apply 双方 op + advance 到 R → 起两个 AI 子进程并喂 R 回合历史 →
  从 R 继续主循环。中断类型（watchdog 杀树 / LADDER_TIMEOUT / 单步读超时 / crash）都杀了子进程，
  resume 必须重建 AI（见 §3）。

## §3 AI 无状态性影响（关键）

- **我方 az_bridge_ai**：搜索**每决策无状态**——`decide()` 每次从当前 shadow facade 重新
  `mcts.search(...)`，无跨回合 MCTS 树缓存 ⇒ 它的状态完全由 (seed, op历史) 决定，可用 replay 重建。
  但它持有 shadow facade（`GameState.initial(seed)` 逐回合 apply/advance）+ 可选 oracle 会话，
  是有状态外壳；replay 时若走 `decide()` 会**逐回合重新搜索**（= 白省）。⇒ 必须加**快进模式**：
  收到 `<replay R>` 头 + op 历史时只 apply/advance、不搜索。改动 ~40 行。
- **外部 C++ AI（magica / cpp_lure_v4）**：黑盒、有状态，只能喂 R 回合协议让它内部重建模拟，
  **它的搜索无法跳过** ⇒ 重放 0..R-1 仍需重跑它的搜索（这正是单步 >120s 的那部分）。
- **结论**：resume 要真省时间，我方侧快进即可；**对手是外部 C++ 时，它那一半的搜索省不掉**。

## §4 结论 + 实现量级

**可行，但收益被"对手是否可重放"卡住。**
- 引擎侧：replay 精确、免费（~15ms），无需 C++ 改动。
- 硬卡点不在引擎，在 AI：外部 C++ 对手必须重搜索 ⇒ **"省半小时/局"只在双方都是我方 AI（或可快进的
  AI）时成立**；对冠军/亚军，只能省我方那一半 + 引擎时间。
- **最小可行方案（纯 Python，~150 行，不动 C++/不重编引擎，风险低）**：
  1. `match_via_sdk`：每回合落盘 ckpt（~30 行）+ `--resume-from` replay 重建进主循环（~40 行）；
  2. `az_bridge_ai`：加快进模式（~40 行）；
  3. `_tmp_ladder`：无效局重跑改走 resume（~20 行）。

> 若目标是"对冠军/亚军也能省半小时"，那不可行——黑盒进程的搜索状态无法导出，这是硬限制，
> 不是实现能绕过去的。
