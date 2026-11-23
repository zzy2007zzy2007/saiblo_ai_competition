# 计划：E3 自对弈 8 局采集冒烟（replay + 实体帧，2026-11-22）

> 任务：用 **PPO E3**（`training_history/ppo_v3_e3_long/iter0150.pt`）自对弈 **8 局**，
> 同时落盘 ① `.replay.json`（决策序列，可完整回放）② 实体帧特征（塔/蚁 token + 42 维 stats + terminal 标签，
> **64 帧/局**），并校验"信息完整、可重建"。**只跑 8 局**，用实测体积/耗时外推 1024 局。

## 0. 先读代码得到的三个结论（决定了实现方式）

| 候选 | 能不能落 replay + 帧 | 结论 |
|---|---|---|
| `code/test_match/_tmp_ladder.py` | **不存在**（全仓 glob `*ladder*` 只有 `dash/sources/ladder.py`、`_ladder_watchdog.ps1`） | ❌ 不可用 |
| `code/test_match/eval_ppo_v3_vs_ppo.py` | 决策口径对（`available_classes → encode_observation → masked_log_softmax → 采样 → step_decision`），但 `play_one()` **只返回一局汇总 dict**：`hp/winner/rounds/dec_ms/hist_*`。**没有** replay 落盘、**没有**逐帧 board/stats/实体 dump | ❌ 能力不足（不改既有文件 ⇒ 不往里加） |
| `code/my_ai/az_intent/az_selfplay.py` | 能落 `.replay.json` + `.ents.jsonl` + `.npz`，但它是 **AZ 搜索**采集器（`SparseUcbTree`/flat rollout），**不是 PPO 策略自对弈** | ❌ 口径不对 |

⇒ **新增一个采集脚本**，复用"训练同一条前向"的原语（`build_policy` / `available_classes` /
`encode_observation` / `masked_log_softmax` / `step_decision` / `make_facade` / `assert_cpp_engine`），
自己写"一局"的循环并在决策点取实体快照；**不改任何既有文件**。

## 1. 口径（硬要求）

| 项 | 值 | 依据 |
|---|---|---|
| 策略 | `E3 = training_history/ppo_v3_e3_long/iter0150.pt`（`arch=small`、`head_mlp=64`、62,496 参数、`stats_dim=42`、24 类 macro） | 本次实测 `load_ckpt` 打印 |
| 动作采样 | `sample`（mask 后按 softmax 采样，= 训练分布；`argmax` 会塌成恒 HOLD） | `eval_ppo_v3_vs_ppo.py:27` |
| 位置层 | env 默认 `AZAI_PPO_V3_POS_SOURCE=s1hp`（建塔/闪电现算 Δhp，= 训练与部署口径） | `ppo_v3_pos.py:405` |
| 破平 | **`AZAI_S1HP_TIEBREAK=random`**、`AZAI_S1HP_TIEBREAK_SEED=53` | M51：采集口径用它（`docs/m51_tiebreak_random_20261122.md`） |
| 特征 | `AZAI_FEAT_FIREABLE=0` ⇒ 42 维 stats（与 `posnet_A_k5_m32.pt`/E3 的 `stats_dim` 一致） | `ppo_v3_collect.default_feat` |
| 引擎 | C++ facade，建局/每回合/首决策前都 `assert_cpp_engine`（无逃生口） | `ppo_v3_pos.assert_cpp_engine` |
| seeds | 7/7r/8/8r/9/9r/10/10r = **4 seed × 2 座位**（`seat_a ∈ {0,1}`） | 任务书 |
| 局数 | 8（`--seeds 7,8,9,10 --both-seats`） | 任务书"只跑 8 局" |

座位 `7` vs `7r` 的差别来自"actor RNG 播种含 `seat_a`"（`AZAI_RNG_MODE=seat`，= `eval_ppo_v3_vs_ppo.py`
的现状默认）：同一 seed 但交换"哪一侧是 A" ⇒ 两条不同的 torch 随机流 ⇒ 两局不同的对局。
（`E3 vs E3` ⇒ 两个座位是同一份权重，所以"座位"只影响随机流与标签命名。）

## 2. 落盘格式

### 2.1 `replays/*.replay.json`（照 `az_selfplay` 的 `antwar2-replay/1`）

```json
{"format":"antwar2-replay/1","engine":"cpp_native","collector":"collect_ent_frames_selfplay",
 "seed":7,"seat_a":0,"seats":{"a_seat":0,"b_seat":1},
 "config":{...},
 "steps":[{"round":0,"op0":[[t,a0,a1],...],"op1":[...]}, ...],
 "result":{"winner":0,"hp":[h0,h1],"rounds":N,"terminal":true,"value_target_p0":x}}
```
`op0`/`op1` = **每个回合双方实际被执行的 op**（空列表 = HOLD）。seed + steps ⇒ 逐位可重建。

### 2.2 `frames/ent_8g.npz`（键集合照 `distill_top2/entity_ds_128.npz`）

| 键 | 形状 | 说明 |
|---|---|---|
| `tower_cont` | (N,32,3) f32 | `[is_own, hp/max_hp, cooldown=0]` |
| `tower_type` | (N,32) i16 | **原始 TowerType ID**（0,1,2,3,4,11,…,43；16=pad） |
| `tower_level` | (N,32) i8 | **引擎给的 `t.level` ∈{0,1,2}**（18=pad）——E 的关键列 |
| `tower_pos` | (N,32) i16 | `x*19+y`（361=pad） |
| `tower_mask` | (N,32) bool | |
| `ant_cont` | (N,48,4) f32 | `[is_own, hp/max_hp, level/2, age/64]`（照 `model.py` 文档语义） |
| `ant_kind` / `ant_behavior` / `ant_pos` / `ant_mask` | (N,48) | 同 `entity_ds_128` |
| `stats` | (N,42) f32 | 决策点 42 维（`encode_observation`，**fp32 原值**） |
| `value` | (N,) f32 | terminal 标签 = **clip(终局 hp 差/20, ±1)**（该帧 `player` 视角） |
| `terminal_hp_diff` | (N,) i16 | 未裁剪的终局 hp 差（该帧 `player` 视角）——**C 校验用** |
| `seed` / `round` / `player` | (N,) | 局号 / 回合 / 视角座位 |
| `game_uid` / `frame_idx` | (N,) i32 | 局内序号（8 局拼起来后仍能回到原决策点） |
| `coins_us` / `coins_opp` / `hp_us` / `hp_opp` | (N,) i32 | **B 校验用**（与回放到该回合的状态对拍） |

slot 数取 `entity_ds_128` 的 **32/48**（实测该批 max 6 塔 / 25 蚁；本次采集会打印真实 max 与溢出计数）。

### 2.3 `frames/board_8g.npy`

`(N,28,19,19) float16` —— **fp16 量化后存**（与 `lowq_f64/board.npy`、`entity_ds_128_board.board.npy` 同精度），
外加 `board_8g.meta.json`（shape/dtype/每帧来源）。这是 1024 局磁盘估算的主项。

## 3. 校验（交付重点）

* **A replay 可重放**：取 2 局，用 replay 的 `steps` 重放（循环照 `_diag_ppo_argmax_vs_exec.py:307-377`），
  终局 `base_hp`/`winner`/`rounds`/`terminal` 与 replay 的 `result` **逐字段对拍**；
* **B 帧↔对局一致**：随机抽 **20 帧**（`default_rng(20261122)`），对每帧回放到它的 `(round, player)`
  决策点，重算 `coins/towers(owner,x,y,type,level,hp)/ants(owner,x,y,hp,max_hp,kind,age,beh)/stats/board`，
  与 npz 中该帧的列**逐项比对**（塔/蚁按多重集比，杜绝顺序敏感）；
* **C 标签齐全**：每帧 `terminal_hp_diff`/`value` 非 NaN、非缺失，`value == clip(diff/20,±1)` 自洽，
  且同局同 seed 一致；报 NaN/缺失计数；
* **D 体积**：board 帧 / 实体帧 / replay 三者的实测字节数 + 1024 局外推；
* **E 高级塔占比（最先报）**：每帧"该方最高塔等级"分布（无塔/L0/L1/L2+，分我方/敌方）
  + "任一方含 L2+ 的帧占比" + 塔类型直方图 + 每局升级 op 数。
  **判据**：若 L2+ 帧占比 < 5% ⇒ "E3 自对弈"也造不出高级塔 ⇒ 1024 局的意义要重新评估。

## 4. 新文件（只加不改）

| 文件 | 作用 |
|---|---|
| `code/test_match/collect_ent_frames_selfplay.py` | 采集器（8 局：replay + 64 帧/局实体帧 + board） |
| `code/test_match/_verify_collect_ent_smoke.py` | A/B/C/D/E 校验 + 1024 局外推 |
| `docs/collect_smoke_20261122.md` | 结果文档 |
| `training_history/collect_ent_1024/{replays,frames}` | 数据（新建） |

## 5. 风险与护栏

1. **进程纪律**：机器上已有 2 个 python 进程 ⇒ 先 `Get-Process python`；本次 `--workers 8`（仓库铁律总进程 ≤16）。
2. **s1hp 慢**：建塔 ~107 ms / 闪电 ~67 ms；`AZAI_PPO_V3_POS_MAX_MS` 默认 500 ms 的护栏在满载时可能误触
   ⇒ 本次显式 `AZAI_PPO_V3_POS_MAX_MS=1500`（M6 文档记过同一现象）。
3. **编码**：Windows 管道 stdout 是 GBK ⇒ 所有命令带 `PYTHONIOENCODING=utf-8`（否则 emoji 日志直接崩）。
4. **不静默回退**：采集器启动即断言 `AZAI_S1HP_TIEBREAK == "random"`、`ckpt` 存在且 `arch/head_mlp/stats_dim` 打出来；
   若把 env 去掉 ⇒ 直接 raise（防"以为开了其实没开"，M39 的教训）。
5. **时钟/功率**：8 局总耗时用 wall clock 报，不与别的实验并发。
