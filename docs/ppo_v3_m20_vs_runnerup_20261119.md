# M20：把 PPO 策略接成 SDK 协议 AI，量它打**亚军**（真对手）

> 时间：2026-11-19 / 分支 `feat/rollout_search_20261021` / 计划 `docs/plan_ppo_v3_m20_vs_runnerup_20261119.md`
> 桥 `code/test_match/ppo_bridge_ai.py` ｜ harness 副本 `code/test_match/_m20_ppo_vs_external.sh`
> 读数器 `code/test_match/_m20_summarize.py`（胜负/成本/动作分布）、`code/test_match/_m20_traj.py`（逐回合轨迹）
> 产物：`match_results/m20_ppo_vs_external/{M20_AB,M20_VS_RV4,M20_VS_RUNNERUP}/`
> 提交：`c67c64e`（桥 + harness 副本 + 读数器 + `ppo_v3_ai.py` 的 meta bug 修复）、
> `6f3ca35` + 本文所在提交（主测量读数 + `_m20_traj.py` + `docs/experiment_log.md` 三条 result）

## 0. 三句话结论

1. **PPO 打亚军 = 0W-16L-0D，胜率 0.0%（Wilson 95% [0.0%, 19.4%]），Δhp −26.38 ± 2.12。**
   这是 PPO **第一次**上外部真对手标尺；16 局全部 `verdict=engine`、双方 `illegal=0`、影子局面
   `mismatch=0`、`decode_fail/error_hold/illegal_self` 全 0（读数本身是干净的）。
2. **它跟搜索家族是一个量级，谈不上"PPO 超过搜索"**：与**同 seed 同座位**的历史搜索批
   `VS_RU_k48rand`（0W-16L，Δhp −27.94 ± 1.85）在 Δhp 上**统计无法区分**
   （差 +1.56 ± 2.99，t = +0.52）；但明显不如搜索家族的最好那批 `US_VS_RU_ECON`
   （4W-11L，Δhp −11.40，差 −15.69 ± 5.11，t = −3.07）。
   ⇒ 按预注册判据落在"**比搜索更差**"那一格（0W），但更准确的读法是"**同级的弱端**"。
3. **对 `rule_v4` 的 84.4% 一分钱没传导过来**：同一份 ckpt、同一套位置层，换成亚军就把
   HOLD 率从 67.1% 顶到 83.3%，把"能打死的对手"换成"打不死的对手"。
   ⚠️ `rule_v4`（= `code/test_match/rv4_pkg/main.py`，Python，作者参赛 AI 排 16/50）与
   **亚军（`cpp_lure_v4.exe`）是两个不同对手**，本文所有"对亚军"的数字都指后者。

---

## 1. 桥接设计：`code/test_match/ppo_bridge_ai.py`

### 1.1 关键决策：**协议层一行都不重写**

`code/test_match/ppo_v3_ai.py`（2026-11-18，为 M2b 写的"PPO SDK 适配器"）已经把最难的一块做完了，
而且**跑通过**（`match_results/ai*_ppo_v3_ai_seed*.stderr.log`：`mismatch=0`、`illegal_total=0`、
`terminal=True`；当时 ckpt 是未训练的 `m2a_v2/iter0005`，100% HOLD —— 那是策略的问题，不是桥的问题）。
所以 `ppo_bridge_ai.py` 是**薄壳**，只做三件事（详见该文件 docstring）：

1. **环境变量契约**：`AZAI_PPO_CKPT` / `AZAI_PPO_POS_SOURCE` / **`AZAI_PPO_MODE`**（任务书三件），
   外加 `AZAI_PPO_POS_MAX_MS`、`AZAI_PPO_DEVICE`、`AZAI_PPO_DEC_LOG`、`AZAI_PPO_TRACE`。
   `AZAI_PPO_MODE=sample|argmax` 映射到既有的 `AZAI_PPO_TEMP`（`sample` ⇒ 1.0 = 按策略概率
   `multinomial` 采样，种子 = `sha256("ppov3|seed|player|dec_n")` ⇒ 固定 seed 可复现；
   `argmax` ⇒ 0 = 贪心）。**显式给的 `AZAI_PPO_TEMP` 优先**（诊断臂不用改 MODE）。
2. **M20 的默认值**：ckpt = `training_history/ppo_v3_m5_long/iter0200.pt`（现役最优，对 rv4
   in-process 84.4%，`iter=200 / train_scope=head / arch=small / n_params=56136`）；
   位置层 = **`s1hp`**（部署口径，与 M10/M11 一致）；`AZAI_PPO_POS_MAX_MS=2500`。
3. 启动时把**实际生效**的配置打一行 stderr（逐局日志里可核对），然后原样委派 `ppo_v3_ai.main()`。

### 1.2 「协议 state → `ppo_v3_pos` 需要的 facade」怎么造（抄的就是 `az_bridge_ai.py` 那条路）

**不解析局面文本反猜状态，而是建一个影子局面**：裁判用的就是 `match_via_sdk` 进程内的
`GameStateFacade`；我们在子进程里用**同一个类 + 同一个 seed** 建影子局面
（`GameState.initial(seed=..., cold_handle_rule_illegal=...)`），按裁判的确切顺序重放：

```
init 行（"<player> <seed>"）→ 建影子 facade
每回合：p0 先写操作 → p1 收到 → p1 写 → p0 收到 → 双方 apply
        → facade.advance_round() → 用 state_to_text(facade) 与收到的字节**对拍**
```

⇒ 两边状态**按构造同步**；决策吃的是我们自己影子 `GameStateFacade`（与训练时**同一个对象类型**），
文本只用于对拍。**每回合的对拍分歧都计数**（`mismatch`），而不是像当年两个 C++ AI 那样靠内嵌模拟
悄悄分歧然后静默弃权。M20 的 16 局：`mismatch=0`（逐局核过）。

决策路径与 `ppo_v3_collect.collect_game_policy` 严格同口径：

```
av     = available_classes(state, player)                      # 精确且便宜（不跑位置层）
obs    = feat.encode_observation(state, player, np.zeros(96))
pol.eval()                                                     # ⚠️ BN：train 模式会让前向不一致
logits = policy({"board": obs.board, "stats": obs.stats})       # (24,)
logp   = masked_log_softmax(logits, avail_mask)                 # mask 在 softmax 之前
m_id   = multinomial(logp.exp())      # AZAI_PPO_MODE=sample；argmax 臂 ⇒ argmax(logp)
cls    = macro[m_id]                   # macro 从 ckpt spec 读（= 全 24 类）
op     = step_decision(state, player, cls, av=av, macro=macro)  # 只给被采到的类算一次位置 + B3 守卫
        → can_apply 复核 → 失败则 fail-closed 退化成 HOLD
```

### 1.3 两条顺序纪律（都属"静默失效"型：不 raise，只是读数全错）

1. `AZAI_PPO_V3_POS_MAX_MS` 必须在 `my_ai.az_intent.ppo_v3_pos` **被 import 之前**写进 `os.environ`
   —— 那个模块 import 时就把 `POS_MAX_MS` 读成**模块常量**（`ppo_v3_pos.py:66`）。
   ⇒ 桥**先设 env、再 import** `ppo_v3_ai`。
2. 桥**不能**先动 `sys.stdout`：`ppo_v3_ai` import 时把 `sys.stdout.buffer` 存成协议通道
   （`_PROTO_OUT`）。若先把它指到 stderr，操作包会写进 stderr、裁判在 stdout 上永远读不到
   ⇒ 整局静默弃权（与当年 C++ AI 那类事故同型）。

### 1.4 顺手修掉一个真 bug（`code/test_match/ppo_v3_ai.py`）

`load_policy_from_ckpt` 的 `meta.stats_dim` 直接读 `pol.enc.stats_mlp[0].in_features` ——
那只对 `arch="bb"` 成立。**`arch="small"`** 的编码器是 `SmallPolicyNet`，**没有** `stats_mlp`
（stats 原样拼进头）⇒ 现役最优 ckpt（`m5_long/iter0200`，arch=small）**根本起不来**：
`AttributeError: 'SmallPolicyNet' object has no attribute 'stats_mlp'`（在权重加载完之后才炸）。
改用 `ppo_v3_collect.policy_stats_dim`（它同时覆盖 bb/small，采集器也用它）。
**这不是"为了跑通而改口径"**：只是把"读架构元信息"的路换成官方那一份，其它一行没动。

### 1.5 `RESULT` 行由谁打（任务书这条有个小误解，记一笔）

`_tmp_ladder.py:83` 的正则读的 `RESULT seed=... winner=... verdict=...` 是**裁判**
`code/test_match/match_via_sdk.py:1064/1096` 打的；`az_bridge_ai.py` 自己**一行都不打**。
我们的 AI 只往 **stderr** 写日志（`match_results/ai{0,1}_<stem>_seed<N>.stderr.log`）。
⇒ 桥不重复实现 RESULT（多打一行只会污染自己的 stderr 读数）；`_tmp_ladder` 照样能读到胜负，
M20 的 16 局 `verdict=engine` 全部解析成功（§3.3 的逐局表就是证据）。

### 1.6 harness：`_us_vs_external.sh` 的**副本**（原脚本一行没改）

只改了三处（文件头逐条写了理由）：

1. `--ai0` ⇒ `${AZAI_BRIDGE:-code/test_match/ppo_bridge_ai.py}`；
2. 环境里多了 PPO 三件套（BASE/搜索配置在这条臂里无意义，故不再对 BASE 做逐字断言）；
3. `OPP` 多了 `rule_v4`（对照标尺）与 `ppo`（A=B 自检）两个选项；输出目录独立成
   `match_results/m20_ppo_vs_external/`，日志目录仍是 `match_results/ladder_logs/<TAG>/`。

顺带修了原脚本一处**墙钟列一直读错**的小 bug：`sed 's/.* //;s/ min//'` 在
`[7] rc=0  0.1 min` 上把 `.* ` 贪婪吃到最后一个空格 ⇒ 只剩 `min`（原批次墙钟列其实一直显示 `minm`）；
副本改用 `awk '{print $(NF-1)}'`。**原脚本没动**（历史读数照旧）。

---

## 2. 成本口径（先看清"谁慢"）

| | 我们（PPO 一侧） | 对手（亚军 exe） |
|---|---|---|
| 每决策 | p50 **2.3 ms** / p95 **145 ms** / max **266 ms** | 一整局 13.5 min ÷ ~500 决策 ≈ **1.6 s/决策** |
| 每局（16 局主测量） | 计算时间合计 **7.9 s**（= 墙钟的 **1.4%**） | 吃掉了墙钟的 ~98% |

* **主测量总成本 41 min（2467 s）/ 16 局，`JOBS=6`**（每局 3 个进程：裁判 + 我们 + 对手
  ⇒ 6 局并行 ≈ 12 个 python，符合 ≤16 纪律）；每局墙钟中位 **14.0 min**、最长 16.3 min。
* ⚠️ 所以"PPO 一局只要 1-2 分钟"这个预期**只在双方都很快时成立**（PPO vs PPO = 0.9 min/局）；
  打亚军时**瓶颈是对手**，我们的成本优势在这条测量里根本不体现。
* 对照：搜索家族打亚军的历史批次是 **31-38 min/局**（同 harness），差额里有一部分是我们自己
  的搜索开销（我们这边是 `AZAI_ITERS=256` 的 flat 搜索）。

---

## 3. 自检（先做，否则读数不可信）

### 3.1 A=B 对称性（`ppo_bridge_ai.py` vs 它自己，4 局 = seeds 7 7r 8 8r，`TAG=M20_AB`）

| 指标 | 值 |
|---|---|
| 战绩 | **2W-2L-0D = 50.0%**（Wilson [15.0%, 85.0%]） |
| Δhp | **0.00 ± 8.16**（se） |
| 座位 | **P0 0/2、P1 2/2** |
| 硬断言 | `verdict=engine` 4/4、**裁判侧 `illegal=0`**（= 我们发出去的 op 全合法）、逐决策 JSONL 无异常 ⇒ **全过**；⚠️ 我们侧 stderr 的 `illegal_total/mismatch` 因下文"文件名撞车"**不作数** |
| 成本 | 3.4 min / 4 局（0.9 min/局）；每决策 p50 2.5 ms / p95 162 ms |

**怎么读这两条**（别读错）：

* **50% 是镜像对称的必然**：两个 AI 是同一份代码 + 同一份 ckpt，`7` 与 `7r` 是**同一局的两个座位
  拷贝**（`_tmp_ladder` 的"确定性检查"显示两者读数**逐字段相同**）。所以"50%"本身**不能**证明桥没有
  座位偏置 —— 能证明的是**两个座位都跑出了干净的对局**：0 非法、0 分叉、`verdict=engine`，
  且两个座位的决策量相当（P0 716 决策 / HOLD 75.7%；P1 774 决策 / HOLD 72.0%）
  ⇒ 不是"某一座位悄悄失效/被饿死"。
* **座位 1（后手）赢下 2/2 个独立对局** —— 与 M10 的读数一致（M10：A=B 时座位 0 只赢 2/16 / 4/16）。
  ⇒ 单座位胜率**不能**当强度读，配对（每 seed 各坐一次）是必需的。
* ⚠️ **A=B 批的 stderr 文件名会撞车**（`match_via_sdk` 的命名是 `ai<座位>_<该座位玩家标签>_seed<N>`）：
  两个座位都是 `ppo_bridge_ai` ⇒ 同一个 seed 的两局会写**同一个** stderr 路径、互相覆盖/交错。
  所以 A=B 批的 `HOLD率 / illegal_total / mismatch` **列不可信**（上表那三列来自这个撞车文件）；
  本节的硬断言以 **`RESULT`（裁判）+ 逐决策 JSONL（按 `seed`+`seat` 唯一命名）** 为准。
  正式批次（对手标签不同）没有这个问题。

### 3.2 对照标尺（vs `rv4_pkg`，8 局 = 4 seeds × 2 座位，`TAG=M20_VS_RV4`）

| 指标 | 值 | 判据 |
|---|---|---|
| 战绩 | **6W-2L-0D = 75.0%**（Wilson [40.9%, 92.9]%） | 预注册 70-90% ⇒ **通过**（in-process 84.4%，差 9.4pp；n=8 时二项 se ≈ 13pp，在噪声内） |
| Δhp | **+4.50 ± 4.47** | >0（正 = 我们赢的血量） |
| 座位 | P0 2/4、P1 4/4 | 后手更强（同 §3.1） |
| 硬断言 | `verdict=engine` 8/8、`illegal=0`、`mismatch=0`、`decode_fail=error_hold=illegal_self=0` | **全过** |
| 成本 | 15.7 min / 8 局（2.0 min/局，瓶颈是 rv4 ~155 ms/决策）；每决策 p50 2.8 ms / p95 198 ms | |
| 行为 | HOLD **67.1%**、BUILD 13.8%、DOWNGRADE 14.5%、LIGHTNING 2.7%；可用集 p50 = 4 类（p10 2 / p90 9） | 与 in-process 训练分布同量级 |

⇒ **桥接头上的口径损失约 9pp（75.0% vs 84.4%），在 8 局的噪声内**；没有出现"协议层把策略搞坏"
的迹象（若 <60% 或 >95% 就该先查桥，这里都不是）。

---

## 4. 主测量：PPO vs 亚军（16 局 = seeds 7..14 × 2 座位，`TAG=M20_VS_RUNNERUP`）

### 4.1 总账

| 指标 | 值 |
|---|---|
| **战绩** | **0W-16L-0D = 0.0%**（Wilson 95% **[0.0%, 19.4%]**） |
| **Δhp（我 − 敌）** | **−26.38 ± 2.12**（se），全 16 局为负（最差 −35、最好 −11） |
| 座位 | **P0 0/8、P1 0/8**（两侧全败 ⇒ 不是座位问题） |
| 终局 | `verdict=engine` 16/16；7/16 局打到 **512 回合上限**（被 HP 级联判负），**10/16 被拆家**（我基地 hp=0） |
| 我方终局 hp | **中位 0**（16 局里 10 局 hp=0、4 局 hp=1、各 1 局 hp=5 / hp=9）；对手终局 hp 中位 **30.5**（11-35） |
| **非法** | 裁判侧 `illegal=0`、我们侧 `illegal_total=0`、`illegal_self=0`、`checked_ops` 累计 **3,833**（16 局，13 局有收尾 summary，另 3 局取最后的周期行） |
| **影子局面分叉** | `mismatch=0`（16/16 局） |
| 静默降级 | `decode_fail=0`、`error_hold=0`（16 局收尾 summary 全 0） |
| 成本 | **41 min / 16 局**（每局中位 14.0 min）；我们自己的决策合计 **126 s**（7.9 s/局，墙钟的 1.4%） |
| **每决策** | **p50 2.3 ms / p95 144.8 ms / max 265.5 ms**（远低于 10 s 规则线；p95 高是 s1hp 建塔/闪电的 107/67 ms 决定的） |
| 决策数 | 7,824 |

### 4.2 我方动作分布（7,824 决策）

| 类 | 次数 | 占比 | 对照：vs rv4（3,169 决策） |
|---|---|---|---|
| HOLD(23) | 6,516 | **83.3%** | 67.1% |
| BUILD(0) | 561 | **7.2%** | 13.8% |
| DOWNGRADE(16) | 532 | **6.8%** | 14.5% |
| LIGHTNING(17) | 200 | 2.6% | 2.7% |
| 升级类（1-15）合计 | 9 | **0.1%** | 1.6% |
| 超武 18-20 合计 | 2 | 0.0% | 0.3% |
| 基地升级（21/22） | 4 | 0.1% | 0.0% |
| **可用集大小** | p10/p50/p90 = 2/**4**/5（max 11）；**36.2%** 的决策只有 ≤2 个可选项 | p10/p50/p90 = 2/**4**/9；27.3% ≤2 |

**两条行为读数**：(a) 打亚军时 HOLD 顶到 83.3%（打 rv4 是 67.1%）——不是"学会了等"，而是
**打不动/没钱**；(b) 升级类只占 0.1%，与 M16/M17/M19 的"升级盲区 + 一阶段 gap"一致。

### 4.3 逐局（16 局全表）

| tok | 座位 | 终局 | 我 hp | 敌 hp | Δhp | 回合 | 墙钟 | 我方决策 | HOLD | 我/敌 终局金币 |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 | P0 | engine | 0 | 11 | −11 | 509 | 14.9m | 509 | 411 (80.7%) | 59 / 613 |
| 7r | P1 | engine | 1 | 31 | −30 | 512 | 13.6m | 512 | 429 (83.8%) | 79 / 858 |
| 8 | P0 | engine | 0 | 33 | −33 | 451 | 14.0m | 451 | 376 (83.4%) | 10 / 542 |
| 8r | P1 | engine | 1 | 34 | −33 | 512 | 14.8m | 512 | 438 (85.5%) | 43 / 510 |
| 9 | P0 | engine | 1 | 33 | −32 | 512 | 16.3m | 512 | 428 (83.6%) | 38 / 454 |
| 9r | P1 | engine | 0 | 29 | −29 | 485 | 14.8m | 485 | 423 (87.2%) | 87 / 88 |
| 10 | P0 | engine | 0 | 27 | −27 | 512 | 14.4m | 512 | 418 (81.6%) | 42 / 804 |
| 10r | P1 | engine | 1 | 19 | −18 | 512 | 14.1m | 512 | 415 (81.1%) | 13 / 250 |
| 11 | P0 | engine | 0 | 34 | −34 | 444 | 12.7m | 444 | 380 (85.6%) | 89 / 719 |
| 11r | P1 | engine | 9 | 20 | −11 | 512 | 14.8m | 512 | 404 (78.9%) | 98 / 172 |
| 12 | P0 | engine | 0 | 24 | −24 | 436 | 10.9m | 436 | 370 (84.9%) | 83 / 382 |
| 12r | P1 | engine | 0 | 30 | −30 | 495 | 10.3m | 495 | 418 (84.4%) | 35 / 427 |
| 13 | P0 | engine | 0 | 13 | −13 | 448 | 11.4m | 448 | 361 (80.6%) | 55 / 482 |
| 13r | P1 | engine | 0 | 35 | −35 | 501 | 13.8m | 501 | 440 (87.8%) | 76 / 448 |
| 14 | P0 | engine | 0 | 34 | −34 | 471 | 12.6m | 471 | 394 (81.1%) | 74 / 437 |
| 14r | P1 | engine | 5 | 33 | −28 | 512 | 12.9m | 512 | 411 (80.3%) | 20 / 568 |

> `RESULT` 原文见 `match_results/ladder_logs/M20_VS_RUNNERUP/*.log`；JSON 汇总见
> `match_results/m20_ppo_vs_external/M20_VS_RUNNERUP/summary.json`。

---

## 5. 与搜索家族的对比（**同一把尺子**：`_us_vs_external.sh` 同源 harness、同 seeds、同座位）

### 5.1 战表

| 臂（时间） | 配置 | n | W-L-D | 胜率 [Wilson95] | **Δhp** | P0 / P1 | 证据 |
|---|---|---|---|---|---|---|---|
| 搜索 `VS_RUNNERUP_cells4`（10-21） | K=24 / N=16 / H=64 / MC_H=256 | 32 | **1W-31L-0D** | 3.1% [0.6, 15.7] | **−27.00 ± 1.77** | 0/16 / 1/16 | `ladder_logs/VS_RUNNERUP_cells4/` |
| 搜索 `VS_RU_k48rand`（10-25，≈现役 BASE） | K=48 / ROLLOUTS=64 / f10 ckpt | 16 | **0W-16L-0D** | 0.0% [0.0, 19.4] | **−27.94 ± 1.85** | 0/8 / 0/8 | `ladder_logs/VS_RU_k48rand/` |
| 搜索 `US_VS_RU_ECON`（11-07，现役 BASE） | 现役 BASE（E1） | 16 | **4W-11L-0D**（+1 INVALID） | 26.7% [10.9, 52.0] | **−11.40 ± 4.87** | 1/8 / 3/7 | `ladder_logs/US_VS_RU_ECON/` |
| **PPO `M20_VS_RUNNERUP`（11-19，本文）** | `m5_long/iter0200` + `s1hp` + `sample` | 16 | **0W-16L-0D** | **0.0% [0.0, 19.4]** | **−26.38 ± 2.12** | 0/8 / 0/8 | `ladder_logs/M20_VS_RUNNERUP/` |

（搜索三批的 W-L/Δhp 是我用 `_m20_summarize.py` **逐局重算**的 `RESULT`，与
`docs/find_pin_search_config_20261119.md:213-221`、`docs/inject_vs_runnerup_20261028.md:111-112` 的记录一致。）

### 5.2 同 seed 同座位逐局配对（PPO 的 Δhp − 搜索的 Δhp，正 = PPO 输得少）

| 对比对象 | n | 均值 ± se | t | 读法 |
|---|---|---|---|---|
| vs `VS_RU_k48rand`（0W-16L） | 16 | **+1.56 ± 2.99** | **+0.52** | **无法区分**（1.56 HP ≈ 噪声；两批都是 0W） |
| vs `US_VS_RU_ECON`（4W-11L） | 16 | **−15.69 ± 5.11** | **−3.07** | **PPO 明显更差**（约 16 HP ≈ 半个基地血量） |

逐局差（PPO/搜索，k48rand）：`7 −11/−26  7r −30/−18  8 −33/−34  8r −33/−32  9 −32/−30  9r −29/−34
10 −27/−23  10r −18/−42  11 −34/−32  11r −11/−20  12 −24/−28  12r −30/−24  13 −13/−35  13r −35/−12
14 −34/−28  14r −28/−29`。

### 5.3 判读（按预注册的三条判据）

| 预注册判据 | 本次 | 命中 |
|---|---|---|
| PPO **≥7W** ⇒ PPO 已超过整个搜索家族（重大结论） | 0W | ✗ |
| PPO **~1W-15L 级** ⇒ 与搜索同级，都远不如亚军 | 0W-16L，但 Δhp 与搜索 0W 批**无差别** | **实质命中**（同级，"1W 级"这一档的边界太粗） |
| PPO **0W-16L** ⇒ 比搜索更差 | 0W-16L | 字面命中（但见下） |

**结论怎么写才诚实**：

* **"PPO 超过搜索家族"这个假设被否掉了**：0W，且 Δhp 与搜索的 0W 批一模一样。
* 字面上 0W-16L 落在"比搜索更差"那一格，但**逐局 Δhp 差只有 1.56 ± 2.99 HP（t=0.52）**
  ⇒ 正确的说法是"**与搜索家族的典型表现同级，落在弱端**"，而不是"PPO 明显不如搜索"。
* 真正**明显**的差距是相对 `US_VS_RU_ECON` 那批 4W-11L（Δhp 差 −15.7，t=−3.07）：
  **搜索家族最好的那批仍然明显强于 PPO**。那批比 `k48rand` 好在哪儿，目前**没有**解释
  （同名义 BASE、不同代码版本；16 局的 Δhp se ≈ 5 ⇒ 15.7 HP 的批间差**超出**噪声，
  但样本只有两批，**不能**归因到任何具体开关）。
* ⚠️ 因此本文**不能**支持"PPO 路线整体不如搜索路线"这种结论：两者的对手侧瓶颈相同，
  差距在一个"半个基地血量"的量级上，且搜索自身的批间方差就有这么大。

---

## 6. 亚军强在哪（**初步**，来自逐回合 trace）

`AZAI_PPO_TRACE=1` 每回合免费给了 `hp=[hp_p0,hp_p1]`、`coins=[c_p0,c_p1]`、`towers=<双方合计>`
（按我们自己座位换算）。16 局中位数（`_m20_traj.py`，`…/M20_VS_RUNNERUP/traj.json`）：

| 回合 | 我 hp | 敌 hp | 我 金币 | 敌 金币 | 全场塔数 |
|---|---|---|---|---|---|
| 0 | 50 | 50 | 50 | 50 | 0 |
| 50 | 48 | 47 | 85 | 64 | 2 |
| 100 | 43 | 40 | 62 | 166 | 2 |
| 150 | 38 | 34 | 81 | 179 | 1 |
| 200 | 32 | 33 | 86 | 114 | 2 |
| 250 | 27 | 32 | 48 | 160 | 2 |
| 300 | 22 | **32** | 72 | 236 | 2 |
| 350 | 17 | **32** | 80 | 317 | 2 |
| 400 | 10 | **32** | 70 | 403 | 2 |
| 450 | 4 | **32** | 72 | 400 | 2 |
| 500 | **1** | **30** | 65 | **454** | 2 |

对照（同一份策略打 `rv4_pkg`，8 局中位数）：

| 回合 | 我 hp | 敌 hp | 我 金币 | 敌 金币 | 全场塔数 |
|---|---|---|---|---|---|
| 200 | 34 | 28 | 78 | 48 | 1 |
| 300 | 22 | 15 | 130 | 30 | 1 |
| 400 | 12 | **3** | 112 | 28 | 2 |
| 450 | 10 | **0** | 121 | 40 | 2 |

**四条可检验的观察**（都还只是"trace 级"，没有做因果实验）：

1. **我们的输出在对手基地 ~32 HP 处饱和**：从第 ~300 回合起敌方基地 hp 稳在 32（中位）
   不再下降，而我们的基地**线性**掉到 1（约 −0.1 HP/回合）。同一份策略打 rv4 时敌方基地
   是**一路掉到 0** 的 ⇒ 不是"我们不会进攻"，是"**对它打不穿**"。
2. **经济被压死**：我们全场金币中位 48-86（花光），对手**攒到 454 还没花**（16 局终局金币：
   敌 88-858，中位 ~480；我 10-98，中位 ~57）。⇒ 对手的**收入端**远高于我们（高地/蚂蚁经济），
   它甚至不需要花掉金币就赢。
3. **地图上几乎没有塔**（全场合计中位 2 座，最大 5 座）：双方都不靠塔打，是**蚂蚁消耗战**。
   ⇒ 与 M19（一阶段 gap：不买塔/不认金币）方向一致，但**这里连 rv4 局也只有 1-2 座**，
   所以"M20 输了是因为不建塔"这个说法**证据不足**（对照局同样不建塔却赢）。
4. **HOLD 从 67.1% → 83.3%**：可用集大小两批一样（p50=4），所以不是"没得选"，
   而是**同样的动作空间里更常选空过** —— 与"钱少 + 打不动"一致。

⇒ 下一步该查的是 **对手的防守/回血上限**（为什么我们打不穿 32 HP）与**我们的收入端**
（为什么它多出 ~400 金币），而不是继续在动作空间/容量上折腾（M18 已证容量不是瓶颈）。
**可看 replay**：本批每局都有 `…/M20_VS_RUNNERUP/stderr/ai{0,1}_ppo_bridge_ai_seed*.stderr.log`
（逐回合 hp/金币/塔数 + 每决策一行 `cls/n_avail/ms/op`）与 `…/dec/dec_seed*_p*.jsonl`。

---

## 7. 局限（读这份读数时必须记住的）

1. **只有 16 局**：Wilson 95% [0.0%, 19.4%] ⇒ "0%" 与"15%"在这批样本里**不可区分**；
   与搜索的 0W 批也**只能**说到"Δhp 无法区分"（se ≈ 3 HP）。
2. **只有一个 ckpt**（`m5_long/iter0200`）。M18 的加宽臂（`m18_wide`）对 `m5_long` 的 H2H 是
   37.5%，没有更强 ⇒ 没测它；但"PPO 家族的其它臂打亚军会不会更好"仍然**未测**。
3. **只测了 `sample`**（现役口径）。`argmax` 走的是同一个开关（`AZAI_PPO_MODE=argmax` ⇒
   `AZAI_PPO_TEMP=0`），**只做过一次 24 回合冒烟**（vs rv4：HOLD 22/24；同条件 sample 是 21/24），
   证明**开关生效**，但 n 太小、**不能**据此说 argmax 更差（M10 在 in-process 里证过 sample≈argmax）。
4. **只测了 `s1hp` 位置层**（部署口径）。`catalog` 臂没测 —— 而 M20 里 p95 的 145 ms 全来自 s1hp，
   若将来要压成本，这条是可换的。
5. **只有亚军（`ai_cpp_lure_v4.exe`）**，没有冠军；且 `rv4_pkg` 是**另一个**（弱得多）的对手，
   两者的读数**不能互相替代**。
6. **墙钟读数被对手支配**（98%）：41 min/16 局**不能**当成"我们的推理成本"来引用；
   我们自己的成本是 7.9 s/局、p50 2.3 ms/决策。
7. **历史批次的 Δhp 对比**是同 seed 同座位、但**不同代码版本**（10 月 vs 11 月），
   不是配对估计量；搜索家族自身的批间差（−27.9 vs −11.4）就有 15 HP 量级。
8. **A=B 的 50% 不含信息量**（镜像对称保证），它只证明"两个座位都不脏"；座位偏置要用
   M10 那种"同一臂分别坐两边、看座位胜率"的读法。
9. §6 的轨迹观察全部是**描述性**的（16 局、单 ckpt、无干预实验）⇒ 只能当**假设**，
   不能当因果结论。

---

## 8. 复现

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ① A=B 对称性（4 局，~1 min）
bash code/run_logged.sh m20_ab_ppo_vs_ppo env TAG=M20_AB OPP=ppo SEEDS='7 7r 8 8r' JOBS=4 \
    bash code/test_match/_m20_ppo_vs_external.sh
# ② 对照标尺 vs rule_v4（8 局，~4 min）
bash code/run_logged.sh m20_calib_vs_rv4 env TAG=M20_VS_RV4 OPP=rule_v4 \
    SEEDS='7 7r 8 8r 9 9r 10 10r' JOBS=6 bash code/test_match/_m20_ppo_vs_external.sh
# ③ 主测量 vs 亚军（16 局，JOBS=6 实测 41 min）
bash code/run_logged.sh m20_main_vs_runnerup env TAG=M20_VS_RUNNERUP OPP=runnerup JOBS=6 \
    bash code/test_match/_m20_ppo_vs_external.sh
# ④ 轨迹诊断（只读）
$P code/test_match/_m20_traj.py \
    --stderr match_results/m20_ppo_vs_external/M20_VS_RUNNERUP/stderr \
    --json match_results/m20_ppo_vs_external/M20_VS_RUNNERUP/traj.json
```

**换臂**（只改 env，一行命令）：`AZAI_PPO_CKPT=…`、`AZAI_PPO_MODE=argmax`、
`AZAI_PPO_POS_SOURCE=catalog`、`AZAI_BRIDGE=code/test_match/az_bridge_ai.py`（把搜索家族放回同一个
harness 重测）、`OPP=champion`（换冠军，注意冠军是 O0 编译，单局 3 小时上限）。

## 9. 文件清单（本次新增）

| 文件 | 作用 |
|---|---|
| `code/test_match/ppo_bridge_ai.py` | PPO 的 SDK 协议桥（薄壳：env 契约 + 默认值 + 委派 `ppo_v3_ai`） |
| `code/test_match/ppo_v3_ai.py` | **改了 1 处**：`meta.stats_dim` 用 `policy_stats_dim`（修 arch=small 起不来） |
| `code/test_match/_m20_ppo_vs_external.sh` | `_us_vs_external.sh` 的副本（`--ai0` / OPP / PPO env / 墙钟修法），原脚本未动 |
| `code/test_match/_m20_summarize.py` | 只读读数器：RESULT + 墙钟 + 逐决策 JSONL ⇒ W-L-D/Δhp/Wilson/p50/p95/动作分布 |
| `code/test_match/_m20_traj.py` | 只读轨迹诊断：逐回合 hp/金币/塔数 + 桥接健康度（`decode_fail` 等） |
| `docs/plan_ppo_v3_m20_vs_runnerup_20261119.md` | 计划（预注册判据） |
| `docs/ppo_v3_m20_vs_runnerup_20261119.md` | 本文 |
