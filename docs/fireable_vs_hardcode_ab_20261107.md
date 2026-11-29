# fireable 值网能不能替代硬编码 `AZAI_CAND_LIGHT_HOLD_ONLY=1` —— A/B 胜负实验

> 2026-11-07 ｜ 实验结果文档
> 前置：[fireable_retrain_20261107.md](fireable_retrain_20261107.md)（66 维重训，值网长出 90 台阶）、
> [fireable_features_20261107.md](fireable_features_20261107.md)（24 维特征实现）。
> 那个文档 §7 遗留 ①②正是本实验：**端到端 66 维部署** + **拆掉手写 HOLD_ONLY 后的胜率**。

## §0 三句话

1. **A 臂端到端冒烟：过，但不是一次就过。** 第一次真跑 `AZAI_FEAT_FIREABLE=1` 第 0 回合前双进程就退出，
   崩点不在 fireable、也不在值网，而在**旁挂的 Q 网**：它的冻结 encoder 永远是 42 维的
   `posnet_A_k5_m32.pt`，而 `model_kwargs_from_ckpt` 对没有 `stats_dim` 字段的老 ckpt 返回 `None`
   ⇒ `create_model` 退回 `stats_dim_from_env()` ⇒ 在 fireable=1 的进程里被建成 66 维 ⇒
   `load_state_dict` size mismatch。修完（`infer_stats_dim` + 只喂前 42 维，§1.2）64 回合冒烟全过；
   修好后日志里 A 臂是 `stats_dim=66 fireable=1`、B 臂是 `stats_dim=42 fireable=0`。
2. **A vs B 16 局：`3W-13L = 18.8%`**（Wilson 95% [6.6%, 43.0%]），**配对 Δhp = −13.1 HP**
   （t95 [−17.9, −8.3]；**8 个 seed 的配对 Δhp 全部为负**，最差 seed100 −21.5、最好 seed105 −1.5）。A 不是"略差"，是**打不过**。
3. **fireable 不能替代硬编码 `AZAI_CAND_LIGHT_HOLD_ONLY`** —— 至少在"只把叶子评估器换成 66 维值网"这个
   部署里不能。行为上最硬的一条：**A 在 `cd==0` 与 `cd>0` 的建塔率几乎相同（11.1% vs 11.7%，比值 0.95），
   而 B 是 0.0% vs 13.2%（比值 0）**。值网的**函数形状**是对的（`fireable[17]` 那一处 +1.09 HP 的 90 台阶，
   见前一文档 §3.3），但**搜索没有把这个台阶变成"cd==0 时别建塔"的决策条件**。

---

## §1 端到端冒烟（第一次 66 维部署）

### §1.1 第一次跑：立刻崩在 Q 网加载

命令（`--rounds=24` 截断，A 坐 P0 / B 坐 P1）：

```powershell
$P = "D:/anaconda3/envs/pytorch-gpu/python.exe"
& $P -u code/test_match/match_via_sdk.py --trace-ops `
    --ai0=code/test_match/az_bridge_ai.py --ai1=code/test_match/az_bridge_ai.py `
    --ai0-env=$A_ENV --ai1-env=$B_ENV --rounds=24 900
```

结果：`RESULT ... winner=INVALID verdict=aborted rounds=0 exc=EOFError`，`ai0`（A 臂）**第 0 回合前就退出**：

```
File "code/my_ai/az_intent/qnet_action.py", line 228, in load_qnet_scorer
    _, _, value_model = load_three_models(encoder_ckpt)
  ...
RuntimeError: Error(s) in loading state_dict for AntWarNetwork:
    size mismatch for stats_mlp.0.weight: copying a param with shape
    torch.Size([64, 42]) from checkpoint, the shape in current model is torch.Size([64, 66]).
```

**为什么这不像它看起来那样是 fireable 的锅**：A 臂同时开了两样东西 —— 66 维值网（`AZAI_CKPT` 换成
fireable ckpt）和 Q 网（`AZAI_QNET_S2_MIX=0.3` 需要 `AZAI_QNET_CKPT`）。Q 网的 encoder 是
**训练时冻结的那个 42 维值网**（`qnet_terminal.pt` 里 `encoder_ckpt=checkpoints/posnet_A_k5_m32.pt`），
而 `network.model_kwargs_from_ckpt` 对**没有 `stats_dim` 字段的老 ckpt** 返回 `None`
⇒ `create_model` 退回 `stats_dim_from_env()`，即"按当前进程的 `AZAI_FEAT_FIREABLE` 定宽度"。
主网换 66 维 ckpt 时这是对的（ckpt 自带 `stats_dim=66`），但**旁挂的第二个网**就被连带拉成 66 维了。

> 这是"部署期配置耦合"类 bug：两个网本来各吃各的输入宽度，却共用了**同一份环境变量**当默认值。
> 只看主网是看不出来的 —— 主网自己带 `stats_dim`，永远不会错。

### §1.2 修法（`qnet_action.py` + `az_selfplay.py`，默认行为零变化）

1. `az_selfplay.infer_stats_dim(ckpt)`：读 `ckpt["stats_dim"]`，没有就从 `stats_mlp.0.weight` 的
   第二维反推 ⇒ 拿到"这个 ckpt **实际存的**宽度"。
2. `load_three_models(ckpt, stats_dim=None)`：新增可选覆盖参数（默认 `None` ⇒ 与改动前逐位相同）。
3. `load_qnet_scorer`：用 `infer_stats_dim(encoder_ckpt)` 建 encoder，**不看进程的 `AZAI_FEAT_FIREABLE`**。
4. `QNetScorer.score_actions`：只喂 `obs["stats"][:STATS_DIM]`。fireable 24 维是 **append 在 42 维之后**的
   ⇒ 前 42 维与训练时**逐位相同**，所以 Q 网的输入语义一字未变（宽度相等时这行是恒等切片）。

**独立验证（不是推理，是实测；脚本 `code/test_match/verify_qnet_fireable_slice.py`）**：同一局面下开/关 `AZAI_FEAT_FIREABLE`，Q 网给出的 `Q(s,a)` **逐位相同**：

```
AZAI_FEAT_FIREABLE=0: encode stats dim=42, qnet stats_dim=42, Q[0..3]=[-0.07997273 -0.02581106 -0.02879349 -0.04691681]
AZAI_FEAT_FIREABLE=1: encode stats dim=66, qnet stats_dim=42, Q[0..3]=[-0.07997273 -0.02581106 -0.02879349 -0.04691681]
max |Q_on - Q_off| = 0.0
```

**这带来一个必须写明的实验性质**：A 臂里 **只有值网看到 fireable**，Q 网仍是 42 维原样。
所以 A vs B 的差异**只落在"叶子评估器"这一处**（B 的叶子评估器是 42 维现役网）。
这不是妥协 —— 它正好是 [fireable_retrain_20261107.md §4](fireable_retrain_20261107.md) 的结论
（"Q 网值得换"没有证据，先不动 `qnet_terminal.pt`）的延续。

### §1.3 修完再冒烟：64 回合全过

```
RESULT seed=900 p0=az_bridge_ai p1=az_bridge_ai winner=az_bridge_ai winner_side=p1
       verdict=hp_tiebreak engine_winner=None rounds=64 terminal=False
       base_hp=42,48 coins=26,22 illegal=0
illegal-summary ... illegal_total=0 checked_ops=45 ... mismatch=0
```

| 检查项 | A 臂（fireable 66 维） | B 臂（硬编码 42 维） | 判定 |
|---|---|---|---|
| 进程起得来、`engine built` | `ckpt=.../posnet_A_k5_m32_fireable_m1.pt` | `ckpt=.../posnet_A_k5_m32.pt` | ✅ |
| `AZAI_FEAT_FIREABLE=1` 生效 | **`stats_dim=66 fireable=1`**（§1.5 修好日志后实测） | `stats_dim=42 fireable=0` | ✅ |
| stderr 有 traceback | **0 条** | 0 条 | ✅ |
| 非法 op（引擎严格模式） | `illegal_total=0`（45 个 op 全过 dry 校验） | `illegal_total=0` | ✅ |
| 逐回合自检 `mismatch` | 0 | 0 | ✅ |
| 对局能推进 | 64 回合（`--rounds` 截断），闪电/拆塔/建塔都出现过 | 同 | ✅ |

**"`AZAI_FEAT_FIREABLE=1` 真生效"的两条独立证据**：
① 66 维 ckpt 自带 `stats_dim=66` ⇒ 主网一定建成 66 维；若编码器只吐 42 维，第一次 forward 就是
shape 不匹配的 `RuntimeError`。它跑完了 64 回合 ⇒ 编码器确实在吐 66 维。
② 修好日志后（§1.5），A 臂自己打印 `stats_dim=66 fireable=1`（seeds 105_p1 / 106_p0 / 106_p1 / 107_p0 / 107_p1 实测）。
（旁证：`code/test_match/smoke_fireable_features.py` 全过 —— `stats_mlp.in_features=66`、
`fireable` 列梯度有限，且关开关时 42 维输出与 SDK 原版逐位相同。）

### §1.4 冒烟暴露的第二个现象（不是 bug，但决定了后面怎么看行为）

冒烟里 A 臂在 `round=30` 附近出现过 `[salvage] ... lightning=0(mode2)`：`AZAI_FORCE_SALVAGE_LIGHT=2`
是**强制**拆塔凑 90 的规则（两臂都有），它在**闪电冷却没好时也会拆**，拆完这 90 币花不出去。
这正是 [fireable_retrain_20261107.md §3.3](fireable_retrain_20261107.md) 里"cd==0 才是花钱时机"
那条要解决的问题，也说明本实验的行为分析必须**按 cd 切片**看（§2.4）——只看"拆塔次数"会把
"该拆的"和"白拆的"混在一起。

### §1.5 事后修的日志（不影响本批数据）

`engine built` 里那个 `stats_dim=` 第一版写成 `getattr(model, 'STATS_DIM', 42)`，而 3 网 ckpt 时
`build_engine` 返回的 `model` 是 `ThreeNetPolicy` 门面（**没有** `STATS_DIM`）⇒ 该字段**永远打印 42**
（哪怕真宽度是 66）。已改成从 `my_ai.network.stats_dim_from_env()` 取（= 编码器实际吐出的宽度）。

这是一行日志改动、零行为影响：本批前 11 局打印的是错的 42，从 seed 105_p1 起打印正确的 66。
**本批数据没有因此受影响**（宽度对不对由 `load_state_dict` 决定，不由日志决定）。

---

## §2 A vs B 16 局头对头

### §2.1 配置（两臂只差"经济平衡怎么来的"）

| | A（fireable，**不硬编码**） | B（硬编码上界） |
|---|---|---|
| `AZAI_CAND_MODE` | `unified_single` | `unified_single` |
| `AZAI_FORCE_SALVAGE_LIGHT` | `2` | `2` |
| `AZAI_CAND_LIGHT_HOLD_ONLY` | **不设** | `1` |
| `AZAI_FEAT_FIREABLE` | `1` | 不设 |
| `AZAI_CKPT` | `posnet_A_k5_m32_fireable_m1.pt`（66 维） | `posnet_A_k5_m32.pt`（42 维） |
| `AZAI_QNET_CKPT` / `AZAI_QNET_S2_MIX` | `qnet_terminal.pt` / `0.3` | 同 |

其余全部 = 部署 BASE，逐字取自 `code/test_match/_us_vs_external.sh:68`（与历史 93.8% / 打 pin 75% 那批同源）。
`AZAI_CAND_VERBOSE=1` 两臂都开（只加日志、不改决策）。

### §2.2 跑批与一次自己造成的翻车（必须记）

```powershell
# 本机 bash 是 WSL 桩，ab_search_modes.py 直接调 python
& ./code/test_match/_fireable_vs_hardcode_ab.ps1 -Jobs 6     # A vs B
& ./code/test_match/_fireable_vs_hardcode_ab.ps1 -Opponent pin -Jobs 6   # A vs pin（本轮没跑，见 §3.4）
```

**翻车过程**（为什么本批有 11 局是重跑的）：

1. 16:18 起 A vs B（8 jobs）。为了省墙上时间，我写了个"等 A/B 跑完就自动接 A vs pin"的链式脚本。
2. 它的结束判据写成了"out-dir 的 `_console.log` 里出现 `rc=`" —— 而 `ab_search_modes` **每局打完都会打一行
   `[seed N] ... rc=0`**，于是第一局（17:19，seed100_p0）一结束它就误判"整批完成"，**在 A/B 还在跑 7 局的时候
   又起了 8 局 A vs pin**（总 16 局 / 32 个 AI 进程）。
3. 18:20:06，**两批共 16 个 driver 进程在同一秒全部被杀**（子 AI 随后 `OSError: [Errno 22] Invalid argument`
   死在 stdout flush 上）。Windows 应用/系统事件日志里没有崩溃记录，磁盘（209 GB 空闲）与内存都够，
   所以这是一次**外部强杀**（最可能是工具层清理某个后台 job 的进程树时连带命中），不是对局代码的问题。
   证据：被杀前那些局的 `dec_max` 从 18 s 涨到 36 s（两批抢 CPU），但 `mismatch=0 illegal=0`。
4. 后果：A/B 里 11 局 `verdict=no_result`（其中 5 局已打完且有效，未受影响）；A vs pin 那批 8 局全废，
   已整体挪到 `match_results/_void_pin_batch_concurrent_20261107/`（**作废，不进任何统计**）。
5. 19:03 用 `--resume` 重起（5 局有效被采纳、11 局重跑），**并改成同时只跑一批**。
   ⇒ 本批最终仍是 **16 局配对**、**16/16 有效**，但其中 11 局是第二轮跑的。

> 教训（写下来免得再犯）：① 链式判据不能用"每局都会打的字串"，要用"所有局都完成"这种全局量；
> ② 一台 16 核机器上**不要**同时跑两个 8 局批次（16 局 = 32 个 AI 进程）；
> ③ `ab_search_modes --resume` 的"日志是唯一权威"设计在这里救了一次 —— 5 局有效结果一局没丢。

### §2.3 结果：A 3W-13L（18.8%），配对 Δhp −13.1 HP

```
=== flat vs mcts：16 局  flat 胜率 18.8%  (3W/0D/13L)  ±25.0%(2SE)  wall=251.3 min  无效局=0 ===
    A 在 P0: 2W-6L = 25.0% (n=8)
    A 在 P1: 1W-7L = 12.5% (n=8)
=== 最终有效率 16/16 (100.0%) ===
```

| 读数 | 值 |
|---|---|
| **胜率** | **3W-13L = 18.8%**，Wilson 95% = [6.6%, 43.0%] |
| **配对 Δhp**（A−B，按 seed 先平均两座位，n=8） | **−13.06 HP**，se 2.08，t95 = **[−17.87, −8.25]** |
| A 坐 P0 | 2W-6L，Δhp −15.1 |
| A 坐 P1 | 1W-7L，Δhp −11.0 |
| 重放自校验 | 16 局 **divergence=0 / bad_lines=0**（§2.4 的行为读数因此可信） |

逐局（A 座位 = 日志后缀 `_p<k>`）：

| token | A 座位 | 胜者 | 回合 | A_hp | B_hp | Δhp |
|---|---|---|---|---|---|---|
| seed100_p0 | P0 | B | 278 | 0 | 37 | −37 |
| seed100_p1 | P1 | B | 490 | 0 | 6 | −6 |
| seed101_p0 | P0 | B | 438 | 0 | 16 | −16 |
| seed101_p1 | P1 | B | 512 | 1 | 14 | −13 |
| seed102_p0 | P0 | B | 420 | 0 | 21 | −21 |
| seed102_p1 | P1 | **A** | 512 | 4 | 3 | **+1** |
| seed103_p0 | P0 | B | 384 | 0 | 21 | −21 |
| seed103_p1 | P1 | B | 432 | 0 | 13 | −13 |
| seed104_p0 | P0 | **A** | 512 | 8 | 7 | **+1** |
| seed104_p1 | P1 | B | 387 | 0 | 33 | −33 |
| seed105_p0 | P0 | **A** | 483 | 11 | 0 | **+11** |
| seed105_p1 | P1 | B | 452 | 0 | 14 | −14 |
| seed106_p0 | P0 | B | 414 | 0 | 15 | −15 |
| seed106_p1 | P1 | B | 414 | 0 | 9 | −9 |
| seed107_p0 | P0 | B | 405 | 0 | 23 | −23 |
| seed107_p1 | P1 | B | 512 | 1 | 2 | −1 |

按 seed 配对的 8 个 Δhp：`−21.5, −14.5, −10.0, −17.0, −16.0, −1.5, −12.0, −12.0`
—— **8 个 seed 全部为负**（配对抵消了先手偏差，所以这不是座位效应）。座位层面：
**5 个 seed 两个座位都输**（100/101/103/106/107），3 个 1胜1负（102/104/105）。
13 场败局里 **11 场是 A 的基地被打到 0**（`A_hp=0`），另外 2 场是回合上限比血（101_p1 1-14、107_p1 1-2）。
A 赢的 3 场全是"把 B 的基地打到 0 或回合上限险胜"（+11 / +1 / +1），没有一场是优势局。

### §2.4 行为：fireable 没把"现在能放闪电"变成"别建塔"

重放 16 局，逐决策对齐 `cd` / `coins` / **当时能不能建（合法性）** / **实际发了什么 op**
（脚本 `code/test_match/analyze_fireable_vs_hardcode_ab.py`，两臂各 7045 个决策）。

**总表（每 100 个决策的 op 次数）：**

| | A（fireable，无 HOLD_ONLY） | B（HOLD_ONLY=1） |
|---|---|---|
| HOLD 率 | 69.9% | 74.1% |
| 建塔 11 | **16.8** | 13.5 |
| 升级 12 | 3.3 | 2.8 |
| 拆塔/降级 13 | **18.1** | 14.6 |
| 闪电 21 | **1.9** | 2.4 |
| 金币中位 / 金币≥90 决策占比 | 32 / 6.0% | 33 / 3.9% |

**关键切片（`cd==0` = 闪电已就绪，这一位就是 `fireable[17]` 的环境条件）：**

| 读数 | A（fireable） | B（HOLD_ONLY） |
|---|---|---|
| `cd==0` 决策占比 | 37.1%（2612 个） | 22.0%（1550 个） |
| **`cd==0` 时建塔率** | **11.1%** | **0.0%** |
| `cd>0` 时建塔率 | 11.7% | 13.2% |
| **建塔率的 cd 条件比（cd0 ÷ cd>0）** | **0.95×（没有条件性）** | **0.00×（完美条件性）** |
| `cd==0` 时"其实能建" | 44.4% | 77.5% |
| `cd==0` 且能建 ⇒ 真没建 | 75.0%（n=1159） | 100%（n=1202） |
| `cd==0` 时 HOLD 率 | 63.7% | 80.7% |
| `cd==0` 时放闪电率 | 5.1% | 10.8% |
| `cd==0 ∧ coins≥90`（= fireable[17] 点亮）| 223 个（3.2% 全部） | 167 个（2.4% 全部） |
| 其中**立刻放闪电** | **59.2%** | **100%** |
| 其中**反而建塔** | **27.8%** | 0.0% |

三句话读完这张表：

1. **A 的建塔率完全不看 cd**（11.1% vs 11.7%，比值 0.95）。B 是 0.0% vs 13.2%（比值 0）。
   这就是"fireable 没替代 HOLD_ONLY"最直接的证据 —— fireable 想替代的**正是**这个条件性。
2. **A 把"现在能放闪电"的机会只兑现 59%**（223 次里 132 次放闪电，另有 62 次**拿去建塔**）；
   B 是 100%（167/167）。
3. **A 比 B 更"忙"**：建塔 +16.8 vs +13.5、拆塔 +18.1 vs +14.6，但闪电 −1.9 vs −2.4。
   配合 `AZAI_FORCE_SALVAGE_LIGHT=2` 读：A 经常**拆塔凑够 90 → 不放电 → 又建回去**，
   钱在塔里来回搬（churn），而不是落到闪电上。B 拆完必放（167/167），所以它的
   `cd==0` 决策占比被压到 22%（cd 一好就用掉了），A 停在 37%。

**这一段的结论**：值网的**函数形状**是对的（前一份文档 §3.3：`cd==0 ∧ coins≥90` 处 +1.09 HP 的台阶、
98% 的 cd==0 局面过 1.5× 判据），但**搜索在决策点上没有按这个形状走**。
"形状对了"离"行为对了"还差一整步 —— 这正是 [fireable_retrain_20261107.md §5.2](fireable_retrain_20261107.md)
当时明确列为"没有证明"的第 3 条，现在被证否。

### §2.5 为什么形状对了行为没对（三条候选解释，只有第 1 条有本批证据）

1. **台阶的符号在"花掉 90"这个方向上可能是反的（有证据，最可疑）**。值网给"**现在能放闪电**"这一位
   +1.09 HP。可是决策"放不放"恰恰会让这一位**从 1 变 0**（coins 掉到 90 以下）。
   而搜索的叶子 = **打完这一手 + 16 个安静回合后的局面**（`AZAI_MC_HORIZON=16` / `AZAI_FLAT_ROLLOUTS=64`
   的模式里我方 idle、对手随机）。闪电的战果（清掉敌蚁）在这个 horizon 里未必体现得出来，但"能放闪电"
   这个 +1.09 的台阶**一定**已经消失。**⇒ 一个奖励"攒着钱"的价值函数，在"该花掉"的决策点上会倾向于不花。**
   本批行为完全符合这个预测：A 的 `cd==0 ∧ coins≥90` 只有 59% 兑现，其余 28% 拿去建塔（保住 >90 的币，
   甚至更多币）；而 A 的金币中位（32）并不比 B（33）高 —— 它不是在攒钱，是在**来回搬钱**。
   ⚠️ 这只解释了一个方向，还没有做反事实实验（见 §3.5 第 1 条）。
2. **搜索的"相对比较"吃掉了绝对电平**：候选之间比的是相对分，+1.09 HP 的**电平**在比较里会被同样
   享受这份台阶的候选抵消；只有"这一手让 `fireable[17]` 翻面"的**差分**才起作用，而那个差分是**负**的。
3. **训练标签的分布**（3.22% 的点是 `cd==0 ∧ coins≥90`，见前文档 §1.3）让这一位的权重虽大（2.30）
   却缺少"该花"的对照：终局价值里"攒到 90 但没放出去"的局面应该更差，但回合结束时钱还留着，
   终局 HP 未必差 —— 也就是说**标签本身可能没有教会它"钱花出去才值钱"**。这条是猜测，本批没有证据。

---

## §3 结论

### §3.1 一句话

**不能替代。** 拆掉 `AZAI_CAND_LIGHT_HOLD_ONLY=1`、只把叶子评估器换成 66 维 fireable 值网，
16 局配对 **3W-13L（18.8%）**、**配对 Δhp −13.1 HP**，而且是**行为层面**就没学到那个条件性
（`cd==0` 建塔率 11.1% vs `cd>0` 11.7%），不是"学了但没赢"。

### §3.2 硬编码 HOLD_ONLY 到底贡献了什么（本批把它量化了）

同一个 42 维值网、同一个 `unified_single + FORCE_SALVAGE_LIGHT=2 + QNET_S2_MIX=0.3`，
只差一个 `AZAI_CAND_LIGHT_HOLD_ONLY=1`：

| | 有 HOLD_ONLY（B） | 无（A） |
|---|---|---|
| `cd==0` 建塔率 | **0.0%**（1202 次机会一次没建） | 11.1%（1159 次机会建了 129 次） |
| `cd==0 ∧ 能放闪电` 的兑现率 | **100%** | 59.2% |
| 对局结果 | 赢 13/16 | 赢 3/16 |

也就是说：**这个开关的全部价值，就是把"cd==0 时不许建塔"这一条硬约束执行到位**。
值网自己有 +1.09 HP 的台阶，却执行不到位（28% 的机会反而去建塔）。

### §3.3 对"fireable 值不值得"这个问题的修正

[fireable_retrain_20261107.md §5.4](fireable_retrain_20261107.md) 当时写的是"这条路是通的，但省不掉
胜负验证那一步"。**现在这一步跑完了，答案是：不通（至少这个版本不通）**。要修正的是：

- ✅ **表征有效**：24 维 fireable 让值网自己长出了 90 台阶（形状层面，可复现、可测）。
- ❌ **决策无效**：台阶在**正确的方向**（"能放"比"不能放"值钱）但**在错误的决策上**
  （"要花掉它"会让这个台阶消失）。值网改进的是"这个局面值多少 HP"，搜索需要的是
  "这一手之后值多少 HP"，而后者在这一位上被前者**反向**牵引。
- ⇒ **"特征脚手架 + AI 学权重"这条路要成立，光改叶子评估器的输入不够**；
  还得让"花掉 90"这件事在叶子评估里被正确记账（例如把闪电的实际战果算进叶子、
  或者给 `fireable` 位做"反事实"式的使用而不是当电平）。

### §3.4 没做的那一组：A vs pin（说明理由，不留悬念）

任务书里"若条件允许"的那组（A vs pin、B vs pin）**本轮只做了 B vs pin**：

- **B vs pin = 75.0%（12W-4L）**，配对 Δhp **+9.4 HP** [4.7, 14.1] —— 数据来自
  `match_results/force_salvage_lhsq_vs_pin_ab`（2026-11-07 09:07–11:46，同一批 seeds 100-107 配对）。
  A 臂配置与它**逐字相同**（只有 `AZAI_QNET_CKPT` 写成 `checkpoints/qnet_terminal.pt`，
  与 `training_history/qnet_action/qnet_terminal.pt` **SHA256 完全相同**），所以这个读数可以当 B 的标尺。
  这批的 trace 也用本轮的脚本重新校验过：16 局 **divergence=0**，winrate/Δhp 与历史汇总**逐字复现**。
- **A vs pin 没跑**：① §2.2 那次强杀把它的第一轮 8 局全废了；② 单批 16 局在这台机器上要 ~6 h
  （本批 251 min 只是"墙上时间"，含 11 局重跑），当晚再起一批不划算；③ **A vs B 的直对比已经回答了
  本实验的问题** —— A 输给 B 13 局，而 B 只以 75% 的强度赢 pin，A 对 pin 的天花板明显在 50% 以下。
  ⇒ 这条列进 §3.5 待办，判据不变（A vs pin 若显著 <75%，就是"A 连绝对水平也掉了"的补充证据）。

### §3.5 下一步（按性价比排）

1. **反事实验证 §2.5 第 1 条**（最便宜、最可能翻盘的一条）：在探针里对"放闪电"这一手做
   **叶子差分**——同一局面分别取 `V(放闪电后 16 回合)` 与 `V(建塔后 16 回合)`，看 fireable 台阶
   是不是把前者压低。若成立，修法是**在叶子里把闪电的战果记账**（例如叶子用"敌蚁 HP 和"做修正项），
   或者把 `fireable` 从"电平位"改成"差分位"（喂 `Δcoins` 之类），而不是继续调训练。
2. **A vs pin（§3.4）**：单批、`-Jobs 6`、不要再叠批。
3. **别再用"给值网喂阈值位"这条路去替代决策约束**：本实验说明"值网知道时机"和"搜索选择时机"
   是两件事。要拆硬编码，更可能有效的是**在搜索里做软门控**（把 `fireable[17]` 作为一个**惩罚项/先验**
   作用于候选的 build 分支，权重可学），而不是只在叶子上加特征。
4. **保留 HOLD_ONLY 作为现役上界**：它是目前"cd==0 不建塔"最可靠的实现，且成本为零。

---

## §4 复现

```powershell
$P = "D:/anaconda3/envs/pytorch-gpu/python.exe"

# ① 冒烟（先验一次端到端，别直接上 16 局）
& $P -u code/test_match/match_via_sdk.py --trace-ops `
    --ai0=code/test_match/az_bridge_ai.py --ai1=code/test_match/az_bridge_ai.py `
    --ai0-env=$A_ENV --ai1-env=$B_ENV --rounds=64 900

# ② 16 局配对 A/B（本机 bash 是 WSL 桩，脚本是 .ps1）
& ./code/test_match/_fireable_vs_hardcode_ab.ps1 -Jobs 6

# ③ 配对分析（胜负 + Δhp + cpp 引擎确定性重放取逐决策 cd/coins/合法性）
& $P -u code/test_match/analyze_fireable_vs_hardcode_ab.py `
    --out-dir match_results/fireable_vs_hardcode_ab_20261107 --stderr-tag fvh --seeds 100-107 `
    --label-a "A(fireable 66维, 无 HOLD_ONLY)" --label-b "B(硬编码 HOLD_ONLY=1)" `
    --json match_results/fireable_vs_hardcode_ab_20261107/summary.json
# 只看后期（round>=100）的版本加 --min-round 100
```

产物：

| 路径 | 内容 |
|---|---|
| `match_results/fireable_vs_hardcode_ab_20261107/seed*_p*.log` | 16 局驱动日志（逐 op trace） |
| `.../\_console2.log`、`.../\_run.log` | 批跑输出（含 `--resume` 采纳 5 局 + 重跑 11 局） |
| `.../\_analysis.txt`、`.../summary.json` | §2.3/§2.4 的全部数字 |
| `match_results/ai?_az_bridge_ai_seed*_fvh_p*.stderr.log` | 两臂各自的 `engine built` / `[salvage]` / `[act]` |
| `training_history/progress/fireable_vs_hardcode_ab_20261107_*/` | 逐回合 trace（重放用；**两个** stamp 目录都要看） |
| `match_results/_void_pin_batch_concurrent_20261107/` | §2.2 作废的那批（留证据，不进统计） |

> 注：本机 `bash` 是 WSL 桩，`code/run_logged.sh` 跑不起来，所以本实验没有自动进
> `docs/experiment_log.md` 的 `run_logged` 流程，是手动补的条目。
