# 闪电落点「网络 argmax vs 规则（敌蚁最多格）」真对局 A/B

日期：2026-11-17
计划：`docs/plan_lightning_landing_net_vs_rule_20261117.md`
代码：`code/test_match/lb_lightning_{common,net,rule}.py` + `code/test_match/lb_lightning_landing_ab.py`
**一句话结论：规则（敌蚁最多格）明显比 incumbent 位置网选得好 —— 网络臂胜率 32.8%
(95%CI 27.4–38.8%)，Δhp(A−B) = −3.20 ± 0.76 HP（配对，n=128 seed）。**

---

## 1. 为什么做这个

`docs/e3_landing_probe_20261117.md` 的落点探针读：

| 臂 | 探针落点值（idle 口径，Δ vs HOLD） |
|---|---|
| 规则 `敌蚁最多格` | **+4.388 HP** |
| incumbent `posnet_A_k5_m32` | **+4.000 HP** |

那个口径**不可信**：idle 落点口径的动态范围只有 **±0.5 HP**（两臂差 0.388 HP，落在噪声里）。
本次不用代理指标，直接拿**真对局胜负**当裁判。

## 2. 口径（单变量是怎么保证的）

### 2.1 两个臂

| 臂 | 是什么 | 落点怎么选 |
|---|---|---|
| **A = net**（挑战臂） | `lb_lightning_net.py` | `posnet_A_k5_m32.pt` 的 `pos_state` 在 `action_map[17]` 上的 logit，在合法闪电格内取 argmax |
| **B = rule**（对照臂） | `lb_lightning_rule.py` | 半径 3 内**敌方蚂蚁数最多**的合法格 |

两臂**都不建塔、不放其它技能、不升级、不拆塔、不 import 搜索**：每回合只有
`放闪电 [21,x,y]` 或 `HOLD（空 bundle）` 两种输出。

### 2.2 唯一差异 = 选格

共享内核 `lb_lightning_common.py` 提供整条路，两臂**只实现 `choose_cell(state, player, cells)`**，
而且都**调同一个 `pick_best_cell(scores, cells)`**（按分数取最大、并列按 `(x,y)` 字典序）：

| 步骤 | 实现（两臂同一份代码） |
|---|---|
| 门控 | `class_legal_mask(state, player, "fireable")[17]`（≡ `cd_light==0 ∧ coins≥90`） |
| 合法格 | `make_position_masks(state, player, intent_decoding=True)[17]`（= 全部非 VOID 格） |
| 取格 | `pick_best_cell(scores, cells)` |
| 造 op | `make_lightning_op()` → `[21, x, y]` |
| 应用 | `apply_ops()`（先 `can_apply_operation` 复核） |
| 日志 | `decide()` 返回的 `info`（两臂同结构） |

两个 `scores()` 的差别就是「分数从哪来」：规则臂 `scores = enemy_ants_in_range(...)`，
网络臂 `scores = action_map[17]`。

### 2.3 `--selftest` 的断言（证明"只在格上不同"）

`python code/test_match/lb_lightning_landing_ab.py --selftest` 在**真对局的每个决策点**上：

1. 两个臂模块**都没有**覆盖共享内核的任何执行步骤（`decide / lightning_fireable / legal_cells /
   pick_best_cell / make_lightning_op / apply_ops / play_game`）——只实现 `choose_cell`；
2. 两臂 `choose_cell` 签名逐字相同、引用**同一个** `lb_lightning_common` 模块对象；
3. `class_legal_mask(...,'fireable')[17]` ≡ `cd_light==0 ∧ coins≥90`（逐点比对）；
4. 两臂"放/不放"**完全同步**（0 次不一致）；
5. 两臂选出的格都在**同一个**合法格集合里，op 都是 `21`，**只有 (x,y) 可能不同**；
6. 至少存在一个决策点两臂选出**不同**的格（否则这个 A/B 没有自变量）。

本次自检读数（seed 41001/41002，2 局共 1992 个决策点）：

```
decisions 1992 | gate_open 56 | both_fired 56
cells_diff 52 | cells_same 4
fire_mismatch 0 | gate_vs_cheap_mismatch 0 | op_type_mismatch 0
illegal_cell 0 | engine_reject 0
```

⇒ 两臂在 52/56 次放闪电时选了**不同**的格，而门控/合法性/op 类型**一次都没分叉**。

### 2.4 对局

`GameStateFacade.initial(seed)` + 两臂轮流决策 + `advance_round`，与
`code/test_match/match_via_sdk.py` 的裁判、`fast_arena.py` 的循环**同一个 pybind C++ 引擎**
（不跑搜索 ⇒ 单局 229 ms）。座位约定：**A = 挑战臂 = net**；`paired sides`
（每 seed 打 2 局：A 坐 0 / A 坐 1）。不占 GPU（`torch.set_num_threads(1)`、CPU 前向）。

> **为什么不用 `match_via_sdk.py` 当驱动**：它是「外部进程 + 文本协议」的裁判
> （`docs/protocol_ai_spec.md`），而本实验的两个臂每回合都要用
> `class_legal_mask` / `make_position_masks`，那需要**引擎的 state 对象**（协议里只有文本快照，
> 想重建就得以 seed 复现整局，多一层失配风险）。所以按计划里允许的第二条路走**进程内循环**
> —— 引擎、座位镜像、`advance_round` 语义都与那个裁判**同源**，只是省掉进程边界与序列化。

## 3. 读数（n = 256 局 = 128 seed × 2 座位，两次独立 seed 批次合并）

| 批次 | seed | 局数 | A(net) 胜率 | Wilson 95%CI | Δhp(A−B) 配对 |
|---|---|---|---|---|---|
| 1 | 41000–41063 | 128 | **28.9%** (37/128) | [21.8%, 37.3%] | −3.61 ± 1.13 |
| 2 | 51000–51063 | 128 | **36.7%** (47/128) | [28.9%, 45.3%] | −2.79 ± 1.01 |
| **合并** | — | **256** | **32.8%** (84/256) | **[27.4%, 38.8%]** | **−3.20 ± 0.76** |

（Δhp = `hp[A] − hp[B]`，以 **seed** 为配对单位：同一 seed 的两局先平均；
符号检验 +24 / −99 / =5，精确二项 **p < 1e-4**。B(rule) 胜 172，平 0 —— 引擎在回合上限
按血量判胜，所以没有平局。终局回合 457.2，双方基地血 0–7，是"拼消耗到底"的对局。）

### ① 胜负 / 血量

* **A(net) 胜率 32.8%，Wilson 95%CI [27.4%, 38.8%]** —— 整个区间的上界都远低于 50%；
* **Δhp(A−B) = −3.20 ± 0.76 HP**（配对 95%CI 不含 0），128 个 seed 里 99 个对 rule 有利；
* 两个独立 seed 批次**同向同量级**（28.9% / 36.7%，−3.61 / −2.79）⇒ 不是单批偶然。

### ② 机会均等（两臂是否拿到同样的闪电机会）

| 读数 | A = net | B = rule | 相对差 |
|---|---|---|---|
| 闪电次数/局 | 12.79 | 12.81 | **0.2%** |
| 门控打开（可放）次数/局 | 12.79 | 12.81 | 0.2% |
| **转换率（放/可放）** | **100%** | **100%** | — |
| 闪电击杀/局（下限口径） | 49.41 | 52.38 | −5.7% |
| 闪电击杀/局（上限口径） | 75.73 | 79.95 | −5.3% |
| 终局金币 | 363 | 412 | −49 |

**两臂闪电次数差 0.2%（要求 <10%）**，且"可放"次数 = "实际放"次数 = 100%
⇒ 没有任何"能放却没放"的分叉。**不需要解释差异**（差异本身不存在）。

> 击杀口径说明：引擎把"蚂蚁被闪电打死"和"蚂蚁到达敌方基地自爆"都表现为"蚂蚁消失"。
> 我们逐回合做归因：**下限** = 结算前 `hp ≤ 20` 且落在施放者风暴半径 3 内（**必然**被闪电打死，
> 主读数）；**上限** = 结算前在范围内、本回合后不在场（含同回合自爆）。两臂用**同一个**估计器。

### ②b 机制核对

| 读数 | A = net | B = rule |
|---|---|---|
| 每次闪电的击杀数 | 3.86 | **4.09** |
| 落点命中数/次（半径 3 内敌蚁，放闪电那一刻） | 2.34 | **3.15** |
| 落点到己方基地距离/次 | 9.5 | 8.4 |
| 落点到敌方基地距离/次 | **5.7** | 7.3 |

* **"击杀多的一方 = 赢的一方"占 92.6%** 的对局 ⇒ 胜负几乎完全由"闪电杀掉多少蚂蚁"决定，
  而这件事恰好由落点决定。A 击杀更多时 Δhp **+4.16**，B 击杀更多时 Δhp **−7.24**。
* 规则臂每次出手多杀 6%（4.09 vs 3.86），一局下来多杀 3.0 只（52.38 vs 49.41），
  终局多 49 金币（击杀给金币：6/10/14/18），⇒ 更多闪电资金 —— 因果链闭合。
* **落点分布（座位归一，top4）**：
  * A(net)：`(14,9)×208, (14,8)×173, (15,8)×152, (13,9)×149` —— 集中在**敌方基地旁 1–2 格**
    （敌方基地在归一坐标 (16,9)）；
  * B(rule)：`(13,8)×123, (6,8)×98, (12,8)×91, (14,8)×81` —— 分散在**中盘蚂蚁行进带**。
  也就是说 incumbent 位置网学到的落点偏好是"**堵对方家门口**"，而它并不如"打蚂蚁最密处"。

### ③ 座位拆分（**重要局限**）

| A 的座位 | n | A 胜率 | Wilson 95%CI | Δhp(A−B) |
|---|---|---|---|---|
| a_seat = 0 | 128 | **19.5%** | [13.6%, 27.2%] | −5.40 ± 1.06 |
| a_seat = 1 | 128 | **46.1%** | [37.7%, 54.7%] | −1.00 ± 1.06 |

两个座位上方向一致（都 < 50%），但**幅度差很多**：合并效应主要由 `a_seat=0` 贡献，
`a_seat=1` 单独看**跨 50%（判不出差异）**。地图两侧的高地/信息素地形不是镜像对称的，
incumbent 位置网的落点偏好在两个座位上收益不同 —— 这一条对"换位置网"这条轴是坏消息，
值得单独查（见 §5）。

## 4. 结论

**规则（敌蚁最多格）比 incumbent 位置网的 argmax 选得好，且差距是决定性的**：
net 胜率 **32.8% [27.4%, 38.8%]**（n=256），配对 Δhp **−3.20 ± 0.76 HP**，两个独立批次同向。

这正面回答了用户的疑问 —— 是的，在这条轴上**规则确实比网络选得好**；而且用真对局做裁判时，
差距（每局 3.2 HP / 胜率 17 个百分点）比 e3 探针那个 ±0.5 动态范围的读数**大一个数量级**。

有趣的一致性：探针里 rule 比 net 每次决策高 0.388 HP；真对局里 net 比 rule 每局低 3.20 HP、
一局约 12.8 次闪电 ⇒ **每次约 0.25 HP**。**方向与每次的量级都对得上**，
所以那个探针的**相对**读数（谁比谁好）其实没错，错的是**绝对值**（±0.5 HP 的动态范围不够）。

## 5. 局限（别把结论读过头）

1. **"只闪电不建塔"与真实对局不同。** 两臂全程 0 塔，基地靠自动产蚁推进；这是刻意做的
   单变量隔离（唯一差异 = 落点），但它**去掉了闪电与塔的协同/对抗**（闪电第 5/10/15 回合
   对范围内塔 3 点伤害、塔的击杀也与闪电抢击杀与金币）。真实对局里落点的价值可能不同，
   尤其"堵家门口"在对方有塔时可能更有价值（拆塔 + 干扰出蚁）。
2. **对局是"拼消耗到底"的形态**：终局回合 457（上限 512），双方基地血 0–7。
   胜负由"谁少被杀几只蚂蚁"决定（92.6% 一致率），这放大了"每次多杀 0.2 只"的效应，
   但也意味着结论对**蚂蚁行进/信息素细节**很敏感。
3. **座位依赖**：`a_seat=1` 单独看跨 50%（46.1%），合并效应主要来自 `a_seat=0`（19.5%）。
   所以更准确的说法是"**在这个地图上、这个座位分布下**，incumbent 位置网的落点明显不如
   敌蚁最多格"，而不是"任何情况下都差这么多"。
4. **只测了一个网络**：incumbent `posnet_A_k5_m32` 的 pos 头（部署实际用的那个）。
   `checkpoints/posnet_rng_smallgeo_20261117.pt`（E3 小位置网）没测 —— e3 探针里它更差
   （−1.275HP），大概率也不会更好，但没读。
5. **规则臂只测了"敌蚁最多格"这一个启发式**：它赢了不代表"规则整体比网络强"，
   只代表这个 5 行的启发式在这条轴上赢了。
6. **击杀数是估计**（下限/上限两个口径，见 §3②），不是引擎的直接读数。
7. 网络臂只取了 `action_map[17]` 的 **argmax**（部署搜索阶段 1 的做法），没有 softmax 采样 /
   没有 top-k 兜底（探针里 argmax 施加失败时会按排名往后试，本次 `engine_reject=0` 所以不影响）。

## 6. 复现

```powershell
$env:PYTHONIOENCODING="utf-8"
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"

# 两臂等价性/差异性证明
& $py -u code/test_match/lb_lightning_landing_ab.py --selftest

# 真对局 A/B（64 seed × 2 座位 = 128 局，约 15 s）
$env:START_SEED="41000"; $env:SEEDS="64"; $env:WORKERS="4"
"D:/Program Files/Git/bin/bash.exe" code/run_logged.sh lb_lightning_landing_ab `
    code/test_match/_lb_lightning_landing_ab.sh

# 合并汇总（可给多个 rows.jsonl 目录）
& $py -u code/test_match/lb_lightning_landing_ab.py --analyze `
    training_history/runs/lb_lightning_landing `
    training_history/runs/lb_lightning_landing_rep2 `
    --out training_history/runs/lb_lightning_landing_combined
```

产出：`training_history/runs/lb_lightning_landing{,_rep2}/{rows.jsonl,summary.json,report.txt}`
（+ `lb_lightning_landing_combined/report_combined.txt`）。
日志：`training_history/runs/20261117_155457_lb_lightning_landing_ab/`、
`.../20261117_155712_lb_lightning_landing_ab_rep2/`、`.../20261117_160024_..._analyze_combined2/`。

## 7. 下一步（如果要继续这条轴）

1. **别再训位置网了**（至少别再以"argmax 落点价值"为目标）：incumbent 位置网的 argmax
   已经输给 5 行规则 17 个百分点，e3 小网更差。位置轴三次（head/full/小网/探针/真对局）
   都没赢过便宜启发式。
2. 直接把 **`敌蚁最多格` 接进部署搜索**（阶段 1 的落地点用规则，`action_map[17]` 只当
   兜底 / top-k 候选），用 `ab_search_modes.py --paired-sides` 验；
   这是目前唯一"读过真对局且赢"的闪电落点方案。
3. 若要救网络：把"半径 3 内敌蚁数"作为**显式输入通道**喂给位置网（而不是让它从 19×19
   的蚂蚁图层里自己数），并且**只学残差**（规则格 vs 网络格的分差），否则它一直在学
   一个比规则更难的目标。
4. 座位差异（19.5% vs 46.1%）单独查一次：是不是位置网对**绝对坐标/我方视角**不敏感
   （网络输入的对称性/朝向编码）。
