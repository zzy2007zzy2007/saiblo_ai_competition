# 计划：M24 塔"存活期掉血 vs 轮换成本"探针（2026-11-19）

> 前置（已确认，**不在本任务里重推**）：
> * 建塔价 = `15 / 30 / 45 / 90 / 135 / 270 / 405 …`（每两座 ×3，奇数再 ×2；`coin.cpp::tower_build_cost_for_count`）；
> * 拆 Basic 塔返还 = `floor(9 · price(拆后塔数) · hp / (10 · max_hp))`（`coin.cpp::income_tower_destroy`，level 1/2 分别按 60/200）；
> * 实测满血建→立刻拆 净亏 **13.3%**（15→13）；**同一塔数下拆建没有额外掉档损失**；
> * **被啃死 = 0 次**（M17b 16 局）⇒ `DOWNGRADE` 全是我们自己拆的；
> * M17b 的 DRIFT 15.8% **不可信**（按定义应为收益）⇒ 待重推，不引用；
> * 地图 **x = 深度轴**（P0 基地 x=2、可建 x∈[4,8]；P1 基地 x=16、可建 x∈[9,14]），**y = 横向 1..17**。

## 1. 要回答的四个问题

1. **掉血速度**：每回合掉多少 `hp/max_hp`？p50/p90？多少比例的塔在存活期掉到 **< 87%**（= 轮换盈亏平衡点）？
2. **深度 vs 掉血**：深度 6-7（最靠前）的塔掉得更快吗？（唯一未验证的位置效应）
3. **我们什么时候拆**：卖出时的残值率分布（1.0 / 0.9-1 / 0.5-0.9 / <0.5）。
4. **套利空间**：逐塔算"立刻拆重放"vs"继续留着 N 回合"，报"早拆划算的塔占比"与"平均每次轮换净收益（金币/局）"。

## 2. 需要什么读数（现有 `diag` 缺的）

现有 `AZAI_PPO_OVERLAY=diag` 只记**聚合**：`tower_life{mean,median,pct_lt20,n_alive_end}` + `econ`。
**没有任何 HP 轨迹** ⇒ 必须先加**逐塔**记录，否则本任务无法测量。

新增（`ppo_bridge_ai.py::_SniperOverlay`，**只在装了 overlay 时跑，`off` 逐位不变**）：

| 字段 | 含义 |
|---|---|
| `tid` / `x` / `y` / `depth` | 塔 id、坐标、**深度 = x−2 (P0) / 16−x (P1)**（修正后的口径） |
| `lat` | 横向 y（1..17） |
| `build_round` / `build_round_src` | 建造回合（用 BUILD op 的坐标反查 ⇒ 精确；查不到就退"首次观测回合"，标 `first_seen`） |
| `btrace` | `[[round, hp, max_hp], ...]` 每次观测一条（每决策一次 ⇒ 每回合一条） |
| `btype` / `etype` / `level` | 首次/末次观测的 `tower_type`（升级不换 id，看得到升级链） |
| `end` | `self_downgrade`（我们拆的）/ `killed`（敌方打死）/ `alive_end`（活到终局） |
| `end_round` / `life` | 结束回合与存活回合数 |
| `near_sum` / `near_max` | **周围敌方蚂蚁密度**代理：每个观测点统计 `hex_distance ≤ 2` 的敌蚁数，累加/取最大 |
| `sale` | 若我们拆的：`{round, hp, mx, level, count, price, refund}`（**引擎精确公式**，`count` = 移除前塔数） |

> "被攻击次数"拿不到（引擎不暴露），用 `hp` 逐回合差 + `near_sum` 当代理，**在报告里明确标注是代理**。

## 3. 顺手要处理的遗留（上一 agent 崩在中间）

1. `_m20_ppo_vs_external.sh`：**保留 overlay 白名单**（否则 overlay 静默跑成基线）；**去掉 BOM**（`EF BB BF` 顶在 shebang 前）。
2. `ppo_bridge_ai.py`：**恢复 `self._born`** ——工作区里它的初始化被删了，但 `:357/366/536` 还在用，
   真跑起来会 `AttributeError`（sniper/diag 一装就崩）。这条是**必须修**的。
3. `midfield` 的坐标轴：`build_dist_map` 用的是 **y**，**口径错了**（y 是横向）。改成 **x**：
   `P0: x−2`、`P1: 16−x` ⇒ 深度只有 **2..6 / 2..7**，所以 `MAX_DIST=13` 现在是**纯 no-op**（等于 off）。
   `_record_build_dist` 同步改成吃 x。O2/O2b 里"贴基地 24.6% / 深入敌境 30.1%"那张表也是按 y 算的 ⇒ **作废待重算**
   （本任务的 `build_dist_hist` 会给出正确口径的直方图）。**从未有批次真的用过 midfield**（白名单 bug 在），无读数要撤回。

## 4. 跑法

```
JOBS=4 OPP=runnerup AZAI_PPO_OVERLAY=diag \
  AZAI_PPO_OVERLAY_LOG=match_results/m24_tower_rotation/logs \
  TAG=M24_ROT SEEDS="7 7r 8 8r 9 9r 10 10r" \
  bash code/test_match/_m20_ppo_vs_external.sh
```
8 局（4 seed × 两座位），JOBS=4 ⇒ 12 进程（≤16）。历史每局中位 14 min ⇒ ~30 min。

## 5. 判据（预注册，照抄任务书）

| 结果 | 结论 |
|---|---|
| 多数塔存活期残值 > 87% | 没有套利空间 ⇒ 轮换不值得 ⇒ **关掉这条线**，转"少建少拆" |
| > 30% 的塔会掉到 < 87% | 有套利空间 ⇒ 做 `AZAI_PPO_OVERLAY=rotate`（残值 <θ 时拆+重放），再 A/B |
| 深度与掉血强相关 | 位置有价值 ⇒ 再做**正确口径**（x 轴）的深度限制 |

⚠️ 套利口径要**两个都报**（否则会被误读）：
* **A. 卖出时点套利**（只在"本来就要卖的塔"上）：早卖到 87% 线 vs 实际卖点 ⇒ `Δcoins = 0.9·price·(0.87 − f_end)`；
* **B. 留 vs 拆重放**（纯残值口径）：`0.9·P·d^N(1−f) − P(1−0.9f)` ⇒ **恒为负**（= −10%·P，取整后 −13.3%），
  因为残值只有 90% ⇒ **重置 HP 本身永远不划算**；HP 只有在"塔会死"时才有战斗价值，而 M17b 实测 0 次。

## 6. 产出

* `docs/ppo_v3_tower_rotation_20261119.md`（四个问题的数字 + 判定）
* `match_results/m24_tower_rotation/m24_tower_rotation.json`（逐塔原始读数 + 汇总）
* `docs/experiment_log.md` 追加一条（用 `code/run_logged.sh` 跑）
