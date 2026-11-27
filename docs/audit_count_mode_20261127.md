# 审计：`--anneal-mode count`（N_i 计数制退火）实现核查

* 审计对象：commit `d176af9`（v3 方案）+ `803f6c2` / `bf71dd1`（count 模式实现与 NaN 修复）
* 审计范围：`code/my_ai/az_intent/ppo_v3_train.py`（`GoalBiasController.draw()`、纯函数
  `anneal_pick_probs`/`anneal_eta_scale`/`anneal_progress_counts`/`w_soft`、诊断落盘）
  + 相关读端 `ppo_v3_collect.py` / `ppo_v3_pos.py` / `decoder.py` / 引擎常量
* 纪律：**只读**。没有改任何既有代码，没有训练，没有碰 E30b 的产物。唯一"验证"是 1 进程、
  只构造 `GoalBiasController` 跑纯函数（不建引擎、不建 worker），以及读 csv/jsonl。
  复现脚本见 §8（`_tmp_audit/`，未提交）。
* 判定基准：v3 的设计意图（`docs/plan_ni_bound_annealing_20261127.md` §2.1/§2.2/§4③）+
  `code/test_match/goal_bias_table_a1.json` 自己的 `_scaling` 声明
  （"实际加上的 logits：目标类 **+7.1~+7.4**、HOLD **+4.1~+4.4**、DOWN/LIGHT −4.8~−5.1"）。

---

## §1 结论摘要

| 级别 | 结论（一句话） | 证据 |
|---|---|---|
| 🔴 **1** | **count 模式把 η 乘了两次**：`self.bias[slot]` 里已经含 `η_table/‖w‖`，`draw()` 又乘了一次**绝对** `η_i`（应为"比值"），实际施加 = `η_table × η_i /‖w‖` ⇒ 目标类 **+76.3 / +95.3** logits（设计 +7.06 / +7.22），HOLD **+45.8 / +57.2**（设计 +4.24 / +4.33）——放大约 **10.8× / 13.2×** | `ppo_v3_train.py:2245,2249` + `:1729` vs `:2338-2340, 2434-2437`；实测见 §3-B |
| 🔴 **2** | **所有诊断口径都在撒谎**：`goal_bias_games.csv` 的 `eta`/`lg_*` 列在 count 模式记录的是"**没乘 η_i 的那一行**"（因为 count 把 `last_eta_scale` 钉成 1.0），日志也照此打印"目标(5)=+7.060 ⇒ 施加的 logits 三点完全一致" ⇒ 这是该 bug 能活过"三步排除"的直接原因 | `ppo_v3_train.py:2728-2742` + `:2403-2404` + `:4139-4142`；日志 `training_history/runs/20261127_140940_e30b_count_noreward_100it/output.log` |
| 🔴 **3** | **`--anneal-progress hits_or_draws` 退化成 `hits`+0.5**：`p̄=(h+0.5)/(d+1)` ⇒ `d·p̄ ≈ 0.5·d/(d+1) → 0.5`，**与 draws 无关地封顶在 0.5**；SNIPER 抽了 55 局后 `N_progress` 仍是 **0.4904**、`P(8)` 永久钉在 **1/(1+c)=0.25**、`η_8` 永不退火 | `ppo_v3_train.py:1925-1926`；`train.jsonl` iter0-9 |
| 🔴 **4** | `--anneal-mode count` + pool 含 `CTRL` ⇒ **`ValueError: invalid literal for int() with base 10: 'CTRL'`** 直接崩（未触发过，因为 E30/E30b 的 pool 是 `5,9,8`） | `ppo_v3_train.py:2338-2340`；§3-B 实测 |
| 🟡 5 | a1 表 **HOLD +0.6（≈+4.24 logits ≈70× odds）本身就已经接近"强制 HOLD"**：即使在**正确剂量**下（E25e），偏置局的 HOLD% 也是 **92.7–96.2%** ⇒ "目标条件探索"实际退化为"HOLD 条件探索"，与 count 无关，是老问题 | `goal_bias_games.csv`（E25e iter0）；§3-B |
| 🟡 6 | `goal_bias_p_eff` 在 count 模式是 **P(none)**，在 time 模式是 **P(biased)** —— 同名反向；`goal_bias_eta_scale` 在 count 恒 1.0、`goal_bias_eta_eff`/`η_eff/η_table` 恒等于表值 ⇒ 看板/日志会读错 | `ppo_v3_train.py:2649, 2403-2404, 2606-2609`；启动日志 `:3650-3661`（count 下仍打印 time 的 C0/grow/ε/γ 公式） |
| 🟡 7 | `N_i` 的两个口径不可比：`n_hit` = **该 iter 所有局、两座位、目标类被选中的总次数**，`n_draw` = **抽中该目标的局数** ⇒ `p̄` 可能 >1（实测 46.08），`hits_or_draws` 的"转化率"数学上不成立 | `ppo_v3_train.py:2572-2576` vs `:2134-2142`；§3-C |
| 🟢 8 | `pick[game_id] ↔ tab[row]` **没有错位**；`goal is None` 的局 `tab` 行**严格全 0**（实测 `sum|tab|=0.0`）；`P(i)+P(none)` **归一**；`η` **确实按目标类各自取**（不是全局乘子、不是取错类的 N）；a1 表的 **parent 指对了**（目标 8 的 parent=5 就是 BASIC→QUICK）；`upg_trans_hist` 口径本身没问题（只是与 `class_hist` 不可比） | §3-A/B/D、§5、§6 |

> 一句话总览：**"抽样/对齐"层面没查出问题，问题在"剂量"层面**——count 模式把偏置幅度放大了
> `η_table` 倍（10.8/13.2×），把"偏置局"变成"100% HOLD 局"，于是经济全线失真（coins_p90=459、
> class 8 永不 available、L2=0）。**E30b 的"L2 学不会"不是机制结论，是这次剂量 bug 的产物。**

---

## §2 类号 ↔ 塔型 的真实映射表（从代码查，不是从文档）

来源（三处互相印证，**不是** `CLASS_SHORT` 的名字）：

1. `code/my_ai/decoder.py:37-54` `CHANNEL_TO_TOWER_TYPE`（通道/类号 → **升级目标** `TowerType`）；
2. `Ant-Game/SDK/utils/constants.py:185-190` `TOWER_UPGRADE_TREE`（父 → 直接子）；
3. `code/my_ai/az_intent/ppo_v3_pos.py:1687-1693` `available_classes()`：类 `cls` 可用的充要条件是
   **场上存在某座塔，其"直接子类型"对应类号 `cls`**（`direct_child_class`，`:220-232`）；
   引擎侧 `Ant-Game/SDK/backend/engine.py:980-998` 确认 `BUILD_TOWER` 恒建 `TowerType.BASIC`、
   `UPGRADE_TOWER` 用 `arg1` 作为**一步子类型**。

`TowerType`：`BASIC=0, HEAVY=1, QUICK=2, MORTAR=3, PRODUCER=4, HEAVY_PLUS=11, ICE=12,
BEWITCH=13, QUICK_PLUS=21, DOUBLE=22, SNIPER=23, MORTAR_PLUS=31, PULSE=32, MISSILE=33,
PRODUCER_FAST=41, PRODUCER_SIEGE=42, PRODUCER_MEDIC=43`（`constants.py:94-111`）。

| 类号 | `CLASS_SHORT` 名 | **父塔型（必须已有）** | **子塔型（这一步变成）** | 备注 |
|---|---|---|---|---|
| 0 | BUILD_BASIC | — | `BASIC` | 建塔（**恒为 BASIC**），`engine.py:980-990` |
| 1 | UP_HEAVY | **BASIC** | HEAVY | ← 60 币的 L1 建造（HEAVY 分支） |
| 2 | UP_HEAVY_PLUS | **HEAVY** | HEAVY_PLUS | L2，**不是** BASIC→QUICK！ |
| 3 | UP_ICE | **HEAVY** | ICE | |
| 4 | UP_BEWITCH | **HEAVY** | BEWITCH | |
| 5 | UP_QUICK | **BASIC** | QUICK | ← 60 币的 L1 建造（QUICK 分支）= "建 QUICK 塔" |
| 6 | UP_QUICK_PLUS | **QUICK** | QUICK_PLUS | L2 |
| 7 | UP_DOUBLE | **QUICK** | DOUBLE | L2 |
| 8 | UP_SNIPER | **QUICK** | SNIPER | L2（**父类就是 5**） |
| 9 | UP_MORTAR | **BASIC** | MORTAR | ← 60 币的 L1 建造（MORTAR 分支） |
| 10 | UP_MORTAR_PLUS | **MORTAR** | MORTAR_PLUS | L2 |
| 11 | UP_PULSE | **MORTAR** | PULSE | L2 |
| 12 | UP_MISSILE | **MORTAR** | MISSILE | L2 |
| 13 | UP_PRODUCER_FAST | **PRODUCER**（或 **BASIC**） | PRODUCER_FAST（或 **PRODUCER**） | **双语义**：`tower_type_to_class()` 把 `PRODUCER` `setdefault` 成 13（`ppo_v3_pos.py:216`）⇒ 在 BASIC 塔上它是 "BASIC→PRODUCER 那一跳"（`upg_trans_hist` 的 `0:4`），在 PRODUCER 塔上才是 FAST |
| 14 / 15 | UP_PRODUCER_SIEGE / _MEDIC | **PRODUCER** | SIEGE / MEDIC | |
| 16 | DOWNGRADE | 任意 | 降一级（**BASIC 被降 = 拆塔**，`engine.py:966-973`） | |
| 17-20 | LIGHTNING / EMP / DEFLECTOR / EVASION | — | 超武 | |
| 21 / 22 | UP_BASE_SPEED / UP_BASE_ANT | — | 基地升级 | |
| 23 | HOLD | — | — | |

**关键三行**：`1=BASIC→HEAVY`、`5=BASIC→QUICK`、`8=QUICK→SNIPER`、`9=BASIC→MORTAR`。
⇒ 目标 8（SNIPER）的正确"推法"就是 **{5, 8}**：先把 BASIC 变 QUICK（5），再把 QUICK 变 SNIPER（8）。
**类 2 是 HEAVY→HEAVY_PLUS，与 QUICK 无关**（任务描述里"class 2 = BASIC→QUICK"的前提是错的）。

> 旁证：`append_goal_bias_games_csv()` 里 `upg_sniper` 列读的就是 `upg_trans_hist["2:23"]`
> （`ppo_v3_train.py:2719`）——仓库自己早就用 `2:23` 表示 QUICK→SNIPER。

---

## §3 A-E 逐项证据

### A. `draw()` 的抽样与偏置是否逐局对齐 —— 🟢 对齐正确；🟡 但同一 seed 的"目标"跨模式不可配对

**A1. row 索引没错位。**
`draw()` 按下标 `i = enumerate(gids)` 写 `tab[i]`，并返回 `game_id0 = gids[0]`
（`ppo_v3_train.py:2414-2449`）；读端两者**同一个函数**：

```
ppo_v3_collect.py:566-570   idx = gid - int(game_id0);  out = tab[idx]
ppo_v3_collect.py:678-679   每局开局算一次 _bias_vec = _row_fn(...[game_id]...)
ppo_v3_collect.py:788-791   logits = logits + _bias_vec   （seat=-1 ⇒ 两座位同一行）
```

验证（离线复现 iter0 的 draw，seed=0、gid 0..7）：得到
`g0→5, g1→9, g2→none, g3→8, g4→5, g5..g7→none`，与 E30b 日志逐局目标
（`… A1 逐局目标: g0:UP_QUICK g1:UP_MORTAR g2:- g3:UP_SNIPER g4:UP_QUICK …`）和
`goal_bias_games.csv` 的 `goal_cls` **逐条一致** ⇒ 映射与复现性都没问题。

**A2. `none` 局没有吃到偏置。** `tab` 只在 `goal is not None` 分支里写
（`:2431-2440`），实测 15 个 none 行的 `sum|tab| = 0.0`（count）/ `0.0`（time），
biased 行 `max|tab| = 95.34`（count）/ `7.22`（time）。⇒ 任务里的"偏置局翻倍"猜想**不成立**。

**A3. 没有"额外的跨局 RNG 消耗"。** 每局 RNG 都是 `np.random.default_rng([self.seed, gid])`
**重新派生**（`:2422`），所以第 i 局抽几次数不会影响第 j 局；`tab` 构造顺序也与 game 顺序一致。
`seeds` 与 `game_id` 与 anneal 模式无关（`:3754` `seed*1e6 + it*1000 + i`、`:3764` `it*10000+i`），
玩法 RNG 也是 `torch.Generator().manual_seed(seed)`（`ppo_v3_collect.py:655`）⇒ **两臂同 seed 的
玩法随机流完全相同**。

**A4. 但"同一个 (seed, game_id) 拿到哪个目标"跨模式是互补的**（这是 🟡，甚至可以说是审计陷阱）：

```
count : if rng.random() >= P_none: goal = choice(len, p=w/Σw)      # 偏置 ⇔ u ≥ P(none)
time  : elif rng.random() < p_eff : goal = pool[integers(len)]     # 偏置 ⇔ u <  p_eff
```

iter0 时 `P(none)=p_eff=0.5` 两个**分布**完全一样（P(i)=1/6 each、P(none)=0.5），
但阈值方向相反 ⇒ 同一批 u 被切成**互补的两半**。实测（seed=0、gid 0..31、`u=default_rng([0,gid]).random()`）：

```
count 偏置局 = {u ≥ 0.5} = [0,1,3,4,8,9,11,13,14,15,16,18,20,23,26,27,28]   （17 局）——与 E30b CSV 完全一致
time  偏置局 = {u < 0.5} = [2,5,6,7,10,12,17,19,21,22,24,25,29,30,31]        （15 局）——与 E25e CSV 完全一致
两臂偏置局交集 = ∅
```

⇒ **E30b 与 E25e 在 iter0 上没有任何一局是"两边都被偏置"的**，逐局配对关系被破坏；
再加上类号映射用了 `rng.choice(p=…)`（耗一个 double）而不是 `rng.integers()`
（耗一个整数），同一局的**目标类也不会相同**。这是"同分布但不同结果"的**全部**抽样层原因。

**A5. 其它配置差异在 iter0 是空操作**（已逐个查过，避免误判）：

* `AZAI_PPO_V3_POS_MAX_MS`：E30b=20000 / E25e=2000，但它**只是"超时就 raise"的哨兵**
  （`ppo_v3_pos.py:124, 561-570`），不改任何搜索量（s1hp 建塔 H=32 ≈107 ms，两边都远低于阈值）
  ⇒ **不是玩法差异来源**；
* `--iters 100 --iters-mode total` vs `40`：increment 0 时 `eta_scale` 恒 1.0（`:1812-1821`）⇒ 无影响；
* `--goal-bias-eta-end 0.2 / c-grow 8 / avail-weight 0 / min-count 150`：count 分支**一个都不读**
  （`:2328-2355, 2403-2404`；`gate` 只在 time 分支用，`:2358-2398`）⇒ 无影响；
* `--explore-*`（β=0 等）：奖励侧，iter0 还没有 update ⇒ 无影响。

⇒ **iter0 的差异只能来自"哪 17/15 局被偏置 + 偏置多大"**；见 §4。

### B. `P(i)` 与 `η_i` 的逐类正确性 —— 🔴 η 被乘了两遍（核心 bug）

**(B1) `P(i)`/`P(none)` 正确。** `anneal_pick_probs`（`:1874-1893`）实现的就是
`w_i=exp(−(N_i/Mp)²)`、`P(i)=w_i/(c+Σw)`、`P(none)=c/(c+Σw)`；
实测 iter0 `pick_prob={5:1/6, 8:1/6, 9:1/6}` + `p_none=0.5`，和 = **1.0**；
N 很大时 `P(none)→0.886`（c=3、Σw→0.386）也对。抽样侧 `u≥P(none)` + 条件分布
`w/Σw`（`:2417-2427`）是等价的 categorical ⇒ **抽样分布没问题**。

**(B2) `η` 确实按"目标类各自"取（不是全局乘子、不是取错类的 N）：**
`_count_eta[k] = entries[k]["eta"] * anneal_eta_scale(_N[k], M_eta, r)`（`:2338-2340`），
`k` 就是该类自己；应用时按 `goal` 取（`:2436`），`N` 也取 `_N[goal]`。**取数正确。**

**(B3) 但"乘的是什么"错了 —— 多乘了一个 `η_table`。**

```
:1729   bias = eta * w / norm                 # 表行里已经含 η_table
:2245   vec *= np.float32(ent["eta"] / ent["norm"]);  :2249 self.bias[s] = vec
:2338   _count_eta[k] = entries[k]["eta"] * anneal_eta_scale(N_k, Mη, r)   # ← 绝对 η_i
:2436   _e = _count_eta.get(goal);  :2437 tab[i] = _row * _e               # ← 再乘一次
:2404   （count 下 eta_scale = 1.0，time 分支 tab[i] = _row ⇒ 1.0×，正确）
```

实测（离线构造 count-time 两臂同一个 controller、同一个 iter0）：

| 目标 | 表里应加（`bias`） | count 实际加（`tab/bias` 比值） | 放大 |
|---|---|---|---|
| 5 UP_QUICK 目标类 | +7.0602 | **+76.250** | ×10.8 |
| 5 UP_QUICK HOLD | +4.2361 | **+45.750** | ×10.8 |
| 5 UP_QUICK DOWN/闪 | −4.9421 | **−53.375** | ×10.8 |
| 8 UP_SNIPER 目标类(8) | +7.2227 | **+95.340** | ×13.2 |
| 8 UP_SNIPER 父类(5) | +7.2227 | **+95.340** | ×13.2 |
| 8 UP_SNIPER HOLD | +4.3336 | **+57.204** | ×13.2 |
| time 模式同一张表 | — | `tab/bias` **恒 = 1.0** | ×1 |

`tab/bias` 在所有非零槽位上都严格等于 `η_table`（10.8 或 13.2），即
**applied = `w/‖w‖·η_table²`**。而表自己的 `_scaling` 声明的目标剂量是 +7.1~+7.4 ⇒ 这是 bug，
不是"故意的剂量"。

**(B4) 记录值 ≠ 应用值（诊断系统性低估 10.8-13.2×）。**

* `goal_bias_eta_applied`（`:2638-2639`）= `_count_eta` = **绝对 η_i**（iter0 = 10.8/13.2/10.8）
  ——这个数被"当作乘子"用在了**已含 η 的行**上，所以它既不是"剂量"也不是"比值"；
* `goal_bias_games.csv` 的 `eta`/`lg_*` 走的是 `entries[goal]["bias"] × last_eta_scale`
  （`:2724-2742`），而 count 把 `last_eta_scale` 钉成 **1.0**（`:2404`）⇒ CSV 里永远是
  `+7.060 / +4.236`，**与实际施加的 +76.25 / +45.75 差 10.8×**；
* 启动日志 `:4146` 区间同样打印 `η_eff/η_table=1.0000` ⇒ 看起来"完全没退火/剂量正常"。

⇒ 所以 E30b 脚本注释里"①施加的 logits 三点完全一致（η=13.20、target +7.223）⇒ 偏置没坏"
这条**用 CSV 自证清白，而 CSV 就是错的**——这是本项目最该记住的一课
（诊断必须从"真正被加进去的那个数组"取值，而不是从表里重算）。

**(B5) 🔴 未触发但会崩：CTRL + count。** `_count_eta` 的推导式里 `int(k)` 对 `"CTRL"` 抛异常：

```
ppo_v3_train.py:2338-2340   {k: ... for k in self.pool if int(k) in self.entries}
实测: GoalBiasController(pool=(5,9,8,"CTRL"), anneal_mode="count").draw(...)
      → ValueError: invalid literal for int() with base 10: 'CTRL'
```

即使不崩，`_count_eta.get("CTRL", 1.0)`（`:2436`）也会让 CTRL 局**免于** η 退火
（而 CTRL 是唯一"归因对照"臂 ⇒ 会变成"对照臂剂量正确、真目标臂剂量爆表"的错位对照）。

### C. `--anneal-progress hits_or_draws` 的口径 —— 🔴 退化成 hits + 0.5

实现（`:1907-1927`）：

```
p_hat = 1.0 if d<=0 else (h + 0.5) / (d + 1)      # 平滑
N     = max(h, d * p_hat)
```

`d·p_hat = d(h+0.5)/(d+1)`：

* `h=0` ⇒ `= 0.5·d/(d+1) → **0.5**`（**封顶 0.5，与抽了多少次无关**）
* `h>0` ⇒ `≈ h + 0.5`，于是 `max(h, d·p̄) = h`（当 `h > 0.5d` 时，而实测 `h≫d`）

实测（E30b）：

| iter | n_draw(8) | n_hit(8) | `N_progress`(8) | P(8) | η_applied(8) |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0.000 | 0.1667 | 13.2 |
| 1 | 5 | 0 | 0.4167 (=5·0.5/6) | 0.1694 | 13.1999 |
| 4 | 18 | 0 | 0.4737 (=18·0.5/19) | 0.2416 | 13.1999 |
| 9 | **55** | **0** | **0.4904** | **0.249998** | **13.1999** |

⇒ 任务里的猜想**方向对、机制错**：`p̄` 不是"恒为 0"，而是 `0.5/(d+1)`，于是 `d·p̄` 恒停在
`<0.5`；因为 `Mp=150 ≫ 0.5`，`w_8 = exp(−(0.49/150)²) = 0.999989` ⇒ **该类永不退火**，
`P(8)` 永远占着 `1/(1+c)=25%` 的抽签预算，`η_8` 永远是满剂量 13.2。
这和 `hits` 模式（N≡0 ⇒ w≡1）在"效果上"**完全一样**，`hits_or_draws` 没有解决它想解决的问题。

（另一条：`h=26, d=9` 时 `p_hat = 2.65 > 1`，`N = 26` 恰好等于 `hits` ⇒ 对有命中的类，
该模式就是 `hits`。因为 `h` 的分子分母口径不同：`n_hit` 是"**全 iter、两座位、所有局**"里该类被
选中的次数，`n_draw` 只是"抽中该目标的局数"（`ppo_v3_train.py:2572-2576` vs `:2134-2142`），
见 §1-🟡7。）

### D. a1 表的 parent —— 🟢 指对了（前提假设错）

`parent` 的算法（`:1730-1733`）：**除自己和 HOLD(23) 之外权重最大的正项**；没有则回退
`GOAL_PARENT_HINT`。实测 a1 表（离线打印）：

```
{1: None, 2: 1, 5: None, 6: 5, 8: 5, 9: None, 10: 9, 17: None,
 18: None, 19: None, 20: None, 21: None, 22: None}
```

| 目标 | 表里 weights | parent | 按 §2 的真实含义 | 判定 |
|---|---|---|---|---|
| 1 UP_HEAVY | `{1:+1, 16,17:−0.7, 23:+0.6}` | None | BASIC 无"类"（建塔是 0）⇒ 无可指 | ✅ |
| 5 UP_QUICK | `{5:+1, 23:+0.6}` | None | 同上 | ✅ |
| 9 UP_MORTAR | `{9:+1, 23:+0.6}` | None | 同上 | ✅ |
| **8 UP_SNIPER** | `{5:+1, 8:+1, …}` | **5** | **5 = BASIC→QUICK（真的是"建 QUICK 塔"）** | ✅ |
| 2 UP_HEAVY_PLUS | `{1:+1, 2:+1}` | 1 | 1 = BASIC→HEAVY | ✅ |
| 6 UP_QUICK_PLUS | `{5:+1, 6:+1}` | 5 | 5 = BASIC→QUICK | ✅ |
| 10 UP_MORTAR_PLUS | `{9:+1, 10:+1}` | 9 | 9 = BASIC→MORTAR | ✅ |
| 17 / 18-22 | 只有自项 | None | — | ✅ |

⇒ **"目标=SNIPER 时该推哪个类"的答案就是 {5, 8}，a1 表就是这么写的**；"parent 指成了 5 所以
从来没偏置过建 QUICK 塔"这个担心**不成立**（5 就是建 QUICK 塔那一步）。
真正的结构性空档是：**建 BASIC（类 0）没有任何偏置**，所以 5/8 能不能落地取决于策略"自发
建 BASIC"——数据上它是自发建了的（iter0 `n_avail(5)=n_avail(9)=303`，class_hist[0]=2198），
所以这条链**没有断**。

### E. `class_hist` 与 `upg_trans_hist` 的口径 —— 🟢 两者本来就不是同一个东西

```
ppo_v3_collect.py:873        hist[cls] += 1          # ← 每个决策都记（含 HOLD/建塔/超武），class_hist
ppo_v3_collect.py:814-822    if op 是 UPGRADE_TOWER: upg_pair = (父塔型, arg1); upg_hist[upg_pair] += 1
ppo_v3_collect.py:941-942    upg_trans_hist = {"父塔型:子塔型" → n}
```

⇒ `upg_trans_hist` **只统计"成功的 UPGRADE_TOWER 操作"**，键是 `(父塔型, 一步子类型)`：
排除 BUILD（无父塔）、排除 DOWNGRADE、排除超武/基地升级；`class_hist` 则是"**被选中的类**"的
全决策直方图。所以 `class_hist[0]`（= BUILD 决策数 = `build_per_game×局数`，与
`ppo_v3_collect.py:850-852` 的 `n_build` 同源）与 `sum(0:x)`（= 对 BASIC 塔做的升级数）
**量纲不同、语义不同**，差 10 倍是正常的，不是 bug：

* E30b 前 5 iter / 千决策：`class_hist[0]=183.6`、`class_hist[16]=190.4`（建/拆 churn），
  而**所有**升级跳合计只有 **15.24/千**；E25e 是 145.6 / 140.9 / **22.48/千**；
* `class_hist[k]` 与 `upg_trans_hist` 的对应关系是精确的（iter0 E30b）：
  `class_hist[1]=13 ↔ 0:1=13`、`[5]=26 ↔ 0:2=26`、`[9]=40 ↔ 0:3=40`、`[13]=51 ↔ 0:4=51`
  ⇒ 口径自洽（`upg_hist_mismatch` 就是查这个的，实测 E30b/E25e 前 3 iter **恒为 0**；
  E30b iter0 `upg_cls_hits=130 = upg_l1(79)+upg_producer_root(51)+upg_l2(0)`）。

**那"QUICK 建得少 64%"这个结论可靠吗？** 可靠，但要说清是哪个量：
`0:2`（= 类 5 = BASIC→QUICK）是"**建 QUICK 塔**"的**唯一**实现（类 0 只造 BASIC），
两臂用同一口径 ⇒ 比值有意义（3.65 vs 10.06 /千，iter0 单 iter 26 vs 107 次）。
而"建塔数"该看 `class_hist[0]` / `build_per_game`（183.6 vs 145.6 /千）——**E30b 反而更多**，
它只是"建了 BASIC 却几乎不升级"（建 2198、升级 130），这才是要解释的现象。

---

## §4 对"iter0 行为差异"的解释（结论：**先抽样错位、再剂量爆炸**，不是 row 错位）

### 4.1 差异的三层分解

| 层 | 是什么 | 实测证据 | 贡献 |
|---|---|---|---|
| ① 抽样层 | 同一 (seed, game_id) 在两臂拿到**不同目标**：count 用 `u ≥ P(none)`（偏置⇔`u<0.5`）、time 用 `u < p_eff`（偏置⇔`u<0.5`）——**阈值方向相反**，且类号用 `choice(p=…)` 而非 `integers()` | count 偏置局 = `{u≥0.5}`、time = `{u<0.5}`，**交集 ∅**（§3-A4） | "哪 32 局里的 17/15 局被偏置"完全不同 ⇒ 逐局不可比 |
| ② 剂量层 | count 把偏置放大 `η_table`（10.8/13.2×） | `tab/bias ≡ η_table`（§3-B3）；目标 +76.3/+95.3、HOLD +45.8/+57.2 | **决定量级**：偏置局从"94% HOLD"变成"**100.0000% HOLD**" |
| ③ 经济层 | 100% HOLD ⇒ 一个塔都不建 ⇒ 钱只进不出；同时 5/8 永远不可用 | E30b 17/17 偏置局 `hold_pct=100.0000`（E25e 92.66–96.15%）；iter0 `class_hist[0]` 全在无偏局；`n_avail(8)=0`；`coins_hist` 200+ 桶 6313/15768=40%、`coins_p90=459` | 你看到的全部读数 |

**不是**"额外的 RNG 消耗"（每局 RNG 独立派生，跨局无耦合，§3-A3）、**也不是** row 错位
（§3-A1 逐局验过），而是"**阈值方向 + 类映射让同一 seed 换了目标**"叠加"**剂量 10.8×**"。

### 4.2 为什么是"100.0000% HOLD"这种自杀式读数

偏置局里 HOLD 拿 **+45.8 ~ +57.2** logits，而**建 BASIC（类 0）拿 0**、DOWN/闪拿 −53 ~ −67。
开局局面下可用集通常只有 `{0 BUILD, 23 HOLD}`（可能加 5/9，但场上还没有 BASIC 塔 ⇒ **5/9 不可用**）：

```
softmax: HOLD(0+45.8) vs BUILD(0+0) ⇒ HOLD ≈ 100%
⇒ 一局 478 个决策全是 HOLD ⇒ 永远不会出现 BASIC 塔 ⇒ 5/9/8 永远不可用 ⇒ 永远只有 HOLD
```

这是个**自锁环**：偏置把唯一的"造塔入口"压成 0 概率，于是"目标类"永远不可用，
`n_hit(8)` 永远是 0（iter0–9 全是 0），于是 §1-🔴3 的计数退火也永远不启动。
**正确剂量下不会自锁**：E25e 的偏置局 HOLD 92.7–96.2%，剩下的 4–7% 决策会去建塔，塔出现后
类 5/8 才可能被选中（iter0 `class_hist[5]=107`、`2:23` 4 次）。

### 4.3 与"权重相同"的自洽性检验

无偏局的行为两臂应当**同分布**（同 seed、同 init、同玩法 RNG）：
E30b 无偏局平均 HOLD **35.1%**（15 局）、E25e 无偏局 **35.07%**（17 局）——完全一致。
⇒ 策略权重与玩法随机流确实相同，**全部差异都集中在"被偏置的那一半"**，与 §4.1 的分解一致。

（顺带：这说明"40% 决策金币 ≥200"完全是偏置局贡献的——偏置局 ≈17/32 = 53% 的决策、
其中靠后的 ~78% 都在 200 币以上，正好凑出 40%。）

### 4.4 对"两个臂只差抽样模式"的修正

除了 `--anneal-mode`，脚本还有 `POS_MAX_MS 20000 vs 2000`、`--iters 100/40`、
`--goal-bias-{eta-end,c-grow,avail-weight,min-count}`、`--explore-*` 等差异。逐条查过，
**在 iter0 全部是空操作**（§3-A5）；但**从 iter1 起**它们不是空操作（time 模式的 η/p 曲线与门控会
开始动），所以两臂不是"单变量"对照——要单变量必须让 count 臂也照抄这些参数（它们会被 count
分支忽略）或至少记下来。

---

## §5 a1 表 parent 核对结果 + 若要修怎么改

**结论：parent 没指错，不用改。** 证据见 §3-D 表格 + §2 映射表：

* 目标 8 的 parent = **5**，而 5 = `BASIC → QUICK`（`CHANNEL_TO_TOWER_TYPE[5]=QUICK`，
  且 QUICK 的父是 BASIC）⇒ **"逼它建 QUICK 塔"这件事一直被偏置着**，而且推得挺重（+7.06）。
* 前提错在"class 1/2/3/4 = 60 币 L1 建造"：真正是 L1 建造的只有 **1（HEAVY）/ 5（QUICK）/
  9（MORTAR）**（以及 13 兼任的 BASIC→PRODUCER）；**2/3/4 都是 HEAVY 的 L2 分支**。
* 唯一值得改的"语义空档"（不是 bug）：**类 0（BUILD，造 BASIC）在任何目标列里都没有权重**。
  对 5/8/9 这类"的 L1/L2 建造"目标，链条是 `0(建BASIC, 无偏置) → 5(→QUICK) → 8(→SNIPER)`；
  如果希望"目标条件"能自己起塔，可以在 8 那一列加一个小的 `0:+0.3~0.5`（而不是 +1.0），
  但**这与当前 bug 无关**：数据显示策略本来就自发建 BASIC（`n_avail(5)=303`）。

⇒ 要修的是 §1-🔴1（剂量），不是表。

---

## §6 `upg_trans_hist` 的口径说明（一句话 + 细节）

**一句话**：`upg_trans_hist` 只统计"**成功的 `UPGRADE_TOWER` 操作**"，键是
`(操作前父塔型 : 一步之后子塔型)`（`ppo_v3_collect.py:814-822, 941-942`，`TowerType` 数值），
**不含 BUILD**（建塔在 `apply_operation` 里恒造 BASIC、没有"父塔"）、不含 DOWNGRADE、不含超武；
`class_hist` 才是"被选中类"的全决策直方图（`ppo_v3_collect.py:873`）⇒ 拿 `class_hist[0]`（建塔）
和 `sum(0:x)`（升级）比大小得到"差 10 倍"是**口径错配**，不是数据错。

细节：

* `0:2` = BASIC→QUICK = **类 5 的 op**（`class_hist[5]=26 ↔ 0:2=26`，iter0 E30b 精确对上）；
  `2:23` = QUICK→SNIPER = **类 8**；`0:1`=类 1；`0:3`=类 9；`0:4`=类 13 的"BASIC→PRODUCER 那一跳"；
* `upg_l1 / upg_l2 / upg_producer_root / upg_cls_hits / upg_hist_mismatch`
  （`ppo_v3_collect.py:927-946`）就是拿 `upg_trans_hist` × `class_hist[1..15]` 做自检的；
* 所以："建塔数"信 `class_hist[0]`（= `build_per_game`×局数）；"QUICK 塔被造了几座"信
  `upg_trans_hist['0:2']`（= `class_hist[5]`）。**"QUICK 建得少 64%"用的是后者，结论可靠**；
  而且它不是"建得少"，是"**建的 BASIC 几乎不升级**"（E30b：建 2198 / 升级 130）。

---

## §7 建议

### 必须修（不修则 count 模式的任何实验结论无效）

1. **【🔴1】剂量**：`draw()` 的 count 分支应乘**比值**而不是绝对 η：
   ```python
   # 现在（错）: _e = entries[k]["eta"] * anneal_eta_scale(N_k, M_eta, r)   ; tab[i] = row * _e
   # 应改成   : _e = anneal_eta_scale(N_k, M_eta, r)                        ; tab[i] = row * _e
   ```
   （若希望 `goal_bias_eta_applied` 继续报"绝对 η_i"以便看板对比，那就另存一个键，
   并明确记录 `dose_multiplier`。）修完先跑一遍 §8 的断言 `tab/bias == ratio`，再看 iter0：
   **预期 E30b 的 17 个偏置局 HOLD% 从 100% 掉到 ~93-96%，coins_p90 回到 ~130 量级**。
2. **【🔴2】诊断**：`append_goal_bias_games_csv()` 的 `eta`/`lg_*` 必须从**真正施加的那一行**
   （`tab[i]`）取值，而不是 `entries[goal]["bias"] × last_eta_scale`。否则所有"看板/日志自检"
   都会继续替 bug 作证（这次的 `+7.223` 就是它打印的）。
3. **【🔴3】`hits_or_draws`**：现在的 `d·p̄` 恒 < 0.5，等于没做。要么
   (a) 改口径：`N_i = hits_i + λ·draws_i`（λ 显式、量纲是"次数"），要么
   (b) 用"该类**可用**的抽中次数"作分母：`N_i = h + (d_i − d_i^unavail)`，要么
   (c) 至少把"结构性不可达"单独处理：`if h==0 and d≥D_max ⇒ N = min(d, ...)`。
   顺带修 `p̄` 的分子分母口径（`n_hit` 是全 iter 所有局/两座位、`n_draw` 只是局数，不可比）。
4. **【🔴4】CTRL + count**：`_count_eta` 的推导式跳过 `str` key（并显式决定 CTRL 要不要退火）。

### 建议修（否则 A/B 读不出来）

5. **抽样可配对**：让 count 与 time 用**同一方向、同一 u** 决定"偏置/不偏置"
   （例如 count 改成 `if u < 1 - P_none: goal = …`，类号仍用逆 CDF 从**同一个** u2 取），
   这样跨模式的 iter0 才能逐局配对；否则每次 A/B 都是"两个独立的 50% 抽样"，
   32 局下噪声巨大（本报告 §4 就是被这个坑绊住的）。
6. **`p_eff` 语义**：count 下是 `P(none)`，time 下是 `P(biased)`。改成两个键
   （`goal_bias_p_none` / `goal_bias_p_bias`）或至少在 jsonl 里加
   `goal_bias_p_eff_semantics`；同时把启动日志 `:3649-3682`（count 下仍打印 time 的
   C0/grow/ε/γ 与"p_eff→0"）与 `:4139-4142` 的 `η_eff/η_table=1.0` 按模式分支。
7. **退火速度**：`N_i` 用的是"**全 iter、两座位、所有局**里该类被选中的总次数"
   （`n_hit`，`ppo_v3_train.py:2572-2576`），所以 `Mp=150` 大约 **3-4 iter 就被吃完**
   （实测 `P(5)` 从 0.1667 掉到 4.6e-7 只花了 8 个 iter、`P(9)` 到 2e-24）。若设计意图是
   "目标局里练够才退"，`Mp/Mη` 的量纲应与 plan §2.6 的"执行次数"对齐后再标定。

### 观察口径问题（不用改代码，改文档/看板即可）

8. `upg_trans_hist` vs `class_hist` 不是同一口径（§6）——文档里把两句话写清：
   "建塔数看 `class_hist[0]`，L1/L2 升级数看 `upg_trans_hist`"。
9. 🟡5：a1 表 `HOLD +0.6`（≈+4.24 logits）在**正确剂量**下就已经让偏置局 92.7–96.2% 决策是 HOLD
   ⇒ "目标条件探索"实际是"HOLD 条件探索"。若想让目标类真的被采纳，HOLD 的权重应显著调小
   （或改成"排除 HOLD 后归一化"的施加方式）。这条与本次 count 改动无关，是 a1 表的老问题。
10. `POS_MAX_MS` 只是 raise 哨兵（`:561-570`），不是算力预算；两臂 2000/20000 不构成玩法差异，
    但**请统一**，免得下次审计又当成嫌疑犯。

---

## §8 复现（都是 1 进程；`_tmp_audit/` 未提交）

```powershell
# ① 剂量：count 的 tab == bias × η_table（应打印 ratio=10.8/13.2；time 应恒 1.0）
D:/anaconda3/envs/pytorch-gpu/python.exe _tmp_audit\verify_dose.py
# ② none 局不吃偏置（sum|tab|=0）、hits_or_draws 封顶 0.5、CTRL 崩溃
D:/anaconda3/envs/pytorch-gpu/python.exe _tmp_audit\verify_none_rows.py
D:/anaconda3/envs/pytorch-gpu/python.exe _tmp_audit\verify_misc.py
# ③ 抽样互补 + 口径速率
D:/anaconda3/envs/pytorch-gpu/python.exe _tmp_audit\agg_numbers.py
```

关键断言（修完后应当成立）：

```python
d, pick, _ = ctrl.draw(0, 100, list(range(8)))
assert np.allclose(d["table"][0], ctrl.bias[ctrl.entries[goal]["slot"]])   # count 下 ratio 必须是 1.0
assert all(np.abs(d["table"][i]).sum() == 0 for i, g in enumerate(pick) if pick[g] is None)
```

---

*审计者：dsh-agent（subagent） · 只读审计，未修改任何既有代码/数据。*
