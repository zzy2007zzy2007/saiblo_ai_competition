# M51：s1hp 的平局改成随机（`AZAI_S1HP_TIEBREAK`）+ 镜像 16 局 A/B（2026-11-22）

> **一句话**：s1hp 建塔的平局率 **78.3%** 而破平键是 `−x`（同分取 x 最小）⇒ 位置系统性偏向
> 小 x（贴自家基地）。本实验加了一个**默认不改行为**的开关 `AZAI_S1HP_TIEBREAK`
> （`x` = 现状逐位不变 / `random` = 同分里均匀随机、同 seed 可复现），再用**镜像 16 局**
> 回答"平局随机会不会更好"。
>
> **判定**：**"随机破平更好"未获证明（≈50% 那一档）**——A 胜率 **56.2%**（9W-7L，n=16）、
> Δhp(A−B) **+4.38 ± 2.89**（95%CI [−1.30, +10.05]）⇒ 方向偏正但不显著；
> **但落点分布确实被摊平了**（"落在最小 x" 20.7% → 13.2%；B 坐 P0 的 x=4 占 40.3% → A 17.9%）
> ⇒ 采数据时用它**不会损失强度**，且分布更接近"不依赖平局键"的真实。见 §5/§6。

## 0. 为什么怀疑是平局键的问题（背景读数）

| 读数 | 值 | 来源 |
|---|---|---|
| 建塔决策里"最高分被 ≥2 格共享" | **78.3%**（P0 73.7% / P1 83.6%，143 次决策） | `docs/ppo_v3_pos_tiebreak_20261120.md` §1 |
| 所有候选格 Δhp 全 0 的决策 | 34.3% | 同上 |
| 选中格 x == 全体候选最小 x | 51.7% | 同上 |
| 建塔 x 分布 | P0 `x=4` 占 39.5%、P1 `x=9` 占 65.7%（= 两个座位都压自家那一列） | 同上 §2 |
| 现役破平键 | `max(key=(Δhp, −x, −y))` ⇒ **同分恒取 x 最小** | 本文 §1 |

⇒ 位置大半不是被 Δhp 决定，而是被平局键决定；采数据时落点分布也整体偏后
（`docs/verdicts_20261122.md` §7.8 把这条列为"采集口径的两个已知偏差"之一）。

## 1. 改动位置（**先读代码后改，不猜**）

平局键在这三个地方（`light_s1hp.py` **自己不做选择**，它只返回 `{(x,y): Δhp}`）。
**下表的行号是"改前"（`9bd133e`）的行号**——改完后同一个表达式的行号会下移：

| # | 文件:行号（改前） | 改前原文 | 谁在用 |
|---|---|---|---|
| ① | `code/test_match/pos_menu_ppo.py:178` | `order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))` | **本实验两臂真正走的那条路**（`AZAI_POSPIN=ppo` 的阶段 1 菜单：类 0 建塔 / 类 17 闪电的 top-`k_pos` 候选） |
| ② | `code/my_ai/az_intent/ppo_v3_pos.py:585` | `(x, y), _v = max(scores.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))` | `_pos_build`：`AZAI_PPO_V3_POS_SOURCE=s1hp`（默认）时**建塔类**的落点（非 ppo 菜单的老路径 / `POS_FN` 注入点） |
| ③ | `code/my_ai/az_intent/ppo_v3_pos.py:599` | 同上（`_pos_lightning`） | `s1hp` 时**闪电类 17** 的落点 |

**它影响哪些位置源**：

* ✅ **只影响 s1hp**（建塔类 0 + 闪电类 17 的格选择）；
* ❌ **不影响 catalog**（`_pos_catalog` / `_pos_super_fallback` / `_pos_legal_fallback` 的
  `(x,y)` 字典序破平）——catalog 的平局键另有开关 `AZAI_PPO_V3_CATALOG_TIEBREAK`（M28，
  默认 `first`）；而且 catalog 的打分**没有平局**（`docs/ppo_v3_pos_downgrade_upgrade_20261120.md:206`）；
* ❌ **不影响** `unified_cand.py` 的 `_ClassCells.argmax_cell()`（`AZAI_CAND_BUILD_S1HP` 那条
  统一候选路径仍用 `(x,y)` 字典序破平）——本实验两臂不走那条路，**故意没动**（见 §7 未覆盖项）；
* ❌ 不影响拆塔/升级/超武 18-20（它们本来就不走 s1hp）。

> 注意：`light_s1hp.py:217` 的 `np.lexsort((ys, xs, -vals))` **不是**最终选择，只是闪电口径的
> **预筛**（挑 top-24 进 roll-out）；建塔口径 `prescreen=False` 连它都不跑。
> `light_s1hp.py:258 argmax_cell()` 是给探针/`unified_cand` 用的历史函数，也不在部署路径上。

## 2. 开关语义（**默认路径一个字节都不变**）

```bash
AZAI_S1HP_TIEBREAK=x        # 默认：完全走原 (Δhp, −x, −y)，连比较表达式都没换
AZAI_S1HP_TIEBREAK=random   # 分数**完全相等**（==，不引入 eps）的那一段均匀随机
AZAI_S1HP_TIEBREAK_SEED=53  # random 的种子（不设 ⇒ AZAI_FLAT_SEED ⇒ 53）
```

实现要点（`code/my_ai/az_intent/light_s1hp.py`，新增 ~133 行）：

* `s1hp_tiebreak()`：读 env + 校验（拼错 ⇒ `ValueError`，**不静默回落**）；
* `order_cells_s1hp(scores, state, player, cls)`：**唯一**的排序/打乱实现，
  `x` 模式下就是改前那一行 `sorted(...)` 的同一表达式；`random` 模式下先按同一表达式排好，
  再把**分数 `==` 的连续段**用 `random.Random(seed)` 打乱 ⇒ **分数降序不变**，
  所以 `[:k_pos]` 仍是"最高分的 k 个格"，只是并列时的**顺序/入选者**随机；
  单取 argmax 时等价于"从并列者中随机取一个"（`[0]` 恒 ∈ 并列最大分格，单测钉住）；
* `tie_rng()`：**纯函数**随机源 = `random.Random(SHA256(seed | player | cls | round | coins | hp | towers))`
  —— 与调用次数/顺序无关（`pos_menu_ppo` 的菜单是**按局面指纹缓存**的，调用次数本不固定），
  ⇒ 同 seed 对局逐位可复现；
* 计数器 `TIE_STATS`：`calls` / `s1hp_tie_random_taken` / `tie_groups` / `flips` / `n_items`，
  打印三处（都只在 `random` 模式打 ⇒ 默认零日志）：**对局中每 25 决策**一条 `[s1hptie] 累计:`、
  收尾块一条、`atexit` 一条。为什么要周期打：bridge 收尾是 `terminate()`，
  **本批实测 16 个 A 进程里有 8 个的收尾行被硬杀掉了**（M33 的老教训）。

调用点都写成"**保留原行** + 前置分叉"，所以默认路径的执行路径与原实现逐行一致：

```python
if s1hp_tiebreak() == "random":
    order = order_cells_s1hp(scores, state=state, player=player, cls=cls)
else:
    order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))   # ← 原文，未动
```

护栏：`az_bridge_ai.py` 的 `AZAI_EXPECT_MECH` 矩阵新增 `s1hp_tierandom`
（`AZAI_S1HP_TIEBREAK=random` 才武装）；收尾若 `calls ≥ 10` 而 `s1hp_tie_random_taken == 0`
⇒ `[FATAL]` + rc=2（"配了但没生效"当场炸掉，不留假结果）。

## 3. 默认不变自检（改前 vs 改后**逐位**对比）

### 3.1 单元自检：`code/test_match/_m51_tiebreak_unit.py`

关键点：**改前那一行不是抄的**——脚本用 `git show <rev>:<file>` 读**改前的源码**，
正则抽出排序键表达式、`eval` 成 lambda，再对 300 组"平局密集"的分数表逐一比对。

```
$ python code/test_match/_m51_tiebreak_unit.py
改前源码里的键（pos_menu_ppo.positions）= lambda kv: -kv[1], kv[0][0], kv[0][1]
改前源码里的键（ppo_v3_pos._pos_build/_pos_lightning）= lambda kv: kv[1], -kv[0][0], -kv[0][1]

① 默认（未设 / =x）与**改前源码表达式**逐位相同
  ✅ 未设：order 与改前 `sorted(...)` 逐位相同、第 0 名与改前 `max(...)` 相同（300 组，失配 0）
  ✅ ='x'：同上（300 组，失配 0）
  ✅ =''：同上（300 组，失配 0）
② random：分数降序/多重集不变、只在 `==` 段内打乱、可复现
  ✅ 分数降序 + 每段多重集与默认一致（300 组，违例 0）
  ✅ 元素多重集完全相同（违例 0）
  ✅ 与默认**确实不同**的组数 = 300/300
  ✅ 计数器 s1hp_tie_random_taken=300 > 0
  ✅ 同 seed、同输入跑两次 ⇒ 逐位相同（可复现）
  ✅ 换 seed（53 → 54）⇒ 结果不同（seed 真的进了随机流）
③ 单取一格
  ✅ 随机选中的格恒 ∈ 并列最大分格（1500 次抽样，越界 0）
  ✅ AZAI_S1HP_TIEBREAK=rand（拼错）⇒ ValueError（不静默回落）
  ✅ 去掉 env ⇒ 回到默认 'x'
✅ 全部 14 项通过
```

### 3.2 冒烟（两个臂都过 `_smoke_arm.sh`）

```
$ bash code/test_match/_smoke_arm.sh code/test_match/az_bridge_ai_m51_tierandom.py 0 11
[arm] M51 tierandom ... S1HP_TIEBREAK=random TIEBREAK_SEED=53 EXPECT_MECH='cand_fn,s1hp_tierandom'
[azai] [mech] armed={'pospin': True, 'cand_fn': True, 's1hp_tierandom': True} expect=('cand_fn', 's1hp_tierandom')
[azai] [s1hp] S1HP_TIEBREAK=random（x = 同分取 x 最小 = 现状；random = 同分随机）seed=53
[azai] [s1hptie] S1HP_TIEBREAK=random calls=0 s1hp_tie_random_taken=0 ...
✅ 通过（启动断言 + 1 个真实决策 + 计数器）

$ bash code/test_match/_smoke_arm.sh code/test_match/az_bridge_ai_ppo_e3.py 0 11
[azai] [mech] armed={'pospin': True, 'cand_fn': True} expect=('cand_fn',)
[azai] [s1hp] S1HP_TIEBREAK=x（...）seed=53
✅ 通过（启动断言 + 1 个真实决策 + 计数器）
```

（冒烟只有 1 个决策、且当时可用类里没有被 s1hp 打分的类 ⇒ `calls=0`；
所以 `[FATAL]` 的判据写成 `calls ≥ 10 且 random_taken == 0`，不是"一局里必须 >0"。）

### 3.3 采集口径的分布证据

见 §5.5：**B（`-x`）坐 P0 有 40.3% 的建塔落在 x=4，A（random）只有 17.9%**；
归一后"落在最小 x=4"的比例 **20.7% → 13.2%**。这就是"随机破平让落点分布更不偏"的直接读数。

## 4. A/B 设置

| | 臂 | 定义 |
|---|---|---|
| **A（挑战）** | `code/test_match/az_bridge_ai_m51_tierandom.py` | 与 B **逐字相同**，只多 `AZAI_S1HP_TIEBREAK=random`（+ `AZAI_S1HP_TIEBREAK_SEED=53`）+ `AZAI_EXPECT_MECH` 加 `s1hp_tierandom` |
| **B（对照）** | `code/test_match/az_bridge_ai_ppo_e3.py` | M44 口径：`POSPIN=ppo` + E3 ckpt（`iter0150`）+ `KPOS=8` + `BUILD_SCORE=s1hp` + `SEARCH=flat`（`AZAI_FLAT_SEED=53`） |

```
bash code/run_logged.sh M51_TIEBREAK_RAND \
  D:/anaconda3/envs/pytorch-gpu/python.exe -u _tmp_ladder.py \
  --tag=M51_TIEBREAK_RAND --jobs=8 --retry-invalid 1 --final-sweep \
  --ai0=code/test_match/az_bridge_ai_m51_tierandom.py \
  --ai1=code/test_match/az_bridge_ai_ppo_e3.py \
  7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r
```

座位约定：token **不带 `r` ⇒ A 坐 P0**，**带 `r` ⇒ A 坐 P1**（每对 seed 两个座位都打）。
Δhp 的定义统一为 **Δhp(A − B) = hp_A − hp_B**（同一个座位归一之前的两侧底血），
**正值 = 挑战臂更好**（与 `CLAUDE.md` 的镜像 A/B 约定一致：A = 被测试臂）。

**补充批**（只为拿计数器，不参与胜负统计；见 §5.3）：

```
bash code/run_logged.sh M51_TIEBREAK_COUNTER \
  D:/anaconda3/envs/pytorch-gpu/python.exe -u _tmp_ladder.py \
  --tag=M51_TIEBREAK_COUNTER --jobs=2 \
  --ai0=code/test_match/az_bridge_ai_m51_tierandom.py \
  --ai1=code/test_match/az_bridge_ai_ppo_e3.py 7 7r
```

**汇总脚本**（只读日志，座位归一 + 胜负/Δhp/落点/计数器一次出）：

```
python code/test_match/_m51_tiebreak_ab.py --tag=M51_TIEBREAK_RAND \
    --counter-tags=M51_TIEBREAK_COUNTER
```

## 5. 结果

### 5.0 批次有效性

| 项 | 值 |
|---|---|
| 命令 / 记录 | `bash code/run_logged.sh M51_TIEBREAK_RAND ...`（`training_history/runs/20261123_080901_M51_TIEBREAK_RAND/`） |
| commit / dirty | 跑局时的 HEAD = `9bd133e`（dirty_tracked=8：本实验的 4 个源码文件 + 若干与本实验无关的既有改动；**本实验的代码内容由同分支的 `feat(M51): AZAI_S1HP_TIEBREAK …` 提交钉住**，见 `git log -1`） |
| 对局 | **16/16 `verdict=engine`**，`illegal=0`（两侧），**16/16 打满 512 回合** |
| 墙钟 | 2061 s（34.3 min，8 并发；单局 15.1–18.3 min） |
| 座位 | 每个 seed 两局：不带 `r` ⇒ A 坐 P0；带 `r` ⇒ A 坐 P1（各 8 局） |

### 5.1 胜负（A = 挑战臂 = 随机破平）

| | W-L | 胜率 |
|---|---|---|
| **A（tierandom）** | **9W-7L** | **56.2%**（n=16） |
| B（ppo_e3） | 7W-9L | 43.8%（n=16） |
| A 坐 **P0** | 3W-5L | 37.5%（n=8） |
| A 坐 **P1** | 6W-2L | 75.0%（n=8） |

### 5.2 Δhp（A − B，正 = 挑战臂更好）

| 口径 | 值 |
|---|---|
| 逐局（n=16） | **+4.38 ± 2.89**（se），median +3.0，范围 −9 … +31，**95%CI [−1.30, +10.05]** |
| 按 seed 配对（每 seed 两座位取均值，n=8 seeds） | +4.38 ± 2.80（se） |
| A 坐 P0（n=8） | +0.75 ± 3.19（se） |
| A 坐 P1（n=8） | +8.00 ± 4.69（se） |

逐局明细（`hpA`/`hpB` 是各自基地终局血量，`Δhp = hpA − hpB`）：

| token | A 座位 | 胜方 | hpA | hpB | Δhp | A 建塔 | B 建塔 |
|---|---|---|---|---|---|---|---|
| 7 | P0 | p1 | 13 | 17 | −4 | 41 | 56 |
| 7r | P1 | p0 | 13 | 20 | −7 | 45 | 45 |
| 8 | P0 | p1 | 14 | 15 | −1 | 36 | 38 |
| 8r | P1 | p1 | 23 | 22 | **+1** | 55 | 37 |
| 9 | P0 | p0 | 25 | 6 | **+19** | 38 | 36 |
| 9r | P1 | p1 | 23 | 17 | **+6** | 48 | 40 |
| 10 | P0 | p0 | 18 | 13 | **+5** | 54 | 35 |
| 10r | P1 | p0 | 9 | 16 | −7 | 26 | 44 |
| 11 | P0 | p1 | 14 | 23 | −9 | 26 | 54 |
| 11r | P1 | p1 | 20 | 14 | **+6** | 47 | 39 |
| 12 | P0 | p0 | 20 | 15 | **+5** | 41 | 38 |
| 12r | P1 | p1 | 31 | 0 | **+31** | 56 | 27 |
| 13 | P0 | p1 | 3 | 11 | −8 | 38 | 47 |
| 13r | P1 | p1 | 29 | 8 | **+21** | 58 | 32 |
| 14 | P0 | p1 | 13 | 14 | −1 | 39 | 35 |
| 14r | P1 | p1 | 24 | 11 | **+13** | 50 | 34 |

> `A 建塔 + B 建塔` 合计：A **698** 次 / B **637** 次（A 多 **+9.6%**）。这不是独立变量而是
> **平局键的下游效应**：随机破平换了"进 top-8 菜单的是哪 8 个格"，阶段 2 的 flat rollout
> 对这些格打分不同 ⇒ 有些原本被 HOLD 掉的回合现在建了塔。

### 5.3 `s1hp_tie_random_taken`（证明随机分支真的走到）

`bridge` 收尾是 `terminate()`，**收尾行会被硬杀**（本批实测：主批 16 个 A 进程里 8 个
（P0 座位那侧）没来得及打 `[s1hptie]` 收尾行，只有 P1 那侧打出来了）⇒ 另外加了一条
**对局中每 25 决策**的 `累计:` 行，并**补跑 2 局**（tag `M51_TIEBREAK_COUNTER`，seed 7/7r，
= 一个座位一局）把两边的计数器都拿到：

| 数据源 | 覆盖 | `calls` | **`s1hp_tie_random_taken`** | `tie_groups` | `flips`（抽签后段内首位真的换了） |
|---|---|---|---|---|---|
| 主批（P1 座位那 8 局） | 8 局 | 572 | **572** | 2057 | 1618（**78.7%** 的同分段） |
| 补跑（P0 一局 + P1 一局） | 2 局 | 121 | **121** | 461 | 356（**77.2%** 的同分段） |

* `random_taken / calls = 100%` ⇒ **每一次"给 s1hp 打分选格"的决策里都存在同分并列**，随机分支无一次落空
  （注：这里数的是"排序里**存在任何**同分段"，比历史读数"**最高分**被 ≥2 格共享 78.3%"
  更宽；后者按构造一定 ≤ 前者，两个数不矛盾）；
* `flips / tie_groups = 78.7%` ⇒ 抽签后**同分段的头名真的换了**的比例；
* 补跑里的两局与主批**同 seed 的 RESULT 逐字段相同**（见 §5.4）⇒ 这条周期打印是**纯日志**、不改决策。

### 5.4 可复现性（顺带钉住的）

补跑 seed 7/7r 与主批同 token 的 `RESULT` 行**逐字段相同**
（`winner`/`winner_side`/`rounds=512`/`base_hp` 全部一致），且 seed 7 的 P1 侧计数器
两次都是 `calls=64 random_taken=64 tie_groups=259 flips=202` ⇒
**`random.Random(局面指纹派生 seed)` 是同 seed 可复现的**（不是"同一局两次跑不一样"）。

### 5.5 建塔落点 x 分布（**座位归一**，n=698/637 次建塔）

归一规则：`R(x,y) = (17 − x + (y%2), 18 − y)`（P1 → P0 视角；脚本开头用引擎自己的
`HIGHLAND_CELLS` 复核过 `R(合法P1)==合法P0`、归一后两方 x 都恰好 ∈ [4,8]）。

| | A（random） | B（`-x` 现状） |
|---|---|---|
| 建塔次数（16 局，座位归一） | **698**（43.6/局） | **637**（39.8/局） |
| 归一 x **均值** | **6.34** | **6.19** |
| 归一 x p10 / p25 / p50 / p75 / p90 | 4 / 5 / **6** / 8 / 8 | 4 / 5 / **6** / 8 / 8 |
| 落在归一**最小 x=4** 的比例 | **13.2%**（92/698） | **20.7%**（132/637） |

归一 x 直方图（%）：

| x | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| **A（random）** | **13.2** | 15.2 | **25.1** | 17.8 | 28.8 |
| B（`-x`） | **20.7** | 15.1 | 20.1 | 12.9 | 31.2 |

**分座位原始 x（未归一，直接看"贴自家那一列"）**：

| | x=4 | 5 | 6 | 7 | 8 | n |
|---|---|---|---|---|---|---|
| A 坐 P0 | **17.9%** | 16.0 | 24.3 | 21.7 | 20.1 | 313 |
| B 坐 P0 | **40.3%** | 22.8 | 16.1 | 11.1 | 9.7 | 298 |

| | x=9 | 10 | 11 | 12 | 13 | 14 | n |
|---|---|---|---|---|---|---|---|
| A 坐 P1 | **21.8%** | 19.2 | 24.4 | 14.5 | 13.2 | 6.8 | 385 |
| B 坐 P1 | **35.1%** | 23.6 | 19.5 | 12.7 | 7.1 | 2.1 | 339 |

⇒ **`-x` 破平键的偏置是真实且可复现的**（B 坐 P0 有 40.3% 的建塔压在 x=4，A 只有 17.9%），
而**随机破平确实把它摊平了**（A 在 x=4..8 上更均匀，x=6 反而最多）。
这正是 `docs/verdicts_20261122.md` §7.8 说的"采数据前应先把平局改成随机"的那件事。

分段（回合）看，A 的均值在早/中/晚都是 6.30–6.36，B 是 6.17–6.20 ⇒ **不是时段效应**。

## 6. 判定

**按任务书预登记的判据：随机破平"更好"未获证明**（≈50% 那一档）：

* ①A 胜率 **56.2%** < 58% ❌（n=16，±1.96se ≈ ±24.5pp）；
* ②Δhp(A−B) = **+4.38 ± 2.89**（se）：方向为正（≈1.5σ）但 **95%CI [−1.30, +10.05] 跨 0** ❌ 不显著。

⇒ 结论写成分层的一句：**"随机破平不会让强度变差，方向可能略好，但 16 局分辨不出来；
它确实把落点分布从'贴自家那一列'摊平了"。**

三个必须一起读的保留意见：

1. **座位拆分极不均匀**（A 坐 P0 37.5% vs 坐 P1 75.0%，各 n=8）⇒ 16 局的胜负几乎被
   "座位×随机"这一项撑着；n=8 下 6-2 出现概率就有 ~14.5%（p=0.5）⇒ **不能**说"随机破平在 P1 更强"。
2. **A 多建了 9.6% 的塔**（43.6 vs 39.8 次/局）⇒ 这次改的虽然是"平局键"，但下游效应
   一路传到"建塔频率"，所以它不是"只改位置不动别的"的干净干预（要更干净得把类 17 排除，见 §7）。
3. **n=16 的判据本来就很钝**：58% 的线在 n=16 下需要 10/16 才达标（62.5%），而 56.2% = 9/16；
   要在 56% vs 50% 上做决断，至少需要 ~100 局量级的镜像 A/B。

**给采集/训练的建议（这是本实验真正的可用产出）**：
既然目标是"采出来的落点分布更接近真实、不被平局键压在一列"，那 `AZAI_S1HP_TIEBREAK=random`
**可以直接用在采集里**（默认不设 ⇒ 现役行为不变；开了之后同 seed 可复现），强度上不必担心变差。

## 7. 未覆盖 / 已知边界

1. **只覆盖"位置层 s1hp"的平局键**：catalog 的平局键（M28 `AZAI_PPO_V3_CATALOG_TIEBREAK`）
   与 `unified_cand` 的候选排序都没动（它们不是这次的对象，也不在 M44 口径里）。
2. **闪电（类 17）也一起随机了**：两臂都开 `TIEBREAK=random` 时类 17 的格也会变，无法把
   "建塔随机"和"闪电随机"的功劳分开。若要把归因做干净，可以再加一个
   `AZAI_S1HP_TIEBREAK_CLASSES=0` 的窄口（本实验没做）。
   ⚠️ 本批实测：A 的 `calls`（= 被 s1hp 打分选格的决策数）**远多于**它的建塔次数
   （例如 seed 7 的 P1 侧 `calls=64` 而建塔 45 次）⇒ 类 17 确实经常走这条路 ⇒ 这个混淆**是真存在的**。
3. **随机源是"局面指纹派生"的**：同一局面重复问两次会给同一个答案（这对复现是必要的，
   但也意味着"同局面同 seed 不会真的多抽几次"）。
4. **n=16（8 对镜像）**：胜率的 ±1.96se ≈ ±24.5pp；只有 Δhp 的配对检验才有一点分辨力，
   而它也没显著。座位拆分（37.5% vs 75.0%）在这个 n 下**不可解释**。
5. **A 的建塔次数比 B 多 9.6%**（43.6 vs 39.8 次/局）⇒ 这次干预的下游效应不止"位置"，
   还包含"建塔频率"；**所以这不是"只改位置"的单变量**（§6 保留意见 2）。
6. **`[s1hptie]` 收尾行会被 bridge 硬杀丢掉**（本批 8/16 个 A 进程丢了）⇒ 已加"每 25 决策"
   的 `累计:` 行（只在 `TIEBREAK=random` 时打，默认零日志）。主批的数据是**事后**补了这条日志
   之后用 2 局补跑拿到的（§5.3），补跑与主批同 seed 的 `RESULT` 逐字段相同 ⇒ 只加日志不改行为。
