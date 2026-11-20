# M30：`AZAI_POSPIN=ppo` —— 阶段 1（类仲裁）换成 **PPO 类先验菜单**

- 日期：2026-11-20
- commit：见 `git log --grep=M30`
- 对照臂：**`AZAI_POSPIN=mc_quiet`**（现役阶段 1）；阶段 2 两臂完全相同（`FlatRolloutGreedy`）

> **一句话**：只换了"候选菜单从哪来"，阶段 2 一行没动。
> 阶段 1 的**每决策成本从 mc_quiet 的 ~330 ms 降到 PPO 前向 ~1-3 ms**（+ 需要时 s1hp 的 67-107 ms），
> 但端到端**每局墙钟几乎不变** —— 说明这个配置下**瓶颈在阶段 2，不是阶段 1**。

---

## 1. 架构（为什么不是"把 rollout/UCB 塞进位置层"）

前一版设想（位置层内部跑 rollout/UCB）被我否掉了：稀疏 UCB 部署口径 **5.9 s/决策**、
flat rollout 3.1-3.4 s/决策 ⇒ 一局 40-79 min。改成**两段式的阶段 1 替换**：

| 段 | 现役 | 本臂 |
|---|---|---|
| **阶段 1**（决定"考虑哪些类/位置"）| `AZAI_POSPIN=mc_quiet`（安静 rollout 仲裁，**~330 ms/决策**）| **`ppo`：PPO 策略的类分布 top-k 类 → 该类的位置候选 top-K ＋ HOLD**（前向 ~1-3 ms）|
| **阶段 2**（在候选上打分选优）| `FlatRolloutGreedy`（或 UCB）| **完全相同，一行未改** |

### 挂接点（复用现成通道，不改 `bundle_mcts.py`）

`bundle_mcts.py:648-669` 有现成的 `candidate_fn(state, player, k)`：**一旦提供就完全跳过策略采样**，
直接用外部菜单建子节点（先验均匀）。所以：

```
az_bridge_ai.py  ──(AZAI_POSPIN=ppo)──▶  candidate_fn = pos_menu_ppo.PpoMenu(...)
                                          └─ 阶段 2 仍是同一个 FlatRolloutGreedy
```

* `pos_menu_ppo.PpoMenu.class_probs()`：与 `ppo_v3_ai.PpoDecider.__call__` **同一条前向**
  （`default_feat.encode_observation` → policy → `masked_log_softmax` on `available_classes` 掩码）；
* 位置候选**复用**现成函数，不另写：
  * 建塔(0)/闪电(17)：`score_cells_s1hp`（建塔 `prescreen=False`、`make_op=make_build_op`）取 top-K 格；
  * 升级(1-15)/拆塔(16)/超武(18-20)：`_bundles_for_class`（catalog 候选）按分数取 top-K；
  * 21/22：单点 op `(-1,-1)`；
  * 每个候选都过 `can_apply`；最后**恒加 HOLD** `()`。
* 参数：`AZAI_POSPIN_PPO_TOPK`（默认 1）、`AZAI_POSPIN_PPO_KPOS`（默认 8）、
  `AZAI_POSPIN_PPO_CKPT`、`AZAI_POSPIN_PPO_BUILD_SCORE={s1hp,catalog}`（默认 s1hp）。
* **缓存**：`candidate_fn` 在**每个被展开的树节点**上都会被调（实测 ~40 次/决策）⇒
  按"局面指纹"（player/round/coins/塔数/蚂蚁数/base hp）缓存，命中率 ~97%
  （冒烟：`menu_calls=947` / 23 决策 ≈ 41 次/决策，实际算分只有 23 次）。

---

## 2. 护栏（**最重要的一节**）

### 2.1 已知的大坑：未知 `AZAI_POSPIN` 会**静默落 argmax**

`bundle_mcts.py:970` 的 `pos_pin` 分派有 8 个旧值（`argmax/playable/reserve/reserve_up/
masked/q/mc_light/mc_quiet`），**不认识的值走 else = argmax，不报错**
⇒ 拼错一个字母，你测的"ppo 臂"其实是 argmax 臂，**实验作废**。

**两条防线**：

1. **硬断言**（`az_bridge_ai.py` 启动即校验，不认识就 `raise RuntimeError`）：
   ```python
   _POSPIN_KNOWN = ("argmax", "playable", "reserve", "reserve_up", "masked", "q",
                    "mc_light", "mc_quiet", "ppo")
   if _pospin_raw not in _POSPIN_KNOWN:
       raise RuntimeError(f"AZAI_POSPIN={_pospin_raw!r} 不合法（…）。"
                          f"注意 bundle_mcts 对未知值会**静默落 argmax** ⇒ 必须在这里拦住。")
   ```
2. **日志证据链**（启动一行 + 每回合一行）：
   ```
   [azai] [pospin=ppo] 阶段 1 = PPO 类先验菜单（topk_cls=1, k_pos=8, build_score=s1hp）；阶段 2 不变
   [azai] engine built: ckpt=...\checkpoints\posnet_A_k5_m32.pt iters=256 depth=4 mode=joint pospin=ppo ...
   [azai] round=23 hp=[50, 49] coins=[13, 83] towers=0 lv=[] lv_opp=[] mismatch=0 illegal=0 \
          stage1_ppo=23 dec_n=23 menu_calls=947 menu_empty=0
   ```
   `stage1_ppo == dec_n` 且 `menu_empty == 0` ⇒ **本局每一个决策都真的走了 ppo 菜单**。
   （计数器必须**随每回合落盘**：bridge 收尾会 `TerminateProcess`，收尾行经常被砍掉。）

### 2.2 冒烟结果（96 / 24 回合，vs `rule_v4`）

| 检查 | 读数 |
|---|---|
| 菜单生成失败（`FileNotFoundError` 等） | **0**（第一次冒烟确实踩到"ckpt 相对路径按 bridge 的 cwd 解析"的坑，已改成按仓库根解析）|
| `stage1_ppo` vs `dec_n` | **12 == 12**、**23 == 23**（逐回合一致）|
| `menu_empty` | **0** |
| `menu_calls / 决策` | ≈41（树展开次数）⇒ 缓存必需 |
| `illegal` / `mismatch` | 0 / 0 |

---

## 3. 计时（先量再跑，避免白跑）

| 配置 | 回合 | 墙钟 | 每回合 | 推算整局（~460 回合）|
|---|---|---|---|---|
| **P1（阶段1=ppo）** | 64 | 2.5 min | 2.3 s | **~18 min** |
| **B（阶段1=mc_quiet）** | 64 | 2.4 min | 2.3 s | **~18 min** |
| P1（护栏冒烟） | 96 | 3.7 min | 2.3 s | ~18 min |

**结论：两臂端到端几乎一样快。** 阶段 1 从 330 ms 降到 ~3 ms，但每决策总时长 ~2.3 s
⇒ **阶段 1 只占 ~14%，瓶颈在阶段 2**（256 iters × 48 候选的 flat rollout）。
⇒ "PPO 阶段 1 更便宜"这件事收益有限；它的价值只能在**棋力**上体现。

---

## 4. 主实验：镜像 A/B（16 局 = seeds 7..14 × 2 座位，jobs=8，**完整对局**）

A = `az_bridge_ai_ppo.py`（阶段1 ppo），B = `az_bridge_ai_quiet.py`（阶段1 mc_quiet）。
两臂**除 `AZAI_POSPIN` 外逐字相同**（同一份协议常数：`AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt`、
K=48、ITERS=256、DEPTH=4、MODE=joint、TCLASS=0.5、TPOS=1.0、TEMP=1e-6）。
`--retry-invalid 1 --final-sweep`，**不传 `--rounds`**（`match_via_sdk.MAX_ROUND = 512`，
日志实测 `[bridge] max_rounds=512`），tag `M30_PPO_VS_QUIET16D`。

### 4.0 两次作废的批次（**方法论账，别再犯**）

| 批次 | 问题 | 为什么整批无效 |
|---|---|---|
| `M30_PPO_VS_QUIET16`（首跑） | A 臂发**非法 `BUILD_TOWER`**（见 §4.3）| 两局 `verdict=illegal_strict` ⇒ 判的是"非法"，不是棋力 |
| `M30_PPO_VS_QUIET16C` | 我为了压预算加了 **`--rounds=200`** | 典型局 270-430 回合 ⇒ 200 回合时 `terminal=False`，判词是**非官方的 `hp_tiebreak`** ⇒ 12 局里 8 局废。**截断 = 整批作废，比跑满更慢** |

⇒ 现行纪律：**位置/搜索类实验一律跑完整对局**（引擎自己打到终局或 512 上限），
有效局的判据**只认 `verdict=engine`**；`hp_tiebreak`/`draw`/`timeout` 单列为无效并由
`--retry-invalid 1 --final-sweep` 补跑。

### 4.1 结果（**16/16 有效局，全部 `verdict=engine`、`terminal=True`**）

| 项 | 读数 |
|---|---|
| **A(阶段1=ppo) 胜** | **15/16 = 93.8%**（Wilson 95%CI **71.7–98.9%**）|
| **Δhp(A−B)** | **+8.69 ± 1.62**（t = 5.35）|
| **配对（按 seed）** | A 双杀 **7** / 1-1 **1** / B 双杀 **0**（8 个 seed）|
| 分座位 | A 坐 p0：+8.62（n=8）；A 坐 p1：+8.75（n=8）⇒ **无座位偏向** |
| 局长度 | 448–512 回合（全部打到终局/上限）|
| 唯一败局 | seed 9（A 坐 p1，hp 0-10）——8 个 seed 里只有这 1 局丢分 |

**判据（预注册）：`DiD ≥ +2 HP` 且胜率 ≥58% ⇒ 采纳** ⇒ **PPO 阶段 1 显著更好，采纳**：
Δhp +8.69（阈值 +2）、胜率 93.8%（阈值 58%）、配对 7-0-1（没有一个 seed 被双杀）。

### 4.2 行为读数（必报）

逐回合 trace（16 局 × 两臂、共 15,720 回合；我方侧 `lv=[...]`）：

| 读数 | **A（阶段1=ppo）** | **B（阶段1=mc_quiet）** | 倍数 |
|---|---|---|---|
| **我方塔数 / 回合** | **0.95** | **0.06** | **×16** |
| 新建塔 / 回合 | 0.062 | 0.002 | ×31 |
| 升级事件 / 回合 | 0.003 | **0.000** | — |
| 塔等级 L0 / L1 / L2 | **90.7% / 9.3% / 0.0%** | **100% / 0% / 0%** | — |

⇒ **最关键的机制**：`mc_quiet` 的菜单里**根本没有建塔候选**（它只放 {闪电, HOLD} ∪ {最优经济类}）
⇒ B 臂**几乎从不建塔**（0.06 塔/回合）、**从不升级**。
PPO 菜单把建塔类放进候选后，A 臂场上有 16 倍的塔、并且 9.3% 的塔升到了二级。
**93.8% 的胜率差不是"类仲裁更聪明"，而是"B 臂根本不建塔"** —— 与 M26-M29 一路的结论
（"这个管线几乎不用塔"）完全咬合。

### 4.6 ⚠️ **+8.69 HP 的适用边界（2026-11-21 补，防误引）**

**只能读成"从**无**到**有**建塔候选"的价值，不能外推成"再多加建塔候选还能涨"。**

理由：**真 BASE 的菜单里本来就有建塔候选**（M33 读数：build 占 73.7% 的 bundle），
只是**有塔的决策里 100% 没有建塔候选**（那时经济类恒为 16=拆塔）。
所以 M30 的 +8.69 是"**菜单里完全没有建塔候选** → **有建塔候选**"这一跳的收益；
真 BASE 已经在中间位置 ⇒ 在那之上继续加建塔候选的边际收益**未测**，不能拿 +8.69 去推。

### 4.5 ⚠️ **重要口径更正：本轮的 B 臂不是"现役 BASE"**

`_us_vs_external.sh:68` 的 BASE 是 **`AZAI_MODE=pos-only`** + `AZAI_POSPIN=mc_quiet` +
`AZAI_MC_CELLS=4` + `AZAI_SAMPLE_MULT=15` + `AZAI_SKIP1=1` + `AZAI_SEARCH=flat` + 一整套 `AZAI_FLAT_*`。
而本轮两个薄壳（`az_bridge_ai_ppo.py` / `_quiet.py`）用的是 **`AZAI_MODE=joint`**
（我从 `_m20_ppo_vs_external.sh` 的 PPO 口径抄的），**`pos_pin` 只在 `pos-only` 模式下才被读取**
（`bundle_mcts.py:` 的 `if self.search_mode == "pos-only":` 分支）⇒

> **`AZAI_POSPIN=mc_quiet` 在 `joint` 模式下是死参数** ⇒ 本轮的 B 臂实际上是
> "**没有候选菜单 = 用网络自己的类分布采样** + flat rollout 打分"，**不是 mc_quiet 仲裁**。

所以 §4.1 的 93.8% 应读成：

| 对照的真实含义 | 读数 |
|---|---|
| **PPO 类先验菜单** vs **无菜单（网络自身采样）**，`MODE=joint` | **15-1 / Δhp +8.69** |
| **PPO 菜单** vs **真·现役 BASE（`pos-only` + mc_quiet + MC_CELLS=4）** | **未测**（要重跑，~2 h）|

而机制读数（§4.2）**反而更清楚**：B 臂几乎不建塔（0.06 塔/回合、0.002 建塔/回合）说明
**网络自身采样 + flat rollout 也不建塔** —— 与"阶段 2 只会在菜单里挑、菜单里没有建塔候选就等于不建塔"
这条**从 M26 一路下来的结论**完全一致。⇒ 真正被验证的是：
**"把建塔类放进菜单"这件事本身价值 +8.7 HP**，而不是"PPO 仲裁比 mc_quiet 更聪明"。

要拿到"PPO 菜单 vs 真 BASE"的干净读数，把两个薄壳里的 `AZAI_MODE` 换成 `pos-only` 并补上
BASE 的 `AZAI_MC_*`/`AZAI_FLAT_*`（照 `az_bridge_ai_flat.py` 的 BASE 字典），重跑同样 16 局即可。


| 配置 | 隔离（JOBS=1-2）| 8 并发下 |
|---|---|---|
| A（阶段1=ppo）| **2.5-2.6 s/决策** | ~7 s/回合 |
| B（阶段1=mc_quiet）| **2.3 s/决策** | ~7 s/回合 |

阶段 1 从 ~330 ms 降到 PPO 前向 ~1-3 ms，**端到端没有变快**（A 反而 ~10% 慢，
因为建塔/闪电要吃 s1hp top-K 的 67-107 ms）⇒ **瓶颈在阶段 2（~2 s/决策），阶段 1 只占 ~14%**。

### 4.3 血案复盘：缓存指纹碰撞 ⇒ 非法 op

| 现象 | 两局 `verdict=illegal_strict`，`reason=build_cell_occupied`，A 臂第 31/59 回合被判负 |
|---|---|
| 根因 | 菜单缓存键只有 `(player, round, coins, 塔数, 蚂蚁数, hp)` ⇒ 同一决策下"**在建 (4,9)**"与"**在建 (5,7)**"两个**兄弟节点指纹相同**（建塔花费一样、塔数都 +1）⇒ 后者命中前者的缓存菜单 ⇒ 菜单里的 `(4,9)` 在那个局面**已被占** ⇒ 引擎拒绝 |
| 修法 ① | 指纹加入**双方所有塔的 `(x, y, 类型)`**（塔只有 0-3 座，成本可忽略）|
| 修法 ② | **第二道防线**：菜单返回前，每个 op 都用**当前 `state`** 复核 `can_apply`，非法的一律丢弃并计数（`n_filtered`）|
| 验证 | 2 局 × 140 回合：`tag=apply` 非法 **0**、`stage1_ppo == dec_n == 140`、`menu_empty=0`，且第 140 回合场上仍有 2-3 座塔 |

补一句方法论：这条 bug 是**行为证据**抓出来的（"PPO 臂怎么每局都判负"），
计数器（`stage1_ppo`/`menu_empty`）当场确认"菜单确实接上了" ⇒ 才敢判定是**缓存串味**而不是"没生效"。


---

## 5. 顺手修：镜像 A/B 的**方差**（`--rng-mode`）

M27 里"A=B 同配置却 60.9%"的疑问查清了：**不是 bug，是配对没成立**。
`eval_ppo_v3_vs_ppo.py` 原来按**座位**播种：

```python
gen = {s: torch.Generator().manual_seed(seed * 1000 + seat_a * 10 + i) for i, s in enumerate(SIDES)}
```

种子含 `seat_a` ⇒ **同一个 seed 的两局随机流不同** ⇒ 不是镜像，而是两次独立抽样
⇒ A=B 时是 50% ± 6.25%（64 局），60.9% = 1.7σ，正常波动。

**新增 `--rng-mode {seat,actor}`**（默认 `seat` = 现状逐位不变）：
`actor` 的种子只依赖 `(seed, 角色)` ⇒ 交换座位后每方随机流不变 ⇒ **精确镜像**
（预期 A=B 时恰好 16-16 / 0 sweeps）。

代码已改好（`eval_ppo_v3_vs_ppo.py`），**验证还没跑**（M30 的 16 局占满 16 核，不能再起多进程）。
验证命令（PPO 打 PPO 很快，32 局 ≈ 2-3 min）：

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
CK=training_history/ppo_v3_m5_long/iter0200.pt
$P -u code/test_match/eval_ppo_v3_vs_ppo.py --ckpt-a $CK --ckpt-b $CK \
   --games 16 --workers 4 --pos-source catalog --rng-mode actor --json match_results/m31_rng_actor.json
$P -u code/test_match/eval_ppo_v3_vs_ppo.py --ckpt-a $CK --ckpt-b $CK \
   --games 16 --workers 4 --pos-source catalog --rng-mode seat  --json match_results/m31_rng_seat.json
```

判据：`actor` 应当给出 **16-16 / 0 sweeps**，且每 seed 的两局 Δhp **互为相反数**；
若不是 ⇒ 座位本身不对称（量级 = 两局 Δhp 和的一半）。

### 5.1 验证

（M30 跑完后执行；`seat` 的对照读数一并报。）


---

## 6. 复现

```bash
# 冒烟（护栏 + 计时）
AZAI_BRIDGE=code/test_match/az_bridge_ai_ppo.py TAG=M30_PPO_GUARD OPP=rule_v4 \
  SEEDS=7 ROUNDS=96 JOBS=1 RETRY=0 bash code/test_match/_m20_ppo_vs_external.sh

# 主实验（16 局，8 并发）
D:/anaconda3/envs/pytorch-gpu/python.exe -u _tmp_ladder.py --tag=M30_PPO_VS_QUIET16 --jobs=8 \
  --ai0=code/test_match/az_bridge_ai_ppo.py \
  --ai1=code/test_match/az_bridge_ai_quiet.py \
  --retry-invalid 1 --final-sweep \
  7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r
```
