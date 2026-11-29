# 位置标签采集器：加闪电（类 17）支持 —— `--cls` / `--require-castable`

> 2026-11-17 · 代码：`code/my_ai/az_intent/collect_pos_rng_labels.py`（只改这一个文件；**引擎 / `Ant-Game` / pyd 一行没动**）
> 任务：让「重训位置网的闪电通道」成为可能。此前采集器把类**硬编码成建塔（0）**，而规格一直是
> 「建塔 H=16、**闪电 H=32**」（`docs/plan_posnet_retrain_20261115.md` §3.2）⇒ 重训出来的位置网
> **闪电通道（`action_map[17]`）从没训过**（`training_history/pos_rng/chan60_k128.npz` 的 `cls` 全是 0，
> 全是「建塔」行）。本版把类做成参数，默认路径**逐位不变**。

---

## 0. TL;DR

| 读数（`--cls 17 --games 3 --k 16 --cells 6 --workers 2`） | 值 |
|---|---|
| dp 数 | **17**（4 局；候选 6/12/8/3 → 选 4/7/4/2） |
| `n_legal`（合法落点） | **271.0**（17 个 dp 全是 271，min=max=271）⇒ 与「闪电合法格 = 非 VOID 格」一致 |
| `applied` 全 True 的格占比 | **100.00%**（0/102 个格没生效） |
| 「此刻放得出来」的 dp 占比 | **100%**（`--require-castable` 生效） |
| `adv`（npz 字段 = mean_k Δ(hp_us−hp_opp)@16） | 均值 **+1.390**，中位 +1.062，p10 +0.06，p90 +3.54；**90% > 0**、只有 2% == 0 |
| `Δhp_us@32`（= `us32−hold_us32`，父任务口径） | 均值 **+3.278**，中位 +3.00，p10 0，p90 +6.00；**87% > 0**、7% == 0；**没有**整块全 0 的 dp（0/17） |
| 落点分散度 | 102 个 (dp,格) → **去重 72 个格**；每个 dp 内 **6/6 格互不相同**；x 铺满 2–17（15 个取值）、y 铺满 1–18（18 个取值）；同一 dp 内格间最近 hex 距离 1（常相邻，因为 top-4 来自同一条通道） |
| `--cls 0` 回归 | 与旧版 npz **58/58 个数组、1,224,902/1,224,902 个元素逐位相同** |
| `--mode verify --cls 17` | 串行 vs 并行 **440/440 项逐位相同** |

一句话：**闪电标签采出来了、而且是真放出来的**（不是全 0 假标签），建塔路径**没被碰**。

---

## 1. 改了什么（`collect_pos_rng_labels.py`，+286/−70）

### 1.1 `--cls {0,17}`（默认 `0`）

| 位置 | 建塔（`--cls 0`，默认） | 闪电（`--cls 17`） |
|---|---|---|
| 合法格 | `legal_cells(st, pl, 0)` = 33 个高地格里的可建格（实测 mean 31.7） | `legal_cells(st, pl, 17)` = **271 个非 VOID 格** |
| 落子 op | `OperationType.BUILD_TOWER(11)` | `OperationType.USE_LIGHTNING_STORM(21)`（`cls_op()`） |
| posnet 打分通道 | `action_map[0]` | `action_map[17]` |
| npz `cls` 字段 | `0`（与旧版 `np.full(N, 0, int16)` 逐位相同） | `17` |
| 方向/落子自检 | 合法格在「己方高地」通道上=1 且落 BUILD 后塔真在 (x,y) | 高地通道对闪电**无意义**（记 nan）；改为「clone 上放闪电后 `(coins, super_weapon_usage)` 必须变化」 |

**任务构造 / HOLD 基线 / npz `cls` 全部跟着该值走**：`_tasks_for()` 把 `cls` 塞进任务元组，
worker 里 `cls_op(cls)` 决定 op 类型；HOLD 仍是 `act=None`（= **不放这个动作**，两类同构）⇒
CRN 配对口径不变，`Δ` 就是「在这个格放一发闪电」的因果效应。

### 1.2 `--require-castable`（**闪电自动开、建塔忽略**）

dp 过滤按类分开：

* 建塔：`legal_cells(st, pl, 0)` 非空（**与旧版逐位相同的调用顺序**，默认路径不额外调任何东西）；
* 闪电：**额外要求「此刻真的放得出来」**：
  ```python
  class_legal_mask(st, player, "fireable")[17]     # ⟺ weapon_cooldowns[·,1]==0 ∧ coins>=90
  ```
  这两件事由 `my_ai.fireable_features` 从引擎状态算 ⇒ **本脚本没有硬编码 90 / 冷却值**，
  与部署搜索（`sparse_ucb.class_legal_mask`）**同一个门控**。

**为什么必须卡**：闪电的位置层合法格是 271 个非 VOID 格，但**放不出来时**引擎对非法 op 是
**静默丢弃** ⇒ 每条 rollout 都等价于 HOLD、`Δ` 恒 0、`applied` 全 False，整批标签是「全 0 假标签」，
纯粹浪费 rollout。（建塔路径没这个问题：建塔的 `legal_cells` 本身就按钱过滤过。）
顺带：若 `AZAI_BAN_CLASSES` 含 17（`castable()` 走的部署门控会应用禁类），会打印一条显式警告，
否则表现为「一个 dp 都采不到」很难查。

### 1.3 其他跟着改的小地方（都是「按类切换文案/口径」，无行为变化）

* `--mode analyze`：头部类名 + 「方向自检 vs 落子自检」按 npz 的 `cls` 切换；第 4 节注明
  「闪电的格集合与建塔探针不相交，只有 HOLD 可比」。
* `--mode sweep`：类 17 时**跳过**与建塔 pilot 的「同一批 rollout」逐位对拍（动作不同，`d` 必然不同），
  并提示主看 `V2/V3/V4` 三个 `Δhp_us` 通道来定闪电的 H。
* `--mode verify`：跟 `--cls` 走。
* `summary.json` / `dp_meta` 增加 `cls` / `castable`；`meta` 增加 `cls` / `require_castable`。

**明确没做**：没顺带重构、没动 LRU 缓存 / partial 落盘 / 通道扫描逻辑、没改引擎、没新建 pyd。

---

## 2. 验证 A：`--cls 0` 输出与旧版**逐位相同**

方法：把**改动前**的脚本原样另存到同目录（`parents[3]` 仍指仓库根，`import` 不变），
**先在旧代码上跑一遍基线**；改完后用同参数跑新代码（`--cls 0`），再逐数组对拍：

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
# 旧代码（本文件的上一版 1ae7f5d）基线
git show 1ae7f5d:code/my_ai/az_intent/collect_pos_rng_labels.py > `
    code/my_ai/az_intent/_tmp_base_collect_pos_rng.py
& $py -u code/my_ai/az_intent/_tmp_base_collect_pos_rng.py --mode run --games 3 `
    --k 16 --cells 6 --workers 2 --out training_history/pos_rng/cls17_base
# 新代码，显式 --cls 0，同参数
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode run --cls 0 --games 3 `
    --k 16 --cells 6 --workers 2 --out training_history/pos_rng/cls0_regress
# 逐位对拍（shape + dtype + 值；浮点用 equal_nan）
& $py -u _tmp/cmp_posrng_npz.py training_history/pos_rng/cls17_base.npz `
    training_history/pos_rng/cls0_regress.npz
```

读数（两批都是 4 局 × 98 dp × 6 格 × K=16）：

```
字段: 58 vs 58；逐位相同的数组 **58/58**；相同元素 **1224902/1224902**
⇒ ✅ 全数组逐位相同（shape + dtype + 值）
```

覆盖的字段包括 `board/stats/player/head/cls/cell/adv/adv32/advT/adv_z/pos/is_top/cell_yx/
n_legal/coins/hp_start/seed/round/dp_id`、`d{8,16,32,64,T}`、`us*/op*/hold_us*/hold_op*/term*`、
`hold*`、`nr/hold_nr/app_cell`。⇒ **`--cls 0` 与原版是同一条路径**（不是「差不多」）。

第二道独立闸门：同一批的 `--mode analyze` 第 4 节会跟 `probe_value_vs_hp` 的 4 个重叠 dp
逐位对拍 —— 新旧两版都是 `HP@16 / HP@32 / 终局 = 384/384`、`HOLD = 256/256` **全同**
（连「与外部探针是同一批 rollout」这道旧闸门也没被碰）。

---

## 3. 验证 B：`--cls 17` 小样本（真跑，不是只写代码）

```powershell
$env:PYTHONIOENCODING="utf-8"; $env:AZAI_TORCH_THREADS="1"
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode all --cls 17 --games 3 `
    --k 16 --cells 6 --workers 2 --out training_history/pos_rng/light3
```

（`--workers 2` ⇒ 总 3 个进程；CPU 上还有 13 进程的 A/B 在跑，别加 worker。产物在
`training_history/pos_rng/light3.*`，gitignore。）

### 3.1 规模与「放得出来」

```
[scan] seed=9000426 候选=6  → 选 4 个 dp
[scan] seed=9000508 候选=12 → 选 7 个 dp
[scan] seed=9000543 候选=8  → 选 4 个 dp
[scan] seed=9000592 候选=3  → 选 2 个 dp
[out] 行=17 dp=17  rollout=1904  未生效=0
      cls=17  合法格 n_legal 均值=271.0  rollout 中位=12.874 ms
      落子自检: 「此刻可放」的 dp 占比=100.00%；落点真的生效（coins/super_weapon_usage 变化）
                的格占比=100.00%；n_legal=271.0（闪电=非 VOID 格，~271）
```

* **dp=17**（4 局、回合 150–299、`remain≥40`）：闪电的 dp **天然稀疏** —— `coins≥90 ∧ cd==0`
  同时成立的中局决策点，每局只有 3~12 个（对比建塔每局 86~110 个）。
  ⇒ 要采到千级 dp 得**加局数**（或放宽 `--from/--to-round`），别指望 3 局够。
* **`n_legal` 恒 271**：17 个 dp 的合法格数 min=max=271 ⇒ 就是「非 VOID 格」全开放（与 `decoder` 的
  `SUPER_WEAPON` 位置层一致）。`coins` 90~124（都被门控筛过）。
* **`applied` 100%**：102 个格 × K=16 条流，**没有一条**没生效 ⇒ 不再是「全 0 假标签」。
* `run_all` 另有一条**选后复核**：每个 dp 再问一次 `castable()`（`summary.json: castable`）⇒ 17/17 True。

### 3.2 `adv` / `Δhp_us` 分布（**不是 0**）

`adv` = npz 的 `adv` 字段 = `mean_k Δ(hp_us−hp_opp)@16`；父任务口径 `us32−hold_us32` 单列：

| 量 | 均值 | 中位 | p10 | p90 | std | >0 | ==0 |
|---|---|---|---|---|---|---|---|
| `adv` = Δ(us−op)@16（每格均值） | **+1.390** | +1.062 | +0.062 | +3.544 | 1.342 | **90%** | 2% |
| `Δhp_us@32`（每格均值） | **+3.278** | +3.000 | 0.000 | +6.000 | 2.404 | **87%** | 7% |
| `Δhp_us@16`（每格均值） | +1.413 | +1.000 | −1.000 | +4.000 | 1.956 | 65% | 20% |
| `Δhp_us@8`（每格均值） | +0.414 | 0.000 | −1.000 | +2.000 | 1.194 | 36% | **47%** |

* 逐 dp 的 `Δhp_us@32` **格间极差** mean 3.40（min 1.44、max 6.19）；**整块全 0 的 dp = 0/17**
  ⇒ 每一发闪电都真的改变了后续（不是「放了但没效果」）。
* 符号读法：基地血只因「到达」而 −1 ⇒ `Δhp_us > 0` ⇒ **敌方到达变少** = 闪电在那一圈杀掉了敌蚁
  （`--mode sweep` 的 `Δarr_en` 一栏：H=16 时 −1.41 次，H=32 更多）。
* **H=8 时 47% 的格是 0**（一发闪电的价值要到 16+ 回合才体现出来）—— 这是下面「H 要重扫」的直接原因。

### 3.3 落点分散度（不是全挤在同一个格）

```
抽到的 (dp,格) 总数=102；去重后的格数=72（70.6%）
每个 dp 内去重格数: min=6 max=6（6/6 的 dp 占 100%）
同一 dp 内格间 hex 距离: 最近对 min=1、平均最近 1.06；平均两两距离 5.26
去重格的 x 范围 2–17（15 个取值）、y 范围 1–18（18 个取值）
is_top 占 67%（设计 4/6）
pos 分数（通道 17 的原始 logit）: mean −22.84、std 5.57
```

* 72/102 去重、x/y 几乎铺满全图 ⇒ **格是散开的**。
* 同一 dp 内「平均最近距离 = 1.06」说明 top-4 常常是**相邻格**（同一条通道的 argmax 局部最优），
  但 6 个格两两平均距离 5.26 ⇒ 抽样（4 top + 2 随机）确实覆盖了不同区域。真要更散就把 `--cells`
  加大，或对 top 格做「非极大值抑制」——**本版没做**（不顺手重构）。
* ⚠️ 现役 posnet 的 17 通道**没训过**（logit 量级 −23、std 5.6），所以 `is_top` 的 4 格基本是
  「噪声的 argmax」；**别把 `pos` 当闪电先验**。这与建塔那边「先验几乎是平的」是同一类问题的更严重版。

### 3.4 顺带：闪电的 H 该取几（同一份 npz 的 `--mode sweep`，K=16）

| 变体 | 通道@H | ρ50 中位 | ρ≥0.4 占比 | gain_vs8 | σ_bc vs SE/格 | E[Δ] |
|---|---|---|---|---|---|---|
| V1 | Δ(us−op)@16（现基线） | +0.727 | 76% | +1.275 | 0.70 vs 0.44 | +1.39 |
| **V2** | **Δus@16** | **+0.777** | 82% | +1.375 | 0.73 vs 0.34 | +1.41 |
| **V3** | **Δus@32** | +0.770 | **100%** | **+2.360** | **1.26 vs 0.45** | +3.28 |
| V4 | Δus@8 | **+0.500** | 53% | **+0.526** | 0.30 vs 0.21 | +0.41 |
| V5 | Δ(us−0.5·op)@16 | +0.746 | 82% | +1.332 | 0.73 vs 0.37 | +1.40 |
| V6 | Δ(us−op)@32 | +0.686 | 94% | +2.278 | 1.18 vs 0.64 | +3.37 |

* 配对 Δρ（同 dp、同格、同流，只换通道）：`V2−V1 = +0.100`（95% CI [+0.043,+0.104]）⇒ 在闪电上
  「只看敌方到达」也**真的**更好（与建塔的结论同向）。
* **H=8 反而最差**（V4：ρ 0.50 / gain 0.53 / 47% 的格为 0）。直觉「瞬时效果 ⇒ 短视界更好」**不成立**：
  闪电的收益是「少死几次到达」，要到 16~32 回合才累积出来；H=8 太短，一半的格看不到差别。
  ⇒ **闪电的 H 必须重扫，而且现在有实测依据：本批 K=16 / 17 dp 下 H=16~32 更好，H=8 最差。**
  （⚠️ 17 dp × 6 格 × K=16 的小样本，`gain +2.36 HP` 这种**不是已验证的效应量**，只是「通道/视界相对排序」，
  扩规模后要重测。）

### 3.5 串并行逐位对拍（闪电路径）

```powershell
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode verify --cls 17 `
    --verify-dp 9000426,184,1 --verify-k 4 --verify-cells 4 --workers 2 `
    --out training_history/pos_rng/light3_verify
# 逐位比较：440 项（hp/us/op × 5 视界 + term + applied + nr）⇒ 440/440 相同 ✅ 完全一致
```

---

## 4. 闪电标签的注意点（踩坑清单）

1. **别照抄建塔的 H。** 建塔是「持续挡路、越久越值钱」，闪电是**一次性 AoE**（20 点蚁伤 + 半径 3）。
   本批实测 **H=8 最差**（47% 的格 Δ=0），H=16/32 才有信号。规格里写的「闪电 H=32」这次**实测方向一致**，
   但样本小，扩规模后要用 `--mode sweep` 的 K 曲线 + σ 分解重扫一遍。
2. **`castable` 这道门不能省。** 不卡 = 271 个「合法格」采到一整批全 0 标签（引擎静默丢弃非法 op）。
   已在 dp 层筛 + 选后复核，读数 100%/100% 可自查（`summary.json: castable / orient.landed_xy`）。
3. **闪电的 dp 稀疏**：只有「钱够 90 + 冷却 0」的中局点才能采，4 局才 17 个。
   采千级 dp 需要**几十局**，或放宽 `--from-round/--to-round`（但太早钱不够、太晚 `remain` 不够）。
4. **位置语义相反**：建塔「越靠自家越好」；闪电的价值 = **半径 3 内的敌蚁数** ⇒ 落点跟着敌蚁走。
   所以 `pos` 先验、方向自检、甚至「热度图」都不能沿用建塔那一套（本脚本对类 17 已把
   高地/转置自检换成「落子生效」自检）。
5. **现役 posnet 的 17 通道没训过**（logit mean −22.8、std 5.6）⇒ 采出来的 `is_top` 4 格基本是噪声 argmax；
   这也是「为什么要重训闪电通道」的动机本身。
6. **训练时 `cls` 不再是 0**：`train_pos_rollout.py` 的 loader 按行的 `cls` 选 `action_map` 通道，
   闪电行要落进 `action_map[17]`（本次没改 loader，只是把 `cls=17` 写进 npz）。
7. **不要混着训同一批**（计划 §4「类内 per-decision z-score、不混合」）：闪电与建塔的 `adv` 量级不同
   （本批 +3.3 HP vs 建塔 +0.14~0.5 HP），混在一批里做 z-score 会把两边都拉歪。

---

## 5. 复现命令（全部）

```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"; $env:AZAI_TORCH_THREADS = "1"

# ① 闪电小样本（~17 s；dp 稀疏是正常的）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode all --cls 17 --games 3 `
    --k 16 --cells 6 --workers 2 --out training_history/pos_rng/light3
#    → light3.npz / .summary.json / .report.txt / .sweep.txt / .sweep.json / .mem.csv

# ② 闪电的 H 重扫（复用 npz，秒级）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode sweep `
    --out training_history/pos_rng/light3

# ③ 建塔路径回归（默认 --cls 0；与旧版 npz 逐位对拍）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode run --cls 0 --games 3 `
    --k 16 --cells 6 --workers 2 --out training_history/pos_rng/cls0_regress
& $py -u _tmp/cmp_posrng_npz.py training_history/pos_rng/cls17_base.npz `
    training_history/pos_rng/cls0_regress.npz      # 58/58 数组、1224902/1224902 元素相同

# ④ 串并行逐位（闪电）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode verify --cls 17 `
    --verify-dp 9000426,184,1 --verify-k 4 --verify-cells 4 --workers 2 `
    --out training_history/pos_rng/light3_verify
```

产物全部落 `training_history/pos_rng/`（gitignore，不进仓库）；对拍脚本 `_tmp/cmp_posrng_npz.py`
与读数脚本 `_tmp/light3_readings.py` 是一次性工具，没提交。

---

## 6. 下一步（给扩规模那次采集）

1. **扩局数**：闪电 dp 密度约 4 dp/局（4 局 17 个）⇒ 想拿 ~1000 dp 要 ~50–60 局；
   K 保持 32（闪电的 σ_w 只有建塔的 ~1/3，K=32 的 SE 已经够小）。
2. **落点抽样**：`--cells` 可以提到 8~12（合法格 271 个，抽样成本低），并考虑对 top 格做非极大值抑制，
   让 top-4 不总是相邻格（本批平均最近距离 1.06）。
3. **H 重扫**：扩规模后用 `--mode sweep` 看 `V2/V3/V4` 的 K 曲线与 σ_bc/SE，定闪电的主标签视界；
   预期 H=16 或 32（**不是 8**）。
4. **训练**：`train_pos_rollout.py` 按 `cls` 通道落标签 ⇒ 闪电行进 `action_map[17]`；
   按计划 §4 做**类内** z-score，别和建塔混批。
