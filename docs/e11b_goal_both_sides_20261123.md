# E11b / A1b：对称偏置（`seat=-1`）+ `CTRL` 伪目标 —— 设计、自检、起跑、三级判据

> 2026-11-24。**两个用户决定**（本轮的全部动机）：
> ① **偏置要两边都加**（`--goal-bias-seat -1`）：`seat 0` 会让训练数据自相矛盾 —— 偏置不是网络
>    输入，同一局面在不同局里要两种行为 ⇒ 网络只能学折中 ⇒ **偏置变成噪声**。
>    改为 `-1`（两座位同一目标）后，偏置一致地改变"这个局面下该做什么"，网络能学。
> ② **必须能归因**：E11 的 Δ 是"整包干预"（目标 + 父类 + HOLD↑、DOWN↓、闪电↓），无法归因到目标类
>    本身。⇒ 同一 run 里加一种 **`CTRL` 对照束**：权重**只有** `HOLD/DOWN/闪电`，
>    **没有目标项、没有父类项** ⇒ `Δ(真目标) − Δ(CTRL)` 才是"目标类本身"的效应。
>
> 机制先例与读数口径：`docs/e11_goal_bias_20261123.md`（E11：同一套 `goal_bias_rows()` 单一实现 +
> 签名守卫 + 逐局 CSV）、`docs/plan_goal_conditioned_exploration_20261123.md`（B 矩阵/η）。
> 代码：`code/my_ai/az_intent/{ppo_v3_train.py, ppo_v3_collect.py, ppo_v3.py,
> selftest_logit_bonus.py}`；读数：`code/_e11b_group_readout.py`。实现 commit：**`4923dea`**。

**一句话结论**

```
整包干预真实有效（四个干预组 hp_sum 全部低于 none，Δ = −2.62 ~ −4.05），
但减掉 CTRL 共同束后"目标类本身"只剩 UP_MORTAR(9) −1.44 ± 1.27 勉强显著，
UP_QUICK(5) −0.41、UP_SNIPER(8) −0.74 都在噪声内 ⇒ 约 2/3 效应来自 HOLD↑/DOWN↓/闪电↓。
真正的强信号在"行为被拉起来"：HOLD% 47%→95%，且 L2 升级 0→1.27 次/局
（none 组 513 局一次都没升过 ⇒ 策略有这能力但从不自发使用）。
完整读数见 docs/e11b_goal_both_readout_20261123.md
```

---

## 0. 开关（全部默认关 `p=0` ⇒ 整块不执行、逐位不变）

```
--goal-bias-p          0.0          # 每局"设不设目标"的概率（E11b 实验值 **0.6**）
--goal-bias-seat       0            # 0/1 = 只给该座位；**-1 = 两座位用同一个目标**（E11b 用 -1）
--goal-bias-table      ""           # B 矩阵表 JSON
--goal-bias-pool       "5,9,8"      # 目标池（**均匀**抽）；可写 **CTRL**（伪目标）
--goal-bias-ctrl-eta   10.8         # **CTRL 伪目标**的 η（新增）
```

### 0.1 `CTRL` 伪目标（本轮新增的可归因对照）

```
weights(CTRL) = {23 HOLD: +0.6, 16 DOWNGRADE: -0.7, 17 LIGHTNING: -0.7}     # 没有目标项/父类项
η(CTRL)       = --goal-bias-ctrl-eta（默认 10.8）
实际加到 logits = η·w/‖w‖,  ‖w‖ = 1.1575836902790224
              ⇒ HOLD(23) **+5.597867**, DOWN(16) **−6.530845**, 闪电(17) **−6.530845**
              ⇒ 目标(—) = 0, 父类(—) = 0                （这两项**不存在**）
```

与真目标的**唯一差别**就是"目标项 + 父类项"：

| 束 | 目标类 | 父类 | HOLD(23) | DOWN(16) | 闪电(17) |
|---|---|---|---|---|---|
| 目标 5 UP_QUICK | **+7.0602** | — | +4.2361 | −4.9421 | −4.9421 |
| 目标 9 UP_MORTAR | **+7.0602** | — | +4.2361 | −4.9421 | −4.9421 |
| 目标 8 UP_SNIPER | **+7.2227** | **+7.2227**（5） | +4.3336 | −5.0559 | −5.0559 |
| **CTRL** | 0 | 0 | **+5.5979** | **−6.5308** | **−6.5308** |

⚠️ **一个必须说明的口径细节**：CTRL 的 ‖w‖ 更小（1.1576 vs 1.5297），所以**同样 η=10.8** 下
它的三项幅值是真实列的 **1.3215 倍**（5.5979/4.2361 = 6.5308/4.9421 = 1.3215）。
本轮**按用户指定**用 η=10.8；若要三项**幅值匹配**，应取
`--goal-bias-ctrl-eta = 7.0602·1.1576 ≈ **8.17**`。
读法影响：CTRL 在共同三项上**过剂量** ⇒ `Δ(真目标) − Δ(CTRL)` 对"目标类本身"是**偏保守**的
（若共同三项有害，CTRL 受害更多 ⇒ 目标看起来更好；若共同三项有利，则相反）——所以本轮的
组间差**不能单独当结论**，要连同"三项过剂量 1.32×"一起读（§6 的"两条口径"）。

### 0.2 `seat=-1` 的语义（本轮要**证明**的那一条）

```
每局（RNG 由 (seed, game_id) 派生 ⇒ 可复现、与进程数/调度顺序无关）：
  u ~ U(0,1)；u < p ⇒ 从 pool 里**均匀**抽一个目标 j —— **一局只抽一次**
  seat=-1 ⇒ **两个座位共用这一行向量**（不是"各抽一个"）⇒ 同一局面在两座位是同一个目标
  seat=0/1 ⇒ 只给该座位加 ⇒ 同一局天然 A/B（E11 的口径）
```
证据两条：① 代码只有一处 `pick[gid] = goal`（一局一个值，`draw()`），`seat` 只在
`subset_bias_rows()` 里做**行屏蔽**（`seat>=0` 才屏蔽）；② 实测见 §2(e)：同一局两座位的
偏置向量**逐位相同**、不同/为零的局 = **0**。

### 0.3 每组局数（本轮新增的读数）

`train.jsonl` 每 iter 多两个键（只在 `p>0` 时出现，`p=0` 时键集合不变）：

| 键 | 内容 |
|---|---|
| `goal_bias_group_cnt` | `{"none": n, "5": n, "9": n, "8": n, "CTRL": n}` —— **每组的局数**（第二级判据的分母）|
| `goal_bias_ctrl_cnt` | 本 iter `CTRL` 局数（与 `goal_bias_goal_cnt`（24 类）分开，避免伪目标污染类直方图）|

`goal_bias_games.csv` 增 3 列**每局机制读数**（只读）：`upg_l2`、`upg_sniper`（`2:23`
QUICK→SNIPER）、`hold_pct`。`goal_cls` 列区分四组：`5/9/8`、**`-1`（`goal_name=CTRL`）**、空（`none`）；
CTRL 行的 `lg_target/lg_parent` **留空**（不是 0 —— 0 会撒谎说"加了 0"）。

---

## 1. 自检①：`p = 0` 逐位不变（改前 `3fd0ee4` vs 改后 `4923dea` 工作区）

两条命令只差改后多传了 `--goal-bias-p 0 --goal-bias-seat -1 --goal-bias-pool 5,9,8,CTRL
--goal-bias-table ... --goal-bias-ctrl-eta 10.8`（即**把 E11b 的全部开关都传上、只把 p 置 0**）：

```bash
bash code/run_logged.sh e11b_selftest_before env AZAI_PPO_V3_POS_MAX_MS=1500 $P \
  code/my_ai/az_intent/ppo_v3_train.py --arch small --pos-source s1hp --head-mlp 64 \
  --critic vsep --aux-lambda 0 --iters 1 --games-per-iter 8 --workers 4 --gamma 0.98 \
  --minibatch 4096 --ckpt-every 10 --seed 0 --device cuda --buffer-mode copy \
  --save-buffer training_history/_e11b_selftest_before/buf.pt \
  --out-dir training_history/_e11b_selftest_before              # rc=0, 54 s
# 改后：+ 上面那串 goal-bias 开关（p=0），--out-dir .../_e11b_selftest_after   # rc=0, 51 s
$P code/my_ai/az_intent/selftest_logit_bonus.py cmp-run \
  --a training_history/_e11b_selftest_before --b training_history/_e11b_selftest_after
```

| 比较项 | 结果 |
|---|---|
| buffer 行数 | 4016 vs 4016 |
| buffer **11 列**（board/stats/player/seat/macro_id/avail_mask/logp_old/reward/round/game_id/q_center）| **11/11 逐位相同**（dtype/shape/`np.array_equal` 全过）|
| `iter0001.pt` 的 `policy_state` | **18 个张量，逐位不同 0 个** |
| `train.jsonl` 共有训练数值字段 | 比较 **103** 个，**不同 0 个** |
| `train.jsonl` 键集合 | **两侧完全相同**（`p=0` ⇒ 不建控制器 ⇒ `goal_bias_group_cnt` 等新键一个都不出现）|

```
结论：✅ 全部逐位相同（新增的 CTRL / 每组局数 / 3 个 CSV 列在 p=0 时一行都不执行）
```

---

## 2. 自检②：`p=1.0` 的 on-policy 一致 + **座位对称性**

```bash
$P code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --mode goal \
  --ckpt training_history/_e11b_selftest_before/iter0001.pt \
  --p 1.0 --pool 5,9,8,CTRL --seat -1 --games 2
```

单进程 / CPU / 真 ckpt；`p=1.0` ⇒ 两局都被偏置（`{0: 8, 1: 'CTRL'}`）：

| 检验 | 结果 |
|---|---|
| 逐局目标 | `{0: 8 (UP_SNIPER), 1: 'CTRL'}` |
| **实测每局加上的 logits** | 目标 8：`目标(8)=+7.2227 父类(5)=+7.2227 HOLD=+4.3336 DOWN=−5.0559 闪=−5.0559`<br>**CTRL**：`目标(—)=+0.0000 父类(—)=+0.0000 HOLD=+5.5979 DOWN=−6.5308 闪=−6.5308` |
| (a) `goal_bias_rows` 整块 vs 逐行切片 | **`array_equal = True`** |
| (b) 逐行 batch=1 + 同一份逐局偏置重算 vs `logp_old` | **`max|Δlogp| = 0.000e+00`**（926 个决策）|
| (c) **去掉偏置**重算（证明偏置真被用上）| `max|Δ| = 4.778e+00`；mean 1.71；p99 3.07 |
| (d) batch=N 重算（update 的真实形状）| 4.77e-07（= 改动前就有的卷积 batch 差异，1–2 ulp）|
| **(e) 座位对称性** | 2/2 局被偏置；**两座位向量不同/为零的局 = 0**；`seat 0` 463 决策 `max|Δlogp| = 0.000e+00`，`seat 1` 463 决策 **同样 0.000e+00** ⇒ 同一局两座位**字面上**用了同一条偏置 |
| 偏置读数（只看可用项）| max **+7.223** / min **−6.531**；有任一可用项偏置 >1 logit 的行 = **100%**（`seat=-1` ⇒ 两座位都加，不再是 E11 的 50%）|

```
结论：✅ on-policy 一致（a/b/e 逐位；c 证明偏置生效；d 只有既有的 1-ulp）＋ 两座位目标相同
```

**40-iter 真跑的独立复核**（每 iter 的闸门，见 §5③）：全 40 iter 的 `ratio_dev_max_epoch0` 最大值 =
**1.669e-06**（阈值 <1e-5，40/40 iter 全过）⇒ 每一 iter 的 `logp_old` 与 update 侧重算的 logp 同源。

---

## 3. 起跑证据（门禁 + 现场 + banner）

```
2026-11-24 22:40 起臂前现场（4 条门禁）：
  python 进程数 = 2（≤6 ✓）：`send_videos.py`(18828)、`dash.py`(40356)（都不是训练）
  bash.exe（驱动）= 0 个 ✓
  nvidia-smi：0 MiB / 8151 MiB、利用率 0 %、计算进程 = 无 ✓
  可用内存 16.8 GB / 31.2 GB ✓
  引擎初始 HP 实测 = [50, 50]（`make_facade(123)` ⇒ 双方基地各 50 ⇒ 开局 hp0+hp1 = 100）
```

```
[run_logged] name=e11b_goal_both  commit=4923dea  dirty_tracked=3  untracked=369
[train] **A1：目标条件探索 p=0.6 seat=-1 pool=[5, 9, 8, 'CTRL']**（…seat<0 ⇒ **两座位都用同一个目标**
        （一局只抽一次 ⇒ 两座位目标相同）… 表=code/test_match/goal_bias_table_a1.json
        hash=bca6340c09af 列数=13 …）
[train]   A1 目标 5:UP_QUICK  η=10.8 ‖v‖=1.5297 ⇒ 目标(5)=+7.060 父类(—)=+0.000 HOLD(23)=+4.236 DOWN(16)=-4.942 闪(17)=-4.942
[train]   A1 目标 8:UP_SNIPER η=13.2 ‖v‖=1.8276 ⇒ 目标(8)=+7.223 父类(5)=+7.223 HOLD(23)=+4.334 DOWN(16)=-5.056 闪(17)=-5.056
[train]   A1 目标 9:UP_MORTAR η=10.8 ‖v‖=1.5297 ⇒ 目标(9)=+7.060 父类(—)=+0.000 HOLD(23)=+4.236 DOWN(16)=-4.942 闪(17)=-4.942
[train]   A1 CTRL（**伪目标**：无目标项/父类项）η=10.8 ‖v‖=1.1576 ⇒ 目标(—)=+0.000 父类(—)=+0.000
          HOLD(23)=+5.598 DOWN(16)=-6.531 闪(17)=-6.531 | 全表 23:+0.60 16:-0.70 17:-0.70
          | ⇒ `Δ(真目标) − Δ(CTRL)` = 目标类本身的效应
[collect] ResidentPool: workers=8（python 进程 3 个，预算 13）建池 4.6s
```

* 起臂命令（**一条**，没有第二个 detach 的等待脚本）：

```bash
bash code/run_logged.sh e11b_goal_both env AZAI_PPO_V3_POS_MAX_MS=1500 \
  D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 \
  --ckpt-every 10 --seed 0 --device cuda \
  --goal-bias-p 0.6 --goal-bias-seat -1 \
  --goal-bias-pool 5,9,8,CTRL --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e11b_goal_both_sides
```

* **iter 0 的实测目标分布**：`本 iter 目标局 20/32 = 62.5% | 分布 5:UP_QUICK×6 9:UP_MORTAR×3
  8:UP_SNIPER×7 CTRL×4 | **每组局数** none×12 5×6 9×3 8×7 CTRL×4 | n_avail(L2)=195`
  ⇒ 组读数从一开始就能用；`p=0.6` 下每组期望 ≈ 32×0.15 ≈ 4.8 局/iter（40 iter ≈ 190 局/组）。

* **起止 / 用时 / 路径**（实测）：`training_history/runs/20261124_224058_e11b_goal_both`，commit `4923dea`，
  **22:40:58 → 23:48:25，4047 s（67.4 min）**，产物写在 `training_history/ppo_v3_e11b_goal_both_sides/`
  （`summary.json` / `train.jsonl` 40 行 / `goal_bias_games.csv` 1280 局 / `goal_bias_classes.csv` 960 行 /
  `iter0010,0020,0030,0040.pt`）。**40/40 iter 全部跑完**，957472 决策。
  ⚠️ `meta.txt` 记的 `exit_code: 1` 是**进程收尾阶段的返回值**，不是训练中途崩溃
  （summary 与末尾 ckpt 都完整写出，日志末尾无 traceback）。
* 实际每组局数（40 iter 合计）：`none 513 / 5 193 / 9 209 / 8 177 / CTRL 188` = 1280 ✓
