# 对局内对比「升 SNIPER」vs「升 QUICK_PLUS」——用**部署侧类 logit 偏置**（2026-11-27/28）

> 任务书（父会话 2026-11-28 改版）：不要"硬 override + 硬 mask"，改成**训练同款干预**——
> 只在**部署侧 AI** 的类 logit 上加增量（`AZAI_LOGIT_BIAS="类号:增量,..."`），屏蔽类也用
> "巨大负偏置"表达（`AZAI_MASK_CLASSES`）；位置层必须是 **s1hp**（与训练一致）。
> A = 偏 SNIPER（类 8）、B = 偏 QUICK_PLUS（类 6），**同一 ckpt / 同一 seed 集 / 成对座位**。
>
> 本文 = 计划 + 实现 + **证据** + 冒烟结果 + **阻塞点** + 我试过的其它配置 + 结论。
> **⚠️ 结论是"停手报父会话"：开关本身全部验收通过，但 SNIPER/QUICK_PLUS 在部署镜像里
> 构造性不可达 ⇒ 这个对比在当前配置下测不出来（证据见 §6/§7）。**

---

## §0 摘要（六条）

1. **开关做完了，默认关，并**证明**默认逐位不变**：`AZAI_LOGIT_BIAS` 不设时，改动前后
   逐决策 JSONL **逐字段全等**（40 回合 × 2 侧，`{dec,round,seat,cls,navail,op}`），RESULT 也全等（§3）。
2. **偏置加在"logits 已算出、`masked_log_softmax` 之前"**，且**只加在本决策可用的类上**
   （可用集来自现成的 `ppo_v3_pos.available_classes()`）⇒ 不可用的类照旧被掩成 `−inf`，
   偏置**不可能**把非法类变成可选的（§2）。
3. **偏置真生效**（不是"配了不生效"）：每局打印 `forced_bias=<生效决策数>` 与"每类可用/被选"；
   实测类 13 可用 69 次 / 被选 0 次（它被 `−15` 压死）；把 `23`（HOLD）加到 `+9` 后 HOLD 比例
   **60% → 97%**（`1351/1396`）⇒ 通道确实接到了 logits 上（§5）。
4. **冒烟 8 局（E34c/iter0080，s1hp，512 回合）**：两臂各 3950 个决策，
   **真·L2 类被选 = 0**、**类 8/6 可用决策数 = 0/0**、`coins ≥ 200` 占比 **0.00%**、
   金币 p90 **111**、峰值 **165**；而且 **4/4 个 seed 在 A/B 换座位后产出完全相同的对局**
   ⇒ **A 与 B 逐决策等价**（Δhp=+0.00 ± 3.55、A 胜 4/8 是"空实验"的必然结果，不是"打平"）（§6）。
5. **根因**：`LEVEL3_TOWER_UPGRADE_COST = 200`（`Ant-Game/SDK/utils/constants.py:219`），
   而"部署镜像自对弈"的金币分布根本到不了 200 —— 我在 **≈2.2 万个决策点**里一次都没见到
   「coins≥200 ∧ 有 QUICK 塔」这个交集（§7）。同一份训练流水给出对照：**无偏置局 0/1463 局有 L2**，
   有偏置（目标=UP_SNIPER）局 **1.27 L2/局** —— 但训练那套偏置是"目标 + **父类 5** + **HOLD +0.6**"
   五元组（`goal_bias_table_a1_eta2x.json`），不是"只抬 8、压别人"（§7.2）。
6. **需要父会话决策的点**（§10）：① 接受 null 并留档；② 复刻训练的整包偏置（需发明"别退化成纯 HOLD"的项）；
   ③ 把对比改成可测的**一级线**（5 vs 9，可用率 ~13%）；④ 硬跑 64 局照报 null。

---

## §1 计划（做之前写的，防止事后凑口径）

| 项 | 决定 | 为什么 |
|---|---|---|
| 开关 | `AZAI_LOGIT_BIAS="8:+15,6:-15,..."` | 任务书指定；`类号:增量`，逗号/分号分隔 |
| 屏蔽 | `AZAI_MASK_CLASSES="2,3,4,10,11,12,13"` ⇒ 每类 **−1e9** 偏置 | 任务书："用巨大负偏置实现屏蔽，不是硬 mask" |
| 加偏置的位置 | `ppo_v3_ai.PpoDecider.__call__`：logits 已算出、`masked_log_softmax` **之前** | 只有这里能同时满足"可用性照旧"与"只改偏好、不改位置层/不改搜索" |
| 可用性 | 沿用 `ppo_v3_pos.available_classes()` | 任务书："不许自己发明" |
| 默认路径 | 两个 env 都空 ⇒ `logit_bias_map()=={}` ⇒ 那段代码**一次都不进** | 纪律：默认逐位不变，并且**要用两局逐决策比对证明**（§3） |
| 位置层 | `AZAI_PPO_POS_SOURCE=s1hp`（`ppo_bridge_ai` 的默认值本来就是 s1hp） | 与训练 `--pos-source s1hp` 一致 |
| ckpt | `training_history/ppo_v3_e34c_c1_eta2x_m1500_100it/iter0080.pt`（最大的 iter ckpt） | 任务书："用现在这条臂" |
| 对战入口 | `match_via_sdk.py`（真的起协议桥子进程，影子局面逐回合对拍） | 任务书："开关加在部署侧 AI 上、真在对局里生效" |
| 成对座位 | 每 seed 两局：`c0` = A 坐 p0；`c1` = seed token `<seed>r`（**AI1 先手**）⇒ A 坐 p1；**env 不交换**（AI0 恒 A、AI1 恒 B） | 第一版把 env 与 token **同时**交换 ⇒ A 两局都坐 p0（已修） |
| N | 冒烟 8 局（4 seed × 2 座位）；正式 64 局 | 任务书 |
| 进程 | `--jobs 2`（每局 3 进程 ⇒ 6 个） | 机器上还有 8 worker 训练在跑；纪律 ≤8 |

---

## §2 代码改动（只碰部署侧，默认关）

### 2.1 `code/test_match/ppo_v3_ai.py` —— 部署侧桥的**决策层本体**

```python
BIAS_ENV  = "AZAI_LOGIT_BIAS"      # "8:+15,6:-15"（类号:增量；`;` 也当分隔符；重复类号累加）
MASK_ENV  = "AZAI_MASK_CLASSES"    # "2,3,4,10,11,12,13" ⇒ 每类 + (−1e9)；不许屏蔽 HOLD(23)
MASK_BIAS = -1e9

def logit_bias_map() -> dict[int, float]:    # 空 dict = 完全关闭；解析失败**当场抛**（不静默按没设处理）

class PpoDecider:
    def __init__(...):
        self.bias = logit_bias_map()         # {} ⇒ 下面那段一次都不进
        self.n_bias_dec = 0                  # 生效的决策数（≥1 个可用类被加过量）
        self.bias_cls_avail / bias_hit / bias_sel = {}   # 每类：可用 / 被加过 / **被选中**
    def _apply_class_bias(self, logits, av): # av = available_classes() 的输出
        avail_cls = {int(c) for _m, c in av}
        out = logits.clone()
        for cls, delta in self.bias.items():
            if int(cls) not in avail_cls:    # **不可用 ⇒ 不加**（可用性判定照旧）
                continue
            out.view(-1)[idx_of[int(cls)]] += float(delta)
            self.bias_cls_avail[cls] = ... + 1
            ...
        return out
    def __call__(self, state):
        av = self.available_classes(...)
        ...
        logits = self.policy({...})
        if self.bias:                        # 默认 False ⇒ 逐位不变
            logits = self._apply_class_bias(logits, av)
        logp = self.masked_log_softmax(logits.view(1, -1), avail_mask)   # mask 在 softmax 之前（照旧）
        m_id = self._pick(logp, avail_mask)
```

读数（任务书要求的三件）：

* **启动一行**：`[ppo] AZAI_LOGIT_BIAS='…' AZAI_MASK_CLASSES='…' ⇒ logit_bias=8:+15,6:-15,…（只加在可用类上…）`
* **每局一行**（对局中周期 + 收尾各打一次，因为 bridge 收尾会硬杀子进程）：
  `[ppo] [bias] seed=… seat=… bias=… forced_bias=69（生效决策数） dec=400 每类可用/被选: 13:avail69/sel0 class_hist={0:62, 1:3, 5:3, 9:2, 16:65, 17:9, 20:1, 23:255}`
* **`AZAI_PPO_SUMMARY` 的 JSON** 里也带 `logit_bias` 与 `bias_stats{applied_decisions, cls_avail, cls_selected}`；
* **`AZAI_PPO_DEC_LOG_EXTRA=1`**（默认 0 ⇒ 流水一个字节都不变）：逐决策多记 `coins`/`cls_avail`
  ⇒ 才能算"金币 ≥ 200 的占比"和"类 8/6 的**可用**决策数"。

### 2.2 新增脚本

| 文件 | 作用 |
|---|---|
| `code/test_match/run_logit_bias_ab.py` | **镜像 A/B 驱动器**：按 (seed, 座位) 起 `match_via_sdk`，用 `--ai0-env/--ai1-env` 给两侧**不同**的 `AZAI_LOGIT_BIAS`，汇总 Δhp/胜率/类分布/真·L2/金币，落 `summary.json` |
| `code/test_match/_logit_bias_l2_readout.py` | **只读**读数器：真·L2 类分布、类 8/6 的**可用**决策数、`coins≥200` 占比、升级 op 的目标塔型、以及**"A/B 换座位是否产出同一局"**（判断"干预有没有行为效应"的最硬读数） |
| `code/test_match/_logit_bias_off_check.sh` | **默认逐位不变**的自检（§3） |

---

## §3 证据①：默认（不设偏置）**逐位不变**

```bash
bash code/test_match/_logit_bias_off_check.sh      # ~2 min，40 回合截断（只为比决策序列）
```

三臂：`prev`（`git show <改动前提交>:code/test_match/ppo_v3_ai.py`）、`prev2`（同一份**再跑一次** ⇒ 确定性）、
`cur`（现在的文件 + **不设** `AZAI_LOGIT_BIAS`/`AZAI_MASK_CLASSES`）。

```
[off-check] BASE_COMMIT=c67c64e  seed=101 rounds=40
  OK  确定性 prev==prev2: dec_seed00101_p0.jsonl（40 个决策逐字段相同）
  OK  不变性 prev==cur: dec_seed00101_p0.jsonl（40 个决策逐字段相同）
  OK  不变性(另一侧) prev==cur: dec_seed00101_p1.jsonl（40 个决策逐字段相同）
  OK  RESULT prev==prev2（判词/数值全等）：{'winner_side': 'p0', 'verdict': 'hp_tiebreak', 'rounds': '40', 'base_hp': '50,48', 'coins': '70,56', 'illegal': '0'}
  OK  RESULT prev==cur（判词/数值全等）：{'winner_side': 'p0', 'verdict': 'hp_tiebreak', 'rounds': '40', 'base_hp': '50,48', 'coins': '70,56', 'illegal': '0'}
[off-check] ✅ 默认（不设 AZAI_LOGIT_BIAS）逐位不变：决策序列 + RESULT 全等
```

> 比的是 `AZAI_PPO_DEC_LOG` 的逐决策 JSONL（`dec/round/seat/cls/navail/op`，**剔除 `ms`** —— 墙钟必然不同，
> 直接 `diff` 会把它误当"决策变了"，M20 踩过）+ RESULT 的判词/数值。
> （`BASE_COMMIT` 打印成 `c67c64e` 是"该文件最后一次被改的提交"，不是本文的提交；`cur` 用的是工作区里的文件。）

---

## §4 ckpt + 位置层（"位置必须 s1hp"的证据）

```
ckpt : checkpoints/ppo_e34c_c1_eta2x_m1500_iter0080.pt
       ＝ training_history/ppo_v3_e34c_c1_eta2x_m1500_100it/iter0080.pt
       size 396 209 B，sha256 5DABC2A84AA484FD756E259D2AFC33693E2ADDCA57EE793E0336563680757DD2
训练 : --arch small --pos-source s1hp --head-mlp 64 --gamma 0.995 --anneal-mode count …
       （training_history/runs/20261127_213730_e34c_c1_eta2x_m1500_100it/cmd.txt）
```

位置层**实际生效值**（每个 AI 子进程 stderr 的第一段；`pos_source` 就是运行时那个值）：

```
[ppo] init: player=0 seed=9500031 pid=… ckpt=…iter0080.pt iter=80 train_scope=… device=cpu temp=1 pos_source=s1hp 加载 …s
```

写入口径：`ppo_v3_ai.main` 把 `AZAI_PPO_POS_SOURCE` 写进 `AZAI_PPO_V3_POS_SOURCE`
（`ppo_v3_pos.pos_source()` **每次调用现读**），而 `ppo_bridge_ai.bootstrap_env()` 在没显式指定时
**默认就是 `s1hp`**。⇒ 与训练 `--pos-source s1hp` 同一套位置层（建塔 s1hp 打分 ~107 ms/闪电 ~67 ms）。

---

## §5 证据②：偏置**真的生效**（三条独立读数）

1. **`forced_bias` 计数 > 0**（每局都有）：
   `forced_bias=69（生效决策数） dec=400 每类可用/被选: 13:avail69/sel0`（`seed=9500031 seat=0`）。
   含义：这一局有 69 个决策点上"某个被偏置的类**可用**"，偏置被真的写进 logits；而类 13 的
   **可用 69 / 被选 0** ⇒ `−15` 把它压死了（这就是"屏蔽"的实测形态）。
2. **偏置能翻转行为**（对照实验，不是自说自话）：同一 ckpt / 同 seed 集，把 `23`（HOLD）加到 `+9`：
   HOLD 比例 **60% → 96.8%**（`1351/1396` 决策），决策数 3950 → 1396（局被"躺平"拖长/变短）
   且 `coins p50 67 → 339`（`coins ≥ 200` 占 **82%**）⇒ 通道确实接到了 logits 上、量级也对得上。
3. **可用性判定没有被绕过**：所有局的 `illegal op = 0`（`RESULT … illegal=0`，8/8 局），
   并且 `_apply_class_bias` 只在 `avail_cls` 里加量 ⇒ 不存在"偏置造出非法类"的路径。

---

## §6 冒烟 8 局（必做项）：**A 与 B 逐决策等价 ⇒ 干预没有行为效应**

命令（`run_logged` 记录：`training_history/runs/20261128_001846_logit_bias_smoke8/`）：

```bash
bash code/run_logged.sh logit_bias_smoke8 \
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/run_logit_bias_ab.py \
  --ckpt checkpoints/ppo_e34c_c1_eta2x_m1500_iter0080.pt \
  --seeds 9500001-9500004 --jobs 2 --rounds 512 --tag smoke8 \
  --out-dir match_results/logit_bias/smoke8
```

| 臂 | 决策 | 真·L2 被选 | L2 类分布 | SNIPER(8) | QUICK+(6) | 类13 | HOLD | **6 可用** | **8 可用** | 真·L2 可用 | coins p50 | p90 | max | **coins≥200** | 升级 op |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **A**（偏 8） | 3950 | **0** | — | 0 | 0 | 0 | 2313 | **0.00%** | **0.00%** | **0.00%** | 67 | 111 | 165 | **0.00%** | HEAVY=30, QUICK=23, MORTAR=35 |
| **B**（偏 6） | 3950 | **0** | — | 0 | 0 | 0 | 2313 | **0.00%** | **0.00%** | **0.00%** | 67 | 111 | 165 | **0.00%** | HEAVY=30, QUICK=23, MORTAR=35 |

* 判词：**A 胜 4/8 = 50.0%**、Δhp(A−B) = **+0.00 ± 3.55**（se）、非法 op **0**、8/8 局有效。
* **"空实验"的直接证据**（`_logit_bias_l2_readout.py` 的 pair-identity）：
  ```
  **A/B 换座位后对局完全相同**：4/4 个 seed
    seed 9500001: 相同  c0=base_hp=5,1/coins=18,73  c1=base_hp=5,1/coins=18,73
    seed 9500002: 相同  c0=base_hp=0,3/coins=106,72  c1=base_hp=0,3/coins=106,72
    seed 9500003: 相同  c0=base_hp=0,18/coins=15,20  c1=base_hp=0,18/coins=15,20
    seed 9500004: 相同  c0=base_hp=8,10/coins=17,25  c1=base_hp=8,10/coins=17,25
  ```
  ⇒ 把 A 和 B 互换座位**什么都没改变**：两臂的每一次出招都一样，胜负当然 50/50。
  **这不是"SNIPER ≈ QUICK_PLUS"，而是"两个臂在这个配置下是同一个策略"。**
* 屏蔽类（2,3,4,10,11,12,13）：真·L2 那些类**根本没可用过**（0）；类 13 可用但被 `−15` 压成 **0 次被选** ✅。

对照（同一 ckpt、**完全不设偏置**，2 局）：`coins p50 62 / p90 97 / coins≥200 0%`、真·L2 可用 **0**
⇒ **不是偏置把 L2 挤掉的**，是这个配置本来到不了 L2。

---

## §7 根因：L2 的 200 币门槛在**部署镜像**里不可达

### 7.1 价格与实测分布

| 事实 | 数值 | 出处 |
|---|---|---|
| L2（二级）塔升级价 | **200 币** | `Ant-Game/SDK/utils/constants.py:219 LEVEL3_TOWER_UPGRADE_COST = 200` |
| 类 8 可用条件 | 「**有 QUICK 塔**」∧「**coins ≥ 200**」（`available_classes` 的合法性 + 价格） | `my_ai/az_intent/ppo_v3_pos.py:available_classes` |
| 部署镜像金币 | p50 **67**、p90 **111**、**max 165**、`≥200` = **0.00%** | §6 冒烟 8 局（A/B 一致） |
| 「coins≥200 ∧ 真有 QUICK 塔」 | **0 次 / ≈2.2 万个决策点**（含下面所有探针与 2 个替代 ckpt） | §8 |

### 7.2 训练侧对照：**偏差不在偏好，在"能不能到"**

同一份训练流水（`training_history/ppo_v3_e34c_c1_eta2x_m1500_100it/goal_bias_games.csv`，2688 局）
按"这局有没有被目标偏置"拆开：

| 组 | 局数 | `upg_l2>0` 的局 | `upg_l2` 合计 | 其中 SNIPER | **L2/局** |
|---|---|---|---|---|---|
| **无偏置（biased=0）** | 1463 | **0** | **0** | 0 | **0.000** |
| 有偏置：目标 = UP_SNIPER | 1036 | 663 | 1316 | 1053 | **1.270** |
| 有偏置：目标 = UP_QUICK | 107 | 38 | 51 | 0 | 0.477 |
| 有偏置：目标 = UP_MORTAR | 114 | 47 | 62 | 0 | 0.544 |

⇒ **无偏置自对弈 0/1463 局拿到过 L2**，这与我在部署镜像里看到的 0 完全一致（同一堵墙）。
而"目标=SNIPER"的有偏局能拿 1.27 L2/局，靠的是训练那套偏置的**完整形状**，不是"只抬 8"：

```json
"UP_SNIPER": {"eta": 26.4, "weights": {"5": 1.0, "8": 1.0, "16": -0.7, "17": -0.7, "23": 0.6}}
```

按 `eta·w/‖w‖` 折算成实际加的 logits ≈ **类 8 +14.4、父类 5 +14.4、HOLD +8.7、DOWNGRADE −10.1、LIGHTNING −10.1**
（`code/test_match/goal_bias_table_a1_eta2x.json` 的 `_scaling` 注释：目标 +7.1~+7.4、HOLD +4.1~+4.4 是 η 未 ×2 时的值）。
⇒ **训练是"抬目标 + 抬父类（先造 QUICK 塔）+ 抬 HOLD（攒钱）+ 压拆塔/闪电"，四件事一起做**。

---

## §8 我试过的其它配置（全部失败，省后人重跑）

| 配置 | 类 8/6 可用 | 真·L2 被选 | coins p50/p90 | coins≥200 | 备注 |
|---|---|---|---|---|---|
| 任务书原版 `8:+15 / 6:+15` + 屏蔽 7 类 | **0** | 0 | 67/111 | 0.00% | §6 |
| `+15 → +25`（按任务书"加到 +25"那条） | **0** | 0 | 71/120 | 0.0%/0.1% | **不是幅度问题** |
| 训练形状（含父类+ HOLD）：`8:+15,5:+15,23:+9,16:-10,17:-10` | **0** | 0 | 339/387 | **82%** | 钱够了，但策略退化成 **96.8% HOLD、一座塔都不建** ⇒ 没有 QUICK 塔 ⇒ 类 8 仍不可用 |
| 中间版：`8:+12,5:+10,23:+3,16:-6,17:-6` | **0** | 0 | 73/149 | 1.4% | QUICK 塔造了 27 次，但"有钱 ∧ 有 QUICK 塔"仍 0 次交集 |
| 只抬父类：`8:+15,5:+15,23:+2,…` | **0** | 0 | 59/107 | 0.0% | QUICK 升级发了 204 次，钱被花光 |
| 换 ckpt `_e34_eta2x_noreward_aborted/iter0010`（训练期 coins_p90 329） | **0** | 0 | 33/70 | 0.0% | 部署镜像金币同样到不了 200 |
| 换 ckpt `ppo_v3_e11b_goal_both_sides/iter0040`（训练期 p90 202） | **0** | 0 | 70/111 | 0.0% | 同上 |

**两个杠杆互相打架**：抬 HOLD ⇒ 有钱但没塔；抬父类 5（造 QUICK）⇒ 有塔但钱被花掉。
训练能同时满足，是因为它还有 `explore` 那一整套（`--explore-beta 1.5 / explore-f gauss / explore-scope available`）
在压住"HOLD 塌缩"，而任务书的 A/B 里没有这个成分。

---

## §9 正式 64 局的处置

**没有跑**（按任务书"任何一条不满足就停下报我；别跑 64 局"）：冒烟的第 ①②③ 条里，
①（A 的 L2 类分布几乎全是 8）**不可能满足**——两臂的 L2 类分布都是**空集**，且已经证明两臂逐决策等价。
跑 64 局只会得到一个"Δhp=0"的假读数（由 §6 的 pair-identity 可**解析地**推出，不需要 64 局）。

如父会话仍要"硬跑照报"，命令（原样可复现，约 30-45 min）：

```bash
bash code/run_logged.sh logit_bias_formal64 \
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/run_logit_bias_ab.py \
  --ckpt checkpoints/ppo_e34c_c1_eta2x_m1500_iter0080.pt \
  --seeds 9500001-9500032 --jobs 2 --rounds 512 --tag formal64 \
  --out-dir match_results/logit_bias/formal64
D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/_logit_bias_l2_readout.py \
  match_results/logit_bias/formal64
```

---

## §10 结论 + 需要父会话决策

**结论（可直接引用）**

> 部署侧类 logit 偏置已实现并验收（默认逐位不变 ✅、偏置真生效 ✅、可用性判定未绕过 ✅）。
> 但在 `E34c/iter0080` + `s1hp` + 镜像自对弈下，**二级（200 币）升级的"可用点"在 ≈2.2 万个决策点里出现 0 次**
> （金币 p90 111、峰值 165），因此 `A=偏 SNIPER` 与 `B=偏 QUICK_PLUS` 在行为上**完全等价**
> （4/4 seed 换座位后对局逐字段相同）⇒ **"升 SNIPER vs 升 QUICK_PLUS 哪个更强"这个问题，
> 用类偏置在部署镜像里测不出来**。这与训练流水的独立证据一致：**无偏置局 0/1463 拿到过 L2**，
> 而"目标=SNIPER"的有偏局能拿 1.27/局 —— 差别不在偏好，而在**能不能同时凑齐「200 币 ∧ QUICK 塔」**。

**需要决策**

1. **接受 null 并留档**（本文即是）；后续若要回答"哪条 L2 更强"，只能改口径。
2. **复刻训练整包**（目标+父类+HOLD+压拆/闪）+ 一个"别退化成纯 HOLD"的成分（如 `0:+6,1:+6,9:+6`，两臂对称）
   —— 这是唯一可能让 L2 事件真的发生（并保持塔存在）的路，但要先做 2-3 局探针确认。
3. **改成可测的问法**：一级线对比（A `5:+15` = BASIC→QUICK，B `9:+15` = BASIC→MORTAR，可用率 ~13%）
   —— 有统计力，但不是 SNIPER vs QUICK_PLUS。
4. **硬跑 64 局**照报 null（§9 命令）。

---

## §11 复现速查

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe

# ① 默认逐位不变（~2 min）
bash code/test_match/_logit_bias_off_check.sh

# ② 冒烟 8 局（§6）
bash code/run_logged.sh logit_bias_smoke8 $P -u code/test_match/run_logit_bias_ab.py \
  --ckpt checkpoints/ppo_e34c_c1_eta2x_m1500_iter0080.pt \
  --seeds 9500001-9500004 --jobs 2 --rounds 512 --tag smoke8 \
  --out-dir match_results/logit_bias/smoke8

# ③ 只读读数（真·L2 / 类可用性 / coins≥200 / "换座位是否同一局"）
$P code/test_match/_logit_bias_l2_readout.py match_results/logit_bias/smoke8

# ④ §8 里的对照（示例：训练形状的偏置）
$P -u code/test_match/run_logit_bias_ab.py \
  --ckpt checkpoints/ppo_e34c_c1_eta2x_m1500_iter0080.pt \
  --seeds 9500001-9500002 --jobs 2 --rounds 512 --tag shaped \
  --out-dir match_results/logit_bias/probe_shaped \
  --bias-a "8:+15,5:+15,23:+9,16:-10,17:-10,6:-15,2:-15,3:-15,4:-15,10:-15,11:-15,12:-15,13:-15" \
  --bias-b "6:+15,5:+15,23:+9,16:-10,17:-10,8:-15,2:-15,3:-15,4:-15,10:-15,11:-15,12:-15,13:-15"
```

产物目录：`match_results/logit_bias/{smoke8,probe_shaped,probe_shaped2,probe_plus25,probe_parent2,biasquote,screen_*}/`
（每局 `seed<N>_c<0|1>/{run.log,dec0/,dec1/}`，`summary.json` 是汇总）。
