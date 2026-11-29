# 工具：部署侧**类 logit 偏置**（`AZAI_LOGIT_BIAS` / `AZAI_MASK_CLASSES`）+ 「SNIPER vs QUICK_PLUS」的 **null 结论**（2026-11-27/28）

> **一句话**：偏置开关做完并验收（默认逐位不变 ✅、偏置真生效 ✅、可用性判定未绕过 ✅），但用它去测
> 「升 SNIPER vs 升 QUICK_PLUS」**测不出来**——不是统计功效不够，而是**这两个动作在部署镜像里从来不可用**：
> L2 的门票是 **200 币**，部署自对弈的金币 p90 只有 **111**（峰值 165）⇒
> 「coins ≥ 200 ∧ 有 QUICK 塔」在 **34 120 个决策点**里出现 **0 次**（其中任务书原版配置这 8 局 = 7 900 点里 0 次）。
>
> **结论定性：构造性 null（constructive null），不是"两臂打平"。**
> 姊妹文档（同一批实验、A/B 协议与结果表）：`docs/match_sniper_vs_quickplus_20261127.md`；
> 训练侧的对照读数：`docs/l2_route_conclusion_20261127.md`。

---

## §1 工具说明（加了什么、加在哪、什么时候不生效）

### 1.1 两个环境变量（都在**部署侧桥**里读，默认都不设）

| env | 形式 | 作用 |
|---|---|---|
| `AZAI_LOGIT_BIAS` | `"类号:增量,类号:增量,…"`（`,`/`;` 分隔；重复类号累加），例 `"8:+15,6:-15,2:-15"` | 逐决策把增量加到**该类**的 logit 上 |
| `AZAI_MASK_CLASSES` | `"2,3,4,10,11,12,13"` | 屏蔽类 = 给这些类加 **−1e9** 的**巨型负偏置**（`MASK_BIAS`）。**不是**硬删候选，走的是同一条 logit 通道；**不许**屏蔽 HOLD(23)（会让回合没有兜底动作，直接 raise） |

辅助（默认 0 ⇒ 产物逐字节不变）：

* `AZAI_PPO_DEC_LOG_EXTRA=1` ⇒ 逐决策 JSONL 多记 `coins`（我方金币）与 `cls_avail`（本决策可用类号），
  "金币 ≥ 200 的占比""某类的**可用**决策数"都靠它；
* `AZAI_PPO_POS_SOURCE=s1hp`（桥的默认值本来就是 s1hp，与训练 `--pos-source s1hp` 一致）。

### 1.2 加在哪一步（关键的一句）

`code/test_match/ppo_v3_ai.py` → `PpoDecider.__call__`：

```python
av     = self.available_classes(state, player, macro=...)   # 现成的可用集（合法性/价格都在里面）
logits = self.policy({...})                                 # 一次前向
if self.bias:                                               # 默认 None ⇒ 这段一次都不进
    logits = self._apply_class_bias(logits, av)             # ← 偏置在这里（只加在 av 里的类上）
logp   = self.masked_log_softmax(logits, avail_mask)        # mask 在 softmax 之前（照旧）
m_id   = self._pick(logp, avail_mask)                       # argmax 或按温度采样（照旧）
cls    = self.macro[m_id]
op     = self.step_decision(state, player, cls, av=av, macro=...)   # 位置层（s1hp）照旧
```

* **只作用于可用类**：`_apply_class_bias` 先算 `avail_cls = {c for _m, c in av}`，
  只给 `cls ∈ avail_cls` 加量；其余类即使被 `+15` 也仍然被 `masked_log_softmax` 掩成 `−inf`
  ⇒ **偏置不可能造出一个本来非法的可选动作**（`illegal op = 0` 在所有局里成立）。
* **不改**搜索、不改位置层、不改候选集大小 ⇒ 两臂之差 = 纯"类偏好"效应。
* **不设 env** ⇒ `logit_bias_map()` 返回 `{}` ⇒ `if self.bias:` 为假 ⇒ 决策路径与改动前**逐位相同**。

### 1.3 默认（不设）**逐位不变**的自检方法 + 结果

```bash
bash code/test_match/_logit_bias_off_check.sh      # 约 2 min，40 回合截断（只为比决策序列，不判胜负）
```

三臂：`prev`（`git show <改动前>:code/test_match/ppo_v3_ai.py`）、`prev2`（同一份**再跑一遍** ⇒ 先证明对局是确定性的）、
`cur`（现在的文件 + **不设**两个 env）。比的是 `AZAI_PPO_DEC_LOG` 的逐决策 JSONL
（`dec/round/seat/cls/navail/op`，**剔除 `ms`**：墙钟必然不同，直接 diff 会把"墙钟差别"误判成"决策变了"）
加上 RESULT 的判词与数值。

```
  OK  确定性 prev==prev2: dec_seed00101_p0.jsonl（40 个决策逐字段相同）
  OK  不变性 prev==cur:   dec_seed00101_p0.jsonl（40 个决策逐字段相同）
  OK  不变性(另一侧) prev==cur: dec_seed00101_p1.jsonl（40 个决策逐字段相同）
  OK  RESULT prev==prev2（判词/数值全等）：{'winner_side': 'p0', 'verdict': 'hp_tiebreak', 'rounds': '40', 'base_hp': '50,48', 'coins': '70,56', 'illegal': '0'}
  OK  RESULT prev==cur（判词/数值全等）：{'winner_side': 'p0', 'verdict': 'hp_tiebreak', 'rounds': '40', 'base_hp': '50,48', 'coins': '70,56', 'illegal': '0'}
[off-check] ✅ 默认（不设 AZAI_LOGIT_BIAS）逐位不变：决策序列 + RESULT 全等
```

### 1.4 偏置**真生效**的三条读数

1. 每局一行（对局中周期 + 收尾各一次，因为 bridge 收尾会硬杀子进程）：
   ```
   [ppo] [bias] seed=9500031 seat=0 bias=2:-15,3:-15,4:-15,6:-15,8:+15,10:-15,11:-15,12:-15,13:-15
         forced_bias=69（生效决策数） dec=400 每类可用/被选: 13:avail69/sel0 class_hist={0:62, 1:3, 5:3, 9:2, 16:65, 17:9, 20:1, 23:255}
   ```
   `forced_bias=69` = 这一局有 69 个决策点上"某个被偏置的类可用"且偏置真的写进了 logits。
2. **类 13 可用 69 次、被选 0 次** ⇒ `−15` 真的把它压死了（"屏蔽"的实测形态）。
3. **偏置能翻转行为**（对照）：同一 ckpt 把 `23`（HOLD）加到 `+9` ⇒ HOLD 比例 **~60% → 96.8%**（1351/1396），
   `coins p50 67 → 339` ⇒ 通道确实接在 logits 上、量级也对得上。

---

## §2 null 结论：L2 在部署镜像里**不可达**

### 2.1 门票价格

| 事实 | 数值 | 出处 |
|---|---|---|
| L2（二级）塔升级价 | **200 币** | `Ant-Game/SDK/utils/constants.py:219`：`LEVEL3_TOWER_UPGRADE_COST = 200` |
| 类 8（QUICK→SNIPER）可用条件 | 「**有 QUICK 塔**」∧「**coins ≥ 200**」 | `my_ai/az_intent/ppo_v3_pos.py:available_classes` |
| 类 6（QUICK→QUICK_PLUS）可用条件 | 同上（同一个父塔型） | 同上 |

### 2.2 部署镜像的实测分布（E34c/iter0080，`s1hp`，512 回合，`--jobs 2`）

| 读数 | 任务书原版配置（8 局冒烟） | 全部探针合计 |
|---|---|---|
| 决策点 | 7 900（A、B 各 3 950） | **34 120** |
| 金币 p50 / p90 / max | **67 / 111 / 165** | 68 / 140 / 421（含"只攒钱不建塔"的异常批次） |
| `coins ≥ 200` 占比 | **0.00%** | 6.8%（**全部集中在"0 建塔"的批次**） |
| 类 8 **可用**决策数 | **0** | **0** |
| 类 6 **可用**决策数 | **0** | **0** |
| 真·L2 类（2,3,4,6,7,8,10,11,12）被选 | **0** | **0** |
| 「coins≥200 ∧ QUICK 塔」交集 | **0** | **0** |

**A 与 B 逐决策等价的直接证据**（`_logit_bias_l2_readout.py` 的 pair-identity：把 A/B 互换座位后重跑同一 seed）：

```
**A/B 换座位后对局完全相同**：4/4 个 seed
  seed 9500001: 相同  c0=base_hp=5,1/coins=18,73    c1=base_hp=5,1/coins=18,73
  seed 9500002: 相同  c0=base_hp=0,3/coins=106,72   c1=base_hp=0,3/coins=106,72
  seed 9500003: 相同  c0=base_hp=0,18/coins=15,20   c1=base_hp=0,18/coins=15,20
  seed 9500004: 相同  c0=base_hp=8,10/coins=17,25   c1=base_hp=8,10/coins=17,25
```

⇒ 两臂的**每一次出招都一样**，`Δhp = +0.00 ± 3.55`、`A 胜 4/8` 是"空实验"的必然结果
（**不是**"SNIPER ≈ QUICK_PLUS"的证据）。所以正式 64 局**没有跑**：跑出来的 Δhp≈0 由上面的
pair-identity 可**解析地**推出，只会浪费 30-45 min 并给出一个容易被误读的 null。

### 2.3 对照：**训练时**钱是够的（21.3%）

| 口径 | 金币 p50 | p90 | max | `coins≥200` 占比 | 来源 |
|---|---|---|---|---|---|
| **部署（镜像自对弈，本工具）** | **67** | **111** | **165** | **0.00%** | 本文 §2.2 实测（7 900 / 34 120 决策点） |
| **训练（带探索 + 偏置）** | 146.7（iter 均值） | 228.2 | 638 | **21.3%**（509 226 / 2 390 934 决策点） | `docs/l2_route_conclusion_20261127.md`（E34c 的 `coins_hist` 累加，姊妹会话实测） |

⇒ **训练里"钱够"是偏置的产物**：E34c 有 **57.9% 的局**是被目标偏置的（`--goal-bias-pool 5,9,8`），
那套偏置（`goal_bias_table_a1_eta2x.json` 的 `UP_SNIPER` 权重 `{5:+1, 8:+1, 16:−0.7, 17:−0.7, 23:+0.6}`）
会**同时**把父类 5（先造 QUICK 塔）和 **HOLD 23（攒钱）** 抬高 ⇒ 钱才攒得住。
**一旦撤掉偏置（部署/镜像），钱掉到 p90=111 ⇒ 永远够不着 200。**
同一份训练流水按"有没有偏置"拆开更直接：**无偏置局 0/1463 拿到过 L2**，`目标=UP_SNIPER` 的有偏局 **1.27 L2/局**。

---

## §3 试过但**无效**的路（省得以后重试）

| 配置 | 类 6/8 可用 | 真·L2 被选 | 金币 p50/p90 | `coins≥200` | 为什么无效 |
|---|---|---|---|---|---|
| 任务书原版：`8:+15` vs `6:+15` + 屏蔽 {2,3,4,10,11,12,13} | **0** | 0 | 67/111 | 0.00% | 钱够不着 200 |
| `+15 → +25`（按任务书"不够就加到 +25"） | **0** | 0 | 71/120 | 0.0%/0.1% | **不是幅度问题，是可用性问题** |
| 复刻训练整包：`8:+15,5:+15,23:+9,16:-10,17:-10` | **0** | 0 | 339/387 | **82%** | 钱够了，但策略退化成 **96.8% HOLD、0 建塔** ⇒ 没有 QUICK 塔 |
| 中间版：`8:+12,5:+10,23:+3,16:-6,17:-6` | **0** | 0 | 73/149 | 1.4% | QUICK 塔造了 27 次，但"有钱 ∧ 有塔"仍 0 次交集 |
| 只抬父类：`8:+15,5:+15,23:+2,…` | **0** | 0 | 59/107 | 0.0% | QUICK 升级发了 204 次，钱被花光 |
| 换 ckpt `_e34_eta2x_noreward_aborted/iter0010`（训练期 coins_p90 329） | **0** | 0 | 33/70 | 0.0% | 部署镜像金币同样到不了 200 |
| 换 ckpt `ppo_v3_e11b_goal_both_sides/iter0040`（训练期 p90 202） | **0** | 0 | 70/111 | 0.0% | 同上 |

**两个杠杆互相打架**：抬 `23` ⇒ 有钱但没塔；抬 `5`（造 QUICK）⇒ 有塔但钱被花掉。
训练能同时成立，是因为它还有一整套 `explore`（`--explore-beta 1.5 / explore-f gauss / explore-scope available`）
在压住"HOLD 塌缩"；纯类偏置做不到。

---

## §4 教训（写给下一个想测"某动作强度"的人）

1. **测"某个动作能不能自发出现"之前，先确认它的**可用性**在**该条件**下非零。**
   这次的顺序错了：先写了干预、跑了 8 局，才发现"目标类可用点 = 0"——
   一个 10 分钟就能测出来的前置诊断（`cls_avail` 里有几个 6/8？金币 p90 多少？）本该放在最前面。
   **可用性 = 0 时，任何"偏置/搜索/温度"干预都必然给出 Δhp≈0，而那个 0 会被误读成"两个动作一样强"。**
2. **"训练里有"不等于"部署里有"。** 训练侧 `coins≥200` 占 21.3%、L2 拿了 1443 次；
   部署侧 0.00%、0 次。差别不在策略权重（同一个 ckpt），而在**采样时的偏置/探索把 HOLD 抬起来、钱才攒得住**。
3. **"两臂打平"必须先证明"两臂不是同一个策略"。** 一行 pair-identity（A/B 换座位后是否产出同一局：
   `winner/base_hp/coins/rounds` 全等）就能把"真打平"和"空实验"分开——本文 4/4 seed 都是"相同"。
   这条检查已写进 `_logit_bias_l2_readout.py`，建议以后所有类偏置/掩码 A/B 都跑它。
4. **默认不变要"证明"不要"声称"**：`_logit_bias_off_check.sh` 的三臂法（prev / prev2 确定性 / cur）
   成本只有 2 分钟，直接给出"逐决策全等"的证据。
5. **屏蔽用"巨大负偏置"时，务必同时打印"该类的可用次数 vs 被选次数"**：
   只看"被选 0 次"分不清"被压死了"还是"本来就没可用过"（本文类 13 是前者、类 6/8 是后者）。

---

## §5 复现命令

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
CKPT=checkpoints/ppo_e34c_c1_eta2x_m1500_iter0080.pt   # = training_history/ppo_v3_e34c_c1_eta2x_m1500_100it/iter0080.pt
                                                       #   sha256 5DABC2A84AA484FD756E259D2AFC33693E2ADDCA57EE793E0336563680757DD2

# ① 默认逐位不变（~2 min）
bash code/test_match/_logit_bias_off_check.sh

# ② 冒烟 8 局（A=偏 8 / B=偏 6，成对座位）
bash code/run_logged.sh logit_bias_smoke8 $P -u code/test_match/run_logit_bias_ab.py \
  --ckpt $CKPT --seeds 9500001-9500004 --jobs 2 --rounds 512 --tag smoke8 \
  --out-dir match_results/logit_bias/smoke8

# ③ 只读读数（真·L2 / 每类可用性 / coins 分位 / "换座位是否同一局"）
$P code/test_match/_logit_bias_l2_readout.py match_results/logit_bias/smoke8

# ④ 训练侧对照（金币 ≥200 占比 21.3% 的出处）
$P - <<'PY'
# 见 docs/l2_route_conclusion_20261127.md 的计算口径：E34c 的 coins_hist 累加
PY
```
