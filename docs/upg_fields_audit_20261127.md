# `upg_*` 字段审计：**CSV 的 `upg_sniper` 是对的，"恒为 0" 是看错了地方**

> 2026-11-27。父 agent 报"`upg_sniper` 恒为 0，但 `upg_trans_hist['2:23']` 有 244"。
> 本文是**实证结论**：CSV 那列一直是对的；`train.jsonl` 里**根本没有**这个键（所以读出来是"缺席/0"）。
> 顺手补了 jsonl 的逐 iter 字段，并做了父 agent 要的交叉校验。

## §1 实证（`code/test_match/_check_upg_fields.py`）

| 臂 | iters | `upg_trans_hist['2:23']` Σ | csv `upg_sniper` Σ | 一致 | `l1+prod+l2 == cls_hits` | csv `upg_l2` Σ vs jsonl Σ |
|---|---|---|---|---|---|---|
| E25a | 40 | **190** | **190** | ✅ | ✅（mismatch=0） | ✅（290 vs 290） |
| E25e | 40 | **244** | **244** | ✅ | ✅ | ✅（394 vs 394） |
| E16 | 40 | 71 | 71 | ✅ | ✅ | ✅（136 vs 136） |
| E18 | 40 | 56 | 56 | ✅ | ✅ | ✅（87 vs 87） |
| E28d | 9 | 45 | 45 | ✅ | ✅ | ✅（86 vs 86） |
| **E28b** | 28 | **138** | **161** | ❌ | ✅ | ⚠️（286 vs 256） |

### 结论 1：**CSV 列正确**
`goal_bias_games.csv` 的 `upg_sniper` = `upg_trans_hist["2:23"]` 的逐 iter 汇总，**五臂逐位相等**
（E25e 的 244 = **6.10/iter**，与父 agent 的权威口径完全一致）。
"恒为 0"的来源：**`train.jsonl` 没有 `upg_sniper` 这个键**（只有 `upg_trans_hist` 的逐 iter 字典），
`_tmp_dump_keys.py` 读它会打印 `<absent>`；若下游把它当 0 处理，就得到"恒为 0"。
⇒ **我所有报过的"偏置局 `upg_sniper`"数字都取自 CSV，是正确的**（E25e 131 局/Σ243、E28b 145 局/Σ278 等）。

### 结论 2：**E28b 的差额是"死在中途"的产物**（不是 bug）
E28b 在 iter 28 被带护栏 `raise` 杀死：**CSV 行已写、`train.jsonl` 的那一行没写**
⇒ csv Σ 比 jsonl Σ 多出**最后那一 iter**（sniper 161−138 = 23、l2 286−256 = 30）。
⇒ **判据：csv Σ ≥ jsonl Σ，差额 = 死掉那一 iter 的行数**；`upg_l1+prod_root+l2 == cls_hits` 恒成立（mismatch=0）。

## §2 修了什么

`train.jsonl` 现在**逐 iter** 也记（与 CSV 同源：都是 `upg_trans_hist` 求和）：

```
upg_sniper = Σ upg_trans_hist["2:23"]     # QUICK→SNIPER
upg_pulse  = Σ upg_trans_hist["3:32"]     # MORTAR→PULSE（见 §3）
upg_l1 / upg_l2 / upg_producer_root / upg_cls_hits / upg_hist_mismatch   # 原有
```
* 只在 `upg_hist` 启用时写（`--no-upg-hist` ⇒ 键集合不变）；
* 默认路径的**副作用**：仅是 ckpt/jsonl 多两个键，**训练数值逐位不变**。

## §3 `MORTAR→PULSE（T32）` 是什么（父 agent 问的）

从 `Ant-Game/SDK/utils/constants.py` 的 `TOWER_STATS`（字段 = `damage, speed, attack_range, max_hp`）：

| 塔型 | 类 | damage | speed | range | hp | 位置 |
|---|---|---|---|---|---|---|
| MORTAR | 3 | 12 | 4.0 | 2 | 15 | BASIC 的 L1 |
| **PULSE（T32）** | **11 UP_PULSE** | **14** | **4.0** | **2** | 15 | **MORTAR 的 L2**（`TREE[MORTAR] = (MORTAR_PLUS, PULSE, MISSILE)`） |
| MORTAR_PLUS | 10 | 18 | 4.0 | 2 | 15 | 同父兄弟 |
| MISSILE | 12 | 18 | 6.0 | 3 | 15 | 同父兄弟 |
| SNIPER（对照） | 8 | 10 | 2.0 | 4 | 15 | **QUICK 的 L2**（另一条线） |

⇒ **PULSE 是 MORTAR 线上"最便宜的 DPS 升级"**（同速度、同射程、伤害 12→14，比 MISSILE 便宜/温和），
**它是我们没重视的第二条 L2**。

### 为什么 E28b/E28d 会多出 `3:32`

| 臂 | `2:23` QUICK→SNIPER（/iter） | **`3:32` MORTAR→PULSE（/iter）** |
|---|---|---|
| E25a（无奖励） | 4.75 | **0.07** |
| E25e（无奖励） | 6.10 | **0.12** |
| **E28b（奖励 raw）** | **4.93** | **2.89** |
| E28d（奖励关掉后） | 5.00 | 2.33 |
| E27（centered） | 0.91 | 0 |

⇒ 奖励把 **MORTAR→PULSE 抬了 24×**（0.12 → 2.89/iter），而 QUICK→SNIPER 几乎不变（6.10 → 4.93）。
**这与"奖励流向最冷门的类"一致**：类 11 的 `N` 比类 8 更小（`f≈1`）⇒ 拿到的 `β·f` 更大 ⇒ 它去点 MORTAR 的 L2。
⇒ **`raw` 解决了"不惩罚 HOLD"，但没有解决"奖励均匀地流向所有冷门类"**（这正是我文档里的局限 2）。
若目标是"只推 SNIPER"，下一版该用 **`--explore-focus-classes 8`**（只奖励类 8）或把 M1 调到与类 8 的量级匹配。

## §4 复现

```bash
P -u code/test_match/_check_upg_fields.py            # §1 的表
P -u _tmp_trans_table.py                             # 逐臂 upg_trans_hist 全表
```
