# "能升也不升"：升级可用性的量化，与 force_upgrade 的剂量-反应

- 日期：2026-11-22（凌晨）
- 背景（`docs/runnerup_economy_20261122.md`）：亚军升级 **2.79/100 决策**、**首次升级第 32 回合**、
  目标 **HEAVY 85 / SNIPER 40**、**PRODUCER 0**；我们 **0.83/100**、**首次第 362 回合**、升 **PRODUCER**。

## 1. 核心读数：**"机会"远多于"实际"**

自对弈（E3/iter0150 策略 vs 自己，2 局 2048 决策；随后 1 局 896 决策复现）：

| 量 | 读数 |
|---|---|
| 有己方塔的决策 | **46.9% – 50.2%** |
| **P(coins≥60 且 有塔)** ← "能升" | **19.1% – 20.1%**（占"有塔"的 **42.8%**）|
| 有塔时的金币 | p10 **13** / p50 **50** / p90 **103** |
| **升级类出现在可用集** | **20.1%** 的决策，**首次在第 20 回合** |
| **实际发出的升级 op** | **0.15 / 100 决策** |

⇒ **不是"不可达"**（`direct_child_class(0, cls)` 映射正常，`avail` 里会出现 1/5/9/13），
⇒ **也不是"升不起"**（20% 的决策钱够）
⇒ **是"能升也不升"** —— 这才是 0.83 vs 2.79 的直接原因。

> ⚠️ 早先我一度断言"BASIC 塔的升级类不可达"——**那是我的测试错误**（那次 `coins=38 < cost 60`，
> 被 `can_apply` 正确地挡掉）。验证：BASIC 塔 + 75 金币时 `avail = [0, 1, 5, 9, 13, 16, 19, 20, 23]`。

## 2. 物理约束：`C` 不能低于升级成本

`HEAVY` 成本 = **60** ⇒ `AZAI_PPO_FORCE_UPGRADE_COINS < 60` **永远不会满足 `can_apply`**
⇒ "让它在更穷的时候也能升级"这条**物理上不存在**。

⇒ 若在真对手面前触发率很低，那只能说明 **`coins≥60` 的窗口比自对弈少**（被压制得更穷），
   而不是参数没调好。

## 3. `AZAI_PPO_FORCE_UPGRADE_*` 的剂量-反应（`docs/` 主表）

```
AZAI_PPO_FORCE_UPGRADE_R       默认 0 = off（round ≥ R 才强制）
AZAI_PPO_FORCE_UPGRADE_COINS   默认 60（= HEAVY 成本，不能再低）
AZAI_PPO_FORCE_UPGRADE_TARGETS 默认 "1,23"（TowerType: HEAVY, SNIPER —— 与亚军 85/40 一致）
AZAI_PPO_FORCE_UPGRADE_EVERY   默认 1（**冷却**：每 N 回合最多强制一次；建议 20）
```

| 配置 | `taken`/100 | **升级率/100** | **首次升级回合** | 塔等级 L0/L1 | **vs rv4（64 局）** | Δhp |
|---|---|---|---|---|---|---|
| **基线（无 force）** | — | **0.15** | **362** | — | **55/64 = 85.9%** | +11.39 ± 1.38 |
| R=100, EVERY=20 | 1.67 | **2.01** | **120** | 93.1% / 6.9% | 54/64 = **84.4%** | +11.44 ± 1.40 |
| R=50, EVERY=20 | 2.05 | **2.60** | **50** | 87.1% / 12.9% | 53/64 = 82.8% | +10.86 ± 1.44 |
| R=30, EVERY=20 | 2.05 | **2.60** | **50** | 87.1% / 12.9% | 53/64 = 82.8% | +10.78 ± 1.42 |

**判读**：
1. **升级率 0.15 → 2.01–2.60**（亚军 2.79）、**首次升级 362 → 50–120 回合**（亚军 32）
   ⇒ **行为真的改了**，不是"没触发"；
2. **rv4 只掉 1.5–3.1pp、Δhp 几乎不变** ⇒ **升级不是 rv4 那档的瓶颈**
   （rv4 太弱，看不出升级的价值）⇒ 必须打**亚军本体**才有意义；
3. **剂量-反应单调**（升级率越高、rv4 略降）⇒ 存在轻微的"升级挤占建塔/闪电"代价，
   但幅度很小（≤3pp）。

## 4. ⚠️ 第一版没有冷却 ⇒ 0/16（**实现 bug，不是假设被否**）

```
无冷却时：一旦 round≥R 且 coins≥60 ⇒ **每回合都强制升级** ⇒ 建塔/拆塔/闪电全停 ⇒ 无防御
R=30 : 0/16、Δhp −24.00
R=50 : 0/16、Δhp −24.88
R=100: 0/16、Δhp −19.00
```
⇒ 加 `EVERY` 冷却后立刻回到 82.8–84.4%
⇒ **教训**：任何"强制/覆盖"型开关都要问一句"**它会不会挤掉别的动作**"（与 ban 同型的风险，
   但 ban 是"拿掉一个动作"，force_upgrade 是"用一个投资型动作替换"，后者温和得多）。

## 5. 亚军本体测试（决定性，进行中）

```
TAG=M39_E3_FUPG30_VS_RUNNERUP  OPP=runnerup  JOBS=6  16 局
CKPT=E3/iter0150；FORCE_UPGRADE_R=30 / COINS=60 / TARGETS=1,23 / EVERY=20
```
基线：m5 与 E3（无 force）**都是 0/16**。

| 结果 | 结论 |
|---|---|
| **≥1 胜** | **今晚唯一改变"打不过亚军"的实验** ⇒ 值得继续调 R/EVERY/targets |
| **0/16** | "能升就升"在真对手面前**也不够** ⇒ 但**升级率已达标** ⇒ 说明"升级不是充分条件" |

## 5b. 亚军本体结果：**0/12**（升级率达标，但不足以跨越）

`TAG=M39_E3_FUPG30_VS_RUNNERUP`（E3 + `FORCE_UPGRADE_R=30 / COINS=60 / TARGETS=1,23 / EVERY=20`，
`OPP=runnerup`，16 局）：

| tok | winner | 回合 | hp |
|---|---|---|---|
| 7 / 7r | runnerup / runnerup | 419 / 414 | (0,29) / (20,0) |
| 8 / 8r | runnerup / runnerup | 366 / 512 | (0,39) / (19,3) |
| 9 / 9r | runnerup / runnerup | 441 / 472 | (0,29) / (29,0) |
| 10 / 10r | runnerup / runnerup | 512 / 512 | (2,24) / (19,5) |
| 11 / 11r | runnerup / runnerup | 374 / 378 | (0,35) / (36,0) |
| 12 / 12r | runnerup / runnerup | 508 / 471 | (0,25) / (34,0) |

**0/12 有效局全输（两座位都输）**，与 m5 / E3（无 force）的 **0/16** 同档。

⇒ **结论**：把升级率从 **0.15 → 2.60/100**（亚军 2.79）、首次升级 **362 → 50 回合**，
**仍然跨不过亚军本体** ⇒ **"升级"不是充分条件**（但它是**零代价**的：rv4 那档 84.4% vs 基线 85.9%）。

⚠️ **账目 bug（要记）**：`summary.json` 报 `n_valid=0, n_invalid=16`，但同一目录的 ladder 日志里
能解析出 **12 局 `verdict=engine`**（含 512 回合完局、`terminal=True`）。
⇒ `_m20_ppo_vs_external.sh` 的 summary 统计在 `MVS_STDERR_SUFFIX` / `DSH_PROGRESS_SUFFIX` 下
**认不出 RESULT 文件**（日志里有 `⚠️ stderr 归档：seed N 没找到 ...` 的征兆）
⇒ **summary 的 `n_valid` 不可信时要回读 ladder 日志**。

## 6. 工程坑（都已修）

1. **`_m20_ppo_vs_external.sh` 有 env 白名单**：不在里面的 `AZAI_*` 会被 `unset` ⇒
   `AZAI_PPO_FORCE_UPGRADE_*` 原来**不在白名单里** ⇒ 会静默退回"无 force_upgrade"。已加入并 `bash -n` 验。
2. **脚本读 `AZAI_PPO_CKPT`，不读 `CKPT`**：我第一次误用 `CKPT=` ⇒ 实际在测 **m5**；已按 PID 停掉重起。
3. **`("" or "60").strip() or 60` 会把 `"0"` 吞成 60**（falsy string）。

## 7. 复现

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# 行为读数（自对弈）
$P -u _tmp_forceupg_stats.py 1 30 20
# 可用性量化
$P -u _tmp_upgrade_afford.py 2
# rv4 快筛（64 局）
AZAI_PPO_FORCE_UPGRADE_R=30 AZAI_PPO_FORCE_UPGRADE_EVERY=20 \
AZAI_PPO_FORCE_UPGRADE_TARGETS=1,23 \
$P -u code/test_match/eval_ppo_v3_vs_rv4.py --ckpt training_history/ppo_v3_e3_long/iter0150.pt \
   --games 32 --workers 6 --pos-source s1hp
# 亚军本体
AZAI_PPO_CKPT=training_history/ppo_v3_e3_long/iter0150.pt \
AZAI_PPO_FORCE_UPGRADE_R=30 AZAI_PPO_FORCE_UPGRADE_EVERY=20 AZAI_PPO_FORCE_UPGRADE_TARGETS=1,23 \
TAG=M39_E3_FUPG30_VS_RUNNERUP OPP=runnerup JOBS=6 bash code/test_match/_m20_ppo_vs_external.sh
```
