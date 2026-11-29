# M32：**真·BASE 对照** —— 阶段 1 换 PPO 类先验菜单，**明显更差**（25% vs 75%）

- 日期：2026-11-20
- 目的：补上 M30 缺的那一块。M30 的两个薄壳用了 `AZAI_MODE=joint`，而 `pos_pin` **只在 `pos-only`
  下被读**（`bundle_mcts.py` 的 `if self.search_mode == "pos-only":`）⇒ M30 的 B 臂是"无菜单 + 网络自身采样"，
  **不是** `mc_quiet`。M32 把两臂都换成 `pos-only` + BASE 的全部常数，才是"PPO 仲裁 vs mc_quiet"的干净对照。

## 1. 两臂（除 `AZAI_POSPIN` 外逐字相同）

| 臂 | 文件 | `AZAI_POSPIN` | `AZAI_MODE` | `AZAI_MC_*` | `EXPECT_MECH` |
|---|---|---|---|---|---|
| **A（挑战）** | `code/test_match/az_bridge_ai_ppo_base.py` | **`ppo`** | `pos-only` | BASE 全部（`MC_CELLS=4`、`MC_EVERY=1`、`MC_ROOTONLY=1`、`SAMPLE_MULT=15`、`SKIP1=1`…） | `cand_fn` |
| **B（对照=现役 BASE）** | `code/test_match/az_bridge_ai_truebase.py` | `mc_quiet` | `pos-only` | 同上 | `pospin,mc_cell` |

阶段 2 两臂都是 BASE 的 flat rollout（`FLAT_ROLLOUTS=64` / `FLAT_ROUNDS=49152` / `FLAT_SEED=53` …）。

**生效证据（M33 护栏，启动即断言）**：

```
[arm] MODE=pos-only POSPIN=ppo      MC_CELLS=4 SKIP1=1 SPARSE_UCB=None PERDECISION=None EXPECT_MECH='cand_fn'
[azai] [mech] armed={'pospin': True, 'cand_fn': True} expect=('cand_fn',)
[arm] MODE=pos-only POSPIN=mc_quiet MC_CELLS=4 SKIP1=1 SPARSE_UCB=None PERDECISION=None EXPECT_MECH='pospin,mc_cell'
[azai] [mech] armed={'pospin': True, 'mc_cell': True} expect=('pospin', 'mc_cell')
```

## 2. 结果（16 局 = seeds 7..14 × 2 座位，jobs=8，完整对局，**16/16 有效，全 `verdict=engine`**）

| 项 | 读数 |
|---|---|
| **A(PPO 阶段 1) 胜** | **4/16 = 25.0%**（Wilson 95%CI **10.2–49.5%**）|
| **Δhp(A−B)** | **−5.12 ± 2.57**（t = 1.99）|
| **配对（按 seed）** | A 双杀 **0** / 1-1 **4** / **B 双杀 4** |
| 分座位 | A 坐 p0：**Δhp −7.75**（n=8）；A 坐 p1：**−2.50**（n=8）|
| 回合 | 464–512 |

逐局（`ai0_label` 由 token 的 `r` 后缀定；`hp = (P0, P1)`）：

| tok | p0_label | AI0 座位 | AI0 | hp(P0,P1) | Δhp(A−B) |
|---|---|---|---|---|---|
| 7 | ppo_base | 0 | 负 | (12,18) | −6 |
| 7r | truebase | 1 | 负 | (16,5) | −11 |
| 8 | ppo_base | 0 | 负 | (6,23) | −17 |
| 8r | truebase | 1 | **胜** | (8,14) | +6 |
| 9 | ppo_base | 0 | 负 | (9,28) | −19 |
| 9r | truebase | 1 | **胜** | (8,13) | +5 |
| 10 | ppo_base | 0 | 负 | (0,11) | −11 |
| 10r | truebase | 1 | **胜** | (9,17) | +8 |
| 11 | ppo_base | 0 | 负 | (12,13) | −1 |
| 11r | truebase | 1 | 负 | (18,0) | −18 |
| 12 | ppo_base | 0 | 负 | (14,18) | −4 |
| 12r | truebase | 1 | **胜** | (0,16) | +16 |
| 13 | ppo_base | 0 | 负 | (10,10) | 0（判负局）|
| 13r | truebase | 1 | 负 | (21,9) | −12 |
| 14 | ppo_base | 0 | 负 | (6,10) | −4 |
| 14r | truebase | 1 | 负 | (19,5) | −14 |

## 3. 判定（按预注册三段）

> | M32 结果 | 结论 |
> |---|---|
> | A ≥58% 且 DiD ≥ +2 | 阶段 1 换 PPO 真的有用 ⇒ 采纳 |
> | ≈50%（CI 跨 50%） | 仲裁方式不重要 ⇒ 重要的是候选集 |
> | ≤42% | PPO 仲裁比 mc_quiet **差** ⇒ 收回 M30 的乐观解读 |

**实测 25%（CI 10.2–49.5%）、Δhp −5.12、被 4 个 seed 双杀** ⇒ **落在第三段**：

> **PPO 类先验菜单做阶段 1，比真·BASE 的 `mc_quiet` 明显更差**（4-12）。
> **M30 的 +8.69 HP 不能读成"PPO 仲裁更强"** —— 它测的是"**菜单里有没有建塔候选**"
> （M30 的 B 臂在 `joint` 下根本没有菜单，`POSPIN=mc_quiet` 是死参数）。

### 为什么更差（可检验的解释，未单独做实验）

BASE 的 `mc_quiet` + **`MC_CELLS=4`** 给出的是**"类 + 格"混合候选**（`{闪电?, HOLD} ∪ {(经济类, 最热 4 个空格)}
∪ {(经济类, 我们已有塔的格子)}`），最后一组**让"升级/降级"第一次能被表达**；
而我的 PPO 菜单是 **top-1 类 × top-K 位置**：一旦 top-1 是 BUILD，菜单里就**没有升级/降级/闪电**的余地，
一旦 top-1 是 HOLD，菜单就只有 HOLD。⇒ **菜单更窄**，阶段 2 再准也没得选。

⇒ 这与"**瓶颈在候选集**"的判断一致：**差距来自候选集宽度/构成，而不是仲裁器的聪明程度**。

## 4. 今晚三条实验串起来的一句话

| 实验 | 换掉了什么 | 结果 |
|---|---|---|
| **M30** | 阶段 1 从"**没有菜单**"换成"**PPO 菜单（含建塔候选）**"（`joint`） | **15-1 / +8.69** ⇒ 菜单里**有没有建塔候选**值 +8.7 HP |
| **M32** | 阶段 1 从 **真 BASE 的 mc_quiet（类+格混合菜单）**换成 **PPO top-1 菜单**（`pos-only`） | **4-12 / −5.12** ⇒ **窄菜单**更差 |
| **M31** | 阶段 2 从 flat 换成 v2-UCB（同一 BASE） | **10-16 = 62.5% / +2.00 ± 3.43** ⇒ 方向为正、**不显著** |

⇒ **结论：搜索的瓶颈在"候选集"，不在仲裁器、也不在阶段 2 的搜索算法。**
下一步该做的是**候选集**（`MC_CELLS` 的宽度/构成、把"升级/闪电/建塔"同时放进菜单），
而不是继续换仲裁器或换 UCB。

## 5. 复现

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P -u _tmp_ladder.py --tag=M32_PPO_VS_TRUABASE --jobs=8 \
  --retry-invalid 1 --final-sweep \
  --ai0=code/test_match/az_bridge_ai_ppo_base.py \
  --ai1=code/test_match/az_bridge_ai_truebase.py \
  7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r
```
⚠️ `--rng-mode`（精确镜像播种）只存在于 `eval_ppo_v3_vs_ppo.py`，**ladder 不支持** ⇒ 本批按
"每 seed 两局独立抽样"跑，胜负一律用**按 seed 的配对表**（`ai0_label = p1_label if token.endswith('r')`）。
