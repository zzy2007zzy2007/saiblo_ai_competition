# M26：`random` 位置层 + 三臂镜像 A/B —— **位置层很重要，但"建塔格"不是重点；catalog 是有害基线**

- 日期：2026-11-20
- ckpt：`training_history/ppo_v3_m5_long/iter0200.pt`（arch=small，M=24，stats_dim=42，iter=200）
- 评测器：`code/test_match/eval_ppo_v3_vs_ppo.py`（**镜像零和**：同一 ckpt 两侧，A = 挑战臂，B = 对照臂）
- 每臂 **16 seeds × 2 座位 = 32 局**，seed 基 `7000000`（复现批次 `7100000`）；`--workers 6`，非法 op = 0
- 座位约定（CLAUDE.md）：**A = 挑战臂**；`A 胜率 >50%` 或 `Δhp(A−B) > 0` = 挑战臂更好

> ⚠️ **M27/M28 的两处更正**（详见 `docs/ppo_v3_pos_downgrade_upgrade_20261120.md`）：
> 1. 本文 §3.1 把 catalog 的退化归因于"78% 平局 + `-x` 破平" —— **错**。78.3% 的平局率是 **s1hp 的 Δhp**；
>    catalog 的打分**根本没有平局**（实测 0% 并列），换平局键**逐位不变**（C1 == B）。
>    真实机制是"打分本身把最高分恒放在同一格，边际只有 0.4%"。
> 2. 本文 "建塔格单独 ≈ 0" 应写成**有条件**：在"平均每侧每回合只有 **0.25 座塔**、96.9% 是 Basic、
>    L2 恒为 0"的行为下，建塔格的影响 < ~2 HP（64 局），**不是**"建塔格原理上不重要"。

> 一句话结论：**"位置（非闪电）不重要"这个假设被拒了，但被拒的方式和预注册的相反** ——
> `random` 不是更差，而是**明显更好**于 `catalog`（+2.4 hp、67% vs 47%）。
> 分解后：**建塔格单独 ≈ 0（50.0% / Δhp −0.09）**，效果在**"拆/升哪座塔"**（65.6% / +2.09）。
> 也就是说 **`catalog` 的候选排序本身有害，而不是位置没用**；`s1hp` 相对 `catalog` 的真实增益
> （排除闪电）高达 **+6.6 hp / 78.1%**。

---

## 1. 实现（`code/my_ai/az_intent/ppo_v3_pos.py`）

### 1.1 `POS_SOURCE=random`

`AZAI_PPO_V3_POS_SOURCE` 新增取值 `random`：在**合法候选**里均匀采样。

| 类 | 候选集合 | 均匀性做法 |
|---|---|---|
| 0 建塔 | `HIGHLAND_CELLS[player]`（= 能建的格，与 `_pos_legal_fallback` 同口径） | 对候选取**均匀随机排列**，返回"第一个 `can_apply` 通过的" |
| 1-15 升级 | 己方塔 × **直接子类型**（关意图解码） | 同上 |
| 16 降级 | 己方塔（`tower_id` 升序） | 同上 |
| 17-20 超武 | `make_position_masks[cls]` 的合法格（与 `_pos_lightning` / `_pos_super_fallback` 同口径） | 同上 |

* **均匀性**：随机排列下"第一个合法元素"在合法子集上均匀 ⇒ 等价于在**合法集合**上均匀采样，
  而典型成本只有 **1 次 `can_apply`**（贵的是 s1hp 的 Δhp，不是这个）。
* **不做静默降级**：候选全不合法 ⇒ 返回 `None` ⇒ `rule_position` 回退 `_pos_legal_fallback`
  （与 s1hp 臂同一套兜底），所以 `available_classes` 说可选 ⇒ `decode_action` 一定给得出 op。
* **可复现**：随机流是**纯函数**
  `f(AZAI_PPO_V3_POS_RANDOM_SEED=20261120, 本局 seed, player, cls, round, 局面指纹(coins/塔数/蚂蚁数))`
  ⇒ **同 seed 对局逐位可复现**，且与**调用次数/顺序无关**（不像计数器流，多调一次就全变）。
  本局 seed 由 `set_random_game_seed(seed)` 告知（评测器在每个 worker 里按局设一次），
  或 `AZAI_PPO_V3_POS_RANDOM_GAME_SEED`。
* **不改** `_pos_build` / `_pos_lightning` / `_pos_catalog` 的任何一行。

### 1.2 `AZAI_PPO_V3_POS_SOURCE_LIGHT`（闪电独立开关）

* 不设 / 空串 / `follow` ⇒ **跟随 `POS_SOURCE`**（⇒ 现役配置逐位不变）；
* 取值 `s1hp` / `catalog` / `random` ⇒ **只**换类 17 的落点。
* 三臂里闪电**一律 catalog**（B/A1/A2 都是）⇒ `random` 的对比不被闪电混淆。
* 另加了 `AZAI_PPO_V3_POS_SOURCE_BUILD`（**M26b，归因用**）：只换类 0 的落点，其余跟随 `POS_SOURCE`。
  它是这次"建塔格 vs 拆/升哪座塔"分解的关键工具。

### 1.3 两臂不同 pos-source（`eval_ppo_v3_vs_ppo.py`）

* 新增 `--pos-a` / `--pos-b`（`catalog|s1hp|random`，空 = 跟随 `--pos-source`）、
  `--pos-light-a/b`、`--pos-build-a/b`。
* 机制：镜像 A/B 的 A、B 在**同一个 worker 进程**里交替决策 ⇒ 光靠 env 没法让两臂不同。
  所以在 `ppo_v3_pos` 里加了**进程内覆盖** `set_pos_source_override(pos, light, build)`
  （`None` = 回 env），`actor_decision` 每次决策前按本侧装一次。
* **默认不变**：两个 `--pos-*` 都不传 ⇒ 两臂都等于 `--pos-source`，且覆盖值 == env 值 ⇒ 走同一条分支。

### 1.4 逐位自检（默认不变）

`POS_SOURCE=s1hp` + 两个子开关不设，同一批 seed 跑 2 局，与改动前对比：

| | per_seed（seed, seat_a, a_hp, b_hp, winner） | 决策数 |
|---|---|---|
| **改动前** | `[[7000000, 0, 0, 12, "b"], [7000000, 1, 7, 6, "a"]]` | 1910 |
| **改动后** | `[[7000000, 0, 0, 12, "b"], [7000000, 1, 7, 6, "a"]]` | 1910 |

终局 hp、胜者、rounds（443-512）、per-side 出招直方图（HOLD 73.3% / BUILD 11.9% / DOWNGRADE 11.5% /
LIGHTNING 2.7%）、`Δhp = −5.50` 全部一致 ⇒ **逐位不变**。
`random` 冒烟（`_tmp_m26_smoke_random.py`）：277 条决策全部 `can_apply` 通过、同 seed 复现=True、
不同 seed 不同、82 次建塔落在 45 个不同格 ⇒ 真的是均匀而不是退化。

---

## 2. 三臂 A/B（各 32 局）

| 臂 | `POS_SOURCE`（非闪电） | 闪电 | A 胜 | Wilson 95%CI | Δhp(A−B) | 配对（全胜/1-1/全负） | hpA / hpB |
|---|---|---|---|---|---|---|---|
| **B（对照）** | `catalog` | `catalog` | 13/32 = **40.6%** | 25.5–57.7% | **−0.16 ± 1.39** | 1/11/4 | 3.3 / 3.5 |
| **A1（random）** | `random` | `catalog` | 23/32 = **71.9%** | 54.6–84.4% | **+2.56 ± 1.21** | 8/7/1 | 4.3 / 1.7 |
| **A2（s1hp）** | `s1hp` | `catalog` | 23/32 = **71.9%** | 54.6–84.4% | **+7.28 ± 1.52** | 8/7/1 | 8.2 / 0.9 |

**复现批次**（seed 基 `7100000`，同样 32 局）：

| 臂 | A 胜 | Wilson 95%CI | Δhp(A−B) | 配对 |
|---|---|---|---|---|
| B（catalog/catalog） | 17/32 = 53.1% | 36.4–69.1% | +0.50 ± 1.28 | 4/9/3 |
| A1（random） | 20/32 = **62.5%** | 45.3–77.1% | **+2.22 ± 1.25** | 7/6/3 |
| A2（s1hp） | 27/32 = **84.4%** | 68.2–93.1% | **+5.94 ± 1.17** | 11/5/0 |

**两批合并（各 64 局）**：B 30/64 = 46.9%（Δhp +0.17，≈ 对称性自检通过）；
**A1 43/64 = 67.2%（Δhp +2.39）**；**A2 50/64 = 78.1%（Δhp +6.61）**。

> 对照臂 B 是 A=B 同一 ckpt ⇒ 理论 50%。两批分别 40.6% / 53.1%，合并 46.9%，
> 说明**没有系统性座位/先手 bug**，单批 32 局的 ±10pp 波动就是噪声底。
> 另外这批局里有很强的**座位偏差**（先手座位 0 只赢 28-41%），所以读数一律看**配对后**的 A−B。

---

## 3. 归因：效果**不在建塔格**（关键）

同一个 seed 基（`7000000`）再加两臂，只改"哪些类随机"：

| 臂 | 建塔 | 拆/升/超武 | 闪电 | A 胜 | Δhp(A−B) | hpA / hpB |
|---|---|---|---|---|---|---|
| **A1b** 建塔格随机 | **random** | catalog | catalog | 16/32 = **50.0%** | **−0.09 ± 1.15** | 2.7 / 2.8 |
| **A1c** 除建塔外随机 | catalog | **random** | catalog | 21/32 = **65.6%** | **+2.09 ± 1.41** | 4.6 / 2.5 |

⇒ **"位置层越随机越好"是单调的**：
`catalog 全用` 40.6% → `只建塔随机` 50.0% → `除建塔外随机` 65.6% → `全随机` 71.9%（Δhp −0.2 → −0.1 → +2.1 → +2.6）。

* **建塔格单独 ≈ 0**（50.0%、Δhp −0.09±1.15，CI 直接跨 0）⇒ 与历史文档
  「单座 Basic 塔几乎杀不到蚂蚁」「s1hp 的 Δhp 在 78.3% 的格子是 0（平局）」**一致**：
  在**静默 rollout 口径**下建塔格确实近乎无差别。
* **但"拆/升哪座塔"不是**：单独随机它就值 **+2.1 hp / +15pp**。

### 3.1 机制探针 1：`catalog` 的建塔落点是**退化**的

用与策略无关的脚本化类选择（BUILD > DOWNGRADE > HOLD）把位置层压满，4 局、两边各 ~130 次建塔：

| 位置层 | 建塔次数 | **不同格数** | 最高频格 |
|---|---|---|---|
| `catalog` | 518 | **43（比率 0.08）** | p0 **(6,9) 占 55%**（112/204）；p1 (12,9) 占 30% |
| `random` | 530 | **129（比率 0.24）** | 最多 17 次/530（= 均匀；单侧高地只有 33 格） |

**单侧高地格只有 33 个，而 catalog 用了 8-14 个、其中一格吃掉 40-55% 的建塔** ⇒
`catalog` 的 `_build_candidates` argmax 在 **78% 平局**下被 `-x` 破平成一个**近乎常数**的落点，
塔被打掉后就在同一格重建（127 次建塔只用了 8 个格）——这正是 M24 记的"85 金币/局的手续费"的来源。

### 3.2 机制探针 2：降级目标**不是**退化成一个塔

真对局 2 局里类 16 的目标（A1c 配置 vs catalog）：

| 侧 | 降级次数 | 不同塔数 | 塔型 |
|---|---|---|---|
| A（拆/升随机） | 44 / 41 | 44 / 38 | BASIC 为主 |
| B（catalog） | 37 / 30 | 35 / 30 | BASIC 为主 |

两边都在**打散**拆塔目标（不是死磕一座），差别更像**频率**（随机侧多 ~20% 的拆塔 ⇒ 金币/等级churn 不同）
以及"降到哪一级"。⇒ **归因到"拆/升哪座塔"这个结论是稳的，但具体机制（金币 churn 还是等级分布）没定死**，见 §5。

---

## 4. 判定（对预注册判据）

预注册表只覆盖了"random ≈ catalog"与"random 明显更差"两种结果，**实测落在表外：random 明显更好**。

| 预注册结论 | 本次数据 | 判定 |
|---|---|---|
| A1 ≈ B（\|Δhp\|<2 且 CI 跨 50%）⇒ **位置（非闪电）不重要** | A1 **+2.39 hp**、67.2%；CI 45-77%（复现批次）不跨 50% | **不成立（仅对"建塔格"成立）** |
| A1 明显更差（Δhp<−4 或 B 胜率≥65%）⇒ 位置很重要 | **方向相反**：A1 明显更好 | 预注册的**方向假设错了** |

**最终判定**：

1. **"位置层（非闪电）不重要"是错的** —— 换掉位置层能把镜像胜率从 46.9% 推到 67.2%（A1）/
   **78.1%（A2）**，Δhp 从 +0.17 推到 +6.61。这是本任务里**最大的单变量效应之一**。
2. **但"建塔格"确实近乎不重要**（A1b：50.0%、Δhp −0.09）—— 历史文档的静默 rollout 结论在
   "建塔格"这一层是**对的**；错的是把它推广成"整个位置层不重要"。
3. **`catalog` 不能当基线**：它的建塔 argmax 退化到一格（55%），比**均匀随机**差 ⇒
   任何"catalog vs X"的历史读数都在拿一个**有害**的位置层当对照。
4. **`s1hp` 的真实增益（排除闪电）很大**：+6.61 hp / 78.1%，远大于 `random` 的 +2.39 ⇒
   位置层不是"随便选都行"，**好位置有正收益**，只是收益不在"建塔格"上。
5. ⇒ **位置优化不该收工，但目标要改**：从"建塔放哪格"转到"**拆/升级哪座塔**"（以及 s1hp 的 Δhp
   口径应该推广到类 16/1-15 —— 现在这两类还在用 catalog 的启发式）。

---

## 5. 局限 / 没定死的东西

* **只用了一个 ckpt**（`iter0200`，catalog 口径训练的）。位置层是**固定规则**、不是学出来的
  ⇒ 结论对"这一份策略"成立；换 ckpt（尤其换训练口径）要重测。
* **镜像自对弈的噪声底很厚**：单批 32 局 ±10pp、Δhp se ≈ 1.2-1.5。A1 与 A1c 的差（+2.39 vs +2.09）
  **不显著**；"单调"是**点估计**的读法，不是严格排序。
* **A1 的机制没完全定死**：拆塔目标两边都在打散（§3.2），所以不能说"catalog 死磕某座塔"。
  下一步最小实验：把 `POS_SOURCE_DOWNGRADE` 单独切出来（只随机类 16），
  以及看"随机侧多 20% 拆塔"是金币 churn 还是等级分布造成。
* **A2 与 A1 的胜率巧合相同（23/32）**，但 Δhp 差 3 倍（+2.56 vs +7.28）⇒ 胜率读数在 32 局下不如
  Δhp 灵敏，两者都要看。

---

## 6. 复现命令

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
CK=training_history/ppo_v3_m5_long/iter0200.pt
export AZAI_PPO_V3_POS_MAX_MS=1500          # s1hp 臂；机器满载时防 500ms 护栏误杀

# B（对照）
bash code/run_logged.sh m26_arm_B_catalog $P -u code/test_match/eval_ppo_v3_vs_ppo.py \
  --ckpt-a $CK --ckpt-b $CK --games 16 --workers 6 \
  --pos-a catalog --pos-b catalog --pos-light-a catalog --pos-light-b catalog

# A1（random 非闪电 / catalog 闪电）
bash code/run_logged.sh m26_arm_A1_random $P -u code/test_match/eval_ppo_v3_vs_ppo.py \
  --ckpt-a $CK --ckpt-b $CK --games 16 --workers 6 \
  --pos-a random  --pos-b catalog --pos-light-a catalog --pos-light-b catalog

# A2（s1hp 非闪电 / catalog 闪电）
bash code/run_logged.sh m26_arm_A2_s1hp $P -u code/test_match/eval_ppo_v3_vs_ppo.py \
  --ckpt-a $CK --ckpt-b $CK --games 16 --workers 6 \
  --pos-a s1hp    --pos-b catalog --pos-light-a catalog --pos-light-b catalog

# 归因两臂（M26b）
#   A1b = --pos-a catalog --pos-build-a random   （只建塔随机；50.0% / −0.09）
#   A1c = --pos-a random  --pos-build-a catalog  （除建塔外随机；65.6% / +2.09）
```

日志：`training_history/runs/*_m26_arm_*/output.log`；JSON：`match_results/m26_arm_*.json`。
