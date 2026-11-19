# 稀疏 UCB 搜索：全代际/全子版本的实验清单 + 可采信度分层排序（2026-11-19）

- 日期：2026-11-19
- 性质：**只读考古**（未跑对局、未起子进程、未改代码、未训练）
- 任务来源：父 agent `session-05383a6f-a59c-4ffc-95ad-5fbbe950fab8`
- 承接：`docs/search_variants_archaeology_20261119.md`（commit `633eee0`，版本谱系 + "只在 unified 候选下测过"）
- 本文只做三件前一稿没做的事：①把**每一个**跑过的实验臂连同完整 env / 对手 / n / seeds / 日期 / commit 列全；
  ②按**口径可采信度**分 A/B/C 三层排序；③列出**代码里有、但从未被任何实验设过**的旋钮。

---

## 0. 五句话结论

1. **A 层（打外部对手、n≥16）只有两条读数，全是 v1（per-candidate）**：P1 **8-8 = 50.0%**、P2（+fireable 值网）**5-11 = 31.2%**。
   ⇒ **A 层最好的稀疏 UCB 配置 = P1**，env 见 §2.1，**50.0%（Δhp −2.31±3.02，t95 含 0）**。同批 flat 对照 P1-B 是 **75.0%（Δhp +9.38±2.02，t95 不含 0）**。
2. **v2（per-decision）在任何"绝对"口径下都没测过**——一个读数都没有。它全部读数都是镜像（自己人打自己人）：
   最好一档 **11W-5L = 68.8%（Δhp +7.25±2.11，显著）**，而原文档自己警告镜像会**低估**稀疏 UCB 的劣势。
3. **A 层那两条读数还是在带 bug 的代码上跑的**：P1/P2/P1-B 分别在 2026-11-08 的 11:51 / 13:44 / 15:49 完成，
   而 P0-1 回合顺序修复 `5a41dff` 是**同日 23:28** 才提交（`docs/sparse_ucb_perdecision_review_20261107.md:77-79`
   明确写"稀疏 vs pin（flat）的阶梯结论被污染：稀疏臂在 P0 座位上有系统性优势"）⇒ **P1 的 50.0% 是"带多一手 bug 的 v1"读数**，
   修正方向不明（理论上被高估，但同批实测 A 在 P0 只有 1W-7L=12.5%，这个"优势"根本没兑现）。
4. **17 个树级旋钮里，只有 1 个（`AZAI_SPARSE_UCB_PRIOR_MODE=uniform`）被真正设过并跑过对局**；
   `ROUNDS / TOPK / C_PUCT / ROOT_C_PUCT / MINVISIT / OPP_MINIMAX / KEEP_HOLD / MASK / OP_TRIES / PRIOR_CKPT / LEAF_CKPT / SEED`
   全部**从未被任何实验设过**（`C_PUCT / ROOT_C_PUCT / MINVISIT` 只在 3 个局面上做过离线 sweep，不是对局）。见 §4。
5. **最值得重测的是"v2 v3（per-decision 修复版）+ L4 优化，打 pin"**：它是唯一有显著镜像读数（68.8%）
   却**一次绝对口径都没测**的一代；16 局、JOBS=8 约 **1.5 h**（JOBS=6 约 2.0 h），与历史 16 局 1.5-2 h 的并行口径吻合（§5）。

---

## 1. 代际定义（先把"版本"钉清楚）

| 代 | 形态 | 激活 env | 关键差异 | 镜像最好读数 |
|---|---|---|---|---|
| **v1** | per-candidate | `AZAI_FLAT_SPARSE_UCB=1`（在 `AZAI_SEARCH=flat` 内） | **每个候选各跑一棵** PUCT 树，N = `AZAI_FLAT_ROLLOUTS`(=64) | 50.0%（L0/L1） |
| **v2** | per-decision | `+ AZAI_SPARSE_UCB_PERDECISION=1` | **一棵树跨候选**，根动作池 = 全部候选，总迭代 = n_cand×64 | **68.8%**（v3） |

**v2 内部还有三代实现**（这是"子版本"最容易被漏掉的一层，见 `docs/sparse_ucb_perdecision_ab_20261107.md:29-31`）：

| v2 实现代 | 内容 | commit | 读数 | 状态 |
|---|---|---|---|---|
| **v2-impl1** | 均匀先验 + `c_puct=1.0`，无首采 | `90d473a` | **0W-13L**（13 局） | ❌ 有 bug（47/48 候选零样本），kill |
| **v2-impl2** | + 首采一轮（`FIRSTVISIT=1`）+ 根上 `ROOT_C_PUCT=2.0`，P0-1 未修 | `0121c56` | **8W-3L = 72.7%**（11 局，Δhp≈+10.2, n=5 seed） | ❌ 回合顺序 bug，kill |
| **v2-impl3（v3）** | + P0-1 回合顺序修复 + P1 批次（未访问写 NaN、非法 bundle 真校验、`MINVISIT=1`） | `5a41dff` / `882465b` | **11W-5L = 68.8%，Δhp +7.25±2.11**（16 局） | ✅ 唯一干净对照 |

> 注意：v3 之后，**`FIRSTVISIT=1` / `ROOT_C_PUCT=2.0` / `MINVISIT=1` 变成了代码默认值**
> （`sparse_ucb.py:374-376`）⇒ 所有 2026-11-08 之后的 v2 实验臂都**隐含**带着这三个设置，
> 但它们**从未被显式设过、也从未在"关掉"的一侧对照过**（除了 1 组离线 sweep）。

---

## 2. A 层：打外部对手（可采信，n ≥ 16）

**口径**：A 臂 = 真正的稀疏 UCB；B 臂 = **部署 pin**（`$BASE`，`AZAI_CAND_MODE` 默认 `pin`）。
16 局 = seeds 100-107 × 2 座位（`--paired-sides`），harness = `ab_search_modes.py`。全部 16/16 有效、0 无效局。

| # | 实验臂 | 稀疏 UCB 代 | 结果 | 配对 Δhp（A − pin） | t95 | 结论 |
|---|---|---|---|---|---|---|
| **A1** | **P1**：L4 优化 + 稀疏 UCB | **v1** per-candidate | **8W-0D-8L = 50.0%** | **−2.31 ± 3.02** | [−9.28, +4.65]（含 0） | **A 层最好**；只与 pin 打平 |
| **A2** | P2：P1 + `AZAI_FEAT_FIREABLE=1` + fireable 66 维值网 | v1 per-candidate | **5W-0D-11L = 31.2%** | **−6.00 ± 1.83** | [−10.22, −1.78]（**不含 0**） | fireable 值网**显著更差**（−18.8pp） |
| *A-ref* | *P1-B：**同批次 flat** 对照（不设 sparse）* | *（flat rollout）* | *12W-0D-4L = **75.0%*** | *+9.38 ± 2.02* | *[+4.70, +14.05]（不含 0）* | *稀疏 vs flat 打 pin 差 **25pp**；与历史 flat 75% 完全对上* |

**A 层唯一"好"的那条 = A1（P1）**：
- 对手：部署 pin（`AZAI_CAND_MODE=pin` 的 BASE，见 §2.1）
- n = 16，seeds = 100-107 × 2 座位，日期 = **2026-11-08 11:51**（`_run.log` 末行 `wall=108.5 min`）
- commit：实验运行时的代码树 = `5a41dff` **之前**；文档落盘 commit = `f5851f2`（P1）/ `71a129e`（P2）/ `8bc5395`（P1-B）
- 座位：**A 在 P0 = 1W-7L (12.5%)、A 在 P1 = 7W-1L (87.5%)** ⇒ 座位效应 +75pp，比"臂间差异"大一个量级

### 2.1 A1（P1）的完整 env（逐字，来自 `code/test_match/_sparse_ucb_ladder_ab.sh:32,42,59-60,63`）

```
# BASE = _us_vs_external.sh:68 的部署口径（AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt; AZAI_MODE=pos-only;
#        AZAI_POSPIN=mc_quiet; AZAI_FLAT_HORIZON=16; AZAI_FLAT_ROLLOUTS=64; AZAI_FLAT_SEED=53; ...）
BASE
;AZAI_CAND_MODE=unified_single
;AZAI_FORCE_SALVAGE_LIGHT=2
;AZAI_CAND_LIGHT_HOLD_ONLY=1
;AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt
;AZAI_QNET_S2_MIX=0.3
;AZAI_CAND_VERBOSE=1
;AZAI_FLAT_SPARSE_UCB=1
;AZAI_SPARSE_UCB_DUMP=1
;AZAI_SPARSE_UCB_DUMP_PATH=match_results/sparse_ucb_p1_vs_pin_20261107/dump
;AZAI_SPARSE_UCB_DUMP_CANDS=chosen+hold
```
（B 臂 = `$BASE;AZAI_CAND_VERBOSE=1`，即 pin。树级参数**全用默认**：`ROUNDS=1,4,8`、`C_PUCT=1.0`、
`ROOT_C_PUCT=2.0`、`PRIOR_MODE=prob`、`PRIOR_CKPT=stats_mlp_bce_e30.pt`、`MASK=fireable`、`TOPK=0`、
`OPP_MINIMAX=1`、`MINVISIT=1`、`FIRSTVISIT=1`、`OP_TRIES=8`、`SEED←AZAI_FLAT_SEED=53`、`LEAF_CKPT` 空。）

A2（P2）= A1 **再加** `;AZAI_FEAT_FIREABLE=1;AZAI_CKPT=checkpoints/posnet_A_k5_m32_fireable_m1.pt`（其余逐字相同）。

---

## 3. B 层：镜像口径（参考，n ≥ 16）

**口径**：A 臂 = 挑战臂，B 臂 = 当时现役（**同一套稀疏 UCB 家族**，只差一个 env）。镜像 = 自己人打自己人
⇒ `docs/sparse_ucb_ladder_ab_20261107.md:212-215` 已证明**会低估劣势**（同配置镜像只差 6pp，打 pin 却差 25pp）。
**层内按胜率排序**，n 与 Δhp 一并列出，否则没法判断该不该信。

### 3.1 B1：真正改"树"的臂（形态 / 先验 / 值网 / 候选生成）

| 排名 | 臂 | 与基线的唯一差别 | n | 胜率 | 配对 Δhp | 日期 / commit | 备注 |
|---|---|---|---|---|---|---|---|
| 1 | **v2-impl3（v3）** | `PERDECISION=1`（vs v1 per-candidate） | 16 | **68.8%**（11-5） | **+7.25 ± 2.11**（t95 不含 0） | 11-09 / `882465b` | **唯一显著的树形态读数**；**P0-1 已修** ⇒ 干净 |
| 1= | **v2 + `PRIOR_MODE=uniform`** | v2 基座 + 先验抹平（vs `prob`） | 16 | **68.8%**（11-5） | +5.88 ± 4.27 | 11-07 / `90d473a` 之后、`282c602` 之前 | ⚠️ 在**未修**的 v2 上跑的；`docs/pnet_cd0_output_20261107.md:127-153` |
| 3 | **v2 + 换叶子值网** `v1_terminal_grafted.pt` | `AZAI_CKPT` 换网（vs `posnet_A_k5_m32`） | 48 | **58.3%**（28-20） | —（只有座位/胜率统计） | 11-11 / `_value_ab_v1_vs_incumbent.sh` | 两个不同值网的镜像；`docs/audit_seat_and_lightning_k_20261112.md:35` |
| 4 | **v2 + `PRIOR_MODE=uniform` + `K_KILL=0.01`** | 先验抹平 + 击杀项 | 16 | 56.2%（9-7） | +2.81 ± 4.01 | 11-07 / 同上 | 与 uniform **不叠加** |
| 5 | **v1 L1**（`unified_single`） | 只差 `AZAI_FLAT_SPARSE_UCB` | 16 | 50.0%（8-8） | +3.31 ± 4.90 | 11-08 / `1512031` | 修好了"放闪电传不到"，胜率没动 |
| 5= | **v1 L0**（裸 `unified`） | 只差 `AZAI_FLAT_SPARSE_UCB` | 16 | 50.0%（8-8） | +1.81 ± 2.88 | 11-08 / `d4acde1` | wall 112.1 min @JOBS=8 |
| 7 | **v1 L4**（L3 + `QNET_S2_MIX=0.3`） | 只差 `AZAI_FLAT_SPARSE_UCB` | 16 | 43.8%（7-9） | −4.19 ± 2.97 | 11-08 / `00802fe` | |
| 8 | **v1 L3**（+`CAND_LIGHT_HOLD_ONLY=1`） | 只差 `AZAI_FLAT_SPARSE_UCB` | 16 | 37.5%（6-10） | −3.81 ± 2.51 | 11-08 / `f7f43ee` | |
| 9 | **v1 L2**（+`FORCE_SALVAGE_LIGHT=2`） | 只差 `AZAI_FLAT_SPARSE_UCB` | 16 | **31.2%**（5-11） | −5.44 ± 2.71 | 11-08 / `1e8e21b` | 阶梯里唯一方向明确为负的档 |

**合并读数**：v1 无强制拆塔（L0+L1）**50.0%**、有强制拆塔（L2+L3+L4）**37.5%** ⇒
`AZAI_FORCE_SALVAGE_LIGHT=2` 让稀疏 UCB 相对 flat 掉 ≈12.5pp（三档同向）。

### 3.2 B2：v2 基座上的**叶子系数轴**（不是改树，而是改叶子打分；全部是镜像）

这些臂的两侧都是 v2（per-decision），只差一个叶子系数 ⇒ 它们测的是"值函数项"，不是"搜索结构"。
列在这里是因为它们**是 v2 唯一的大样本（32-48 局）证据**，对"v2 值不值得留"有间接意义。

| 排名 | 臂（A 相对 B=现役 v2） | n | 胜率 | 配对 Δhp | 日期 / 文档 |
|---|---|---|---|---|---|
| 1 | `AZAI_LEAF_KILL_K=0.01` | 16 | **62.5%**（10-6） | +2.44 ± 2.96（t95 含 0） | 11-08 / `perdecision_ant_value_tuning:691-696` |
| 1= | `AZAI_LEAF_KILL_K=0.03` | 16 | **62.5%**（10-6） | +6.50 ± 3.72 | 同上 |
| 1= | `AZAI_LEAF_COIN_ALPHA=0.1` + `KILL_K=0.03` | 16 | **62.5%**（10-6） | +8.0 [−0.9, +16.9] | 11-11 / `plan_coin_kill_combo:§6` |
| — | `K_KILL ∈ {0.01,0.03,0.05}` **合并** | **48** | **60.4%**（29-19） | **+4.92 ± 2.16**（t95 **下界 +0.31，勉强显著**） | 同上 |
| 4 | `AZAI_LEAF_LIGHTNING_K=0.20` | 32 | 59.4%（19-13） | +2.5 [−1.9, +7.0] | 11-12 / `leaf_lightning_k:89-91` |
| 4= | `AZAI_QMLP_LEAF_K=0.1` | 32 | 59.4%（19-13） | +1.8 [−4.1, +7.7] | 11-15 / `qmlp_leaf_ab_mechanism:45-49` |
| 6 | `AZAI_LEAF_KILL_K=0.05` | 16 | 56.2%（9-7） | +5.81 ± 4.69 | 11-08 / 同上 |
| 6= | `AZAI_LEAF_LIGHTNING_K=0.05` | 32 | 56.2%（18-14） | +2.3 [−3.1, +7.7] | 11-12 / 同上 |
| 6= | `AZAI_LEAF_COIN_ALPHA=0.1` 单独 | 16 | 56.2%（9-7） | +0.9 [−8.9, +10.7] | 11-11 / 同上 |
| 9 | `AZAI_QMLP_LEAF_K=0.2` | 32 | 53.1%（17-15） | −1.1 [−7.6, +5.4] | 11-15 / 同上 |
| 10 | `AZAI_LEAF_COIN_ALPHA=0.1` + `KILL_K=0.01` | 16 | 50.0%（8-8） | +4.2 [−2.8, +11.2] | 11-11 / 同上 |
| 11 | `AZAI_QMLP_LEAF_K=0.3` | 32 | 46.9%（15-17） | −2.9 [−9.5, +3.6] | 11-15 / 同上 |
| 12 | `AZAI_LEAF_ANT_K=0.005`（K_ANT 1×） | 16 | 43.8%（7-9） | −1.75 ± 5.13 | 11-08 / `perdecision_ant_value_tuning:§9.1` |
| 12= | `AZAI_LEAF_LIGHTNING_K=0.10` | 32 | 43.8%（14-18） | −0.1 [−5.6, +5.5] | 11-12 / 同上 |
| 14 | `AZAI_LEAF_TOWER_K=−0.02` | 16 | 37.5%（6-10） | −1.94 ± 3.69 | 11-07 / `pnet_cd0_output:751-754` |
| 15 | `AZAI_QMLP_LEAF_K=0.05` | 32 | 31.2%（10-22） | −5.2 [−11.5, +1.1] | 11-15 / 同上（U 形左腿 = 噪声） |
| 15= | `AZAI_QMLP_LEAF_K=0.5` | 32 | 31.2%（10-22） | **−10.9 [−15.3, −6.5]**（不含 0） | 11-15 / 同上（右腿是真的） |
| 17 | `AZAI_LEAF_TOWER_K=−0.05` | 16 | **12.5%**（2-14） | **−17.31 ± 3.21**（显著负） | 11-07 / 同上 |
| 18 | `AZAI_LEAF_ANT_K=0.144`（K_ANT 29×） | 16 | **0.0%**（0-16） | **−25.62 ± 1.29**（显著负） | 11-08 / 同上 |

### 3.3 B 层小结（怎么读）

1. **镜像里最好的"树结构"变体只有两个 68.8%**：v2-impl3 与 v2+uniform。二者**从未同场对打**，
   也**从未打过外部对手** ⇒ 谁更好是**未测**的。
2. 两个 68.8% 的可信度不同：**v2-impl3 是 P0-1 修好后的干净对照**（且 Δhp 更硬：±2.11 vs ±4.27）；
   v2+uniform 在**未修**的 v2 上跑，且"抹平先验"这条结论后来被 `_collect_v3_full` 直接沿用（只用于采集）。
3. 叶子系数轴的数字**不能**用来给"稀疏 UCB 哪一代最好"投票——它们的 A/B 两侧都是 v2。
   高读数（62.5%）说明"v2 + 一个小叶子项比 v2 自己好"，不说明"v2 + 该项比 pin 好"。

---

## 4. C 层：不可采信（n < 16，或被原文档自己打折）

| 臂 | 读数 | n | 为什么不可采信 |
|---|---|---|---|
| v2-**impl1**（均匀先验 + `C_PUCT=1.0`，无首采） | **0W-13L = 0.0%** | 13 | 原文档自评"47/48 候选项零样本、首轮恒锁 `bundles[0]`"⇒ 实现缺陷，kill 后重跑（`sparse_ucb_perdecision_ab:160-168`） |
| v2-**impl2**（+首采 +`ROOT_C_PUCT=2.0`，P0-1 未修） | 8W-3L = 72.7% | 11 | P0-1 回合顺序 bug 未修，用户要求修完再跑，kill（同文 `:170-174`） |
| `AZAI_LEAF_ANT_K=0.05` | 1W-7L，Δhp −13.38±3.83 | 8 | 中途打断；文档判定"K_ANT 是错误代理"（`perdecision_ant_value_tuning:610`） |
| v1 L0/L1…L4 的**单档**读数 | 见 B1 | 16 | 原文档明文打折：胜率 2SE ≈ ±25pp、Δhp t95 宽 ±6~14，"四档差异都在噪声量级，只能读方向"（`:25-28`） |
| **v2 + `LEAF_LIGHTNING_K=0.5 / 1.0`** | **数据在盘上但读数从未记录** | 各 32 | `docs/leaf_lightning_k_20261112.md:143-146` 写着"跑完填"再没填；`match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk050,lk100` **各有 32 个 seed 日志** ⇒ **白跑了 64 局，可用现成分析脚本零成本回收** |

---

## 5. 三个具体问题的直接答案

### Q1：二代（`PERDECISION=1`）有没有在任何"绝对"口径下测过？

**没有。一个都没有。**

- 全部 7 个设置 `AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1` 的驱动脚本
  （`_cand_resample_ab.sh` / `_coin_kill_combo_ab.sh` / `_leaf_lightning_k_ab.sh` / `_light_rule_ab.sh` /
  `_light_s1hp_ab.sh` / `_qmlp_leaf_ab.sh` / `_s1hp_buildrule_ab.sh` / `_s1_light_reward_ab.sh` /
  `_value_ab_v1_vs_incumbent.sh`）跑的都是 `ab_search_modes.py --paired-sides` ⇒ **镜像**；
  `_collect_v3_full_192.sh` 是**数据采集**（自对弈），不是评测。
- 唯一把稀疏 UCB 放到外部对手面前的脚本是 `_sparse_ucb_ladder_ab.sh` 的 p1/p2/p1b 三档，
  而它们的 A 臂**只有 `AZAI_FLAT_SPARSE_UCB=1`，没有 `PERDECISION`** ⇒ **v1**。
- 复现命令：`Select-String -Path code/test_match/*.sh -Pattern 'AZAI_SPARSE_UCB_PERDECISION'` ⇒
  11 个命中里 **0 个**同时含 `pin` / 亚军 / `match_via_sdk`。

### Q2：二代内部有多个子变体吗？读数全列出来

**有，共 4 条轴、18 个测过的臂**（上面 §1 的 v2-impl1/2/3 是"实现代"，§3.1/§3.2 是"配置变体"）。按镜像胜率排序：

| 序 | 子变体 | 轴 | n | 胜率 | 可采信 |
|---|---|---|---|---|---|
| 1 | v2-**impl2**（首采 + `ROOT_C_PUCT=2.0`，P0-1 未修） | 实现代 | 11 | 72.7% | C（kill） |
| 2 | v2-**impl3**（+P0-1 修复 +`MINVISIT=1`） | 实现代 | 16 | **68.8%** | B（唯一干净） |
| 2= | `PRIOR_MODE=uniform` | 先验 | 16 | **68.8%** | B（未修的 v2 上） |
| 4 | `LEAF_KILL_K=0.01` / `0.03` / `COIN_ALPHA=0.1+KILL0.03` | 叶子系数 | 16 | 62.5% | B |
| 7 | `LEAF_KILL_K` 三档合并 | 叶子系数 | 48 | 60.4% | B |
| 8 | `LEAF_LIGHTNING_K=0.20` / `QMLP_LEAF_K=0.1` | 叶子系数 | 32 | 59.4% | B |
| 10 | 换叶子值网 `v1_terminal_grafted.pt` | 值网 | 48 | 58.3% | B |
| 11 | `LIGHTNING_K=0.05` / `KILL_K=0.05` / `COIN_ALPHA=0.1` | 叶子系数 | 32/16/16 | 56.2% | B |
| 11= | `PRIOR_MODE=uniform+KILL_K=0.01` | 先验×系数 | 16 | 56.2% | B |
| 14 | `QMLP_LEAF_K=0.2` | 叶子系数 | 32 | 53.1% | B |
| 15 | `COIN_ALPHA+KILL_K=0.01` | 叶子系数 | 16 | 50.0% | B |
| 16 | `QMLP_LEAF_K=0.3` | 叶子系数 | 32 | 46.9% | B |
| 17 | `LEAF_ANT_K=0.005` / `LIGHTNING_K=0.10` | 叶子系数 | 16/32 | 43.8% | B |
| 19 | `LEAF_TOWER_K=−0.02` | 叶子系数 | 16 | 37.5% | B |
| 20 | `QMLP_LEAF_K=0.05` / `=0.5` | 叶子系数 | 32 | 31.2% | B |
| 22 | `LEAF_TOWER_K=−0.05` | 叶子系数 | 16 | 12.5% | B（显著负） |
| 23 | `LEAF_ANT_K=0.144` | 叶子系数 | 16 | 0.0% | B（显著负） |
| — | v2-**impl1** | 实现代 | 13 | 0.0% | C（kill，有 bug） |

**诚实的读法**：v2 内部"最好"的**树级**子变体就是 **impl3（默认参数）**；它的两个强竞争者是
`PRIOR_MODE=uniform`（同分，未修的 v2 上）与 `LEAF_KILL_K=0.01~0.03`（62.5%，48 局合并 60.4% 勉强显著）。
**这三个从未同场对打，也全都没打过外部对手**——所以"v2 的最佳组合"目前是**未知**，不是 68.8%。

### Q3：哪些旋钮从来没被任何实验设过？

判定口径：`code/test_match/*.sh`（所有实验驱动）里**显式 set** 过 = 测过；只在文档/注释/离线探针里出现 = 没测过。
代码默认值取自 `sparse_ucb.py:335-382`。

| env | 代码默认 | 是否被实验设过 | 证据 / 说明 |
|---|---|---|---|
| `AZAI_FLAT_SPARSE_UCB` | `0` | ✅ 设过（=1，全部稀疏臂） | 总开关 |
| `AZAI_SPARSE_UCB_PERDECISION` | `0` | ✅ 设过（=1） | v2 全部臂 |
| `AZAI_SPARSE_UCB_PRIOR_MODE` | `prob` | ✅ **设过 `uniform`**（唯一被设过的树级旋钮） | `pnet_cd0_output:§5.1`、`_collect_v3_full_192.sh:77` |
| `AZAI_SPARSE_UCB_ROUNDS` | `1,4,8` | ❌ **从未设过** | 仅 `_sparse_ucb_ab.sh:6` 注释提到默认值；`sh` 计数 = 1 且是注释 |
| `AZAI_SPARSE_UCB_TOPK` | `0` | ❌ **从未设过** | 0 命中（`impl` 文档明写"本次实验没用 topk"） |
| `AZAI_SPARSE_UCB_C_PUCT` | `1.0` | ❌ 从未在对局里设过 | 只有离线 sweep（3 局面，1.0/2.0/5.0，`sweep_sparse_ucb_minvisit.py`） |
| `AZAI_SPARSE_UCB_ROOT_C_PUCT` | **`2.0`** | ❌ 从未显式设过 | 2.0 是**默认值**（v3 起才成为默认）；离线 sweep 过 1.0/2.0/5.0 |
| `AZAI_SPARSE_UCB_MINVISIT` | `1` | ❌ 从未显式设过 | 只有离线 sweep k=1/4/8（1 最好） |
| `AZAI_SPARSE_UCB_FIRSTVISIT` | `1`（on） | ❌ 从未显式设过 | 开了才有 v3；**"关掉"的一侧从没跑过**（impl1/2 的差别不止这一项） |
| `AZAI_SPARSE_UCB_OPP_MINIMAX` | `1` | ❌ **从未设过** | 0 = 反向对手建模，纯诊断，从未验证 |
| `AZAI_SPARSE_UCB_KEEP_HOLD` | `1` | ❌ **从未设过** | 只在 `TOPK>0` 时才有意义，而 TOPK 也没测过 |
| `AZAI_SPARSE_UCB_MASK` | `fireable` | ❌ **从未设过**（`classmask` 从未跑过） | 复刻 decoder 口径的退路 |
| `AZAI_SPARSE_UCB_OP_TRIES` | `8` | ❌ **从未设过** | 位置重试次数 |
| `AZAI_SPARSE_UCB_SNAP` / `_SNAP_ITERS` | `0` / — | ❌ 只用于 bench 探针（3 个局面），非对局 | |
| `AZAI_SPARSE_UCB_PRIOR_CKPT` | `training_history/qnet_action/stats_mlp_bce_e30.pt` | ❌ **从未设过** | 先验网永远是同一个 |
| `AZAI_SPARSE_UCB_LEAF_CKPT` | `""`（=调用方） | ❌ **从未设过** | 叶子值网只通过 `AZAI_CKPT` / `AZAI_FEAT_FIREABLE` 换过（P2、value-ab），没走过这个 env |
| `AZAI_SPARSE_UCB_SEED` | 空 ⇒ `AZAI_FLAT_SEED`(53) | ❌ **从未设过** | 位置采样种子恒 53 |
| `AZAI_QMLP_LEAF_K` | `0` | ✅ 设过（0.05/0.1/0.2/0.3/0.5，各 32 局） | `qmlp_leaf_ab_mechanism:§2` |
| `AZAI_QMLP_CKPT` | `checkpoints/qmlp_leaf_stats42_search.pt` | ❌ **从未设过** | 只有单个 ckpt |
| `AZAI_LEAF_ANT_K` | `0` | ✅（0.005 / 0.144；0.05 打断） | |
| `AZAI_LEAF_BUILD_K` | `0` | ❌ **从未跑过对局** | `docs/plan_leaf_build_k_20261108.md` 只有计划，`match_results/` 无对应目录、`experiment_log.md` 0 命中 |
| `AZAI_LEAF_COIN_ALPHA` | `0` | ✅（0.1） | |
| `AZAI_LEAF_KILL_K` | `0` | ✅（0.01/0.03/0.05） | |
| `AZAI_LEAF_LIGHTNING_K` | `0` | ✅（0.05/0.10/0.20；0.5/1.0 跑了但没记读数） | |
| `AZAI_LEAF_TOWER_K` | `0` | ✅（−0.02/−0.05） | |

**一句话**：树级 17 个旋钮里，**只有 `PRIOR_MODE` 被真正设过**；`ROUNDS`（稀疏回合位置！）这个"最像超参"的
旋钮**从来没被扫过**，`TOPK`（文档自己建议的降本手段 8~16）和 `MASK=classmask` 也一次都没跑。

---

## 6. 若要重测：测哪个配置

### 6.1 推荐（唯一一个）

**v2 v3（per-decision，P0-1 已修）+ L4 候选优化，打 pin（绝对口径）**——完整 env：

```powershell
$env:AZAI_SEARCH="flat"
# --- 阶段1 候选生成（与 P1 逐字相同的 L4 档） ---
$env:AZAI_CAND_MODE="unified_single"
$env:AZAI_FORCE_SALVAGE_LIGHT="2"
$env:AZAI_CAND_LIGHT_HOLD_ONLY="1"
$env:AZAI_QNET_CKPT="checkpoints/qnet_terminal.pt"
$env:AZAI_QNET_S2_MIX="0.3"
# --- 阶段2：稀疏 UCB 二代（其余树参数全用默认，别再叠旋钮） ---
$env:AZAI_FLAT_SPARSE_UCB="1"
$env:AZAI_SPARSE_UCB_PERDECISION="1"
# （可选，只做对照不要同时开：AZAI_SPARSE_UCB_PRIOR_MODE="uniform"）
# --- 其余 = _us_vs_external.sh 的 BASE：AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt,
#     AZAI_MODE=pos-only, AZAI_POSPIN=mc_quiet, AZAI_FLAT_HORIZON=16,
#     AZAI_FLAT_ROLLOUTS=64, AZAI_FLAT_SEED=53 ---
# 对手臂 = BASE 原样（AZAI_CAND_MODE 默认 pin）
```
驱动：`bash code/test_match/_sparse_ucb_ladder_ab.sh` 加一档 `p3`（A = 上面这串 + dump，B = `$BASE;AZAI_CAND_VERBOSE=1`），
或直接 `ab_search_modes.py --seeds 100-107 --jobs 8 --paired-sides --flat-env "<上串>" --mcts-env "$BASE" --resume`。

### 6.2 为什么是它（两个理由，都不是"读数最高"）

1. **机制最硬但没测完**：v2 是**唯一有显著镜像优势**的一代（68.8%，Δhp +7.25±2.11，t95 不含 0），
   也是**唯一一次绝对口径都没测过**的一代（Q1）。而 v1 已经用两条 A 层读数把它钉在 50%/31%。
   继续测 v1 的边际信息 ≈ 0；测 v2 是把"最大的未知"变成已知。
2. **它的镜像优势与 v1 的镜像是同一把尺子**：v2 v3 的 B 臂**就是 v1**（per-candidate，同 seeds、同 harness、同 3072 迭代）
   ⇒ 68.8% 是"v2 相对 v1"的直接读数，不是跨批次传递。这是全项目里唯一一条"两代同场"的读数。

**不推荐**一上来就测 `v2 + PRIOR_MODE=uniform`：它同样是 68.8%，但在**未修**的 v2 上跑、Δhp 更软（±4.27），
且与 v3 从未同场；把它和 v3 叠在一起测会把"实现修复"与"先验抹平"两个变量混在一个臂里。
建议把它当**第二档**（同批 16 局）再排，而不是第一档。

### 6.3 与一代 50.0% / flat 75.0% 的关系（预期落点）

| 参照 | 读数 | 传递到"v2 打 pin"的粗估 |
|---|---|---|
| v1 打 pin（P1） | 50.0%（Δhp −2.31） | 若 v2 的镜像增益**能一半兑现**，约 **55~60%** |
| v1 vs v1-同代镜像（L0/L1） | 50.0% | 镜像对镜像 ≈ 1:1 传递，没有参考价值 |
| **v2 vs v1 镜像** | **68.8%**（Δhp +7.25） | 上限（全兑现）= 68.8% −(v1 50% vs pin 的缺口) ⇒ 不合理，**不会到 68.8%** |
| flat 打 pin（P1-B） | **75.0%**（Δhp +9.38，t95 不含 0） | v2 要"超过 flat"，需要兑现约 25pp 的镜像增益，**不太可能** |
| 历史"稀疏 vs flat 镜像差 6pp → 打 pin 差 25pp" | — | ⚠️ 反向证据：镜像**低估劣势** ⇒ v2 的 +18.8pp 镜像增益也可能被高估 |

⇒ **诚实预期：55~60%（"比 v1 好一点、仍明显不如 flat 的 75%"）**。
判定门槛建议先定死：**≥ 62.5%（10-6）才算"v2 值得继续"，< 50% 就直接判 v2 死**；
50~62.5% 之间只能算"v2 不比 v1 差"，需要再加 16-32 局。

### 6.4 成本（必须除以并行度）

**单决策**（文档实测口径）：
- v1 稀疏：**5.9 s/决策**（`sparse_ucb_impl_20261107.md:170`，整决策 wall 5875 ms，N=64、48 候选）
- v2 per-decision：**0.78 × v1 = 4.6 s/决策**（`sparse_ucb_perdecision_ab:§4`，同总迭代下的 wall 比，中位 0.78×）
- 对手 flat/pin 一侧：**3.1~3.4 s/决策**（`find_pin_search_config_20261119.md:187`）

**每局**：我方决策数 ≈ **343**（v2 A/B 的 A 臂 dump = 5483 决策 / 16 局）
⇒ 每局 CPU ≈ 343 × (4.6 + 3.3) ≈ **2,710 s ≈ 45 min**

**16 局**：
```
16 × 45 min = 12.1 h CPU
JOBS=8 → 12.1 / 8 ≈ 1.5 h wall
JOBS=6 → 12.1 / 6 ≈ 2.0 h wall
```
**交叉验证（实测 wall）**：v1 的 P1 16 局 `wall=108.5 min` @ JOBS=8（`match_results/sparse_ucb_p1_vs_pin_20261107/_run.log` 末行）、
L0 16 局 `wall=112.1 min`（`sparse_ucb_ladder_ab:94`）⇒ **历史"16 局 1.5-2 h"确实是并行口径**，
和上面 1.5 h 的算术一致（v2 更快，所以落在 1.5 h 而不是 2 h 上沿）。

> ⚠️ 若要 32 局（判 62.5% 门槛更稳）：×2 ⇒ JOBS=8 约 **3 h**、JOBS=6 约 **4 h**。别开 JOBS>8（本机 16 核，
> 单进程已吃 1 核 + 内存；历史 JOBS=8 是已验证的上限）。

---

## 7. 边界（这次没做的事）

- 没跑任何对局、没起子进程（遵守"机器上有 13 个 python 在跑 M20"的约束）；唯一"执行"是 grep/读文件。
- 没重算 C 层里那 64 局（`lk050`/`lk100`）的读数——**它们是零成本的现成数据**，
  跑 `analyze_value_ab_behavior.py --dir match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk050 --seeds 100-115`
  就能补上（建议下一个人顺手做）。
- 没验证"P1/P2 运行时的代码树是否真的等于 `5a41dff` 之前"——只用了时间戳（11:51/13:44/15:49 vs 23:28）
  与原文档的自述（`sparse_ucb_perdecision_review:77-79`）。若要硬证，得从 `seed*.log` 里找 bridge 打印的 commit。
- 没把 `light_s1hp / s1_buildrule / light_rule / cand_resample` 这 4 个"以 v2 为现役基座"的实验列进表：
  它们改的是阶段 1 或位置层，**两臂的树完全同款**，与"哪个稀疏 UCB 版本更好"无关。
