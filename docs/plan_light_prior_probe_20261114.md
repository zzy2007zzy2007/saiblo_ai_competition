# 计划：阶段 1 给闪电（类 17）高先验的离线探针（2026-11-14）

## 1. 要回答的问题

`AZAI_CAND_RESAMPLE=1`（decode 随机 shuffle + 不完整类组作废重采样）只把「③ 能放闪电的决策点里
候选清单含 op21」从 74.4%（B 臂）提到 **86.8%**（A 臂），但「进 top-k 之后被选中」（⑤）**基本没动**
（A 65.6% / B 66.7%，≈65%）。也就是说阶段 2（per-decision 稀疏 UCB）是当前瓶颈。

用户的想法：**阶段 1 给闪电类一个高先验** —— `_reset_decision` 里 `Q[17]` 初始成 `[light_prior]`
（而不是空表=均匀），让 bandit 一开始就倾向采样「单闪电 / 含闪电」的类组，看能不能把
**④ 闪电被选中** 顶上去。

本探针就是把这个旋钮**离线**打开，在 A/B 那批「能放闪电」的真实决策点上重跑两阶段搜索，
量 ③ / ④ / ⑤ 随 `light_prior ∈ {0, 0.5, 1.0, 2.0}` 的变化。

## 2. 实现（只加开关，不动部署默认）

`code/my_ai/az_intent/unified_cand.py`：

* `UnifiedCandidateGen.__init__(..., light_prior=0.0)` + 环境变量 `AZAI_CAND_LIGHT_PRIOR`
  （默认 `0.0` = **不启用**，`Q[17]` 仍是空表 ⇒ 与改动前逐位相同）；
* `_reset_decision` 里 `self.Q = {c: [] for c in self.legal}` **之后**：

  ```python
  if self.light_prior != 0.0 and LIGHTNING_CLS in self.Q:
      self.Q[LIGHTNING_CLS] = [float(self.light_prior)]
  ```

  语义 = 「闪电类已经有了一次观测，观测值 = `light_prior`（HP 量纲，闪电 idle rollout 分约 +0.3）」。
  量纲与 `Q[c]` 一致（阶段 1 的确定性 idle rollout 分），**不是** z-score ⇒ 扫地量 = 真·先验强度。

⚠️ 已知机制限制（要如实写进结论）：UCB 的 `n <= 0 → +inf` 分支**不动** ⇒ 先验只在
「闪电已经被采样过 ≥1 次」之后才通过 `_q_util`（玻尔兹曼加权）生效。所以这个旋钮的作用是
「**被试过一次之后，更频繁地被再选**」，不是「一开始就抢在其他臂前面」。

## 3. 局面来源与重建（部署口径）

* 决策点：`match_results/cand_resample_vs_incumbent_ab_20261114/res/dump_{a,b}/*.jsonl` 里
  `root_state.can_light == true` 的 `kind=decision` 行（A 38 + B 43 = 81 个）。
* 映射 `dump 文件 → (seed, side)`：dump 文件名只有 pid，**没有** seed。做法 = 从对局日志
  （`res/seed*_p*.log`，`--trace-ops` 的 `原文=... -> [Operation(...)]` 行）重放整局，得到逐决策
  指纹 `(round, player, coins0, coins1, cd_light0, cd_light1, ntowers0, ntowers1, nants0, nants1, hp0, hp1)`，
  再把 dump 文件里那串 `decision` 记录的指纹**整段匹配**到唯一的 (seed, side)。
  （与 `probe_lightning_cand_missing.py --stage index` 同一套思路，只是数据源从 `.replay.json`
  换成 `--trace-ops` 日志。）
* 重放：`GameStateFacade.initial(seed, cold_handle_rule_illegal=True)`（= AI 影子环境的构造口径，
  `az_bridge_ai.py:1534`），按日志里的 op 逐回合 `apply_operation_list` + `advance_round`；
  `(r, 0)` 的克隆在 op0 之前、`(r, 1)` 的在 op0 之后 op1 之前。
* 搜索器：**直接复用 `az_bridge_ai.build_engine()`**，并把日志里 `[bridge] AI0 spec: ... env={...}`
  那段 dict **原样写进 os.environ**（A 臂的 env：`AZAI_CAND_RESAMPLE=1 / FLAT_SPARSE_UCB=1 /
  SPARSE_UCB_PERDECISION=1 / K=48 / FLAT_SEED=53 ...`）⇒ 两阶段口径与采集时逐项相同
  （只把 `AZAI_SPARSE_UCB_DUMP` 关掉，dump 是只读诊断，不影响决策）。
* 阶段 2 的 RNG 依赖 `_decision_idx`（`perdecision` 的树种子 = f(rollout_seed, decision_idx)）
  ⇒ 每次搜索前把 `searcher._decision_idx = int(dump.decision) - 1`（`search()` 内部会 +1）⇒
  与采集当时同一条随机流。
* 基线臂（prior=0）对 **dump_a** 的点做保真校验：`bundles` 要与 dump 里记的 `cands[].bundle`
  逐条（含顺序）一致。dump_b 的点是另一套配置（resample=0），不做保真，只当额外局面用
  （统一按 resample=1 跑，见 §4）。

## 4. 口径与混杂（写死，避免事后挑指标）

* 所有决策点**统一按 A 臂（resample=1）配置**跑：这是"要部署的新现役"，四档先验之间只差
  这一个变量。dump_b 的点在 prior=0 下的 ③ 与它自己的 dump 记录不同（因为 resample 不同），
  这是**预期**的，不是 bug。
* 三个读数（一决策点一票）：
  * ③ = 候选清单里有任何 bundle 含 `op_type==21`；
  * ④ = `chosen_bundle` 含 op21；
  * ⑤ = ④ / ③（聚合口径：分子分母都先相加再除）。
* 成本：81 点 × 4 档 × 完整两阶段 ≈ 几分钟到十几分钟，**单进程**（采集还在跑，CPU 紧）。

## 5. 产物

* `code/test_match/probe_light_prior.py`（scan / index / probe / report 四个 stage）；
* `docs/light_prior_probe_20261114.md`（四档 ③④⑤ 表 + 结论：高先验能不能顶闪电选中）。

## 6. 判据（预注册）

* **能**：`light_prior > 0` 的 ④（或 ⑤）比 prior=0 **显著更高**（81 点同批配对 ⇒ 报配对差值 +
  McNemar 计数），且 ③ 不下降。
* **不能**：④/⑤ 基本不动（±3pp 内），或 ③ 掉了补回来（高先验把池挤成闪电束、顶掉别的候选）。
* 无论哪种，都要报 `N[17]`（闪电被采样次数）与池里含 op21 的条数 —— 说明"先验有没有真的
  改到阶段 1 的采样分配"。
