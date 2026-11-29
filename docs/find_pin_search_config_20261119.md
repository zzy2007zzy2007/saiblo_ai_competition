# 考古：`AZAI_CAND_MODE=pin`（"最强的那个搜索"）的完整配置与历史读数

- 日期：2026-11-19
- 性质：**只读考古**（未改任何代码、未跑对局；当时机器上有 `training_history/ppo_v3_m18_wide` 训练在跑）
- 任务来源：父 agent `session-05383a6f-a59c-4ffc-95ad-5fbbe950fab8`

---

## 0. 三句话结论（先读这个，否则后面的数字会读错）

1. **`pin` 不是一个开关，而是"什么都没设"的默认值**：`AZAI_CAND_MODE` 不设 ⇒ `pin` ⇒ 构造的搜索器**就是** `FlatRolloutGreedy`（`code/test_match/az_bridge_ai.py:1380-1459`，注释原文："`pin` 时**就是** `FlatRolloutGreedy`（同一个类）"）。所以"那个很强的搜索"的配置串里**根本没有 `AZAI_CAND_MODE=pin` 这一项**——它出现在 A/B 脚本里只是为了**显式钉住 B 臂**（如 `code/test_match/_shape_pin_ab.sh:36`、`_leaf_coin_alpha_scan.sh:60`）。
2. **候选粒度 = "先定类、再在类内抽位置"**：阶段 1 用 `mc_quiet` **安静 rollout** 只决定**一个类**（菜单 = `{闪电?} ∪ {HOLD} ∪ {(经济类, 位置网最热 4 个空格)} ∪ {(经济类, 我方每座塔格)}`）；阶段 2 把 **3 个头都钉成这个类**（`pinned=[_ccls]*3`），在**该类全部合法格**上按位置网 `action_map` 采样 **k×15=720 次**，去重后按出现次数取 top-**K=48** 个 bundle，交 `flat` 随机化 rollout 打分。
   ⇒ 这是**"类 + 位置"**没错，但**不是"位置网 top-1"**：位置是**按 softmax(t_pos=1.0) 采样**出来的（`bundle_mcts.py:1040-1047`），只有 `AZAI_CANDS=topk`（默认 `sample`）才是确定性 top-1/top-k。
3. ⚠️ **命名陷阱（最要紧）**：`rule_v4` 和 `亚军` 是**两个不同的对手**（`docs/project_history_digest.md:31-40`）：
   - `rule_v4` = `code/test_match/rv4_pkg/main.py`（**Python 重写**的作者参赛 AI，16/50）；
   - `亚军` = `其他版本ai/saiblo-30th-AI/.../ai_cpp_lure_v4.exe`（**C++ 本体**）。
   - **"100% 胜 rule_v4" 全部是对 Python `rv4_pkg` 测的**；同一套 pin 配置打**亚军本体**是 **0W-16L / 1W-31L / 4W-11L** 这个量级（§3.2）。⇒ 若用 `_us_vs_external.sh OPP=runnerup`（= 亚军 exe）去"复现 100%"，**结构上不可能复现**。

---

## 1. `pin` 候选生成到底怎么做的

### 1.1 入口与默认值（它是"什么都没开"）

```
code/test_match/az_bridge_ai.py:1380   _cand_mode = _env("AZAI_CAND_MODE", "pin").strip().lower()
code/test_match/az_bridge_ai.py:1427   # ⚠️ 只有 `AZAI_CAND_MODE=unified|shape_pin` 才换类；pin 时**就是** `FlatRolloutGreedy`（同一个类）。
code/test_match/az_bridge_ai.py:1428   _searcher_cls = FlatRolloutGreedy
code/my_ai/az_intent/flat_rollout_greedy.py:151-155
    # ── 统一候选生成（2026-10-29，`AZAI_CAND_MODE`；**默认 "pin" ⇒ 下面两处钩子恒不执行**）──
    self.cand_mode = "pin"
```

`pin` 时 `cand_mode` 的唯一后果：`flat_rollout_greedy.py:887` 的 `if getattr(self,"cand_mode","pin") == "unified"` 判空（两阶段复用开关恒 None）⇒ **预算公式 / rollout / 叶值网 / 选择规则逐字不变**。

### 1.2 阶段 1：`pos_pin=mc_quiet` 的**安静 rollout 类仲裁**（= 用户说的"MC rollout 取一些类"）

权威描述（**照抄** `docs/why_no_upgrade_20261028.md:64-88`，它逐行核对了现役 BASE）：

| 步 | 做什么 | 代码 |
|---|---|---|
| 1 | 建掩码（`intent_decoding=True`） | `bundle_mcts.py:658-661` → `decoder.py:119-228` |
| 2 | `pos-only` ⇒ **类被钉住**（整束只可能是一个类） | `bundle_mcts.py:677` |
| 3 | 钉哪个类：`pos_pin=mc_quiet` 的 MC 仲裁 | `bundle_mcts.py:695-912` |
| 4 | 3 个 head 同一类 + 位置抽样 | `bundle_mcts.py:870`（`pinned=[_ccls]*3`）、`:991`、`:1040-1047` |
| 5 | 每束逐条 `can_apply` 过滤 | `bundle_mcts.py:309` |
| 6 | flat rollout 给 48 束打分取 argmax | `flat_rollout_greedy.py:456-617` |

**候选菜单**（`mc_cells>0` 分支，现役 `AZAI_MC_CELLS=4`）：

```
bundle_mcts.py:735   _cands = [23]                      # 23 = HOLD 恒在
bundle_mcts.py:740   if (not self.mc_no_light) and _dq(...17) is not None: _cands.insert(0, 17)   # 闪电（买得起才进）
bundle_mcts.py:743   if self.mc_cells > 0:
bundle_mcts.py:756       for _i in _order[: max(1, int(self.mc_cells))]:      # 经济类 × 该类位置图最热 4 个空格
bundle_mcts.py:757           _cands.append((_c0, int(_xi[_i]), int(_yi[_i])))
bundle_mcts.py:759       for _tw in node.state.towers_of(int(node.player)):  # 经济类 × 我方每一座塔的格
bundle_mcts.py:760           _cands.append((_c0, int(_tw.x), int(_tw.y)))
```

其中"经济类"= **跨类不可比的启发式排序第 1 名**（`bundle_mcts.py:714-726`）：

```python
_hi = 16 if self.mc_no_downgrade else 17      # 类 0..16（排除超武）
for _c in range(0, _hi):
    if base_cls_mask[_c] and base_pos_mask[_c].any():
        _v = float(np.where(base_pos_mask[_c], _AM[_c], -np.inf).max())
        _econ_rank.append((_v, int(_c))); _econ_rank.sort(key=lambda x: -x[0])
_best_v, _economy = _econ_rank[0]
```

**"打出去 + 静默推进 N 回合看血量差"** = `mc_quiet.mc_quiet_choose`（`code/my_ai/az_intent/mc_quiet.py:166-274`）：

```python
mc_quiet.py:193   st = state.clone()                                   # ← 是 clone，绝不碰真实局面
mc_quiet.py:194   if t is not None: st.apply_operation_list(player, [Operation(...)])   # 候选那一手打下去
mc_quiet.py:197   if player == 1: st.advance_round()
mc_quiet.py:225-230   _sim = st.clone(); for _ in range(int(max_rounds)): _sim.advance_round()
                      leaves.append(_sim)                            # 现役 mc_score='net'：N=4 个叶子各推 16 回合
mc_quiet.py:232       scores[_key] = float(np.mean(value_fn(leaves, player)))   # 叶子批量值网取均值
```

- **N（推进回合数）= `AZAI_MC_HORIZON` = 16**（现役 BASE；`az_bridge_ai.py:1312` 默认 100，历史 A4 用的是 **256**）；
- **采样次数 = `AZAI_MC_NET_SAMPLES` = 4**（`az_bridge_ai.py:1338`，默认 4）；
- ⚠️ **打分口径别看错**：现役 `AZAI_MC_SCORE=net` ⇒ 分 = **叶子处值网均值**，**不是**终局 HP 差；只有 `AZAI_MC_SCORE` 不设时才是 `quiet_value()` 的**终局 HP 差**（`mc_quiet.py:46-74`，`diff = bases[0].hp - bases[1].hp`，clip ±1）。
- **推进是"谁都不出招"**：`quiet_value` 只调 `advance_round()`，**不调网络、不 apply 别的 op**（`mc_quiet.py:1-11` 原文："只把候选那一手打下去，然后让引擎'谁都不出招'地推进到终局"）。

**⚠️ 一个会让人误判的细节：`(类,x,y)` 候选里的 `x,y` 被丢掉了。**

```
bundle_mcts.py:883   _ccls = (int(_c[0]) if isinstance(_c, (tuple, list)) else int(_c))
bundle_mcts.py:884   pinned = [_ccls] * len(head_logits_list)
```
（`docs/why_no_upgrade_20261028.md:86-88` 原文："那个 `(x, y)` 被丢掉了，位置随后重新抽 ⇒ '选类×选格'实际退化成'选类'"。）
⇒ **MC 的位置选择不进结果**；"位置网 top-1" 只在 `AZAI_CANDS=topk` 下才真的发生（默认 `sample`）。

另外 `mc_quiet` 里还有两个**只在 `mc_cells` 分支之外才生效**的坑（现役 BASE 都关着）：
- 分差门控 `AZAI_MC_MARGIN`（默认 0 = 关）：分差 < τ ⇒ **不接管**，回落类头 argmax（`bundle_mcts.py:863-865`、`mc_quiet.py:261-264`）；
- 显式升级候选 `AZAI_MC_UPG`（默认 0 = 关）：唯一能塞进 `Operation(12,…)` 的通道，且**被选中就直接执行、不经过 48 束评估器**（`bundle_mcts.py:798-834`；`az_bridge_ai.py:2788-2792` 的 `_expl = getattr(mcts,'mc_last_explicit',None)` 直接 `return [Operation(...)]`）。**BASE 里不设它**，这也是历史上"pin 配置 0 次升级/局"的结构性原因。

### 1.3 阶段 2：48 束 × 64 次随机化 rollout（`AZAI_SEARCH=flat`）

```
flat_rollout_greedy.py:868-871
    # 预算自调节：总回合数 = 候选数 × N × h ≤ max_total_rounds
    per_candidate_rounds = max(1, self.max_total_rounds // max(1, n_cand * max(1, self.horizon)))
    n_rollouts = int(min(self.rollouts_per_candidate, max(1, per_candidate_rounds)))
flat_rollout_greedy.py:972-990
    for _ in range(self.horizon):          # h = AZAI_FLAT_HORIZON = 16
        self._random_actions(sim, _rng, _rctx, player, _round_idx)   # 随机化（对手侧）
        sim.advance_round()
        leaves.append(sim)
    scores[index] = float(self._leaf_values(leaves, player).mean())
flat_rollout_greedy.py:1046-1049
    if not np.isfinite(_selection).any() or (nanmax-nanmin) < 1e-9:
        best = int(np.argmax(priors))      # 退化回退：按先验（= 采样频次）
    else:
        best = int(np.nanargmax(...))      # ← 最终选择：**候选分数 argmax**（不是 visit 分布采样）
```

**候选数量**：
- 理论上限 = `AZAI_K` = **48**（`az_bridge_ai.py:1290`；`AZAI_K` 不设时默认 **1**，unified 模式才强制 48 —— `az_bridge_ai.py:1393-1395`）；
- **实际常见远小于 48**：`pin` 下 78% 的决策被 MC 钉在 **HOLD(23)** ⇒ 整束解出空束 ⇒ `n_cand=1`。实测分布 `n_cand==1` 占 **82.3%**、中位 **1**、p95 **48**（`docs/why_effective_candidates_collapse_20261028.md:262`；`docs/shape_pin_mode_20261102.md:86` 的 pin 臂 `n_cand p50=1 / p95=48`）。

**价格/合法性过滤**：有，但都是**掩码级**（`decoder.make_class_mask` / `make_position_masks`，`bundle_mcts.py:672-675`）+ 每束 `can_apply`（`bundle_mcts.py:1092`/采样路径） + 闪电"买得起才进 MC 菜单"（`bundle_mcts.py:740`）+ 升级候选的金币闸门 `if coins < _cost: continue`（`bundle_mcts.py:829-830`）。**没有**任何"预算/经济"层面的软过滤。

### 1.4 `pin` vs `unified`：候选集上的**结构性**差别（这就是"不是爱建塔的 unified"）

| | `pin`（现役/最强） | `unified`（`unified_cand.py`） |
|---|---|---|
| 谁生成候选 | `BundleMCTS._expand` 的 pos-only 路径（`bundle_mcts.py:691-1027`） | `UnifiedCandidateGen`（`unified_cand.py`，bandit + 位置游标） |
| 类轴 | **先仲裁出 1 个类**，3 头同钉（`pinned=[_ccls]*3`） | 类 UCB bandit 在决策内**联合**选类/组合 |
| 位置 | 该类**全部合法格**上按 `action_map` **采样** 720 次取频次 top-48 | 类内**位置游标**按网络先验 argmax→rank k+1 顺序走 |
| 候选规模 | 1~48（p50 **1**） | ~**47**（每决策都摆满建塔候选） |
| 结构上能否产升级 | **不能**（类 0 的束只能是 BUILD_TOWER；`docs/why_no_upgrade_20261028.md:125-129`） | 能（实测 28 次/局，`docs/free_exploration_strategy_arena_20261102.md:430`） |
| 实测互打 | **unified 打不过 pin**：`shape_pin` vs pin **1W-15L（6.25%）**、`unified_noupg` vs pin **0%**、unified 各先验臂 vs pin **0-4 全负**（`docs/shape_pin_mode_20261102.md:104`、`docs/noupg_mode_20261102.md:55`、`docs/qnet_prior_integration_20261102.md:96`） | 同左 |

⇒ 用户说的"**不是爱建塔的 unified**"在代码上就是：`pin` **先定类**（78% 定成 HOLD），类内位置只是配角。

---

## 2. 完整 `AZAI_*` 配置串（现役 `pin` + `flat`）

**唯一权威串**：`code/test_match/_us_vs_external.sh:68`（与 `_inject_vs_runnerup.sh:48` **逐字相同**，脚本 `:146-154` 有硬断言守着）：

```
AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;AZAI_DEPTH=4;AZAI_SAMPLE_MULT=15;AZAI_MODE=pos-only;AZAI_POSPIN=mc_quiet;AZAI_MC_EVERY=1;AZAI_MC_ROOTONLY=1;AZAI_MC_CELLS=4;AZAI_SKIP1=1;AZAI_TCLASS=0.5;AZAI_TPOS=1.0;AZAI_TEMP=1e-6;AZAI_POSPRIOR=off;AZAI_SEARCH=flat;AZAI_MC_HORIZON=16;AZAI_MC_SCORE=net;AZAI_MC_NET_SAMPLES=4;AZAI_FLAT_BATCH=32;AZAI_FLAT_HORIZON=16;AZAI_FLAT_SHARE_PREFIX=1;AZAI_K=48;AZAI_FLAT_ROLLOUTS=64;AZAI_FLAT_ROLLOUT_MODE=random;AZAI_FLAT_RANDOM_SIDE=opponent;AZAI_FLAT_PROB_MODE=decay;AZAI_FLAT_DECAY_C=1.0;AZAI_FLAT_DECAY_K=3.0;AZAI_FLAT_ROUNDS=49152;AZAI_FLAT_SEED=53
```

（`docs/why_no_upgrade_20261028.md:66-71` 逐字核过这一段，并注明 **没有** `MC_UPG / MC_UPG_TARGETS / MC_UPG_BONUS / MC_TOPK`。）

### 2.1 逐项含义（依据 = 代码里读 env 的那一行）

| env | 值 | 含义 | 依据 |
|---|---|---|---|
| `AZAI_CKPT` | `checkpoints/posnet_A_k5_m32.pt` | 三网 checkpoint（类/位置/价值同源） | `az_bridge_ai.py:1255+` 载入 |
| `AZAI_ITERS` | 256 | 树搜索迭代数；`flat` 下**基本不用** | `az_bridge_ai.py:1288` |
| `AZAI_DEPTH` | 4 | 树深度；`flat` 下不用 | `az_bridge_ai.py:1289` |
| `AZAI_K` | **48** | 候选 bundle 数上限（`_expand` 里 top-k 截断） | `az_bridge_ai.py:1290`；`bundle_mcts.py:1097` |
| `AZAI_SAMPLE_MULT` | **15** | 采样倍数 ⇒ 每决策 `k×15 = 720` 次 bundle 采样 | `az_bridge_ai.py:1291`；`bundle_mcts.py:682` |
| `AZAI_MODE` | `pos-only` | 搜索模式：**类钉死、只搜类内位置** | `az_bridge_ai.py:1304`；`bundle_mcts.py:691` |
| `AZAI_POSPIN` | `mc_quiet` | 钉哪个类 = **安静 rollout 的 MC 仲裁** | `az_bridge_ai.py:1305`；`bundle_mcts.py:709` |
| `AZAI_MC_EVERY` | **1** | 每一回合都做 MC 仲裁（vs 5 = 每 5 回合一次） | `az_bridge_ai.py:1315`；`bundle_mcts.py:733` |
| `AZAI_MC_ROOTONLY` | 1 | **只在根节点**仲裁（否则树上每个节点都仲裁 ⇒ ~20 min/局） | `az_bridge_ai.py:1321`；`bundle_mcts.py:732-734` |
| `AZAI_MC_CELLS` | **4** | MC 菜单放「经济类 × 位置图最热 4 个空格」+「经济类 × 每座我方塔格」 | `az_bridge_ai.py:1327`；`bundle_mcts.py:743-762` |
| `AZAI_MC_HORIZON` | **16** | 安静 rollout 推进的回合上限 **N**（`mc_score=net` 时是"每个叶子推 16 回合"） | `az_bridge_ai.py:1312`；`mc_quiet.py:226` |
| `AZAI_MC_SCORE` | `net` | 仲裁打分 = **叶子处批量值网均值**（不设 = 终局 HP 差） | `az_bridge_ai.py:1333,1354-1366`；`mc_quiet.py:213-235` |
| `AZAI_MC_NET_SAMPLES` | **4** | 每个候选采样几个叶子（4 × 16 回合） | `az_bridge_ai.py:1338`；`mc_quiet.py:222-232` |
| `AZAI_SKIP1` | 1 | 单候选时跳过迭代（pos-only 下 ~97% 回合命中，省 ~26×） | `az_bridge_ai.py:1306`；`bundle_mcts.py:1163` |
| `AZAI_TCLASS` / `AZAI_TPOS` | 0.5 / 1.0 | 类/位置采样温度（pos-only 下类温度**不生效**，类被钉死） | `az_bridge_ai.py:1300-1301` |
| `AZAI_TEMP` | 1e-6 | 最终决策温度 ≈ argmax | `az_bridge_ai.py`（`_env("AZAI_TEMP"`）|
| `AZAI_POSPRIOR` | `off` | 关掉"价值网当位置先验"这条替换通道（保持 `action_map` 原样） | `az_bridge_ai.py:1266-1272` |
| `AZAI_SEARCH` | **`flat`** | 阶段 2 用 `FlatRolloutGreedy`（扁平 rollout 评估器），取代 4 层树 | `az_bridge_ai.py:1371,1417-1459` |
| `AZAI_FLAT_ROLLOUTS` | **64** | 每候选 rollout 次数 N（上限；被预算压小） | `az_bridge_ai.py:1433`；`flat_rollout_greedy.py:871` |
| `AZAI_FLAT_HORIZON` | **16** | 每次 rollout 的回合数 h | `az_bridge_ai.py:1434`；`flat_rollout_greedy.py:972` |
| `AZAI_FLAT_BATCH` | 32 | 叶子值网的批大小（CPU 实测最优） | `az_bridge_ai.py:1437`；`findings_flat_rollout_vs_tree.md:33-34` |
| `AZAI_FLAT_SHARE_PREFIX` | 1 | 前缀树记忆化（相同前缀只算一次，省 21~91%） | `az_bridge_ai.py:1450`；`flat_rollout_greedy.py:931-951` |
| `AZAI_FLAT_ROLLOUT_MODE` | `random` | rollout 里**随机出招**（`idle` = 双方都不出招 = 确定性） | `az_bridge_ai.py:1442`；`flat_rollout_greedy.py:304-339` |
| `AZAI_FLAT_RANDOM_SIDE` | `opponent` | 只有**对手侧**随机出招（我方不动 ⇒ 测"这一手的抗性"） | `az_bridge_ai.py:1446`；`flat_rollout_greedy.py:322-323` |
| `AZAI_FLAT_PROB_MODE` | `decay` | 随机化概率 `p(r)=C·exp(-r/K)`（越靠后越少随机） | `az_bridge_ai.py:1447-1449`；`flat_rollout_greedy.py:248-250` |
| `AZAI_FLAT_DECAY_C` / `_K` | 1.0 / 3.0 | 上面那个 C 与 K（强随机配置，实测轨迹多样性远高于 0.3/1.0） | 同上 |
| `AZAI_FLAT_ROUNDS` | **49152** | 每决策总引擎回合预算（硬预算；`cand×N×h` 超了自动压 N） | `az_bridge_ai.py:1439`；`flat_rollout_greedy.py:868-871` |
| `AZAI_FLAT_SEED` | **53** | rollout 随机流种子（**不在 canonical 串里**；53 vs 61 轨迹 Jaccard 仅 8.1%，能挪 10-30pp 读数） | `az_bridge_ai.py:1445`；`docs/project_history_digest.md:70` |

**未设 = 关（且都关着）**：`AZAI_CAND_MODE`(→pin)、`AZAI_CANDS`(→sample)、`AZAI_SEED_STATE`(0)、`AZAI_PIN_K`(0)、`AZAI_MC_UPG`(0)、`AZAI_MC_TOPK`(0)、`AZAI_MC_TOP2`(0)、`AZAI_MC_M4`(0)、`AZAI_MC_MARGIN`(0)、`AZAI_MC_NO_LIGHT`(0)、`AZAI_ALWAYS_HOLD`(0)、`AZAI_MC_DUMP`(空)。

> 成本推算（`flat_rollout_greedy.py` 注释里的 62.7 µs/回合，C++ 引擎实测）：49152 回合 ≈ **3.1 s/决策** + MC 仲裁（`mc_score=net` 挂批量值函数后 0.82→**0.33 s**，`az_bridge_ai.py:1351-1353`）⇒ ~3.4 s/决策。

### 2.2 `pin` 的**变体清单**（历史上一共 4 类可区分的 pin）

| 变体 | 与现役 BASE 的差别 | 出处 | 备注 |
|---|---|---|---|
| **V1 = A4**（"100%"那个） | `AZAI_K=24`、`AZAI_MC_HORIZON=256`、**`AZAI_MC_CELLS` 不设(=0)**、`AZAI_FLAT_ROLLOUTS` 不设(=16)、`AZAI_FLAT_HORIZON` 不设(=64)、`AZAI_FLAT_ROUNDS=39000`、`AZAI_FLAT_ROLLOUT_MODE` 不设(=**idle**) | `code/test_match/_ab_2x2.sh:15-20,38` | MC 菜单**没有**"类×格"，打分是**终局 HP 差**（`MC_SCORE` 未设），阶段 2 是**确定性 idle** rollout |
| **V2 = 现役 BASE**（`k48/N64`） | 见 §2 的串 | `_us_vs_external.sh:68` | MC 16 回合 + `net` 打分 + `random` rollout |
| **V3 = `PIN_K=K`**（放宽类轴） | `AZAI_PIN_K=2/3/5`：把 720 次采样**轮流**分给 K 个类（MC 赢家 + `_econ_rank` 前几名 + HOLD/闪电），`pinned` 本身不动 | `bundle_mcts.py:1006-1027`；`az_bridge_ai.py:1346` | 把 `n_cand==1` 从 **82.3%→0.7%**、中位 **1→14**（K=2）；K=3→42、K=5→48。**A/B 中途因机器待机误判"卡死"而中止**（`docs/handoff_pin_k2_20261029.md`、`docs/pin_k2_ab_20261028.md`）——**没有结论性读数** |
| **V4 = `AZAI_CANDS=topk`** | 候选确定化：不采样，直接取"每头按 map 前 K 名"拼束 | `bundle_mcts.py:550-629`；`az_bridge_ai.py:1293` | 实测 **−10.2pp**（`docs/project_history.md:124`），**已否决** |

---

## 3. 历史读数（**必须按对手分开读**）

### 3.1 对 **`rule_v4`（Python `rv4_pkg/main.py`）** —— "100%" 的真实出处

| 日期 | 臂/配置 | 读数 | n | harness | commit / 证据 |
|---|---|---|---|---|---|
| 2026-10-21 | **A4 = `flat` + `MC_EVERY=1`**（= V1，pin 候选 + flat 评估器，`MC_HORIZON=256`、`K=24`、`MC_CELLS=0`、idle rollout） | **63W-1L-0D = 1.000**（正文写 63-1-0；另一处写作 64-0；终局血差均值 **+16.23**） | **64**（seeds **7..38** ×2 座位） | `_tmp_ladder.py --jobs=8 --ai0=code/test_match/az_bridge_ai.py --ai1=code/test_match/rv4_pkg/main.py` | run `20261021_135353_ab_2x2_mc_coverage`，`commit c60c590`；`docs/experiment_log.md:11660`、`docs/findings_flat_rollout_vs_tree.md:82`、`docs/project_history.md:368` |
| 2026-10-21 | A3 = `flat` + `MC_EVERY=5`（同臂族，只差仲裁覆盖度） | 57W-7L = **0.891**（+12.02 hp） | 64 | 同上 | 同上（`:81`） |
| 2026-10-21 | A1/A2 = `mcts`（树搜索，非 flat） × `{every5, every1}` | 0.656 / 0.672 | 64 各 | 同上 | 同上（`:79-80`） |
| 2026-10-21 | `flat`+`every5` 的 **MC_HORIZON 扫描** | H=256 → 0.891；**H=128 → 63-1 = 0.984**；H=64 → 0.946（56 局）；H=32 → 0.953 | 64/64/56/64 | 同上 | `_ab_horizon.sh`；`docs/experiment_log.md:11671` |

⚠️ **A4 的 1.000 已被它自己的内部对打判为"rule_v4 天花板假象"**：同配置 `MC_EVERY=1` vs `5` 的内部对打只有 **34W-30L = 53.1%（不显著）**，血差 +1.44 CI[−1.0,+3.8]（`docs/findings_flat_rollout_vs_tree.md:98-110`、commit `ceeae5d`）。原文教训："**所有 vs rule_v4 的读数在 0.89 以上都要打折，判别必须用内部对打**"（`:110`）。

### 3.2 对 **亚军本体（`cpp_lure_v4.exe`）** —— 同一套 pin 配置，读数量级完全不同

| 日期 | 配置 | 读数（W-L） | n | 证据（我逐局重算 RESULT 行） |
|---|---|---|---|---|
| 2026-10-21 | `cells4` + `every1` + H256（V1+`MC_CELLS=4`） | **1W-31L = 3.1%** | 32 | `match_results/ladder_logs/VS_RUNNERUP_cells4/`；`docs/project_history.md:383` |
| 2026-10-25 | **`k=48` + `FLAT_ROLLOUTS=64`（≈现役 BASE）** | **0W-16L = 0.0%** | 16 | `match_results/ladder_logs/VS_RU_k48rand/`（本报告重算）；`docs/prior_repair_20261023.md:582-592` 的 0W-15L 同源 |
| 2026-10-28 | 现役 BASE（E1 不注入臂） | 该批共 16 局（含 1 局 aborted） | 16 | `match_results/ladder_logs/INJECT_VS_RU_B/` |
| 2026-11-07 | 现役 BASE（`OPP=runnerup`，E1） | **4W-11L-1INVALID = 26.7%**（有效 4/15） | 16 | `match_results/ladder_logs/US_VS_RU_ECON/`（本报告重算） |

⇒ **"pin 配置对 rule_v4 很强" 与 "pin 配置对亚军很弱" 同时成立**，二者不是同一个对手（§0 第 3 条）。

### 3.3 "93.8%" 到底是哪一个（**逐条查清，别混**）

| 出现处 | 实际含义 | 对手 | n |
|---|---|---|---|
| `docs/az_action_factorization_idea.md:210-212`、`experiment_log.md:1400-1411` | **轴消融**：`joint` = `pos-only(argmax)` = **93.8%（30W-2L）** | **rule_v4**（`eval.py` 旧口径） | 32 |
| `docs/lightning_s1hp_vs_rule_20261117.md:169` | **`s1hp32` vs `rule` 位置层**，且**只在 `a_seat=1`**：128 局 **93.8%**（合并两座位则 75.0%） | rule_v4（旧 `catalog` vs `s1hp`） | 128 |
| `docs/checkpoints.md:378`、`docs/fireable_features_20261107.md:4,22` | **内部 A/B**：`unified_single + FORCE_SALVAGE_LIGHT=2 + CAND_LIGHT_HOLD_ONLY=1 + QNET_S2_MIX=0.3` **打 unified** 93.8% | **unified（我方自家人）** | 16 |
| §3.1 的 A4 | **对 rule_v4 的 63-1-0**（写作 1.000，非 93.8%） | rule_v4 | 64 |

⇒ **`93.8%` 一次也不是"pin 打 rule_v4"**。pin 打 rule_v4 的历史读数是 **98.4%（63-1）/ 100%（63-0）那一档**，且**已打折**（§3.1 末）。

---

## 4. 可直接运行的复现命令（本机）

### 4.1 复现"**pin+flat 打亚军**"（唯一能一键跑的口径）

```bash
# 仓库根目录；git-bash
JOBS=6 SEEDS="7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r" EXP=E1 OPP=runnerup \
  D:/Program\ Files/Git/bin/bash.exe code/test_match/_us_vs_external.sh
# 或用 run_logged.sh（推荐，自动记 commit/dirty/耗时）
bash code/run_logged.sh us_vs_runnerup_base_pin2026 \
  env JOBS=6 EXP=E1 OPP=runnerup bash code/test_match/_us_vs_external.sh
```

- `SEEDS` 默认就是 16 局 = `7..14` × 2 座位（`_us_vs_external.sh:46`），`7` = 我们执 P0，`7r` = 镜像执 P1；
- `OPP=runnerup` ⇒ 对手 = `其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/build/ai_cpp_lure_v4.exe`（`:53,63`），脚本会断言 DLL 齐全（`:136-141`）；
- ⚠️ **它跑的是"亚军 exe"**，不是历史 98.4% 的 `rv4_pkg`。若要复现历史上的 98.4%，必须换驱动：

```bash
# 复现 A4（对 rule_v4 = Python rv4_pkg）：V1 配置 + _tmp_ladder
AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt AZAI_ITERS=256 AZAI_DEPTH=4 \
AZAI_K=24 AZAI_SAMPLE_MULT=15 AZAI_MODE=pos-only AZAI_POSPIN=mc_quiet \
AZAI_MC_HORIZON=256 AZAI_MC_ROOTONLY=1 AZAI_MC_EVERY=1 \
AZAI_SKIP1=1 AZAI_TCLASS=0.5 AZAI_TPOS=1.0 AZAI_TEMP=1e-6 AZAI_POSPRIOR=off \
AZAI_SEARCH=flat \
D:/anaconda3/envs/pytorch-gpu/python.exe -u _tmp_ladder.py --tag=A4_REPRO --jobs=6 \
  --ai0=code/test_match/az_bridge_ai.py --ai1=code/test_match/rv4_pkg/main.py \
  7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r
```
（注：这里**故意不设** `MC_CELLS / MC_SCORE / FLAT_ROLLOUTS / FLAT_HORIZON / FLAT_ROUNDS / ROLLOUT_MODE` —— 与 `_ab_2x2.sh:15-20` 逐字一致，才是那个 63-1 的配置。）

### 4.2 成本估计（实测，不是推算）

- **单局墙钟**：现役 BASE 打亚军，`INJECT_VS_RU_B` 的 16 局逐局记录 = **31.3 / 34.5 / 34.2 / 32.9 / 35.3 / 37.9 min**（`match_results/ladder_logs/INJECT_VS_RU_B/_run.log`，`--jobs=8` 且当时另有批次并发）⇒ **单局 ~30-38 min**；
- **16 局总时长**：`JOBS=6` ⇒ 3 批 ≈ **1.6-1.9 h**；`JOBS=8` ⇒ 2 批 ≈ **1.1-1.3 h**（但见纪律）；
- **进程数**：`_tmp_ladder.py --jobs=J` ⇒ **J 个 python**（每局 1 个 `az_bridge_ai` 进程，我们的 AI 跑在同进程里）+ 每局 1 个对手 `exe`（非 python）。
  ⚠️ **纪律**：现在 `training_history/ppo_v3_m18_wide` 占 **9 个 python**（8 workers + 1）⇒ **J ≤ 6** 才不破"总 python ≤16"。建议 `JOBS=4~6`；
- **内存/磁盘**：每局 stderr ~0.2-0.4 MB（`MVS_STDERR_SUFFIX=1` 分名，不会互相覆盖）；16 局 ≈ 6 MB。

---

## 5. 哪个 `pin` 变体最可能是"那个很强的"？

**结论：V1（A4 配方）= `SEARCH=flat + POSPIN=mc_quiet + MC_EVERY=1`，`K=24 / SAMPLE_MULT=15 / MC_HORIZON=256 / MC_CELLS=0` 是最可能的候选，依据三条：**

1. **只有它的读数是"高到异常"的**：vs rule_v4 **63-1-0（98.4%）**，同批 A1/A2（树搜索）只有 0.656/0.672、A3（flat+every5）0.891 ⇒ **flat 评估器是主因（+23.5pp）**，而 A4 再加 `MC_EVERY=1`（`docs/findings_flat_rollout_vs_tree.md:75-84`）。这正是用户描述的"**第二阶段搜索用 rollout（`AZAI_SEARCH=flat` 那套）**"。
2. **它的候选生成方式与用户描述逐字吻合**：`pos_pin=mc_quiet` = "MC rollout 取类"（`mc_quiet.py:1-11`）、"打出去、静默推进看血量差"（`quiet_value`，A4 下**打分就是终局 HP 差**，`MC_SCORE` 未设 ⇒ 字面意义上的"看血量差"）、"类 + 位置"（3 头同钉 1 类，类内位置按位置图采样）。**现役 V2 把这几处都换掉了**（`MC_HORIZON` 256→16、`MC_SCORE` →`net`、`MC_CELLS` 0→4、rollout idle→random），所以"用户记忆里的那个强搜索"更像 V1 而不是 V2。
3. **但必须同时记住两条折扣**（否则会得出"我们能 100% 赢 rule_v4"的错结论）：
   - 该 1.000 已被内部对打打折到 **53.1%（不显著）**（§3.1）；
   - 它是对 **Python `rv4_pkg`** 测的；对**亚军 C++ 本体**，同族配置是 **0W-16L / 1W-31L**（§3.2）。

**次可能：V3（`PIN_K=2`）**——机制上"最像变强"的补丁（`n_cand==1` 82.3%→0.7%、中位 1→14），但**实验在 8 局处被机器待机打断、无结论**（`docs/handoff_pin_k2_20261029.md:1-12`）。若要做"把 pin 变强"的下一步，这是**唯一有机制证据、且还没被判死**的档。

**几乎可以排除：V4（`CANDS=topk`）**——实测 −10.2pp（`docs/project_history.md:124`）。

---

## 6. 复现这条考古本身（只读）

```bash
grep -n "AZAI_CAND_MODE" code/test_match/az_bridge_ai.py
sed -n '68p' code/test_match/_us_vs_external.sh
sed -n '691,1027p' code/my_ai/az_intent/bundle_mcts.py      # pin 的 pos-only 路径（含 mc_quiet）
sed -n '166,274p' code/my_ai/az_intent/mc_quiet.py          # 安静 rollout 仲裁
sed -n '856,1050p' code/my_ai/az_intent/flat_rollout_greedy.py  # 阶段 2
grep -n "CAND_MODE=pin" code/test_match/*.sh                # 所有显式钉 B 臂的 A/B 脚本
```

## 7. 本次考古的方法与局限

- **只读**：`grep` / `read` / 逐局重算 `match_results/**/RESULT seed` 行；**未跑任何对局、未起子进程**（机器上有训练）。
- 历史读数的**逐局重算**只对 `match_results/ladder_logs/` 下仍在的批次做过（`VS_RUNNERUP_cells4`、`VS_RU_k48rand`、`US_VS_RU_ECON`、`INJECT_VS_RU_B`）；`A4_flat_every1` 的 63-1-0 **采信文档记录**（该批 `match_results/ladder_logs/A4_flat_every1` 目录未在本机找到，`docs/project_history.md:561` 也标注"逐局原始日志重算未做、63-1-0 与 64-0 的矛盾未裁决"）。
- 未确认项：`AZAI_TEMP` 在 flat 路径下是否被读取（`flat_rollout_greedy.py` 的选择规则是 `argmax(scores)`，不读温度）——**标为未确认**。
