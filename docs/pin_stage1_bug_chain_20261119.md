# pin 搜索"第一阶段很好使"其实是若干 bug 叠加 —— 证据汇编与因果链（2026-11-19）

- 日期：2026-11-19
- 性质：**只读检索**（`grep` / `read` / 逐条核对代码行号；**未跑任何对局、未起子进程、未改代码**）
- 任务来源：父 agent `session-05383a6f-a59c-4ffc-95ad-5fbbe950fab8`
- 上游：`docs/find_pin_search_config_20261119.md`（pin 的完整配置与历史读数）
- 用户原话（逐字）：**"但那个很强搜索第一阶段很好使其实是一些bug叠加的结果，应该有文档（研究unified的时期）记录了这件事"**

> **本文回答的问题**：那句话有没有文档依据？有。而且不止一处——`docs/investigation_convergence_20261102.md`
> 把它写成了一句结论句，`docs/pin_save34_mechanism_20261105.md` 把三个"意外"逐个量化了，
> `docs/unified_rootcause_deepdive_20261101.md` 把"pin 把它藏起来 / unified 把它摆上台"写成了因果链。
> 本文把这些散落的记录按"bug → 行为 → 为什么看起来变强"重排，并明确标出哪几条后来被证伪。

---

## 0. 三句话结论

1. **"pin 一阶段很好使"在文档里有直白的定性结论**，原文：`docs/investigation_convergence_20261102.md:35`
   > "**pin 攒钱 ≠ 经济定价**：它是'位置网降级偏置（意外）× 值网不认金币（缺陷）× 闪电冷却（规则）'的巧合，不是任何正确的经济理解。"

   同文件 `:20` 写得更重：
   > "⇒ pin 攒钱是**位置网 bug（降级偏置）× 值网缺陷（不认金币）× 规则（闪电冷却）意外拼出来的效果**，不是我们该学的'经济定价'智慧。"

2. **它是"三层意外 + 一层异常吞噬"叠出来的**，不是单点 bug：候选菜单只取一个经济类（`bundle_mcts.py:725-726`）、
   而位置网对降级通道有 **~+109 logit** 的压倒性偏置 ⇒ 有塔时菜单**100% 没有建塔**（`pin_save34_mechanism_20261105.md:235`）；
   值网对金币的边际定价 ≈ 0（−0.78 HP/100 币）⇒ 卖塔必输给 HOLD ⇒ **HOLD 赢 77%**；
   闪电 90 币/35 回合冷却 ⇒ 钱停在 ≥90 等冷却（34% 决策 `coins≥90`）。
   **再加一层**：`int('op')` 一行 bug 让 MC 的显式升级通路**从落地起一次都没执行过**（`bundle_mcts.py:867-871`）。

3. **所以"那个强搜索"其实不强，只是 bug 把它的动作空间削成了"≈恒 HOLD + 偶尔成批建塔/卖塔"**。
   对 Python `rv4_pkg` 的 **63W-1L** 是打一个比它弱的容器；内部自战同一配方的关键差异只有 **53.1%（不显著）**；
   对亚军 C++ 本体 **1W-31L / 0W-16L / 4W-11L**。判读见 §6。

---

## 1. 检索范围与方法（可复现）

```bash
# ① 全 docs 扫"意外/巧合/歪打正着/bug 叠加"族词（469 命中，筛到本文引用的 ~30 条）
rg -n "歪打正着|凑巧|恰好|副作用|意外地|反而|阴差阳错|bug 叠加|巧合" docs/**.md
# ② 锁定"研究 unified 那段时间"的文档（2026-10-28 ~ 11-05）
ls docs | grep -E 'unified|pin|shape|handoff|project_history|actionnet'
# ③ 代码注释里的踩坑记录（本次任务的第 2 项要求）
rg -n "bug|意外|退化|塌缩|坍缩|丢掉|陷阱|警告|⚠" \
   code/my_ai/az_intent/bundle_mcts.py code/my_ai/az_intent/mc_quiet.py \
   code/my_ai/az_intent/flat_rollout_greedy.py code/my_ai/decoder.py
```

**实际精读的文档（12 篇，全部与"研究 unified / 诊断 pin"同期）**

| 文档 | 日期 | 为什么读它 |
|---|---|---|
| `docs/investigation_convergence_20261102.md` | 11-05 终版 | **"三层意外叠加"的权威定性句（§0 引的那两句）** |
| `docs/pin_save34_mechanism_20261105.md` | 11-05 | 把三层意外逐个量化（菜单普查 6182 点 + 分数审计 192 点 + 反事实菜单） |
| `docs/unified_rootcause_deepdive_20261101.md` | 11-01 | "pin 把病藏起来 / unified 把病摆上台"的因果链（Q1/Q2/Q3） |
| `docs/unified_why_worse_analysis_20261101.md` | 11-01 | 首次给出"候选生成把病藏起来"的说法（§2.4、§3 H3） |
| `docs/why_effective_candidates_collapse_20261028.md` | 10-28 | 78% HOLD / `n_cand p50=1` / 82.3% 的**原始测量**与消融 |
| `docs/why_no_upgrade_20261028.md` | 10-28 | 升级 0.0% 的根因、`int('op')` bug、三次"加升级更弱"的 A/B |
| `docs/handoff_pin_k2_20261029.md` | 10-29 | 唯一"修 bug 让它变强"的实验**为什么没有结论** |
| `docs/pin_k2_ab_20261028.md` | 10-28 | 预注册四档判据（含 C 档"现役的 HOLD 偏好是对的"） |
| `docs/unified_cand_ab_20261030.md` | 10-30 | "评估器系统性偏好 HOLD"的第一条量化 |
| `docs/shape_pin_mode_20261102.md` | 11-02 | pin 与"半 unified"（shape_pin）的对照：−18.5 hp |
| `docs/findings_flat_rollout_vs_tree.md` | 10-21/22 | **A4 63-1-0 的原始表 + 53.1% 内部对打 + 升级修好后仍 1W-31L** |
| `docs/az_action_factorization_idea.md` | 09-15 | "搜索增益 100% 在位置轴"这条**旧制度结论**的出处 |

代码注释（本次逐行读）：`code/my_ai/az_intent/bundle_mcts.py`（尤其是 690-950 的 pos-only 路径）、
`code/my_ai/az_intent/mc_quiet.py`、`code/my_ai/az_intent/flat_rollout_greedy.py`、`code/my_ai/decoder.py`。

---

## 2. Bug 清单（每条带 `文件:行号` + 原文）

按"它在因果链的哪一环"分四组。**摘录全部是原文**，只是用 `…` 标了省略处。

### A 组：让"类轴"塌成 1 个类的 bug（阶段 1 的直接施工方）

**A1. 菜单只取经济类排序的第 1 名，后 16 名全扔**

`code/my_ai/az_intent/bundle_mcts.py:718-726`
```python
_econ_rank = []
for _c in range(0, _hi):
    if base_cls_mask[_c] and base_pos_mask[_c].any():
        _v = float(np.where(base_pos_mask[_c], _AM[_c], -np.inf).max())
        if np.isfinite(_v):
            _econ_rank.append((_v, int(_c)))
_econ_rank.sort(key=lambda x: -x[0])
if _econ_rank:
    _best_v, _economy = _econ_rank[0]
```

后果（`docs/why_effective_candidates_collapse_20261028.md:86-87` 原文）：
> "⇒ **(a) 段把"24 个可选类"压成了 2 个**，而 `_econ_rank`（`bundle_mcts.py:718-726`）其实**已经把
> 17 个经济类排好序了**，只是 `_best_v, _economy = _econ_rank[0]`（`:726`）把后 16 名全扔了。"

**A2. 这个"跨类 argmax"排序本身不可比 —— 代码注释自己承认**

`code/my_ai/az_intent/bundle_mcts.py:765-766`（代码注释原文）
```
# ⚠️ 动机：现有菜单的经济候选实际上永远是"类 0 或类 16"（跨类 map 最大值不可比），
#    导致我们只会"铺一级塔 + 反复降级"、**从不升级**（对手 9.4 次升级/局）。
```

**A3. `pos-only` 把三个头全钉到这 1 个类上**

`code/my_ai/az_intent/bundle_mcts.py:883-884`
```python
_ccls = (int(_c[0]) if isinstance(_c, (tuple, list)) else int(_c))
pinned = [_ccls] * len(head_logits_list)
```

`code/my_ai/az_intent/bundle_mcts.py:730-731`（为什么只算一次）
```
# ⚠️ 成本：只算**一次** MC（三个 head 钉同一个类——与 argmax 下的既有一致性相同），
# 并用 `mc_every` 门控（实测：每回合 × 3 heads × 512 回合 rollout ⇒ ~20 min/局）。
```

**A4. 位置网对降级通道有 +109 logit 的压倒性偏置（真正让"经济类"永远是 16 的东西）**

`docs/pin_save34_mechanism_20261105.md:205-208`（原文表）
> | 类 | 0 | 1 | 2 | … | 15 | **16（降级）** |
> | 最大 action_map | −29.0 | −31.1 | −32.0 | … | −31.8 | **+79.4** |
> | 合法格数 | 32 | 33 | 33 | … | 33 | 1 |
>
> "⇒ 类 16 比最好的建塔/升级类高 **~109（原始 logit 单位）**。这不是边际偏好，是压倒性偏置"

同文 `:235` 原文：
> "⇒ **"有塔 ⇒ 经济类恒为 16 ⇒ 菜单恒无建塔"（5146/5146 = 100.0%，不是 83%、是全部）。**"

**A5. 塔格候选**不检查**类合法性 ⇒ 解出 `None` ⇒ 与 HOLD 平局 ⇒ 输给 HOLD**

`code/my_ai/az_intent/bundle_mcts.py:758-760`
```python
try:
    for _tw in node.state.towers_of(int(node.player)):
        _cands.append((_c0, int(_tw.x), int(_tw.y)))
```
`docs/why_effective_candidates_collapse_20261028.md:187-191` 原文：
> "1. **塔格候选不检查类合法性**（`:759-760`）：`(_c0, tw.x, tw.y)` 无条件追加。
>    当 `_c0` 非法时…这两条候选解码出 `None` ⇒ 状态与 HOLD 完全相同 ⇒ 分数与 HOLD **平局** ⇒ `max()` 取第一个 ⇒ HOLD。"

**A6. `MC_CELLS=0`（= A4 那个配方）会让塌缩**更严重**，平局 → 取菜单第一个 = HOLD**

`code/my_ai/az_intent/mc_quiet.py:269-272`
```python
_mx = max(scores.values())
_ties = [c for c, v in scores.items() if abs(float(v) - float(_mx)) < 1e-9]
_ops = [c for c in _ties if isinstance(c, (tuple, list)) and len(c) >= 2 and c[0] == 'op']
best = _ops[0] if _ops else max(scores, key=lambda c: scores[c])
```
`docs/why_effective_candidates_collapse_20261028.md:177-183` 原文（同一批 1518 个决策点的消融）：
> | `MC_CELLS=4`（现役） | 82.3% | 1 | 23:78.0% / … | **3.2%** |
> | `MC_CELLS=0` | **92.1%**（更差） | 1 | 23:91.6% / … | **68.2%** |
>
> "⇒ 关掉 4 格候选后**更塌**…`mc_quiet.py:272` 的 `max(scores, key=…)` 在平局时取**菜单第一个**（= HOLD，`:735`）
> ⇒ HOLD 涨到 91.6%。"

### B 组：异常吞噬类 bug（让"某个动作类永远不出现"，看起来像模型问题）

**B1. `int('op')` —— 升级动作**从落地起一次都没被执行过**

`code/my_ai/az_intent/bundle_mcts.py:867-871`（注释原文）
```
# ⚠️ 2026-10-22 修：**必须先判 'op' 候选再取 int(_c[0])**。
#    原来 `_ccls = int(_c[0])` 写在前 ⇒ 当 _c = ('op', 12, tid, tgt) 时
#    `int('op')` 抛 ValueError ⇒ 被下面的宽 except 吞掉 ⇒ 走 fallback ⇒
#    **mc_last_explicit 永远为 None ⇒ 升级动作从落地以来一次都没被执行过**
#    （实测：30 个真实中局里升级候选 27 次进菜单、中位排名 2.0、被选中 0 次）。
```

`docs/findings_flat_rollout_vs_tree.md:164-165` 原文（**这条最值得读，因为它记录了三次误诊**）：
> "对亚军的 32 局里我们 **0 次升级**（对手 8.2%）。我先后归因为"值网不认可升级""需要重训"
> "需要照抄亚军的硬编码奖励"——**全部是错的**。真正原因是 `bundle_mcts.py` 里的一行"

同文 `:188-189` 原文（教训）：
> "⇒ 教训：**宽 `except` 会吞掉"选择成功但执行失败"这类错误**，表现为"某个动作类永远不出现"，
> 看起来像模型/数据问题，实际是一行 API 误用。"

**B2. `_ccls` 漏赋值 ⇒ `NameError` ⇒ 仲裁整体失效，"只会放闪电"**

`code/my_ai/az_intent/bundle_mcts.py:879-882`
```
# ⚠️ 2026-10-22 二次修：**这里必须给 _ccls 赋值**。
#    上一版把它漏在 else 外面 ⇒ 非「升级」候选时 `pinned=[_ccls]*3`
#    抛 NameError ⇒ 被宽 except 吞掉 ⇒ 仲裁整体失效，
#    表现是"只会放闪电、建塔/降级全为 0"（实测 8 局 51 个 op 全是闪电）。
```

**B3. `pinned` 未赋值 ⇒ `UnboundLocalError` ⇒ 该局 aborted**

`code/my_ai/az_intent/bundle_mcts.py:905-908`
```python
except _McSkip:
    # ⚠️ 必须**给 pinned 赋值**：mc_quiet 分支里 pinned 只在"接管/异常回退"两条路上被赋值，
    #    少了这一条 ⇒ `UnboundLocalError: pinned`（2026-10-07 冒烟实测，该局 aborted）。
    self.mc_skipped += 1
    self.mc_last_explicit = None
    pinned = [int(np.argmax(hl)) for hl in head_logits_list]
```

**B4. `mc_quiet` 里 `_key` 未赋值 ⇒ MC 静默瘫痪**

`code/my_ai/az_intent/mc_quiet.py:199-202`
```
# 2026-10-18 修（两个真 bug）：
#   ① `_key` **先赋值**（原来 selfspend 分支在赋值前就 `scores[_key]` ⇒ UnboundLocalError
#      ⇒ 被 bundle_mcts 的宽 except 吞掉 ⇒ MC 静默瘫痪、回退类头 argmax）；
#   ② 评分走**单一 if/elif 链**（原来 bidir 的分数会被后面的安静分数无条件覆盖）。
```

**B5. 宽 `except` 的元级教训（这条决定了"为什么不查注释会误判"）**

`code/my_ai/az_intent/bundle_mcts.py:912-915`
```python
except Exception as _exc:  # noqa: BLE001
    # 2026-10-22：**必须把异常内容打出来**。
    # 教训：`int('op')` 在这里被吞了整整一晚，导致"升级塔"这个动作类
    # 从未被执行，而计数器 mc_fallback 只在计时日志里输出 ⇒ 完全看不见。
```

**B6. dump 行被吞 ⇒ 据此**误判**过"升级候选从没进菜单"**

`code/my_ai/az_intent/bundle_mcts.py:895-897`
```
# ⚠️ 候选可能是 int（类）或元组（('op',12,id,tgt) / (类,x,y)）：
#    原来写 `int(x[0])` ⇒ 遇 'op' 抛异常 ⇒ **整行被 except 吞掉**（静默丢样本，
#    2026-10-07 我据此误判"升级候选从没进菜单"）。
```

**B7. `upgrade_tower_cost(int)` ⇒ `AttributeError` ⇒ 被自己的 `except: continue` 吞掉 ⇒ 升级候选归零**

`code/my_ai/az_intent/bundle_mcts.py:818-822`
```
# ⚠️ `upgrade_tower_cost` 要的是 **TowerType 枚举**，不是 int。
#    2026-10-22 我第一版写成 int(_tgt) ⇒ AttributeError
#    ('int' object has no attribute 'value') ⇒ 被我自己的
#    `except: continue` 吞掉 ⇒ 升级候选直接归零。
```

**B8. 第一版把"升级候选"写成 `elif` 链 ⇒ 建塔直接归零**

`code/my_ai/az_intent/bundle_mcts.py:797`
```
# ⚠️ 必须**可加**（不能挤掉经济候选）：第一版写成 elif 链 ⇒ 建塔直接归零（冒烟实测 0 建塔）。
```

### C 组：坐标 / 位置类 bug（"x,y 被丢掉"的完整发现经过）

**C1. MC 的 `(类, x, y)` 里 `x, y` 在调用方被丢掉 —— 这是"选类×选格"退化成"选类"的那一刀**

`code/my_ai/az_intent/bundle_mcts.py:883`
```python
_ccls = (int(_c[0]) if isinstance(_c, (tuple, list)) else int(_c))
```
`code/my_ai/az_intent/mc_quiet.py:273`（返回处的注释原文，**发现经过就写在这里**）：
```python
# 返回「最优候选」本身（可能是 (类,x,y)）；调用方取 [0] 当钉住的类
return best, scores
```
`docs/why_no_upgrade_20261028.md:86-88` 原文：
> "⚠️ 注意菜单里的"选格"候选**只带类号**：`mc_quiet_choose` 返回 `(类, x, y)`，调用方取 `_ccls = int(_c[0])`
> （`bundle_mcts.py:858-870`）⇒ **那个 `(x, y)` 被丢掉了**，位置随后重新抽（第 4 步）。
> 所以"选类×选格"实际退化成"选类"，**塔格信息不起作用**。"

**C2. 与之配套的 `action_map` 轴序 bug：`[y][x]` 写成 `[x][y]` 的转置**

`code/my_ai/az_intent/mc_quiet.py:156-159`
```
# ⚠️ 2026-10-22 修：**action_map 的空间轴是 [x][y]**（decoder 里 x, y = unravel_index(...)，
# make_position_masks 也写 mask[ch, x, y]）。原来写成 [y, x] 是转置 ⇒ 调用方传真 (x,y) 时
# 解码会落到转置格：空格变成在那儿建塔、非法格退化成第一个合法格 ⇒
# **本该表达升级的塔格候选静默失效**（无任何日志）。
```

**C3. 更阴的一处：`np.where` 的返回值命名错 + 取值错，**两个错互相抵消**所以"表面没坏"**

`code/my_ai/az_intent/bundle_mcts.py:748-751`
```
# ⚠️ 2026-10-22：np.where 返回 (axis0, axis1) = **(x_idx, y_idx)**，
# action_map 的空间轴也是 [x][y] ⇒ 变量名改为 _xi/_yi，append 传 (x, y)。
# （原 `_ys,_xs` 命名 + 传 (y,x) 与 _decode_class_op_at_cell 里的转置
#   互相抵消，所以表面没坏；只修一边就会坏到另一个方向。）
```

> **这批 C 组是"为什么 x,y 被丢掉这件事拖了这么久才被发现"的直接解释**：
> 位置错了两处（C2、C3）而这两处**互为逆变换**，所以从行为上根本看不出错；
> 而把 `(x,y)` 丢掉（C1）之后，C2/C3 更是彻底不影响结果 ——
> 相当于"位置这一段代码写错了，但错的那部分从未被使用"。

**C4. 升级费用的掩码按**当前**塔型取常数 ⇒ 二级升三级乐观 140 金**

`code/my_ai/decoder.py:206-214`
```python
step = upgrade_step(tower_type, target_type)
if step is not None:
    cost = (
        LEVEL2_TOWER_UPGRADE_COST
        if tower_type in (TowerType.BASIC, TowerType.HEAVY, TowerType.QUICK, TowerType.MORTAR, TowerType.PRODUCER)
        else LEVEL3_TOWER_UPGRADE_COST
    )
    mask[ch, x, y] = state.coins[player] >= cost
```
`docs/why_no_upgrade_20261028.md:55-60` 原文：
> "而 `decoder.py:209-213` 的**位置掩码**按**当前塔型**选常数（当前是 HEAVY 时也取 60）⇒
> 对"二级塔升三级"这一步掩码**乐观 140 金**…这是**另一个**小 bug，不是本文的主因（我们连二级塔都没有）。"

### D 组："配了但没生效"的开关（很容易让人做出错归因）

| # | 开关 | 为什么没生效 | 原文出处 |
|---|---|---|---|
| D1 | `AZAI_TCLASS` | `pos-only` 下类被钉死，温度采样整段不执行 | `why_effective_candidates_collapse_20261028.md:155-167`："…逐项相同（连 `n_cand` 直方图的每个格子都一样）⇒ 上游那句"`TCLASS` 在 pos-only 下完全不生效"**成立**。" |
| D2 | `AZAI_MC_TOPK` / `TOP2` / `M4` | `mc_cells>0` 时被 `elif` 掉（`bundle_mcts.py:763`） | `why_no_upgrade_20261028.md:150`："这个分支是 `if mc_cells>0: … **elif** mc_topk>0:` ⇒ **`MC_CELLS>0` 时 `MC_TOPK` 完全死掉**" |
| D3 | `AZAI_SKIP1` | 唯一消费者在 `BundleMCTS.search()`，而 flat 覆盖了它 | `why_effective_candidates_collapse_20261028.md:192-194`："**`AZAI_SKIP1=1` 在 flat 下不生效**…⇒ 候选只有 1 条时**照样跑 1×64×16 = 1024 回合**（白烧）。" |
| D4 | `AZAI_MC_NET_SAMPLES=4` | `advance_round()` 完全确定 ⇒ 4 个叶子逐位相同 | `pin_save34_mechanism_20261105.md:60-62`："**`net_samples=4` 是 4 倍成本、0 方差**…4 个叶子**逐位相同** ⇒ 均值 = 单次前向。" |
| D5 | `AZAI_MC_MARGIN` 门控 | 部署值 = 0 ⇒ 整段不执行 | `pin_save34_mechanism_20261105.md:195`："部署 `AZAI_MC_MARGIN` 不设 = **0** ⇒ `mc_quiet_choose` 里那段 `if margin_gate and …` **整段不执行**" |
| D6 | `AZAI_MC_UPG`（三次 A/B 都更弱） | 不是漏配，是**实测更弱**才关的 | `why_no_upgrade_20261028.md:296-301`："⇒ 这三组都是"**加升级候选 ⇒ 自对弈更差**"。这就是 BASE 里不设 `AZAI_MC_UPG` 的真实原因…**不是漏配**。" |

**D6 的三行原始读数**（`docs/why_no_upgrade_20261028.md:296-298`）：

| 运行目录 | 配置 | n | A 胜率 |
|---|---|---|---|
| `runs/20261022_100436_ab_upg1_vs_none` | quiet + `MC_UPG=1` | 64 | **23.4%** |
| `runs/20261022_112332_ab_upg_alltgts` | quiet + `MC_UPG=1` + `UPG_TARGETS=4` | 32 | **18.8%** |
| `runs/20261022_221757_ab_upg_under_net` | **net 评分** + `MC_UPG=1` + `UPG_TARGETS=4` | 32 | **31.2%** |

---

## 3. 因果链：bug → 行为 → 为什么看起来"让搜索变强"

### 链 1（**主链**）"它会攒钱、忍得住" = 三层意外拼出来的假象

```
[bug A1] 菜单只取 _econ_rank[0]，后 16 个经济类全扔
   ＋ [bug A4] 位置网对降级通道 +109 logit 的压倒性偏置
   ⇒ 有塔时经济类恒为 16（5146/5146 = 100%）；菜单恒无建塔（83.4% 的决策点）
        ↓
[bug A1 的下游] 非 HOLD 选项只剩「卖塔 / 闪电」
        ↓
[缺陷（不是 bug，是标签结构）] 值网对金币边际定价 ≈ 0（−0.78 HP/100 币）、塔 +0.82 HP/座
   ⇒ 卖塔（丢 0.82 HP 换 0.2~0.3 HP）必输给 HOLD
        ↓
[行为] HOLD 赢 77%（"有建塔候选时 HOLD 只赢 10%"）⇒ 钱只进不出
        ↓
[规则] 唯一大额出口 = 闪电（90 币 / 35 回合冷却）⇒ 钱爬到 90 后停在账上等冷却（≥90 点里 91% 是 cd>0）
        ↓
[观感] 34% 的决策点 coins≥90、终局 235 币、外战血差 +21.5（vs unified +0.25）
   ⇒ 看起来"它懂经济、会攒大招"
```

**原文依据（逐条对位）**

- 三层归因：`docs/investigation_convergence_20261102.md:18-20`
  > "真正机制（三层意外叠加）：① 位置网对**降级通道(类16)** 有压倒性偏置（~+109 logit）→ 阶段1 菜单只取一个经济类 ⇒ 有塔时菜单**没有建塔**（83.4% 决策点）；② 值网不认金币（币系数 ≈ −0.78 HP/100币）→ 卖塔亏 → HOLD 赢 77%；③ 闪电 90 币/35 冷却 → 钱停在 ≥90 等冷却。"

- HOLD 是**评分正确、菜单错误**：`docs/pin_save34_mechanism_20261105.md:279-280`
  > "⇒ **有建塔候选时 HOLD 只赢 10%（建塔赢 90%）；只有卖塔候选时 HOLD 赢 83%。**
  > 所以 pin 的 HOLD **不是"不想花钱"，是"菜单把'花钱'换成了'卖塔'，而卖塔确实亏"**。"

- 反事实菜单（关键实验，80 个点）：`docs/pin_save34_mechanism_20261105.md:306`
  > "⇒ **如果那 83.4% 的"没有建塔"的回合里菜单上有一个建塔候选，pin 会在 ~75% 的回合改去建塔。**"

- **为什么"看起来"变强**：`docs/unified_rootcause_deepdive_20261101.md:21`
  > "pin+flat 把这条病**藏**起来（MC 仲裁 78% 钉 HOLD、`n_cand=1`、根本不摆降级候选）；
  > 统一搜索每回合把"降级退款"摆上台，值网一逮到就选，叠上"建塔→变穷→只剩降级合法"的贫困陷阱，把病放大成建塔↔降级的烧钱循环。"

- 同一句的更短版本：`docs/unified_why_worse_analysis_20261101.md:131`
  > "pin 下这条病被候选生成"藏"起来了（n_cand=1、不给降级选项）；unified 每回合把降级摆上台，值网**每次都挑** ⇒ 病被放大成 churn。"

### 链 2（"阶段 2 的 48 束 × 64 次 rollout 很强"）= 82.3% 的决策里它根本没做选择

```
[bug A3 + A6] 整束被钉成 1 个类；HOLD 的候选基数 = 1（空束）
   ⇒ 720 次采样（k=48 × mult=15）解出**同一个空束**
   ⇒ 送进 flat rollout 的候选数 n_cand = 1（p50=1，82.3% 的决策）
        ↓
[结构后果] n_cand=1 时 flat 的 argmax 是恒等函数 ⇒ **阶段 2 评估器在那 82.3% 里不改变任何决策**
   同时 [D3] AZAI_SKIP1 在 flat 下不生效 ⇒ 这 1 条候选照样烧满 1×64×16 = 1024 回合
        ↓
[观感] "我们每决策 49,152 回合预算的强搜索" —— 实际 82.3% 的决策里，
   这笔预算花在"给唯一那条候选打分"，而打分结果不影响动作
```

**原文依据**

- 根因一句话：`docs/why_effective_candidates_collapse_20261028.md:20-24`
  > "**一句话根因**：`bundle_mcts.py:884` 的 `pinned=[_ccls]*3` 把 **720 次采样（`k=48 × sample_mult=15`）
  > 全部钉在一个类上**，而那个类由 `mc_quiet` 仲裁选出——**真实对局里 78.0% 的决策它选的是类 23（HOLD）**
  > …⇒ **不是去重规则把 48 条并成 1 条，是 720 次采样只产出了 1 条不同的束**"

- 分布：`docs/why_effective_candidates_collapse_20261028.md:107-112`
  > `n_cand` = 1 占 **82.3%**；"中位 **1**、均值 5.9、`≥28` 只占 **9.1%**。"

- 预算白烧：`docs/why_effective_candidates_collapse_20261028.md:192-194`（D3 已引）

- **A4（63-1-0 那个配方）恰好是塌得最狠的变体**：A4 = `MC_CELLS` 不设（=0）。
  同批 1518 个决策点的消融 `MC_CELLS=0` ⇒ `n_cand==1` **92.1%**、HOLD **91.6%**
  （`docs/why_effective_candidates_collapse_20261028.md:178`）。
  ⚠️ 这条是"在 BASE 的局面上做单变量消融"得到的代理读数，**不是**在 A4 的局面上直接测的
  （A4 的 `match_results/ladder_logs/A4_flat_every1` 目录本机没找到，见 `docs/find_pin_search_config_20261119.md:307`）。

- **反向校准**：把仲裁整段关掉（≈裸 argmax）只剩 **0.0312**（`docs/actionnet_retrain_summary.md:257`）
  ⇒ 说明**强度的大头来自"MC 仲裁 + 候选收缩"这一层**，而不是 48 束的 rollout 评估器。

### 链 3（"搜索的增益 100% 在位置轴"）= 一个在**类头坍缩**制度下测出来的结论，被当成通用结论用了很久

这条不是 pin 的 bug，而是**pin 的 bug 污染了一条方法论结论**，属于用户记忆里的"那个时期"。

```
[旧制度] 类头坍缩到闪电 ⇒ argmax 类常不可执行 ⇒ class-only 与 raw **逐回合 100% 相同**
   ⇒ 测得 joint 93.8% ≡ pos-only(argmax) 93.8%（30W-2L，连输的两局都一样）
   ⇒ 推论"搜索增益 100% 在位置轴，类轴贡献 0"
        ↓
[后果] 工程重心压在位置网（posnet 重训 / vprior / s1hp 等一长串），类维长期被当成"没有信号"
        ↓
[后来更正] 现行制度（pos-only + mc_quiet）下，类维 = +64.9pp、位置维 = +13.3pp ⇒ **类维才是主战场**
```

**原文依据**

- 旧结论出处：`docs/az_action_factorization_idea.md:210-215`
  > | ① joint | **93.8%**（30W/2L）| … |
  > | ② class-only | 53.1%（17W/15L）| 99.2% | **100.0%** | … |
  > | ③ pos-only(argmax) | **93.8%**（30W/2L）| **2.8%** | 97.2% | … |
  > "**结论：增益 100% 在"位置"维，动作类维贡献为 0。**"

- 当时就已经写下的**限定条件**（可惜没被执行）：`docs/az_action_factorization_idea.md:225`
  > "**保留**：当前类头已坍缩，此结论可能是坍缩的后果，类头训好后需重测。"

- 更正：`docs/actionnet_retrain_summary.md:330-332`
  > "**⚠️ 另一条更正（用户追问）**：§10 结论 3 里"搜索增益 100% 在位置维"来自**旧制度**（类头坍缩到闪电、掩码后 91% 回合 HOLD，
  > 见 `az_action_factorization_idea.md` L75/L90/L177/L227-239）✗ ⇒ **不可迁移到现在**：现行制度下类维归 MC 仲裁，
  > 而实测"有仲裁 0.6797 vs 无仲裁 0.0312（+64.9pp）" ⇒ **类维才是主战场** ✓。"

- 二维价值表：`docs/actionnet_retrain_summary.md:341-344`
  > | **类**（MC 仲裁）| **+64.9pp** | `MC_EVERY=100000` ⇒ `p̂ = 0.0312`（vs 0.6797）|
  > | **位置**（MCTS 搜索 vs 图 argmax）| **+13.3pp** | `POSARGMAX` ⇒ `p̂ = 0.5469`（vs 0.6797）|

### 链 4（副链）`int('op')` bug 造成的"没有升级"被误读成"值网不行"

```
[bug B1] int('op') 抛 ValueError → 被宽 except 吞 → mc_last_explicit 永远 None
   ⇒ 升级 op 从落地起**一次都没发出去**（对亚军 32 局 0 次，对手 8.2%）
        ↓
[误诊] "值网不认可升级" → "需要重训" → "需要照抄亚军的硬编码奖励"
        ↓
[真因揭露（10-22）] 一行 API 误用。修好后 30 局面里升级被选中 12/30（40%）
        ↓
[但] 修好后打亚军 **仍 1W-31L**，局面形态与修之前几乎一致 ⇒ **升级不是那 30 分差距的原因**
[并且] 三次自对弈 A/B 都是"加升级更弱"（23.4% / 18.8% / 31.2%）
```

原文：`docs/findings_flat_rollout_vs_tree.md:217-220`
> "但**局面形态和 1W-31L 时几乎一致**：进行中的对局里大多数是「我们基地 0、对手剩 24–37 血」。
> ⇒ **升级不是那 30 分差距的原因**。下一步应转向经济管理（对手常囤到 300–600 金币做一次性大动作，
> 我们中位只有 59）与评估精度，而不是继续加动作表达。"

---

## 4. 已被后来的实验**证伪 / 更正**的判断（**读旧文档时必须避开这些坑**）

| # | 曾经的判断 | 现在的状态 | 更正依据（原文） |
|---|---|---|---|
| F1 | **"搜索增益 100% 在位置轴"** | ❌ **已更正**（旧制度产物；现行制度类维 +64.9pp ≫ 位置维 +13.3pp） | `docs/actionnet_retrain_summary.md:330-332` |
| F2 | **"pin 的 78% HOLD 是类头塌缩"** | ❌ **已更正**：真因是「位置网对类 16 的压倒性偏置 + 只取一个经济类」 | `docs/pin_save34_mechanism_20261105.md:251-252`："`docs/why_effective_candidates_collapse_20261028.md` 早就量到"78% 的决策被钉在 HOLD 类"，但当时归因到"类头塌缩"；本节的普查把上游原因定到了**位置网对类 16 的压倒性偏置 + 只取一个经济类**。" |
| F3 | **"pin 攒钱是因为它会做经济定价 / 值网觉得金币值钱"** | ❌ **已证伪**（是意外掩盖；值网币系数 ≈ −0.78 HP/100 币，符号还是负的） | `docs/investigation_convergence_20261102.md:35`；`docs/pin_save34_mechanism_20261105.md:292-293`："所以"pin 攒钱是因为值网觉得金币值钱"这条**是错的**" |
| F4 | **"我们从 0 次升级是因为值网不认可升级 / 要重训 / 要抄亚军奖励"** | ❌ **三次误诊全部推翻**：真因是 `int('op')` | `docs/findings_flat_rollout_vs_tree.md:164-165`（"**全部是错的**"） |
| F5 | **"修好升级 ⇒ 能显著变强"** | ❌ 修好后仍 1W-31L；三次自对弈 A/B 全负 | `docs/findings_flat_rollout_vs_tree.md:217-220`；`docs/why_no_upgrade_20261028.md:296-301` |
| F6 | **"A4 对 rule_v4 1.000 ⇒ 我们已经越过 16 名档 / 接近前 4 名"** | ⚠️ **重度打折**：同一配方的内部对打只有 **53.1%（不显著）**；对亚军本体 1W-31L | `docs/findings_flat_rollout_vs_tree.md:102-110`："**结论：`MC_EVERY=1` 没有真实增益**。A4 的 1.000 vs A3 的 0.891（+10.9pp）是 rule_v4 的**天花板假象**；内部对打只剩 +3.1pp（不显著）" + ":110 教训：**所有 vs rule_v4 的读数在 0.89 以上都要打折**" |
| F7 | **"`AZAI_MC_CELLS=4` 限制了位置枚举 / 是候选塌缩的瓶颈"** | ❌ **已证伪**：4 格只进菜单、不进枚举；关掉它反而更塌（HOLD 78%→91.6%） | `docs/why_effective_candidates_collapse_20261028.md:169-183`（§3.3 整节） |
| F8 | **"`PIN_K=2`（放开类轴）触发了死锁"** | ❌ **否掉**：是整台机器进了 Modern Standby；加保活后 8 局 0 timeout | `docs/handoff_pin_k2_20261029.md:112`："⇒ "候选数 1→14 触发死锁"这个假设**被否掉**。" |
| F9 | **"V(after)−V(before) / potential shaping 该用来给'花钱'定价"** | ❌ 被 AI 自己否证过（机制反向：塔 +0.82 HP ≫ 币 ≈0） | `docs/investigation_convergence_20261102.md:22`："**V(after)−V(before)…是 AI 自由探索加的、被 AI 自己否证了**…AI 结论"手工整形评分这条路关闭、资源账要学出来"" |
| F10 | **"`AZAI_TCLASS` / `AZAI_SKIP1` 在 pos-only+flat 下生效"** | ❌ 实测完全不生效（D1、D3） | `docs/why_effective_candidates_collapse_20261028.md:155-167, 192-194` |
| F11 | **"`MC_UPG=1` 配了却没升级 ⇒ 评估器不选升级"** | ❌ 10-22 08:58 之前的观察**全部无效**（`int('op')` 还没修） | `docs/why_no_upgrade_20261028.md:283-284`："**所以"配了 MC_UPG=1 也没有升级"这个观察在 10-22 08:58 之前全部无效**，不能用来说明"评估器不选升级"。 |

### 4.1 关于"78% HOLD 是 bug 还是特性"的**明确答案**

文档给出的答案是第三种，比"bug / 特性"更精确：

> **评分是对的，菜单是错的。** 78% 的 HOLD 是一个**被 bug 削坏的菜单**上、**正确的评分器**做出的正确选择。

三条支撑：
1. 有建塔候选时 HOLD 只赢 10%（建塔赢 90%）；只有卖塔候选时 HOLD 赢 83%
   （`docs/pin_save34_mechanism_20261105.md:279-280`）。
2. 反事实补一个建塔候选 ⇒ **75% 的回合会改去建塔**（`:306`）⇒ 不是"策略偏好 HOLD"。
3. 排除法：HOLD 率**与金币几乎无关**（0-14 币 71.0%、60-89 币 70.1%、150-199 币 77.1%）
   ⇒ 不是"越穷越省"，是"恒定的 ~70% HOLD 机器"（`docs/pin_save34_mechanism_20261105.md:138-139`）；
   也不是 mask（4332 个 HOLD 回合里只有 9 个（0.2%）没有任何合法非 HOLD 选项，`:196`）；
   也不是 `margin_gate`（部署 0，`:195`）。

⚠️ **但"现役的 HOLD 偏好到底对不对"这个实验从来没跑完**：
`docs/pin_k2_ab_20261028.md:74-77` 预注册了四档，其中 **C 档 = `hi < 0` 且 `p < 0.05` ⇒ "现役的 HOLD 偏好是对的"**；
而 `docs/handoff_pin_k2_20261029.md:12` 原文：
> "**0/16 局有官方判词** ⇒ **没有任何棋力结论**。`配对 ΔHP` 算不出来。"

⇒ 所以严格说：**"78% HOLD 是 bug 症状"有强机制证据（反事实 75%），"放开候选会变强"到今天仍未被证实**。
这两件事不矛盾，但谁也不能拿后者当前者用。

---

## 5. 仍然**有效**的结论（可以继续当依据用）

| # | 结论 | 依据 |
|---|---|---|
| V1 | **候选生成是瓶颈，不是评估器**（有候选时评估器认得出） | `docs/why_no_upgrade_20261028.md:286-290`："⇒ **"候选里一旦有升级，就会被选中/被执行"**。这独立复现了注入臂的结论：**瓶颈在候选生成，不在评估器。**" |
| V2 | **类维是主战场**（+64.9pp），位置维非零但小（+13.3pp） | `docs/actionnet_retrain_summary.md:341-346` |
| V3 | **值网/Q 网本质是"局面评估器"**，读不懂动作；金币只解释 ~3.5% 方差 | `docs/investigation_convergence_20261102.md:8,34`："terminal 标签一局一值 + 动作-局面共线，让值网/Q 网天生是"局面评估器"…这不是 bug，是数据+标签的结构性结果。" |
| V4 | **unified 变弱的主因 = 降级 churn + 贫困陷阱**（73.6% 决策合法类坍缩成 `{降级, HOLD}`） | `docs/unified_rootcause_deepdive_20261101.md:207`（§4.1 一整段）；`:112` 的表 |
| V5 | **pin 的 34% coins≥90 是"被动"的**（菜单里没有建塔） | `docs/pin_save34_mechanism_20261105.md:340-344` |
| V6 | **pin 的强度大头在"MC 仲裁"这一层**，不在 48 束 rollout | `docs/actionnet_retrain_summary.md:255-261`（MC1 0.6797 vs 关仲裁 0.0312） |
| V7 | **`n_cand` p50 = 1、82.3% 决策只 1 条候选**（因此阶段 2 在多数决策里是恒等函数） | `docs/why_effective_candidates_collapse_20261028.md:107-112` |
| V8 | **`AZAI_CANDS=topk`（候选确定化）−10.2pp，已否决** | `docs/actionnet_retrain_summary.md:298`；`docs/project_history.md:124` |
| V9 | **`shape_pin`（介于 pin 与 unified 之间）显著更差：6.25%、Δhp −18.5** | `docs/shape_pin_mode_20261102.md:98-105`："**"把 s1 的选组与选位置拆开、位置交回位置网先验"这个想法在本配置下不成立**" |
| V10 | **宽 `except` 会把"选择成功但执行失败"伪装成"模型/数据问题"** | `docs/findings_flat_rollout_vs_tree.md:188-189` |

---

## 6. 所以"那个强搜索"到底强不强 —— 我的判读

**先说结论：它并不强；它只是"少犯错"。63W-1L 那个数说明的是 rv4_pkg 太弱，不是我们太强。**

三个数放在一起，指向同一个方向：

| 读数 | 数值 | 它到底测了什么 |
|---|---|---|
| 对 **`rv4_pkg`**（作者自己的 Python 重写，最终 16/50） | **63W-1L = 98.4%**（`docs/findings_flat_rollout_vs_tree.md:82`） | 测"我们能不能碾压一个**比我们弱**的容器" |
| **内部自战**（同一配方的关键差异：`MC_EVERY=1` vs `5`） | **34W-30L = 53.1%**，血差 +1.44，CI[−1.0,+3.8]（`:102-103`） | 测"这个配方**本身**有没有增益" |
| 对 **亚军 C++ 本体**（同一套 pin 配置族） | **1W-31L**（cells4，`:217`）、**0W-16L**（k48/64）、**4W-11L**（11-07 现役 BASE） | 测"真实强度" |

**判读的四步推理**

1. **63W-1L 不是强度证据，是标定错误。** 同一个文件自己就把这条判了 `:106-110`：
   "**A4 的 1.000 vs A3 的 0.891（+10.9pp）是 rule_v4 的**天花板假象**；内部对打只剩 +3.1pp（不显著）。**"
   把 1.000 当"我们进入前 4 名"（`:125-127` 当年确实这么想过）是典型的"在弱对手上饱和"。
2. **53.1% 说明"配方层面"根本没有信号。** 也就是说：**A4 之所以是 A4，靠的是一个测不出增益的旋钮**。
   那么"那个强搜索"的可复现内核就只剩下"pin 候选 + flat 评估器"这个**组合的存在本身**——
   而这个组合的大部分决策里（82.3%）评估器是恒等函数（V7）。
3. **1W-31L 说明真实强度差 ~30 分。** 而且这条**修 bug 也救不回来**：`int('op')` 修好后升级占比
   从 0.0% 抬到 10.3%（对手 8.6%），局面形态"和 1W-31L 时几乎一致"（`:212-217`）。
   ⇒ 差距不在"动作表达"，在**经济管理**（"对手常囤到 300–600 金币做一次性大动作，我们中位只有 59"，`:219`）。
4. **"看起来强"的那部分，恰好就是 bug 部分。** 它看起来会攒钱（34% coins≥90）是因为菜单里没有建塔（V5）；
   它看起来稳（HOLD 73.5%、终局 235 币）是因为值网不给"留着钱"定价从而卖塔必亏（链 1）；
   它看起来"48 束搜索"是因为 82.3% 的决策只有 1 条候选（V7）。
   **三个"看起来"全都来自 bug，没有一条来自"搜得准"。**

**一句话收尾**：pin 的阶段 1 是一个**被三层 bug 削成"≈恒定 HOLD + 偶尔成批建塔/卖塔"的极简策略**。
这种策略在 `rv4_pkg` 这种"会犯更多错"的对手面前**足够赢**（少犯错就是赢），
在会做一次性大额经济动作的 C++ 亚军面前**完全不够**（30 分差距，且不是动作表达能补的）。
所以用户那句"其实是一些 bug 叠加的结果"在**方向上是准确的**，唯一需要补充的是：
**bug 叠加出来的效果不是"让它变强"，而是"让它变得不容易犯 churn 这类错"——它是一个被 bug 意外正则化了的弱搜索器。**

---

## 7. 一页速查表（按"你想查什么"排序）

| 想查 | 去这里 |
|---|---|
| **"bug 叠加"的定性结论句** | `docs/investigation_convergence_20261102.md:16-20`、`:35` |
| 三层意外逐个量化（菜单普查 / 分数审计 / 反事实） | `docs/pin_save34_mechanism_20261105.md` §3.2-3.6 |
| 78% HOLD / n_cand p50=1 / 82.3% 的原始测量 | `docs/why_effective_candidates_collapse_20261028.md` §0、§2、§6 |
| `(x,y)` 被丢掉这件事 | `code/my_ai/az_intent/bundle_mcts.py:883`、`mc_quiet.py:273`、`docs/why_no_upgrade_20261028.md:86-88` |
| `int('op')` bug 与三次误诊 | `code/my_ai/az_intent/bundle_mcts.py:867-871`、`docs/findings_flat_rollout_vs_tree.md:162-189` |
| "pin 把病藏起来 / unified 摆上台" | `docs/unified_rootcause_deepdive_20261101.md:21,185-190`、`docs/unified_why_worse_analysis_20261101.md:131` |
| "MC_CELLS=0 更塌" 的消融 | `docs/why_effective_candidates_collapse_20261028.md:173-183` |
| `PIN_K=2` 为什么没结论 | `docs/handoff_pin_k2_20261029.md:12,112` |
| A4 = 63-1-0 与 53.1% 内部对打 | `docs/findings_flat_rollout_vs_tree.md:75-110` |
| 升级修好后仍 1W-31L | `docs/findings_flat_rollout_vs_tree.md:206-220` |
| "100% 在位置轴" → 更正 | `docs/az_action_factorization_idea.md:210-225` → `docs/actionnet_retrain_summary.md:330-346` |

---

## 8. 本次检索的方法与局限（诚实清单）

1. **只读**：全部证据来自 `grep` / `read` / 行号核对；**未跑对局、未起子进程、未改代码**
   （机器上有训练在跑，本任务不需要算力）。
2. **行号是当前工作区的行号**。`docs/why_no_upgrade_20261028.md` 引的 `bundle_mcts.py:758-870`
   与当前版本（`:883-884`）有偏移——**引用旧文档里的行号前请用 `git grep` 复核**；
   本文的代码行号已逐条对过工作区。
3. **A4（63-1-0）那个批次的逐局日志本机没找到**（`match_results/ladder_logs/A4_flat_every1`），
   所以 §3 链 2 里"`MC_CELLS=0` ⇒ 92.1% 塌缩"是**在 BASE 局面上做单变量消融的代理读数**，
   不是 A4 现场的读数。这个迁移我认为方向可信（A4 的 `MC_CELLS` 确实为 0），但**量级不应直接引用**。
4. **"78% HOLD 放开后会不会变强"仍然没有答案**：预注册四档里 C 档（现役 HOLD 偏好是对的）
   与 A 档（类轴塌缩是真短板）**都没有被观测到**，因为 0/16 局有官方判词。
   ⇒ 本文只能说"bug 造成了 78% HOLD 这个行为"，**不能**说"修掉 bug 会变强"。
5. **"pin 强不强"的判读（§6）是我的推断**，依据是三个数的对比与"修 bug 也救不回 1W-31L"这条实测。
   反方向的可能性（"如果修对了经济菜单，pin 会显著变强"）**没有被实验排除**——
   `PIN_K` 实验就是为它设计的，而它没跑完。
6. 未逐条复核的引用：`docs/why_no_upgrade_20261028.md:296-298` 的三次 A/B 胜率来自
   `experiment_log` 里 `result` 字段为 `_待填_` 的运行目录（`:449-451` 已自述），
   本文按"待复现读数"对待，不作为已确立结论。
