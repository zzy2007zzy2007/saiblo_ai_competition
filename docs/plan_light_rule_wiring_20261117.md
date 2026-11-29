# 计划：把「闪电落点 = 半径 3 内敌蚁最多」接进部署搜索的候选生成（env-gated、默认零影响）

日期：2026-11-17
上游证据：`docs/lightning_landing_net_vs_rule_20261117.md`（commit `c2a9047`/`27a944e`）——
只闪电不建塔的真对局 A/B（n=256）：**规则臂（半径 3 内敌蚁最多格）胜率 67.2%，net 32.8%
Wilson [27.4,38.8]%，Δhp(A−B) = −3.20 ± 0.76 HP**；两臂闪电次数相同（12.79 vs 12.81、
转换率 100%） ⇒ 差异纯来自**落点**。机制：规则每发多命中（2.34 → 3.15 只）⇒ 多击杀 ⇒
多金币收入 ⇒ 更多闪电（正循环）。

现役部署搜索的阶段 1（`unified_cand.UnifiedCandidateGen`）里，闪电（类 17）的落点/格排序
**全部来自 posnet 的 `action_map[17]`**（`_ClassCells` 的 `vals`）⇒ 被上述 A/B 证明是负贡献。

## 目标

1. 加 env `AZAI_CAND_LIGHT_RULE`（默认 `0`）：为 `1` 时，**只在类 17** 上把「格的分值 /
   排序 / argmax」换成 **半径 `SUPER_WEAPON_STATS[LIGHTNING_STORM].attack_range` 内的敌方蚂蚁数**
   （并列按 `(x,y)` 字典序）；其它类（建塔/升级/降级/超武 18-20/基地升级）**一个字节都不动**。
2. **默认零影响**：不设该 env 时，同一批 dp 的 `action_map` / 候选 `bundles` / `chosen` /
   `root_value` **逐位相同**（对拍脚本，仿 `probe_e3_zero_impact.py`）。
3. 开启后冒烟：5–10 个真对局 dp 上闪电候选的落点确实变了、候选全部 `can_apply` 通过、
   单 dp 额外耗时 < 0.5 ms。
4. **不下"更好"的结论** —— 那要等镜像 A/B（`ab_search_modes.py --paired-sides`，A = 开 env）。

## 接线点（已确认）

* `code/my_ai/az_intent/unified_cand.py`
  * `_reset_decision`（L375-379）：`self.cells[ch] = _ClassCells(xs, ys, AM[ch][xs, ys])`
    —— **全类唯一**的「格分值」来源。
  * `_ClassCells.kth_cell`（L184-207，并列按 `(x,y)` 字典序）/ `argmax_cell`（L158-160）。
  * `_positions_for`（L579-615）：位置游标按 `kth_cell(rank)` 混合进制推进，**步 0 = argmax**。
  * `_shape_pin_topk`（L696-754）：同一条 `kth_cell`（shape_pin 模式也自动跟随）。
  ⇒ **最小改动 = 在构造 `cells[17]` 时换 `vals`**，下游 argmax / 游标 / shape_pin 全部继承。
* 另一条 posnet 选位置的路（**本次不接**，只记录）：`bundle_mcts._topk_candidates`（L575-578）
  在 `AZAI_CAND_MODE=pin`（默认）下按 `action_map[类]` 排序取格；`AZAI_MODE=pos-only` /
  `AZAI_POSPIN` 只钉**类**，位置仍走这条路。部署 A/B 用的是 `AZAI_CAND_MODE=unified`
  ⇒ 本 env 只在 unified（`UnifiedCandFlatSearch`）路径生效。

## 口径（不硬编码 3）

* 半径 = `SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].attack_range`（引擎同一张表）。
* 距离 = `hex_distance`（`SDK/utils/geometry.py`）的**向量化实现**，并在冒烟里对 **19×19 全格对
  （130,321 对）**逐点断言与引擎 `hex_distance` 相等。
* 命中判据与引擎 `WeaponEffect.in_range` 完全一致：`hex_distance(center, ant) <= attack_range`
  （`Ant-Game/SDK/backend/model.py:411`）。

## 统计字段

* `last_stats["light_rule"]` = 1/0（恒存在）；
* `light_argmax_posnet` / `light_argmax_rule`（`[x,y]`/None）、`light_argmax_changed` = 0/1；
* 候选级覆盖率：`light_cand_n`（top-k 里含闪电的候选数）、`light_cand_posnet_n`
  （其中落点 == posnet argmax 的条数）；
* 决策级：`last_cand_stats["light_chosen_posnet"]` = -1/0/1（选中束里闪电落点 == posnet argmax；
  -1 = 本决策没选闪电）。

## 验证

* `code/test_match/probe_light_rule_wiring.py`
  * `--out`：部署路径（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` + `AZAI_CAND_MODE=unified`）
    在固定 dp 上跑 `search()`，dump `action_map` / `bundles` / `chosen` / `root_value` /
    `cells[17]` 的位级摘要；
  * `--diff A B`：**严格集合**（action_map、bundles、chosen、root_value、scores、闪电格 vals
    摘要）逐位比；统计字段只作信息打印（新增字段不应算违规）；
  * `--smoke`：开 env 后验「落点确实变了 / 全部 can_apply / 其它类 vals 未动 / 单 dp 额外耗时」。
* 顺序：**先跑 before dump**（改代码前）→ 改代码 → after dump → `--diff` 必须逐位相同；
  再开 env 跑 on dump → `--diff --expect-diff` 必须有差异 + `--smoke` 全绿。

## 回滚

删 env（或不设）即回滚；代码层把 `light_rule` 置 False 也等价（见结果文档 §回滚）。
