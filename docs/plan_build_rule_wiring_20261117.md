# 计划：把「建塔落点 = `STRATEGIC_BUILD_ORDER` 首个合法格」接进部署搜索的候选生成（env-gated、默认零影响）

日期：2026-11-17
上游证据：`docs/build_landing_ab_20261117.md`（commit `9db6b11`/`b049e31`）——只建塔+HOLD 的真对局：
`rule`(战略序) vs 现役 posnet **77.3% [69.4,83.7]、Δhp(A−B) +3.11±0.69**（n=128）；
`E3` vs 现役 73.4%、Δhp +2.20±0.53（E3 赢现役但**输规则 −1.24**）⇒ 建塔落点该用规则。
接线套路与闪电版**完全同构**（`docs/light_rule_wiring_20261117.md`）。

## 目标

1. 新增 env **`AZAI_CAND_BUILD_RULE`**（默认 `0`）：
   - 唯一改动点仍是 `unified_cand._reset_decision` 里构造 `cells[ch]` 的那几行；
   - **当 `ch == 0`（位置网通道 0 = 建 BASIC 塔；`op 11` 是 `BUILD_TOWER`，两个号别混）** 且 env 开时：
     `vals = -(STRATEGIC_BUILD_ORDER[player] 里的下标)` ⇒ argmax = 战略序**第一个合法格**；
   - 合法格集合 `xs/ys` 一个都不动；其它类（含 1–15 升级、16 降级、17–20 超武、21–22 基地升级）不动；
   - **不在战略序里、却合法的格**（本引擎上罕见但可能：`STRATEGIC_BUILD_ORDER` 35 格里有 2 格不是
     highland，而 legal 只可能落在 highland）给**最低分**，它们之间按 **`action_map` 降序、并列按
     `(x,y)` 字典序**（显式实现 + 冒烟对拍）。
2. 默认零影响：不设 env 时同一批 dp 的 `action_map` / 候选 `bundles` / `chosen` / `root_value` 逐位相同。
3. 开启冒烟（5–10 真对局 dp）：建塔落点变化率、**规则 argmax == 战略序第一个合法格（必须 100%）**、
   全部 `can_apply`、单 dp 额外耗时 < 0.1 ms。
4. **不跑 A/B**（父会话安排）。

## 口径（`STRATEGIC_BUILD_ORDER` 怎么用）

* 顺序**只读常量表** `SDK.utils.constants.STRATEGIC_BUILD_ORDER[player]`（35 格，p0 首位是基地格 `(2,9)`、
  p1 是 `(16,9)` ⇒ 永远不会合法，实际首位合法格通常是 `(4,9)`/`(14,9)`，与 A/B 臂的落点分布一致）。
* `rank.setdefault(cell, k)`：同一格若重复出现，取**最早**的下标（照抄 `lb_build_rule._rank` 的写法，
  保证与真对局 A/B 的 `rule` 臂**同一口径**）。
* 分值是 `-rank`（越靠前越大）⇒ `_ClassCells.argmax_cell` / `kth_cell` 的语义直接就是"战略序名次"。
* **与 A/B 臂的一处已知偏差（只在退化时可见）**：`lb_build_rule` 的后备顺序是
  `HIGHLAND_CELLS[player]`；本接线按父任务要求用 **`action_map` 降序** 给"不在战略序里的合法格"排序。
  这条分支只在"战略序的格一个都不合法"时才影响第一选择（本机实测量到的 dp 里**一次都没触发**：
  139/139 个建塔合法 dp 的合法格全在战略序内），已写进结果文档。

## 接线点

* `unified_cand.py`：新增 `BUILD_CLS`/`BUILD_OP`、`build_rule_order()`、`build_rule_vals()`
  （`-rank` + 非战略序格的显式后备排序），`_reset_decision` 里只加 `if self.build_rule and ch == 0`
  一支；统计字段 `build_rule / build_argmax_{posnet,rule,changed} / build_cand_{n,posnet_n}`
  + 决策级 `build_chosen_posnet`。
* `code/test_match/probe_build_rule_wiring.py`：复用 `probe_light_rule_wiring.py` 的
  `_digest/_stats/_load_dp_states/diff` 框架（`--out / --diff / --rule / --smoke`）。

## 验证顺序

1. 改代码**前**先跑 before dump（`git stash` 掉改动）→ 改代码 → after dump → `--diff` 必须逐位相同；
2. 开 env 跑 on dump → `--diff --expect-diff`（证明接线是活的）；
3. `--rule --smoke`：落点变化率 / 100% 命中战略序首个合法格 / 全 `can_apply` / 耗时 < 0.1 ms /
   其它类未动 / 后备排序单元自检。

## 回滚

`Remove-Item Env:\AZAI_CAND_BUILD_RULE`（或代码层 `build_rule=False`）。
