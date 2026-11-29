# 两个诊断实验：pin 动作注入 + 强制拆塔凑90（2026-11-03/04）

## 0. 一句话

用两个"注入/强制"实验定位 unified 打不过 pin 的病根：
① **pin 动作注入**（候选 vs 评估）→ 病在**评估**，不在候选生成；
② **强制拆塔凑90放闪电** → **不值**，裸奔+手续费+HP折扣代价太大，确认"别锁钱进塔"。

## 1. pin 动作注入诊断（A=纯 unified+注入 pin 动作 vs B=pin，16 局）

- 实现：`AZAI_PIN_INJECT=1`（`az_bridge_ai.py` + `unified_cand.py`）——同进程再建一个
  `FlatRolloutGreedy`（pin），每决策在**真实局面**上跑它拿"pin 会选的动作组"，`set_extra_bundles`
  注入 unified 候选一起打分（不替换）。
  - ⚠️ 第一版用 `AZAI_ORACLE_INJECT=az_bridge_ai.py`（独立 oracle 进程）有**影子分叉**问题：
    az_bridge_ai.py 自建影子、按自己挑的动作重演，而注入场景里 unified 不真执行 pin 动作 ⇒
    ~11 回合影子漂移、oracle 退出。同进程方案在真实局面上跑 pin，无影子、无序列化。
- 结果（16 局，6188 个注入回合）：
  - 胜率 **0W-16L**，配对 Δhp **-18.3**（t95 [-22.9, -13.7]）。
  - 注入命中：**hit=64.0%**（最终动作==pin 这一手）、**dup=90.4%**（pin 动作已在 unified 候选里）、
    new=9.6%、hit_sel=2.1%。
- **结论：unified 弱在"评估"，不是"候选生成"**。unified 本来就有 pin 的动作 90%（dup=90.4%），
  最终也常选它（hit=64%），但仍 0-16 ⇒ 评估器在那 ~36% 分叉决策上选了比 pin 更差的候选，把整局拖死。
  "把 pin 动作喂给 unified"救不了它。

## 2. 强制拆塔凑90放闪电（A=纯 unified+强制拆塔 vs B=原版 unified，16 局）

- 实现：`AZAI_FORCE_SALVAGE_LIGHT=1`（`az_bridge_ai.py`）——cd==0 且 coins<90 时，按
  （等级降序, tower_id 升序）**每座塔一回合只降一级**、逐个拆，凑够 90 再放闪电（第一个合法高地格），
  跳过搜索；其余走正常 unified。
  - ⚠️ 两处修复：①去掉"2 次降级上限"（原来 2 座 Basic 拆退 ~26 凑不到 90，从不触发）；
    ②**同一座塔一回合只能操作一次**（`tower_already_used_in_round`），原来"反复降级拆光一座塔"
    会发两个 DOWNGRADE(同 id) ⇒ 非法 op ⇒ `verdict=illegal_strict` 34~66 回合判负。
- 结果（16 局）：
  - 胜率 **0W-16L**，配对 Δhp **-21.2**（t95 [-25.8, -16.6]，显著负）。
  - 行为：A 拆塔 148 次、放闪电 68 次（B 只 36 次）；攒到90 A 0.1% vs B 4.7%。
- **结论：拆塔凑90 不值**。强制拆塔确实让 A 放了更多闪电（68 vs 36），但裸奔+每级 10% 手续费+HP 折扣
  代价太大，0-16 全输、Δhp -21.2。与 `docs/salvage_gold_stats_20261102.md` §3.2 一致：
  正确杠杆是"别在 45-89 就把钱锁进塔"，不是"缺钱了拆光塔"。

## 3. 关键代码

- `code/test_match/az_bridge_ai.py`：`AZAI_PIN_INJECT`（同进程 pin 搜索器）、
  `AZAI_FORCE_SALVAGE_LIGHT`（强制拆塔放闪电）、`AZAI_ORACLE_MODE`/`AZAI_ORACLE_EXTRA_ENV`（oracle env 覆盖）。
- `code/my_ai/az_intent/unified_cand.py`：`pin_inject_searcher` 钩子（`search()` 里注入 pin 动作）。
- 分析器：`code/test_match/analyze_pin_inject_ab.py`、`analyze_force_salvage_ab.py`。
