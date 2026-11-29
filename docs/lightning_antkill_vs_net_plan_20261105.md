# 计划：闪电 vs 塔 的杀蚁量 & 值网对"敌蚁"的敏感度（2026-11-05）

> 起因：上一轮（`docs/lightning_diagnostic_summary_20261102.md`）把"值网读不懂闪电"归因到
> **16 回合 horizon 稀释**（闪电的一次性清场在叶子上看不到）。但那条归因有一个**未验证的前提**：
> 值网至少在"当下"看得懂"敌方蚂蚁少了"。如果**值网连 board 的敌蚁通道都读不懂**，
> 那 horizon 就不是根因，根因是"值网没有学会读 board 的敌蚁"。

## 要回答的两个问题

### Q1 机制：闪电一次能杀多少蚁，塔一次能杀多少蚁

- 读 `Ant-Game/README.md:160-172`（闪电）、`:131-152`（塔表）、`Ant-Game/SDK/utils/constants.py:165-202`；
  以 `code/cpp_engine/src/game.cpp:864-895`（权威 C++ 引擎）为准核对。
- 理论核算：闪电 = 半径 3（37 格）**全部**敌蚁 × 20 伤 × 15 回合（部署当回合立即生效，中心每回合漂移）vs
  塔 = 单体/小 AOE × 间隔。
- 实测：真实对局里**按来源归因**击杀数（patch `_apply_lightning_effect` / `_damage_ant_from_tower`），
  统计"每次闪电击杀数"与"每座塔每 15 回合击杀数"。

### Q2 值网能不能读"敌蚁"

- board 里敌蚁 = **ch11**（`features.py:184-188`，`hp/max_hp` 按格累加）；ch10 = 我蚁。
- 两套读数：
  1. **autograd**：`∂V/∂(sum ch11)`（整通道求和，单位 = "一只满血蚁"）。
  2. **状态级反事实**（优先，因为它自动带上 stats 侧的一致变化）：`state.clone()` → 删掉一只敌蚁 → 重新编码 → ΔV。
     对照：删掉一只我蚁 → ΔV（应为负）。
- 方向判据：敌蚁少 ⇒ V 应该**变高**（ΔV>0）。
- 关键决策级对比：**闪电形状的一击**（删掉半径 3 内全部敌蚁）的 ΔV vs **花 90 币**的 ΔV
  ⇒ 如果"闪电在 t+0 的净收益"已经是负的，那 horizon 就不是根因。

## 产物

| 产物 | 内容 |
|---|---|
| `code/test_match/probe_lightning_vs_tower_kills.py` | Q1 实测（归因击杀） |
| `code/test_match/probe_value_enemy_ants.py` | Q2 探针 |
| `docs/lightning_antkill_vs_net_20261105.md` | 结论文档 |

## 口径与纪律

- 引擎：实测击杀归因用 SDK **Python** 引擎（`PythonBackendState`，因为只有它可以 patch 方法），
  并用 `code/cpp_engine/src/game.cpp` 的源码逐条核对闪电/塔的伤害路径；
  值网探针用 `PythonBackendState` 生成局面 + `GameStateFacade` 侧只做编码（不需要 native）。
- 值网：`checkpoints/posnet_A_k5_m32.pt` 的 `value_state`（= `valnet_A2`），与既有 4 份探针同一口径。
- 全部读数都给**实测有限差分**，不用 `|grad|×std` 外推（`docs/value_net_attention_20261031.md:62-65` 已证伪）。
- 单进程、不训练、不改 `code/my_ai/**`；单次跑 < 5 分钟。
