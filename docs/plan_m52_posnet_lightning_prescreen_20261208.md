# 计划：M52 闪电位置网 Top-24 预筛（2026-12-08）

## 目标

为 `AZAI_POSPIN=ppo` 的 M52 `PpoMenu.positions()` 添加一个显式 opt-in：类 17 的 S1HP ant-density Top-24 预筛改由历史扩充 rollout-Q 位置网排序。被位置网选中的格继续交给原有 S1HP 评分与 flat 菜单，M52 默认配置和未设开关时行为保持不变。

## 实现

- 新增 `AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT`；为空时沿用现有 S1HP 预筛。
- 只应用于闪电类 17。用训练时同源的 board observation 和历史 `adaptive_position_distill/1` Q 模型，在 C++ 合法闪电格中按 `(-Q, x, y)` 稳定取最多 24 格。
- 将这些格组成合法掩码，调用 `score_cells_s1hp(..., topk=0, prescreen=False)`；继续按现有 S1HP 分数/平局规则选菜单的 `KPOS` 个位置。BUILD 路径不变。
- 若与另一位置网选项同时覆盖 cls 17，直接报配置错误，避免静默改变排名来源。启动日志明确显示 Q checkpoint 和 Top-24 预筛开关。
- 共享推理 helper 严格检查 checkpoint 格式、Q target、board-only spec 与动作头数；默认路径不导入或加载该模型。

## 验证

- 实际 C++ 局面冒烟：引擎技能校验本身接受 361 个坐标，因此位置网排序还须与原 S1HP 的六边形掩码取交集。实测 271 个有效候选 → Q Top‑24 全部进入 H32 S1HP → 返回 8 个合法菜单位置；关掉开关时仍将原 271 格交给敌蚁密度预筛。离线对照见 [同局面预筛评估](s1hp_topk_cost_and_recall_20261204.md#5-2026-12-08-补测q-位置网预筛)。
- 轻量检查 helper 加载历史 Q checkpoint 并输出合法棋盘维度；用可控 mock logits/合法候选检查 tie-break、Top-24 集合与 S1HP 二阶段收到的 mask。
- 对比未设置开关时调用的旧 S1HP 参数路径，确认默认仍用 ant-density `topk=24, prescreen=True`；确认 BUILD 始终走旧分支。
- 不跑完整对局；实际强度评测另行登记与评估。

## 激活

仅在指定 M52/M48 类配置中显式设置 `AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT`。默认空值维持现役行为。已登记的 checkpoint 副本为 `checkpoints/position_q_distill_expanded_20261201.pt`。在现有 M52/C002 环境中只需额外加入：

```text
AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT=checkpoints/position_q_distill_expanded_20261201.pt
```

M52 原有动作类 checkpoint、critic、flat 搜索参数及 `AZAI_POSPIN_PPO_KPOS`（通常为 8）保持不变。若旧 `AZAI_POSPIN_PPO_POSNET_CKPT` 同时覆盖类 17，需关闭该重叠来源或清除此新开关；实现会拒绝含糊配置。
