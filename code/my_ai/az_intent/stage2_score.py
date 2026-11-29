"""**M21 · 三档二阶段打分器**：`--stage2 {idle, policy, tree}`（默认 `idle` = 现状，逐位不变）。

## 为什么需要它（M19 的发现）

M19 量到：PPO 一阶段与 MC-rollout 一阶段的**类选择只有 14% 一致**，但 **Δhp 后悔只有 1.6 HP**。
原因不在"谁选错"，而在**二阶段的尺子本身短视**：

```
idle 口径（s1hp，H=32）：双方都不动、只有场上已有蚂蚁在打
  ⇒ 32 回合窗口里"再建一座塔"几乎恒为正收益，而"HOLD（攒钱等升 3 级）"恒为 0
  ⇒ 这把尺子系统性惩罚耐心（MC 一阶段 0% 选 HOLD、PPO 71% 选 HOLD）
```

而且"把 H 拉长"没用：idle rollout 里**双方都不动**，场上蚂蚁打几十回合就饱和 ⇒ H=200 只是更多噪声。
**要换的不是 H，是 rollout 里的行动者。** 本模块给三档：

| 档 | 打分 | 成本 |
|---|---|---|
| **`idle`（默认）** | `light_s1hp.score_cells_s1hp` 的同一口径：`rollout_hp_us_after(H=32, ops=[op]) − hold_hp` | ~1–3 ms/候选 |
| **`policy`（新）** | 打出候选后，**双方都用当前 PPO 策略继续下** N 回合（或到终局），用**末态 Δhp** 打分 | ~4 ms/回合 ⇒ N=32 ≈ 130 ms |
| **`tree`** | 占位（等稀疏树 UCB 的考古结果再填） | — |

## `policy` 档的两个硬约束

1. **候选间共用同一 RNG 流（CRN）**：每次 rollout 都用**同一个 `seed` 新建 generator**
   ⇒ 基线（HOLD）与所有候选看到**完全相同的采样噪声** ⇒ 分数差只反映动作本身（否则候选比较被噪声主导）。
   同一 `(state, class, cell, seed)` 重复打分**逐位相同**（T27 断言）。
2. **不改原 state**：每次 rollout 都 `state.clone()`（`rollout_hp_us_after` 同款语义）。

## 接口（可以直接替换 `step_decision`）

```python
from my_ai.az_intent.stage2_score import choose_action
op, info = choose_action(state, player, policy=pol, feat=feat, macro=macro,
                         mode="policy", rounds=32, policy_mode="sample", seed=0)
# info = {"scores": {cls: dhp}, "mode":..., "ms_per_cand":..., "hold_hp":...}
```

`idle` 档的分数**与 `score_cells_s1hp` 逐位相同**（T27 断言；因为调的是同一个
`rollout_hp_us_after` + 同一个 `hold_hp` 基线）。
"""
from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

#: 合法档位（`tree` 目前是占位：会直接 raise）
STAGE2_MODES: tuple[str, ...] = ("idle", "policy", "tree")
STAGE2_DEFAULT = "idle"
#: `policy` 档的推进回合数默认值
STAGE2_ROUNDS_DEFAULT = 32
#: `score_cells_s1hp` 的默认视界（M19 的口径）
S1HP_H_DEFAULT = 32


def _catalog_pos(state, player: int, cls: int):
    """**catalog** 位置层（便宜，~1 ms）。rollout 内部用它而不是 s1hp（后者 ~107 ms/次）。"""
    from my_ai.az_intent import ppo_v3_pos as P

    return P._pos_catalog(state, int(player), int(cls))


def _hold_hp_idle(state, player: int, horizon: int) -> int:
    """idle 口径的基线：双方都不动，推进 `horizon` 回合后的我方基地 hp（**与 s1hp 同源**）。"""
    from my_ai.az_intent.light_s1hp import rollout_hp_us_after

    return int(rollout_hp_us_after(state, int(player), int(horizon), ()))


def score_idle(state, player: int, ops: Sequence[Any], *, horizon: int = S1HP_H_DEFAULT,
               hold_hp: int | None = None) -> tuple[list[float], int]:
    """`idle` 档：`Δhp = rollout_hp_us_after(H, [op]) − hold_hp`（**逐位等价于 s1hp 口径**）。"""
    from my_ai.az_intent.light_s1hp import rollout_hp_us_after

    base = _hold_hp_idle(state, player, horizon) if hold_hp is None else int(hold_hp)
    out = [float(rollout_hp_us_after(state, int(player), int(horizon),
                                    [] if op is None else [op]) - base) for op in ops]
    return out, base


def _policy_rollout(state, player: int, ops: Sequence[Any], *, policy, feat, macro,
                    rounds: int, mode: str, seed: int, pos_fn: Callable | None) -> int:
    """`clone → 落 ops → 双方都用策略下 rounds 回合（或到终局）→ 读我方基地 hp`。

    * **每次调用都新建 `torch.Generator().manual_seed(seed)`** ⇒ 候选间 CRN（同噪声）；
    * `mode="argmax"` 时不用随机（但仍保持同一签名/成本）；
    * 位置层用 **catalog**（`pos_fn`，默认 `_catalog_pos`）—— rollout 里每回合都可能建塔/放闪电，
      用 s1hp 会把成本从 ~4 ms/回合拉到 ~107 ms/回合；
    * 原 state 一个字节都不动（只动 `clone()`）。
    """
    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_pos import (available_classes, decode_action)

    s = state.clone()
    if ops:
        s.apply_operation_list(int(player), list(ops))
    gen = torch.Generator().manual_seed(int(seed))
    pf = _catalog_pos if pos_fn is None else pos_fn
    n_macro = len(macro)
    for _r in range(int(rounds)):
        if s.terminal:
            break
        for pl in (0, 1):
            if s.terminal:
                break
            av = available_classes(s, int(pl), macro=macro)
            obs = feat.encode_observation(s, int(pl), np.zeros(96))
            board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
            stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
            mask = np.zeros(n_macro, dtype=bool)
            for m_id, _c in av:
                mask[int(m_id)] = True
            with torch.no_grad():
                logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                          torch.as_tensor(mask).view(1, -1))
            if str(mode) == "argmax":
                cls = int(macro[int(torch.argmax(logp[0]).item())])
            else:
                cls = int(macro[int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())])
            op = decode_action(s, int(pl), cls, pos_fn=pf)
            s.apply_operation_list(int(pl), [] if op is None else [op])
        if not s.terminal:
            s.advance_round()
    return int(s.bases[int(player)].hp)


def score_policy(state, player: int, ops: Sequence[Any], *, policy, feat, macro,
                 rounds: int = STAGE2_ROUNDS_DEFAULT, mode: str = "sample", seed: int = 0,
                 pos_fn: Callable | None = None,
                 base_hp: int | None = None) -> tuple[list[float], int]:
    """`policy` 档：**双方都用策略续下 `rounds` 回合**，`Δhp = 末态 hp − 基线（HOLD）末态 hp`。"""
    if policy is None or feat is None or macro is None:
        raise ValueError("stage2=policy 需要 policy / feat / macro（与 rollout 同一份）")
    kw = dict(policy=policy, feat=feat, macro=macro, rounds=int(rounds),
              mode=str(mode), seed=int(seed), pos_fn=pos_fn)
    base = (_policy_rollout(state, int(player), (), **kw)
            if base_hp is None else int(base_hp))
    out = [float(_policy_rollout(state, int(player), [] if op is None else [op], **kw) - base)
           for op in ops]
    return out, base


def score_ops(state, player: int, ops: Sequence[Any], *, mode: str = STAGE2_DEFAULT,
              horizon: int = S1HP_H_DEFAULT, rounds: int = STAGE2_ROUNDS_DEFAULT,
              policy=None, feat=None, macro=None, policy_mode: str = "sample",
              seed: int = 0, pos_fn: Callable | None = None) -> tuple[list[float], int]:
    """统一入口：`(ops) → (scores, base_hp)`；`mode` 见 `STAGE2_MODES`。"""
    m = str(mode).lower()
    if m == "idle":
        return score_idle(state, player, ops, horizon=int(horizon))
    if m == "policy":
        return score_policy(state, player, ops, policy=policy, feat=feat, macro=macro,
                            rounds=int(rounds), mode=str(policy_mode), seed=int(seed),
                            pos_fn=pos_fn)
    if m == "tree":
        raise NotImplementedError(
            "stage2=tree 是占位：等稀疏树 UCB 的考古（另一个 agent）出结果再填；"
            "现在请用 idle 或 policy")
    raise ValueError(f"stage2 只能是 {STAGE2_MODES}，收到 {mode!r}")


def choose_action(state, player: int, *, policy=None, feat=None, macro=None,
                  mode: str = STAGE2_DEFAULT, horizon: int = S1HP_H_DEFAULT,
                  rounds: int = STAGE2_ROUNDS_DEFAULT, policy_mode: str = "sample",
                  seed: int = 0, pos_fn: Callable | None = None,
                  macro_classes_: Sequence[int] | None = None) -> tuple[Any, dict[str, Any]]:
    """**直接替换 `step_decision` 的入口**：枚举可用类 → 打分 → 取 argmax。

    返回 `(op, info)`；`op is None` ⇒ HOLD（与 `step_decision` 语义一致）。
    `info = {"scores": {cls: Δhp}, "HOLD": 0.0, "base_hp", "mode", "n_cand",
             "ms_per_cand", "ms_total", "rounds", "policy_mode"}`。
    ⚠️ HOLD 的分数**恒为 0**（它自己就是基线）——与 s1hp / MC 一阶段同口径。
    """
    from my_ai.az_intent.ppo_v3_pos import (HOLD_CLS, available_classes, decode_action)
    from my_ai.az_intent.ppo_v3_pos import macro_classes as _macro_classes

    macro_t = tuple(macro if macro is not None else
                    (macro_classes_ or _macro_classes()))
    pf = _catalog_pos if pos_fn is None else pos_fn
    t0 = time.perf_counter()
    av = available_classes(state, int(player), macro=macro_t)
    cls_list: list[int] = []
    ops: list[Any] = []
    for _m, c in av:
        c = int(c)
        if c == HOLD_CLS:
            continue
        op = decode_action(state, int(player), c, pos_fn=pf)
        if op is None:                       # 与 available_classes 不一致时跳过（不静默崩）
            continue
        cls_list.append(c)
        ops.append(op)
    n = len(ops)
    if n == 0:
        return None, {"scores": {}, "HOLD": 0.0, "base_hp": None, "mode": str(mode),
                      "n_cand": 0, "ms_per_cand": 0.0, "ms_total": 0.0,
                      "rounds": int(rounds if str(mode) == "policy" else horizon),
                      "policy_mode": str(policy_mode)}
    t1 = time.perf_counter()
    scores, base = score_ops(state, int(player), ops, mode=str(mode), horizon=int(horizon),
                             rounds=int(rounds), policy=policy, feat=feat, macro=macro_t,
                             policy_mode=str(policy_mode), seed=int(seed), pos_fn=pf)
    t2 = time.perf_counter()
    best_i = int(np.argmax(np.asarray(scores)))
    # **HOLD 也参与 argmax**：只有**全部候选 < 0** 时才选 HOLD（严格小于 ⇒ 平局选动作，
    # 与"MC 一阶段从不选 HOLD"的实测行为一致；要"平局也 HOLD"就把阈值改成 `<= 0`）
    pick_hold = bool(float(scores[best_i]) < 0.0)
    info = {"scores": {int(c): float(v) for c, v in zip(cls_list, scores)},
            "HOLD": 0.0, "base_hp": int(base),
            "mode": str(mode),
            "n_cand": int(n),
            "picked_hold": pick_hold,
            "ms_per_cand": 1000.0 * (t2 - t1) / max(n, 1),
            "ms_total": 1000.0 * (t2 - t0),
            "rounds": int(rounds if str(mode) == "policy" else horizon),
            "policy_mode": str(policy_mode),
            "best_cls": (None if pick_hold else int(cls_list[best_i])),
            "best_score": float(scores[best_i])}
    return (None if pick_hold else ops[best_i]), info
