"""PPO v3 · **多动作版采集器**（`HOLD` = 结束回合；实验用，**不进当前长跑**）

## 这是 **MDP 变更**，不是 bugfix

现有 v3（单 op/回合）的语义：一回合 = **一个** op，`HOLD` = "这回合不做动作"。
本模块：一回合 = **依次采 op 直到 HOLD 或到上限 K(=3)**，`HOLD` 在这里表示"**结束本回合**"。
⇒ **样本数/回报口径/合法集语义全变**，历史基线（单 op）**不可直接比**。设计 §3.3 的
"位置是 `(state, class)` 的确定性函数 ⇒ logπ 只需对类归一化" 仍然成立，但**一回合有多次采样** ⇒
`samples/turn` 从 1 变成 ≤K，ratio 会变成"多因子"（设计 §2 的 W3 隐忧）。

**为什么还做**：`pin+flat`（联合动作组 + 搜索）打 rule_v4 = **100%**，我们单 op 只有 ~69%；
"动作组缺口探针"（`code/test_match/probe_action_groups.py`）实测：
**45.6% 的回合在第一个 op 之后仍有合法 op、其中 36.6% 含建塔** ⇒ 结构缺口真实存在。
但同一探针也显示"**朴素按策略多采 2-3 个 op 会把胜率打到 2/12**" ⇒ 缺口不能靠"多做事"填，
得靠**联合选择**（搜索/QLearn）⇒ 本模块只是把"多 op 轨迹"这条路准备好，供独立实验。

## 与单 op 采集器的三条差异（**必须记住**）

1. **同回合 `used_tower` 要自己维护**：引擎的"每塔每回合只能动一次"按**单次 `apply_operation_list`**
   判，而我们是一 op 一次调用 ⇒ 引擎不记得前面的 op。本模块用 `avail_excluding`/`decode_excluding`
   把"本回合已用过的塔"从可用集与解码里剔掉；
2. **奖励仍在回合末结算**（回合内各 op 的 `reward=0`，最后统一按 §5.1 的望远镜口径记到**该回合最后一个 op**
   那一行，并把其余 op 行的 `reward` 记 0 ⇒ 组内求和一致）；`done` 记在回合最后一个 op 上；
3. **行里多三列**：`turn_idx`、`op_idx`（回合内第几个）、`n_ops_in_turn`（该回合最终几个 op）。

## 单测（T19）

`code/test_match/test_ppo_v3.py::t19_multiop_turn`：HOLD 就停 / 到 K 就停 / 同一塔不被用两次 /
轨迹里每个 op 都 `can_apply`。**不跑完整对局**（只在 facade 上走 1-2 个回合）。
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch

from my_ai.az_intent.ppo_v3 import masked_log_softmax
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade, policy_stats_dim
from my_ai.az_intent.ppo_v3_pos import (
    BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS, TUPGRADE_CLASSES, assert_cpp_engine, available_classes,
    class_semantics, direct_child_class, engine_tag, macro_classes, rule_position, step_decision)

K_DEFAULT = 3


# ─── 1. 带 used_tower 过滤的可用集/解码（单 op 采集器里没有，因为那时一回合只有一个 op） ───
def avail_excluding(state, player: int, macro: Sequence[int],
                    used_towers: set[int]) -> list[tuple[int, int]]:
    """`available_classes` + "升级/降级还要求存在本回合**没动过**的己方塔"。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    out: list[tuple[int, int]] = []
    for mid, cls in available_classes(state, int(player), macro=macro):
        cls = int(cls)
        if cls in TUPGRADE_CLASSES or cls == DOWNGRADE_CLS:
            ok = False
            for t in state.towers_of(int(player)):
                if int(t.tower_id) in used_towers:
                    continue
                if cls == DOWNGRADE_CLS:
                    op = Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id))
                else:
                    child = direct_child_class(t.tower_type, cls)
                    if child is None:
                        continue
                    op = Operation(OperationType.UPGRADE_TOWER, int(t.tower_id), int(child))
                if state.can_apply_operation(int(player), op):
                    ok = True
                    break
            if not ok:
                continue
        out.append((int(mid), cls))
    return out


def _pos_to_op(pos):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    if pos is None:
        return None
    t, a0, a1 = pos
    if int(t) in (int(OperationType.DOWNGRADE_TOWER),
                  int(OperationType.UPGRADE_GENERATION_SPEED),
                  int(OperationType.UPGRADE_GENERATED_ANT)):
        return Operation(OperationType(int(t)), int(a0))
    return Operation(OperationType(int(t)), int(a0), int(a1))


def decode_excluding(state, player: int, cls: int, used_towers: set[int]):
    """`decode_action` + 跳过本回合用过的塔。返回 `(op | None, tower_id | None)`。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    cls, player = int(cls), int(player)
    if cls in (TUPGRADE_CLASSES + (DOWNGRADE_CLS,)):
        for t in state.towers_of(player):
            if int(t.tower_id) in used_towers:
                continue
            if cls == DOWNGRADE_CLS:
                op = Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id))
            else:
                child = direct_child_class(t.tower_type, cls)
                if child is None:
                    continue
                op = Operation(OperationType.UPGRADE_TOWER, int(t.tower_id), int(child))
            if state.can_apply_operation(player, op):
                return op, int(t.tower_id)
        return None, None
    if cls == BUILD_CLS:
        op = _pos_to_op(rule_position(state, player, cls))
        if op is not None and state.can_apply_operation(player, op):
            return op, None
        for (x, y) in HIGHLAND_CELLS[player]:          # 兜底：规则位置被占/买不起时换一格
            op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
            if state.can_apply_operation(player, op):
                return op, None
        return None, None
    op = _pos_to_op(rule_position(state, player, cls))
    if op is None or not state.can_apply_operation(player, op):
        return None, None
    return op, None


# ─── 2. 采样一个类（mask 在 softmax 之前） ─────────────────────────────────
def _sample_cls(policy, state, player: int, feat, macro, av, *, gen) -> tuple[int, float]:
    obs = feat.encode_observation(state, int(player), np.zeros(96))
    board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
    stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
    mask = np.zeros(len(macro), dtype=bool)
    for mid, _c in av:
        mask[int(mid)] = True
    with torch.no_grad():
        logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                  torch.as_tensor(mask).view(1, -1))
    mid = int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())
    return int(macro[mid]), float(logp[0, mid])


# ─── 3. 多 op 采集（HOLD = 结束回合） ─────────────────────────────────────
def collect_game_multiop(policy, seed: int, *, K: int = K_DEFAULT,
                         max_rounds: int = 512, game_id: int = 0, feat: Any = None,
                         stats_out: dict | None = None,
                         gen: torch.Generator | None = None) -> list[dict]:
    """自对弈一局（**多 op/回合**），返回**逐 op 的行**（每行 = 一个被执行过的 op，或 HOLD 行）。

    * 一回合内依次采样，**`HOLD` = 结束本回合**；到 `K` 也停；
    * 同回合维护 `used_towers`（引擎不记 ⇒ 自己过滤）；
    * **奖励在回合末结算**：该回合**最后一个 op 行**拿到 `r_env`，其余行 0（组内求和与单 op 口径一致）；
    * 行里额外有 `turn_idx` / `op_idx` / `n_ops_in_turn`（`op_idx` 从 0 起）。
    """
    torch.set_num_threads(1)
    feat = feat if feat is not None else default_feat()
    macro = tuple(int(c) for c in getattr(policy, "macro_classes", macro_classes()))
    want_stats = policy_stats_dim(policy)
    dev = torch.device(getattr(policy, "device", "cpu"))
    gen = torch.Generator().manual_seed(int(seed)) if gen is None else gen
    was_training = bool(policy.training)
    policy.eval()                                   # BN/dropout：必须 eval（P1 纪律仍适用）

    state = make_facade(int(seed), what="multiop rollout")
    assert_cpp_engine(state, what=f"multiop 开始前（seed={seed}）")

    rows: list[dict] = []
    pending: dict[int, list[int]] = {0: [], 1: []}     # seat → 本回合已写的行下标
    hist = np.zeros(24, dtype=np.int64)
    n_turns = n_ops = n_hold_turns = 0
    turn_idx = 0
    trace: list[dict] = []      # 逐回合轨迹（单测用：可原样重放校验每个 op 的合法性）

    def diff_view(p: int) -> int:
        return int(state.bases[p].hp) - int(state.bases[1 - p].hp)

    def settle(seat: int, d_now: int, done: bool) -> None:
        idxs = pending[seat]
        if not idxs:
            return
        r = float(int(d_now) - int(rows[idxs[0]]["diff0"]))
        for i in idxs:                              # 组内只把奖励记在该回合**最后**一个 op 上
            rows[i]["reward"] = 0.0
            rows[i]["r_env"] = 0.0
            rows[i]["done"] = False
        rows[idxs[-1]]["reward"] = r
        rows[idxs[-1]]["r_env"] = r
        rows[idxs[-1]]["done"] = bool(done)
        pending[seat] = []

    last_diff = {0: 0, 1: 0}
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            d_now = diff_view(player)
            settle(player, d_now, False)             # 上一个回合结算
            last_diff[player] = d_now
            used: set[int] = set()
            turn_rows: list[int] = []
            for op_idx in range(int(K)):
                av = avail_excluding(state, player, macro, used)
                if not av:
                    break
                cls, logp_old = _sample_cls(policy, state, player, feat, macro, av, gen=gen)
                if cls == HOLD_CLS:
                    if op_idx == 0:
                        n_hold_turns += 1
                    break
                op, tid = decode_excluding(state, player, cls, used)
                if op is None:
                    break
                obs = feat.encode_observation(state, player, np.zeros(96))
                stats_v = np.asarray(obs["stats"], dtype=np.float32)
                if stats_v.shape[0] != want_stats:
                    raise RuntimeError(f"stats 维度 {stats_v.shape[0]} ≠ {want_stats}")
                state.apply_operation_list(int(player), [op])
                if tid is not None:
                    used.add(int(tid))
                rows.append({
                    "board": np.asarray(obs["board"], dtype=np.float32), "stats": stats_v,
                    "player": int(player), "seat": int(player), "macro_id": int(_slot(cls, macro)),
                    "avail_mask": _mask(av, len(macro)), "logp_old": float(logp_old),
                    "reward": 0.0, "q_center": 0.0, "round": int(state.round_index),
                    "game_id": int(game_id), "cls": int(cls), "r_env": 0.0,
                    "diff0": int(d_now),
                    "op": (int(op.op_type), int(op.arg0), int(op.arg1)),
                    "turn_idx": int(turn_idx), "op_idx": int(op_idx), "n_ops_in_turn": 0,
                    "engine": engine_tag(state), "t_avail": 0.0, "t_encode": 0.0,
                    "t_forward": 0.0, "t_aux": 0.0, "t_pos": 0.0, "t_engine": 0.0,
                    "done": False, "truncated": False, "n_avail": len(av),
                    "hp_us": int(state.bases[player].hp),
                    "hp_opp": int(state.bases[1 - player].hp), "diff": int(d_now),
                })
                turn_rows.append(len(rows) - 1)
                hist[int(cls)] += 1
                n_ops += 1
            n_turns += 1
            for i in turn_rows:
                rows[i]["n_ops_in_turn"] = len(turn_rows)
            pending[player] = turn_rows
            trace.append({"turn_idx": int(turn_idx), "seat": int(player),
                          "round": int(state.round_index),
                          "ops": [rows[i]["op"] for i in turn_rows]})
            turn_idx += 1
        if not state.terminal:
            state.advance_round()

    terminal = bool(state.terminal)
    for p in (0, 1):
        settle(p, diff_view(p), terminal)
    policy.train(was_training)
    if stats_out is not None:
        stats_out.update({
            "seed": int(seed), "game_id": int(game_id), "engine": engine_tag(state),
            "rows": len(rows), "ops": int(n_ops), "turns": int(n_turns),
            "hold_turns": int(n_hold_turns),
            "ops_per_turn": n_ops / max(n_turns, 1),
            "class_hist": hist.tolist(), "terminal": terminal,
            "hp_final": [int(state.bases[0].hp), int(state.bases[1].hp)],
            "rounds": int(state.round_index), "trace": trace})
    return rows


def _mask(av, m: int) -> np.ndarray:
    mask = np.zeros(int(m), dtype=bool)
    for mid, _c in av:
        mask[int(mid)] = True
    return mask


def _slot(cls: int, macro: Sequence[int]) -> int:
    for i, c in enumerate(macro):
        if int(c) == int(cls):
            return i
    raise KeyError(f"类 {cls} 不在 macro {macro} 里")
