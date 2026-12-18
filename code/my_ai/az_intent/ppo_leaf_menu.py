"""One native operation per candidate, with shared quiet observations for PPO and E3."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from . import ppo_v3_pos as P
from .critic_leaf import hp_diff
from .light_s1hp import enemy_count_grid


def _legal_ops(state, player, cls):
    if cls == P.HOLD_CLS:
        return [None]
    if cls in P.BASE_UPGRADE_CLASSES:
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType

        kind = (OperationType.UPGRADE_GENERATION_SPEED if cls == 21
                else OperationType.UPGRADE_GENERATED_ANT)
        ops = [Operation(kind)]
    else:
        ops = P._random_candidate_ops(state, player, cls)
    unique = {}
    for op in ops:
        if state.can_apply_operation(player, op):
            unique[P._op_to_pos(op)] = op
    if cls == 17:
        density = enemy_count_grid(state, player)
        keys = sorted(unique, key=lambda t: (-int(density[t[1], t[2]]), t[1], t[2]))
        return [unique[t] for t in keys[:24]]
    return list(unique.values())


@torch.no_grad()
def _values(critic, boards, stats):
    """Same FP32 inputs, batching and HP units as CriticLeaf.values."""
    out = np.empty(len(boards), dtype=np.float64)
    start = perf_counter()
    for i in range(0, len(boards), critic.batch_size):
        sl = slice(i, i + critic.batch_size)
        obs = {"board": torch.as_tensor(boards[sl], dtype=torch.float32),
               "stats": torch.as_tensor(stats[sl], dtype=torch.float32)}
        out[sl] = critic.policy.forward_value(obs).detach().cpu().numpy().reshape(-1)
    critic.forward_s += perf_counter() - start
    critic.n_states += len(boards)
    return out * critic.hp_scale


def root_value(critic, board, stats) -> float:
    """Undiscounted remaining HP return, excluding the root HP difference."""
    return float(_values(critic, np.asarray(board)[None], np.asarray(stats)[None])[0])


def build_menu(state, player, class_logp, critic, feat, *, k=2, add_hold=False, horizon=16,
               root_depth=0, keep_leaves=False):
    """Rank legal classes stably, expand native operations, score H quiet advances.

    A forced root action normally skips evaluation. Tree nodes requiring actual
    values can set keep_leaves even when the opponent acts in the root round.
    Class blocks follow the actor's tie order. HOLD occupies a slot when ranked.
    """
    t0 = perf_counter()
    player = int(player)
    if player not in (0, 1) or k < 1 or horizon < 0 or state.terminal:
        raise ValueError("invalid player, k, horizon or terminal root")
    if not class_logp or any(not 0 <= c < 24 or not np.isfinite(lp)
                             for c, lp in class_logp.items()):
        raise ValueError("expected nonempty finite legal-class log probabilities")
    if add_hold and P.HOLD_CLS not in class_logp:
        raise ValueError("cannot add HOLD absent from the actor mask")
    ranked = sorted(class_logp, key=class_logp.get, reverse=True)
    classes, actions = [], []
    fallback = 0
    kept = 0
    for c in ranked:
        ops = _legal_ops(state, player, int(c))
        if not ops:
            fallback += 1
            continue
        classes.extend([int(c)] * len(ops))
        actions.extend(ops)
        kept += 1
        if kept == k:
            break
    if add_hold and P.HOLD_CLS not in classes:
        classes.append(P.HOLD_CLS)
        actions.append(None)
    if not actions:
        raise ValueError("no legal leaf candidates, check HOLD and class mask")
    triples = [P._op_to_pos(op) if op is not None else None for op in actions]
    if len(set(triples)) != len(triples):
        raise ValueError("native operation belongs to multiple classes")
    n = len(actions)
    ids = np.asarray(classes, dtype=np.int64)
    aux = np.zeros((n, 32), dtype=np.float32)
    aux[np.arange(n), ids] = 1
    aux[:, 27] = player
    aux[:, 31] = np.clip([class_logp[c] for c in classes], -10, 0) / 10
    for i, (c, op) in enumerate(zip(classes, actions)):
        if c >= 21:
            continue
        if 1 <= c <= 16:
            tower = state.tower_by_id(int(op.arg0))
            x, y = tower.x, tower.y
        else:
            x, y = op.arg0, op.arg1
        aux[i, 24:27] = (x / 9 - 1, y / 9 - 1, 1)
    t1 = perf_counter()
    timing = dict(candidates_s=t1 - t0, advance_s=0., encode_s=0., critic_s=0.)
    result = dict(cls=ids, ops=triples, aux=aux, fallback=fallback,
                  forced=n == 1, timing=timing)
    if n == 1 and not root_depth and not keep_leaves:
        result.update(leaf_board=np.zeros((1, 28, 19, 19), np.float16),
                      leaf_stats=np.zeros((1, 42), np.float16),
                      base=np.zeros(1, np.float32), terminal=np.zeros(1, bool))
        timing["total_s"] = perf_counter() - t0
        return result

    if not critic.term_hp:
        raise ValueError("quiet PPO requires exact terminal HP")
    leaves = []
    for op in actions:
        st = state.clone()
        if op is not None:
            st.apply_operation_list(player, [op])
        # P1's state already includes P0's action. No extra advance for P1.
        for _ in range(horizon):
            if st.terminal:
                break
            st.advance_round()
        leaves.append(st)
    t2 = perf_counter()
    boards = np.empty((n, 28, 19, 19), dtype=np.float32)
    stats = np.empty((n, 42), dtype=np.float32)
    zeros = np.zeros(96)
    for i, st in enumerate(leaves):
        obs = feat.encode_observation(st, player, zeros)
        boards[i], stats[i] = obs["board"], obs["stats"]
    t3 = perf_counter()
    terminal = np.asarray([st.terminal for st in leaves], dtype=bool)
    delta = np.asarray([st.round_index - state.round_index for st in leaves])
    base = np.asarray([hp_diff(st, player) for st in leaves], dtype=np.float64)
    if not terminal.any():
        base += np.power(critic.gamma, root_depth + delta) * _values(critic, boards, stats)
    elif not terminal.all():
        live = ~terminal
        base[live] += np.power(critic.gamma, root_depth + delta[live]) * _values(critic, boards[live], stats[live])
    t4 = perf_counter()
    if not np.isfinite(base).all():
        raise ValueError("nonfinite critic scores")
    aux[:, 28] = delta / 16
    aux[:, 29] = terminal
    aux[:, 30] = (base - hp_diff(state, player)) / 10
    result.update(leaf_board=boards.astype(np.float16), leaf_stats=stats.astype(np.float16),
                  base=base.astype(np.float32), terminal=terminal)
    if keep_leaves:
        result["states"] = leaves
    timing.update(advance_s=t2 - t1, encode_s=t3 - t2, critic_s=t4 - t3,
                  total_s=perf_counter() - t0)
    return result
