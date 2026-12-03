"""Deterministic, isolated H16 counterfactuals for PPO v3 rollout collection.

All branch randomness is derived from the decision key, never the live PPO
generator. Branches run on cloned C++ states with the frozen pre-update policy.
"""
from __future__ import annotations

import hashlib
import math
import time
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

SAMPLE_P = 0.005
HORIZON = 16
N_ALTERNATIVES = 2
GAMMA = 0.99


def _u01(*parts: object) -> float:
    raw = "|".join(map(str, parts)).encode("utf-8")
    n = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
    return (n + 0.5) / (2**64)


def sampled(seed: int, seat: int, round_no: int) -> bool:
    """Stable A/B-paired decision sample, independent of all action RNGs."""
    return _u01("ppo-v3-cf-sample-v1", int(seed), int(seat), int(round_no)) < SAMPLE_P


def q_cutoff(ret: float, n: int, value: float, terminal: bool,
             gamma: float = GAMMA) -> float:
    return float(ret if terminal else ret + (gamma ** int(n)) * float(value))


def _obs(policy: Any, state: Any, player: int, feat: Any, board_dtype: str) -> dict:
    from my_ai.az_intent.ppo_v3_collect import quantize_board
    raw = feat.encode_observation(state, int(player), np.zeros(96, dtype=np.float32))
    _q, board = quantize_board(np.asarray(raw["board"], dtype=np.float32), board_dtype)
    result = {"board": torch.from_numpy(board).to(policy.device),
              "stats": torch.from_numpy(np.asarray(raw["stats"], dtype=np.float32)).to(policy.device)}
    if str(getattr(policy, "arch", "bb")) == "hybrid":
        from my_ai.az_intent.ppo_hybrid_observation import encode_entities
        result["entities"] = torch.from_numpy(np.asarray(encode_entities(state, player),
                                                        dtype=np.float32)).to(policy.device)
    return result


def _distribution(policy: Any, state: Any, player: int, feat: Any, board_dtype: str,
                  macro: tuple[int, ...]):
    from my_ai.az_intent.ppo_v3_pos import available_classes
    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    av = available_classes(state, player, macro=macro)
    mask = np.zeros(len(macro), dtype=bool)
    for m, _ in av:
        mask[int(m)] = True
    if not mask.any():
        raise RuntimeError(f"empty legal set in CF branch: seat={player} round={state.round_index}")
    obs = _obs(policy, state, player, feat, board_dtype)
    with torch.no_grad():
        lp = masked_log_softmax(policy(obs).reshape(1, -1),
                                torch.as_tensor(mask, device=policy.device).reshape(1, -1))[0]
    probs = lp.exp().detach().cpu().numpy().astype(np.float64)
    probs /= probs.sum()
    return av, probs


def _slot(probs: np.ndarray, u: float) -> int:
    return min(len(probs) - 1, int(np.searchsorted(np.cumsum(probs), u, side="right")))


def _position_snapshot():
    from my_ai.az_intent import ppo_v3_pos as pos
    return (dict(pos._TOWER_BORN), dict(pos.DOWNGRADE_BLOCK_STATS))


@contextmanager
def _isolated_position_state(snapshot):
    from my_ai.az_intent import ppo_v3_pos as pos
    born, block = snapshot
    pos._TOWER_BORN.clear(); pos._TOWER_BORN.update(born)
    pos.DOWNGRADE_BLOCK_STATS.clear(); pos.DOWNGRADE_BLOCK_STATS.update(block)
    try:
        yield
    finally:
        pos._TOWER_BORN.clear(); pos._TOWER_BORN.update(born)
        pos.DOWNGRADE_BLOCK_STATS.clear(); pos.DOWNGRADE_BLOCK_STATS.update(block)


def _decode_apply(policy, state, player, stream_key, feat, board_dtype, macro,
                  position_decider=None):
    from my_ai.az_intent.ppo_v3_pos import step_decision
    av, probs = _distribution(policy, state, player, feat, board_dtype, macro)
    slot = _slot(probs, _u01(stream_key, int(state.round_index), int(player), "actor"))
    cls = int(macro[slot])
    if position_decider is None:
        av = av if av is not None else _distribution(policy, state, player, feat, board_dtype, macro)[0]
        op, _ = step_decision(state, player, cls, av=av, macro=macro)
    else:
        # Position adapters in training accept an explicit torch generator. Its
        # branch-local seed keeps positional ties out of the rollout generator.
        av = av if av is not None else _distribution(policy, state, player, feat, board_dtype, macro)[0]
        g = torch.Generator(device="cpu").manual_seed(int(_u01(stream_key, state.round_index,
                                                                  player, "position") * (2**63 - 1)))
        board = _obs(policy, state, player, feat, board_dtype)["board"].detach().cpu().numpy()
        op, _snap, _extra = position_decider(state, player, cls, av, macro, board, g)
    if op is not None:
        if not state.can_apply_operation(int(player), op):
            raise RuntimeError(f"illegal CF op seat={player} cls={cls} round={state.round_index}: {op!r}")
        state.apply_operation_list(int(player), [op])
    else:
        state.apply_operation_list(int(player), [])


def _value(policy, state, player, feat, board_dtype) -> float:
    obs = _obs(policy, state, player, feat, board_dtype)
    with torch.no_grad():
        v = policy.forward_value(obs)
    return float(v.reshape(-1)[0].item())


def _diff(state, player: int) -> float:
    return float(int(state.bases[player].hp) - int(state.bases[1 - player].hp))


def _branch(policy, root, seat, root_op, key, feat, board_dtype, macro,
            position_decider, max_rounds: int) -> float:
    state = root.clone()
    if root_op is not None:
        if not state.can_apply_operation(int(seat), root_op):
            raise RuntimeError("actual/alternative root operation became illegal on clone")
        state.apply_operation_list(int(seat), [root_op])
    else:
        state.apply_operation_list(int(seat), [])
    ret, n, prev_diff = 0.0, 0, _diff(root, seat)
    if state.terminal:
        return _diff(state, seat) - prev_diff
    # Each interval ends at the next decision boundary for the root seat.
    while not state.terminal and n < HORIZON:
        if int(seat) == 0:
            _decode_apply(policy, state, 1, key, feat, board_dtype, macro, position_decider)
            if not state.terminal:
                state.advance_round()
        else:
            state.advance_round()
            if not state.terminal:
                _decode_apply(policy, state, 0, key, feat, board_dtype, macro, position_decider)
        now = _diff(state, seat)
        ret += (GAMMA ** n) * (now - prev_diff)
        n += 1
        prev_diff = now
        if state.terminal or n >= HORIZON or int(state.round_index) >= int(max_rounds):
            break
        # At the next boundary, the root seat acts under the frozen policy;
        # the next loop advances the complementary half-round.
        _decode_apply(policy, state, int(seat), key, feat, board_dtype, macro, position_decider)
        if state.terminal:
            now = _diff(state, seat)
            ret += (GAMMA ** n) * (now - prev_diff)
            n += 1
            break
    terminal = bool(state.terminal)
    value = 0.0 if terminal else _value(policy, state, seat, feat, board_dtype)
    return q_cutoff(ret, n, value, terminal)


def estimate(policy, root, seat: int, actual_op, seed: int, game_id: int,
             round_no: int, feat, board_dtype: str, macro,
             position_decider=None, max_rounds: int = 512) -> tuple[float, int, float]:
    """Q(actual) - mean of K=2 frozen-policy legal-class alternatives; raw units."""
    start = time.perf_counter()
    macro = tuple(int(x) for x in macro)
    key = f"ppo-v3-cf-v1|{int(seed)}|{int(game_id)}|{int(seat)}|{int(round_no)}"
    pos_snapshot = _position_snapshot()
    with _isolated_position_state(pos_snapshot):
        av, probs = _distribution(policy, root, seat, feat, board_dtype, macro)
    actual_q = _isolated_call(pos_snapshot, _branch, policy, root, seat, actual_op,
                              key + "|shared", feat, board_dtype, macro,
                              position_decider, max_rounds)
    alts = []
    q_by_cls: dict[int, float] = {}
    q_by_op: dict[tuple[int, int, int] | None, float] = {
        _op_key(actual_op): actual_q
    }
    for k in range(N_ALTERNATIVES):
        slot = _slot(probs, _u01(key, "alt", k))
        cls = int(macro[slot])
        if cls not in q_by_cls:
            # Decode on an isolated clone through the same configured position
            # route. Repeated classes reuse their branch and retain both weights.
            branch_root = root.clone()
            with _isolated_position_state(pos_snapshot):
                if position_decider is None:
                    from my_ai.az_intent.ppo_v3_pos import step_decision
                    op, _snap = step_decision(branch_root, seat, cls, av=av, macro=macro)
                else:
                    g = torch.Generator(device="cpu").manual_seed(
                        int(_u01(key, "alternative-position", cls) * (2**63 - 1)))
                    board = _obs(policy, branch_root, seat, feat, board_dtype)["board"].detach().cpu().numpy()
                    op, _snap, _extra = position_decider(branch_root, seat, cls, av,
                                                         macro, board, g)
            op_key = _op_key(op)
            if op_key not in q_by_op:
                q_by_op[op_key] = _isolated_call(
                    pos_snapshot, _branch, policy, root, seat, op, key + "|shared", feat,
                    board_dtype, macro, position_decider, max_rounds)
            q_by_cls[cls] = q_by_op[op_key]
        alts.append(q_by_cls[cls])
    raw = float(actual_q - sum(alts) / float(N_ALTERNATIVES))
    if not math.isfinite(raw):
        raise RuntimeError(f"non-finite CF advantage game={game_id} seat={seat} round={round_no}")
    # Number of distinct root class branches; repeated samples retain weight.
    branches = len(q_by_op)
    return raw, branches, time.perf_counter() - start


def _op_key(op):
    return None if op is None else (int(op.op_type), int(op.arg0), int(op.arg1))


def _isolated_call(snapshot, fn, *args):
    with _isolated_position_state(snapshot):
        return fn(*args)


def self_check() -> None:
    """Fast purity and score checks; no game or worker is started."""
    gen = torch.Generator().manual_seed(17)
    before = gen.get_state().clone()
    a = sampled(123, 0, 9)
    if sampled(123, 0, 9) != a or not torch.equal(before, gen.get_state()):
        raise AssertionError("sampling must be deterministic and generator-independent")
    ret = 1.0 + GAMMA * -0.5 + GAMMA**2 * 2.0
    if not math.isclose(q_cutoff(ret, 3, 4, False), ret + GAMMA**3 * 4, abs_tol=1e-12):
        raise AssertionError("nonterminal bootstrap math failed")
    if not math.isclose(q_cutoff(ret, 3, 4, True), ret, abs_tol=1e-12):
        raise AssertionError("terminal branch must not bootstrap")
