"""A stats-only PPO student for sparse adaptive-flat rollout actions."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CKPT = "checkpoints/ppo_cls_prior_statsmlp_distilled.pt"
_MODELS: dict[str, object] = {}


def _model():
    from my_ai.az_intent.sparse_ucb import load_prior_net

    raw = os.environ.get("AZAI_PPO_V3_ADAPTIVE_SPARSE_MLP_CKPT", DEFAULT_CKPT)
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    key = str(path.resolve())
    if key not in _MODELS:
        _MODELS[key] = load_prior_net(key)
    return _MODELS[key]


def choose_action(state, side: int, rng: np.random.Generator, *, select_mode: str):
    """Choose a legal class, then a uniformly random legal operation in it.

    HOLD returns ``(None, 23)``.  The class network's independent Sigmoid
    scores are renormalized only over currently legal classes.
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.ppo_v3_pos import (
        _random_candidate_ops, available_classes, HOLD_CLS,
    )

    side = int(side)
    classes = [int(cls) for _, cls in available_classes(state, side)]
    if not classes or HOLD_CLS not in classes:
        raise ValueError(f"rollout MLP has no legal HOLD class: side={side}, classes={classes}")
    stats = np.asarray(default_feat().encode_stats(state, side), dtype=np.float32)
    if stats.shape[0] < 42:
        raise ValueError(f"rollout MLP needs stats42, got {stats.shape}")
    weights = np.asarray(_model().probs(stats), dtype=np.float64)[classes]
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(f"rollout MLP invalid legal class scores: {weights}")
    if select_mode == "sample":
        cls = classes[int(rng.choice(len(classes), p=weights / weights.sum()))]
    elif select_mode == "top1":
        cls = classes[int(np.argmax(weights))]
    else:
        raise ValueError(f"rollout MLP select mode must be sample|top1: {select_mode}")
    if cls == HOLD_CLS:
        return None, cls
    if cls in (21, 22):
        kind = (OperationType.UPGRADE_GENERATION_SPEED if cls == 21
                else OperationType.UPGRADE_GENERATED_ANT)
        op = Operation(kind)
        if not state.can_apply_operation(side, op):
            raise ValueError(f"rollout MLP class {cls} marked legal but base upgrade failed")
        return op, cls
    candidates = _random_candidate_ops(state, side, cls)
    if not candidates:
        raise ValueError(f"rollout MLP class {cls} marked legal but has no legal operation")
    # The first legal element in a uniform random permutation is uniform over
    # the legal subset. Usually this needs just one legality check.
    for i in rng.permutation(len(candidates)):
        op = candidates[int(i)]
        if state.can_apply_operation(side, op):
            return op, cls
    raise ValueError(f"rollout MLP class {cls} marked legal but has no legal operation")
