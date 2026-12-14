"""Check the HP semantics and dispatch of adaptive PPO critic leaves."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent import adaptive_flat_pos  # noqa: E402
from my_ai.az_intent.critic_leaf import CriticLeaf  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from my_ai.az_intent.ppo_v3_pos import _random_candidate_ops  # noqa: E402


class ConstantPolicy:
    value_head = object()

    def forward_value(self, obs):
        return torch.full((len(obs["board"]), 1), 2.0)


class TrivialFeatures:
    def encode_observation(self, _state, _player, _zeros):
        return {"board": np.zeros((1, 1, 1), dtype=np.float32),
                "stats": np.zeros(1, dtype=np.float32)}


def leaf(round_index, hp0, hp1, terminal=False):
    return SimpleNamespace(round_index=round_index,
                           bases=[SimpleNamespace(hp=hp0), SimpleNamespace(hp=hp1)],
                           terminal=terminal)


def main():
    critic = CriticLeaf(ConstantPolicy(), TrivialFeatures(), ckpt="test",
                        gamma=0.99, batch_size=8)
    states = [leaf(26, 45, 40), leaf(26, 35, 40, terminal=True)]
    p0 = critic.values(states, 0, root_round=10, hp_now=99.0)
    p1 = critic.values(states, 1, root_round=10, hp_now=-99.0)
    assert np.allclose(p0, [5 + 0.99 ** 16 * 2, -5])
    assert np.allclose(p1, [-5 + 0.99 ** 16 * 2, 5])

    state = GameStateFacade.initial(seed=20261130, cold_handle_rule_illegal=True)
    cands = [op for op in _random_candidate_ops(state, 0, 0)
             if state.can_apply_operation(0, op)][:2]
    assert len(cands) == 2
    calls = []

    class RecordingCritic:
        def values(self, leaves, player, *, root_round):
            calls.append((player, root_round, len(leaves)))
            return np.array([s.bases[player].hp - s.bases[1 - player].hp
                             for s in leaves], dtype=np.float64)

    prev = adaptive_flat_pos._CRITIC.copy()
    old_source = os.environ.get("AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE")
    old_budget = os.environ.get("AZAI_PPO_V3_ADAPTIVE_B_PER_CAND")
    try:
        adaptive_flat_pos._CRITIC.clear()
        adaptive_flat_pos._CRITIC["evaluator"] = RecordingCritic()
        os.environ["AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE"] = "critic"
        os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "2"
        _, detail = adaptive_flat_pos.select(
            state, 0, 0, game_seed=7, candidates=cands,
            simulate=lambda op, k: leaf(int(state.round_index) + 16,
                                         50 + int(op.arg0) % 2 + k, 50),
            return_detail=True)
        assert calls and all(p == 0 and r == state.round_index for p, r, _ in calls)
        assert detail["random"] == 4
    finally:
        adaptive_flat_pos._CRITIC.clear()
        adaptive_flat_pos._CRITIC.update(prev)
        if old_source is None:
            os.environ.pop("AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE", None)
        else:
            os.environ["AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE"] = old_source
        if old_budget is None:
            os.environ.pop("AZAI_PPO_V3_ADAPTIVE_B_PER_CAND", None)
        else:
            os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = old_budget
    print("critic leaf HP semantics and adaptive dispatch: PASS")


if __name__ == "__main__":
    main()
