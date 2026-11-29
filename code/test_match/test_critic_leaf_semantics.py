"""Leaf scoring must include HP changes already realized during search rollout."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from my_ai.az_intent.critic_leaf import CriticLeaf  # noqa: E402


class ConstantValue:
    value_head = SimpleNamespace()

    def forward_value(self, obs):
        return torch.full((len(obs["board"]),), 3.0)


class DummyFeatures:
    def encode_observation(self, state, player, actions):
        return {"board": np.zeros((1, 1, 1), dtype=np.float32),
                "stats": np.zeros(1, dtype=np.float32)}


def state(hp0: int, hp1: int, round_index: int, terminal: bool = False):
    return SimpleNamespace(bases=[SimpleNamespace(hp=hp0), SimpleNamespace(hp=hp1)],
                           round_index=round_index, terminal=terminal)


def test_leaf_hp_delta() -> None:
    leaf = CriticLeaf(ConstantValue(), DummyFeatures(), ckpt="dummy", gamma=0.99)
    # Root diff is 10, but a rollout changes the leaf diff to 2.
    nonterminal = state(12, 10, 102)
    terminal = state(3, 10, 102, terminal=True)
    scores = leaf.values([nonterminal, terminal], 0, root_round=100, hp_now=10.0)
    assert abs(scores[0] - (2.0 + 0.99**2 * 3.0)) < 1e-6, scores
    assert scores[1] == -7.0, scores


if __name__ == "__main__":
    test_leaf_hp_delta()
    print("critic leaf HP semantics: PASS")
