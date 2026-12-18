"""CPU checks for PPO leaf position-centering semantics.

Run from the repository root with the training environment's Python:
    python code/test_match/test_leaf_position_center.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from my_ai.az_intent.ppo_leaf_train import policy_loss, position_centers  # noqa: E402


def row(game: int, seat: int, classes, choice: int, adv: float) -> dict:
    return {
        "game": game,
        "seat": seat,
        "cls": np.asarray(classes, dtype=np.int64),
        "choice": choice,
        "adv": adv,
    }


def close(actual, expected, *, atol=1e-7):
    assert np.isclose(float(actual), float(expected), atol=atol), (actual, expected)


def test_position_centers_leave_one_game_out_and_shrink():
    # The selected class is 5 and has two positions in each eligible row.
    # Both decisions from game 1 are excluded together for game 1's center.
    rows = [
        row(1, 0, [5, 5, 9], 0, 10.0),
        row(1, 0, [5, 5, 9], 1, 12.0),
        row(2, 0, [5, 5], 0, 20.0),
        row(3, 0, [5, 5], 1, 30.0),
        # Same class in another seat must form a separate group.
        row(2, 1, [5, 5], 0, 100.0),
    ]
    stats = position_centers(rows)
    assert isinstance(stats, dict)

    # b = sum(other-game advantages) / (other-game sample count + 32).
    close(rows[0]["pos_center"], 50.0 / 34.0)
    close(rows[1]["pos_center"], 50.0 / 34.0)
    close(rows[2]["pos_center"], 52.0 / 35.0)
    close(rows[3]["pos_center"], 42.0 / 35.0)
    close(rows[4]["pos_center"], 0.0)  # only one game in this seat/class group


def test_position_centers_ignore_single_position_rows():
    rows = [
        row(1, 0, [4, 4], 0, 8.0),
        row(2, 0, [4], 0, 1000.0),  # selected class has only one legal position
        row(3, 0, [4, 4], 1, 16.0),
    ]
    position_centers(rows)
    close(rows[0]["pos_center"], 16.0 / 33.0)
    close(rows[1]["pos_center"], 0.0)
    close(rows[2]["pos_center"], 8.0 / 33.0)


def test_position_centers_separate_selected_classes():
    rows = [
        row(1, 0, [2, 2, 7, 7], 0, 8.0),
        row(2, 0, [2, 2, 7, 7], 2, 24.0),
    ]
    position_centers(rows)
    close(rows[0]["pos_center"], 0.0)
    close(rows[1]["pos_center"], 0.0)


def test_policy_loss_gradient_split_and_value_preservation():
    # Unclipped PPO: class receives -r*A; position receives -r*(A-b).
    class_logp = torch.tensor([0.05], dtype=torch.float64, requires_grad=True)
    pos_logp = torch.tensor([0.02], dtype=torch.float64, requires_grad=True)
    ratio = (class_logp + pos_logp).exp()
    adv = torch.tensor([2.0], dtype=torch.float64)
    center = torch.tensor([0.5], dtype=torch.float64)

    loss = policy_loss(ratio, adv, pos_logp, center, 0.2)
    (grad_cls, grad_pos) = torch.autograd.grad(loss.sum(), (class_logp, pos_logp))
    r = float(ratio.detach()[0])
    close(grad_cls, -r * 2.0)
    close(grad_pos, -r * (2.0 - 0.5))

    original = policy_loss(ratio.detach(), adv, pos_logp.detach(), None, 0.2)
    close(loss.detach()[0], original[0])


def test_policy_loss_clipped_gate_suppresses_center_gradient():
    # Positive advantage above the upper PPO clip has no policy gradient, so
    # the position correction must also be gated off.
    class_logp = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    pos_logp = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    ratio = (class_logp + pos_logp + 0.5).exp()  # r > 1 + clip
    adv = torch.tensor([1.0], dtype=torch.float64)
    center = torch.tensor([0.4], dtype=torch.float64)
    loss = policy_loss(ratio, adv, pos_logp, center, 0.2)
    grad_cls, grad_pos = torch.autograd.grad(loss.sum(), (class_logp, pos_logp))
    close(grad_cls, 0.0)
    close(grad_pos, 0.0)


def test_policy_loss_none_matches_original_clipped_ppo():
    ratio = torch.tensor([0.7, 1.3, 1.0], dtype=torch.float64)
    adv = torch.tensor([2.0, 2.0, -3.0], dtype=torch.float64)
    pos_logp = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    clip = 0.2
    got = policy_loss(ratio, adv, pos_logp, None, clip)
    expected = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    torch.testing.assert_close(got, expected)


def main():
    tests = [value for name, value in globals().copy().items()
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} CPU checks passed")


if __name__ == "__main__":
    main()
