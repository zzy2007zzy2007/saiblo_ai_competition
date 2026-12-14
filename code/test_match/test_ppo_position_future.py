"""CPU checks for the frozen-base quiet-future position model."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from my_ai.az_intent.ppo_position_future import (
    FUTURE_FORMAT, OLD_FORMAT, FuturePositionNet, future_inputs,
    load_position_checkpoint, make_position_net,
)


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(12)
    model = FuturePositionNet().eval()
    assert all(not p.requires_grad for p in model.base.parameters())
    board = torch.randn(2, 28, 19, 19)
    fb = torch.randn(2, 16, 28, 19, 19).half()
    fs = torch.randn(2, 16, 42).half()
    valid = torch.tensor([[1] * 7 + [0] * 9, [0] * 16], dtype=torch.bool)
    with torch.no_grad():
        expected = model.base(board)["action_map"]
        actual = model(board, fb, fs, valid)["action_map"]
    assert torch.equal(actual, expected), "zero residual must preserve base logits exactly"

    # Perturb future branch output weights to test information flow, then verify
    # invalid frames are ignored exactly (including encoder biases).
    torch.nn.init.normal_(model.fusion[-1].weight, std=0.01)
    torch.nn.init.normal_(model.fusion[-1].bias, std=0.01)
    fb_pad = fb.masked_fill(~valid[:, :, None, None, None], float("nan"))
    fs_pad = fs.masked_fill(~valid[:, :, None], float("nan"))
    with torch.no_grad():
        ref = model(board, fb, fs, valid)["action_map"]
        masked = model(board, fb_pad, fs_pad, valid)["action_map"]
    assert torch.equal(ref, masked), "padded future frames must not affect logits"
    assert (ref - expected).abs().max().item() > 0
    model.train()
    model.zero_grad(set_to_none=True)
    model(board[:1], fb[:1], fs[:1], valid[:1])["action_map"].square().mean().backward()
    assert model.future_board_encoder.weight.grad is not None
    assert model.future_board_encoder.weight.grad.abs().sum().item() > 0
    assert model.future_stats_frame_encoder[0].weight.grad.abs().sum().item() > 0
    assert all(p.grad is None for p in model.base.parameters())

    # Both checkpoint formats load to the appropriate eval-mode network.
    with tempfile.TemporaryDirectory() as td:
        old = make_position_net(False)
        old_path = Path(td) / "old.pt"
        torch.save({"format": OLD_FORMAT, "model_state": old.state_dict()}, old_path)
        old_loaded = load_position_checkpoint(old_path)
        assert not isinstance(old_loaded, FuturePositionNet) and not old_loaded.training
        new_path = Path(td) / "new.pt"
        torch.save({"format": FUTURE_FORMAT, "model_state": model.state_dict()}, new_path)
        new_loaded = load_position_checkpoint(new_path)
        assert isinstance(new_loaded, FuturePositionNet) and not new_loaded.training

    from my_ai.az_intent.game_state_facade import GameStateFacade
    st = GameStateFacade.initial(seed=44, cold_handle_rule_illegal=False)
    encoded = future_inputs(st, 0)
    assert set(encoded) == {"future_board", "future_stats", "future_valid"}
    assert encoded["future_board"].shape == (16, 28, 19, 19)
    assert encoded["future_board"].dtype == np.float16
    assert encoded["future_stats"].shape == (16, 42)
    assert encoded["future_valid"].shape == (16,) and encoded["future_valid"].dtype == np.bool_
    print("PASS: base equivalence, future gradients, padding mask, both checkpoint formats, future_inputs")


if __name__ == "__main__":
    main()
