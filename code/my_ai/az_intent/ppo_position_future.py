"""Independent position policy with a quiet-future residual branch."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from my_ai.az_intent.train_pos_rng import make_small_posnet

OLD_FORMAT = "ppo_independent_position/1"
FUTURE_FORMAT = "ppo_independent_position_future/1"
HORIZON = 16


class FuturePositionNet(nn.Module):
    """Freeze the positional base for PPO or train both branches for distillation."""

    quiet_future = True

    def __init__(self, variant: str = "linear", *, train_base: bool = False):
        super().__init__()
        if variant not in ("linear", "conv3d"):
            raise ValueError(f"unknown future position variant: {variant!r}")
        self.future_variant = variant
        self.base = make_small_posnet(dropout=0.0)
        self.train_base = train_base
        self.base.requires_grad_(train_base)

        # Share the 28→8 spatial projection across the 16 future frames, then
        # retain each frame as a separate channel group for the fusion stack.
        self.future_board_encoder_frame = nn.Conv2d(28, 8, kernel_size=1)
        if variant == "linear":
            self.future_board_encoder = nn.Conv2d(HORIZON * 8, 16, kernel_size=1)
        else:
            self.future_temporal = nn.Sequential(
                nn.Conv3d(8, 8, kernel_size=3, stride=(2, 1, 1), padding=1), nn.ReLU(inplace=True),
                nn.Conv3d(8, 8, kernel_size=3, stride=(2, 1, 1), padding=1), nn.ReLU(inplace=True),
            )
            self.future_board_encoder = nn.Conv2d(4 * 8, 16, kernel_size=1)
        self.future_spatial_norm = nn.GroupNorm(1, 16)
        self.future_stats_frame_encoder = nn.Sequential(nn.Linear(42, 8), nn.ReLU(inplace=True))
        self.future_stats_encoder = nn.Sequential(nn.Linear(HORIZON * 8 + HORIZON, 16),
                                                  nn.LayerNorm(16), nn.ReLU(inplace=True))
        self.fusion = nn.Sequential(
            nn.Conv2d(24 + 16 + 16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 24, 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, board: torch.Tensor, future_board: torch.Tensor,
                future_stats: torch.Tensor, future_valid: torch.Tensor) -> dict[str, torch.Tensor]:
        if board.ndim != 4 or board.shape[1:] != (28, 19, 19):
            raise ValueError(f"board must be (B,28,19,19), got {tuple(board.shape)}")
        b = board.shape[0]
        if future_board.shape != (b, HORIZON, 28, 19, 19):
            raise ValueError(f"future_board must be (B,16,28,19,19), got {tuple(future_board.shape)}")
        if future_stats.shape != (b, HORIZON, 42) or future_valid.shape != (b, HORIZON):
            raise ValueError("future_stats/future_valid must be (B,16,42)/(B,16)")
        dtype = next(self.base.parameters()).dtype
        board = board.to(dtype=dtype)
        future_board = future_board.to(device=board.device, dtype=dtype)
        future_stats = future_stats.to(device=board.device, dtype=dtype)
        valid_bool = future_valid.to(device=board.device, dtype=torch.bool)
        valid_map = valid_bool[:, :, None, None, None]
        # where (rather than multiplication) also clears NaNs in padding.
        clean_board = torch.where(valid_map, future_board, torch.zeros_like(future_board))
        clean_stats = torch.where(valid_bool[:, :, None], future_stats,
                                  torch.zeros_like(future_stats))
        with torch.set_grad_enabled(self.train_base and torch.is_grad_enabled()):
            base_logits = self.base(board)["action_map"]
        base_features = nn.functional.group_norm(base_logits, 1)

        fb = clean_board.reshape(b * HORIZON, 28, 19, 19)
        frame_spatial = self.future_board_encoder_frame(fb).reshape(b, HORIZON, 8, 19, 19)
        frame_spatial = torch.where(valid_map, frame_spatial, torch.zeros_like(frame_spatial))
        if self.future_variant == "linear":
            spatial_input = frame_spatial.reshape(b, HORIZON * 8, 19, 19)
        else:
            x = frame_spatial.permute(0, 2, 1, 3, 4).contiguous()
            x = self.future_temporal[0](x)
            temporal_valid = valid_bool.reshape(b, 8, 2).any(dim=2)
            x = self.future_temporal[1](x)
            x = x * temporal_valid[:, None, :, None, None].to(dtype=x.dtype)
            x = self.future_temporal[2](x)
            temporal_valid = temporal_valid.reshape(b, 4, 2).any(dim=2)
            x = self.future_temporal[3](x)
            x = x * temporal_valid[:, None, :, None, None].to(dtype=x.dtype)
            spatial_input = x.transpose(1, 2).reshape(b, 4 * 8, 19, 19)
        spatial = self.future_spatial_norm(self.future_board_encoder(spatial_input))

        fs = self.future_stats_frame_encoder(clean_stats.reshape(b * HORIZON, 42))
        fs = fs.reshape(b, HORIZON, 8)
        fs = torch.where(valid_bool[:, :, None], fs, torch.zeros_like(fs)).reshape(b, HORIZON * 8)
        stats = self.future_stats_encoder(torch.cat((fs, valid_bool.to(dtype=dtype)), dim=1))
        stats = stats[:, :, None, None].expand(-1, -1, 19, 19)
        residual = self.fusion(torch.cat((base_features, spatial, stats), dim=1))
        return {"action_map": base_logits + residual}


def make_position_net(future: bool, variant: str = "linear") -> nn.Module:
    """Construct the current frozen-future or legacy board-only scorer."""
    return FuturePositionNet(variant=variant) if future else make_small_posnet(dropout=0.0)


def load_position_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Load either supported independent-position checkpoint, returning eval net."""
    blob: Any = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(blob, dict):
        raise ValueError("position checkpoint must be a dictionary")
    fmt = blob.get("format")
    if fmt == OLD_FORMAT:
        net = make_position_net(future=False)
    elif fmt == FUTURE_FORMAT:
        config = blob.get("config") or {}
        variant = config.get("future_variant", "linear")
        net = FuturePositionNet(variant, train_base=config.get("train_base", False))
    else:
        raise ValueError(f"unsupported position checkpoint format: {fmt!r}")
    state = blob.get("model_state")
    if not isinstance(state, dict):
        raise ValueError("position checkpoint has no model_state dictionary")
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()


def future_inputs(state: Any, player: int) -> dict[str, np.ndarray]:
    """Encode 16 quiet future frames using the PPO collector's observation features."""
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.quiet_future_obs import encode_quiet_future_fp16

    return encode_quiet_future_fp16(state, int(player), default_feat())
