"""Residual action logits from 16 ordered, no-action future observations."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _SpatialResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x + self.layers(x)).relu()


class QuietFutureBranch(nn.Module):
    """Add the returned delta to the small actor's logits before legal masking."""

    def __init__(self, variant: str = "plain"):
        super().__init__()
        if variant not in ("plain", "balanced", "stconv"):
            raise ValueError(f"unknown quiet future variant: {variant!r}")
        self.variant = variant
        self.frame_board = nn.Conv2d(28, 12 if variant == "stconv" else 8, 1)
        if variant == "stconv":
            self.frame_spatial = nn.Conv2d(12, 12, 3, padding=1)
            self.time_convs = nn.ModuleList(nn.Conv2d(24, 12, 1) for _ in range(2))
            self.current_projection = nn.Conv2d(28, 16, 1)
            self.board_fusion = nn.Sequential(
                nn.Conv2d(16 + 4 * 12, 32, 1), nn.ReLU(),
                _SpatialResidual(), _SpatialResidual(),
            )
            spatial_width = 2 * 32
        else:
            self.board_fusion = nn.Sequential(
                nn.Conv2d(16 * 8, 16, 1), nn.ReLU(),
                nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            )
            spatial_width = 32 if variant == "balanced" else 16
        self.frame_stats = nn.Linear(42, 8)
        self.stats_fusion = nn.Linear(16 * 8 + 16, 16)
        head_width = 74 + spatial_width + 16
        self.head = nn.Sequential(nn.Linear(head_width, 32), nn.ReLU(), nn.Linear(32, 24))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, current: torch.Tensor, future_board: torch.Tensor,
                future_stats: torch.Tensor, valid: torch.Tensor,
                current_board: torch.Tensor | None = None) -> torch.Tensor:
        """Inputs are (B,74), (B,16,28,19,19), (B,16,42), (B,16) in time order.

        The first terminal frame is valid. Subsequent frames are padding.
        Only stconv requires current_board (B,28,19,19).
        """
        batch = current.size(0)
        if (current.shape != (batch, 74) or future_board.shape != (batch, 16, 28, 19, 19)
                or future_stats.shape != (batch, 16, 42) or valid.shape != (batch, 16)):
            raise ValueError("expected current (B,74), board (B,16,28,19,19), stats (B,16,42), valid (B,16)")

        dtype = self.frame_board.weight.dtype
        invalid = ~valid.bool()
        # Clear padding before projection (even NaNs) and suppress the learned biases after it.
        board_mask = invalid[:, :, None, None, None]
        board = future_board.masked_fill(board_mask, 0).to(dtype)
        cells = self.frame_board(board.flatten(0, 1)).relu()
        cells = cells.unflatten(0, (batch, 16)).masked_fill(board_mask, 0)
        if self.variant == "stconv":
            if current_board is None or current_board.shape != (batch, 28, 19, 19):
                raise ValueError("stconv requires current_board (B,28,19,19)")
            cells = self.frame_spatial(cells.flatten(0, 1)).relu()
            cells = cells.unflatten(0, (batch, 16)).masked_fill(board_mask, 0)
            # Concatenating adjacent frames implements a stride-2 temporal
            # convolution. A partially valid pair keeps its valid member.
            for conv in self.time_convs:
                pairs = cells.reshape(batch * (cells.size(1) // 2), 24, 19, 19)
                board_mask = board_mask[:, 0::2] & board_mask[:, 1::2]
                cells = conv(pairs).relu().unflatten(0, (batch, board_mask.size(1)))
                cells = cells.masked_fill(board_mask, 0)
            now = self.current_projection(current_board.to(dtype)).relu()
            fused = torch.cat((now, cells.flatten(1, 2)), dim=1)
        else:
            fused = cells.flatten(1, 2)
        spatial_map = self.board_fusion(fused)
        spatial = spatial_map.mean(dim=(2, 3))

        stats_mask = invalid.unsqueeze(-1)
        stats = future_stats.masked_fill(stats_mask, 0).to(dtype)
        frames = self.frame_stats(stats).relu().masked_fill(stats_mask, 0)
        temporal = self.stats_fusion(torch.cat((frames.flatten(1), valid.bool().to(dtype)), dim=1))
        if self.variant in ("balanced", "stconv"):
            groups = (current.to(dtype), spatial, spatial_map.amax(dim=(2, 3)), temporal)
            normalized = [F.layer_norm(x, (x.size(-1),), eps=1e-5) for x in groups]
            return self.head(torch.cat(normalized, dim=1))
        return self.head(torch.cat((current.to(dtype), spatial, temporal), dim=1))
