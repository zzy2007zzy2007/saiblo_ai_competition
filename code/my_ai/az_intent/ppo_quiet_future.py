"""Residual action logits from 16 ordered, no-action future observations."""
from __future__ import annotations

import torch
from torch import nn


class QuietFutureBranch(nn.Module):
    """Add the returned delta to the small actor's logits before legal masking."""

    def __init__(self):
        super().__init__()
        self.frame_board = nn.Conv2d(28, 8, 1)
        self.board_fusion = nn.Sequential(
            nn.Conv2d(16 * 8, 16, 1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
        )
        self.frame_stats = nn.Linear(42, 8)
        self.stats_fusion = nn.Linear(16 * 8 + 16, 16)
        self.head = nn.Sequential(nn.Linear(74 + 16 + 16, 32), nn.ReLU(), nn.Linear(32, 24))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, current: torch.Tensor, future_board: torch.Tensor,
                future_stats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Inputs are (B,74), (B,16,28,19,19), (B,16,42), (B,16) in time order.

        The first terminal frame is valid. Subsequent frames are padding.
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
        spatial = self.board_fusion(cells.flatten(1, 2)).mean(dim=(2, 3))

        stats_mask = invalid.unsqueeze(-1)
        stats = future_stats.masked_fill(stats_mask, 0).to(dtype)
        frames = self.frame_stats(stats).relu().masked_fill(stats_mask, 0)
        temporal = self.stats_fusion(torch.cat((frames.flatten(1), valid.bool().to(dtype)), dim=1))
        return self.head(torch.cat((current.to(dtype), spatial, temporal), dim=1))
