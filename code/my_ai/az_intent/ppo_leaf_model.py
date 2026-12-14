"""Shared PPO root/leaf correction and a class-then-position policy."""
from __future__ import annotations

import math

import torch
from torch import nn

from .ppo_hybrid_actor import N_ACTION_CLASSES, _hex_cells


class LeafScorer(nn.Module):
    """Return a bounded HP correction per candidate; the caller adds frozen b."""

    def __init__(self, root_only: bool = False):
        super().__init__()
        self.root_only = root_only
        x, y, _ = _hex_cells(torch.device("cpu"))
        self.register_buffer("cells", 19 * x + y, persistent=False)
        self.board = nn.Sequential(
            nn.Conv2d(28, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
        )
        self.stats = nn.Sequential(nn.Linear(42, 24), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(176, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def _encode(self, board: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        dtype = self.board[0].weight.dtype
        grid = self.board(board.to(dtype=dtype)).flatten(2)
        pooled = grid.index_select(2, self.cells).mean(dim=2)
        return torch.cat((pooled, self.stats(stats.to(dtype=dtype))), dim=1)

    def forward(self, root_board: torch.Tensor, root_stats: torch.Tensor,
                leaf_board: torch.Tensor, leaf_stats: torch.Tensor,
                aux: torch.Tensor, root_index: torch.Tensor, terminal: torch.Tensor) -> torch.Tensor:
        """Encode B distinct roots once and score their N flat candidate rows.

        Aux order: 24 class flags, x, y, has_xy, seat, depth/16, terminal,
        relative base score/10, clipped class log probability/10.
        """
        n = root_index.numel()
        if (aux.shape != (n, 32) or root_index.shape != (n,) or terminal.shape != (n,)
                or terminal.dtype != torch.bool):
            raise ValueError("expected aux[N,32], root_index[N] and boolean terminal[N]")
        if self.root_only:
            roots = self._encode(root_board, root_stats).index_select(0, root_index)
            leaves = roots
            # The ablation retains action metadata but cannot see depth, terminal or b.
            aux = torch.cat((aux[:, :28], aux.new_zeros(n, 3), aux[:, 31:]), dim=1)
        else:
            b = len(root_board)
            encoded = self._encode(torch.cat((root_board, leaf_board), dim=0),
                                   torch.cat((root_stats, leaf_stats), dim=0))
            roots = encoded[:b].index_select(0, root_index)
            leaves = encoded[b:]
        features = torch.cat((roots, leaves, leaves - roots, aux.to(dtype=roots.dtype)), dim=1)
        correction = 3.0 * self.head(features).squeeze(-1).float().tanh()
        return correction.masked_fill(terminal, 0.0)


def joint_logp(scores: torch.Tensor, cls: torch.Tensor, root_index: torch.Tensor,
               n_roots: int, tau_class: float = 1., tau_pos: float = .5
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return candidate joint/class/position logp and per-root class/conditional H.

    Inputs are flat, in any order. Each candidate has a finite score, a real
    class ID in 0..23 and a root in 0..n_roots-1. Empty roots have zero entropy.
    No Python loop over classes, roots or candidates, or host read of CUDA data.
    """
    if not (math.isfinite(tau_class) and math.isfinite(tau_pos) and tau_class > 0 and tau_pos > 0):
        raise ValueError("temperatures must be positive and finite")
    if (scores.ndim != 1 or scores.shape != cls.shape or scores.shape != root_index.shape
            or cls.dtype != torch.long or root_index.dtype != torch.long or n_roots < 0):
        raise ValueError("expected flat scores, int64 classes and int64 root indices")
    if scores.dtype != torch.float64:
        scores = scores.float()
    groups = root_index * N_ACTION_CLASSES + cls
    # Keep invalid class IDs from aliasing a valid class on a neighboring root.
    groups = groups.masked_fill((cls < 0) | (cls >= N_ACTION_CLASSES), -1)
    maxima = scores.new_full((n_roots * N_ACTION_CLASSES,), -torch.inf)
    # Unlike indexed max, scatter amax splits the class gradient over exact ties.
    maxima.scatter_reduce_(0, groups, scores, reduce="amax")
    table = maxima.view(n_roots, N_ACTION_CLASSES)
    absent = table.isneginf()
    # Never evaluate log_softmax on an all -inf row or multiply zero by -inf.
    logits = table.masked_fill(absent.all(dim=1, keepdim=True), 0.) / tau_class
    class_table = logits.log_softmax(dim=1).masked_fill(absent, 0.)
    class_entropy = -(class_table.exp() * class_table).sum(dim=1)
    class_logp = class_table.flatten().index_select(0, groups)

    # Class-local centering is only a numerical shift in the position softmax.
    shifted = (scores - maxima.detach().index_select(0, groups)) / tau_pos
    sums = torch.zeros_like(maxima).scatter_add_(0, groups, shifted.exp())
    pos_logp = shifted - sums.index_select(0, groups).log()
    logp = class_logp + pos_logp
    conditional_entropy = scores.new_zeros(n_roots).scatter_add_(
        0, root_index, -logp.exp() * pos_logp)
    return logp, class_logp, pos_logp, class_entropy, conditional_entropy
