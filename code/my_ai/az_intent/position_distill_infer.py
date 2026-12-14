"""Inference adapter for board-only `adaptive_position_distill/1` checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class AdaptivePositionDistill:
    """Load a Q-distilled action-map net and score one encoded board lazily on CPU."""

    FORMAT = "adaptive_position_distill/1"

    def __init__(self, checkpoint: str | Path) -> None:
        import torch

        from my_ai.az_intent.train_pos_rng import make_small_posnet

        self.checkpoint = str(Path(checkpoint).resolve())
        blob = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        if blob.get("format") != self.FORMAT:
            raise ValueError(f"unsupported adaptive position checkpoint: {self.checkpoint}")
        if blob.get("target") != "q":
            raise ValueError(f"position checkpoint target must be q: {self.checkpoint}")
        spec = blob.get("spec")
        expected = {"in_ch": 28, "ch": 32, "n_conv": 6, "n_out": 24, "dropout": 0.0}
        if spec != expected:
            raise ValueError(f"unexpected board-only position spec {spec!r}; expected {expected!r}")
        self.model = make_small_posnet(**spec)
        self.model.load_state_dict(blob["model_state"], strict=True)
        self.model.eval().requires_grad_(False)
        self.torch = torch

    def score_board(self, board: np.ndarray, cls: int = 17) -> np.ndarray:
        """Return a finite `(19,19)` logit map for one action class."""
        board = np.asarray(board, dtype=np.float16).astype(np.float32)
        if board.shape != (28, 19, 19):
            raise ValueError(f"board must have shape (28,19,19), got {board.shape}")
        with self.torch.no_grad():
            action_map = self.model(self.torch.from_numpy(board)[None])["action_map"][0]
        if action_map.shape != (24, 19, 19):
            raise RuntimeError(f"unexpected action_map shape {tuple(action_map.shape)}")
        scores = action_map[int(cls)].cpu().numpy().astype(np.float32, copy=False)
        if not np.isfinite(scores).all():
            raise RuntimeError("position checkpoint produced non-finite scores")
        return scores

    def score_state(self, state: Any, player: int, feat: Any, cls: int = 17) -> np.ndarray:
        """Encode state with the same default board features used by distillation."""
        obs = feat.encode_observation(state, int(player), np.zeros(96, dtype=np.float32))
        return self.score_board(np.asarray(obs["board"]), cls=int(cls))
