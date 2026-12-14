"""Real-RNG, no-action future observations for the PPO class actor."""

import numpy as np


HORIZON = 16


def encode_quiet_future(state, player: int, feat) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return board, stats and valid mask for offsets 1 through 16.

    The caller supplies the current decision state, including P0's actions
    when encoding P1. The first terminal observation is valid. Later slots
    and all slots for an already terminal root are zero.
    """
    board = np.zeros((HORIZON, 28, 19, 19), dtype=np.float32)
    stats = np.zeros((HORIZON, 42), dtype=np.float32)
    valid = np.zeros(HORIZON, dtype=np.bool_)
    action_mask = np.zeros(96, dtype=np.int8)
    future = state.clone()
    for index in range(HORIZON):
        if future.terminal:
            break
        future.advance_round()
        obs = feat.encode_observation(future, player, action_mask)
        board[index] = obs["board"]
        stats[index] = obs["stats"]
        valid[index] = True
    return board, stats, valid


def encode_quiet_future_fp16(state, player: int, feat) -> dict[str, np.ndarray]:
    """Use the same rounded future values for collection, PPO updates and play."""
    board, stats, valid = encode_quiet_future(state, player, feat)
    return {"future_board": board.astype(np.float16),
            "future_stats": stats.astype(np.float16),
            "future_valid": valid}
