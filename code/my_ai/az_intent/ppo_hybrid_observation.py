"""Pack the public decision state for the hybrid actor."""
from __future__ import annotations

import numpy as np

from SDK.utils.constants import ANT_AGE_LIMIT

ENTITY_SHAPE = (384, 11)
TOWER_TYPES = (0, 1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43)
TOWER_TYPE_INDEX = {tower_type: index for index, tower_type in enumerate(TOWER_TYPES)}


def encode_entities(state, player: int) -> np.ndarray:
    """Return float32 rows in the SDK board coordinate system (zero type means padding)."""
    towers, ants = state.towers, state.ants
    count = len(towers) + len(ants)
    if count > ENTITY_SHAPE[0]:
        raise ValueError(f"hybrid entity capacity {ENTITY_SHAPE[0]} exceeded: {count}")

    packed = np.zeros(ENTITY_SHAPE, dtype=np.float32)
    for index, tower in enumerate(towers):
        packed[index, :7] = (
            1, tower.x, tower.y, tower.player == player,
            tower.hp / max(tower.max_hp, 1), tower.display_cooldown() / 6.0,
            TOWER_TYPE_INDEX[int(tower.tower_type)],
        )
    for index, ant in enumerate(ants, start=len(towers)):
        packed[index] = (
            2, ant.x, ant.y, ant.player == player, ant.hp / max(ant.max_hp, 1),
            0, 0, int(ant.kind), int(ant.behavior), ant.level / 2.0,
            ant.age / ANT_AGE_LIMIT,
        )
    return packed
