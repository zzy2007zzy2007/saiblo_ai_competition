"""Reconstruct selected decision states from a --trace-ops SDK match log.

The state before P0's logged action and the state after that action (before
P1's logged action) are both available. This keeps P1 decision timing exact.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from SDK.backend.model import Operation
from SDK.utils.constants import OperationType
from my_ai.az_intent.game_state_facade import GameStateFacade

ACTION_RE = re.compile(r"^\s*\[round (\d+)\] p([01])\([^)]*\) 原文=.*? -> \[(.*)\]$")
OP_RE = re.compile(r"Operation\(op_type=<OperationType\.\w+: (\d+)>, arg0=(-?\d+), arg1=(-?\d+)\)")


def replay_decisions(log_path: Path, seed: int, rounds: set[int]):
    """Yield ``(round, side, GameStateFacade)`` for requested decision points."""
    by_round: dict[int, dict[int, list[Operation]]] = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = ACTION_RE.match(line)
        if match is None:
            continue
        round_index, side, ops_repr = int(match[1]), int(match[2]), match[3]
        ops = [Operation(OperationType(int(kind)), int(arg0), int(arg1))
               for kind, arg0, arg1 in OP_RE.findall(ops_repr)]
        if ops_repr and not ops:
            raise ValueError(f"Unparsed operations in round {round_index} p{side}: {ops_repr}")
        by_round.setdefault(round_index, {})[side] = ops

    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    for round_index in range(max(rounds, default=-1) + 1):
        actions = by_round.get(round_index)
        if actions is None or set(actions) != {0, 1}:
            raise ValueError(f"Missing P0/P1 actions for round {round_index}: {actions}")
        if int(state.round_index) != round_index:
            raise ValueError(f"Replay round mismatch: {state.round_index} != {round_index}")
        for side in (0, 1):
            if round_index in rounds:
                yield round_index, side, state.clone()
            state.apply_operation_list(side, actions[side])
        state.advance_round()
