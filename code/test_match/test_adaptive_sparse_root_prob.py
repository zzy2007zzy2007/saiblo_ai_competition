"""Check the optional first-rollout-round probability on both root seats."""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent.adaptive_flat_pos import select  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from my_ai.az_intent import ppo_v3_pos  # noqa: E402


def main() -> None:
    os.environ.update({
        "AZAI_PPO_V3_ADAPTIVE_B_PER_CAND": "2",
        "AZAI_PPO_V3_ADAPTIVE_B_CAP": "1024",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS": "1,4,8",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH": "1",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_ROOT_OPP_PROB": "1",
        "AZAI_FLAT_PROB_MODE": "const",
        "AZAI_FLAT_ACT_PROB": "0.5",
    })
    state = GameStateFacade.initial(seed=20261201, cold_handle_rule_illegal=True)
    original = ppo_v3_pos._flatroll_opp_action
    calls: list[tuple[int, float]] = []

    def record(_state, side, _rng, p, _cells):
        calls.append((int(side), float(p)))
        return None

    ppo_v3_pos._flatroll_opp_action = record
    try:
        for player in (0, 1):
            candidates = [op for op in ppo_v3_pos._random_candidate_ops(state, player, 0)
                          if state.can_apply_operation(player, op)][:2]
            assert len(candidates) == 2
            calls.clear()
            _, detail = select(state, player, 0, game_seed=20261201,
                               candidates=candidates,
                               evaluate=lambda leaves, _player: [0.0] * len(leaves),
                               return_detail=True)
            assert detail["sparse_root_opp_prob"] == 1.0
            assert detail["random"] == 4
            seen = Counter(calls)
            if player == 0:
                assert seen == {(1, 1.0): 4, (1, 0.5): 8, (0, 0.5): 8}, seen
            else:
                assert seen == {(0, 0.5): 12, (1, 0.5): 12}, seen
            print(f"p{player} gates={dict(seen)} expected_attempts=3")
    finally:
        ppo_v3_pos._flatroll_opp_action = original


if __name__ == "__main__":
    main()
