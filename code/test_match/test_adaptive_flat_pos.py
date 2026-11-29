"""Focused invariants for the PPO adaptive flat position selector."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent.adaptive_flat_pos import _seed, select
from my_ai.az_intent.game_state_facade import GameStateFacade
from my_ai.az_intent.ppo_v3_pos import (_random_candidate_ops, _op_to_pos,
                                        rule_position, set_pos_source_override,
                                        set_random_game_seed)


def main():
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "2"
    state = GameStateFacade.initial(seed=20261129, cold_handle_rule_illegal=True)
    for player in (0, 1):
        cands = [op for op in _random_candidate_ops(state, player, 0)
                 if state.can_apply_operation(player, op)]
        assert len(cands) > 1

        def fake_sim(op, sample):
            return (int(op.arg0), int(op.arg1), int(sample))

        def fake_eval(leaves, _player):
            return np.array([0.1 * x - 0.01 * y + 0.001 * k
                             for x, y, k in leaves], dtype=np.float64)

        a, detail = select(state, player, 0, game_seed=11,
                           candidates=cands, simulate=fake_sim,
                           evaluate=fake_eval, return_detail=True)
        b, repeat = select(state, player, 0, game_seed=11,
                           candidates=cands, simulate=fake_sim,
                           evaluate=fake_eval, return_detail=True)
        assert _op_to_pos(a) == _op_to_pos(b)
        assert detail["q"] == repeat["q"]
        assert detail["random"] == 2 * len(cands)
        assert detail["random_visits"] == [2] * len(cands)
        assert sum(detail["random_visits"]) == detail["random"]
        assert detail["selected"] == int(np.argmax(detail["q"]))
        assert _seed(1, 2, player, 0, cands[0], 3) == _seed(1, 2, player, 0, cands[0], 3)
        print(f"p{player} synthetic m={len(cands)} selected={_op_to_pos(a)}")

        # The extra budget must be allocated one sample at a time after the
        # guaranteed visits, with the required total and a stable choice.
        os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "4"
        dyn, dyn_detail = select(state, player, 0, game_seed=11,
                                 candidates=cands, simulate=fake_sim,
                                 evaluate=fake_eval, return_detail=True)
        assert dyn_detail["random"] == 4 * len(cands)
        assert min(dyn_detail["random_visits"]) >= 2
        assert sum(dyn_detail["random_visits"]) == dyn_detail["random"]
        assert dyn_detail["selected"] == int(np.argmax(dyn_detail["q"]))
        print(f"p{player} dynamic m={len(cands)} selected={_op_to_pos(dyn)} "
              f"visits={min(dyn_detail['random_visits'])}..{max(dyn_detail['random_visits'])}")
        try:
            os.environ["AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH"] = "1"
            one_op, one = select(state, player, 0, game_seed=11,
                                 candidates=cands, simulate=fake_sim,
                                 evaluate=fake_eval, return_detail=True)
            assert _op_to_pos(one_op) == _op_to_pos(dyn)
            assert one["q"] == dyn_detail["q"]
            assert one["random_visits"] == dyn_detail["random_visits"]
            for batch_size in (4, 8):
                seen = {}

                def seen_sim(op, sample):
                    key = (int(op.arg0), int(op.arg1))
                    seen.setdefault(key, []).append(sample)
                    return fake_sim(op, sample)

                os.environ["AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH"] = str(batch_size)
                batch_op, batched = select(state, player, 0, game_seed=11,
                                           candidates=cands, simulate=seen_sim,
                                           evaluate=fake_eval, return_detail=True)
                replay_op, replay = select(state, player, 0, game_seed=11,
                                           candidates=cands, simulate=fake_sim,
                                           evaluate=fake_eval, return_detail=True)
                assert _op_to_pos(batch_op) == _op_to_pos(replay_op)
                assert batched["q"] == replay["q"]
                assert batched["random_visits"] == replay["random_visits"]
                assert batched["random"] == dyn_detail["random"]
                assert batched["eval_leaves"] == dyn_detail["eval_leaves"]
                assert batched["eval_calls"] < dyn_detail["eval_calls"]
                for samples in seen.values():
                    assert samples == list(range(len(samples)))
                print(f"p{player} eval_batch={batch_size} calls="
                      f"{dyn_detail['eval_calls']}->{batched['eval_calls']}")
        finally:
            os.environ.pop("AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH", None)
        _, uniform = select(state, player, 0, game_seed=11, candidates=cands,
                            simulate=fake_sim, evaluate=fake_eval,
                            uniform_flat=True, return_detail=True)
        assert uniform["random_visits"] == [64] * len(cands)
        assert uniform["random"] == 64 * len(cands)
        _, equal_budget = select(state, player, 0, game_seed=11, candidates=cands,
                                 simulate=fake_sim, evaluate=fake_eval,
                                 uniform_budget=True, return_detail=True)
        assert equal_budget["random_visits"] == [4] * len(cands)
        assert equal_budget["random"] == dyn_detail["random"]
        os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "2"

    # Exercise the real C++ simulator and M48 value model on both seats.
    for player in (0, 1):
        cands = [op for op in _random_candidate_ops(state, player, 0)
                 if state.can_apply_operation(player, op)]
        op, detail = select(state, player, 0, game_seed=11,
                            candidates=cands, return_detail=True)
        assert state.can_apply_operation(player, op)
        assert detail["random"] == 2 * len(cands)
        assert detail["sim_rounds"] > 0
        op2, replay = select(state, player, 0, game_seed=11,
                             candidates=cands, return_detail=True)
        assert _op_to_pos(op) == _op_to_pos(op2) and detail["q"] == replay["q"]
        # A P1 move completes the current round before the 16 quiet rounds.
        _, rounds_probe = select(state, player, 0, game_seed=11, candidates=cands,
                                 evaluate=lambda leaves, _p: [s.round_index for s in leaves],
                                 return_detail=True)
        assert rounds_probe["quiet"] == [state.round_index + 16 + player] * len(cands)
        try:
            for mode, cap, depth in (("full", 4096, 16), ("quiet", 4096, 16),
                                     ("full", 4096, 8), ("full", 1, 16)):
                os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX"] = "1"
                os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE"] = mode
                os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES"] = str(cap)
                os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX_DEPTH"] = str(depth)
                cached, cached_detail = select(state, player, 0, game_seed=11,
                                               candidates=cands, return_detail=True)
                assert _op_to_pos(cached) == _op_to_pos(op)
                assert np.allclose(cached_detail["q"], detail["q"], atol=1e-7, rtol=0)
                assert cached_detail["random_visits"] == detail["random_visits"]
                assert cached_detail["logical_rounds"] == detail["sim_rounds"]
                assert cached_detail["sim_rounds"] <= detail["sim_rounds"]
                assert cached_detail["prefix_nodes"] <= cap
                print(f"p{player} prefix mode={mode} cap={cap} depth={depth} advances="
                      f"{detail['sim_rounds']}->{cached_detail['sim_rounds']} "
                      f"hits={cached_detail['prefix_hits']}")
        finally:
            os.environ.pop("AZAI_PPO_V3_ADAPTIVE_PREFIX", None)
            os.environ.pop("AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE", None)
            os.environ.pop("AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES", None)
            os.environ.pop("AZAI_PPO_V3_ADAPTIVE_PREFIX_DEPTH", None)
        try:
            os.environ["AZAI_FLAT_PROB_MODE"] = "const"
            os.environ["AZAI_FLAT_ACT_PROB"] = "1.0"
            os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES"] = "10000"
            for schedule in ("1,4,8", "2,5"):
                os.environ["AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS"] = schedule
                for both in ("0", "1"):
                    os.environ["AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH"] = both
                    os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX"] = "0"
                    plain_op, plain = select(state, player, 0, game_seed=11,
                                             candidates=cands, return_detail=True)
                    os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX"] = "1"
                    tree_op, tree = select(state, player, 0, game_seed=11,
                                           candidates=cands, return_detail=True)
                    assert _op_to_pos(plain_op) == _op_to_pos(tree_op)
                    assert np.allclose(plain["q"], tree["q"], atol=1e-7, rtol=0)
                    assert plain["random_visits"] == tree["random_visits"]
                    assert plain["sim_rounds"] == tree["logical_rounds"]
                    assert tree["sim_rounds"] <= plain["sim_rounds"]
                    assert tree["sparse_rounds"] == [int(x) for x in schedule.split(",")]
                    assert tree["sparse_both"] == (both == "1")
                    if both == "1":
                        assert all(n > 0 for n in tree["sparse_ops"])
                    print(f"p{player} sparse rounds={schedule} both={both} advances="
                          f"{plain['sim_rounds']}->{tree['sim_rounds']} "
                          f"ops={tree['sparse_ops']}")
        finally:
            for name in ("AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS",
                         "AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH",
                         "AZAI_FLAT_PROB_MODE", "AZAI_FLAT_ACT_PROB",
                         "AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES",
                         "AZAI_PPO_V3_ADAPTIVE_PREFIX"):
                os.environ.pop(name, None)
        print(f"p{player} real m={len(cands)} selected={_op_to_pos(op)} "
              f"rounds={detail['sim_rounds']} wall={detail['wall_s']:.3f}s")

    set_random_game_seed(11)
    set_pos_source_override("adaptive_flat")
    try:
        pos = rule_position(state, 0, 0)
        assert pos in {_op_to_pos(op) for op in _random_candidate_ops(state, 0, 0)}
        assert pos == rule_position(state, 0, 0)
    finally:
        set_pos_source_override(None)
        set_random_game_seed(None)


if __name__ == "__main__":
    main()
