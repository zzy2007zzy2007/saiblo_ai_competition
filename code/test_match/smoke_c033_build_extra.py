#!/usr/bin/env python3
"""One exact locked-state smoke for C033 default-off, learned, and S1HP-next menus."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code/test_match", ROOT / "code/cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["AZAI_PPO_V3_S1HP_H"] = "32"
os.environ["AZAI_S1HP_H"] = "32"
os.environ["AZAI_S1HP_TIEBREAK"] = "x"
os.environ["AZAI_POSPIN_PPO_HOLD"] = "1"
os.environ["AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD"] = "0"
os.environ.pop("AZAI_POSPIN_PPO_POSNET_CKPT", None)
os.environ.pop("AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT", None)

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from SDK.backend.model import Operation
from SDK.utils.constants import OperationType
from my_ai.az_intent.game_state_facade import GameStateFacade
from my_ai.az_intent import ppo_v3_pos as P
from collect_expert_proposal_menu_coverage import (
    _load_rows, _state_fingerprint, _canon_stats, _menus_by_family,
    FAMILY_TO_MASK,
)
from collect_expert_single_actions import _decision_context, _legal_masks


def _menu_for(mode: str):
    os.environ["AZAI_POSPIN_PPO_BUILD_EXTRA_MODE"] = mode
    if mode == "learned":
        os.environ["AZAI_POSPIN_PPO_BUILD_EXTRA_CKPT"] = (
            "training_history/expert_proposal_training_fix_20261210/best_validation_provisional.pt")
        os.environ["AZAI_POSPIN_PPO_BUILD_EXTRA_SHA256"] = (
            "aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e")
    else:
        os.environ.pop("AZAI_POSPIN_PPO_BUILD_EXTRA_CKPT", None)
        os.environ.pop("AZAI_POSPIN_PPO_BUILD_EXTRA_SHA256", None)
    from pos_menu_ppo import make_ppo_menu_fn
    return make_ppo_menu_fn()


def _bundles(menu, state):
    result = menu(state, 0, 1)
    return result


def _assert_bundle_order(bundles, expected_positions, expected_extra=None):
    expected = [tuple(map(int, p)) for p in expected_positions]
    actual = [tuple(map(int, bundle[0])) for bundle in bundles if bundle]
    hold_indices = [i for i, bundle in enumerate(bundles) if not bundle]
    assert hold_indices == [len(expected)], (hold_indices, len(expected))
    assert actual[:len(expected)] == expected, (actual, expected)
    if expected_extra is None:
        assert len(actual) == len(expected), actual
    else:
        assert len(actual) == len(expected) + 1, actual
        assert actual[-1] == tuple(map(int, expected_extra)), (actual[-1], expected_extra)
    assert len(bundles) == len(expected) + 1 + (expected_extra is not None)
    return actual


def _check_menus(state, row, audit, masks, state_fp):
    import az_bridge_ai_m52_criticleaf  # noqa: F401; installs the exact frozen C002 base env
    assert os.environ.get("AZAI_POSPIN_PPO_TOPK") == "1"
    assert os.environ.get("AZAI_POSPIN_PPO_KPOS") == "8"
    assert os.environ.get("AZAI_POSPIN_PPO_BUILD_SCORE") == "s1hp"
    assert os.environ.get("AZAI_FLAT_ROLLOUTS", "64") == "64"
    assert os.environ.get("AZAI_FLAT_HORIZON", "16") == "16"
    assert os.environ.get("AZAI_LEAF_CRITIC_GAMMA", "0.99") == "0.99"
    assert os.environ.get("AZAI_LEAF_CRITIC_CKPT") == "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"

    base_menu = _menu_for("off")
    base_bundles = _bundles(base_menu, state)
    _by_family, raw = _menus_by_family(base_bundles, state, 0, P)
    assert base_menu.n_build_extra_model_forwards == 0
    assert "my_ai.az_intent.train_expert_proposals" not in sys.modules
    assert int(sorted(base_menu.class_probs(state, 0).items(), key=lambda kv: -kv[1])[0][0]) == 0
    expected_positions = [tuple(rec["op"]) for rec in audit["family_menu"]]
    assert len(expected_positions) == 8 and len(base_bundles) == 9
    assert [tuple(rec["op"]) for rec in raw["BUILD"]] == expected_positions
    _assert_bundle_order(base_bundles, expected_positions)

    learned_menu = _menu_for("learned")
    learned_bundles = _bundles(learned_menu, state)
    learned = audit["learned_extra"]
    learned_op = tuple(learned["op"])
    assert masks[FAMILY_TO_MASK["BUILD"], learned_op[1], learned_op[2]]
    learned_actual = _assert_bundle_order(learned_bundles, expected_positions, learned_op)
    learned_menu._cache.clear()
    learned_repeat = _bundles(learned_menu, state)
    assert [tuple(b[0]) for b in learned_repeat if b] == learned_actual
    assert learned_menu.n_build_extra_model_forwards == 2
    assert learned_menu.n_build_extra_appended == 2
    assert len(learned_menu.build_extra_path_times_ms) == 2

    s1hp_menu = _menu_for("s1hp_next")
    s1hp_bundles = _bundles(s1hp_menu, state)
    s1hp = audit["incumbent_next_outside"]
    assert s1hp is not None
    s1hp_op = tuple(s1hp["op"])
    assert masks[FAMILY_TO_MASK["BUILD"], s1hp_op[1], s1hp_op[2]]
    s1hp_actual = _assert_bundle_order(s1hp_bundles, expected_positions, s1hp_op)
    s1hp_menu._cache.clear()
    s1hp_repeat = _bundles(s1hp_menu, state)
    assert [tuple(b[0]) for b in s1hp_repeat if b] == s1hp_actual
    assert s1hp_menu.n_build_extra_model_forwards == 0
    assert s1hp_menu.n_build_extra_appended == 2
    assert len(s1hp_menu.build_extra_path_times_ms) == 2
    assert _state_fingerprint(state) == state_fp, "menu construction mutated the native replay state"

    sha = hashlib.sha256((ROOT / "training_history/expert_proposal_training_fix_20261210"
                          / "best_validation_provisional.pt").read_bytes()).hexdigest()
    return {
        "seed": row["seed"], "game_id": row["game_id"], "round": row["round"], "player": row["player"],
        "state_fingerprint": str(_state_fingerprint(state)), "checkpoint_sha256": sha,
        "base_menu_size": len(base_bundles), "base_position_ops": [list(p) for p in expected_positions],
        "hold_index": 8, "learned_extra_op": list(learned_op), "s1hp_next_op": list(s1hp_op),
        "learned_candidate_count": len(learned_bundles), "s1hp_candidate_count": len(s1hp_bundles),
        "exact_mask_legal": True, "candidate_order_preserved": True,
        "model_forwards_per_uncached_build": 1,
        "learned_extra_path_ms_two_builds": learned_menu.build_extra_path_times_ms,
        "s1hp_next_path_ms_two_builds": s1hp_menu.build_extra_path_times_ms,
        "c002": {"top1": 1, "kpos": 8, "s1hp_h": 32, "rollouts": 64, "horizon": 16, "gamma": 0.99,
                 "critic_checkpoint": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"},
        "summary_learned": learned_menu.summary(), "summary_s1hp_next": s1hp_menu.summary(),
    }


def main() -> int:
    import c032_lightning_timing as c032
    from SDK.utils.features import FeatureExtractor

    _manifest, _census, picked = _load_rows()
    row = next(r for r in picked if r["seed"] == 8 and r["game_id"] == "8r.log"
               and r["round"] == 404 and r["player"] == 0 and r["family"] == "BUILD")
    audit_path = ROOT / "training_history/expert_proposal_menu_coverage_corrected_20261210/rows.jsonl"
    audit_rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    audit = next(r for r in audit_rows if r["sample_key"] == row["sample_key"])
    game = next(g for g in c032._games()
                if g["source_group"] == row["source_group"] and g["game"] == row["game_id"])
    import az_bridge_ai_m52_c033_buildlearn  # noqa: F401; pins C033's G99 C002 critic before base import
    state = GameStateFacade.initial(seed=int(game["seed"]), cold_handle_rule_illegal=False)
    feat = FeatureExtractor(max_actions=96)
    captured = None
    result = None
    for rnd in range(int(game["rounds"])):
        for player in (0, 1):
            triples = game["actions"][(rnd, player)]
            if rnd == row["round"] and player == row["player"]:
                assert len(triples) == 1 and tuple(map(int, triples[0])) == tuple(row["chosen_op"])
                fp = _state_fingerprint(state)
                obs = feat.encode_observation(
                    state, player, np.zeros(96, dtype=np.int8), context=_decision_context(player))
                assert np.array_equal(np.asarray(obs["board"], dtype=np.float16), row["board"])
                assert np.array_equal(np.asarray(obs["stats"], dtype=np.float16), row["stats"])
                masks, _ = _legal_masks(state, player)
                assert np.array_equal(masks, row["legal_mask"])
                captured = (state, fp, masks.copy())
                result = _check_menus(state, row, audit, masks, fp)
            ops = [Operation(OperationType(int(t)), int(a), int(b)) for t, a, b in triples]
            state.apply_operation_list(player, ops)
        state.advance_round()
    assert state.terminal
    assert [int(state._g.base_hp(p)) for p in (0, 1)] == [int(x) for x in game["base_hp"]]
    assert int(state._g.winner()) == int(str(game["winner_side"])[1:])
    assert result is not None and captured is not None
    result["terminal_replay_equal"] = True
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
