#!/usr/bin/env python3
"""C002 with an opt-in quiet-H16 autonomous BASIC rebuild supplement."""
from __future__ import annotations

import os
import sys
import time
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST_MATCH = ROOT / "code" / "test_match"
if str(TEST_MATCH) not in sys.path:
    sys.path.insert(0, str(TEST_MATCH))

os.environ["AZAI_LEAF_CRITIC_CKPT"] = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
os.environ["AZAI_LEAF_CRITIC_GAMMA"] = "0.99"
os.environ["AZAI_PPO_V3_S1HP_H"] = "32"
os.environ["AZAI_S1HP_H"] = "32"
os.environ["AZAI_S1HP_TIEBREAK"] = "x"
os.environ["AZAI_POSPIN_PPO_HOLD"] = "1"
os.environ["AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD"] = "0"

import az_bridge_ai_m52_criticleaf as m52  # noqa: E402
import collect_c030_demolish_build_offline as c030  # noqa: E402
from audit_autonomous_rebuild_groups import (  # noqa: E402
    _candidate_groups,
    _choose,
    _quiet_group_scores,
    _select_two_demolitions,
)

SOFT_SECONDS = 7.5
SELECTION_SALT = 53


class DeadlineReached(Exception):
    pass


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.perf_counter() >= deadline:
        raise DeadlineReached


def _single_build_groups(state, player: int, tie_rank: int) -> list[dict]:
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    groups = []
    for x, y in HIGHLAND_CELLS[player]:
        xy = [int(x), int(y)]
        ops = [[int(OperationType.BUILD_TOWER), *xy]]
        if c030.group_check(state, player, ops)["valid"]:
            groups.append({"ops": ops, "build_xy": xy, "demo_selected_rank": tie_rank,
                           "requires_refund": False})
    return groups


def _lightning_reserve(round_index: int, cooldown: int) -> int:
    from SDK.utils.constants import MAX_ROUND, SUPER_WEAPON_STATS, SuperWeaponType

    # The engine accepts actions at indices 0 through MAX_ROUND - 1.
    if round_index + cooldown >= MAX_ROUND:
        return 0
    cost = int(SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].cost)
    return max(0, cost - 3 * (cooldown // 2))


def propose_quiet_rebuild(searcher, state, player: int, stock_ops: list[list[int]],
                          deadline: float | None = None, *, joint_build: bool = False,
                          lightning_reserve: bool = False) -> dict:
    """Use the frozen offline generator and C002 G99 scorer; return one fixed group or a skip."""
    started = time.perf_counter()
    _check_deadline(deadline)
    if stock_ops != [] and not (len(stock_ops) == 1 and int(stock_ops[0][0]) == 13):
        return {"accepted": False, "reason": "stock_not_hold_or_single_downgrade", "elapsed_s": time.perf_counter()-started}
    if (int(searcher.horizon), int(searcher.rollouts_per_candidate)) != (16, 64):
        raise RuntimeError(f"C055 requires C002 N64/H16, got N{searcher.rollouts_per_candidate}/H{searcher.horizon}")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - .99) > 1e-10:
        raise RuntimeError("C055 requires the canonical G99 critic")

    demos, all_demo_scores = _select_two_demolitions(state, int(player), stock_ops)
    _check_deadline(deadline)
    if not demos and not joint_build:
        return {"accepted": False, "reason": "no_basic_tower_candidates", "elapsed_s": time.perf_counter()-started}
    groups = _candidate_groups(state, int(player), demos) if demos else []
    rebuild_count = len(groups)
    if joint_build:
        # _choose breaks ties by demolition rank, then coordinates. Keep C055 first.
        groups.extend(_single_build_groups(state, int(player), len(demos) + 1))
    _check_deadline(deadline)
    if not groups:
        return {"accepted": False, "reason": "no_legal_distinct_cell_group", "elapsed_s": time.perf_counter()-started,
                "selected_demolitions": demos, "candidate_groups_n": 0}

    searcher._critic_root_round = int(state.round_index)
    searcher._critic_hp_now = float(state.bases[int(player)].hp - state.bases[1-int(player)].hp)
    quiet_scores, quiet_elapsed = _quiet_group_scores(searcher, state, int(player), groups)
    _check_deadline(deadline)
    selected_idx = _choose(groups, quiet_scores)
    selected_ops = groups[selected_idx]["ops"]

    check = c030.group_check(state, int(player), selected_ops)
    if not check["valid"]:
        return {"accepted": False, "reason": "final_group_legality_failed", "elapsed_s": time.perf_counter()-started,
                "candidate_groups_n": len(groups), "selected_group": selected_ops, "legality": check}
    child = state.clone()
    _, accepted_n = child._g.apply_operation_list(int(player), selected_ops)
    if int(accepted_n) != len(selected_ops):
        return {"accepted": False, "reason": "native_full_list_rejected", "elapsed_s": time.perf_counter()-started,
                "candidate_groups_n": len(groups), "selected_group": selected_ops, "accepted_n": int(accepted_n)}

    reserve = {}
    if lightning_reserve and selected_idx < rebuild_count:
        from SDK.utils.constants import SuperWeaponType

        cooldown = int(state.weapon_cooldowns[player, SuperWeaponType.LIGHTNING_STORM])
        minimum = _lightning_reserve(int(state.round_index), cooldown)
        coins_after = int(child._g.coin(player))
        reserve = {"lightning_cd": cooldown, "reserve_min": minimum, "coins_after": coins_after}
        if coins_after < minimum:
            return {"accepted": False, "reason": "lightning_reserve", "reserve": reserve,
                    "candidate_groups_n": len(groups), "selected_group": selected_ops,
                    "selected_candidate_id": f"group_{selected_idx:03d}",
                    "elapsed_s": time.perf_counter() - started}

    _check_deadline(deadline)
    group_score, group_score_s, group_nodes = c030.score_action(
        searcher, state, int(player), int(state.round_index), selected_ops, SELECTION_SALT, lightweight_menu=True)
    _check_deadline(deadline)
    stock_score, stock_score_s, stock_nodes = c030.score_action(
        searcher, state, int(player), int(state.round_index), stock_ops, SELECTION_SALT, lightweight_menu=True)
    _check_deadline(deadline)
    delta = float(group_score) - float(stock_score)
    return {"accepted": delta > 0.0, "reason": "accepted" if delta > 0.0 else "score_not_strictly_better",
        "selected_group": selected_ops, "selected_demolitions": demos, "reserve": reserve,
        "single_build_count": len(groups) - rebuild_count,
        "selected_family": "rebuild" if selected_idx < rebuild_count else "build",
        "all_basic_demolition_scores": all_demo_scores, "candidate_groups_n": len(groups),
        "candidate_group_ops": [g["ops"] for g in groups],
        "candidate_ids": [f"group_{i:03d}" for i in range(len(groups))],
        "selected_candidate_index": int(selected_idx), "selected_candidate_id": f"group_{selected_idx:03d}",
        "selected_candidate_key": c030.action_key(selected_ops),
        "candidate_groups_all_native_legal": True, "quiet_selected_score_hp": float(quiet_scores[selected_idx]),
        "quiet_scoring_elapsed_s": quiet_elapsed, "selection_salt": SELECTION_SALT,
        "group_rescore_hp": float(group_score), "stock_rescore_hp": float(stock_score), "delta_vs_stock_hp": delta,
        "group_rescore_elapsed_s": float(group_score_s), "stock_rescore_elapsed_s": float(stock_score_s),
        "group_nodes": int(group_nodes), "stock_nodes": int(stock_nodes),
        "selected_group_requires_refund": bool(groups[selected_idx]["requires_refund"]),
        "elapsed_s": time.perf_counter() - started}


def install_c055(searcher, enabled: bool | None = None) -> None:
    """Wrap one newly built C002 searcher; disabled mode leaves the object untouched."""
    if enabled is None:
        enabled = os.environ.get("AZAI_C055_QUIET_REBUILD", "0").strip() == "1"
    if not enabled:
        return
    if getattr(searcher, "_c055_quiet_rebuild_installed", False):
        return
    joint_build = os.environ.get("AZAI_C056_JOINT_BUILD", "0").strip() == "1"
    lightning_reserve = os.environ.get("AZAI_C057_LIGHTNING_RESERVE", "0").strip() == "1"
    if joint_build and lightning_reserve:
        raise ValueError("C057 requires C055 with AZAI_C056_JOINT_BUILD=0")
    stock_search = searcher.search
    shadow = copy(searcher)
    critic = getattr(searcher, "critic_leaf", None)
    if critic is not None:
        shadow.critic_leaf = copy(critic)

    def search(state, player, *args, **kwargs):
        started = time.perf_counter()
        ordinary = stock_search(state, player, *args, **kwargs)
        rnd = int(state.round_index)
        if rnd <= 160:
            return ordinary
        stock = [[int(v) for v in op] for op in ordinary.chosen_bundle]
        if getattr(searcher, "mc_last_explicit", None) is not None:
            reason = "explicit_mc_action"
        elif (kwargs.get("extra_bundles") is not None or getattr(searcher, "only_extra", False)
              or getattr(searcher, "extra_bundles", None)):
            reason = "external_extra_candidates"
        else:
            reason = None
        if reason is not None:
            print(f"[c055] r={rnd} p={int(player)} reason={reason} stock={stock} "
                  f"total_s={time.perf_counter()-started:.3f}", file=sys.stderr, flush=True)
            return ordinary
        if stock != [] and not (len(stock) == 1 and int(stock[0][0]) == 13):
            print(f"[c055] r={rnd} p={int(player)} reason=stock_not_hold_or_single_downgrade stock={stock} "
                  f"total_s={time.perf_counter()-started:.3f}", file=sys.stderr, flush=True)
            return ordinary

        scores_before = np.asarray(getattr(searcher, "last_scores", []), dtype=np.float64).copy()
        seed_before = int(searcher.rollout_seed)
        decision_before = int(getattr(searcher, "_decision_idx", 0))
        menu_before = tuple(tuple(tuple(int(v) for v in op) for op in bundle) for bundle in ordinary.bundles)
        deadline = started + SOFT_SECONDS
        try:
            proposal = propose_quiet_rebuild(shadow, state, int(player), stock, deadline,
                                             joint_build=joint_build, lightning_reserve=lightning_reserve)
            scores_after = np.asarray(getattr(searcher, "last_scores", []), dtype=np.float64)
            if (not np.array_equal(scores_before, scores_after) or int(searcher.rollout_seed) != seed_before
                    or int(getattr(searcher, "_decision_idx", 0)) != decision_before):
                raise RuntimeError("C055 changed the original C002 score/RNG state")
            menu_after = tuple(tuple(tuple(int(v) for v in op) for op in bundle) for bundle in ordinary.bundles)
            if menu_after != menu_before:
                raise RuntimeError("C055 changed the original C002 menu")
        except DeadlineReached:
            proposal = {"accepted": False, "reason": "deadline", "elapsed_s": time.perf_counter()-started}
        except Exception as exc:  # noqa: BLE001
            proposal = {"accepted": False, "reason": f"error_{type(exc).__name__}",
                        "error": str(exc)[:240], "elapsed_s": time.perf_counter()-started}

        details = {"r": rnd, "p": int(player), "reason": proposal.get("reason"),
                   "stock": stock, "groups": proposal.get("candidate_groups_n"),
                   "group": proposal.get("selected_group"), "q_group": proposal.get("group_rescore_hp"),
                   "q_stock": proposal.get("stock_rescore_hp"), "delta": proposal.get("delta_vs_stock_hp"),
                   "candidate_id": proposal.get("selected_candidate_id"),
                   "screen_s": proposal.get("elapsed_s", time.perf_counter()-started),
                   "total_s": time.perf_counter()-started}
        if joint_build:
            details.update(family=proposal.get("selected_family"), single_builds=proposal.get("single_build_count"))
        if lightning_reserve:
            details.update(proposal.get("reserve", {}))
        if (joint_build or lightning_reserve) and "error" in proposal:
            details["error"] = proposal["error"]
        print(f"[c055] {details}", file=sys.stderr, flush=True)
        if not proposal.get("accepted"):
            return ordinary
        group = tuple(tuple(int(v) for v in op) for op in proposal["selected_group"])
        index = len(ordinary.bundles)
        policy = np.zeros(index + 1, dtype=ordinary.visit_policy.dtype)
        policy[index] = 1
        return replace(ordinary, bundles=[*ordinary.bundles, group], chosen_bundle=group,
                       chosen_index=index, visit_policy=policy,
                       intent_counts=[*ordinary.intent_counts, [{}, {}, {}]])

    searcher.search = search
    searcher._c055_quiet_rebuild_installed = True


def main():
    bridge = m52.az_bridge_ai
    enabled = os.environ.get("AZAI_C055_QUIET_REBUILD", "0").strip() == "1"
    print(f"[c055] enabled={int(enabled)} cutoff_round_gt=160 N=64 H=16 gamma=0.99 "
          f"salt={SELECTION_SALT} soft_deadline_s={SOFT_SECONDS:.1f}", file=sys.stderr, flush=True)
    if enabled:
        if os.environ.get("AZAI_C056_JOINT_BUILD", "0").strip() == "1":
            print("[c056] joint_build=1 tie_preference=rebuild", file=sys.stderr, flush=True)
        if os.environ.get("AZAI_C057_LIGHTNING_RESERVE", "0").strip() == "1":
            print("[c057] lightning_reserve=1 income_per_two_rounds=3", file=sys.stderr, flush=True)
        original_build = bridge.build_engine

        def build(seed, player):
            searcher, model, features = original_build(seed, player)
            install_c055(searcher, enabled=True)
            return searcher, model, features

        bridge.build_engine = build
    return bridge.main()


if __name__ == "__main__":
    raise SystemExit(main())
