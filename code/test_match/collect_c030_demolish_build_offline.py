#!/usr/bin/env python3
"""Same-state offline comparison of [demolish BASIC, build elsewhere] vs singles."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c030_same_state_demolish_build_20261210"
sys.path.insert(0, str(ROOT / "code" / "test_match"))
sys.path.insert(0, str(ROOT))

import c002_quick_sniper_branches as c028  # noqa: E402
from branch_c002_vs_runnerup import _parse_game as parse_game  # noqa: E402
from replay_adaptive_decisions import replay_decisions  # noqa: E402

STAGE = ((0, 160, "early"), (161, 340, "mid"), (341, 9999, "late"))
TARGETS = 96
MAX_PER_LOG = 3
H_S1HP = 32
H_FLAT = 16
N_FLAT = 64
SELECTION_SALT = 53
VALIDATION_SALTS = (54, 55, 56)
SOURCE_FAMILY_FOR_OP = {11: "BUILD", 13: "DOWNGRADE"}


def stage_of(rnd: int) -> str:
    return next(name for lo, hi, name in STAGE if lo <= int(rnd) <= hi)


def configure_env() -> None:
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "AZAI_M52_ROLLOUTS": "64", "AZAI_M52_HORIZON": "16",
        "AZAI_LEAF_CRITIC_CKPT": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "AZAI_LEAF_CRITIC_GAMMA": "0.99", "AZAI_LEAF_CRITIC_HP_SCALE": "1.0",
        "AZAI_TORCH_THREADS": "1", "AZAI_VERIFY": "0", "AZAI_TRACE": "0",
        "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_ROUNDS": "49152",
        "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_BATCH": "64",
        "AZAI_FLAT_SEED": "53", "AZAI_FLAT_SHARE_PREFIX": "1",
        "AZAI_FLAT_ROLLOUT_MODE": "random", "AZAI_FLAT_RANDOM_SIDE": "opponent",
        "AZAI_FLAT_PROB_MODE": "decay", "AZAI_FLAT_DECAY_C": "1.0",
        "AZAI_FLAT_DECAY_K": "3.0", "AZAI_FLAT_UCB1_C": "0",
        "AZAI_FLAT_CLASS_LOGP_BONUS_HP": "0", "AZAI_FLAT_SPARSE_UCB": "0",
        "AZAI_C029_SNIPER_LEAF_BONUS_HP": "0",
        "AZAI_POSPIN_PPO_KPOS": "8", "AZAI_POSPIN_PPO_TOPK": "1",
        "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
        "AZAI_S1HP_H": str(H_S1HP), "AZAI_PPO_V3_S1HP_H": str(H_S1HP),
        "AZAI_S1HP_LEAF_SOURCE": "hp", "AZAI_S1HP_TIEBREAK": "x",
        "AZAI_PPO_V3_S1HP_REFUND_LAMBDA": "0",
    })


def setup_bridge():
    configure_env()
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return c028.c027._setup_bridge(), torch


def group_check(state, player: int, triples: list[list[int]]) -> dict:
    """Fail-closed sequential dry+cold checks with pending prefix semantics."""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    if not triples:
        return {"valid": True, "dry": [], "cold": [], "reason": None}
    cold_fn = getattr(getattr(state, "_g", None), "can_apply_cold", None)
    if cold_fn is None:
        return {"valid": False, "dry": [], "cold": [], "reason": "cold_checker_unavailable"}
    accepted_ops = []
    accepted_triples: list[list[int]] = []
    dry_checks, cold_checks = [], []
    for idx, tri in enumerate(triples):
        try:
            op = Operation(OperationType(int(tri[0])), int(tri[1]), int(tri[2]))
            dry = bool(state.can_apply_operation(int(player), op, pending=accepted_ops))
        except Exception as exc:  # noqa: BLE001
            return {"valid": False, "dry": dry_checks, "cold": cold_checks,
                    "reason": f"dry_error_{idx}_{type(exc).__name__}"}
        try:
            cold = bool(cold_fn(int(player), [int(x) for x in tri], accepted_triples))
        except Exception as exc:  # noqa: BLE001
            return {"valid": False, "dry": dry_checks, "cold": cold_checks,
                    "reason": f"cold_error_{idx}_{type(exc).__name__}"}
        dry_checks.append(dry)
        cold_checks.append(cold)
        if dry != cold:
            return {"valid": False, "dry": dry_checks, "cold": cold_checks,
                    "reason": f"dry_cold_mismatch_{idx}"}
        if not dry:
            return {"valid": False, "dry": dry_checks, "cold": cold_checks,
                    "reason": f"illegal_{idx}"}
        accepted_ops.append(op)
        accepted_triples.append([int(x) for x in tri])
    return {"valid": True, "dry": dry_checks, "cold": cold_checks, "reason": None}


def source_family(ops: list[list[int]]) -> str | None:
    if not ops:
        return "HOLD"
    if len(ops) != 1:
        return None
    return SOURCE_FAMILY_FOR_OP.get(int(ops[0][0]))


def tower_basic(tower) -> bool:
    return int(tower.tower_type) == 0


def operation_from_triple(triple):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType(int(triple[0])), int(triple[1]), int(triple[2]))


def source_game_map():
    games = c028._source_games()
    if len(games) != 32:
        raise RuntimeError(f"expected the 32 C002/RU logs, found {len(games)}")
    result = []
    for game in games:
        # C027 parser validates full terminal engine results, both bridge labels,
        # canonical critic env and zero illegal actions.
        parsed = parse_game(game["path"])
        if int(parsed["seed"]) != int(game["seed"]) or int(parsed["player"]) != int(game["player"]):
            raise RuntimeError(f"source identity mismatch in {game['path']}")
        game.update(parsed)
        game["source_path"] = str(game["path"].relative_to(ROOT))
        result.append(game)
    return result


def _inventory_group_options(state, player: int, basics: list) -> tuple[int, int]:
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    any_unlock, any_already_legal = False, False
    for tower in basics:
        demolition = [int(OperationType.DOWNGRADE_TOWER), int(tower.tower_id), -1]
        demo_ok = group_check(state, player, [demolition])
        if not demo_ok["valid"]:
            continue
        for x, y in HIGHLAND_CELLS[int(player)]:
            if int(x) == int(tower.x) and int(y) == int(tower.y):
                continue
            build = [int(OperationType.BUILD_TOWER), int(x), int(y)]
            if not group_check(state, player, [demolition, build])["valid"]:
                continue
            single_ok = group_check(state, player, [build])["valid"]
            if single_ok:
                any_already_legal = True
            else:
                any_unlock = True
            # One witness in each category is enough for root eligibility.
            if any_unlock and any_already_legal:
                return 1, 1
    return int(any_unlock), int(any_already_legal)


def inventory_targets(out_dir: Path) -> tuple[list[dict], dict]:
    bridge, _torch = setup_bridge()
    games = source_game_map()
    eligible: list[dict] = []
    audit = Counter()
    per_game = {}
    for game in games:
        own = int(game["player"])
        wanted = {int(r) for (r, p) in game["actions"] if int(p) == own}
        states = {(int(r), int(p)): s for r, p, s in c028.c027.replay_decisions(
            game["path"], int(game["seed"]), wanted) if int(p) == own}
        game_count = 0
        for (rnd, player), logged_ops in sorted(game["actions"].items()):
            if int(player) != own:
                continue
            family = source_family(logged_ops)
            if family is None:
                audit["excluded_other_source_action"] += 1
                continue
            audit[f"actual_{family}_decisions"] += 1
            state = states.get((int(rnd), own))
            if state is None:
                audit["missing_replay_state"] += 1
                continue
            basics = [t for t in state.towers_of(own) if tower_basic(t)]
            if not basics:
                audit["no_own_basic"] += 1
                continue
            unlock, already = _inventory_group_options(state, own, basics)
            if not (unlock or already):
                audit["no_strict_legal_group"] += 1
                continue
            selection_stratum = "unlock" if unlock else "already_legal"
            row = {
                "id": f"{game['source_group']}_{game['path'].stem}_r{int(rnd)}_p{own}",
                "source_path": game["source_path"], "source_group": game["source_group"],
                "game": game["path"].name, "seed": int(game["seed"]), "player": own,
                "round": int(rnd), "stage": stage_of(int(rnd)),
                "source_action_family": family, "logged_ops": logged_ops,
                "selection_stratum": selection_stratum,
                "has_cash_unlock_group": bool(unlock), "has_already_legal_group": bool(already),
                # Outcome is kept only for post-selection description and never
                # consulted by selection or candidate generation.
                "source_c002_win": bool(game.get("c002_win", False)),
            }
            eligible.append(row)
            audit[f"eligible_{selection_stratum}"] += 1
            audit[f"eligible_source_{family}"] += 1
            game_count += 1
        per_game[game["source_path"]] = game_count
        print(f"[inventory] {game['path'].name} p{own} eligible={game_count}", flush=True)

    selected = select_roots(eligible, target=TARGETS, max_per_log=MAX_PER_LOG)
    audit["eligible_unique_roots"] = len(eligible)
    audit["selected_roots"] = len(selected)
    audit["selected_games"] = len({x["source_path"] for x in selected})
    audit["selected_seeds"] = len({int(x["seed"]) for x in selected})
    audit["selected_p0"] = sum(int(x["player"]) == 0 for x in selected)
    audit["selected_p1"] = sum(int(x["player"]) == 1 for x in selected)
    strata = Counter(x["selection_stratum"] for x in selected)
    audit.update({f"selected_{k}": v for k, v in strata.items()})
    for family in ("HOLD", "BUILD", "DOWNGRADE"):
        audit[f"selected_{family}"] = sum(x["source_action_family"] == family for x in selected)
    audit["selected_stage_early"] = sum(x["stage"] == "early" for x in selected)
    audit["selected_stage_mid"] = sum(x["stage"] == "mid" for x in selected)
    audit["selected_stage_late"] = sum(x["stage"] == "late" for x in selected)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inventory.json").write_text(json.dumps({
        "audit": dict(audit), "eligible_counts_by_source_log": per_game,
        "eligible_roots": eligible, "selected": selected,
        "selection_seed": 20261210, "max_per_log": MAX_PER_LOG,
        "uses_source_outcome": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[inventory] selected={json.dumps(dict(audit), ensure_ascii=False)}", flush=True)
    return selected, dict(audit)


def select_roots(rows: list[dict], target: int, max_per_log: int) -> list[dict]:
    rng = random.Random(20261210)
    bins: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        bins[(row["selection_stratum"], row["source_action_family"], row["stage"])].append(row)
    for seq in bins.values():
        rng.shuffle(seq)
    keys = sorted(bins)
    rng.shuffle(keys)
    chosen = []
    used = set()
    per_log = Counter()
    category_targets = {"unlock": min(target // 2, sum(r["selection_stratum"] == "unlock" for r in rows)),
                        "already_legal": min(target - target // 2,
                            sum(r["selection_stratum"] == "already_legal" for r in rows))}
    # Reallocate a scarce category's unused slots to the other category.
    remaining = target - sum(category_targets.values())
    for category in ("unlock", "already_legal"):
        pool_n = sum(r["selection_stratum"] == category for r in rows)
        spare = max(0, pool_n - category_targets[category])
        add = min(remaining, spare)
        category_targets[category] += add
        remaining -= add
    for category in ("unlock", "already_legal"):
        need = category_targets[category]
        category_rows = [r for r in rows if r["selection_stratum"] == category]
        family_counts = Counter(r["source_action_family"] for r in category_rows)
        family_quota = proportional_quota(family_counts, need)
        for family, family_need in sorted(family_quota.items()):
            stage_counts = Counter(r["stage"] for r in category_rows
                                   if r["source_action_family"] == family)
            stage_quota = proportional_quota(stage_counts, family_need)
            stage_keys = [(category, family, stage) for stage in ("early", "mid", "late")]
            rng.shuffle(stage_keys)
            for _ in range(family_need):
                progressed = False
                for key in stage_keys:
                    if stage_quota.get(key[2], 0) <= 0:
                        continue
                    seq = bins[key]
                    while seq and (seq[-1]["id"] in used or
                                   per_log[seq[-1]["source_path"]] >= max_per_log):
                        seq.pop()
                    if seq:
                        row = seq.pop()
                        chosen.append(row)
                        used.add(row["id"])
                        per_log[row["source_path"]] += 1
                        stage_quota[key[2]] -= 1
                        progressed = True
                        break
                if not progressed:
                    break
    # If a sparsely distributed category hit the per-log cap, fill remaining
    # slots round-robin from any unused cell without using outcome metadata.
    if len(chosen) < min(target, len(rows)):
        rest = rows[:]
        rng.shuffle(rest)
        while len(chosen) < min(target, len(rows)):
            progressed = False
            for row in rest:
                if row["id"] in used or per_log[row["source_path"]] >= max_per_log:
                    continue
                chosen.append(row)
                used.add(row["id"])
                per_log[row["source_path"]] += 1
                progressed = True
                if len(chosen) >= min(target, len(rows)):
                    break
            if not progressed:
                break
    return sorted(chosen, key=lambda r: (r["source_group"], r["seed"], r["player"], r["round"]))


def proportional_quota(counts: Counter, total: int) -> dict[str, int]:
    keys = sorted(k for k, count in counts.items() if count > 0)
    den = sum(counts[k] for k in keys)
    if not den or total <= 0:
        return {k: 0 for k in keys}
    raw = {k: total * counts[k] / den for k in keys}
    out = {k: int(raw[k]) for k in keys}
    left = total - sum(out.values())
    for key in sorted(keys, key=lambda k: (-(raw[k] - out[k]), k))[:left]:
        out[key] += 1
    return out


def s1hp_build_positions(state, player: int, limit: int = 4) -> list[dict]:
    from my_ai.az_intent import ppo_v3_pos as P
    from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp

    cells = P._position_mask(state, int(player))[P.BUILD_CLS]
    scored = score_cells_s1hp(state, int(player), cells, horizon=H_S1HP,
                              make_op=make_build_op, prescreen=False)
    return [{"op": [11, int(x), int(y)], "s1hp_delta_hp": float(score), "rank": i + 1}
            for i, ((x, y), score) in enumerate(sorted(scored.items(),
                key=lambda kv: (-float(kv[1]), int(kv[0][0]), int(kv[0][1])))[:limit])]


def s1hp_demolition_scores(state, player: int, basics: list) -> list[dict]:
    from my_ai.az_intent.light_s1hp import rollout_hp_us, rollout_hp_us_after
    from SDK.utils.constants import OperationType

    hold_hp = int(rollout_hp_us(state, int(player), H_S1HP))
    rows = []
    for tower in basics:
        op = [int(OperationType.DOWNGRADE_TOWER), int(tower.tower_id), -1]
        clone = state.clone()
        clone.apply_operation_list(int(player), [operation_from_triple(op)])
        after_hp = int(rollout_hp_us_after(clone, int(player), H_S1HP))
        rows.append({"op": op, "tower_id": int(tower.tower_id),
                     "tower_xy": [int(tower.x), int(tower.y)],
                     "s1hp_delta_hp": float(after_hp - hold_hp)})
    rows.sort(key=lambda r: (-float(r["s1hp_delta_hp"]), int(r["tower_id"])))
    for i, row in enumerate(rows):
        row["rank"] = i + 1
    return rows


def generate_actions(state, player: int, ordinary: list[list[list[int]]], stock_ops: list[list[int]]) -> tuple[list[dict], dict]:
    from SDK.utils.constants import HIGHLAND_CELLS

    basics = [t for t in state.towers_of(int(player)) if tower_basic(t)]
    all_demolition_scores = s1hp_demolition_scores(state, player, basics)
    selected_demos: list[dict] = []
    stock_basic_ids = {int(op[1]) for op in stock_ops
                       if len(op) >= 2 and int(op[0]) == 13
                       and (lambda t: t is not None and tower_basic(t))(state.tower_by_id(int(op[1])))}
    for row in all_demolition_scores:
        if int(row["tower_id"]) in stock_basic_ids and all(int(x["tower_id"]) != int(row["tower_id"]) for x in selected_demos):
            selected_demos.append(row)
    for row in all_demolition_scores:
        if len(selected_demos) >= 2:
            break
        if all(int(x["tower_id"]) != int(row["tower_id"]) for x in selected_demos):
            selected_demos.append(row)
    # Preserve S1HP rank among selected demolition choices after inserting a
    # C002 stock target, so ties remain stable and predeclared.
    selected_demos.sort(key=lambda r: (0 if int(r["tower_id"]) in stock_basic_ids else 1,
                                      int(r["rank"])))

    actions: dict[tuple[tuple[int, int, int], ...], dict] = {}
    def add(ops, label: str, kind: str, extra: dict | None = None):
        key = tuple(tuple(int(v) for v in op) for op in (ops or []))
        row = actions.get(key)
        if row is None:
            row = {"ops": [list(op) for op in key], "kind": kind, "labels": [],
                   "metadata": {}}
            actions[key] = row
        elif kind == "demolish_build":
            row["kind"] = kind
        if label not in row["labels"]:
            row["labels"].append(label)
        if extra:
            row["metadata"].update(extra)
        return row

    for i, ops in enumerate(ordinary):
        add(ops, f"ordinary_menu_{i}", "ordinary", {"menu_index": i})
    add([], "HOLD", "single", {"single_kind": "HOLD"})
    for row in all_demolition_scores:
        tri = row["op"]
        validation = group_check(state, player, [tri])
        if validation["valid"]:
            add([tri], "single_demolition", "single", {"single_kind": "DEMOLISH_BASIC",
                "tower_id": row["tower_id"], "s1hp_demolition_rank": row["rank"],
                "s1hp_delta_hp": row["s1hp_delta_hp"], "strict_legality": validation})

    initial_builds = s1hp_build_positions(state, player, limit=4)
    for row in initial_builds:
        validation = group_check(state, player, [row["op"]])
        if validation["valid"]:
            add([row["op"]], "single_build_s1hp", "single", {"single_kind": "BUILD",
                "s1hp_build_rank": row["rank"], "s1hp_delta_hp": row["s1hp_delta_hp"],
                "strict_legality": validation})

    attempts = Counter()
    group_rows = []
    initial_coin = int(state.coins[int(player)])
    count_before = int(state.tower_count(int(player)))
    build_cost_before = int(state.build_tower_cost(count_before))
    for demo_order, demo in enumerate(selected_demos):
        demo_op = demo["op"]
        after = state.clone()
        after.apply_operation_list(int(player), [operation_from_triple(demo_op)])
        if after.tower_by_id(int(demo["tower_id"])) is not None:
            raise RuntimeError(f"single BASIC downgrade did not destroy tower {demo['tower_id']}")
        after_builds = s1hp_build_positions(after, player, limit=4)
        for buildrow in after_builds:
            tri_build = buildrow["op"]
            if tri_build[1:] == demo["tower_xy"]:
                attempts["same_cell_rejected"] += 1
                continue
            ops = [demo_op, tri_build]
            validation = group_check(state, player, ops)
            if not validation["valid"]:
                attempts[f"group_{validation['reason']}"] += 1
                continue
            single_build = group_check(state, player, [tri_build])
            requires_unlock = not bool(single_build["valid"])
            child = state.clone()
            # Apply the complete two-operation group once after strict checks.
            child.apply_operation_list(int(player), [operation_from_triple(op) for op in ops])
            if child.tower_by_id(int(demo["tower_id"])) is not None:
                raise RuntimeError("group apply did not remove the selected BASIC tower")
            built = child.tower_at(int(tri_build[1]), int(tri_build[2]))
            if built is None or int(built.player) != int(player) or int(built.tower_type) != 0:
                raise RuntimeError(f"group apply did not build BASIC at {tri_build[1:]} ")
            refund = int(state.destroy_tower_income(count_before, state.tower_by_id(int(demo["tower_id"]))))
            count_after = count_before - 1
            build_cost_after = int(state.build_tower_cost(count_after))
            coin_after_demo = initial_coin + refund
            meta = {"demolition_tower_id": int(demo["tower_id"]),
                "demolition_s1hp_rank": int(demo["rank"]),
                "demolition_s1hp_delta_hp": float(demo["s1hp_delta_hp"]),
                "build_op": tri_build, "build_s1hp_rank_after_demo": int(buildrow["rank"]),
                "build_s1hp_delta_hp_after_demo": float(buildrow["s1hp_delta_hp"]),
                "strict_legality": validation, "single_build_strict_legality": single_build,
                "requires_cash_unlock": requires_unlock,
                "coins_before": initial_coin, "destroy_refund": refund,
                "coins_after_demolition": int(coin_after_demo),
                "build_cost_before": build_cost_before, "build_cost_after_demolition": build_cost_after,
                "coins_after_group": int(child.coins[int(player)]),
                "group_tower_count_before_after": [count_before, int(child.tower_count(int(player)))],
                "same_cell_as_demolished_tower": False,
                "applied_as_one_operation_list": True}
            action = add(ops, "group_demolish_then_build", "demolish_build", meta)
            group_rows.append(action)
            attempts["valid_groups"] += 1

    if not group_rows:
        raise RuntimeError("candidate generation found no strict legal demolish+build group")
    stock_key = tuple(tuple(int(v) for v in op) for op in stock_ops)
    if stock_key not in actions:
        add(stock_ops, "actual_C002_stock_action", "stock", {"source_logged_stock": True})
    else:
        actions[stock_key]["labels"].append("actual_C002_stock_action")
        actions[stock_key]["metadata"]["source_logged_stock"] = True
    rows = list(actions.values())
    for row in rows:
        row["key"] = action_key(row["ops"])
        row["ordinary"] = any(label.startswith("ordinary_menu_") for label in row["labels"])
        row["source_stock"] = "actual_C002_stock_action" in row["labels"]
        row["is_single"] = len(row["ops"]) <= 1
    group_category_counts = Counter("unlock" if r["metadata"].get("requires_cash_unlock") else "already_legal"
                                    for r in group_rows)
    summary = {"basic_towers": [{"tower_id": int(t.tower_id), "xy": [int(t.x), int(t.y)],
                                 "hp": int(t.hp), "max_hp": int(t.max_hp)} for t in basics],
        "all_s1hp_demolition_scores": all_demolition_scores,
        "selected_demolitions": selected_demos,
        "initial_s1hp_build_positions": initial_builds,
        "group_attempts": dict(attempts),
        "valid_group_count": len(group_rows),
        "valid_group_cash_categories": dict(group_category_counts),
        "group_build_cells_considered": "top4 H32 S1HP after each selected demolition",
        "selected_demolition_rule": "stock target BASIC if any, then best remaining H32 S1HP BASIC removal; max2",
        "full_menu_size": len(ordinary), "unique_action_count": len(rows),
        "selection_score_candidate_order": [r["key"] for r in rows]}
    return rows, summary


def action_key(ops: list[list[int]]) -> str:
    return json.dumps([[int(v) for v in op] for op in (ops or [])], separators=(",", ":"))


def score_action(searcher, state, player: int, rnd: int, action: list[list[int]], salt: int,
                 lightweight_menu: bool = True) -> tuple[float, float, int]:
    mcts = searcher
    prior_seed = int(mcts.rollout_seed)
    prior_only = bool(mcts.only_extra)
    prior_extra = getattr(mcts, "extra_bundles", None)
    prior_candidate_fn = mcts.candidate_fn
    mcts.rollout_seed = int(salt)
    # The implementation expands the PPO menu before applying only_extra.
    # A HOLD-only factory avoids rerunning the S1HP position layer per action.
    if lightweight_menu:
        mcts.candidate_fn = lambda _state, _player, _k: [()]
    mcts.set_only_extra(True)
    mcts.set_extra_bundles([tuple(tuple(int(v) for v in op) for op in (action or []))])
    mcts._decision_idx = int(rnd)
    nodes_before = int(getattr(mcts, "last_tree_nodes", 0))
    started = time.perf_counter()
    try:
        res = mcts.search(state, int(player), temperature=1e-6)
        elapsed = time.perf_counter() - started
        scores = np.asarray(mcts.last_scores, dtype=np.float64)
        bundles = [c028.c027._bundle_ops(b) for b in res.bundles]
        if len(bundles) != 1 or bundles[0] != action or scores.shape != (1,) or not np.isfinite(scores).all():
            raise RuntimeError(f"single-extra scoring misaligned: action={action} bundles={bundles} scores={scores}")
        return float(scores[0]), float(elapsed), int(getattr(mcts, "last_tree_nodes", 0)) - nodes_before
    finally:
        mcts.set_only_extra(prior_only)
        mcts.set_extra_bundles(prior_extra)
        mcts.rollout_seed = prior_seed
        mcts.candidate_fn = prior_candidate_fn


def collect_root(row: dict, game: dict, state, bridge, output: Path, smoke: bool = False) -> dict:
    from my_ai.az_intent.critic_leaf import hp_diff

    player, rnd = int(row["player"]), int(row["round"])
    searcher, _, _ = bridge.build_engine(int(row["seed"]), player)
    if int(searcher.horizon) != H_FLAT or int(searcher.rollouts_per_candidate) != N_FLAT:
        raise RuntimeError(f"canonical config mismatch H={searcher.horizon} N={searcher.rollouts_per_candidate}")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - .99) > 1e-10:
        raise RuntimeError("canonical G99 critic not active")
    searcher._decision_idx = rnd
    result = searcher.search(state, player, temperature=1e-6)
    ordinary = [c028.c027._bundle_ops(b) for b in result.bundles]
    ordinary_scores = np.asarray(searcher.last_scores, dtype=np.float64).copy()
    stock_idx = int(result.chosen_index)
    stock_ops = ordinary[stock_idx] if 0 <= stock_idx < len(ordinary) else []
    if stock_ops != row["logged_ops"]:
        return {"valid": False, "id": row["id"], "reason": "source_stock_action_mismatch",
                "logged_ops": row["logged_ops"], "replayed_stock_ops": stock_ops,
                "source_path": row["source_path"], "round": rnd}
    if len(ordinary_scores) != len(ordinary) or not np.isfinite(ordinary_scores).all():
        raise RuntimeError(f"ordinary menu score mismatch at {row['id']}")
    actions, action_summary = generate_actions(state, player, ordinary, stock_ops)
    if smoke:
        group_actions = [a for a in actions if a["kind"] == "demolish_build"]
        if not group_actions:
            raise RuntimeError("smoke did not generate a strict legal two-op group")
        actions = [a for a in actions if (a["source_stock"] or a["ordinary"] or a["is_single"])] + group_actions[:1]
        unique = {}
        for a in actions:
            unique[a["key"]] = a
        actions = list(unique.values())

    if smoke:
        smoke_group = next(a for a in actions if a["kind"] == "demolish_build")
        fast_score, _elapsed, _nodes = score_action(searcher, state, player, rnd,
            smoke_group["ops"], SELECTION_SALT, lightweight_menu=True)
        full_score, _elapsed, _nodes = score_action(searcher, state, player, rnd,
            smoke_group["ops"], SELECTION_SALT, lightweight_menu=False)
        if abs(fast_score - full_score) > 1e-6:
            raise RuntimeError(f"lightweight singleton scorer changed score: {fast_score} vs {full_score}")

    selection_scores, selection_times, selection_nodes = [], [], []
    for action in actions:
        score, elapsed, nodes = score_action(searcher, state, player, rnd,
                                             action["ops"], SELECTION_SALT)
        selection_scores.append(score)
        selection_times.append(elapsed)
        selection_nodes.append(nodes)
        action["selection_score_hp"] = score
    for i, sc in enumerate(ordinary_scores):
        key = action_key(ordinary[i])
        for action in actions:
            if action["key"] == key:
                action["c002_original_menu_score_hp"] = float(sc)
                action["c002_menu_index"] = i

    group_idxs = [i for i, a in enumerate(actions) if a["kind"] == "demolish_build"]
    single_idxs = [i for i, a in enumerate(actions) if a["is_single"]]
    ordinary_idxs = [i for i, a in enumerate(actions) if a["ordinary"]]
    stock_idxs = [i for i, a in enumerate(actions) if a["source_stock"]]
    if not group_idxs or not single_idxs or not ordinary_idxs or not stock_idxs:
        raise RuntimeError(f"missing one comparison family at {row['id']}")
    best_group = max(group_idxs, key=lambda i: (selection_scores[i], -i))
    best_single = max(single_idxs, key=lambda i: (selection_scores[i], -i))
    best_ordinary = max(ordinary_idxs, key=lambda i: (selection_scores[i], -i))
    stock_idx_eval = stock_idxs[0]
    # Freeze discoveries using only salt53; independent salts never reselect.
    finalists: list[int] = []
    for idx in [best_group, best_single, stock_idx_eval, best_ordinary]:
        if idx not in finalists:
            finalists.append(idx)
    group = actions[best_group]
    for component in ([group["ops"][0]], [group["ops"][1]]):
        idx = next((i for i, a in enumerate(actions) if a["ops"] == component), None)
        if idx is not None and idx not in finalists:
            finalists.append(idx)
    if smoke:
        # A one-root smoke checks all functionality without paying all salts.
        validation_salts = (54,)
    else:
        validation_salts = VALIDATION_SALTS
    finalist_scores = np.full((len(finalists), len(validation_salts)), np.nan, dtype=np.float32)
    finalist_times = np.zeros((len(finalists), len(validation_salts)), dtype=np.float32)
    finalist_nodes = np.zeros((len(finalists), len(validation_salts)), dtype=np.int32)
    for fi, ai in enumerate(finalists):
        for si, salt in enumerate(validation_salts):
            score, elapsed, nodes = score_action(searcher, state, player, rnd, actions[ai]["ops"], salt)
            finalist_scores[fi, si] = score
            finalist_times[fi, si] = elapsed
            finalist_nodes[fi, si] = nodes

    action_id_for_index = {int(ai): f"{row['id']}_a{ai}" for ai in range(len(actions))}
    idx_to_finalist = {int(ai): fi for fi, ai in enumerate(finalists)}
    scores_by_kind = {"best_group": best_group, "best_single": best_single,
                      "best_ordinary": best_ordinary, "stock_action": stock_idx_eval}
    def heldout_mean(ai):
        fi = idx_to_finalist.get(ai)
        return float(np.mean(finalist_scores[fi])) if fi is not None else None
    group_meta = group["metadata"]
    group_d = group["ops"][0]
    group_b = group["ops"][1]
    d_idx = next((i for i, a in enumerate(actions) if a["ops"] == [group_d]), None)
    b_idx = next((i for i, a in enumerate(actions) if a["ops"] == [group_b]), None)
    npz_name = f"{row['id']}.npz"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / npz_name,
        selection_scores_hp=np.asarray(selection_scores, dtype=np.float32),
        selection_times_s=np.asarray(selection_times, dtype=np.float32),
        selection_tree_nodes=np.asarray(selection_nodes, dtype=np.int32),
        finalist_scores_hp=finalist_scores,
        finalist_times_s=finalist_times,
        finalist_tree_nodes=finalist_nodes,
        finalist_action_indices=np.asarray(finalists, dtype=np.int16),
        finalist_validation_salts=np.asarray(validation_salts, dtype=np.int32),
        ordinary_menu_scores_hp=ordinary_scores.astype(np.float32))
    from c002_branch_common import state_fingerprint
    fingerprint, engine_rng = state_fingerprint(state)
    metadata = {
        **row, "valid": True, "npz": npz_name,
        "state_sha256": fingerprint, "engine_rng_state": int(engine_rng),
        "root_hp_diff": float(hp_diff(state, player)),
        "critic_gamma": .99, "horizon": H_FLAT, "rollouts_per_candidate": N_FLAT,
        "rollout_side": "opponent_only", "rollout_mode": "random/decay(C=1,k=3)",
        "s1hp_horizon": H_S1HP,
        "logged_ops": row["logged_ops"], "canonical_c002_stock_ops": stock_ops,
        "canonical_c002_stock_index": int(stock_idx),
        "canonical_c002_stock_menu_score_hp": float(ordinary_scores[stock_idx]),
        "ordinary_menu_actions": ordinary,
        "ordinary_menu_scores_hp": [float(x) for x in ordinary_scores],
        "ordinary_menu_argmax_ops": ordinary[stock_idx],
        "action_candidates": actions,
        "selected_actions": {k: actions[v]["ops"] for k, v in scores_by_kind.items()},
        "selected_action_indices": scores_by_kind,
        "best_group_selection_score_hp": float(selection_scores[best_group]),
        "best_single_selection_score_hp": float(selection_scores[best_single]),
        "best_ordinary_selection_score_hp": float(selection_scores[best_ordinary]),
        "stock_action_selection_score_hp": float(selection_scores[stock_idx_eval]),
        "best_group_unlock": bool(group_meta.get("requires_cash_unlock")),
        "best_group_cash_metadata": group_meta,
        "best_group_demolish_single_index": d_idx,
        "best_group_build_single_index": b_idx,
        "best_group_demolish_single_legal": d_idx is not None,
        "best_group_build_single_legal": b_idx is not None,
        "finalist_indices": finalists,
        "finalist_actions": [actions[i]["ops"] for i in finalists],
        "finalist_labels": [actions[i]["labels"] for i in finalists],
        "finalist_index_map": idx_to_finalist,
        "finalist_validation_salts": list(validation_salts),
        "finalist_scores_hp": finalist_scores.tolist(),
        "finalist_mean_hp": {str(actions[i]["key"]): heldout_mean(i) for i in finalists},
        "heldout_best_group_hp": heldout_mean(best_group),
        "heldout_best_single_hp": heldout_mean(best_single),
        "heldout_stock_action_hp": heldout_mean(stock_idx_eval),
        "heldout_best_ordinary_hp": heldout_mean(best_ordinary),
        "heldout_group_vs_best_single_hp": (heldout_mean(best_group) - heldout_mean(best_single)),
        "heldout_group_vs_stock_hp": (heldout_mean(best_group) - heldout_mean(stock_idx_eval)),
        "heldout_group_vs_ordinary_hp": (heldout_mean(best_group) - heldout_mean(best_ordinary)),
        "heldout_group_vs_demolish_component_hp": (heldout_mean(best_group) - heldout_mean(d_idx)) if d_idx is not None else None,
        "heldout_group_vs_build_component_hp": (heldout_mean(best_group) - heldout_mean(b_idx)) if b_idx is not None else None,
        "candidate_selection_salt": SELECTION_SALT,
    }
    (output / f"{row['id']}.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {k: metadata[k] for k in (
        "id", "source_path", "game", "seed", "player", "round", "stage", "source_action_family",
        "selection_stratum", "has_cash_unlock_group", "has_already_legal_group", "source_c002_win",
        "valid", "npz", "state_sha256", "engine_rng_state", "root_hp_diff", "logged_ops",
        "canonical_c002_stock_ops", "canonical_c002_stock_index", "ordinary_menu_actions",
        "ordinary_menu_scores_hp", "ordinary_menu_argmax_ops", "action_candidates",
        "selected_actions", "selected_action_indices", "best_group_selection_score_hp",
        "best_single_selection_score_hp", "best_ordinary_selection_score_hp", "stock_action_selection_score_hp",
        "best_group_unlock", "best_group_cash_metadata", "best_group_demolish_single_legal",
        "best_group_build_single_legal", "heldout_best_group_hp", "heldout_best_single_hp",
        "heldout_stock_action_hp", "heldout_best_ordinary_hp", "heldout_group_vs_best_single_hp",
        "heldout_group_vs_stock_hp", "heldout_group_vs_ordinary_hp",
        "heldout_group_vs_demolish_component_hp", "heldout_group_vs_build_component_hp",
        "finalist_validation_salts", "finalist_scores_hp", "candidate_selection_salt")}


def worker(targets_path: Path, output: Path, smoke: bool = False) -> None:
    bridge, torch = setup_bridge()
    games = source_game_map()
    game_map = {g["source_path"]: g for g in games}
    targets = json.loads(targets_path.read_text(encoding="utf-8"))
    by_path: dict[str, list[dict]] = defaultdict(list)
    for row in targets:
        by_path[row["source_path"]].append(row)
    rows = []
    started = time.perf_counter()
    for path, path_rows in sorted(by_path.items()):
        game = game_map[path]
        wanted = {int(r["round"]) for r in path_rows}
        states = {(int(r), int(p)): st for r, p, st in replay_decisions(
            game["path"], int(game["seed"]), wanted) if int(p) == int(game["player"])}
        for row in sorted(path_rows, key=lambda x: int(x["round"])):
            state = states.get((int(row["round"]), int(row["player"])))
            if state is None:
                raise RuntimeError(f"replay state missing for {row['id']}")
            result = collect_root(row, game, state, bridge, output, smoke=smoke)
            if result.get("valid"):
                rows.append(result)
                print(f"[root] {row['id']} valid group_vs_single={result['heldout_group_vs_best_single_hp']:+.2f} "
                      f"candidates={len(result['action_candidates'])} elapsed={time.perf_counter()-started:.1f}s",
                      flush=True)
            else:
                rows.append(result)
                print(f"[root] {row['id']} excluded reason={result.get('reason')}", flush=True)
            (output / "worker_results.jsonl").parent.mkdir(parents=True, exist_ok=True)
            with (output / "worker_results.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
    (output / "worker_meta.json").write_text(json.dumps({"rows": rows,
        "torch_version": str(torch.__version__), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "worker_wall_s": time.perf_counter()-started, "smoke": smoke}, ensure_ascii=False, indent=2), encoding="utf-8")


def _seed_cluster_bootstrap(rows: list[dict], metric: str, n_boot: int = 20000) -> list[float]:
    by_seed: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["seed"])].append(float(row[metric]))
    seeds = sorted(by_seed)
    if len(seeds) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(20261210)
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sampled = rng.choice(seeds, size=len(seeds), replace=True)
        pooled = [value for seed in sampled for value in by_seed[int(seed)]]
        vals[i] = float(np.mean(pooled))
    return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]


def summarize(rows: list[dict], output: Path, inventory_audit: dict) -> dict:
    valid = [r for r in rows if r.get("valid")]
    metrics = ("heldout_group_vs_best_single_hp", "heldout_group_vs_stock_hp",
               "heldout_group_vs_ordinary_hp", "heldout_group_vs_demolish_component_hp",
               "heldout_group_vs_build_component_hp")
    full_stats = {}
    for metric in metrics:
        vals = [float(r[metric]) for r in valid if r.get(metric) is not None]
        full_stats[metric] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else None,
            "median": float(np.median(vals)) if vals else None,
            "positive_tie_negative": [sum(v > 0 for v in vals), sum(v == 0 for v in vals), sum(v < 0 for v in vals)],
            "ge_2_hp_fraction": (sum(v >= 2.0 for v in vals) / len(vals)) if vals else None,
            "seed_cluster_bootstrap_95": _seed_cluster_bootstrap(
                [r for r in valid if r.get(metric) is not None], metric) if vals else None}
    slices = {}
    for label, subset in [("unlock", [r for r in valid if r["selection_stratum"] == "unlock"]),
                          ("already_legal", [r for r in valid if r["selection_stratum"] == "already_legal"]),
                          ("best_group_requires_unlock", [r for r in valid if r["best_group_unlock"]])]:
        vals = [float(r["heldout_group_vs_best_single_hp"]) for r in subset]
        stats = {"n": len(vals), "seeds": len({int(r["seed"]) for r in subset}),
            "mean_group_vs_best_single_hp": float(np.mean(vals)) if vals else None,
            "median_group_vs_best_single_hp": float(np.median(vals)) if vals else None,
            "positive_tie_negative": [sum(v > 0 for v in vals), sum(v == 0 for v in vals), sum(v < 0 for v in vals)],
            "ge_2_hp_fraction": (sum(v >= 2.0 for v in vals) / len(vals)) if vals else None,
            "seed_cluster_bootstrap_95": _seed_cluster_bootstrap(subset, "heldout_group_vs_best_single_hp") if vals else None}
        go = bool(stats["n"] >= 20 and stats["seeds"] >= 8
            and stats["mean_group_vs_best_single_hp"] >= 2.0
            and stats["positive_tie_negative"][0] / max(stats["n"], 1) >= .60
            and stats["seed_cluster_bootstrap_95"][0] > 0.0)
        if label == "unlock" and stats["n"] < 20:
            go = False
        stats["live_go"] = go
        slices[label] = stats
    overall = full_stats["heldout_group_vs_best_single_hp"]
    overall_go = bool(overall["n"] >= 20 and overall["mean"] is not None
        and overall["mean"] >= 2.0
        and overall["positive_tie_negative"][0] / max(overall["n"], 1) >= .60
        and overall["seed_cluster_bootstrap_95"][0] > 0.0)
    source_families = dict(Counter(r["source_action_family"] for r in valid))
    result = {"selected_roots": inventory_audit.get("selected_roots"),
        "valid_roots": len(valid), "invalid_roots": len(rows)-len(valid),
        "inventory_audit": inventory_audit, "source_action_family_counts_valid": source_families,
        "full_cohort": full_stats, "cash_and_group_slices": slices,
        "overall_live_go": overall_go or slices["unlock"]["live_go"],
        "go_rule": "full cohort or unlock subgroup (unlock requires n>=20, >=8 seeds): heldout mean >=+2 HP, >=60% roots positive, and seed-cluster bootstrap 95% lower bound >0",
        "selection_vs_validation": {"selection_salt": SELECTION_SALT,
            "validation_salts": list(VALIDATION_SALTS), "selection_salt_never_in_validation_mean": True,
            "no_reselection_on_validation": True},
        "valid_rows": valid, "invalid_rows": [r for r in rows if not r.get("valid")]}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "run", "worker"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--targets-file", type=Path)
    ap.add_argument("--worker-output", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.workers < 1 or args.workers > 8:
        ap.error("this offline run is limited to 8 worker processes")
    if args.phase == "worker":
        if args.targets_file is None or args.worker_output is None:
            ap.error("worker requires --targets-file and --worker-output")
        worker(args.targets_file, args.worker_output, smoke=args.smoke)
        return
    if args.phase == "smoke":
        selected, audit = inventory_targets(out)
        if not selected:
            raise RuntimeError("no eligible roots found")
        target_file = out / "smoke_targets.json"
        target_file.write_text(json.dumps(selected[:1], ensure_ascii=False, indent=2), encoding="utf-8")
        worker(target_file, out / "smoke", smoke=True)
        meta = json.loads((out / "smoke" / "worker_meta.json").read_text(encoding="utf-8"))
        roots = meta["rows"]
        if len(roots) != 1 or not roots[0].get("valid"):
            raise RuntimeError("smoke did not produce exactly one valid root")
        print(f"[smoke] root={roots[0]['id']} stock={roots[0]['canonical_c002_stock_ops']} "
              f"actions={len(roots[0]['action_candidates'])} "
              f"group_vs_single_heldout={roots[0]['heldout_group_vs_best_single_hp']:+.3f}HP",
              flush=True)
        return

    inventory_path = out / "inventory.json"
    if inventory_path.exists():
        inv = json.loads(inventory_path.read_text(encoding="utf-8"))
        selected, audit = inv["selected"], inv["audit"]
        print(f"[inventory] reused selected={len(selected)} audit={json.dumps(audit)}", flush=True)
    else:
        selected, audit = inventory_targets(out)
    if len(selected) < 72:
        raise RuntimeError(f"only {len(selected)} roots selected; need >=72")
    workers = min(args.workers, len(selected))
    parts = [[] for _ in range(workers)]
    for i, row in enumerate(selected):
        parts[i % workers].append(row)
    started = time.perf_counter()
    processes, handles = [], []
    for i, part_rows in enumerate(parts):
        part_dir = out / f"part_{i:02d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        target_file = part_dir / "targets.json"
        target_file.write_text(json.dumps(part_rows, ensure_ascii=False), encoding="utf-8")
        log_handle = (part_dir / "worker.log").open("w", encoding="utf-8")
        handles.append(log_handle)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "worker",
               "--targets-file", str(target_file), "--worker-output", str(part_dir)]
        processes.append(subprocess.Popen(cmd, cwd=ROOT, stdout=log_handle,
                                          stderr=subprocess.STDOUT, env={**os.environ,
                                          "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                          "MKL_NUM_THREADS": "1"}))
    while any(p.poll() is None for p in processes):
        time.sleep(10)
        done = sum(p.poll() is not None for p in processes)
        completed = sum(len(json.loads((out / f"part_{i:02d}" / "worker_meta.json").read_text(
            encoding="utf-8")).get("rows", [])) for i, p in enumerate(processes)
            if p.poll() is not None and (out / f"part_{i:02d}" / "worker_meta.json").exists())
        print(f"[workers] finished={done}/{workers} completed_roots={completed}/{len(selected)} "
              f"elapsed={time.perf_counter()-started:.0f}s", flush=True)
    for handle in handles:
        handle.close()
    failures = [(i, p.returncode) for i, p in enumerate(processes) if p.returncode]
    if failures:
        raise RuntimeError(f"worker failures: {failures}")
    collected = []
    for i in range(workers):
        part_dir = out / f"part_{i:02d}"
        part_meta = json.loads((part_dir / "worker_meta.json").read_text(encoding="utf-8"))
        for row in part_meta["rows"]:
            row["npz"] = f"part_{i:02d}/{row['npz']}" if row.get("npz") else None
            collected.append(row)
    (out / "metadata.json").write_text(json.dumps({"points": collected,
        "n_points": len(collected), "workers": workers, "elapsed_s": time.perf_counter()-started,
        "inventory": audit, "critic_checkpoint": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "critic_gamma": .99, "horizon": H_FLAT, "rollouts_per_candidate": N_FLAT,
        "candidate_selection_seed": SELECTION_SALT, "validation_salts": list(VALIDATION_SALTS)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    summary = summarize(collected, out, audit)
    print(f"[summary] {json.dumps({k:v for k,v in summary.items() if k not in ('valid_rows','invalid_rows')}, ensure_ascii=False)}",
          flush=True)


if __name__ == "__main__":
    main()
