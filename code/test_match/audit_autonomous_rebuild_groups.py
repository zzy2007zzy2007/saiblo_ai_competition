#!/usr/bin/env python3
"""Offline test of autonomous C002 demolish-and-rebuild candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "CUDA_VISIBLE_DEVICES": "", "AZAI_TORCH_THREADS": "1"})
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import collect_c030_demolish_build_offline as c030  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402
import replay_adaptive_decisions as replay  # noqa: E402
from c002_branch_common import state_fingerprint  # noqa: E402

CHAMPION_DIR = ROOT / "match_results/ladder_logs/C002_M52_CHAMP_15_30_J8_20261203"
RUNNERUP_DIR = ROOT / "match_results/ladder_logs/c002_c040_control_runnerup_8750300_20261211"
SEEDS = {"champion": (16, 18, 21, 23), "runnerup": (8750304, 8750305, 8750306, 8750307)}
OUT_DEFAULT = ROOT / "training_history/demolish_build_position_rank_20261212/autonomous_rebuild.json"
SELECTION_SALTS = (17701, 17702, 17703)
TARGET = 32


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _parse_source(path: Path, opponent: str) -> dict:
    if opponent == "champion":
        return c030.parse_game(path)
    original = c027.LABEL
    c027.LABEL = "az_bridge_ai_m52_c040_refund_quick"
    try:
        return c030.parse_game(path)
    finally:
        c027.LABEL = original


def _source_games() -> list[dict]:
    rows = []
    for opponent, directory in (("champion", CHAMPION_DIR), ("runnerup", RUNNERUP_DIR)):
        for seed in SEEDS[opponent]:
            for suffix in ("", "r"):
                path = directory / f"{seed}{suffix}.log"
                if not path.exists():
                    raise FileNotFoundError(path)
                game = _parse_source(path, opponent)
                if int(game["seed"]) != seed or game["winner"] is None:
                    raise RuntimeError(f"source identity/terminal result invalid: {path}")
                game["opponent"] = opponent
                game["source_path"] = str(path.relative_to(ROOT))
                game["source_logged_action_family_counts"] = dict(Counter(
                    c030.source_family(ops) for (rnd, player), ops in game["actions"].items()
                    if int(player) == int(game["player"]) and int(rnd) > 160))
                rows.append(game)
    return sorted(rows, key=lambda g: (g["opponent"], int(g["seed"]), int(g["player"])))


def _replay_game(game: dict) -> dict[int, object]:
    player = int(game["player"])
    wanted = {int(rnd) for (rnd, pl) in game["actions"] if int(pl) == player and int(rnd) > 160
              and c030.source_family(game["actions"][(rnd, pl)]) in ("HOLD", "DOWNGRADE")}
    states = {int(rnd): state for rnd, pl, state in replay.replay_decisions(
        game["path"], int(game["seed"]), wanted) if int(pl) == player and int(rnd) in wanted}
    missing = wanted - states.keys()
    if missing:
        raise RuntimeError(f"missing exact native decision states {game['source_path']}: {sorted(missing)[:8]}")
    return states


def _replay_one(game: dict, rnd: int):
    player = int(game["player"])
    found = [state for round_no, side, state in replay.replay_decisions(
        game["path"], int(game["seed"]), {int(rnd)}) if int(round_no) == int(rnd) and int(side) == player]
    if len(found) != 1:
        raise RuntimeError(f"expected one replayed state at {game['source_path']} r{rnd}, got {len(found)}")
    return found[0]


def _precheck_refund_stratum(state, player: int, basics: list) -> str | None:
    if len(basics) < 2:
        return None
    unlock, already = c030._inventory_group_options(state, player, basics)
    if not unlock and not already:
        return None
    return "requires_refund" if unlock else "no_refund_required"


def _freeze_roots(eligible: list[dict]) -> list[dict]:
    bins: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for row in eligible:
        bins[(row["opponent"], int(row["player"]), row["refund_stratum"])].append(row)
    for group in bins.values():
        group.sort(key=lambda r: (hashlib.sha256(
            f"autonomous-rebuild-v1|{r['opponent']}|{r['seed']}|{r['player']}|{r['round']}|{r['source_path']}".encode()).hexdigest(),
            int(r["round"]), r["source_path"]))
    selected, used_games = [], set()
    keys = sorted(bins)
    cursors = {key: 0 for key in keys}
    while len(selected) < TARGET:
        progressed = False
        for key in keys:
            seq = bins[key]
            while cursors[key] < len(seq) and seq[cursors[key]]["source_path"] in used_games:
                cursors[key] += 1
            if cursors[key] < len(seq):
                row = seq[cursors[key]]
                cursors[key] += 1
                selected.append(row)
                used_games.add(row["source_path"])
                progressed = True
                if len(selected) >= TARGET:
                    break
        if not progressed:
            break
    return selected


def _select_two_demolitions(state, player: int, stock_ops: list[list[int]]) -> tuple[list[dict], list[dict]]:
    basics = [t for t in state.towers_of(player) if c030.tower_basic(t)]
    all_scores = c030.s1hp_demolition_scores(state, player, basics)
    stock_ids = {int(op[1]) for op in stock_ops if len(op) >= 2 and int(op[0]) == 13
                 and (lambda tower: tower is not None and c030.tower_basic(tower))(
                     state.tower_by_id(int(op[1])))}
    selected = []
    for row in all_scores:
        if int(row["tower_id"]) in stock_ids:
            selected.append(row)
    for row in all_scores:
        if len(selected) >= 2:
            break
        if all(int(r["tower_id"]) != int(row["tower_id"]) for r in selected):
            selected.append(row)
    selected.sort(key=lambda r: (0 if int(r["tower_id"]) in stock_ids else 1, int(r["rank"])))
    for rank, row in enumerate(selected, 1):
        row["selected_rank"] = rank
    return selected, all_scores


def _candidate_groups(state, player: int, selected_demos: list[dict]) -> list[dict]:
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    groups = []
    coins = int(state.coins[player])
    count_before = int(state.tower_count(player))
    cost_after = int(state.build_tower_cost(count_before - 1))
    for demo in selected_demos:
        down = [int(OperationType.DOWNGRADE_TOWER), int(demo["tower_id"]), -1]
        tower = state.tower_by_id(int(demo["tower_id"]))
        if tower is None or [int(tower.x), int(tower.y)] != [int(x) for x in demo["tower_xy"]]:
            raise RuntimeError(f"selected BASIC identity mismatch: {demo}")
        refund = int(state.destroy_tower_income(count_before, tower))
        after = state.clone()
        after.apply_operation_list(player, [c030.operation_from_triple(down)])
        if after.tower_by_id(int(demo["tower_id"])) is not None:
            raise RuntimeError(f"selected downgrade did not remove BASIC tower: {down}")
        for x, y in HIGHLAND_CELLS[player]:
            xy = [int(x), int(y)]
            if xy == [int(tower.x), int(tower.y)]:
                continue
            build = [int(OperationType.BUILD_TOWER), xy[0], xy[1]]
            ops = [down, build]
            checks = c030.group_check(state, player, ops)
            if not checks["valid"]:
                continue
            child = state.clone()
            child.apply_operation_list(player, [c030.operation_from_triple(op) for op in ops])
            if child.tower_by_id(int(demo["tower_id"])) is not None:
                raise RuntimeError("legal rebuild group kept the demolished tower")
            built = child.tower_at(*xy)
            if built is None or int(built.player) != player or not c030.tower_basic(built):
                raise RuntimeError(f"legal rebuild group failed to build BASIC: {ops}")
            groups.append({"ops": ops, "demolition_tower_id": int(demo["tower_id"]),
                "demolition_xy": [int(tower.x), int(tower.y)], "build_xy": xy,
                "demo_selected_rank": int(demo["selected_rank"]), "refund": refund,
                "coins_before": coins, "build_cost_after_downgrade": cost_after,
                "requires_refund": bool(coins < cost_after <= coins + refund),
                "native_group_legal": True})
    if not groups:
        return []
    return groups


def _s1hp_group_scores(state, player: int, groups: list[dict]) -> tuple[list[float], float]:
    from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp
    import numpy as np

    t0 = time.perf_counter()
    result = [None] * len(groups)
    for tower_id in sorted({g["demolition_tower_id"] for g in groups}):
        indices = [i for i, g in enumerate(groups) if g["demolition_tower_id"] == tower_id]
        first = groups[indices[0]]
        after = state.clone()
        after.apply_operation_list(player, [c030.operation_from_triple(first["ops"][0])])
        cells = np.zeros((19, 19), dtype=bool)
        for i in indices:
            x, y = groups[i]["build_xy"]
            cells[x, y] = True
        scores = score_cells_s1hp(after, player, cells, horizon=32, topk=0,
                                   make_op=make_build_op, prescreen=False)
        if set(scores) != {tuple(groups[i]["build_xy"]) for i in indices}:
            raise RuntimeError(f"S1HP build domain mismatch for downgrade tower {tower_id}")
        for i in indices:
            result[i] = float(scores[tuple(groups[i]["build_xy"])])
    return [float(x) for x in result], time.perf_counter() - t0


def _quiet_group_scores(searcher, state, player: int, groups: list[dict]) -> tuple[list[float], float]:
    bundles = [tuple(tuple(int(v) for v in op) for op in group["ops"]) for group in groups]
    t0 = time.perf_counter()
    values = searcher.idle_rollout_values(state, player, bundles, horizon=16)
    elapsed = time.perf_counter() - t0
    if len(values) != len(groups) or not all(math.isfinite(float(v)) for v in values):
        raise RuntimeError("quiet H16 scores are malformed")
    return [float(x) for x in values], elapsed


def _choose(groups: list[dict], scores: list[float]) -> int:
    # C030 demolition order first, then build coordinates; fixed and score-independent.
    return min(range(len(groups)), key=lambda i: (-float(scores[i]), int(groups[i]["demo_selected_rank"]),
                                                  int(groups[i]["build_xy"][0]), int(groups[i]["build_xy"][1])))


def _score_action(searcher, state, player: int, rnd: int, action: list[list[int]], salt: int):
    return c030.score_action(searcher, state, player, rnd, action, salt, lightweight_menu=True)


def run(out_path: Path) -> dict:
    started = time.perf_counter()
    games = _source_games()
    eligible = []
    for game in games:
        player = int(game["player"])
        states = _replay_game(game)
        for rnd, source_ops in sorted((int(r), ops) for (r, pl), ops in game["actions"].items()
                                      if int(pl) == player and int(r) > 160):
            source_family = c030.source_family(source_ops)
            if source_family not in ("HOLD", "DOWNGRADE"):
                continue
            state = states.get(rnd)
            if state is None:
                raise RuntimeError(f"missing pre-action state {game['source_path']} r{rnd}")
            basics = [t for t in state.towers_of(player) if c030.tower_basic(t)]
            if not basics:
                continue
            stratum = _precheck_refund_stratum(state, player, basics)
            if stratum is None:
                continue
            eligible.append({"opponent": game["opponent"], "seed": int(game["seed"]), "player": player,
                "round": rnd, "source_path": game["source_path"], "game": game["game"],
                "source_logged_action": source_ops, "source_logged_family": source_family,
                "refund_stratum": stratum})
        print(f"[inventory] {game['opponent']} seed={game['seed']} P{player} candidates="
              f"{sum(r['source_path']==game['source_path'] for r in eligible)}", flush=True)

    selected = _freeze_roots(eligible)
    print(f"[freeze] eligible={len(eligible)} selected={len(selected)} one_per_source_match=True "
          f"strata={dict(Counter((r['opponent'],r['player'],r['refund_stratum']) for r in selected))}", flush=True)
    bridge, torch = c030.setup_bridge()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    rows, skipped = [], []
    for idx, root in enumerate(selected, 1):
        game = next(g for g in games if g["source_path"] == root["source_path"])
        player, rnd, seed = int(root["player"]), int(root["round"]), int(root["seed"])
        state = _replay_one(game, rnd)
        searcher, _, _ = bridge.build_engine(seed, player)
        if (int(searcher.horizon), int(searcher.rollouts_per_candidate)) != (16, 64) or \
                getattr(searcher, "critic_leaf", None) is None or abs(float(searcher.critic_leaf.gamma) - .99) > 1e-10:
            raise RuntimeError("expected exact C002 N64/H16/G99 engine")
        state_sha_before, state_rng_before = state_fingerprint(state)
        searcher._decision_idx = rnd
        c002_started = time.perf_counter()
        result = searcher.search(state, player, temperature=1e-6)
        c002_elapsed = time.perf_counter() - c002_started
        ordinary = [c027._bundle_ops(b) for b in result.bundles]
        stock_idx = int(result.chosen_index)
        stock_ops = ordinary[stock_idx] if 0 <= stock_idx < len(ordinary) else []
        source_action_matches_c002 = stock_ops == root["source_logged_action"]
        if not (stock_ops == [] or (len(stock_ops) == 1 and int(stock_ops[0][0]) == 13)):
            skipped.append({**root, "reason": "reconstructed_c002_stock_not_hold_or_single_downgrade",
                            "c002_stock_ops": stock_ops,
                            "source_action_matches_reconstructed_c002": source_action_matches_c002})
            print(f"[skip] {idx}/{len(selected)} {root['source_path']} r{rnd} C002 stock={stock_ops}", flush=True)
            continue
        if not c030.group_check(state, player, stock_ops)["valid"]:
            raise RuntimeError(f"reconstructed C002 action is not native legal: {stock_ops}")
        generation_started = time.perf_counter()
        demos, all_demo_scores = _select_two_demolitions(state, player, stock_ops)
        if len(demos) < 2:
            skipped.append({**root, "reason": "fewer_than_two_selected_basic_towers",
                            "c002_stock_ops": stock_ops,
                            "source_action_matches_reconstructed_c002": source_action_matches_c002})
            continue
        groups = _candidate_groups(state, player, demos)
        candidate_generation_elapsed = time.perf_counter() - generation_started
        if not groups:
            skipped.append({**root, "reason": "selected_demolitions_have_no_legal_distinct_cell_group",
                            "c002_stock_ops": stock_ops,
                            "source_action_matches_reconstructed_c002": source_action_matches_c002})
            continue

        # Freeze every root before any candidate ranking, then score a common full legal range.
        searcher._critic_root_round = int(state.round_index)
        searcher._critic_hp_now = float(state.bases[player].hp - state.bases[1-player].hp)
        s1hp_scores, s1hp_s = _s1hp_group_scores(state, player, groups)
        quiet_scores, quiet_s = _quiet_group_scores(searcher, state, player, groups)
        s1hp_idx, quiet_idx = _choose(groups, s1hp_scores), _choose(groups, quiet_scores)
        s1hp_ops, quiet_ops = groups[s1hp_idx]["ops"], groups[quiet_idx]["ops"]

        _group_check = c030.group_check
        if not _group_check(state, player, s1hp_ops)["valid"] or not _group_check(state, player, quiet_ops)["valid"]:
            raise RuntimeError("selected autonomous group failed final cold/dry legality")
        actual_candidates = [s1hp_ops, quiet_ops, stock_ops]
        unique = []
        for action in actual_candidates:
            if action not in unique:
                unique.append(action)
        searcher._decision_idx = rnd
        heldout = {c030.action_key(action): {} for action in unique}
        heldout_timing = 0.0
        for salt in SELECTION_SALTS:
            for action in unique:
                score, elapsed, nodes = _score_action(searcher, state, player, rnd, action, salt)
                heldout[c030.action_key(action)][str(salt)] = {"score_hp": score, "elapsed_s": elapsed,
                                                              "nodes": nodes}
                heldout_timing += elapsed
        state_sha_after, state_rng_after = state_fingerprint(state)
        if state_sha_after != state_sha_before or int(state_rng_after) != int(state_rng_before):
            raise RuntimeError(f"source native state/RNG changed at {root['source_path']} r{rnd}")
        key = c030.action_key
        deltas = {name: {str(salt): heldout[key(action)][str(salt)]["score_hp"] -
                                         heldout[key(stock_ops)][str(salt)]["score_hp"]
                         for salt in SELECTION_SALTS}
                  for name, action in (("s1hp_h32", s1hp_ops), ("quiet_h16", quiet_ops))}
        groups_with_scores = []
        for i, group in enumerate(groups):
            groups_with_scores.append({**group, "s1hp_h32_score_hp": s1hp_scores[i],
                                       "quiet_h16_score_hp": quiet_scores[i],
                                       "is_s1hp_selected": i == s1hp_idx, "is_quiet_selected": i == quiet_idx})
        row = {**root, "c002_stock_ops": stock_ops, "c002_stock_menu_n": len(ordinary),
            "source_action_matches_reconstructed_c002": source_action_matches_c002,
            "c002_reconstruction_elapsed_s": c002_elapsed,
            "candidate_generation_elapsed_s": candidate_generation_elapsed,
            "selected_basic_demolitions": demos, "all_basic_demolition_scores": all_demo_scores,
            "candidate_groups_n": len(groups), "refund_required_groups_n": sum(g["requires_refund"] for g in groups),
            "no_refund_groups_n": sum(not g["requires_refund"] for g in groups),
            "candidate_groups_all_native_legal": True, "candidate_range": groups_with_scores,
            "selected_actions": {"s1hp_h32": s1hp_ops, "quiet_h16": quiet_ops},
            "selected_groups_require_refund": {"s1hp_h32": groups[s1hp_idx]["requires_refund"],
                                                "quiet_h16": groups[quiet_idx]["requires_refund"]},
            "selected_group_same": s1hp_ops == quiet_ops,
            "selected_same_demolition": int(s1hp_ops[0][1]) == int(quiet_ops[0][1]),
            "static_scores_hp": {"s1hp_h32_selected": s1hp_scores[s1hp_idx],
                                  "quiet_h16_selected": quiet_scores[quiet_idx]},
            "static_scoring_elapsed_s": {"s1hp_h32": s1hp_s, "quiet_h16": quiet_s},
            "independent_rescore_vs_c002_stock": deltas, "heldout_scores": heldout,
            "heldout_elapsed_s": heldout_timing, "critic_gamma": float(searcher.critic_leaf.gamma),
            "state_round": int(state.round_index), "state_sha256": state_sha_before,
            "state_rng_state": int(state_rng_before), "state_rng_unchanged": True,
            "state_fingerprint_unchanged": True}
        rows.append(row)
        print(f"[root] {len(rows)}/{len(selected)} {root['opponent']} seed={seed} P{player} r{rnd} "
              f"groups={len(groups)} unlock={row['refund_required_groups_n']} "
              f"same_demo={row['selected_same_demolition']} ΔH16={statistics.mean(deltas['quiet_h16'].values()):+.2f} "
              f"ΔS1={statistics.mean(deltas['s1hp_h32'].values()):+.2f}", flush=True)

    def _deltastats(subset: list[dict], method: str) -> dict:
        vals = [float(r["independent_rescore_vs_c002_stock"][method][str(s)])
                for r in subset for s in SELECTION_SALTS]
        root_means = [statistics.mean(float(r["independent_rescore_vs_c002_stock"][method][str(s)])
                                      for s in SELECTION_SALTS) for r in subset]
        return {"n_roots": len(subset), "n_root_salt_pairs": len(vals),
            "mean_delta_hp": statistics.mean(vals) if vals else None,
            "median_delta_hp": statistics.median(vals) if vals else None,
            "mean_per_root_delta_hp": statistics.mean(root_means) if root_means else None,
            "positive": sum(v > 0 for v in vals), "negative": sum(v < 0 for v in vals),
            "ties": sum(v == 0 for v in vals)}

    def _cohort_metrics(subset: list[dict]) -> dict:
        return {"n_roots": len(subset), "candidate_groups": sum(r["candidate_groups_n"] for r in subset),
            "candidate_groups_all_native_legal": sum(r["candidate_groups_n"] for r in subset),
            "mean_groups_per_root": statistics.mean(r["candidate_groups_n"] for r in subset) if subset else None,
            "refund_required_groups": sum(r["refund_required_groups_n"] for r in subset),
            "no_refund_groups": sum(r["no_refund_groups_n"] for r in subset),
            "same_selected_group_n": sum(r["selected_group_same"] for r in subset),
            "same_selected_demolition_n": sum(r["selected_same_demolition"] for r in subset),
            "selected_group_requires_refund": {method: sum(r["selected_groups_require_refund"][method] for r in subset)
                for method in ("s1hp_h32", "quiet_h16")},
            "timing_s": {"c002_reconstruction": sum(r["c002_reconstruction_elapsed_s"] for r in subset),
                "candidate_generation": sum(r["candidate_generation_elapsed_s"] for r in subset),
                "s1hp_h32_selection": sum(r["static_scoring_elapsed_s"]["s1hp_h32"] for r in subset),
                "quiet_h16_selection": sum(r["static_scoring_elapsed_s"]["quiet_h16"] for r in subset),
                "independent_rescore": sum(r["heldout_elapsed_s"] for r in subset)}}

    summary = {"n_frozen_pre_score_roots": len(selected), "n_evaluated": len(rows),
        "n_skipped_after_freeze": len(skipped), "one_root_per_source_game": True,
        "source_action_reconstruction_by_opponent": {opponent: {
            "n_frozen_and_reconstructed": sum(r["opponent"] == opponent for r in (rows + skipped)),
            "evaluated": sum(r["opponent"] == opponent for r in rows),
            "matches": sum(r["opponent"] == opponent and r["source_action_matches_reconstructed_c002"] for r in (rows + skipped)),
            "mismatches": sum(r["opponent"] == opponent and not r["source_action_matches_reconstructed_c002"] for r in (rows + skipped))}
            for opponent in ("champion", "runnerup")},
        "by_opponent": {}, "by_opponent_seat": {}, "by_opponent_refund_stratum": {},
        "overall": {method: _deltastats(rows, method) for method in ("s1hp_h32", "quiet_h16")},
        "selected_same_group_n": sum(r["selected_group_same"] for r in rows),
        "selected_same_demolition_n": sum(r["selected_same_demolition"] for r in rows),
        "selected_same_demolition_rate": sum(r["selected_same_demolition"] for r in rows) / len(rows) if rows else None,
        "cohort_metrics": _cohort_metrics(rows), "cohort_metrics_by_opponent": {},
        "cohort_metrics_by_opponent_seat": {}, "cohort_metrics_by_opponent_refund_stratum": {},
        "group_counts": {"mean": statistics.mean(r["candidate_groups_n"] for r in rows) if rows else None,
            "median": statistics.median(r["candidate_groups_n"] for r in rows) if rows else None,
            "total": sum(r["candidate_groups_n"] for r in rows),
            "refund_required": sum(r["refund_required_groups_n"] for r in rows),
            "no_refund_required": sum(r["no_refund_groups_n"] for r in rows)}}
    for opponent in ("champion", "runnerup"):
        subset = [r for r in rows if r["opponent"] == opponent]
        summary["by_opponent"][opponent] = {method: _deltastats(subset, method) for method in ("s1hp_h32", "quiet_h16")}
        summary["cohort_metrics_by_opponent"][opponent] = _cohort_metrics(subset)
        for seat in (0, 1):
            sub = [r for r in subset if int(r["player"]) == seat]
            summary["by_opponent_seat"][f"{opponent}/P{seat}"] = {method: _deltastats(sub, method)
                                                                    for method in ("s1hp_h32", "quiet_h16")}
            summary["cohort_metrics_by_opponent_seat"][f"{opponent}/P{seat}"] = _cohort_metrics(sub)
        for stratum in ("requires_refund", "no_refund_required"):
            sub = [r for r in subset if r["refund_stratum"] == stratum]
            summary["by_opponent_refund_stratum"][f"{opponent}/{stratum}"] = {method: _deltastats(sub, method)
                                                                              for method in ("s1hp_h32", "quiet_h16")}
            summary["cohort_metrics_by_opponent_refund_stratum"][f"{opponent}/{stratum}"] = _cohort_metrics(sub)
    output = {"sources": {"champion": {"directory": str(CHAMPION_DIR), "seeds": list(SEEDS["champion"]),
                                         "source_agent": "C002"},
        "runnerup": {"directory": str(RUNNERUP_DIR), "seeds": list(SEEDS["runnerup"]),
                     "source_agent": "C040-labeled C002 control; stock independently reconstructed with C002"}},
        "sampling": {"target_max": TARGET, "selected_n": len(selected), "one_per_source_game": True,
            "stratification": "opponent × seat × C030 refund-unlock availability; SHA-256 round robin",
            "selection_hash": "SHA-256 of opponent, seed, player, round, source log", "scores_used": False,
            "eligible_inventory_n": len(eligible)},
        "selection_and_scoring": {"c002_reconstruction": "C030 exact bridge search/menu, own source state; no expert proposal action used",
            "demolition_selector": "C030 S1HP/H32 BASIC demolition score; preserve a C002 stock BASIC downgrade first, then best remaining; max two",
            "candidate_range": "all cold/dry/full-list native-legal BASIC DOWNGRADE→BUILD groups over distinct highland cells for both selected demolitions",
            "s1hp": {"horizon": 32, "score": "score_cells_s1hp on each exact post-downgrade state"},
            "quiet": {"horizon": 16, "critic": "C002 G99", "method": "idle_rollout_values batched over the same full candidate range"},
            "tie_break": "selected demolition order, then build x, then build y",
            "rescore": {"method": "C030 score_action singleton candidate index 0", "rollouts": 64,
                "horizon": 16, "gamma": .99, "salts": list(SELECTION_SALTS),
                "comparison": "fixed S1HP and quiet selected groups vs reconstructed C002 stock action; no reselection"}},
        "summary": summary, "skipped": skipped, "roots": rows,
        "elapsed_s": time.perf_counter() - started}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "elapsed_s": output["elapsed_s"], "output": str(out_path)},
                     ensure_ascii=False, indent=2), flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    if not args.out.is_absolute():
        args.out = ROOT / args.out
    run(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
