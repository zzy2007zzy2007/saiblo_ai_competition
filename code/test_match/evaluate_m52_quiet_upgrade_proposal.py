#!/usr/bin/env python3
"""Offline comparison of PPO-class vs quiet-value upgrade proposals on frozen roots."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game",
           ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import audit_c050_sniper_trajectory as trajectory  # noqa: E402
import c032_lightning_timing as c032  # noqa: E402
import collect_c030_demolish_build_offline as c030  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402
from replay_adaptive_decisions import replay_decisions  # noqa: E402

SOURCE_AUDIT = ROOT / "training_history/c042_relocation_fixed_budget_20261211/source_replay_audit.json"
CHAMPION_AUDIT = ROOT / "training_history/m52_quiet_upgrade_proposal_20261212/champion_source_replay_audit.json"
PREFLIGHT = ROOT / "training_history/m52_quiet_upgrade_proposal_20261212/native_opportunity_preflight.json"
QUIET_QUICK = ROOT / "training_history/c050_quick_trigger_20261212/quiet_transfer_22.json"
C040_DIR = ROOT / "match_results/ladder_logs/c002_c040_control_runnerup_8750300_20261211"
C040_ACTOR = "az_bridge_ai_m52_c040_refund_quick"
M52_ACTOR = "az_bridge_ai_m52_criticleaf"
SALTS = (17411, 17412, 17413)
PHASES = ((0, 159, "0-159"), (160, 319, "160-319"), (320, 511, "320-511"))
SELECTION_NAMESPACE = "m52-quiet-upgrade-v1"


def _phase(rnd: int) -> str:
    for lo, hi, name in PHASES:
        if lo <= int(rnd) <= hi:
            return name
    raise ValueError(f"round outside experiment horizon: {rnd}")


def _path_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _result_labels(path: Path) -> dict:
    fields = trajectory._result_fields(path)
    p0, p1 = fields.get("p0"), fields.get("p1")
    if not p0 or not p1:
        raise ValueError(f"missing actor labels in {path}")
    return {**fields, "p0": p0, "p1": p1}


def _c040_games(audit: dict, seeds: tuple[int, ...]) -> list[dict]:
    recorded = {}
    for row in audit.get("games", []):
        rel = str(row.get("source", "")).replace("/", "\\").casefold()
        recorded[Path(rel).name] = row
    games = []
    for seed in seeds:
        for suffix, expected_seat in (("", 0), ("r", 1)):
            path = C040_DIR / f"{seed}{suffix}.log"
            report = recorded.get(path.name.casefold())
            if report is None or not report.get("native_terminal_match"):
                raise ValueError(f"C040 native source audit missing/invalid for {path}")
            digest = _path_hash(path)
            if digest != report.get("source_sha256"):
                raise ValueError(f"C040 source hash mismatch for {path}")
            labels = _result_labels(path)
            actor_seat = 0 if labels["p0"] == C040_ACTOR else 1 if labels["p1"] == C040_ACTOR else -1
            if actor_seat != expected_seat:
                raise ValueError(f"C040 expected actor P{expected_seat}, got P{actor_seat} in {path}")
            games.append({"path": path, "source_path": str(path.relative_to(ROOT)), "seed": seed,
                "player": actor_seat, "opponent": "runnerup", "opponent_label": "runnerup",
                "actor_label": C040_ACTOR, "source_group": "c040_control", "source_sha256": digest,
                "source_audit": report})
    return games


def _champion_games(seeds: tuple[int, ...]) -> list[dict]:
    audit = json.loads(CHAMPION_AUDIT.read_text(encoding="utf-8"))
    audited = {(int(r["seed"]), int(r["seat"])): r for r in audit.get("games", [])}
    matches = [g for g in c032._games() if g.get("opponent") == "champion" and int(g["seed"]) in seeds]
    by_id = {(int(g["seed"]), int(g["player"])): g for g in matches}
    out = []
    for seed in seeds:
        for seat in (0, 1):
            game = by_id.get((seed, seat))
            if game is None:
                raise ValueError(f"missing champion C002 source game seed={seed} seat={seat}")
            labels = _result_labels(Path(game["path"]))
            actor = labels[f"p{seat}"]
            if not actor.startswith("az_bridge_ai_m52"):
                raise ValueError(f"champion source actor label mismatch: {labels}")
            audit_row = audited.get((seed, seat))
            if audit_row is None or not audit_row.get("terminal_native_match"):
                raise ValueError(f"champion native source audit missing for seed={seed} seat={seat}")
            digest = _path_hash(Path(game["path"]))
            if digest != audit_row.get("source_sha256"):
                raise ValueError(f"champion source hash mismatch at {game['path']}")
            game.update({"path": Path(game["path"]), "actor_label": actor,
                "opponent_label": labels[f"p{1-seat}"], "source_sha256": digest,
                "source_audit": audit_row})
            out.append(game)
    return out


def _strict_replay(game: dict) -> tuple[dict, dict[int, dict[int, list[list[int]]]]]:
    path, seed, actor_seat = Path(game["path"]), int(game["seed"]), int(game["player"])
    labels = _result_labels(path)
    if labels[f"p{actor_seat}"] != game["actor_label"]:
        raise ValueError(f"source actor changed in {path}")
    other_label = labels[f"p{1-actor_seat}"]
    native = trajectory.read_engine_result(path, seed, actor_seat, game["actor_label"], other_label)
    actions = trajectory._parse_actions(path)
    rounds = int(labels["rounds"])
    if sorted(actions) != list(range(rounds)) or any(set(actions[r]) != {0, 1} for r in range(rounds)):
        raise ValueError(f"incomplete two-seat trace in {path}")
    from my_ai.az_intent.game_state_facade import GameStateFacade
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    for rnd in range(rounds):
        if state.terminal or int(state.round_index) != rnd:
            raise ValueError(f"native round replay drift in {path} at r{rnd}")
        for player in (0, 1):
            ops = actions[rnd][player]
            if not all(state._g.can_apply_cold(player, op, ops[:i]) for i, op in enumerate(ops)):
                raise ValueError(f"native cold rejected the source action in {path} at r{rnd} P{player}")
            _, accepted = state._g.apply_operation_list(player, ops)
            if int(accepted) != len(ops):
                raise ValueError(f"native apply rejected the source action in {path} at r{rnd} P{player}")
            state._cache.clear()
        state.advance_round()
    hp = [int(x) for x in (state.bases[0].hp, state.bases[1].hp)]
    logged_hp = [int(x) for x in labels["base_hp"].split(",")]
    if not state.terminal or hp != logged_hp or state.winner is None or int(state.winner) != int(labels["engine_winner"]):
        raise ValueError(f"native terminal replay mismatch for {path}: hp={hp}/{logged_hp}")
    return {"native_result": native, "rounds": rounds, "winner": int(state.winner),
            "base_hp": hp}, actions


def _direct_upgrade_ops(state, player: int) -> list[dict]:
    from SDK.utils.constants import OperationType, TOWER_UPGRADE_TREE
    from my_ai.az_intent import ppo_v3_pos as P

    rows = []
    for tower in state.towers_of(int(player)):
        for target in TOWER_UPGRADE_TREE.get(tower.tower_type, ()):
            target = int(target)
            triple = [int(OperationType.UPGRADE_TOWER), int(tower.tower_id), target]
            if not state._g.can_apply_cold(int(player), triple, []):
                continue
            probe = state.clone()
            _ret, accepted = probe._g.apply_operation_list(int(player), [triple])
            if int(accepted) != 1:
                raise ValueError(f"direct upgrade cold-legal but full-list rejected: {triple}")
            rows.append({"class": P.tower_type_to_class().get(target), "operation": triple,
                "tower_type_before": int(tower.tower_type), "target_type": target,
                "tower_id": int(tower.tower_id)})
    return rows


def _eligible_classes(searcher, state, player: int, direct: list[dict]) -> tuple[dict, list[dict]]:
    from my_ai.az_intent import ppo_v3_pos as P

    probs = searcher.candidate_fn.class_probs(state, int(player))
    direct_classes = sorted({int(row["class"]) for row in direct if row["class"] is not None})
    rows, unavailable = [], []
    for cls in direct_classes:
        pos = P._pos_catalog(state, int(player), cls)
        if pos is None:
            unavailable.append({"class": cls, "reason": "production catalog returned no candidate"})
            continue
        op = [int(x) for x in pos]
        matches = [r for r in direct if int(r["class"]) == cls and r["operation"] == op]
        if len(matches) != 1:
            raise ValueError(f"catalog class {cls} op does not uniquely match a direct legal edge: {op}")
        if cls not in probs:
            raise ValueError(f"direct upgrade class {cls} missing from actor class probabilities")
        rows.append({**matches[0], "class_probability": float(probs[cls]), "candidate": op})
    rows.sort(key=lambda row: tuple(row["candidate"]))
    return {str(int(k)): float(v) for k, v in probs.items()}, rows


def _select_roots(games: list[dict], excluded: set[tuple[int, int, int]],
                  limit_roots: int | None, limit_games: int | None) -> tuple[list[dict], dict]:
    from my_ai.az_intent.game_state_facade import GameStateFacade

    game_list = games[:limit_games] if limit_games is not None else games
    eligible, inventory = [], []
    for game in game_list:
        trace, actions = _strict_replay(game)
        own = int(game["player"])
        own_rounds = {int(r) for r, sides in actions.items() if own in sides}
        decision_states = {(int(r), int(p)): s for r, p, s in replay_decisions(
            Path(game["path"]), int(game["seed"]), own_rounds) if int(p) == own}
        for rnd in sorted(own_rounds):
            if (int(game["seed"]), own, rnd) in excluded:
                continue
            state = decision_states.get((rnd, own))
            if state is None:
                raise ValueError(f"missing actor root {game['source_path']} r{rnd} P{own}")
            direct = _direct_upgrade_ops(state, own)
            if not direct:
                continue
            phase = _phase(rnd)
            token = f"{game['opponent']}|{game['seed']}|{own}|{rnd}"
            digest = hashlib.sha256(f"{SELECTION_NAMESPACE}|{token}".encode("utf-8")).hexdigest()
            eligible.append({"source_path": game["source_path"], "source_group": game["source_group"],
                "opponent": game["opponent"], "seed": int(game["seed"]), "seat": own,
                "round": rnd, "phase": phase, "selection_sha256": digest,
                "direct_legal_upgrade_edges": direct, "logged_action": actions[rnd][own],
                "native_replay_summary": trace})
        inventory.append({"source_path": game["source_path"], "seed": int(game["seed"]),
            "seat": own, "opponent": game["opponent"], "native_replay_valid": True,
            "eligible_by_phase": {phase: sum(r["source_path"] == game["source_path"] and r["phase"] == phase for r in eligible)
                                  for phase in (p[2] for p in PHASES)}})
        print(f"[inventory] {game['source_path']} eligible={sum(x['source_path']==game['source_path'] for x in eligible)}",
              flush=True)
    groups: dict[tuple[str, int, int, str], list[dict]] = defaultdict(list)
    for row in eligible:
        groups[(row["opponent"], int(row["seed"]), int(row["seat"]), row["phase"])].append(row)
    selected = [min(rows, key=lambda r: r["selection_sha256"]) for rows in groups.values()]
    selected.sort(key=lambda r: (r["opponent"], r["source_path"], r["phase"]))
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    expected = {(str(r["opponent"]), int(r["seed"]), int(r["seat"]), int(r["round"]), str(r["stage"])):
        str(r["digest"]) for r in preflight.get("selection", [])}
    actual = {(str(r["opponent"]), int(r["seed"]), int(r["seat"]), int(r["round"]), str(r["phase"])):
        str(r["selection_sha256"]) for r in selected}
    if limit_games is None and actual != expected:
        raise ValueError(f"selected roots differ from independent preregistered preflight: missing={set(expected)-set(actual)} extra={set(actual)-set(expected)}")
    if limit_games is not None:
        selected_paths = {str(g["source_path"]).replace("/", "\\").casefold() for g in game_list}
        expected_subset = {}
        for r in preflight.get("selection", []):
            k = (str(r["opponent"]), int(r["seed"]), int(r["seat"]), int(r["round"]), str(r["stage"]))
            if str(r.get("source", "")).replace("/", "\\").casefold() in selected_paths:
                expected_subset[k] = str(r["digest"])
        if any(expected_subset.get(k) != v for k, v in actual.items()):
            raise ValueError(f"smoke-selected roots do not match preregistered preflight: actual={actual} expected={expected_subset}")
    if limit_roots is not None:
        selected = selected[:limit_roots]
    counts = {"games_used": len(game_list), "eligible_roots": len(eligible),
        "selected_roots": len(selected), "excluded_prior_quick_roots": len(excluded),
        "selection_rule": "minimum SHA256(m52-quiet-upgrade-v1|opponent|seed|seat|round) per source game and phase",
        "eligible_denominators": {opp: {phase: sum(r["opponent"] == opp and r["phase"] == phase for r in eligible)
            for phase in (p[2] for p in PHASES)} for opp in ("runnerup", "champion")}}
    return selected, {"inventory": inventory, "eligible": eligible, "counts": counts}


def _evaluate_root(root: dict, game_by_path: dict[str, dict], bridge) -> dict:
    from my_ai.az_intent import ppo_v3_pos as P
    from SDK.utils.constants import OperationType
    from c002_branch_common import state_fingerprint

    game = game_by_path[root["source_path"]]
    state = next((st for rnd, seat, st in replay_decisions(Path(game["path"]), int(game["seed"]), {int(root["round"])})
                  if int(rnd) == int(root["round"]) and int(seat) == int(root["seat"])), None)
    if state is None:
        raise RuntimeError(f"root replay missing {root['source_path']} r{root['round']} P{root['seat']}")
    player, rnd, seed = int(root["seat"]), int(root["round"]), int(root["seed"])
    fingerprint, rng_state = state_fingerprint(state)
    direct = root["direct_legal_upgrade_edges"]
    searcher, _, _ = bridge.build_engine(seed, player)
    if int(searcher.rollouts_per_candidate) != 64 or int(searcher.horizon) != 16:
        raise RuntimeError("quiet-upgrade scorer is not C002 N64/H16")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - .99) > 1e-10:
        raise RuntimeError("quiet-upgrade scorer lacks G99 critic")
    searcher.rollout_seed = 53
    searcher._decision_idx = rnd
    stock_result = searcher.search(state.clone(), player, temperature=1e-6)
    stock_menu = [c027._bundle_ops(b) for b in stock_result.bundles]
    stock_scores = [float(s) for s in searcher.last_scores]
    stock_idx = int(stock_result.chosen_index)
    stock_action = stock_menu[stock_idx]
    if stock_action != root["logged_action"]:
        raise RuntimeError(f"C002 stock replay mismatch at {root['source_path']} r{rnd}: {stock_action} != {root['logged_action']}")

    class_probs, catalog_candidates = _eligible_classes(searcher, state, player, direct)
    # Both arms may append only novel actions; stock-menu duplicates remain logged but are not alternatives.
    duplicate_candidates = [row for row in catalog_candidates if [row["candidate"]] in stock_menu]
    candidates = [row for row in catalog_candidates if [row["candidate"]] not in stock_menu]
    candidate_ops = [row["candidate"] for row in candidates]
    if not candidate_ops:
        if state_fingerprint(state) != (fingerprint, rng_state):
            raise RuntimeError("root state mutated while collecting catalog candidates")
        return {"root_id": f"{Path(root['source_path']).stem}_p{player}_r{rnd}",
            "source_path": root["source_path"], "opponent": root["opponent"], "seed": seed,
            "seat": player, "round": rnd, "phase": root["phase"],
            "selection_sha256": root["selection_sha256"], "state_fingerprint_sha256": fingerprint,
            "engine_rng_state": rng_state, "logged_stock_action": root["logged_action"],
            "replayed_stock_action": stock_action, "original_stock_menu": stock_menu,
            "original_stock_menu_scores_seed53_hp": stock_scores, "stock_choice_index": stock_idx,
            "direct_legal_upgrade_edges": direct, "class_probabilities": class_probs,
            "catalog_candidates": catalog_candidates, "duplicate_candidates_already_in_stock_menu": duplicate_candidates,
            "upgrade_candidates": [], "candidate_count": 0,
            "proposal_status": "no novel catalog upgrade action; preregistered root retained, paired scoring skipped",
            "ppo_class_choice": None, "quiet": {"gate_margin_gt_zero": False,
                "reason": "no novel upgrade candidate", "gated_action": stock_action},
            "salt_scores": {}, "ppo_class_mean_delta_hp": None,
            "quiet_best_mean_delta_hp": None, "quiet_gated_mean_delta_hp": 0.0,
            "candidate_cost": {"ppo_candidate_N64": 0, "quiet_batch_candidates": 0,
                "quiet_horizon": 16, "independent_salt_score_calls": 0}}
    actor_choice = min(candidates, key=lambda row: (-float(row["class_probability"]), tuple(row["candidate"])))

    action_keys = []
    for action in stock_menu + [[op] for op in candidate_ops]:
        key = tuple(tuple(int(v) for v in op) for op in action)
        if key not in action_keys:
            action_keys.append(key)
    quiet_t0 = time.perf_counter()
    quiet_values = np.asarray(searcher.idle_rollout_values(state, player, action_keys, horizon=16), dtype=np.float64)
    quiet_s = time.perf_counter() - quiet_t0
    if quiet_values.shape != (len(action_keys),) or not np.isfinite(quiet_values).all():
        raise RuntimeError("idle H16 quiet values invalid")
    quiet_map = {key: float(q) for key, q in zip(action_keys, quiet_values)}
    menu_quiet_best = max(quiet_map[tuple(tuple(int(v) for v in op) for op in action)] for action in stock_menu)
    quiet_choice = min(candidates, key=lambda row: (-quiet_map[((tuple(row["candidate"])),)],
                                                     tuple(row["candidate"])))
    quiet_candidate_key = (tuple(quiet_choice["candidate"]),)
    quiet_candidate_value = quiet_map[quiet_candidate_key]
    margin = quiet_candidate_value - menu_quiet_best
    gate = margin > 0.0

    if state_fingerprint(state) != (fingerprint, rng_state):
        raise RuntimeError("root state mutated during stock or idle value computation")
    ordinary_best_quiet_action = max(stock_menu, key=lambda action: (quiet_map[tuple(tuple(int(v) for v in op) for op in action)],
                                                                    tuple(tuple(int(v) for v in op) for op in action)))
    selected_actions = {"stock": stock_action, "ppo_class": [actor_choice["candidate"]],
                        "quiet_best_upgrade": [quiet_choice["candidate"]],
                        "quiet_gated": ([quiet_choice["candidate"]] if gate else stock_action)}
    unique_selected = {}
    for name, action in selected_actions.items():
        unique_selected.setdefault(tuple(tuple(int(v) for v in op) for op in action), []).append(name)
    searcher._decision_idx = rnd
    paired = {}
    for salt in SALTS:
        score_cache, timings = {}, {}
        for action_key, names in unique_selected.items():
            ops = [list(op) for op in action_key]
            val, elapsed, nodes = c030.score_action(searcher, state, player, rnd, ops, salt,
                                                     lightweight_menu=True)
            score_cache[action_key] = float(val)
            timings["|".join(names)] = {"elapsed_s": elapsed, "nodes": nodes}
        base = score_cache[tuple(tuple(int(v) for v in op) for op in stock_action)]
        vals = {}
        for name, action in selected_actions.items():
            key = tuple(tuple(int(v) for v in op) for op in action)
            vals[name] = {"action": action, "score_hp": score_cache[key],
                          "delta_vs_stock_hp": score_cache[key] - base,
                          "delta_positive": score_cache[key] > base,
                          "common_random_candidate_index": 0,
                          "cache_shared_actions": names_for_action(unique_selected, key)}
        paired[str(salt)] = {"actions": vals, "score_calls_unique": len(score_cache), "timings": timings}
    if state_fingerprint(state) != (fingerprint, rng_state):
        raise RuntimeError("root state mutated by N64 salt rescoring")
    return {"root_id": f"{Path(root['source_path']).stem}_p{player}_r{rnd}",
        "source_path": root["source_path"], "opponent": root["opponent"], "seed": seed,
        "seat": player, "round": rnd, "phase": root["phase"], "selection_sha256": root["selection_sha256"],
        "state_fingerprint_sha256": fingerprint, "engine_rng_state": rng_state,
        "logged_stock_action": root["logged_action"], "replayed_stock_action": stock_action,
        "original_stock_menu": stock_menu, "original_stock_menu_scores_seed53_hp": stock_scores,
        "stock_choice_index": stock_idx, "stock_choice_score_seed53_hp": stock_scores[stock_idx],
        "direct_legal_upgrade_edges": direct, "class_probabilities": class_probs,
        "catalog_candidates": catalog_candidates,
        "duplicate_candidates_already_in_stock_menu": duplicate_candidates,
        "upgrade_candidates": candidates, "candidate_count": len(candidates),
        "original_menu_membership": {str(i): False for i, _row in enumerate(candidates)},
        "ppo_class_choice": {"candidate": actor_choice["candidate"],
            "class": actor_choice["class"], "class_probability": actor_choice["class_probability"]},
        "quiet": {"horizon": 16, "candidate_values_by_action": {
            json.dumps([list(op) for op in key], separators=(",", ":")): val for key, val in quiet_map.items()},
            "best_existing_menu_value": menu_quiet_best, "best_upgrade_candidate": quiet_choice["candidate"],
            "best_upgrade_value": quiet_candidate_value, "margin_over_menu": margin,
            "gate_margin_gt_zero": gate, "gated_action": selected_actions["quiet_gated"],
            "quiet_batch_wall_s": quiet_s, "batch_candidates": len(action_keys),
            "best_existing_menu_action": ordinary_best_quiet_action},
        "salt_scores": paired, "salts": list(SALTS),
        "ppo_class_mean_delta_hp": float(np.mean([paired[str(s)]["actions"]["ppo_class"]["delta_vs_stock_hp"] for s in SALTS])),
        "quiet_best_mean_delta_hp": float(np.mean([paired[str(s)]["actions"]["quiet_best_upgrade"]["delta_vs_stock_hp"] for s in SALTS])),
        "quiet_gated_mean_delta_hp": float(np.mean([paired[str(s)]["actions"]["quiet_gated"]["delta_vs_stock_hp"] for s in SALTS])),
        "candidate_cost": {"ppo_candidate_N64": 64, "quiet_batch_candidates": len(action_keys),
            "quiet_horizon": 16, "independent_salt_score_calls": sum(paired[str(s)]["score_calls_unique"] for s in SALTS)}}


def names_for_action(unique_actions, key):
    return next(names for act, names in unique_actions.items() if act == key)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit-roots", type=int, default=None, help="smoke cap after deterministic selection")
    ap.add_argument("--limit-source-games", type=int, default=None, help="smoke cap before inventory")
    args = ap.parse_args()
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "", "AZAI_PPO_V3_POS_RERANK": "0",
        "AZAI_PPO_V3_CATALOG_TIEBREAK": "first", "AZAI_S1HP_TOPK": "24",
        "AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD": "0"})
    for key in tuple(os.environ):
        if key.startswith("AZAI_ORACLE_"):
            os.environ.pop(key, None)
    os.environ["AZAI_ORACLE_PLACEBO"] = "0"
    quick_rows = json.loads(QUIET_QUICK.read_text(encoding="utf-8"))["rows"]
    excluded = {(int(r["seed"]), int(r["seat"]), int(r["round"])) for r in quick_rows}
    c040_audit = json.loads(SOURCE_AUDIT.read_text(encoding="utf-8"))
    games = _c040_games(c040_audit, (8750300, 8750301, 8750302, 8750303))
    games += _champion_games((15, 20, 25, 30))
    games.sort(key=lambda g: (0 if g["opponent"] == "runnerup" else 1,
                              int(g["seed"]), int(g["player"]), str(g["source_path"])))
    if args.limit_source_games is None and len(games) != 16:
        raise ValueError(f"expected 16 complete frozen source logs, got {len(games)}")
    selected, inventory = _select_roots(games, excluded, args.limit_roots, args.limit_source_games)
    bridge, torch = c030.setup_bridge()
    torch.set_num_threads(1)
    game_by_path = {str(g["source_path"]): g for g in games}
    started = time.perf_counter()
    rows = []
    for ix, root in enumerate(selected, 1):
        row = _evaluate_root(root, game_by_path, bridge)
        rows.append(row)
        print(f"[quiet-upgrade] {ix}/{len(selected)} {row['opponent']} {row['root_id']} "
              f"candidates={row['candidate_count']} ppo={row['ppo_class_mean_delta_hp']:.3f} "
              f"quiet={row['quiet_best_mean_delta_hp']:.3f} gate={row['quiet']['gate_margin_gt_zero']}", flush=True)
    out = {"schema": "m52_quiet_upgrade_proposal_v1", "plan": "docs/plan_m52_quiet_upgrade_proposal_20261212.md",
        "scope": "offline scorer only; no matches or training", "selection": inventory,
        "source_games": [{k: g.get(k) for k in ("source_path", "seed", "player", "opponent", "source_sha256")}
                         for g in games],
        "config": {"N": 64, "H": 16, "gamma": .99, "hp_scale": 1.0,
            "salts": list(SALTS), "catalog": "P._pos_catalog class by class, rerank off, tie=first",
            "ppo_arm": "candidate with max existing actor class probability; tie lexicographic op tuple",
            "quiet_arm": "candidate with max idle_rollout_values H16; tie lexicographic op tuple",
            "quiet_gate": "activate only if best upgrade H16 value > best existing ordinary-menu H16 value; otherwise original stock action",
            "independent rescoring": "c030.score_action one action at a time, deduplicate within salt; every action occupies candidate index 0"},
        "root_count": len(rows), "rows": rows,
        "aggregate": {opp: {phase: {"n": sum(r["opponent"] == opp and r["phase"] == phase for r in rows),
            "scored_n": sum(r["opponent"] == opp and r["phase"] == phase and r["ppo_class_mean_delta_hp"] is not None for r in rows),
            "ppo_positive": sum(r["opponent"] == opp and r["phase"] == phase and r["ppo_class_mean_delta_hp"] is not None and r["ppo_class_mean_delta_hp"] > 0 for r in rows),
            "quiet_positive": sum(r["opponent"] == opp and r["phase"] == phase and r["quiet_best_mean_delta_hp"] is not None and r["quiet_best_mean_delta_hp"] > 0 for r in rows),
            "quiet_gate_active": sum(r["opponent"] == opp and r["phase"] == phase and r["quiet"]["gate_margin_gt_zero"] for r in rows),
            "paired_mean_quiet_minus_ppo_delta_hp": (float(np.mean([
                r["quiet_best_mean_delta_hp"] - r["ppo_class_mean_delta_hp"] for r in rows
                if r["opponent"] == opp and r["phase"] == phase and r["quiet_best_mean_delta_hp"] is not None
                and r["ppo_class_mean_delta_hp"] is not None])) if any(
                r["opponent"] == opp and r["phase"] == phase and r["quiet_best_mean_delta_hp"] is not None
                and r["ppo_class_mean_delta_hp"] is not None for r in rows) else None)}
            for phase in (p[2] for p in PHASES)} for opp in ("runnerup", "champion")},
        "elapsed_s": time.perf_counter()-started, "cpu_threads": 1,
        "smoke_limited": args.limit_roots is not None or args.limit_source_games is not None}
    out_path = args.out if args.out.is_absolute() else ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"root_count": len(rows), "eligible": inventory["counts"]["eligible_roots"],
        "aggregate": out["aggregate"], "elapsed_s": out["elapsed_s"], "output": str(out_path)},
        ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
