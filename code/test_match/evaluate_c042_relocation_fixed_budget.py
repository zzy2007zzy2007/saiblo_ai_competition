#!/usr/bin/env python3
"""Equal-budget frozen C042 vs S1HP relocation proposals on audited C040 control roots."""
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
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import collect_c030_demolish_build_offline as c030  # noqa: E402
import evaluate_c042_tower_group_beam as c042  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402
from audit_external_paired import audit_arm  # noqa: E402
from audit_m52_actor_mirror import _audit_startup  # noqa: E402

SOURCE_DIR = ROOT / "match_results/ladder_logs/c002_c040_control_runnerup_8750300_20261211"
SOURCE_AUDIT = ROOT / "training_history/c042_relocation_fixed_budget_20261211/source_replay_audit.json"
SOURCE_LABEL = "az_bridge_ai_m52_c040_refund_quick"
OPPONENT_LABEL = "runnerup"
ACTOR_CKPT = ROOT / "training_history/ppo_v3_e3_long/iter0150.pt"
DATASET = ROOT / "training_history/c042_expert_tower_groups_20261210/formal"
CHECKPOINT = ROOT / "training_history/c042_tower_group_training_20261210/formal/proposal.pt"
ELIGIBILITY_CENSUS = ROOT / "training_history/c042_relocation_fixed_budget_20261211/relocation_root_eligibility.json"
EXPERIMENT_LOG = ROOT / "docs/experiment_log.md"
SELECTION_SALT = 16061
EVAL_SALTS = (16062, 16063)
MAX_ROOTS = 32


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _source_games() -> tuple[list[dict], dict]:
    experiment_text = EXPERIMENT_LOG.read_text(encoding="utf-8")
    start = experiment_text.find("## 2026-12-11 21:59:06 — c002_c040_control_runnerup_8750300_20261211")
    end = experiment_text.find("\n## ", start + 1) if start >= 0 else -1
    command_section = experiment_text[start:end if end >= 0 else None] if start >= 0 else ""
    if "AZAI_C040_REFUND_QUICK=0" not in command_section or "--jobs=8" not in command_section:
        raise RuntimeError("source experiment record does not confirm the C040 control flag off and 8-job paired source")
    source_audit = json.loads(SOURCE_AUDIT.read_text(encoding="utf-8"))
    expected = {(seed, seat) for seed in range(8750300, 8750308) for seat in (0, 1)}
    audited = {(int(g["seed"]), int(g["seat"])): g for g in source_audit.get("games", [])}
    if set(audited) != expected:
        raise RuntimeError(f"source replay audit must contain all 16 seed-seat games, got {len(audited)}")
    result = audit_arm(SOURCE_DIR, range(8750300, 8750308), SOURCE_LABEL, OPPONENT_LABEL)
    if not result["complete"] or result["valid_games"] != 16:
        raise RuntimeError(f"external native C040 source audit failed: {result['invalid'][:3]}")
    old_label = c027.LABEL
    c027.LABEL = SOURCE_LABEL
    games = []
    try:
        for seed in range(8750300, 8750308):
            for seat, suffix in ((0, ""), (1, "r")):
                path = SOURCE_DIR / f"{seed}{suffix}.log"
                audit = audited[(seed, seat)]
                if not audit.get("native_terminal_match") or _sha(path) != audit.get("source_sha256"):
                    raise RuntimeError(f"source log hash/terminal audit mismatch: {path}")
                game = c027._parse_game(path)
                if int(game["seed"]) != seed or int(game["player"]) != seat:
                    raise RuntimeError(f"source game identity mismatch: {path}")
                startup = audit.get("startup", {})
                stderr_path = ROOT / startup.get("stderr", "")
                _audit_startup(stderr_path, seed=seed, player=seat, actor=ACTOR_CKPT)
                game.update({"source_path": str(path.relative_to(ROOT)), "source_group": "c040_runnerup_control",
                             "opponent": "runnerup", "terminal_result": result["rows"]})
                games.append(game)
    finally:
        c027.LABEL = old_label
    return games, {"source_games": 16, "native_valid": result["valid_games"],
        "source_win_rows": result["wins"], "mean_hp_diff": result["mean_hp_diff"],
        "all_source_hashes_and_startup_wiring_verified": True,
        "command_record_confirms_refund_feature_off": True}


def _eligible_roots(games: list[dict]) -> tuple[list[dict], dict]:
    census = json.loads(ELIGIBILITY_CENSUS.read_text(encoding="utf-8"))
    games_by_key = {(int(g["seed"]), int(g["player"])): g for g in games}
    if set(games_by_key) != {(seed, seat) for seed in range(8750300, 8750308) for seat in (0, 1)}:
        raise RuntimeError("parsed C040 games do not contain exactly the 8×2 expected identities")
    if int(census.get("all", {}).get("eligible", -1)) != 5754 or len(census.get("rows", [])) != 16:
        raise RuntimeError("frozen eligibility census is incomplete or has unexpected cohort counts")
    selected_pool = []
    counts = Counter(census.get("all", {}))
    for game_row in census.get("rows", []):
        key = (int(game_row["seed"]), int(game_row["seat"]))
        game = games_by_key.get(key)
        if game is None:
            raise RuntimeError(f"eligibility census game is absent from source logs: {key}")
        if Path(game_row["source"]).name != game["path"].name:
            raise RuntimeError(f"eligibility census source path mismatch for {key}")
        player = int(game["player"])
        for eligible in game_row.get("eligible_roots", []):
            rnd = int(eligible["round"])
            logged = game["actions"].get((rnd, player))
            if logged is None or c030.source_family(logged) != eligible["stock_family"]:
                raise RuntimeError(f"frozen eligibility census stock mismatch at seed={key[0]} P{player} r{rnd}")
            row = {"source_path": game["source_path"], "seed": int(game["seed"]),
                "player": player, "round": rnd, "logged_ops": logged,
                "source_action_family": c030.source_family(logged),
                "has_unlock": bool(eligible["unlock"]), "has_already_legal": bool(eligible["already"]),
                "source_group": game["source_group"], "game": game["game"]}
            row["root_id"] = f"{game['game']}_p{player}_r{rnd}"
            for stratum, included in (("already_legal", row["has_already_legal"]), ("unlock", row["has_unlock"])):
                if included:
                    digest = hashlib.sha256(f"c042-relocation-v1|{row['root_id']}|{stratum}".encode()).hexdigest()
                    selected_pool.append({**row, "stratum": stratum, "selection_digest": digest})
    ordered = sorted(selected_pool, key=lambda r: (r["source_path"], r["stratum"], r["selection_digest"]))
    chosen_by_game_stratum = {}
    for row in ordered:
        chosen_by_game_stratum.setdefault((row["source_path"], row["stratum"]), row)
    chosen = sorted(chosen_by_game_stratum.values(), key=lambda r: (r["seed"], r["player"], r["round"], r["stratum"]))[:MAX_ROOTS]
    counts["eligibility_census_population"] = int(census["all"]["eligible"])
    counts["eligible_game_strata"] = len(selected_pool)
    counts["selected_roots"] = len(chosen)
    counts["selected_already_legal"] = sum(r["stratum"] == "already_legal" for r in chosen)
    counts["selected_unlock"] = sum(r["stratum"] == "unlock" for r in chosen)
    counts["source_terminal_outcomes_used_for_selection"] = 0
    counts["selection_digest_rule"] = "SHA256(c042-relocation-v1|root_id|stratum); minimum within source game/stratum"
    return chosen, dict(counts)


def _replay_root(row: dict, games_by_path: dict[str, dict]):
    game = games_by_path[row["source_path"]]
    states = [s for rnd, player, s in c027.replay_decisions(game["path"], row["seed"], {row["round"]})
              if int(rnd) == row["round"] and int(player) == row["player"]]
    if len(states) != 1:
        raise RuntimeError(f"expected one exact native root replay for {row['root_id']}, got {len(states)}")
    return game, states[0]


def _c042_build_candidates(model, device, state, player: int, demo: dict) -> list[dict]:
    down = [int(x) for x in demo["op"]]
    seq_id = c042.SEQUENCES.index((1, 0))
    extractor = c042.FeatureExtractor(max_actions=96)
    zeros = c042.np.zeros(96, dtype=c042.np.int8)
    context = c042.collector._decision_context(player)
    obs = extractor.encode_observation(state, player, zeros, context=context)
    board = c042.np.asarray(obs["board"], dtype=c042.np.float16)
    stats = c042.np.asarray(obs["stats"], dtype=c042.np.float16)
    root_mask, _ = c042.collector.masks_for_prefix(state, player, [])
    feat, statst, _logp, _classes, _top = c042._predict_sequences(model, board, stats, root_mask, device)
    ranked = c042._position_log_probs(model, feat, statst, seq_id, [down], state, player, 0, device)
    rows = []
    down_xy = tuple(int(x) for x in demo["tower_xy"])
    for logp, op, cell in ranked:
        xy = (int(cell[1]), int(cell[2]))
        if xy == down_xy:
            continue
        ops = [down, [int(x) for x in op]]
        check = c030.group_check(state, player, ops)
        if not check["valid"]:
            continue
        trial = state.clone()
        _result, accepted = trial._g.apply_operation_list(player, ops)
        if int(accepted) != len(ops):
            continue
        tower = trial.tower_at(*xy)
        if tower is None or int(tower.player) != player or int(tower.tower_type) != 0:
            continue
        rows.append({"ops": ops, "build_xy": list(xy), "c042_logp": float(logp),
                     "strict_group_check": check, "native_full_accept": int(accepted)})
    rows.sort(key=lambda r: (-r["c042_logp"], tuple(r["build_xy"])))
    return rows


def _arm_candidates(model, device, state, player: int, ordinary: list, stock_ops: list[list[int]]):
    generation_failure = None
    try:
        c030_actions, action_summary = c030.generate_actions(state, player, ordinary, stock_ops)
        demos = action_summary["selected_demolitions"]
    except RuntimeError as exc:
        if str(exc) != "candidate generation found no strict legal demolish+build group":
            raise
        generation_failure = str(exc)
        basics = [t for t in state.towers_of(player) if c030.tower_basic(t)]
        all_scores = c030.s1hp_demolition_scores(state, player, basics)
        stock_ids = {int(op[1]) for op in stock_ops if len(op) > 1 and int(op[0]) == 13 and
                     (lambda t: t is not None and c030.tower_basic(t))(state.tower_by_id(int(op[1])))}
        demos = [r for r in all_scores if int(r["tower_id"]) in stock_ids]
        for r in all_scores:
            if len(demos) >= 2:
                break
            if all(int(x["tower_id"]) != int(r["tower_id"]) for x in demos):
                demos.append(r)
        demos.sort(key=lambda r: (0 if int(r["tower_id"]) in stock_ids else 1, int(r["rank"])))
        c030_actions, action_summary = [], {"selected_demolitions": demos,
                                            "generation_failure": generation_failure}
    baseline = defaultdict(list)
    for action in c030_actions:
        if action["kind"] != "demolish_build":
            continue
        ops = [[int(v) for v in op] for op in action["ops"]]
        probe = state.clone()
        _result, accepted = probe._g.apply_operation_list(player, ops)
        if int(accepted) != 2:
            continue
        baseline[tuple(ops[0])].append({"ops": ops, "build_xy": list(ops[1][1:]),
            "s1hp_rank": int(action["metadata"]["build_s1hp_rank_after_demo"]),
            "s1hp_score": float(action["metadata"]["build_s1hp_delta_hp_after_demo"]),
            "strict_group_check": action["metadata"]["strict_legality"]})
    for key in baseline:
        baseline[key].sort(key=lambda r: (r["s1hp_rank"], tuple(r["build_xy"])))
    result = {"demos": demos, "summary": action_summary, "s1hp": [], "c042": [], "per_sale": []}
    for demo in demos:
        down = tuple(int(x) for x in demo["op"])
        s1 = baseline.get(down, [])
        learned_all = _c042_build_candidates(model, device, state, player, demo)
        learned = learned_all[:4]
        s1_count, c042_count = len(s1), len(learned_all)
        n = min(4, s1_count, c042_count)
        s1 = s1[:n]
        learned = learned[:n]
        shortfalls = []
        if not s1_count and not c042_count:
            shortfalls.append("both_empty")
        else:
            if s1_count < 4:
                shortfalls.append("s1hp_short")
            if c042_count < 4:
                shortfalls.append("c042_short")
        s1keys = {tuple((tuple(op) for op in r["ops"])) for r in s1}
        c042keys = {tuple((tuple(op) for op in r["ops"])) for r in learned}
        result["per_sale"].append({"demolition": list(down), "tower_xy": demo["tower_xy"],
            "s1hp_count_before_pairing": s1_count,
            "c042_count_before_pairing": len(learned_all),
            "matched_count": n, "s1hp_kept": s1, "c042_kept": learned,
            "overlap": len(s1keys & c042keys), "overlap_rate": len(s1keys & c042keys) / n if n else None,
            "shortfall_reasons": shortfalls})
        result["s1hp"].extend(s1)
        result["c042"].extend(learned)
    return result


def _score_selection(searcher, state, player: int, rnd: int, actions: list[dict]):
    cache, calls, elapsed, nodes = {}, 0, 0.0, 0
    for action in actions:
        key = c030.action_key(action["ops"])
        if key not in cache:
            score, sec, n = c030.score_action(searcher, state, player, rnd, action["ops"], SELECTION_SALT)
            cache[key] = score
            calls += 1
            elapsed += sec
            nodes += n
        action["selection_score_hp"] = float(cache[key])
    return cache, {"unique_scores": calls, "cache_hits": len(actions) - calls,
                   "elapsed_s": elapsed, "tree_nodes": nodes}


def _evaluate_root(row: dict, game: dict, state, bridge, model, device) -> dict:
    t0 = time.perf_counter()
    player, rnd, seed = int(row["player"]), int(row["round"]), int(row["seed"])
    root_fingerprint, root_engine_rng_state = c027.state_fingerprint(state)
    if not c030.group_check(state, player, row["logged_ops"])["valid"]:
        raise RuntimeError(f"frozen source stock action fails strict root legality at {row['root_id']}")
    actual_unlock, actual_already = c030._inventory_group_options(
        state, player, [t for t in state.towers_of(player) if c030.tower_basic(t)])
    expected_stratum = actual_unlock if row["stratum"] == "unlock" else actual_already
    if not expected_stratum:
        raise RuntimeError(f"frozen root census stratum failed recheck at {row['root_id']}")
    searcher, _, _ = bridge.build_engine(seed, player)
    if (int(searcher.horizon), int(searcher.rollouts_per_candidate)) != (16, 64):
        raise RuntimeError("root searcher is not frozen C002 N64/H16")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - .99) > 1e-10:
        raise RuntimeError("root searcher has no G99 critic")
    searcher._decision_idx = rnd
    stock_result = searcher.search(state, player, temperature=1e-6)
    ordinary = [c027._bundle_ops(b) for b in stock_result.bundles]
    stock_idx = int(stock_result.chosen_index)
    stock_ops = ordinary[stock_idx]
    if stock_ops != row["logged_ops"]:
        return {**row, "valid": False, "invalid_reason": "stock_replay_action_mismatch",
                "replayed_stock_ops": stock_ops, "logged_stock_ops": row["logged_ops"]}
    if int(searcher.rollout_seed) != 53:
        raise RuntimeError(f"actual source stock rollout seed mismatch: {searcher.rollout_seed}, expected 53")
    stock_score = float(searcher.last_scores[stock_idx])
    candidates = _arm_candidates(model, device, state, player, ordinary, stock_ops)
    if not candidates["s1hp"] and not candidates["c042"]:
        return {**row, "valid": False, "invalid_reason": "both_candidate_arms_empty",
                "stock_ops": stock_ops, "source_action_replayed": True,
                "candidate_detail": candidates, "elapsed_s": time.perf_counter() - t0}

    stock_action = {"ops": stock_ops, "kind": "stock"}
    s1_actions = [*candidates["s1hp"]]
    c042_actions = [*candidates["c042"]]
    all_select = [stock_action, *s1_actions, *c042_actions]
    _scores, selection_cost = _score_selection(searcher, state, player, rnd, all_select)
    stock_discovery_score = float(stock_action["selection_score_hp"])
    best_s1 = max(s1_actions, key=lambda a: (a["selection_score_hp"], -s1_actions.index(a))) if s1_actions else None
    best_c042 = max(c042_actions, key=lambda a: (a["selection_score_hp"], -c042_actions.index(a))) if c042_actions else None
    gated_s1 = best_s1 if best_s1 and best_s1["selection_score_hp"] > stock_action["selection_score_hp"] else stock_action
    gated_c042 = best_c042 if best_c042 and best_c042["selection_score_hp"] > stock_action["selection_score_hp"] else stock_action

    validation_cache = {}
    validation_cost = {"unique_scores": 0, "cache_hits": 0, "elapsed_s": 0.0, "tree_nodes": 0}
    def eval_action(action, salt):
        key = (c030.action_key(action["ops"]), int(salt))
        if key not in validation_cache:
            sc, sec, n = c030.score_action(searcher, state, player, rnd, action["ops"], salt)
            validation_cache[key] = float(sc)
            validation_cost["unique_scores"] += 1
            validation_cost["elapsed_s"] += sec
            validation_cost["tree_nodes"] += n
        else:
            validation_cost["cache_hits"] += 1
        return validation_cache[key]
    vals = {"stock": [], "s1hp_best_group": [], "c042_best_group": [], "s1hp_gated": [], "c042_gated": []}
    for salt in EVAL_SALTS:
        vals["stock"].append(eval_action(stock_action, salt))
        vals["s1hp_best_group"].append(eval_action(best_s1, salt) if best_s1 else None)
        vals["c042_best_group"].append(eval_action(best_c042, salt) if best_c042 else None)
        vals["s1hp_gated"].append(eval_action(gated_s1, salt))
        vals["c042_gated"].append(eval_action(gated_c042, salt))
    def paired(name):
        values = vals[name]
        return (sum(float(v) - float(s) for v, s in zip(values, vals["stock"])) / len(EVAL_SALTS)
                if all(v is not None for v in values) else None)
    if c027.state_fingerprint(state) != (root_fingerprint, root_engine_rng_state):
        raise RuntimeError("offline scoring mutated the frozen native root state")
    result = {**row, "valid": True, "source_action_replayed": True,
        "root_state_fingerprint": root_fingerprint,
        "root_engine_rng_state": root_engine_rng_state,
        "stock_ops": stock_ops, "stock_original_menu_index": stock_idx,
        "stock_original_menu_score_hp": stock_score,
        "stock_discovery_salt_score_hp": stock_discovery_score,
        "rollout_seed_original": int(searcher.rollout_seed), "decision_index": rnd,
        "candidate_summary": candidates["summary"], "selected_demolitions": candidates["demos"],
        "per_sale_pairing": candidates["per_sale"],
        "s1hp_candidates": s1_actions, "c042_candidates": c042_actions,
        "s1hp_best_group_discovery": best_s1, "c042_best_group_discovery": best_c042,
        "s1hp_gate_used_group": bool(gated_s1 is best_s1), "c042_gate_used_group": bool(gated_c042 is best_c042),
        "discovery_stock_gate": "use arm best group iff its salt16061 score is strictly above actual C002 stock; otherwise stock",
        "selection_salt": SELECTION_SALT, "validation_salts": list(EVAL_SALTS),
        "selection_scores": {"stock": stock_action["selection_score_hp"],
            "s1hp_best_group": best_s1["selection_score_hp"] if best_s1 else None,
            "c042_best_group": best_c042["selection_score_hp"] if best_c042 else None},
        "validation_scores_hp": vals,
        "independent_mean_delta_vs_stock_hp": {"s1hp_best_group": paired("s1hp_best_group"),
            "c042_best_group": paired("c042_best_group"), "s1hp_gated": paired("s1hp_gated"),
            "c042_gated": paired("c042_gated")},
        "s1hp_vs_c042_best_group_delta_hp": (sum(float(a)-float(b) for a,b in zip(vals["c042_best_group"], vals["s1hp_best_group"])) / len(EVAL_SALTS)
            if best_s1 and best_c042 else None),
        "scoring_cost": {"discovery": selection_cost, "validation": validation_cost},
        "elapsed_s": time.perf_counter() - t0}
    return result


def _summarize(rows: list[dict]) -> dict:
    valid = [r for r in rows if r.get("valid")]
    metrics = ("s1hp_best_group", "c042_best_group", "s1hp_gated", "c042_gated")
    out = {"roots": len(rows), "valid": len(valid), "invalid": len(rows)-len(valid),
           "mean_delta_vs_stock_hp": {}, "positive_tie_negative": {},
           "stock_gate_rejections": {"s1hp": sum(not r.get("s1hp_gate_used_group", False) for r in valid),
                                     "c042": sum(not r.get("c042_gate_used_group", False) for r in valid)},
           "same_discovery_group_n": sum(bool(r.get("s1hp_best_group_discovery") and r.get("c042_best_group_discovery") and
                r["s1hp_best_group_discovery"]["ops"] == r["c042_best_group_discovery"]["ops"]) for r in valid)}
    for key in metrics:
        values = [float(r["independent_mean_delta_vs_stock_hp"][key]) for r in valid
                  if r.get("independent_mean_delta_vs_stock_hp", {}).get(key) is not None]
        out["mean_delta_vs_stock_hp"][key] = sum(values)/len(values) if values else None
        out["positive_tie_negative"][key] = [sum(v>0 for v in values),sum(v==0 for v in values),sum(v<0 for v in values)]
    pair_values = [float(r["s1hp_vs_c042_best_group_delta_hp"]) for r in valid
                   if r.get("s1hp_vs_c042_best_group_delta_hp") is not None]
    out["c042_minus_s1hp_best_group_hp"] = {"n": len(pair_values),
        "mean": sum(pair_values)/len(pair_values) if pair_values else None,
        "positive_tie_negative": [sum(v>0 for v in pair_values),sum(v==0 for v in pair_values),sum(v<0 for v in pair_values)]}
    by_seed = {}
    for seed in sorted({int(r["seed"]) for r in valid}):
        subset = [r for r in valid if int(r["seed"]) == seed]
        by_seed[str(seed)] = {key: sum(float(r["independent_mean_delta_vs_stock_hp"][key])
                                         for r in subset if r["independent_mean_delta_vs_stock_hp"].get(key) is not None) /
                              max(1, sum(r["independent_mean_delta_vs_stock_hp"].get(key) is not None for r in subset))
                              for key in ("s1hp_best_group", "c042_best_group", "s1hp_gated", "c042_gated")}
    out["by_seed"] = by_seed
    valid_all = valid
    out["by_stratum"] = {stratum: _summarize_basic([r for r in valid_all if r["stratum"] == stratum])
                         for stratum in ("already_legal", "unlock")}
    out["by_seat"] = {str(seat): _summarize_basic([r for r in valid_all if int(r["player"]) == seat])
                       for seat in (0, 1)}
    out["by_stratum_and_seat"] = {f"{stratum}/P{seat}": _summarize_basic(
        [r for r in valid_all if r["stratum"] == stratum and int(r["player"]) == seat])
        for stratum in ("already_legal", "unlock") for seat in (0, 1)}
    out["mean_root_elapsed_s"] = sum(float(r.get("elapsed_s", 0)) for r in valid)/len(valid) if valid else None
    return out


def _summarize_basic(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for key in ("s1hp_best_group", "c042_best_group", "s1hp_gated", "c042_gated"):
        values = [float(r["independent_mean_delta_vs_stock_hp"][key]) for r in rows
                  if r.get("independent_mean_delta_vs_stock_hp", {}).get(key) is not None]
        out[key] = {"n": len(values), "mean_delta_vs_stock_hp": sum(values)/len(values) if values else None,
                    "positive_tie_negative": [sum(x>0 for x in values),sum(x==0 for x in values),sum(x<0 for x in values)]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke limit after deterministic selection")
    args = ap.parse_args()
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "AZAI_S1HP_TOPK": "24", "AZAI_POSPIN_PPO_HOLD": "1",
        "AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD": "0", "AZAI_C040_REFUND_QUICK": "0"})
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # evaluate_c042_tower_group_beam intentionally disables this for its separate experiment;
    # restore the source deployment prescreen before constructing the C002 bridge.
    os.environ["AZAI_S1HP_TOPK"] = "24"
    try:
        import my_ai.az_intent.light_s1hp as light_s1hp
        light_s1hp.TOPK_DEFAULT = 24
    except ImportError:
        pass
    device = torch.device("cpu")
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    if int(ckpt.get("epoch", -1)) != 8:
        raise RuntimeError(f"expected C042 epoch 8 checkpoint, got {ckpt.get('epoch')}")
    model = c042.ExpertTowerGroups().to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    games, source_audit = _source_games()
    selected, inventory = _eligible_roots(games)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        selected = selected[:args.limit]
    if not selected:
        raise RuntimeError("no eligible fixed-hash roots")
    # Reset the live S1HP prescreen after C042 import, and bind its already-imported default explicitly.
    os.environ["AZAI_S1HP_TOPK"] = "24"
    bridge, _torch = c030.setup_bridge()
    by_path = {g["source_path"]: g for g in games}
    rows = []
    started = time.perf_counter()
    for i, root in enumerate(selected, 1):
        game, state = _replay_root(root, by_path)
        try:
            row = _evaluate_root(root, game, state, bridge, model, device)
        except Exception as exc:
            row = {**root, "valid": False, "invalid_reason": f"{type(exc).__name__}:{exc}"}
            raise
        rows.append(row)
        print(f"[relocation] {i}/{len(selected)} seed={root['seed']} P{root['player']} r{root['round']} "
              f"stratum={root['stratum']} stock={row.get('stock_ops')} "
              f"S1HPn={len(row.get('s1hp_candidates', []))} C042n={len(row.get('c042_candidates', []))} "
              f"delta S1HP={row.get('independent_mean_delta_vs_stock_hp', {}).get('s1hp_best_group')} "
              f"C042={row.get('independent_mean_delta_vs_stock_hp', {}).get('c042_best_group')}", flush=True)
    output = args.out if args.out.is_absolute() else ROOT / args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"source_directory": str(SOURCE_DIR), "source_audit": str(SOURCE_AUDIT),
        "source_validation": source_audit, "inventory": inventory,
        "selection_rule": "per source game and stratum, smallest fixed SHA256 digest; one already-legal and one unlock root when available; outcome and Q excluded",
        "dataset": str(DATASET), "checkpoint": str(CHECKPOINT), "checkpoint_sha256": _sha(CHECKPOINT),
        "checkpoint_epoch": int(ckpt["epoch"]), "feature_precision": "C042 FeatureExtractor fp16 board/stats then frozen evaluator fp32",
        "source_build_prescreen": "S1HP ant-density top-24 restored before C002 bridge construction",
        "rollout": {"N":64,"H":16,"gamma":0.99,"critic":"G99 tierandom iter0050","hp_scale":1.0,
                    "selection_salt":SELECTION_SALT,"evaluation_salts":list(EVAL_SALTS),"cpu_threads":1},
        "candidate_policy": "shared C030 selected BASIC demolitions; top min(4, S1HP count, C042 count) per sale; strict group_check and native full-list acceptance; exclude same-cell rebuild",
        "n_roots":len(rows),"elapsed_s":time.perf_counter()-started,
        "summary":_summarize(rows), "roots":rows}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="roots"}|{"output":str(output)},ensure_ascii=False,indent=2),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
