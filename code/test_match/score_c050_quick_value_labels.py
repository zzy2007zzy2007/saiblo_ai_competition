#!/usr/bin/env python3
"""Score frozen C050 BASIC->QUICK proposals against stock and catalog actions.

Scoring only: no model fitting and no matches are launched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
sys.path.insert(0, str(ROOT))
for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_c050_sniper_trajectory as replay  # noqa: E402
import collect_c030_demolish_build_offline as c030  # noqa: E402
import c002_quick_sniper_branches as c028  # noqa: E402
from c002_branch_common import state_fingerprint  # noqa: E402
from replay_adaptive_decisions import replay_decisions  # noqa: E402

DATA_DEFAULT = ROOT / "training_history/c050_quick_trigger_20261212/data.json"
SALTS = (17301, 17302, 17303)
QUICK_CLASS = 5
QUICK_TYPE = 2
UPGRADE = 12
M52_LABEL = "az_bridge_ai_m52_criticleaf"
RUNNERUP_LABEL = "runnerup"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _normal_path(value: str | Path) -> str:
    return str(Path(value).resolve()).casefold()


def _verify_sources(data: dict) -> dict:
    expected = data.get("source_hashes_sha256", {})
    if not expected:
        raise ValueError("input data lacks frozen source hashes")
    by_norm = {_normal_path(path): digest for path, digest in expected.items()}
    audit_path = Path(data["audit_path"])
    wanted: dict[str, str] = {}
    for g in data.get("games", []):
        path = Path(g["path"])
        wanted[_normal_path(path)] = str(path)
    wanted[_normal_path(audit_path)] = str(audit_path)
    verified, missing, mismatches = [], [], []
    for norm, display in wanted.items():
        expected_hash = by_norm.get(norm)
        path = Path(display)
        if expected_hash is None or not path.is_file():
            missing.append(display)
            continue
        actual = _sha256(path)
        row = {"path": display, "expected_sha256": expected_hash,
               "actual_sha256": actual, "matches": actual == expected_hash}
        verified.append(row)
        if actual != expected_hash:
            mismatches.append(row)
    if missing or mismatches:
        raise ValueError(f"frozen source hash verification failed: missing={missing}, mismatches={mismatches}")
    return {"verified_source_files": verified, "verified_count": len(verified),
            "all_c050_logs_and_audit_match_frozen_hashes": True}


def _full_accept(state, player: int, ops: list[list[int]]) -> int:
    probe = state.clone()
    _ret, accepted = probe._g.apply_operation_list(int(player),
        [[int(x) for x in op] for op in ops])
    return int(accepted)


def _validate_ops(state, player: int, ops: list[list[int]], what: str) -> dict:
    if not c030.group_check(state, int(player), ops)["valid"]:
        raise ValueError(f"strict sequential cold legality failed for {what}: {ops}")
    accepted = _full_accept(state, player, ops)
    if accepted != len(ops):
        raise ValueError(f"native full-list accepted {accepted}/{len(ops)} for {what}: {ops}")
    return {"strict_sequential_cold_legal": True,
            "native_full_list_accepted": accepted, "operation_count": len(ops)}


def _catalog_quick(state, player: int) -> list[int] | None:
    from my_ai.az_intent import ppo_v3_pos as P
    from SDK.utils.constants import OperationType

    op = P._pos_catalog(state, int(player), QUICK_CLASS)
    if op is None or int(op[0]) != int(OperationType.UPGRADE_TOWER) or int(op[2]) != QUICK_TYPE:
        return None
    return [int(x) for x in op]


def _ops_key(ops: list[list[int]]) -> str:
    return json.dumps([[int(v) for v in op] for op in ops], separators=(",", ":"))


def _score_same_stream(searcher, state, player: int, rnd: int,
                       actions: list[list[list[int]]], salt: int) -> dict[str, float]:
    """Score each unique action at candidate index zero for common random numbers."""
    scores = {}
    for action in actions:
        key = _ops_key(action)
        if key not in scores:
            scores[key] = c030.score_action(searcher, state, player, rnd, action, salt)[0]
    return scores


def _find_stock_menu(searcher, state, player: int, rnd: int):
    searcher.rollout_seed = 53
    searcher._decision_idx = int(rnd)
    res = searcher.search(state.clone(), int(player), temperature=1e-6)
    menu = [c028.c027._bundle_ops(bundle) for bundle in res.bundles]
    scores = [float(x) for x in searcher.last_scores]
    idx = int(res.chosen_index)
    if len(menu) != len(scores) or not menu or idx < 0 or idx >= len(menu):
        raise RuntimeError(f"invalid frozen stock menu/index/scores: {len(menu)} / {idx} / {len(scores)}")
    return menu, scores, idx


def _native_source_game(path: Path, seed: int, data_row: dict) -> None:
    # Full two-seat strict replay validates every action and terminal outcome.
    replay._replay_game(path, int(seed), M52_LABEL, RUNNERUP_LABEL,
                        oracle_adoptions=None)


def _state_roots(path: Path, seed: int, rounds: set[int], seats: set[int]) -> dict[tuple[int, int], object]:
    found = {}
    for rnd, seat, state in replay_decisions(path, int(seed), rounds):
        if int(rnd) in rounds and int(seat) in seats:
            key = (int(rnd), int(seat))
            if key in found:
                raise RuntimeError(f"duplicate replay state for {key} in {path}")
            found[key] = state
    expected = {(r, s) for r in rounds for s in seats}
    if set(found) != expected:
        raise RuntimeError(f"missing requested root states in {path}: missing={sorted(expected-set(found))}")
    return found


def _evaluate_root(source: dict, state, searcher) -> dict:
    seed, seat, rnd = int(source["seed"]), int(source["seat"]), int(source["round"])
    proposal = [[int(x) for x in source["proposal"]]]
    actual_action = [[int(x) for x in op] for op in source["raw_legal_evidence"].get("actual_action", [])]
    root_fp, root_rng = state_fingerprint(state)
    proposal_legality = _validate_ops(state, seat, proposal, "teacher proposal")
    catalog = _catalog_quick(state, seat)
    catalog_legality = _validate_ops(state, seat, [catalog], "catalog QUICK") if catalog is not None else None
    menu, menu_scores, stock_idx = _find_stock_menu(searcher, state, seat, rnd)
    stock_ops = menu[stock_idx]
    stock_legality = _validate_ops(state, seat, stock_ops, "frozen stock choice")
    menu_legality = [_validate_ops(state, seat, action, f"stock menu[{i}]") for i, action in enumerate(menu)]
    teacher_indices = [i for i, action in enumerate(menu) if action == proposal]
    catalog_indices = [i for i, action in enumerate(menu) if catalog is not None and action == [catalog]]
    candidates = [stock_ops, proposal] + ([[catalog]] if catalog is not None else [])
    unique_actions = list({_ops_key(x): x for x in candidates}.values())
    if int(searcher.horizon) != 16 or int(searcher.rollouts_per_candidate) != 64:
        raise RuntimeError(f"C030 bridge config drift: H={searcher.horizon} N={searcher.rollouts_per_candidate}")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - .99) > 1e-10 or abs(float(critic.hp_scale) - 1.0) > 1e-10:
        raise RuntimeError("C030 bridge critic gamma/HP scale drift")
    per_salt = {}
    for salt in SALTS:
        scores = _score_same_stream(searcher, state, seat, rnd, unique_actions, salt)
        stock_q = scores[_ops_key(stock_ops)]
        teacher_q = scores[_ops_key(proposal)]
        catalog_q = scores[_ops_key([catalog])] if catalog is not None else None
        per_salt[str(salt)] = {"stock_score_hp": stock_q,
            "teacher_score_hp": teacher_q, "teacher_delta_hp": teacher_q - stock_q,
            "teacher_delta_positive": teacher_q > stock_q,
            "catalog_score_hp": catalog_q,
            "catalog_delta_hp": (catalog_q - stock_q) if catalog_q is not None else None,
            "catalog_delta_positive": (catalog_q > stock_q) if catalog_q is not None else None,
            "teacher_minus_catalog_hp": (teacher_q - catalog_q) if catalog_q is not None else None}
    teacher_deltas = [float(per_salt[str(s)]["teacher_delta_hp"]) for s in SALTS]
    catalog_deltas = [per_salt[str(s)]["catalog_delta_hp"] for s in SALTS]
    if state_fingerprint(state) != (root_fp, root_rng):
        raise RuntimeError("root state mutated by menu construction or scoring")
    return {"seed": seed, "seat": seat, "round": rnd,
        "teacher_adopted": bool(source["adopted"]), "teacher_proposal": proposal[0],
        "features": source["features"], "actual_source_action": actual_action,
        "root_state_fingerprint_sha256": root_fp, "root_engine_rng_state": root_rng,
        "teacher_proposal_native_legality": proposal_legality,
        "catalog_action": catalog, "catalog_native_legality": catalog_legality,
        "stock_choice": stock_ops, "stock_choice_index": stock_idx,
        "stock_choice_native_legality": stock_legality,
        "original_stock_menu": menu, "original_stock_menu_scores_hp_seed53": menu_scores,
        "teacher_original_menu_indices": teacher_indices,
        "catalog_original_menu_indices": catalog_indices,
        "teacher_already_in_stock_menu": bool(teacher_indices),
        "catalog_already_in_stock_menu": bool(catalog_indices),
        "original_menu_native_legality": menu_legality,
        "unique_scored_actions": unique_actions,
        "per_salt": per_salt,
        "teacher_mean_delta_hp": sum(teacher_deltas) / len(teacher_deltas),
        "catalog_mean_delta_hp": (sum(float(x) for x in catalog_deltas if x is not None) /
            sum(x is not None for x in catalog_deltas)) if any(x is not None for x in catalog_deltas) else None,
        "teacher_delta_sign_by_salt": [1 if x > 0 else -1 if x < 0 else 0 for x in teacher_deltas],
        "catalog_delta_sign_by_salt": [None if x is None else 1 if x > 0 else -1 if x < 0 else 0
            for x in catalog_deltas],
        "salt_schedule": list(SALTS),
        "original_c002_stock": {"rollout_seed": 53, "decision_index": rnd,
            "chosen_index": stock_idx, "chosen_ops": stock_ops,
            "chosen_score_hp": menu_scores[stock_idx]}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=DATA_DEFAULT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit-roots", type=int, default=None, help="smoke cap; preserve frozen row order")
    args = ap.parse_args()
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "AZAI_PPO_V3_POS_RERANK": "0", "AZAI_PPO_V3_CATALOG_TIEBREAK": "first"})
    for env_key in tuple(os.environ):
        if env_key.startswith("AZAI_ORACLE_"):
            os.environ.pop(env_key, None)
    os.environ["AZAI_ORACLE_PLACEBO"] = "0"
    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if payload.get("schema") != "c050_quick_trigger_rows_v1":
        raise ValueError(f"unexpected input schema: {payload.get('schema')}")
    teacher_rows = list(payload.get("teacher_proposals", []))
    if len(teacher_rows) != 51:
        raise ValueError(f"expected 51 frozen BASIC->QUICK proposals, got {len(teacher_rows)}")
    for row in teacher_rows:
        evidence = row.get("raw_legal_evidence", {})
        if not evidence.get("native_cold_legal") or not evidence.get("native_full_single_op_accepted"):
            raise ValueError(f"frozen teacher proposal lacks native legality proof: {row}")
        if bool(row["adopted"]) != bool(evidence.get("adopted_matches_actual_solo_op")):
            raise ValueError(f"teacher adopted flag disagrees with source action: {row}")
    source_hash_check = _verify_sources(payload)
    games = {(int(g["seed"]), int(g["seat"])): g for g in payload["games"]}
    if len(games) != len(payload["games"]):
        raise ValueError("duplicate source game seed-seat")
    requested = teacher_rows[:args.limit_roots] if args.limit_roots else teacher_rows

    # Native replay happens before search construction; group roots to replay each C050 log once.
    rows_by_game: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in requested:
        rows_by_game[(int(row["seed"]), int(row["seat"]))].append(row)
    roots = {}
    for key, group in rows_by_game.items():
        source_game = games[key]
        path = Path(source_game["path"])
        _native_source_game(path, key[0], source_game)
        rounds = {int(r["round"]) for r in group}
        roots.update({(key[0], key[1], rnd): st for (rnd, _seat), st in
            _state_roots(path, key[0], rounds, {key[1]}).items()})

    bridge, torch = c030.setup_bridge()
    torch.set_num_threads(1)
    started = time.perf_counter()
    output_rows = []
    searchers = {}
    for i, source in enumerate(requested, 1):
        key = (int(source["seed"]), int(source["seat"]), int(source["round"]))
        state = roots[key]
        if key[:2] not in searchers:
            searchers[key[:2]] = bridge.build_engine(*key[:2])[0]
        result = _evaluate_root(source, state, searchers[key[:2]])
        game = games[(key[0], key[1])]
        result["source_log"] = game["path"]
        result["source_log_sha256"] = _sha256(Path(game["path"]))
        output_rows.append(result)
        print(f"[quick-value] {i}/{len(requested)} seed={key[0]} P{key[1]} r{key[2]} "
              f"adopted={source['adopted']} teacher_d={result['teacher_mean_delta_hp']:.3f} "
              f"catalog_d={result['catalog_mean_delta_hp']}", flush=True)

    out = {"schema": "c050_quick_value_labels_v1", "plan": "docs/plan_c050_quick_value_labels_20261212.md",
        "input": str(input_path), "input_sha256": _sha256(input_path),
        "source_hash_validation": source_hash_check,
        "scoring_source_hashes_sha256": {str(p): _sha256(p) for p in (
            Path(__file__).resolve(), ROOT / "code/test_match/collect_c030_demolish_build_offline.py",
            ROOT / "code/my_ai/az_intent/flat_rollout_greedy.py",
            ROOT / "code/test_match/az_bridge_ai_m52_criticleaf.py",
            ROOT / "code/my_ai/az_intent/ppo_v3_pos.py",
            ROOT / "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
            ROOT / "training_history/ppo_v3_e3_long/iter0150.pt") if p.is_file()},
        "scope": "scoring only; no fitting; no games launched",
        "search_config": {"rollouts": 64, "horizon": 16, "critic_gamma": .99,
            "critic_hp_scale": 1.0, "stock_rollout_seed": 53,
            "validation_salts": list(SALTS), "decision_index": "source round"},
        "scoring_protocol": "score each unique action separately at candidate index 0 using the same root and salt; duplicate actions scored once per salt; scores never change the frozen stock choice",
        "catalog_protocol": "ppo_v3_pos._pos_catalog(class=5), AZAI_PPO_V3_POS_RERANK=0, catalog tie=first",
        "roots_requested": len(requested), "roots_scored": len(output_rows),
        "teacher_adopted_n": sum(bool(r["teacher_adopted"]) for r in output_rows),
        "teacher_rejected_n": sum(not bool(r["teacher_adopted"]) for r in output_rows),
        "rows": output_rows, "elapsed_s": time.perf_counter()-started,
        "cpu_threads": 1, "torch_threads": int(torch.get_num_threads())}
    output_path = args.out if args.out.is_absolute() else ROOT / args.out
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"roots_scored": len(output_rows), "adopted": out["teacher_adopted_n"],
        "rejected": out["teacher_rejected_n"], "source_hashes": source_hash_check["verified_count"],
        "elapsed_s": out["elapsed_s"], "output": str(output_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
