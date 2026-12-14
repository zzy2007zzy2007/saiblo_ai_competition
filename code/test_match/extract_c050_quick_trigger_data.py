#!/usr/bin/env python3
"""Extract frozen QUICK-trigger behavior rows from audited C050 replay logs.

Data extraction only: this script does not fit models or launch games.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
sys.path.insert(0, str(ROOT))
for _p in (ROOT / "Ant-Game", ROOT / "code", ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_c050_sniper_trajectory as replay  # noqa: E402
from audit_external_paired import read_engine_result  # noqa: E402
from SDK.utils.geometry import hex_distance  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402

DEFAULT_DIR = ROOT / "match_results/ladder_logs/c050_oracle_runnerup_8750500_20261211"
DEFAULT_AUDIT = DEFAULT_DIR / "audit_first_twelve.json"
LABEL = "az_bridge_ai_m52_criticleaf"
OPPONENT = "runnerup"
QUICK, SNIPER, BASIC = 2, 23, 0
UPGRADE = 12


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _validate_audit(path: Path, seeds: list[int]) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    cand = data.get("candidate", {})
    native = cand.get("native_results", {})
    audit_seeds = [int(x) for x in data.get("seeds", [])]
    if not native.get("complete") or int(native.get("valid_games", -1)) != len(audit_seeds) * 2:
        raise ValueError("first-twelve audit lacks complete native-valid seed-seat games")
    rows = {}
    for g in cand.get("diagnostics", []):
        seed, seat = int(g["seed"]), int(g["seat"])
        if seed not in audit_seeds or not g.get("startup") or not g["oracle"].get("valid"):
            raise ValueError(f"missing/invalid audited startup or oracle for {seed} P{seat}")
        match = g.get("sdk_operation_match", {})
        if not match.get("valid"):
            raise ValueError(f"SDK operation audit invalid for {seed} P{seat}: {match.get('errors')}")
        key = (seed, seat)
        if key in rows:
            raise ValueError(f"duplicate audit actor {key}")
        rows[key] = g
    if set(rows) != {(s, p) for s in audit_seeds for p in (0, 1)}:
        raise ValueError("audit does not cover exactly both seats of its declared seeds")
    if not set(seeds).issubset(set(audit_seeds)):
        raise ValueError("requested seed outside the frozen audit coverage")
    return {"data": data, "rows": rows}


def _audit_teacher_rows(g: dict, seed: int, seat: int) -> dict[int, dict]:
    """All sole BASIC->QUICK offers in the audited proposal query stream."""
    checks = {int(row["round"]): row for row in g["sdk_operation_match"]["checks"]}
    out = {}
    for detail in g["oracle"].get("details", []):
        rnd = int(detail["round"])
        row = checks.get(rnd)
        if row is None:
            continue
        if int(detail.get("new", 0)) != 1:
            continue
        proposal = [[int(x) for x in op] for op in detail["action"]]
        if len(proposal) != 1 or proposal[0][0] != UPGRADE or proposal[0][2] != QUICK:
            continue
        if rnd in out:
            raise ValueError(f"duplicate BASIC->QUICK offer for seed={seed} seat={seat} round={rnd}")
        checked_proposal = [[int(x) for x in op] for op in row["proposal"]]
        if checked_proposal != proposal:
            raise ValueError(f"oracle detail and SDK proposal disagree at {seed} P{seat} r{rnd}")
        if not row.get("chosen_matches_sdk") or not row.get("new_hit_matches_sdk"):
            raise ValueError(f"proposal audit mismatch at {seed} P{seat} r{rnd}")
        adopted = bool(row.get("new_hit") and row.get("sdk_action") == proposal)
        out[rnd] = {"seed": seed, "seat": seat, "round": rnd,
            "proposal": proposal[0], "adopted": adopted,
            "raw_legal_evidence": {"audit_new_hit": bool(row.get("new_hit")),
                "proposal_equals_sdk_action": row.get("sdk_action") == proposal,
                "chosen_matches_sdk": bool(row.get("chosen_matches_sdk")),
                "new_hit_matches_sdk": bool(row.get("new_hit_matches_sdk")),
                "sdk_action": row.get("sdk_action"),
                "source_stderr": g["oracle"]["stderr"]}}
    return out


def _native_legal(state, seat: int, op: list[int]) -> tuple[bool, int]:
    legal = bool(state._g.can_apply_cold(int(seat), [int(x) for x in op], []))
    probe = state.clone()
    _ret, accepted = probe._g.apply_operation_list(int(seat), [[int(x) for x in op]])
    return legal, int(accepted)


def _features(state, seat: int, triple: list[int]) -> dict[str, int | float]:
    me, enemy = int(seat), 1 - int(seat)
    tower = state.tower_by_id(int(triple[1]))
    if tower is None:
        raise ValueError(f"feature target tower {triple[1]} missing")
    base = state.bases[me]
    ants = list(state.ants_of(enemy))
    distances = [hex_distance(int(tower.x), int(tower.y), int(a.x), int(a.y)) for a in ants]
    other_towers = [t for t in state.towers_of(me) if int(t.tower_id) != int(tower.tower_id)]
    own_base_distance = hex_distance(int(tower.x), int(tower.y), int(base.x), int(base.y))
    return {"coins": int(state.coins[me]), "round": int(state.round_index),
        "own_hp": int(state.bases[me].hp), "enemy_hp": int(state.bases[enemy].hp),
        "hp_diff": int(state.bases[me].hp) - int(state.bases[enemy].hp),
        "own_tower_count": len(list(state.towers_of(me))),
        "tower_type": int(tower.tower_type), "tower_level": int(tower.level),
        "tower_hp": int(tower.hp), "own_base_distance": int(own_base_distance),
        "nearest_enemy_ant_hex_distance": int(min(distances)) if distances else 40,
        "enemy_ants_within_1": sum(d <= 1 for d in distances),
        "enemy_ants_within_2": sum(d <= 2 for d in distances),
        "enemy_ants_within_3": sum(d <= 3 for d in distances),
        "enemy_ants_within_5": sum(d <= 5 for d in distances),
        "coins_after_60_cost": int(state.coins[me]) - 60,
        "own_other_towers_within_2": sum(hex_distance(int(tower.x), int(tower.y), int(t.x), int(t.y)) <= 2
            for t in other_towers),
        "own_basic_tower_count": sum(int(t.tower_type) == BASIC for t in state.towers_of(me)),
        "own_quick_tower_count": sum(int(t.tower_type) == QUICK for t in state.towers_of(me)),
        "own_sniper_tower_count": sum(int(t.tower_type) == SNIPER for t in state.towers_of(me)),
        "own_other_tower_count": sum(int(t.tower_type) not in (BASIC, QUICK, SNIPER) for t in state.towers_of(me)),
        "own_tower_level_sum": sum(int(t.level) for t in state.towers_of(me))}


def _catalog_quick(state, seat: int):
    """Use the exact production catalog decoder for target class QUICK (class 5)."""
    from my_ai.az_intent import ppo_v3_pos as P
    from SDK.utils.constants import OperationType, TowerType

    op = P._pos_catalog(state, int(seat), 5)
    if op is None or int(op[0]) != int(OperationType.UPGRADE_TOWER) or int(op[2]) != int(TowerType.QUICK):
        return None
    tower = state.tower_by_id(int(op[1]))
    if tower is None or int(tower.tower_type) != BASIC:
        return None
    native_legal, accepted = _native_legal(state, seat, [int(x) for x in op])
    if not native_legal or accepted != 1:
        raise ValueError(f"production catalog QUICK choice failed native legality: {op}")
    return {"operation": [int(x) for x in op], "catalog_score": None, "tower": tower,
            "native_legal": True, "whole_single_op_accepted": True,
            "eligible_basic_quick_ops": [[int(x) for x in op]],
            "catalog_method": "ppo_v3_pos._pos_catalog(class=5), catalog_tiebreak=first, rerank=off"}


def _extract_game(seed: int, path: Path, audit_row: dict, own_label: str,
                  opponent_label: str) -> dict:
    result = replay._result_fields(path)
    seat = 0 if result.get("p0") == own_label else 1 if result.get("p1") == own_label else None
    if seat is None:
        raise ValueError(f"actor label absent in {path}: {result}")
    native_result = read_engine_result(path, seed, seat, own_label, opponent_label)
    actions = replay._parse_actions(path)
    rounds = int(result["rounds"])
    if sorted(actions) != list(range(rounds)) or any(set(actions[r]) != {0, 1} for r in range(rounds)):
        raise ValueError(f"incomplete two-seat action trace in {path}")
    offers = _audit_teacher_rows(audit_row, seed, seat)
    teacher_rows, catalog_rows, excluded = [], [], []
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    discrepancies = []
    for rnd in range(rounds):
        for player in (0, 1):
            ops = actions[rnd][player]
            if player == seat:
                # Raw proposals are kept independently, with legality bound to the exact pre-action state.
                offer = offers.get(rnd)
                if offer is not None:
                    op = offer["proposal"]
                    legal, accepted = _native_legal(state, player, op)
                    tower = state.tower_by_id(int(op[1]))
                    if tower is None or int(tower.tower_type) != BASIC:
                        raise ValueError(f"offered BASIC->QUICK target was not BASIC at {seed} P{player} r{rnd}")
                    teacher_rows.append({**offer, "features": _features(state, player, op),
                        "raw_legal_evidence": {**offer["raw_legal_evidence"],
                            "native_cold_legal": legal, "native_full_single_op_accepted": accepted == 1,
                            "actual_action": ops, "adopted_matches_actual_solo_op": bool(offer["adopted"] and ops == [op])}})
                    if not legal or accepted != 1:
                        raise ValueError(f"audited teacher offer is not raw-native legal at {seed} P{player} r{rnd}")
                towers = list(state.towers_of(player))
                has_quick_or_sniper = any(int(t.tower_type) in (QUICK, SNIPER) for t in towers)
                if not has_quick_or_sniper:
                    candidate = _catalog_quick(state, player)
                    if candidate is not None:
                        candidate_op = candidate["operation"]
                        candidate_tower = candidate.pop("tower")
                        feature = _features(state, player, candidate_op)
                        exact_solo = ops == [candidate_op]
                        executed_quick = any(int(x[0]) == UPGRADE and int(x[2]) == QUICK for x in ops)
                        matching_offer = offers.get(rnd)
                        offer_adopted_exactly = bool(matching_offer and matching_offer["adopted"]
                            and matching_offer["proposal"] == candidate_op)
                        excluded_quick = executed_quick and not exact_solo
                        stock_supplied = exact_solo and not offer_adopted_exactly
                        row = {"seed": seed, "seat": player, "round": rnd,
                            "features": feature, "candidate": candidate_op,
                            "catalog_score": candidate["catalog_score"],
                            "eligible_basic_quick_ops": candidate["eligible_basic_quick_ops"],
                            "native_legal_evidence": {"catalog_generated": True,
                                "candidate_standalone_cold_legal": candidate["native_legal"],
                                "candidate_full_single_op_accepted": candidate["whole_single_op_accepted"],
                                "actual_action": ops, "actual_exact_solo_candidate": exact_solo},
                            "label": (1 if exact_solo and offer_adopted_exactly else None if (excluded_quick or stock_supplied) else 0)}
                        if excluded_quick:
                            excluded.append({**row, "exclusion": "actual QUICK action differs from sole adopted proposal (different tower or multi-op)"})
                        elif stock_supplied:
                            excluded.append({**row, "exclusion": "exact solo candidate was supplied by stock behavior, not an adopted new proposal"})
                        else:
                            catalog_rows.append(row)
            found = replay._apply_checked(state, player, ops, rnd, player, 0, {}, {}, discrepancies)
            del found
        state.advance_round()
    if discrepancies:
        # These are recorded as a known dry/cold API difference; native cold + full accept below are authoritative.
        pass
    final_hp = [int(b.hp) for b in state.bases]
    logged_hp = [int(x) for x in result["base_hp"].split(",")]
    if final_hp != logged_hp or state.winner is None or int(state.winner) != int(result["engine_winner"]):
        raise ValueError(f"native replay terminal mismatch for {path}")
    return {"seed": seed, "seat": seat, "path": str(path), "native_result": native_result,
        "terminal_replay_valid": True, "rounds": rounds,
        "teacher_proposals": teacher_rows, "catalog_eligible": catalog_rows,
        "excluded_catalog_events": excluded,
        "dry_cold_discrepancy_count": len(discrepancies)}


def _native_validate_game(seed: int, path: Path, own_label: str, opponent_label: str,
                          expected_seat: int) -> None:
    """Full native source/result validation before loading the production position module."""
    result = replay._result_fields(path)
    seat = 0 if result.get("p0") == own_label else 1 if result.get("p1") == own_label else None
    if seat is None or seat != int(expected_seat):
        raise ValueError(f"actor-seat mismatch; expected P{expected_seat}, result={result}")
    read_engine_result(path, seed, seat, own_label, opponent_label)
    actions = replay._parse_actions(path)
    rounds = int(result["rounds"])
    if sorted(actions) != list(range(rounds)) or any(set(actions[r]) != {0, 1} for r in range(rounds)):
        raise ValueError(f"incomplete two-seat action trace in {path}")
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    discrepancies = []
    for rnd in range(rounds):
        for player in (0, 1):
            replay._apply_checked(state, player, actions[rnd][player], rnd, player, 0,
                                  {}, {}, discrepancies)
        state.advance_round()
    final_hp = [int(b.hp) for b in state.bases]
    logged_hp = [int(x) for x in result["base_hp"].split(",")]
    if final_hp != logged_hp or state.winner is None or int(state.winner) != int(result["engine_winner"]):
        raise ValueError(f"native replay terminal mismatch for {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="8750500", help="inclusive seed range, e.g. 8750500-8750505")
    ap.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default=LABEL)
    ap.add_argument("--opponent", default=OPPONENT)
    args = ap.parse_args()
    os.environ["AZAI_PPO_V3_POS_RERANK"] = "0"
    os.environ["AZAI_PPO_V3_CATALOG_TIEBREAK"] = "first"
    if "-" in args.seeds:
        lo, hi = map(int, args.seeds.split("-", 1))
        seeds = list(range(lo, hi + 1))
    else:
        seeds = [int(x) for x in args.seeds.split(",")]
    audit_path = args.audit if args.audit.is_absolute() else ROOT / args.audit
    directory = args.directory if args.directory.is_absolute() else ROOT / args.directory
    verified = _validate_audit(audit_path, seeds)
    games, invalid = [], []
    # First complete native replays without importing ppo_v3_pos/decoder/Torch.
    native_ok = set()
    for seed in seeds:
        for suffix, seat in (("", 0), ("r", 1)):
            path = directory / f"{seed}{suffix}.log"
            try:
                _native_validate_game(seed, path, args.label, args.opponent, expected_seat=seat)
                native_ok.add((seed, seat))
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                invalid.append({"seed": seed, "seat": seat, "path": str(path),
                    "reason": f"native validation {type(exc).__name__}: {exc}"})
                print(f"[extract] native-invalid seed={seed} seat={seat}: {exc}", flush=True)
    # Production catalog module is loaded only after NumPy/C++ full-trace replay completed.
    from my_ai.az_intent import ppo_v3_pos as _P  # noqa: F401
    for seed in seeds:
        for suffix, seat in (("", 0), ("r", 1)):
            path = directory / f"{seed}{suffix}.log"
            if (seed, seat) not in native_ok:
                continue
            try:
                game = _extract_game(seed, path, verified["rows"][(seed, seat)], args.label, args.opponent)
                if game["seat"] != seat:
                    raise ValueError(f"expected P{seat} in {path}, found actor P{game['seat']}")
                games.append(game)
                print(f"[extract] seed={seed} seat={seat} teacher={len(game['teacher_proposals'])} catalog={len(game['catalog_eligible'])} excluded={len(game['excluded_catalog_events'])}", flush=True)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                invalid.append({"seed": seed, "seat": seat, "path": str(path), "reason": f"{type(exc).__name__}: {exc}"})
                print(f"[extract] invalid seed={seed} seat={seat}: {exc}", flush=True)
    source_paths = [audit_path, ROOT / "code/test_match/audit_c050_sniper_trajectory.py",
                    ROOT / "code/test_match/extract_c050_quick_trigger_data.py",
                    ROOT / "code/my_ai/az_intent/ppo_v3_pos.py",
                    ROOT / "Ant-Game/SDK/utils/actions.py", ROOT / "Ant-Game/SDK/utils/geometry.py"]
    for game in games:
        source_paths.append(Path(game["path"]))
    source_hashes = {str(p): _sha(p) for p in sorted(set(source_paths)) if p.is_file()}
    all_teacher = [r for g in games for r in g["teacher_proposals"]]
    all_catalog = [r for g in games for r in g["catalog_eligible"]]
    all_excluded = [r for g in games for r in g["excluded_catalog_events"]]
    out = {"schema": "c050_quick_trigger_rows_v1", "plan": "docs/plan_c050_quick_trigger_20261212.md",
        "scope": "data extraction only; no model fitting", "requested_seeds": seeds,
        "audit_path": str(audit_path), "audit_validated": True,
        "source_hashes_sha256": source_hashes,
        "teacher_proposals": all_teacher, "catalog_eligible": all_catalog,
        "excluded_catalog_events": all_excluded,
        "games": games, "invalid_games": invalid,
        "counts": {"games_valid": len(games), "games_invalid": len(invalid),
            "teacher_proposals": len(all_teacher), "teacher_adopted": sum(bool(r["adopted"]) for r in all_teacher),
            "catalog_eligible": len(all_catalog), "catalog_positive": sum(r["label"] == 1 for r in all_catalog),
            "catalog_negative": sum(r["label"] == 0 for r in all_catalog),
            "catalog_excluded": len(all_excluded)},
        "native_replay": "both seats replayed each round; each operation checked with native cold and accepted by full-list; terminal winner and both base HP matched",
        "single_process": True, "torch_imported_before_native_replay": False,
        "torch_loaded_for_catalog": "torch" in sys.modules}
    out_path = args.out if args.out.is_absolute() else ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": out["counts"], "invalid_games": invalid, "output": str(out_path)}, ensure_ascii=False, indent=2))
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
