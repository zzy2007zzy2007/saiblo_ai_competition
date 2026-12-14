#!/usr/bin/env python3
"""Single-thread, native replay census for QUICK/SNIPER timing and group adoption."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
sys.path.insert(0, str(ROOT))
for _p in (ROOT / "Ant-Game", ROOT / "code", ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from audit_external_paired import read_engine_result  # noqa: E402
from audit_c050_oracle_candidate import _resolve as resolve_path  # noqa: E402

C050_DIR = ROOT / "match_results/ladder_logs/c050_oracle_runnerup_8750500_20261211"
C050_AUDIT = C050_DIR / "audit_first_eight.json"
C040_DIR = ROOT / "match_results/ladder_logs/c002_c040_control_runnerup_8750300_20261211"
DEFAULT_C050_SEEDS = list(range(8750500, 8750508))
DEFAULT_C040_SEEDS = list(range(8750300, 8750308))
M52_LABEL = "az_bridge_ai_m52_criticleaf"
C040_LABEL = "az_bridge_ai_m52_c040_refund_quick"
RUNNERUP = "runnerup"
OP_RE = re.compile(r"Operation\(op_type=<OperationType\.(\w+):\s*(-?\d+)>,\s*arg0=(-?\d+),\s*arg1=(-?\d+)\)")
ACTION_RE = re.compile(r"\[round (\d+)\]\s+p([01])\(([^)]*)\).*?->\s*\[(.*)\]")
RESULT_RE = re.compile(r"^\s*RESULT\s+(.*)$")
OP_NAMES = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHTNING", 22: "EMP", 23: "DEFLECTOR", 24: "EVASION"}
QUICK = 2
SNIPER = 23
BASIC = 0
BUILD_OP = 11
UPGRADE_OP = 12
DOWNGRADE_OP = 13
SNIPER_CLASS = 8
QUICK_CLASS = 5


def _result_fields(path: Path) -> dict:
    rows = [m.group(1) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if (m := RESULT_RE.match(line))]
    if len(rows) != 1:
        raise ValueError(f"expected one RESULT row, got {len(rows)}")
    return dict(item.split("=", 1) for item in rows[0].split() if "=" in item)


def _parse_ops(raw: str) -> list[list[int]]:
    ops = [[int(kind), int(a0), int(a1)] for _name, kind, a0, a1 in OP_RE.findall(raw)]
    if raw.strip() and "Operation(" in raw and not ops:
        raise ValueError(f"could not parse SDK operations: {raw!r}")
    return ops


def _parse_actions(path: Path) -> dict[int, dict[int, list[list[int]]]]:
    result: dict[int, dict[int, list[list[int]]]] = defaultdict(dict)
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        m = ACTION_RE.search(line)
        if not m:
            continue
        rnd, side, _label, raw = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        if side in result[rnd]:
            raise ValueError(f"duplicate SDK action row at round {rnd} p{side} line {line_no}")
        result[rnd][side] = _parse_ops(raw)
    return dict(result)


def _stage(rnd: int) -> str:
    if rnd < 160:
        return "0-159"
    if rnd < 320:
        return "160-319"
    return "320-511"


def _towers(state, player: int):
    return list(state.towers_of(int(player)))


def _cold(state, player: int, triple: list[int], pending: list[list[int]] | None = None) -> bool:
    return bool(state._g.can_apply_cold(int(player), [int(x) for x in triple], pending or []))


def _class_available(state, player: int) -> dict:
    from my_ai.az_intent import ppo_v3_pos as P
    available = {int(cls) for _macro_id, cls in P.available_classes(state, int(player))}
    return {"sniper_class_8": SNIPER_CLASS in available,
            "quick_class_5": QUICK_CLASS in available,
            "downgrade_class_16": 16 in available,
            "source": "ppo_v3_pos.available_classes exact executable class set"}


def _root_opportunities(state, player: int) -> dict:
    coins = int(state.coins[player])
    towers = _towers(state, player)
    quicks = [t for t in towers if int(t.tower_type) == QUICK]
    basics = [t for t in towers if int(t.tower_type) == BASIC]
    direct_sniper = [[UPGRADE_OP, int(t.tower_id), SNIPER] for t in quicks
                     if _cold(state, player, [UPGRADE_OP, int(t.tower_id), SNIPER])]
    basic_quick = [[UPGRADE_OP, int(t.tower_id), QUICK] for t in basics
                   if _cold(state, player, [UPGRADE_OP, int(t.tower_id), QUICK])]
    sale_unlock = []
    if not direct_sniper and quicks:
        for sale in towers:
            sale_id = int(sale.tower_id)
            down = [DOWNGRADE_OP, sale_id, -1]
            if not _cold(state, player, down):
                continue
            for quick in quicks:
                if sale_id == int(quick.tower_id):
                    continue
                up = [UPGRADE_OP, int(quick.tower_id), SNIPER]
                if not _cold(state, player, up, [down]):
                    continue
                probe = state.clone()
                _ret, accepted = probe._g.apply_operation_list(int(player), [down, up])
                if int(accepted) == 2:
                    after_sale = state.clone()
                    _sale_result, sale_accepted = after_sale._g.apply_operation_list(int(player), [down])
                    if int(sale_accepted) != 1:
                        raise RuntimeError("downgrade unlock witness failed native sale acceptance")
                    sale_coins = int(after_sale.coins[player])
                    sale_unlock.append({"down": down, "upgrade": up,
                        "coins_before": coins, "coins_after_sale_before_upgrade": sale_coins,
                        "refund_coins": sale_coins - coins,
                        "native_group_accepted": True})
                    break
            if sale_unlock:
                break
    bases = state.bases
    own_hp = int(bases[player].hp)
    enemy_hp = int(bases[1-player].hp)
    return {"coins": coins, "own_hp": own_hp, "enemy_hp": enemy_hp, "hp_diff": own_hp-enemy_hp,
        "tower_count": len(towers), "quick_tower_ids": [int(t.tower_id) for t in quicks],
        "basic_tower_ids": [int(t.tower_id) for t in basics],
        "holding_quick": bool(quicks), "coins_ge_200": coins >= 200,
        "holding_quick_and_coins_ge_200": bool(quicks) and coins >= 200,
        "direct_quick_to_sniper_legal": bool(direct_sniper), "direct_sniper_ops": direct_sniper,
        "coins_ge_260_and_basic_to_quick_legal": coins >= 260 and bool(basic_quick),
        "basic_to_quick_ops_legal": basic_quick,
        "no_direct_sniper_but_downgrade_unlock_exists": bool(not direct_sniper and sale_unlock),
        "downgrade_unlock_witness": sale_unlock[0] if sale_unlock else None,
        "native_class_availability": _class_available(state, player)}


def _apply_checked(state, player: int, ops: list[list[int]], rnd: int, seat: int,
                   action_index: int, last_quick: dict, oracle_adoptions: dict,
                   dry_cold_discrepancies: list) -> list[dict]:
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType, TowerType

    pending: list[list[int]] = []
    pending_sdk = []
    events = []
    action_key = (int(rnd), int(seat))
    adopted = oracle_adoptions.get(action_key)
    if adopted is not None and adopted != ops:
        raise ValueError(f"audited adopted C050 group differs from replay action at r{rnd} P{seat}: {adopted} != {ops}")
    if adopted is not None:
        trial = state.clone()
        _ret, accepted = trial._g.apply_operation_list(int(seat), ops)
        if int(accepted) != len(ops):
            raise ValueError(f"audited adopted group failed native full-list accept at r{rnd} P{seat}")

    for ix, triple in enumerate(ops):
        triple = [int(x) for x in triple]
        op = Operation(OperationType(triple[0]), triple[1], triple[2])
        dry = bool(state.can_apply_operation(seat, op, pending=pending_sdk))
        cold = _cold(state, seat, triple, pending)
        if dry != cold:
            dry_cold_discrepancies.append({"round": rnd, "seat": seat, "operation_index": ix,
                "operation": triple, "dry": dry, "cold": cold, "pending_prefix": [list(x) for x in pending]})
        if not cold:
            raise ValueError(f"illegal grouped op under authoritative native cold check at r{rnd} P{seat} i{ix}: {triple} pending={pending}")
        prefix_state = state.clone()
        if pending:
            _ret, prefix_accepted = prefix_state._g.apply_operation_list(seat, pending)
            if int(prefix_accepted) != len(pending):
                raise ValueError(f"prefix native accept mismatch at r{rnd} P{seat} i{ix}")
            prefix_state._cache.clear()
        before_coins = int(prefix_state.coins[seat])
        tower_id = triple[1] if triple[0] in (UPGRADE_OP, DOWNGRADE_OP) else None
        before_tower = prefix_state.tower_by_id(int(tower_id)) if tower_id is not None else None
        before_type = int(before_tower.tower_type) if before_tower is not None else None
        before_tower_hp = int(before_tower.hp) if before_tower is not None else None
        standalone = _cold(state, seat, triple, [])
        prefix_sale_ids = [int(p[1]) for p in pending if p[0] == DOWNGRADE_OP]
        # Snapshot the operation on top of its exact pending prefix to identify the native result type.
        one_probe = prefix_state.clone()
        _ret, one_accepted = one_probe._g.apply_operation_list(seat, [triple])
        if int(one_accepted) != 1:
            raise ValueError(f"native pending operation failed one-step accept at r{rnd} P{seat}: {triple}")
        one_probe._cache.clear()
        after_tower = one_probe.tower_by_id(int(tower_id)) if tower_id is not None else None
        after_type = int(after_tower.tower_type) if after_tower is not None else None
        bases = prefix_state.bases
        own_hp, enemy_hp = int(bases[seat].hp), int(bases[1-seat].hp)
        pending_without_sales = [p for p in pending if p[0] != DOWNGRADE_OP]
        sale_probe = state.clone()
        prefix_without_sales_valid = True
        if pending_without_sales:
            _x, n_no_sale = sale_probe._g.apply_operation_list(seat, pending_without_sales)
            prefix_without_sales_valid = int(n_no_sale) == len(pending_without_sales)
        legal_without_sales = prefix_without_sales_valid and _cold(state, seat, triple, pending_without_sales)
        sale_unlock = bool(not legal_without_sales and any(sid != tower_id for sid in prefix_sale_ids))
        coins_without_sale = int(sale_probe.coins[seat]) if prefix_without_sales_valid else None
        operation_cost = (state.upgrade_tower_cost(TowerType(triple[2])) if triple[0] == UPGRADE_OP
                          else None)
        sale_required_for_cash = False
        if sale_unlock and operation_cost is not None:
            sale_required_for_cash = (None if coins_without_sale is None else
                                      coins_without_sale < operation_cost <= before_coins)
        common = {"round": int(rnd), "stage": _stage(rnd), "seat": int(seat),
            "operation_index": ix, "action_size": len(ops), "operation": triple,
            "group_operations": ops, "pending_prefix": pending.copy(),
            "source_group_adopted_by_c050_oracle": adopted is not None,
            "coins_at_decision": int(state.coins[seat]), "coins_before_operation_after_prefix": before_coins,
            "own_hp_at_decision": int(state.bases[seat].hp), "enemy_hp_at_decision": int(state.bases[1-seat].hp),
            "tower_id": tower_id, "tower_type_before": before_type, "tower_hp_before": before_tower_hp,
            "tower_type_after_operation": after_type, "standalone_operation_legal_at_decision": standalone,
            "preceding_sale_tower_ids": prefix_sale_ids, "sale_unlocks_this_operation": sale_unlock,
            "native_prefix_without_sales_valid": prefix_without_sales_valid,
            "native_legal_without_sale_prefix": legal_without_sales,
            "sale_prerequisite_to_native_legality": sale_unlock,
            "operation_cost": operation_cost, "coins_without_sale_prefix": coins_without_sale,
            "sale_required_for_cash_shortfall": sale_required_for_cash,
            "dry_check_agrees_with_cold": dry == cold}
        if triple[0] == UPGRADE_OP and before_type == BASIC and triple[2] == QUICK and after_type == QUICK:
            event = {**common, "event": "BASIC_TO_QUICK", "quick_predecessor": None}
            events.append(event)
            last_quick[(seat, int(tower_id))] = {"round": rnd, "operation_index": ix,
                "source": "BASIC_TO_QUICK", "coins_at_decision": int(state.coins[seat]),
                "hp_diff_at_decision": own_hp-enemy_hp}
        elif after_type == QUICK and before_type != QUICK and tower_id is not None:
            # Include downgrade returns to QUICK in the predecessor chain.
            last_quick[(seat, int(tower_id))] = {"round": rnd, "operation_index": ix,
                "source": "DOWNGRADE_TO_QUICK" if triple[0] == DOWNGRADE_OP else "OTHER_TO_QUICK",
                "coins_at_decision": int(state.coins[seat]), "hp_diff_at_decision": own_hp-enemy_hp}
        if triple[0] == UPGRADE_OP and before_type == QUICK and triple[2] == SNIPER and after_type == SNIPER:
            pred = last_quick.get((seat, int(tower_id)))
            events.append({**common, "event": "QUICK_TO_SNIPER",
                "quick_predecessor": pred, "quick_predecessor_age_rounds":
                    (int(rnd)-int(pred["round"])) if pred else None,
                "quick_predecessor_observed_in_replay": pred is not None,
                "sniper_tower_hp_before_upgrade": before_tower_hp})
        pending.append(triple)
        pending_sdk.append(op)

    trial = state.clone()
    _ret, accepted = trial._g.apply_operation_list(int(seat), ops)
    if int(accepted) != len(ops):
        raise ValueError(f"whole native action group accepted {accepted}/{len(ops)} at r{rnd} P{seat}: {ops}")
    if ops:
        sdk_ops = [Operation(OperationType(x[0]), x[1], x[2]) for x in ops]
        state.apply_operation_list(seat, sdk_ops)
    return events


def _oracle_adoptions(audit_path: Path | None) -> tuple[dict, dict]:
    if audit_path is None:
        return {}, {"enabled": False, "covered_games": 0, "adopted_groups": 0}
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    cand = data.get("candidate", {})
    if not cand.get("diagnostics_valid") or not cand.get("native_results", {}).get("complete"):
        raise RuntimeError("optional C050 first-eight audit is incomplete or diagnostics-invalid")
    adopts, seen = {}, set()
    total_new_hits = 0
    for game in cand.get("diagnostics", []):
        if not game.get("sdk_operation_match", {}).get("valid"):
            raise RuntimeError("C050 candidate audit contains an SDK mismatch")
        seed, seat = int(game["seed"]), int(game["seat"])
        for row in game.get("sdk_operation_match", {}).get("checks", []):
            if not row.get("new_hit"):
                continue
            rnd = int(row["round"])
            proposal = [[int(x) for x in op] for op in row["proposal"]]
            actual = [[int(x) for x in op] for op in row["sdk_action"]]
            if proposal != actual:
                raise RuntimeError(f"C050 new-hit audit not exact at seed={seed} P{seat} r{rnd}")
            key = (seed, seat, rnd)
            if key in seen:
                raise RuntimeError(f"duplicate C050 oracle adoption {key}")
            seen.add(key)
            adopts[(seed, seat, rnd)] = proposal
            total_new_hits += 1
    return adopts, {"enabled": True, "path": str(audit_path),
        "covered_games": len(cand.get("diagnostics", [])), "adopted_groups": total_new_hits,
        "covered_seed_seats": [[int(g["seed"]), int(g["seat"])] for g in cand.get("diagnostics", [])]}


def _decision_metric_summary(decisions: list[dict]) -> dict:
    keys = ("holding_quick", "coins_ge_200", "holding_quick_and_coins_ge_200",
            "direct_quick_to_sniper_legal", "coins_ge_260_and_basic_to_quick_legal",
            "no_direct_sniper_but_downgrade_unlock_exists", "native_class_availability.sniper_class_8")
    def val(row, key):
        if key == "native_class_availability.sniper_class_8":
            return bool(row["native_class_availability"]["sniper_class_8"])
        return bool(row[key])
    out = {"decision_denominator": len(decisions)}
    for key in keys:
        n = sum(val(r, key) for r in decisions)
        out[key] = {"count": n, "rate": n / len(decisions) if decisions else None}
    return out


def _replay_game(path: Path, seed: int, own_label: str, opponent_label: str,
                 oracle_adoptions: dict | None = None, decision_limit: int | None = None) -> dict:
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.game_state_facade import GameStateFacade

    text_result = _result_fields(path)
    actor_seat = 0 if text_result.get("p0") == own_label else 1 if text_result.get("p1") == own_label else None
    if actor_seat is None:
        raise ValueError(f"source bot label {own_label!r} not found in RESULT: {text_result}")
    native = read_engine_result(path, seed, actor_seat, own_label, opponent_label)
    actions = _parse_actions(path)
    rounds = int(text_result["rounds"])
    if sorted(actions) != list(range(rounds)):
        raise ValueError(f"action round coverage mismatch: expected 0..{rounds-1}, got {len(actions)} rounds")
    for rnd in range(rounds):
        if set(actions[rnd]) != {0, 1}:
            raise ValueError(f"both seat actions required each round; r{rnd} has {list(actions[rnd])}")
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    last_quick = {}
    adopted_for_game = {(r, seat): ops for (s, seat, r), ops in (oracle_adoptions or {}).items()
                        if int(s) == int(seed) and int(seat) == actor_seat}
    decisions, events, group_counts, dry_cold_discrepancies = [], [], Counter(), []
    for rnd in range(rounds):
        for seat in (0, 1):
            if decision_limit is None or len(decisions) < decision_limit:
                opps = _root_opportunities(state, seat)
                decisions.append({"round": rnd, "stage": _stage(rnd), "seat": seat, **opps})
            ops = actions[rnd][seat]
            names = [OP_NAMES.get(int(op[0]), f"OP{int(op[0])}") for op in ops]
            group_counts["+".join(names) if names else "HOLD"] += 1
            found = _apply_checked(state, seat, ops, rnd, seat, 0, last_quick,
                                   adopted_for_game, dry_cold_discrepancies)
            events.extend(found)
        state.advance_round()
    final_hp = [int(b.hp) for b in state.bases]
    logged_hp = [int(x) for x in text_result["base_hp"].split(",")]
    if final_hp != logged_hp:
        raise ValueError(f"native replay HP differs from terminal: replay={final_hp} logged={logged_hp}")
    winner = state.winner
    logged_winner = int(text_result["engine_winner"])
    if winner is None or int(winner) != logged_winner:
        raise ValueError(f"native replay winner differs: replay={winner} logged={logged_winner}")
    own_decisions = [r for r in decisions if int(r["seat"]) == actor_seat]
    by_stage = {}
    for stage in ("0-159", "160-319", "320-511"):
        stage_rows = [r for r in own_decisions if r["stage"] == stage]
        by_stage[stage] = _decision_metric_summary(stage_rows)
    all_sniper_events = [r for r in events if r["event"] == "QUICK_TO_SNIPER"]
    all_quick_events = [r for r in events if r["event"] == "BASIC_TO_QUICK"]
    sniper_events = [r for r in all_sniper_events if int(r["seat"]) == actor_seat]
    quick_events = [r for r in all_quick_events if int(r["seat"]) == actor_seat]
    adopted_sniper_events = [r for r in sniper_events if r["source_group_adopted_by_c050_oracle"]]
    first_sniper = min(sniper_events, key=lambda r: (r["round"], r["seat"], r["operation_index"])) if sniper_events else None
    decision_coverage = len(own_decisions)
    return {"seed": int(seed), "source_game": str(path), "actor_label": own_label,
        "opponent_label": opponent_label, "actor_seat": actor_seat,
        "native_result": native, "replay_terminal_hp": final_hp, "replay_winner": int(winner),
        "replay_rounds": rounds, "both_seats_every_round": True,
        "all_operation_groups_cold_checked_and_native_accepted": True,
        "dry_cold_discrepancy_count": len(dry_cold_discrepancies),
        "dry_cold_discrepancies": dry_cold_discrepancies,
        "replay_action_group_shapes": dict(group_counts),
        "own_decisions": decision_coverage, "own_decisions_all_for_full_replay": decision_limit is None,
        "decision_metrics": _decision_metric_summary(own_decisions),
        "decision_metrics_by_stage": by_stage,
        "event_counts": {"BASIC_TO_QUICK": len(quick_events), "QUICK_TO_SNIPER": len(sniper_events),
            "QUICK_TO_SNIPER_in_C050_oracle_adopted_group": len(adopted_sniper_events)},
        "all_seat_event_counts": {"BASIC_TO_QUICK": len(all_quick_events), "QUICK_TO_SNIPER": len(all_sniper_events)},
        "upgrade_events": events, "first_quick_to_sniper_event": first_sniper,
        "first_event_by_stage": {stage: next((e for e in sniper_events if e["stage"] == stage), None)
                                  for stage in ("0-159", "160-319", "320-511")}}


def _arm_report(name: str, directory: Path, seeds: list[int], actor_label: str,
                opponent_label: str, adoptions: dict, limit_games: int | None,
                decision_limit: int | None) -> dict:
    games, invalid = [], []
    for seed in seeds[:limit_games] if limit_games is not None else seeds:
        for suffix in ("", "r"):
            path = directory / f"{seed}{suffix}.log"
            try:
                games.append(_replay_game(path, seed, actor_label, opponent_label,
                    oracle_adoptions=adoptions if name == "c050" else None,
                    decision_limit=decision_limit))
            except (OSError, UnicodeError, ValueError, KeyError, RuntimeError) as exc:
                invalid.append({"seed": seed, "suffix": suffix, "path": str(path),
                                "reason": f"{type(exc).__name__}: {exc}"})
                print(f"[trajectory] invalid {name} seed={seed}{suffix}: {exc}", flush=True)
    metric_keys = ("holding_quick", "coins_ge_200", "holding_quick_and_coins_ge_200",
        "direct_quick_to_sniper_legal", "coins_ge_260_and_basic_to_quick_legal",
        "no_direct_sniper_but_downgrade_unlock_exists", "native_class_availability.sniper_class_8")
    den = sum(int(g["own_decisions"]) for g in games)
    metrics = {key: {"count": sum(int(g["decision_metrics"][key]["count"]) for g in games),
                     "denominator": den,
                     "rate": sum(int(g["decision_metrics"][key]["count"]) for g in games)/den if den else None}
               for key in metric_keys}
    stage_metrics = {}
    for stage in ("0-159", "160-319", "320-511"):
        stage_den = sum(int(g["decision_metrics_by_stage"][stage]["decision_denominator"]) for g in games)
        stage_metrics[stage] = {"decision_denominator": stage_den,
            **{key: {"count": sum(int(g["decision_metrics_by_stage"][stage][key]["count"]) for g in games),
                     "rate": sum(int(g["decision_metrics_by_stage"][stage][key]["count"]) for g in games)/stage_den if stage_den else None}
               for key in metric_keys}}
    by_actor_seat = {}
    for seat in (0, 1):
        subset = [g for g in games if int(g["actor_seat"]) == seat]
        seat_den = sum(int(g["own_decisions"]) for g in subset)
        by_actor_seat[str(seat)] = {"games": len(subset), "decision_denominator": seat_den,
            **{key: {"count": sum(int(g["decision_metrics"][key]["count"]) for g in subset),
                     "rate": sum(int(g["decision_metrics"][key]["count"]) for g in subset)/seat_den if seat_den else None}
               for key in metric_keys}}
    return {"name": name, "directory": str(directory), "seeds_requested": seeds,
        "games_requested": len(seeds)*2, "games_replayed": len(games), "invalid_games": invalid,
        "terminal_native_valid_games": len(games),
        "actor_decision_denominator": den, "decision_metrics": metrics,
        "decision_metrics_by_stage": stage_metrics, "by_actor_seat": by_actor_seat,
        "event_totals": {"BASIC_TO_QUICK": sum(g["event_counts"]["BASIC_TO_QUICK"] for g in games),
            "QUICK_TO_SNIPER": sum(g["event_counts"]["QUICK_TO_SNIPER"] for g in games),
            "C050_oracle_adopted_QUICK_TO_SNIPER": sum(g["event_counts"]["QUICK_TO_SNIPER_in_C050_oracle_adopted_group"] for g in games)},
        "games": games}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--c050-dir", type=Path, default=C050_DIR)
    ap.add_argument("--c050-seeds", default="8750500-8750507")
    ap.add_argument("--c050-label", default=M52_LABEL)
    ap.add_argument("--c050-opponent", default=RUNNERUP)
    ap.add_argument("--c050-oracle-audit", type=Path, default=C050_AUDIT)
    ap.add_argument("--c002-dir", type=Path, default=None,
                    help="optional paired C002-vs-runnerup seed-seat games")
    ap.add_argument("--c002-seeds", default="8750500-8750507")
    ap.add_argument("--c002-label", default=M52_LABEL)
    ap.add_argument("--c002-opponent", default=RUNNERUP)
    ap.add_argument("--c040-dir", type=Path, default=C040_DIR)
    ap.add_argument("--c040-seeds", default="8750300-8750307")
    ap.add_argument("--c040-label", default=C040_LABEL)
    ap.add_argument("--c040-opponent", default=RUNNERUP)
    ap.add_argument("--limit-games-per-arm", type=int, default=None,
                    help="smoke cap by seed (still replays both seats)")
    ap.add_argument("--decision-limit", type=int, default=None,
                    help="smoke cap decisions before census only; still replays and validates the full game")
    ap.add_argument("--no-c050-oracle-audit", action="store_true")
    args = ap.parse_args()
    os.environ.update({"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                       "AZAI_S1HP_TOPK":"24","AZAI_S1HP_TIEBREAK":"x"})
    candidate_seeds = list(range(int(args.c050_seeds.split("-")[0]), int(args.c050_seeds.split("-")[1])+1)) if "-" in args.c050_seeds else [int(x) for x in args.c050_seeds.split(",")]
    c002_seeds = list(range(int(args.c002_seeds.split("-")[0]), int(args.c002_seeds.split("-")[1])+1)) if "-" in args.c002_seeds else [int(x) for x in args.c002_seeds.split(",")]
    c040_seeds = list(range(int(args.c040_seeds.split("-")[0]), int(args.c040_seeds.split("-")[1])+1)) if "-" in args.c040_seeds else [int(x) for x in args.c040_seeds.split(",")]
    audit_path = None if args.no_c050_oracle_audit else resolve_path(args.c050_oracle_audit)
    adoptions, oracle_audit_summary = _oracle_adoptions(audit_path)
    started = time.perf_counter()
    reports = {"c050": _arm_report("c050", resolve_path(args.c050_dir), candidate_seeds,
        args.c050_label, args.c050_opponent, adoptions, args.limit_games_per_arm, args.decision_limit),
        "c040_control": _arm_report("c040_control", resolve_path(args.c040_dir), c040_seeds,
        args.c040_label, args.c040_opponent, {}, args.limit_games_per_arm, args.decision_limit)}
    if args.c002_dir is not None:
        if c002_seeds != candidate_seeds:
            raise ValueError("paired C002 and C050 seed ranges must be identical")
        reports["c002_paired_control"] = _arm_report("c002", resolve_path(args.c002_dir), c002_seeds,
            args.c002_label, args.c002_opponent, {}, args.limit_games_per_arm, args.decision_limit)
    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"plan": "docs/plan_c050_sniper_trajectory_20261212.md",
        "scope": "bullets 1-2 only; no SNIPER lifecycle/cooldown/fire estimate",
        "strict_replay_method": "both seats each round; native can_apply_cold with exact pending triple prefix is authoritative; dry/cold differences are logged; full operation_list native accepted-count check; terminal winner and both HP matched",
        "c050_oracle_audit_crosscheck": oracle_audit_summary,
        "arms": reports,
        "paired_seed_join": _paired_summary(reports.get("c050"), reports.get("c002_paired_control")),
        "elapsed_s": time.perf_counter()-started, "single_thread": True}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"oracle_audit":oracle_audit_summary,
        "arms":{k:{"games_replayed":v["games_replayed"],"games_requested":v["games_requested"],
                    "invalid_games":v["invalid_games"],"event_totals":v["event_totals"]} for k,v in reports.items()},
        "paired_seed_join":out["paired_seed_join"],"elapsed_s":out["elapsed_s"],"output":str(out_path)},
        ensure_ascii=False,indent=2),flush=True)
    return 1 if any(v["invalid_games"] for v in reports.values()) else 0


def _paired_summary(candidate: dict | None, control: dict | None) -> dict | None:
    if candidate is None or control is None:
        return None
    a = {(int(g["seed"]), int(g["actor_seat"])): g for g in candidate["games"]}
    b = {(int(g["seed"]), int(g["actor_seat"])): g for g in control["games"]}
    common = sorted(set(a) & set(b))
    joined = []
    for key in common:
        ag, bg = a[key], b[key]
        joined.append({"seed":key[0],"seat":key[1],"c050_decisions":ag["own_decisions"],
            "c002_decisions":bg["own_decisions"],"c050_events":ag["event_counts"],"c002_events":bg["event_counts"]})
    metric_names = ("holding_quick", "coins_ge_200", "holding_quick_and_coins_ge_200",
        "direct_quick_to_sniper_legal", "coins_ge_260_and_basic_to_quick_legal",
        "no_direct_sniper_but_downgrade_unlock_exists")
    metric_deltas = {name: {"sum_count_delta_C050_minus_C002": sum(
        int(a[k]["decision_metrics"][name]["count"]) - int(b[k]["decision_metrics"][name]["count"])
        for k in common), "paired_games": len(common)} for name in metric_names}
    event_names = ("BASIC_TO_QUICK", "QUICK_TO_SNIPER")
    event_deltas = {name: sum(int(a[k]["event_counts"][name]) - int(b[k]["event_counts"][name]) for k in common)
                   for name in event_names}
    return {"matching_seed_seat_games":len(common),"candidate_games":len(a),"control_games":len(b),
        "complete_expected_pairing": len(common) == len(candidate["seeds_requested"])*2,
        "paired_opportunity_count_deltas_C050_minus_C002": metric_deltas,
        "paired_event_count_deltas_C050_minus_C002": event_deltas,
        "c050_vs_c002_joins":joined,
        "note":"opportunity counts are available per-game/stage; the join preserves identical seed and actor seat when paired games are complete"}


if __name__ == "__main__":
    raise SystemExit(main())
