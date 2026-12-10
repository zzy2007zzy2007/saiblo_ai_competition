"""C029: rerun C028 route roots with a post-upgrade SNIPER leaf bonus."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "training_history" / "c002_quick_sniper_branches_20261209"
OUT_DEFAULT = ROOT / "training_history" / "c002_sniper_leaf_bonus_c029_20261210"
BONUS_HP = 100.0
WORKERS_MAX = 8
for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import c002_quick_sniper_branches as c028  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402


def _run_one(root: dict, raw_dir: Path, tag: str, rounds: int = 512) -> dict:
    rec = c028._run_one(
        root, "route", raw_dir, tag, rounds,
        env_extra={"AZAI_C029_SNIPER_LEAF_BONUS_HP": str(BONUS_HP)},
    )
    progress = []
    armed = False
    activated = False
    for rel in rec.get("stderr_files", []):
        path = ROOT / rel
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "[c029_sniper_bonus] armed " in line:
                armed = True
            if "[c029_sniper_bonus] active " in line:
                activated = True
            if "[c029_sniper_bonus] progress " in line:
                progress.append(line.strip())
    progress_stats = {}
    if progress:
        match = re.search(r"active_searches=(\d+) searches_with_bonus_leaf=(\d+) "
                          r"bonus_leaf_states=(\d+) bonus_leaf_calls=(\d+)", progress[-1])
        if match:
            progress_stats = {
                "active_searches": int(match[1]), "searches_with_bonus_leaf": int(match[2]),
                "bonus_leaf_states": int(match[3]), "bonus_leaf_calls": int(match[4]),
                "progress_rows": len(progress),
            }
    rec.update({"c029_armed": armed, "c029_activated": activated,
                "c029_progress_stats": progress_stats,
                "c029_first_progress": progress[0] if progress else None,
                "c029_last_progress": progress[-1] if progress else None})
    rec["valid"] = bool(rec["valid"] and armed and activated and progress
                        and progress_stats.get("progress_rows") == progress_stats.get("active_searches"))
    return rec


def _tower_terminal_state(log_path: Path, seed: int, player: int, tower_id: int,
                          sniper_round: int) -> dict:
    """Replay from the verified upgrade and summarize its remaining life and cooldown resets."""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.game_state_facade import GameStateFacade

    actions = c027._trace_actions(log_path)
    sniper_key = (int(sniper_round), int(player))
    if [12, int(tower_id), 23] not in actions.get(sniper_key, []):
        raise RuntimeError(f"verified SNIPER action missing at {sniper_key} for tower {tower_id}")
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    last_seen = None
    last_sniper_seen_round = None
    first_missing_or_changed = None
    started = False
    lifetime_rounds_as_sniper = 0
    confirmed_shots = 0
    unobservable_fatal_round_shots = 0

    def observe(rnd: int):
        nonlocal last_seen, last_sniper_seen_round, first_missing_or_changed
        if not started:
            return
        tower = next((t for t in state.towers_of(player) if int(t.tower_id) == tower_id), None)
        if tower is None:
            if first_missing_or_changed is None:
                first_missing_or_changed = {"round": rnd, "status": "destroyed_or_absent"}
            return
        last_seen = {"round": rnd, "type": int(tower.tower_type), "hp": int(tower.hp),
                     "cooldown_clock": float(tower.cooldown_clock)}
        if int(tower.tower_type) == 23:
            last_sniper_seen_round = rnd
        elif first_missing_or_changed is None:
            first_missing_or_changed = {"round": rnd, "status": "type_changed"}

    for rnd in sorted({key[0] for key in actions}):
        if int(state.round_index) != rnd:
            raise RuntimeError(f"C029 replay round drift: state={state.round_index}, trace={rnd}")
        for side in (0, 1):
            ops = actions.get((rnd, side))
            if ops is None:
                continue
            observe(rnd)
            native_ops = [Operation(OperationType(int(k)), int(a0), int(a1)) for k, a0, a1 in ops]
            state.apply_operation_list(side, native_ops)
            if (rnd, side) == sniper_key:
                started = True
            observe(rnd)
            if state.terminal:
                break
        if state.terminal:
            break
        before = next((t for t in state.towers_of(player) if started and int(t.tower_id) == tower_id), None)
        before_cd = None if before is None or int(before.tower_type) != 23 else float(before.cooldown_clock)
        if before_cd is not None:
            # Count a tower-round when it entered attack/move resolution alive as SNIPER.
            lifetime_rounds_as_sniper += 1
        state.advance_round()
        # Any tower change caused by the round's attack/move resolution belongs
        # to this resolution round, matching the action trace's round labels.
        observe(rnd)
        after = next((t for t in state.towers_of(player) if started and int(t.tower_id) == tower_id), None)
        if (before_cd is not None and after is not None and int(after.tower_type) == 23
                and before_cd < 2.0 and float(after.cooldown_clock) == 2.0):
            # Sniper speed is 2; get_cd rises to 2 only after its attack timer resets.
            confirmed_shots += 1
        elif before_cd is not None and before_cd < 2.0 and after is None:
            # It may have fired in attack_ants and then been destroyed during the same resolution.
            unobservable_fatal_round_shots += 1
        if state.terminal:
            break
    terminal_tower = next((t for t in state.towers_of(player) if int(t.tower_id) == tower_id), None)
    terminal = None if terminal_tower is None else {
        "type": int(terminal_tower.tower_type), "hp": int(terminal_tower.hp),
    }
    return {"terminal_tower": terminal, "last_seen": last_seen,
            "first_missing_or_changed": first_missing_or_changed,
            "terminal_state": bool(state.terminal), "verified_sniper_round": int(sniper_round),
            "lifetime_rounds_as_sniper": int(lifetime_rounds_as_sniper),
            "confirmed_attack_cooldown_resets": int(confirmed_shots),
            "possible_shots_unobservable_in_fatal_resolution": int(unobservable_fatal_round_shots)}


def _bundle_ops_at(trace: dict, root: dict, round_no: int):
    return trace.get((int(round_no), int(root["player"])))


def _bootstrap_seed_ci(rows: list[dict], key: str, n_boot: int = 20000):
    import random
    by_seed = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), []).append(float(row[key]))
    seeds = list(by_seed)
    if len(seeds) < 2:
        return None
    rng = random.Random(29121029)
    vals = []
    for _ in range(n_boot):
        sampled = [seeds[rng.randrange(len(seeds))] for _ in seeds]
        pooled = [v for seed in sampled for v in by_seed[seed]]
        vals.append(sum(pooled) / len(pooled))
    vals.sort()
    return [vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]]


def _analyze(roots: list[dict], records: list[dict], out_dir: Path) -> dict:
    old = json.loads((SOURCE / "comparison_summary.json").read_text(encoding="utf-8"))
    old_rows = {r["root_id"]: r for r in old["route_comparisons"]}
    by_id = {r["root_id"]: r for r in records}
    comparisons = []
    for root in roots:
        rec = by_id[root["id"]]
        prev = old_rows[root["id"]]
        row = {
            "root_id": root["id"], "seed": root["seed"], "player": root["player"],
            "round": root["round"], "followup_round": rec.get("followup_round"),
            "source_c002_win": root["source_c002_win"],
            "c028_stock_win": prev["stock_c002_win"], "c028_quick_win": prev["quick_c002_win"],
            "c028_route_win": prev["route_c002_win"], "c029_win": rec.get("c002_win"),
            "c028_stock_hp_diff": prev["stock_hp_diff"], "c028_quick_hp_diff": prev["quick_hp_diff"],
            "c028_route_hp_diff": prev["route_hp_diff"], "c029_hp_diff": rec.get("c002_hp_diff"),
            "delta_c029_vs_c028_route_hp": rec.get("c002_hp_diff") - prev["route_hp_diff"],
            "delta_c029_vs_c028_quick_hp": rec.get("c002_hp_diff") - prev["quick_hp_diff"],
            "delta_c029_vs_c028_stock_hp": rec.get("c002_hp_diff") - prev["stock_hp_diff"],
            "c029_valid": rec["valid"], "bonus_progress": rec["c029_last_progress"],
            "followup_status": rec["followup_status"],
        }
        trace_c028 = c027._trace_actions(ROOT / SOURCE / "raw" / f"{root['id']}_route_r512.log")
        trace_c029 = c027._trace_actions(ROOT / rec["log"])
        after_route_turn = (int(rec["followup_round"]) + 1) if rec.get("followup_round") is not None else None
        sniper_round = rec.get("followup_round")
        through_sniper = [key for key in set(trace_c028) | set(trace_c029)
                          if sniper_round is not None
                          and (key[0] < int(sniper_round)
                               or (key[0] == int(sniper_round) and key[1] <= int(root["player"])))]
        row["c028_route_prefix_mismatches_through_sniper"] = sum(
            trace_c028.get(key) != trace_c029.get(key) for key in through_sniper)
        row["first_post_sniper_stock_action_c028"] = (
            _bundle_ops_at(trace_c028, root, after_route_turn) if after_route_turn is not None else None)
        row["first_post_sniper_action_c029"] = (
            _bundle_ops_at(trace_c029, root, after_route_turn) if after_route_turn is not None else None)
        row["first_post_sniper_action_changed"] = (
            row["first_post_sniper_action_c029"] != row["first_post_sniper_stock_action_c028"])
        post_sniper_actions = [ops for (rnd, side), ops in trace_c029.items()
                               if side == int(root["player"]) and rec.get("followup_round") is not None
                               and rnd > int(rec["followup_round"])]
        row["post_sniper_own_decisions"] = len(post_sniper_actions)
        row["post_sniper_hold_decisions"] = sum(not ops for ops in post_sniper_actions)
        row["post_sniper_downgrade_decisions"] = sum(any(int(op[0]) == 13 for op in ops)
                                                       for ops in post_sniper_actions)
        row["target_tower_downgrade_actions"] = sum(
            int(op[0]) == 13 and int(op[1]) == int(root["tower_id"])
            for ops in post_sniper_actions for op in ops)
        row["terminal_tower"] = _tower_terminal_state(
            ROOT / rec["log"], int(root["seed"]), int(root["player"]), int(root["tower_id"]),
            int(rec["followup_round"]))
        comparisons.append(row)

    metrics = {}
    for key in ("delta_c029_vs_c028_route_hp", "delta_c029_vs_c028_quick_hp",
                "delta_c029_vs_c028_stock_hp"):
        vals = [float(r[key]) for r in comparisons]
        metrics[key] = {"n": len(vals), "mean": statistics.mean(vals),
                        "positive_equal_negative": [sum(v > 0 for v in vals), sum(v == 0 for v in vals),
                                                     sum(v < 0 for v in vals)],
                        "seed_cluster_bootstrap_95": _bootstrap_seed_ci(comparisons, key)}
    summary = {
        "roots": len(roots), "runs": len(records), "valid": sum(r["valid"] for r in records),
        "invalid": [r["job_id"] for r in records if not r["valid"]],
        "terminal": sum(bool(r.get("terminal")) for r in records),
        "bonus_hp": BONUS_HP, "critic_gamma": 0.99, "horizon": 16, "rollouts": 64,
        "followup_status": {k: sum(r["followup_status"] == k for r in records)
                            for k in sorted({r["followup_status"] for r in records})},
        "all_prefix_exact": all(r["prefix_exact"] for r in records),
        "all_sniper_ops_verified": all(r["followup_operation_seen"] for r in records),
        "all_route_prefixes_exact_through_sniper": all(
            r["c028_route_prefix_mismatches_through_sniper"] == 0 for r in comparisons),
        "all_bonus_armed_and_activated": all(r["c029_armed"] and r["c029_activated"] for r in records),
        "bonus_telemetry": {
            "active_searches": sum(r["c029_progress_stats"].get("active_searches", 0) for r in records),
            "searches_with_bonus_leaf": sum(
                r["c029_progress_stats"].get("searches_with_bonus_leaf", 0) for r in records),
            "bonus_leaf_states": sum(r["c029_progress_stats"].get("bonus_leaf_states", 0)
                                      for r in records),
            "bonus_leaf_calls": sum(r["c029_progress_stats"].get("bonus_leaf_calls", 0)
                                     for r in records),
            "progress_rows": sum(r["c029_progress_stats"].get("progress_rows", 0) for r in records),
        },
        "post_sniper_own_decisions": sum(r["post_sniper_own_decisions"] for r in comparisons),
        "post_sniper_hold_decisions": sum(r["post_sniper_hold_decisions"] for r in comparisons),
        "post_sniper_downgrade_decisions": sum(
            r["post_sniper_downgrade_decisions"] for r in comparisons),
        "target_tower_downgrade_actions": sum(r["target_tower_downgrade_actions"]
                                               for r in comparisons),
        "paired_hp": metrics,
        "wins": {"c028_stock": sum(r["c028_stock_win"] for r in comparisons),
                 "c028_quick": sum(r["c028_quick_win"] for r in comparisons),
                 "c028_route": sum(r["c028_route_win"] for r in comparisons),
                 "c029_bonus": sum(bool(r["c029_win"]) for r in comparisons)},
        "first_post_sniper_action_changed": sum(bool(r["first_post_sniper_action_changed"])
                                                for r in comparisons),
        "comparisons": comparisons,
    }
    summary["valid"] = sum(
        bool(r["valid"] and next((c for c in comparisons if c["root_id"] == r["root_id"]), {})
             .get("c028_route_prefix_mismatches_through_sniper") == 0)
        for r in records)
    (out_dir / "comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _run(roots: list[dict], out_dir: Path, workers: int) -> dict:
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    results_path = raw_dir / "branch_results.jsonl"
    results_path.write_text("", encoding="utf-8")
    records = []
    print(f"[run] roots={len(roots)} jobs={len(roots)} workers={workers} "
          f"bonus_hp={BONUS_HP} variants=C029-route-only", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_one, root, raw_dir, "C029_FORMAL"): root for root in roots}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            rec = future.result()
            records.append(rec)
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[progress] {i}/{len(roots)} {rec['job_id']} valid={rec['valid']} "
                  f"terminal={rec.get('terminal')} hp_diff={rec.get('c002_hp_diff')} "
                  f"followup={rec['followup_status']} elapsed={rec['elapsed_s']/60:.1f}m",
                  flush=True)
    summary = _analyze(roots, records, out_dir)
    (out_dir / "run_summary.json").write_text(
        json.dumps({k: summary[k] for k in ("roots", "runs", "valid", "invalid", "terminal",
                                               "bonus_hp", "critic_gamma", "horizon", "rollouts",
                                               "followup_status", "all_prefix_exact",
                                               "all_sniper_ops_verified",
                                               "all_route_prefixes_exact_through_sniper",
                                               "all_bonus_armed_and_activated", "bonus_telemetry",
                                               "post_sniper_own_decisions", "post_sniper_hold_decisions",
                                               "post_sniper_downgrade_decisions",
                                               "target_tower_downgrade_actions")},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps({k: summary[k] for k in ('roots','runs','valid','terminal','paired_hp','wins')}, ensure_ascii=False)}",
          flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "run"), required=True)
    parser.add_argument("--workers", type=int, default=WORKERS_MAX)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    if not 1 <= args.workers <= WORKERS_MAX:
        parser.error(f"--workers must be in 1..{WORKERS_MAX}")
    roots = json.loads((SOURCE / "roots.json").read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE / "roots.json", args.out_dir / "roots.json")
    if args.phase == "smoke":
        root = roots[0]
        horizon = min(512, int(root["round"]) + 8)
        rec = _run_one(root, args.out_dir / "smoke", "C029_SMOKE", horizon)
        (args.out_dir / "smoke_summary.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        smoke_summary = {k: rec.get(k) for k in (
            "job_id", "valid", "prefix_exact", "followup_operation_seen", "followup_round",
            "c029_armed", "c029_activated", "c029_last_progress")}
        print(f"[smoke] {json.dumps(smoke_summary, ensure_ascii=False)}", flush=True)
        return 0 if rec["valid"] else 2
    summary = _run(roots, args.out_dir, args.workers)
    return 0 if (summary["valid"] == summary["runs"]
                 and summary["all_route_prefixes_exact_through_sniper"]
                 and summary["all_sniper_ops_verified"]
                 and summary["all_bonus_armed_and_activated"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
