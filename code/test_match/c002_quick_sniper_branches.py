"""Same-state C002 BASIC->QUICK and delayed QUICK->SNIPER continuations."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DEFAULT = ROOT / "training_history" / "c002_quick_sniper_branches_20261209"
SOURCE_DIRS = (
    ROOT / "match_results" / "ladder_logs" / "E3_G99_CRITICLEAF_VS_RUNNERUP_16",
    ROOT / "match_results" / "ladder_logs" / "C002_M52_RU_15_22_J8_20261203",
)
M52_AI = ROOT / "code" / "test_match" / "az_bridge_ai_m52_criticleaf.py"
RU_AI = (ROOT / "其他版本ai" / "saiblo-30th-AI" / "Game1" / "antgame_ai_cpp"
         / "cpp_lure_v4" / "build" / "ai_cpp_lure_v4.exe")
CRITIC = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
LABEL = "az_bridge_ai_m52_criticleaf"
MAX_WORKERS = 8

for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import branch_c002_vs_runnerup as c027  # noqa: E402


def _source_games() -> list[dict]:
    games = []
    for source_dir in SOURCE_DIRS:
        for path in sorted(source_dir.glob("*.log")):
            game = c027._parse_game(path)
            game["source_path"] = str(path.relative_to(ROOT))
            game["source_group"] = source_dir.name
            games.append(game)
    return sorted(games, key=lambda g: (g["seed"], g["player"], g["source_path"]))


def _quick_positions(menu, state, player: int) -> list[list[int]]:
    from my_ai.az_intent import ppo_v3_pos as P

    positions = menu.positions(state, player, 5)
    result = []
    for pos in positions:
        op = P._pos_to_operation(pos)
        if op is None or int(op.op_type) != 12 or int(op.arg1) != 2:
            continue
        triple = [int(op.op_type), int(op.arg0), int(op.arg1)]
        if triple not in result and c027._is_legal(state, player, triple):
            result.append(triple)
    return result


def prepare(out_dir: Path) -> dict:
    bridge = c027._setup_bridge()
    games = _source_games()
    inventory = []
    roots = []
    for game in games:
        own_rounds = sorted({int(r) for r, p in game["actions"] if p == game["player"]})
        searcher, _, _ = bridge.build_engine(game["seed"], game["player"])
        menu = searcher.candidate_fn
        if menu is None:
            raise RuntimeError(f"missing C002 PPO menu for {game['source_path']}")
        accepted = None
        reason_counts: dict[str, int] = {}
        for rnd, player, state in c027.replay_decisions(game["path"], game["seed"], set(own_rounds)):
            if int(player) != int(game["player"]):
                continue
            if (int(rnd), int(player)) not in game["actions"]:
                continue
            if int(state.coins[player]) < 260:
                reason_counts["coins_below_260"] = reason_counts.get("coins_below_260", 0) + 1
                continue
            quick_ops = _quick_positions(menu, state, player)
            if not quick_ops:
                reason_counts["no_legal_basic_to_quick"] = reason_counts.get("no_legal_basic_to_quick", 0) + 1
                continue
            row_action = game["actions"][(int(rnd), int(player))]
            searcher._decision_idx = int(rnd)
            stock_result = searcher.search(state, player, temperature=1e-6)
            stock_ops = [c027._bundle_ops(b) for b in stock_result.bundles]
            idx = int(stock_result.chosen_index)
            stock = stock_ops[idx] if 0 <= idx < len(stock_ops) else []
            if stock != row_action:
                reason_counts["stock_action_mismatch"] = reason_counts.get("stock_action_mismatch", 0) + 1
                continue
            fingerprint, rng_state = c027.state_fingerprint(state)
            quick = quick_ops[0]
            accepted = {
                "id": f"s{game['seed']}_p{game['player']}_{int(rnd)}_quick_sniper",
                "source_path": game["source_path"],
                "source_group": game["source_group"],
                "game": game["game"],
                "seed": int(game["seed"]),
                "player": int(game["player"]),
                "runnerup_first": bool(game["runnerup_first"]),
                "round": int(rnd),
                "stage": c027.stage_of(int(rnd)),
                "coins_before": int(state.coins[player]),
                "stock_action": stock,
                "quick_action": [quick],
                "tower_id": int(quick[1]),
                "quick_positions_ranked": quick_ops,
                "expected_state_sha256": fingerprint,
                "engine_rng_state": int(rng_state),
                "source_c002_win": bool(game["c002_win"]),
                "source_winner": game["winner"],
                "source_final_hp": [int(v) for v in game["base_hp"]],
                "source_final_hp_diff_c002": int(game["base_hp"][game["player"]]
                                                  - game["base_hp"][1 - game["player"]]),
                "stock_already_has_selected_quick": quick in stock,
            }
            break
        inventory.append({
            "source_path": game["source_path"], "source_group": game["source_group"],
            "game": game["game"], "seed": int(game["seed"]), "player": int(game["player"]),
            "eligible": accepted is not None, "root_id": accepted["id"] if accepted else None,
            "reason_counts_before_acceptance": reason_counts,
        })
        if accepted is not None:
            roots.append(accepted)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "roots.json").write_text(json.dumps(roots, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "source_logs": len(games), "eligible_roots": len(roots),
        "source_groups": {g: sum(r["source_group"] == g for r in roots) for g in (p.name for p in SOURCE_DIRS)},
        "by_seed": {str(s): sum(r["seed"] == s for r in roots) for s in range(7, 23)},
        "by_player": {str(p): sum(r["player"] == p for r in roots) for p in (0, 1)},
        "by_stage": {s: sum(r["stage"] == s for r in roots) for s in ("early", "mid", "late")},
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _parse_result(text: str) -> dict | None:
    m = re.search(r"RESULT seed=\d+ .*?winner=(\S+) winner_side=(\S+) verdict=(\S+) "
                  r"engine_winner=(\S+) rounds=(\d+) terminal=(\w+) "
                  r"base_hp=(\d+),(\d+).*?illegal=(\d+)", text)
    if not m:
        return None
    winner, winner_side, verdict, engine_winner, rounds, terminal, hp0, hp1, illegal = m.groups()
    return {"winner": winner, "winner_side": winner_side, "verdict": verdict,
            "engine_winner": engine_winner, "rounds": int(rounds), "terminal": terminal == "True",
            "base_hp": [int(hp0), int(hp1)], "illegal": int(illegal)}


def _run_one(root: dict, variant: str, raw_dir: Path, tag_prefix: str, max_rounds: int = 512,
             env_extra: dict[str, str] | None = None) -> dict:
    game_path = ROOT / root["source_path"]
    game = c027._parse_game(game_path)
    if variant == "stock":
        replacement = root["stock_action"]
    else:
        replacement = root["quick_action"]
    job_id = f"{root['id']}_{variant}_r{max_rounds}"
    tag = f"{tag_prefix}_{job_id}".replace("-", "_")
    spec_path = raw_dir / "specs" / f"{job_id}.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "id": job_id, "seed": root["seed"], "player": root["player"],
        "round": root["round"], "expected_stock": root["stock_action"],
        "expected_state_sha256": root["expected_state_sha256"], "replacement": replacement,
    }
    if variant == "route":
        spec["followup"] = {"tower_id": root["tower_id"], "target_type": 23, "minimum_coins": 200}
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    env_values = {
        "AZAI_LEAF_CRITIC_CKPT": CRITIC,
        "AZAI_LEAF_CRITIC_GAMMA": "0.99",
        "AZAI_LEAF_CRITIC_HP_SCALE": "1.0",
        "AZAI_BRANCH_SPEC": str(spec_path.resolve()),
    }
    if env_extra:
        env_values.update({str(key): str(value) for key, value in env_extra.items()})
    ai_env = ";".join(f"{k}={v}" for k, v in env_values.items())
    token = f"{root['seed']}r" if root["runnerup_first"] else str(root["seed"])
    cmd = [sys.executable, "-u", str(ROOT / "code" / "test_match" / "match_via_sdk.py"),
           "--trace-ops", f"--rounds={int(max_rounds)}", f"--ai0={M52_AI}", f"--ai1={RU_AI}",
           f"--ai0-env={ai_env}", token]
    env = os.environ.copy()
    env.update({"MVS_STDERR_SUFFIX": "1", "MVS_DEC_LAT": "1", "DSH_PROGRESS_SUFFIX": f"_{tag}"})
    out_path = raw_dir / f"{job_id}.log"
    t0 = time.monotonic()
    try:
        with out_path.open("wb") as output:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=output,
                                  stderr=subprocess.STDOUT, timeout=5400, check=False)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        rc = 124
    elapsed = time.monotonic() - t0
    source_game = {**game, "source_path": root["source_path"]}
    prefix_ok, prefix_note = c027._check_prefix(source_game, out_path, root["round"], root["player"])
    text = out_path.read_text(encoding="utf-8", errors="replace")
    result = _parse_result(text)
    stderr_paths = sorted((ROOT / "match_results").glob(
        f"ai*_az_bridge_ai_m52_criticleaf_seed{root['seed']}_{tag}.stderr.log"))
    stderr_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in stderr_paths)
    root_marker = f"[branch] applied id={job_id} " in stderr_text
    action_trace = c027._trace_actions(out_path)
    root_action_seen = action_trace.get((root["round"], root["player"])) == replacement
    follow_events = [line.strip() for line in stderr_text.splitlines() if "[branch_followup]" in line]
    applied_event = next((line for line in follow_events
                          if f"[branch_followup] applied id={job_id} " in line), None)
    follow_applied = applied_event is not None
    applied_round = None
    applied_operation_seen = False
    same_as_stock = None
    if applied_event is not None:
        m = re.search(r"round=(\d+).*?tower_id=(\d+).*?same_as_stock=(\d+)", applied_event)
        if m:
            applied_round, event_tower, same_as_stock = int(m[1]), int(m[2]), bool(int(m[3]))
            applied_operation_seen = [12, event_tower, 23] in action_trace.get((applied_round, root["player"]), [])
    follow_final = next((line for line in reversed(follow_events) if " final " in line), None)
    if variant == "route":
        if follow_applied and applied_operation_seen:
            follow_status = "applied_same_as_stock" if same_as_stock else "applied_changed_stock"
        elif any("status=tower_destroyed" in line for line in follow_events):
            follow_status = "tower_destroyed"
        elif any("status=tower_changed" in line for line in follow_events):
            follow_status = "tower_changed"
        elif result and result["terminal"]:
            waiting = next((line for line in reversed(follow_events) if "[branch_followup] waiting " in line), None)
            if waiting and "reason=insufficient_coins" in waiting:
                follow_status = "terminal_unaffordable"
            elif waiting and "reason=not_legal" in waiting:
                follow_status = "terminal_not_legal"
            elif follow_events:
                follow_status = "terminal_wait_marker_without_reason"
            else:
                follow_status = "terminal_before_first_check"
        else:
            follow_status = "unresolved_missing_marker"
    else:
        follow_status = "not_applicable"
    full_run = int(max_rounds) >= 512
    valid = bool(rc == 0 and prefix_ok and root_marker and root_action_seen and result
                 and result["illegal"] == 0
                 and (not full_run or (result["terminal"] and result["verdict"] == "engine")))
    if variant == "route" and follow_status == "unresolved_missing_marker":
        valid = False
    if variant == "route" and follow_applied and not applied_operation_seen:
        valid = False
    natural_sniper_rounds = [int(rnd) for (rnd, pl), ops in action_trace.items()
                             if pl == root["player"] and rnd > int(root["round"])
                             and [12, int(root["tower_id"]), 23] in ops
                             and not (variant == "route" and rnd == applied_round and not same_as_stock)]
    rec = {
        "job_id": job_id, "root_id": root["id"], "variant": variant,
        "source_path": root["source_path"], "seed": root["seed"], "player": root["player"],
        "round": root["round"], "tower_id": root["tower_id"], "root_replacement": replacement,
        "returncode": rc, "elapsed_s": elapsed, "prefix_exact": prefix_ok,
        "prefix_note": prefix_note, "branch_marker": root_marker,
        "root_action_seen": root_action_seen, "followup_status": follow_status,
        "followup_applied": follow_applied, "followup_events": follow_events,
        "followup_final_event": follow_final, "followup_round": applied_round,
        "followup_operation_seen": applied_operation_seen, "followup_same_as_stock": same_as_stock,
        "natural_same_tower_sniper_rounds": natural_sniper_rounds,
        "stderr_files": [str(p.relative_to(ROOT)) for p in stderr_paths],
        "log": str(out_path.relative_to(ROOT)), "valid": valid,
    }
    if result:
        rec.update(result)
        rec["c002_hp_diff"] = result["base_hp"][root["player"]] - result["base_hp"][1 - root["player"]]
        rec["c002_win"] = result["winner_side"] == f"p{root['player']}"
    return rec


def smoke(root: dict, out_dir: Path) -> dict:
    raw_dir = out_dir / "smoke"
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Root + 4 absolute rounds covers the next C002 own decision for the route.
    horizon = min(512, int(root["round"]) + 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(_run_one, root, variant, raw_dir, "C028_SMOKE", horizon)
                   for variant in ("stock", "quick", "route")]
        results = [future.result() for future in futures]
    for rec in results:
        if not rec["valid"]:
            raise RuntimeError(f"smoke branch invalid: {rec}")
    route = next(r for r in results if r["variant"] == "route")
    if not route["followup_applied"]:
        raise RuntimeError(f"smoke did not apply delayed SNIPER action: {route}")
    quick = next(r for r in results if r["variant"] == "quick")
    quick_trace = c027._trace_actions(ROOT / quick["log"])
    route_trace = c027._trace_actions(ROOT / route["log"])
    cutoff = (int(route["followup_round"]), int(root["player"]))
    prefix_keys = sorted({*quick_trace, *route_trace})
    prefix_diff = [key for key in prefix_keys if key < cutoff
                   and quick_trace.get(key) != route_trace.get(key)]
    quick_stock_at_followup = quick_trace.get(cutoff)
    route_marker_consistent = (route["followup_operation_seen"]
                               and route["followup_round"] > int(root["round"]))
    if prefix_diff or not route_marker_consistent:
        raise RuntimeError(f"smoke followup sequence mismatch: prefix_diff={prefix_diff[:1]} route={route}")
    route["quick_route_prefix_mismatches_before_followup"] = len(prefix_diff)
    route["quick_would_action_at_followup"] = quick_stock_at_followup
    summary = {"root_id": root["id"], "horizon": horizon, "results": results}
    (raw_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def run(roots: list[dict], out_dir: Path, workers: int = MAX_WORKERS) -> dict:
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(root, variant) for root in roots for variant in ("stock", "quick", "route")]
    result_path = raw_dir / "branch_results.jsonl"
    result_path.write_text("", encoding="utf-8")
    print(f"[run] roots={len(roots)} jobs={len(jobs)} workers={workers} variants=stock,quick,route", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_one, root, variant, raw_dir, "C028_FORMAL"): (root, variant)
                   for root, variant in jobs}
        for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            rec = fut.result()
            results.append(rec)
            with result_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[progress] {done}/{len(jobs)} {rec['job_id']} valid={rec['valid']} "
                  f"terminal={rec.get('terminal')} rounds={rec.get('rounds')} "
                  f"followup={rec['followup_status']} wall={rec['elapsed_s']/60:.1f}m", flush=True)
    status_counts = {}
    for rec in results:
        status_counts[rec["followup_status"]] = status_counts.get(rec["followup_status"], 0) + 1
    comparison = _audit_comparisons(roots, results, out_dir)
    summary = {"roots": len(roots), "jobs": len(jobs), "valid": sum(r["valid"] for r in results),
               "invalid": [r["job_id"] for r in results if not r["valid"]],
               "terminal_rows": sum(bool(r.get("terminal")) for r in results),
               "followup_status_rows": status_counts,
               "followup_applied": sum(bool(r["followup_applied"]) for r in results),
               "critic_gamma": 0.99, "rounds_max": 512, "workers": workers,
               "source_trace_exact_stock_roots": comparison["source_trace_exact_stock_roots"],
               "route_prefix_exact_quick_roots": comparison["route_prefix_exact_quick_roots"]}
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def _before_cutoff(actions: dict, cutoff: tuple[int, int]) -> dict:
    return {key: ops for key, ops in actions.items() if key < cutoff}


def _bootstrap_seed_ci(rows: list[dict], metric: str, n_boot: int = 20000) -> list[float] | None:
    import random

    by_seed: dict[int, list[float]] = {}
    for row in rows:
        value = row.get(metric)
        if value is not None:
            by_seed.setdefault(int(row["seed"]), []).append(float(value))
    clusters = [sum(values) / len(values) for values in by_seed.values() if values]
    if len(clusters) < 2:
        return None
    rng = random.Random(28091209)
    samples = []
    for _ in range(n_boot):
        draw = [clusters[rng.randrange(len(clusters))] for _ in range(len(clusters))]
        samples.append(sum(draw) / len(draw))
    samples.sort()
    return [samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]]


def _audit_comparisons(roots: list[dict], results: list[dict], out_dir: Path) -> dict:
    import statistics

    by_job = {r["job_id"]: r for r in results}
    root_pairs = []
    trace_cache: dict[str, dict] = {}
    source_cache: dict[str, dict] = {}
    for root in roots:
        variants = {name: by_job.get(f"{root['id']}_{name}_r512")
                    for name in ("stock", "quick", "route")}
        if any(value is None for value in variants.values()):
            continue
        traces = {}
        for name, rec in variants.items():
            traces[name] = trace_cache.setdefault(rec["log"],
                                                   c027._trace_actions(ROOT / rec["log"]))
        source = source_cache.get(root["source_path"])
        if source is None:
            source = c027._trace_actions(ROOT / root["source_path"])
            source_cache[root["source_path"]] = source
        stock_trace = traces["stock"]
        all_keys = sorted(set(source) | set(stock_trace))
        hist_mismatch = [key for key in all_keys if source.get(key) != stock_trace.get(key)]
        route, quick = variants["route"], variants["quick"]
        route_trace, quick_trace = traces["route"], traces["quick"]
        follow_round = route.get("followup_round")
        if follow_round is not None:
            cutoff = (int(follow_round), int(root["player"]))
            before_diff = [key for key in sorted(set(route_trace) | set(quick_trace))
                           if key < cutoff and route_trace.get(key) != quick_trace.get(key)]
            quick_would = quick_trace.get(cutoff)
            expected_sniper = [[12, int(root["tower_id"]), 23]]
            quick_would_pick_sniper = quick_would == expected_sniper
            route_full_match_if_no_change = None
        else:
            before_diff = []
            quick_would = None
            quick_would_pick_sniper = None
            route_full_match_if_no_change = route_trace == quick_trace
        stock, quick, route = variants["stock"], variants["quick"], variants["route"]
        root_pairs.append({
            "root_id": root["id"], "seed": int(root["seed"]), "player": int(root["player"]),
            "source_path": root["source_path"], "round": int(root["round"]), "stage": root["stage"],
            "source_c002_win": bool(root["source_c002_win"]),
            "stock_c002_win": stock.get("c002_win"), "quick_c002_win": quick.get("c002_win"),
            "route_c002_win": route.get("c002_win"),
            "stock_hp_diff": stock.get("c002_hp_diff"), "quick_hp_diff": quick.get("c002_hp_diff"),
            "route_hp_diff": route.get("c002_hp_diff"),
            "delta_quick_vs_stock_hp": (quick["c002_hp_diff"] - stock["c002_hp_diff"])
            if quick.get("c002_hp_diff") is not None and stock.get("c002_hp_diff") is not None else None,
            "delta_route_vs_quick_hp": (route["c002_hp_diff"] - quick["c002_hp_diff"])
            if route.get("c002_hp_diff") is not None and quick.get("c002_hp_diff") is not None else None,
            "delta_route_vs_stock_hp": (route["c002_hp_diff"] - stock["c002_hp_diff"])
            if route.get("c002_hp_diff") is not None and stock.get("c002_hp_diff") is not None else None,
            "source_stock_trace_exact": not hist_mismatch,
            "source_stock_trace_mismatches": len(hist_mismatch),
            "route_followup_status": route.get("followup_status"),
            "route_followup_round": follow_round,
            "route_same_as_stock": route.get("followup_same_as_stock"),
            "route_followup_op_verified": route.get("followup_operation_seen"),
            "quick_would_action_at_followup": quick_would,
            "quick_would_naturally_sniper_at_followup": quick_would_pick_sniper,
            "quick_route_prefix_mismatches_before_followup": len(before_diff),
            "quick_route_prefix_mismatch_first": before_diff[:1],
            "route_matches_quick_full_trace_if_no_followup": route_full_match_if_no_change,
            "stock_natural_same_tower_sniper_rounds": stock["natural_same_tower_sniper_rounds"],
            "quick_natural_same_tower_sniper_rounds": quick["natural_same_tower_sniper_rounds"],
        })
    metrics = {}
    for field in ("delta_quick_vs_stock_hp", "delta_route_vs_quick_hp", "delta_route_vs_stock_hp"):
        values = [float(r[field]) for r in root_pairs if r[field] is not None]
        metrics[field] = {
            "n": len(values), "mean": statistics.mean(values) if values else None,
            "positive_equal_negative": [sum(v > 0 for v in values), sum(v == 0 for v in values),
                                        sum(v < 0 for v in values)],
            "seed_cluster_bootstrap_95": _bootstrap_seed_ci(root_pairs, field),
        }
    summary = {
        "n_root_pairs": len(root_pairs),
        "source_trace_exact_stock_roots": sum(r["source_stock_trace_exact"] for r in root_pairs),
        "source_trace_mismatch_roots": [r["root_id"] for r in root_pairs if not r["source_stock_trace_exact"]],
        "route_prefix_exact_quick_roots": sum(r["quick_route_prefix_mismatches_before_followup"] == 0
                                               for r in root_pairs),
        "route_full_trace_matches_quick_when_no_followup": sum(
            r["route_matches_quick_full_trace_if_no_followup"] is True for r in root_pairs),
        "paired_hp": metrics,
        "routes_same_as_stock_at_followup": sum(bool(r["route_same_as_stock"]) for r in root_pairs),
        "route_comparisons": root_pairs,
    }
    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prepare", "smoke", "run"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()
    if args.workers < 1 or args.workers > MAX_WORKERS:
        ap.error(f"--workers must be in 1..{MAX_WORKERS}")
    if args.phase == "prepare":
        prepare(args.out_dir)
        return 0
    roots_path = args.out_dir / "roots.json"
    if not roots_path.exists():
        raise FileNotFoundError(f"run --phase prepare first: {roots_path}")
    roots = json.loads(roots_path.read_text(encoding="utf-8"))
    if args.phase == "smoke":
        if not roots:
            raise RuntimeError("no eligible roots")
        smoke(roots[0], args.out_dir)
        return 0
    summary = run(roots, args.out_dir, args.workers)
    return 0 if summary["valid"] == summary["jobs"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
