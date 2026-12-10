"""Fresh runner-up screen and gated terminal branches for C035."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c035_refund_quick_runnerup_terminal_20261210"
SELECTION_SEED = 34035
M52_AI = ROOT / "code" / "test_match" / "az_bridge_ai_m52_criticleaf.py"
RU_AI = (ROOT / "其他版本ai" / "saiblo-30th-AI" / "Game1" / "antgame_ai_cpp"
         / "cpp_lure_v4" / "build" / "ai_cpp_lure_v4.exe")
CRITIC = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"

for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import c032_lightning_timing as cohort  # noqa: E402
import collect_c034_refund_quick as c034  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402


def _norm_path(path) -> str:
    return os.path.normcase(str(path).replace("/", "\\"))


def _root_key(row: dict) -> tuple[str, int, int]:
    return _norm_path(row["path"]), int(row["player"]), int(row["round"])


def _stage(row: dict) -> int:
    return min(int(row["round"]) // 128, 2)


def _choose_fresh_roots(strata: dict, excluded_rows: list[dict], count: int = 12) -> tuple[list[dict], dict]:
    excluded = {_root_key(row) for row in excluded_rows if row.get("opponent") == "runnerup"}
    rows = [row for key, bucket in strata.items() if key[0] == "runnerup" for row in bucket
            if _root_key(row) not in excluded]
    rng = random.Random(SELECTION_SEED)
    for row in rows:
        row["stage"] = _stage(row)
    # Fixed 4-per-stage sample, 2-per-seat within each stage where possible.
    # Prefer new seeds and source logs; deterministic fallbacks relax seed/seat
    # balance only, never root exclusion or one-root-per-source-log.
    selected: list[dict] = []
    used_paths: set[str] = set()
    used_seeds: set[int] = set()
    relaxations: list[str] = []

    def take(pool: list[dict], need: int, label: str) -> list[dict]:
        rng.shuffle(pool)
        picked = []
        for want_new_seed in (True, False):
            for row in pool:
                path = _norm_path(row["path"])
                if path in used_paths or row in picked:
                    continue
                is_new_seed = int(row["seed"]) not in used_seeds
                if want_new_seed and not is_new_seed:
                    continue
                picked.append(row)
                used_paths.add(path)
                used_seeds.add(int(row["seed"]))
                if len(picked) >= need:
                    return picked
            if len(picked) < need and want_new_seed:
                relaxations.append(f"{label}:reused_seed")
        return picked

    for stage in (0, 1, 2):
        stage_picked = []
        for player in (0, 1):
            pool = [r for r in rows if _stage(r) == stage and int(r["player"]) == player]
            stage_picked.extend(take(pool, 2, f"stage{stage}_p{player}"))
        if len(stage_picked) < 4:
            relaxations.append(f"stage{stage}:relaxed_seat_balance")
            pool = [r for r in rows if _stage(r) == stage]
            stage_picked.extend(take(pool, 4 - len(stage_picked), f"stage{stage}_anyseat"))
        selected.extend(stage_picked)
    if len(selected) < count:
        relaxations.append("relaxed_stage_balance")
        pool = list(rows)
        selected.extend(take(pool, count - len(selected), "all_stages"))
    selected = selected[:count]
    if len(selected) != count:
        raise RuntimeError(f"Only {len(selected)} fresh runner-up roots available, need {count}")
    summary = {
        "selection_seed": SELECTION_SEED,
        "fresh_excluded_root_count": len(excluded),
        "eligible_fresh_root_count": len(rows),
        "selected_count": len(selected),
        "selected_unique_seeds": len({int(r["seed"]) for r in selected}),
        "selected_unique_source_logs": len({str(r["path"]) for r in selected}),
        "selected_by_stage": {str(s): sum(_stage(r) == s for r in selected) for s in (0, 1, 2)},
        "selected_by_seat": {str(p): sum(int(r["player"]) == p for r in selected) for p in (0, 1)},
        "selection_relaxations": relaxations,
    }
    for i, row in enumerate(selected):
        row["c035_id"] = (f"c035_s{int(row['seed'])}_p{int(row['player'])}_"
                           f"r{int(row['round'])}_{i:02d}")
        row["c034_root_excluded"] = False
    return selected, summary


def prepare(out_dir: Path) -> dict:
    bridge, _ = c034.setup_bridge()
    games = cohort._games()
    strata, game_index = c034.inventory(games)
    prior_path = ROOT / "training_history" / "c034_refund_quick_20261210" / "formal" / "roots.json"
    prior_rows = json.loads(prior_path.read_text(encoding="utf-8"))
    roots, summary = _choose_fresh_roots(strata, prior_rows)
    # Stable source references are all outcome-blind until this selection is frozen.
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "roots.json").write_text(json.dumps(roots, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["source_archive_games"] = len(games)
    summary["source_archive_groups"] = sorted({str(g.get("source_group", "")) for g in games
                                                if g.get("opponent") == "runnerup"})
    summary["selected_ids"] = [r["c035_id"] for r in roots]
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def _game_index(games: list[dict]) -> dict[str, dict]:
    result = {}
    for game in games:
        path = game.get("source_path", game.get("path"))
        result[_norm_path(path)] = game
    return result


def _group_legality(state, player: int, group: list[list[int]]) -> dict:
    if len(group) != 2 or int(group[0][0]) != 13 or int(group[1][0]) != 12 or int(group[1][2]) != 2:
        return {"ok": False, "reason": "not_ordered_basic_downgrade_quick_upgrade"}
    if int(group[0][1]) == int(group[1][1]):
        return {"ok": False, "reason": "same_tower_id"}
    dry = state._g.can_apply_dry
    cold = state._g.can_apply_cold
    pending: list[list[int]] = []
    checks = []
    for op in group:
        dry_ok = bool(dry(int(player), op, pending))
        cold_ok = bool(cold(int(player), op, pending))
        checks.append({"op": op, "dry": dry_ok, "cold": cold_ok})
        if not dry_ok or not cold_ok or dry_ok != cold_ok:
            return {"ok": False, "reason": "dry_cold_reject_or_disagree", "checks": checks}
        pending.append(op)
    if bool(cold(int(player), group[1], [])) or bool(dry(int(player), group[1], [])):
        return {"ok": False, "reason": "quick_upgrade_was_individually_legal", "checks": checks}
    clone = state.clone()
    _, accepted = clone._g.apply_operation_list(int(player), group)
    towers = {int(t.tower_id): t for t in clone.towers_of(int(player))}
    if int(accepted) != 2 or int(group[0][1]) in towers or int(group[1][1]) not in towers \
            or int(towers[int(group[1][1])].tower_type) != 2:
        return {"ok": False, "reason": "ordered_full_list_application_failed", "accepted": int(accepted),
                "checks": checks}
    return {"ok": True, "checks": checks, "accepted_operations": int(accepted),
            "target_tower_after_type": int(towers[int(group[1][1])].tower_type)}


def screen(out_dir: Path) -> dict:
    bridge, _ = c034.setup_bridge()
    games = cohort._games()
    idx = _game_index(games)
    roots = json.loads((out_dir / "roots.json").read_text(encoding="utf-8"))
    results_path = out_dir / "screen_results.jsonl"
    results = []
    with results_path.open("w", encoding="utf-8") as stream:
        for n, row in enumerate(roots, 1):
            game = idx.get(_norm_path(row["path"]))
            if game is None:
                raise RuntimeError(f"source archive row not found for {row['path']}")
            result = c034.compare(row, game, bridge)
            group = result["finalists"]["refund_quick"]
            state = next(s for rnd, player, s in cohort.c027.replay_decisions(
                game["path"], int(row["seed"]), {int(row["round"])})
                         if int(rnd) == int(row["round"]) and int(player) == int(row["player"]))
            legal = _group_legality(state, int(row["player"]), group)
            result["group_legality"] = legal
            finalist = result["finalists"]
            gate = bool(legal.get("ok"))
            gaps = {}
            for salt in (59, 61):
                q = result["rechecks"][salt]
                qgroup = float(q["refund_quick"])
                gaps[str(salt)] = {
                    "vs_hold": qgroup - float(q["hold"]),
                    "vs_stock": qgroup - float(q["stock"]),
                    "vs_best_single": qgroup - float(q["best_single"]),
                }
                gate = gate and all(value > 0.0 for value in gaps[str(salt)].values())
            result["c035_screen"] = {"gaps": gaps, "terminal_gate_pass": gate,
                                      "gate_rule": "best salt53 group beats HOLD, source stock and best single on both salts 59/61; dry/cold agree"}
            line = json.dumps(result, ensure_ascii=False)
            stream.write(line + "\n")
            stream.flush()
            results.append(result)
            print(f"[screen {n}/{len(roots)}] {row['c035_id']} groups={len(row['groups'])} "
                  f"gate={gate} q59={gaps['59']} q61={gaps['61']}", flush=True)
    passing = [r for r in results if r["c035_screen"]["terminal_gate_pass"]]
    passing.sort(key=lambda r: (int(r["seed"]), str(r["path"]), int(r["player"]), int(r["round"])))
    if len(passing) > 8:
        passing = passing[:8]
    summary = {
        "screened": len(results), "valid": sum(bool(r.get("replayed_stock", {}).get("action") == r["stock"])
                                                 for r in results),
        "cold_dry_agree_and_full_list_valid": sum(bool(r.get("group_legality", {}).get("ok")) for r in results),
        "terminal_gate_pass_count": len(passing), "terminal_root_ids": [r["c035_id"] for r in passing],
        "interpretation": "fresh roots; outcome-blind selection; Q-gated subset is selected on critic results, not an unbiased strength sample",
    }
    (out_dir / "screen_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "terminal_roots.json").write_text(json.dumps(passing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def _result_record(text: str) -> dict | None:
    match = re.search(r"RESULT seed=\d+ .*?winner=(\S+) winner_side=(\S+) verdict=(\S+) "
                      r"engine_winner=(\S+) rounds=(\d+) terminal=(\w+) "
                      r"base_hp=(\d+),(\d+).*?illegal=(\d+)", text)
    if match is None:
        return None
    winner, winner_side, verdict, engine_winner, rounds, terminal, hp0, hp1, illegal = match.groups()
    return {"winner": winner, "winner_side": winner_side, "verdict": verdict,
            "engine_winner": engine_winner, "rounds": int(rounds), "terminal": terminal == "True",
            "base_hp": [int(hp0), int(hp1)], "illegal": int(illegal)}


def _run_branch(row: dict, out_dir: Path, max_rounds: int, require_terminal: bool = True) -> dict:
    game_path = ROOT / str(row["path"])
    game = c027._parse_game(game_path)
    game["source_path"] = str(row["path"])
    replacement = row["finalists"]["refund_quick"]
    job_id = f"{row['c035_id']}_branch_r{max_rounds}"
    tag = f"C035_{job_id}".replace("-", "_")
    spec_dir = out_dir / "specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / f"{job_id}.json"
    spec = {"id": job_id, "seed": int(row["seed"]), "player": int(row["player"]),
            "round": int(row["round"]), "expected_stock": row["stock"],
            "expected_state_sha256": row["replayed_stock"].get("expected_state_sha256", ""),
            "replacement": replacement}
    if not spec["expected_state_sha256"]:
        # Recompute the fingerprint from the fixed source state; this never reads branch outcomes.
        state = next(s for rnd, player, s in cohort.c027.replay_decisions(
            game_path, int(row["seed"]), {int(row["round"])})
                     if int(rnd) == int(row["round"]) and int(player) == int(row["player"]))
        spec["expected_state_sha256"], _ = c027.state_fingerprint(state)
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    ai_env = ";".join((f"AZAI_LEAF_CRITIC_CKPT={CRITIC}", "AZAI_LEAF_CRITIC_GAMMA=0.99",
                       "AZAI_LEAF_CRITIC_HP_SCALE=1.0", f"AZAI_BRANCH_SPEC={spec_path.resolve()}"))
    token = f"{int(row['seed'])}r" if game["runnerup_first"] else str(int(row["seed"]))
    cmd = [sys.executable, "-u", str(ROOT / "code" / "test_match" / "match_via_sdk.py"),
           "--trace-ops", f"--rounds={int(max_rounds)}", f"--ai0={M52_AI}", f"--ai1={RU_AI}",
           f"--ai0-env={ai_env}", token]
    env = os.environ.copy()
    env.update({"MVS_STDERR_SUFFIX": "1", "MVS_DEC_LAT": "1", "DSH_PROGRESS_SUFFIX": f"_{tag}"})
    log_path = out_dir / f"{job_id}.log"
    started = time.monotonic()
    with log_path.open("wb") as output:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                              timeout=5400, check=False)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    result = _result_record(text)
    prefix_ok, prefix_note = c027._check_prefix(game, log_path, int(row["round"]), int(row["player"]))
    stderr_paths = sorted((ROOT / "match_results").glob(
        f"ai*_az_bridge_ai_m52_criticleaf_seed{row['seed']}_{tag}.stderr.log"))
    stderr_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in stderr_paths)
    applied = f"[branch] applied id={job_id} " in stderr_text
    expected_action = replacement
    actual_action = c027._trace_actions(log_path).get((int(row["round"]), int(row["player"])))
    result_valid = bool(result and result["illegal"] == 0
                        and (result["verdict"] == "engine" if require_terminal
                             else result["verdict"] in ("engine", "hp_tiebreak"))
                        and (result["terminal"] if require_terminal else True))
    valid = int(proc.returncode) == 0 and prefix_ok and applied and actual_action == expected_action and result_valid
    rec = {"c035_id": row["c035_id"], "job_id": job_id, "valid": valid,
           "returncode": int(proc.returncode), "elapsed_s": time.monotonic() - started,
           "prefix_exact": prefix_ok, "prefix_note": prefix_note, "branch_marker": applied,
           "root_action_seen": actual_action == expected_action, "root_action": actual_action,
           "replacement": replacement, "source_stock": row["stock"], "log": str(log_path.relative_to(ROOT)),
           "stderr_logs": [str(p.relative_to(ROOT)) for p in stderr_paths]}
    if result:
        rec.update(result)
        player = int(row["player"])
        rec["c002_hp_diff"] = result["base_hp"][player] - result["base_hp"][1 - player]
        source_hp = [int(value) for value in game["base_hp"]]
        rec["source_c002_hp_diff"] = source_hp[player] - source_hp[1 - player]
        rec["source_final_hp"] = source_hp
        rec["source_winner_side"] = game["winner_side"]
        rec["source_c002_win"] = bool(game["c002_win"])
        rec["delta_hp_vs_archived_stock"] = rec["c002_hp_diff"] - rec["source_c002_hp_diff"]
    return rec


def run_branches(out_dir: Path, workers: int, parent_slots_confirmed: bool) -> dict:
    if not parent_slots_confirmed:
        raise RuntimeError("terminal branches blocked: parent must confirm compute slots first")
    if not 1 <= workers <= 8:
        raise ValueError("workers must be in [1,8]")
    rows = json.loads((out_dir / "terminal_roots.json").read_text(encoding="utf-8"))
    if len(rows) < 4:
        raise RuntimeError(f"only {len(rows)} roots passed frozen gate; stop without terminal runs")
    results_path = out_dir / "branch_results.jsonl"
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_branch, row, out_dir, 512): row for row in rows}
        for future in concurrent.futures.as_completed(futures):
            rec = future.result()
            results.append(rec)
            with results_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stream.flush()
            print(f"[branch] {rec['c035_id']} valid={rec['valid']} rounds={rec.get('rounds')} "
                  f"dHP={rec.get('delta_hp_vs_archived_stock')}", flush=True)
    summary = {"branches": len(results), "valid": sum(bool(r["valid"]) for r in results),
               "terminal_valid": sum(bool(r["valid"] and r.get("terminal")) for r in results),
               "mean_delta_hp_vs_archived_stock": (sum(r["delta_hp_vs_archived_stock"] for r in results if r.get("valid"))
                                                    / max(1, sum(bool(r.get("valid")) for r in results)))}
    (out_dir / "branch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "screen", "smoke", "branches"), required=True)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--root-id", default="")
    parser.add_argument("--smoke-rounds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--parent-slots-confirmed", action="store_true")
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    if args.phase == "prepare":
        prepare(args.out_dir)
    elif args.phase == "screen":
        screen(args.out_dir)
    elif args.phase == "smoke":
        if args.workers != 1:
            raise RuntimeError("smoke is restricted to one worker")
        roots = json.loads((args.out_dir / "terminal_roots.json").read_text(encoding="utf-8"))
        if args.root_id:
            roots = [r for r in roots if r["c035_id"] == args.root_id]
        if not roots:
            raise RuntimeError("no frozen gate-passing root selected for smoke")
        row = roots[0]
        result = _run_branch(row, args.out_dir / "smoke", int(row["round"]) + max(1, args.smoke_rounds),
                             require_terminal=False)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if not result["valid"]:
            raise RuntimeError(f"C035 short branch smoke failed: {result}")
    else:
        print(json.dumps(run_branches(args.out_dir, args.workers, args.parent_slots_confirmed),
                         ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
