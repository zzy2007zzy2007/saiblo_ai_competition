#!/usr/bin/env python3
"""C002 frozen-menu DOWNGRADE vs HOLD terminal continuations."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
from itertools import combinations, product
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c002_downgrade_hold_terminal_20261210"
RAW = ROOT / "training_history" / "c002_downgrade_veto_build_20261210" / "raw.jsonl"
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import c032_lightning_timing as c032  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402

SELECTION_SEED = 20261210


def prepare(out_dir: Path) -> list[dict]:
    rows = [json.loads(x) for x in RAW.read_text(encoding="utf-8").splitlines() if x.strip()]
    bridge = c032._setup_bridge()
    rng = random.Random(SELECTION_SEED)
    selected = []
    for opponent in ("champion", "runnerup"):
        pool = [r for r in rows if r["opponent"] == opponent and r["stage"] == "late"
                and r.get("stock_best_downgrade_ops") and r.get("stock_menu_count", 0) >= 2]
        choices = []
        for player in (0, 1):
            cell = [r for r in pool if int(r["root_player"]) == player]
            rng.shuffle(cell)
            choices.append(list(combinations(cell, 4)))
        cohort = next((a + b for a, b in product(*choices)
                       if len({int(r["seed"]) for r in a + b}) == 8), None)
        if cohort is None:
            raise RuntimeError(f"insufficient unique late roots for {opponent}")
        selected.extend(cohort)
    roots = []
    for source in selected:
        game = c027._parse_game(ROOT / source["source_path"])
        archived = game["actions"].get((int(source["root_round"]), int(source["root_player"])))
        if archived != [] or source.get("decision_kind") != "hold" or int(source.get("top1", -1)) != 16:
            raise RuntimeError(f"root is not an archived HOLD / PPO DOWNGRADE vote: {source['id']}")
        state = c032._state_for({"source_path": source["source_path"], "seed": source["seed"]},
                                source["root_round"], source["root_player"])
        action = [[int(v) for v in op] for op in source["stock_best_downgrade_ops"]]
        if (len(action) != 1 or action[0][0] != 13
                or not c027._is_legal(state, int(source["root_player"]), action[0])):
            raise RuntimeError(f"illegal frozen downgrade: {source['id']} {action}")
        stock_menu = source["stock_menu"]
        if action not in stock_menu:
            raise RuntimeError(f"frozen choice missing from original menu: {source['id']}")
        scores = source["stock_scores_seed53_hp"]
        score = source["stock_best_downgrade_score_seed53_hp"]
        menu_score_pairs = list(zip(stock_menu, scores))
        scored = next((float(s) for a, s in menu_score_pairs if a == action), None)
        if scored is None or abs(scored - float(score)) > 1e-7:
            raise RuntimeError(f"frozen downgrade score no longer matches menu: {source['id']}")
        fingerprint, rng_state = c027.state_fingerprint(state)
        rid = source["id"]
        roots.append({
            "id": rid, "opponent": source["opponent"], "source_group": source["source_group"],
            "source_path": source["source_path"], "token": Path(source["game"]).stem,
            "seed": int(source["seed"]), "player": int(source["root_player"]),
            "round": int(source["root_round"]), "family": "HOLD", "timing_stage": "late",
            "stock_action": [], "now_action": action,
            "stock_best_downgrade_score_seed53_hp": float(score),
            "stock_hold_score_seed53_hp": float(source["stock_hold_score_seed53_hp"]),
            "q_downgrade_minus_hold_seed53_hp": float(score-source["stock_hold_score_seed53_hp"]),
            "stock_menu_actions": stock_menu, "stock_menu_scores_hp": scores,
            "expected_state_sha256": fingerprint, "engine_rng_state": int(rng_state),
            "source_final_hp": game["base_hp"], "source_result": {
                "winner": game["winner"], "winner_side": game["winner_side"],
                "rounds": game["rounds"], "hp": game["base_hp"], "terminal": True},
            "source_c002_win": bool(game["c002_win"]), "source_winner": game["winner"],
            "source_root_id": rid,
        })
    if len(roots) != 16:
        raise RuntimeError(f"expected 16 roots, got {len(roots)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "roots.json").write_text(json.dumps(roots, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"roots": len(roots), "selection_seed": SELECTION_SEED,
               "by_opponent_player": {f"{o}_p{p}": sum(r["opponent"] == o and r["player"] == p for r in roots)
                                      for o in ("champion", "runnerup") for p in (0, 1)},
               "root_ids": [r["id"] for r in roots]}
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return roots


def _recovery(root: dict, out_dir: Path) -> Path:
    game = c027._parse_game(ROOT / root["source_path"])
    champ = 1 - root["player"]
    rounds = []
    recovery_end = root["round"] + int(root["player"] == 1)
    for rnd in range(recovery_end):
        # Archive only actions chronologically before the intervention point.
        # At P0 root, P1 has not acted yet; at P1 root, P0 has already acted.
        champ_ops = game["actions"].get((rnd, champ))
        own_ops = game["actions"].get((rnd, root["player"])) if rnd < root["round"] else None
        if champ_ops is None or (rnd < root["round"] and own_ops is None):
            raise RuntimeError(f"incomplete chronological recovery prefix {root['id']} r{rnd}")
        rounds.append({"round": rnd, f"p{champ}_ops": champ_ops, f"p{root['player']}_ops": own_ops})
    path = out_dir / "recovery" / f"{root['id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": root["seed"], "rounds": rounds}, indent=2), encoding="utf-8")
    return path


def run(roots: list[dict], out_dir: Path, workers: int, smoke: bool) -> dict:
    if workers < 1 or workers > 8:
        raise ValueError("workers must be 1..8")
    jobs = []
    for root in roots:
        recovery = _recovery(root, out_dir) if root["opponent"] == "champion" else None
        jobs.extend((root, variant, recovery) for variant in ("stock", "now"))
    if smoke:
        smoke_roots = []
        for opponent in ("champion", "runnerup"):
            for player in (0, 1):
                smoke_roots.append(next(r for r in roots
                                        if r["opponent"] == opponent and int(r["player"]) == player))
        smoke_ids = {r["id"] for r in smoke_roots}
        jobs = [job for job in jobs if job[0]["id"] in smoke_ids]
    records = []
    run_dir = out_dir / "smoke" if smoke else out_dir
    run_tag = "C002_DHT_SMOKE" if smoke else "C002_DHT"
    result_path = run_dir / "branch_results.jsonl"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text("", encoding="utf-8")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        fs = [pool.submit(c032._run_one, r, v, run_dir / "raw", run_tag, 5400, smoke, rec)
              for r, v, rec in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(fs), 1):
            row = f.result()
            if row.get("terminal"):
                winner = row.get("engine_winner")
                row["valid"] &= winner in ("0", "1") and row["winner_side"] == f"p{winner}"
            records.append(row)
            with result_path.open("a", encoding="utf-8") as f_out:
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[progress] {i}/{len(fs)} {row['job_id']} valid={row['valid']} rounds={row.get('rounds')}", flush=True)
    by = {(r["root_id"], r["variant"]): r for r in records}
    pairs = []
    for root in roots:
        if (root["id"], "stock") not in by or (root["id"], "now") not in by:
            continue
        a, b = by[root["id"], "stock"], by[root["id"], "now"]
        if not a.get("valid") or not b.get("valid") or a.get("c002_hp_diff") is None or b.get("c002_hp_diff") is None:
            continue
        delta = b["c002_hp_diff"] - a["c002_hp_diff"]
        pairs.append({"root_id": root["id"], "opponent": root["opponent"], "seed": root["seed"],
                      "player": root["player"], "round": root["round"], "hold_hp_diff": a["c002_hp_diff"],
                      "downgrade_hp_diff": b["c002_hp_diff"], "downgrade_minus_hold_hp": delta,
                      "hold_win": a.get("c002_win"), "downgrade_win": b.get("c002_win"),
                      "transition": f"{int(bool(a.get('c002_win')))}->{int(bool(b.get('c002_win')))}",
                      "q_downgrade_minus_hold_seed53_hp": root["q_downgrade_minus_hold_seed53_hp"]})
    by_opponent = {}
    for opponent in ("champion", "runnerup"):
        cohort = [p for p in pairs if p["opponent"] == opponent]
        deltas = [p["downgrade_minus_hold_hp"] for p in cohort]
        by_opponent[opponent] = {
            "pairs": len(cohort), "mean_hp": mean(deltas) if deltas else None,
            "median_hp": median(deltas) if deltas else None,
            "improved": sum(d > 0 for d in deltas), "tied": sum(d == 0 for d in deltas),
            "worse": sum(d < 0 for d in deltas),
            "win_to_loss": sum(p["transition"] == "1->0" for p in cohort),
            "loss_to_win": sum(p["transition"] == "0->1" for p in cohort),
        }
    summary = {"smoke": smoke, "jobs": len(jobs), "valid_jobs": sum(bool(r["valid"]) for r in records),
               "invalid_jobs": [r["job_id"] for r in records if not r["valid"]], "pairs": pairs,
               "by_opponent": by_opponent}
    out_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "branch_results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / ("summary.json" if smoke else "run_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prepare", "smoke", "run"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    roots_path = args.out_dir / "roots.json"
    roots = prepare(args.out_dir) if args.phase == "prepare" else json.loads(roots_path.read_text(encoding="utf-8"))
    if args.phase == "prepare":
        return 0
    summary = run(roots, args.out_dir, args.workers, args.phase == "smoke")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["valid_jobs"] == summary["jobs"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
