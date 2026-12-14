#!/usr/bin/env python3
"""Sample exact C002 flat score gaps for logged HOLD after PPO DOWNGRADE top-1."""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
sys.path.insert(0, str(ROOT))

from collect_m52_c002_hold_counterfactual import (  # noqa: E402
    SOURCE_DIR, parse_game, rank_classes, HOLD_CLS,
)
from replay_adaptive_decisions import replay_decisions  # noqa: E402

DOWNGRADE_CLS = 16
DOWNGRADE_OP = 13
TARGET_PER_LOG = 8


def setup_c002():
    """Import the canonical M52 wrapper after pinning its unchanged defaults."""
    for key in ("AZAI_M52_ROLLOUTS", "AZAI_M52_HORIZON"):
        os.environ.pop(key, None)
    os.environ.update({
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "AZAI_TORCH_THREADS": "1",
        "AZAI_LEAF_CRITIC_CKPT": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "AZAI_LEAF_CRITIC_GAMMA": "0.99", "AZAI_LEAF_CRITIC_HP_SCALE": "1.0",
        "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
        "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
        "AZAI_POSPIN_PPO_HOLD": "1", "AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT": "",
        "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_HORIZON": "16",
        "AZAI_FLAT_SEED": "53", "AZAI_FLAT_ROUNDS": "49152",
        "AZAI_FLAT_BATCH": "32", "AZAI_FLAT_SHARE_PREFIX": "1",
        "AZAI_FLAT_ROLLOUT_MODE": "random", "AZAI_FLAT_RANDOM_SIDE": "opponent",
        "AZAI_FLAT_PROB_MODE": "decay", "AZAI_FLAT_DECAY_C": "1.0",
        "AZAI_FLAT_DECAY_K": "3.0", "AZAI_TRACE": "0", "AZAI_VERIFY": "0",
    })
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    import az_bridge_ai_m52_criticleaf as wrapper
    return wrapper.az_bridge_ai


def stage(round_no: int) -> str:
    return "early" if round_no <= 160 else ("mid" if round_no <= 340 else "late")


def audit_and_sample(bridge, games: list[dict], sample_per_log: int, seed: int) -> tuple[list[dict], dict]:
    first = games[0]
    model_searcher, _, _ = bridge.build_engine(first["seed"], first["player"])
    class_menu = model_searcher.candidate_fn  # one cached PPO model across replay states
    eligible_by_log: dict[str, list[dict]] = {}
    total_hold = total_decisions = 0
    top_counts = Counter()
    for idx, game in enumerate(games):
        player = int(game["player"])
        total_decisions += sum(1 for (_r, p) in game["actions"] if p == player)
        wanted = {r for (r, p), ops in game["actions"].items() if p == player and not ops}
        states = {(r, p): s for r, p, s in replay_decisions(
            game["path"], game["seed"], wanted) if p == player}
        if len(states) != len(wanted):
            raise RuntimeError(f"replay decision count mismatch {game['path'].name}: {len(states)} != {len(wanted)}")
        eligible = []
        for (rnd, pl), state in sorted(states.items()):
            probs = class_menu.class_probs(state, pl)
            ordered = rank_classes(probs)
            if not ordered:
                raise RuntimeError("empty masked PPO class distribution")
            top = int(ordered[0][0])
            top_counts[top] += 1
            total_hold += 1
            if top == DOWNGRADE_CLS:
                eligible.append({"game": game["path"].name, "seed": game["seed"],
                    "player": player, "round": int(rnd), "stage": stage(int(rnd)),
                    "top_class": top})
        eligible_by_log[game["path"].name] = eligible
        print(f"[audit] {idx+1}/{len(games)} {game['path'].name}: logged HOLD={len(wanted)} "
              f"top1 DOWNGRADE={len(eligible)}", flush=True)
    chosen = []
    group_sizes = {}
    for game in games:
        name = game["path"].name
        rows = eligible_by_log[name]
        rng = random.Random(seed + int(game["seed"]) * 17 + int(game["side0"]))
        k = min(sample_per_log, len(rows))
        if k < sample_per_log:
            print(f"[sample] {name} has only {len(rows)} eligible points (<{sample_per_log})", flush=True)
        selected = rng.sample(rows, k)
        group_sizes[name] = {"population": len(rows), "sample": len(selected),
                             "weight_each": len(rows) / max(len(selected), 1)}
        chosen.extend({**row, "population_n_in_log": len(rows),
                       "sample_n_in_log": len(selected),
                       "sample_weight": len(rows) / max(len(selected), 1)} for row in selected)
    audit = {"source_logs": len(games), "total_decisions": total_decisions,
        "audited_actual_logged_holds": total_hold,
        "proposal_class_counts_among_audited_actual_holds": dict(sorted(top_counts.items())),
        "eligible_hold_after_downgrade_top1": sum(len(v) for v in eligible_by_log.values()),
        "sample_per_log_requested": sample_per_log, "selected_points": len(chosen),
        "log_population_sample_weights": group_sizes,
        "sample_seed": seed}
    return chosen, audit


def score_point(searcher, state, row: dict) -> dict:
    from my_ai.az_intent import ppo_v3_pos as P
    from my_ai.az_intent.critic_leaf import hp_diff

    player, rnd = int(row["player"]), int(row["round"])
    if int(searcher.horizon) != 16 or int(searcher.rollouts_per_candidate) != 64:
        raise RuntimeError(f"expected C002 N64/H16, got N{searcher.rollouts_per_candidate}/H{searcher.horizon}")
    if searcher.critic_leaf is None or abs(float(searcher.critic_leaf.gamma) - 0.99) > 1e-10:
        raise RuntimeError("canonical G99 critic is not armed")
    if searcher.critic_leaf.ckpt and "ppo_e3_vsep_g99_tierandom_iter0050.pt" not in str(searcher.critic_leaf.ckpt):
        raise RuntimeError(f"unexpected critic checkpoint {searcher.critic_leaf.ckpt}")
    probs = searcher.candidate_fn.class_probs(state, player)
    if int(rank_classes(probs)[0][0]) != DOWNGRADE_CLS:
        raise RuntimeError(f"sample class changed before search: {row}")
    menu_positions = searcher.candidate_fn.positions(state, player, DOWNGRADE_CLS)
    result = searcher.search(state, player, temperature=1e-6)
    bundles = [tuple(tuple(map(int, op)) for op in (bundle or ())) for bundle in result.bundles]
    scores = np.asarray(searcher.last_scores, dtype=np.float64)
    if not bundles or scores.shape != (len(bundles),):
        raise RuntimeError(f"candidate-score alignment failure {row}: {len(bundles)} / {scores.shape}")
    hold_idx = [i for i, bundle in enumerate(bundles) if not bundle]
    down_idx = [i for i, bundle in enumerate(bundles)
                if len(bundle) == 1 and int(bundle[0][0]) == DOWNGRADE_OP]
    if len(hold_idx) != 1 or not down_idx:
        raise RuntimeError(f"expected one HOLD and legal downgrade bundle(s), got {bundles}")
    actual_positions = [tuple(bundle[0]) for bundle in (bundles[i] for i in down_idx)]
    if actual_positions != [tuple(map(int, p)) for p in menu_positions]:
        raise RuntimeError(f"candidate order/position mismatch: {actual_positions} vs {menu_positions}")
    for bundle in [bundles[i] for i in down_idx]:
        op = P._pos_to_operation(bundle[0])
        if op is None or not state.can_apply_operation(player, op):
            raise RuntimeError(f"selected menu has illegal downgrade: {bundle}")
    hidx = hold_idx[0]
    qhold = float(scores[hidx])
    max_down_idx = max(down_idx, key=lambda i: scores[i])
    qmax = float(scores[max_down_idx])
    chosen = tuple(tuple(map(int, op)) for op in (result.chosen_bundle or ()))
    actual_held = True  # every sampled source decision is an actual logged HOLD
    return {**row, "actual_logged_action": "HOLD", "root_hp_diff": float(hp_diff(state, player)),
        "candidate_count": len(bundles), "legal_downgrade_count": len(down_idx),
        "downgrade_candidates": [{"ops": list(map(int, bundles[i][0])), "score": float(scores[i])}
                                  for i in down_idx],
        "hold_score": qhold, "max_downgrade_score": qmax,
        "max_downgrade_ops": list(map(int, bundles[max_down_idx][0])),
        "q_hold_minus_max_downgrade": qhold - qmax,
        "rerun_chosen_ops": [list(map(int, op)) for op in chosen],
        "rerun_selected_hold": not chosen, "rerun_matches_logged_hold": actual_held and not chosen,
        "hold_candidate_index": hidx, "max_downgrade_candidate_index": max_down_idx,
        "decision_idx": rnd + 1, "root_round": int(state.round_index),
        "rollouts_per_candidate": int(searcher.rollouts_per_candidate),
        "horizon": int(searcher.horizon), "critic_gamma": float(searcher.critic_leaf.gamma)}


def worker(target_path: Path, out_dir: Path):
    bridge = setup_c002()
    targets = json.loads(target_path.read_text(encoding="utf-8"))
    games = {p.name: parse_game(p) for p in SOURCE_DIR.glob("seed*_p*.log")}
    out_dir.mkdir(parents=True, exist_ok=True)
    by_game = defaultdict(list)
    for row in targets:
        by_game[row["game"]].append(row)
    results = []
    done = 0
    for name, rows in sorted(by_game.items()):
        game = games[name]
        player = int(game["player"])
        wanted = {int(row["round"]) for row in rows}
        states = {(r, p): s for r, p, s in replay_decisions(
            game["path"], game["seed"], wanted) if p == player}
        searcher, _, _ = bridge.build_engine(int(game["seed"]), player)
        for row in sorted(rows, key=lambda x: x["round"]):
            state = states.get((int(row["round"]), player))
            if state is None:
                raise RuntimeError(f"missing replay state {name} r{row['round']}")
            searcher._decision_idx = int(row["round"])
            record = score_point(searcher, state, row)
            results.append(record)
            done += 1
            print(f"[score] {done}/{len(targets)} {name} r{row['round']} "
                  f"npos={record['legal_downgrade_count']} gap={record['q_hold_minus_max_downgrade']:+.4f} "
                  f"rerun_hold={int(record['rerun_matches_logged_hold'])}", flush=True)
    with (out_dir / "raw.jsonl").open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    x = np.asarray(values)[order]
    w = np.asarray(weights, dtype=np.float64)[order]
    if not len(x):
        return None
    return float(x[min(int(np.searchsorted(np.cumsum(w), q * w.sum(), side="left")), len(x)-1)])


def summarize(records: list[dict]) -> dict:
    gaps = np.asarray([r["q_hold_minus_max_downgrade"] for r in records], dtype=np.float64)
    weights = np.asarray([r["sample_weight"] for r in records], dtype=np.float64)
    thresholds = (0.05, 0.1, 0.25, 0.5, 1.0)
    levels = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
    gaps_by_stage = {}
    for s in ("early", "mid", "late"):
        ix = np.asarray([r["stage"] == s for r in records])
        vals, ws = gaps[ix], weights[ix]
        gaps_by_stage[s] = {"n": int(ix.sum()), "median": weighted_quantile(vals, ws, .5),
                            "share_le_0_5": float(ws[vals <= .5].sum()/ws.sum()) if ws.sum() else None}
    return {"n": len(records), "n_logs": len({r["game"] for r in records}),
        "rerun_matches_logged_hold": sum(bool(r["rerun_matches_logged_hold"]) for r in records),
        "rerun_mismatches": [r["id"] for r in records if not r["rerun_matches_logged_hold"]],
        "weighted_gap_quantiles_hp": {str(q): weighted_quantile(gaps, weights, q) for q in levels},
        "unweighted_gap_quantiles_hp": {str(q): float(np.quantile(gaps, q)) for q in levels},
        "weighted_share_gap_le_threshold": {str(t): float(weights[gaps <= t].sum()/weights.sum()) for t in thresholds},
        "unweighted_share_gap_le_threshold": {str(t): float(np.mean(gaps <= t)) for t in thresholds},
        "weighted_legal_downgrade_count": {str(k): float(weights[[int(r['legal_downgrade_count']) == k for r in records]].sum()/weights.sum()) for k in sorted(set(int(r['legal_downgrade_count']) for r in records))},
        "stage_summary_weighted": gaps_by_stage}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "collect"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample-per-log", type=int, default=TARGET_PER_LOG)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "training_history" / "m52_c002_downgrade_veto_gap_20261209")
    ap.add_argument("--target-file", type=Path)
    args = ap.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.target_file:
        worker(args.target_file, out_dir)
        return
    games = [parse_game(p) for p in sorted(SOURCE_DIR.glob("seed*_p*.log"))]
    if len(games) != 32:
        raise RuntimeError(f"expected 32 C021/C002 replay logs, found {len(games)}")
    bridge = setup_c002()
    targets, audit = audit_and_sample(bridge, games, args.sample_per_log, args.seed)
    if not targets:
        raise RuntimeError("no C002 logged HOLD after DOWNGRADE top-1")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sampling_manifest.json").write_text(json.dumps({"audit": audit, "targets": targets},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sample] {json.dumps(audit,ensure_ascii=False)}", flush=True)
    if args.phase == "smoke":
        target_file = out_dir / "smoke_target.json"
        target_file.write_text(json.dumps(targets[:1], ensure_ascii=False), encoding="utf-8")
        worker(target_file, out_dir / "smoke")
        print("[smoke] one preselected logged HOLD point rescored with canonical C002 menu", flush=True)
        return
    start = time.perf_counter()
    n_workers = min(max(1, int(args.workers)), len(targets))
    parts = [targets[i::n_workers] for i in range(n_workers)]
    handles, procs = [], []
    for i, rows in enumerate(parts):
        part = out_dir / f"part_{i:02d}"
        part.mkdir(parents=True, exist_ok=True)
        tf = part / "targets.json"
        tf.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        handle = (part / "worker.log").open("w", encoding="utf-8")
        handles.append(handle)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "collect",
               "--target-file", str(tf), "--out-dir", str(part)]
        procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                      env={**os.environ, "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
                                           "OPENBLAS_NUM_THREADS":"1", "AZAI_TORCH_THREADS":"1"}))
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        print(f"[workers] finished={sum(p.poll() is not None for p in procs)}/{n_workers} "
              f"elapsed={time.perf_counter()-start:.0f}s", flush=True)
    for h in handles:
        h.close()
    failed = [(i, p.returncode) for i, p in enumerate(procs) if p.returncode]
    if failed:
        raise RuntimeError(f"worker failures: {failed}")
    raw = []
    for i in range(n_workers):
        path = out_dir / f"part_{i:02d}" / "raw.jsonl"
        raw.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    by_id = {(r["game"], r["round"]): r for r in raw}
    if len(by_id) != len(raw) or len(raw) != len(targets):
        raise RuntimeError(f"missing/duplicate raw rows: {len(raw)} vs {len(targets)}")
    merged = []
    for t in targets:
        r = by_id[(t["game"], t["round"])]
        merged.append(r)
    with (out_dir / "raw.jsonl").open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = summarize(merged)
    summary.update({"audit": audit, "workers": n_workers,
                    "wall_elapsed_s": time.perf_counter()-start,
                    "canonical_config": {"N":64,"H":16,"gamma":0.99,"seed":53,
                        "critic":"checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
                        "decision_index":"round+1"}})
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[complete] {json.dumps(summary,ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
