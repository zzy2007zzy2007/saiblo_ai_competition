"""Compare cheaper group prescorers without changing the stored C035 controls."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean, median

import numpy as np

import c032_lightning_timing as cohort
from collect_c030_demolish_build_offline import score_action, setup_bridge
from collect_c034_refund_quick import refund_groups
from collect_c035_refund_quick_terminal import _group_legality


ROOT = cohort.ROOT / "training_history"
OUT = ROOT / "c039_refund_quick_prefilter_20261210"
SOURCES = {
    "c034": ROOT / "c034_refund_quick_20261210/formal/results.jsonl",
    "c035": ROOT / "c035_refund_quick_runnerup_terminal_20261210/screen_results.jsonl",
}
SALTS = (59, 61)
CONTROLS = ("hold", "stock", "best_single")
METHODS = ("quiet_h16", "random_n8")


def action_key(action):
    return tuple(map(tuple, action))


def checked_gate(state, player, group, scores, rechecks):
    legal = _group_legality(state, player, group)["ok"]
    gap = {str(salt): scores[str(salt)] - max(rechecks[str(salt)][k] for k in CONTROLS)
           for salt in SALTS}
    return bool(legal and min(gap.values()) > 0.0), gap


def compare(bridge, row):
    path = cohort.ROOT / row["path"]
    game = cohort.c027._parse_game(path)
    rnd, player, seed = row["round"], row["player"], row["seed"]
    state = next(s for _, side, s in cohort.c027.replay_decisions(path, seed, {rnd}) if side == player)
    groups = refund_groups(state, player)
    if groups != row["groups"]:
        raise RuntimeError(f"Source candidate mask does not match at {path} r{rnd}")
    searcher, _, _ = bridge.build_engine(game["seed"], player)
    cohort._source_stock(searcher, state, player, rnd, row["stock"])
    full_q = {action_key(a["action"]): a["q"] for a in row["discovery"]}
    group_keys = [action_key(g) for g in groups]
    reference = row["finalists"]["refund_quick"]
    verify_q = {action_key(reference): {str(s): row["rechecks"][str(s)]["refund_quick"] for s in SALTS}}
    ref_gate, _ = checked_gate(state, player, reference, verify_q[action_key(reference)], row["rechecks"])
    if "c035_screen" in row and ref_gate != row["c035_screen"]["terminal_gate_pass"]:
        raise RuntimeError(f"C035 frozen screening decision mismatch at {path} r{rnd}")

    started = time.perf_counter()
    quiet = searcher.idle_rollout_values(state, player, group_keys, horizon=16)
    elapsed = {"quiet_h16": time.perf_counter() - started}
    started = time.perf_counter()
    searcher.rollouts_per_candidate = 8
    try:
        n8 = [score_action(searcher, state, player, rnd, group, 53)[0] for group in groups]
    finally:
        searcher.rollouts_per_candidate = 64
    elapsed["random_n8"] = time.perf_counter() - started
    if not all(np.isfinite(values).all() and len(values) == len(groups) for values in (quiet, n8)):
        raise RuntimeError(f"Invalid prescores: {path} r{rnd}")

    # The exact gate's strongest single is held fixed. Only the chosen group changes.
    group_key_set = set(group_keys)
    discovery_singles = len(set(full_q) - group_key_set)
    control_keys = {action_key(row["finalists"][name]) for name in CONTROLS}
    raw_reference_rollouts = 64 * (len(full_q) + len(SALTS) * len(row["finalists"]))
    optimized_reference_rollouts = 64 * (len(full_q) + len(SALTS) * (len(control_keys) + 1))
    result = {"source": row["source"], "opponent": row["opponent"], "path": row["path"],
              "seed": seed, "round": rnd, "player": player, "groups": len(groups),
              "reference": reference, "reference_gate": ref_gate,
              "reference_nominal_rollouts": raw_reference_rollouts,
              "reference_dedup_rollouts": optimized_reference_rollouts,
              "original_recheck_names": len(row["finalists"]), "distinct_gate_controls": len(control_keys),
              "methods": {}}
    for method, preq, per_group_rollouts in zip(METHODS, (quiet, n8), (1, 8)):
        choice = groups[int(np.argmax(preq))]
        key = action_key(choice)
        if key not in verify_q:
            verify_q[key] = {str(s): score_action(searcher, state, player, rnd, choice, s)[0] for s in SALTS}
        passes, gap = checked_gate(state, player, choice, verify_q[key], row["rechecks"])
        result["methods"][method] = {
            "selected": choice, "same_as_reference": choice == reference,
            "discovery_regret_hp": full_q[action_key(reference)] - full_q[key],
            "gate": passes, "confirmed_gap": gap, "prescore_seconds": elapsed[method],
            "total_nominal_rollouts": 64 * (discovery_singles + len(SALTS) * (len(control_keys) + 1))
                                      + per_group_rollouts * len(groups),
        }
    return result


def summarize(rows):
    summary = {}
    for tag, select in (("c034_champion", lambda r: r["source"] == "c034" and r["opponent"] == "champion"),
                        ("c034_runnerup", lambda r: r["source"] == "c034" and r["opponent"] == "runnerup"),
                        ("c035_runnerup", lambda r: r["source"] == "c035")):
        part = [r for r in rows if select(r)]
        if not part:
            continue
        summary[tag] = {
            "roots": len(part), "reference_gate_pass": sum(r["reference_gate"] for r in part),
            "reference_nominal_rollouts": sum(r["reference_nominal_rollouts"] for r in part),
            "reference_dedup_rollouts": sum(r["reference_dedup_rollouts"] for r in part),
            "methods": {}}
        for method in METHODS:
            ms = [r["methods"][method] for r in part]
            positives = sum(r["reference_gate"] and d["gate"] for r,d in zip(part, ms))
            added = sum(not r["reference_gate"] and d["gate"] for r,d in zip(part, ms))
            summary[tag]["methods"][method] = {
                "matches_reference": sum(d["same_as_reference"] for d in ms),
                "preserved_reference_positive": positives, "added_positive": added,
                "mean_discovery_regret_hp": mean(d["discovery_regret_hp"] for d in ms),
                "median_prescore_seconds": median(d["prescore_seconds"] for d in ms),
                "total_nominal_rollouts": sum(d["total_nominal_rollouts"] for d in ms),
                "c035_gate": bool(tag == "c035_runnerup" and len(part) == 12
                                  and positives >= 6 and added <= 1),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    planned = [{**json.loads(line), "source": tag} for tag, file in SOURCES.items()
               for line in file.read_text(encoding="utf-8").splitlines()]
    if len(planned) != 60 or sum(row["source"] == "c035" for row in planned) != 12:
        raise RuntimeError("Unexpected C034/C035 benchmark root counts")
    if args.smoke:
        planned = [planned[0], planned[-1]]
    bridge, _ = setup_bridge()
    results = []
    with (args.out_dir / "comparison.jsonl").open("w", encoding="utf-8") as stream:
        for i, row in enumerate(planned, 1):
            result = compare(bridge, row)
            results.append(result)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(f"[root {i}/{len(planned)}] {row['source']} {row['seed']} r{row['round']}", flush=True)
    summary = summarize(results)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[result] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
