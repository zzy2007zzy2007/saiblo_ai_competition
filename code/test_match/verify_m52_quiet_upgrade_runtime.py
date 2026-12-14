#!/usr/bin/env python3
"""Replay the frozen C051/C052 roots through the battle search entry point."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean

from evaluate_m52_quiet_upgrade_proposal import ROOT, c027, c030, replay_decisions
from c002_branch_common import state_fingerprint


BASE = ROOT / "training_history/m52_quiet_upgrade_proposal_20261212"
SCORE_TOLERANCE_HP = 2e-6


def verify_row(searcher, state, row: dict, mode: str) -> dict:
    root_id = row["root_id"]
    player = int(row["seat"])
    fingerprint = (row["state_fingerprint_sha256"], row["engine_rng_state"])
    if state_fingerprint(state) != fingerprint:
        raise ValueError(f"{root_id}: frozen root fingerprint/RNG mismatch")

    menu = row["original_stock_menu"]
    expected_extra = []
    if mode != "0" and row["quiet"]["gate_margin_gt_zero"]:
        op = (row["quiet"]["best_upgrade_candidate"] if mode == "quiet"
              else row["ppo_class_choice"]["candidate"])
        expected_extra = [[op]]
        if [op] in menu or not state._g.can_apply_cold(player, op, []):
            raise ValueError(f"{root_id}/{mode}: proposed upgrade is duplicate or illegal: {op}")
        _, accepted = state.clone()._g.apply_operation_list(player, [op])
        if int(accepted) != 1:
            raise ValueError(f"{root_id}/{mode}: full-list engine rejected upgrade: {op}")

    rollout_settings = (searcher.rollouts_per_candidate, searcher.horizon, searcher.value_batch,
                        searcher.rollout_seed, searcher.rollout_mode, searcher.rollout_random_side,
                        searcher.rollout_prob_mode, searcher.rollout_share_prefix, searcher.flat_ucb1_c)
    if rollout_settings != (64, 16, 32, 53, "random", "opponent", "decay", True, 0.0):
        raise ValueError(f"{root_id}/{mode}: runtime differs from the frozen C002 rollout recipe")
    searcher._decision_idx = int(row["round"])
    result = searcher.search(state, player, temperature=1e-6)
    actual_menu = [c027._bundle_ops(bundle) for bundle in result.bundles]
    if actual_menu != menu + expected_extra:
        raise ValueError(f"{root_id}/{mode}: expected {menu + expected_extra}, got {actual_menu}")
    scores = [float(s) for s in searcher.last_scores]
    expected_scores = row["original_stock_menu_scores_seed53_hp"]
    if len(scores) != len(actual_menu) or len(menu) != len(expected_scores):
        raise ValueError(f"{root_id}/{mode}: scores and menu lengths disagree")
    errors = [abs(expected - actual) for expected, actual in zip(expected_scores, scores)]
    tolerance = 0.0 if mode == "0" else SCORE_TOLERANCE_HP
    if any(not error <= tolerance for error in errors):
        raise ValueError(f"{root_id}/{mode}: stock candidate score drift {errors}")
    chosen_index = int(result.chosen_index)
    if chosen_index < len(menu) and chosen_index != row["stock_choice_index"]:
        raise ValueError(f"{root_id}/{mode}: changed which action won among the stock candidates")
    if (getattr(searcher, "last_rollouts", 0) != 64 or state_fingerprint(state) != fingerprint
            or searcher._decision_idx != int(row["round"]) + 1):
        raise ValueError(f"{root_id}/{mode}: rollout budget, decision index or root changed")
    selected_extra = chosen_index >= len(menu)
    delta = 0.0
    if selected_extra:
        label = "quiet_best_upgrade" if mode == "quiet" else "ppo_class"
        delta = mean(salt["actions"][label]["delta_vs_stock_hp"] for salt in row["salt_scores"].values())
    return {"mode": mode, "stock_scores_exact": all(error == 0 for error in errors),
            "max_stock_score_error_hp": max(errors, default=0.0), "appended": expected_extra,
            "selected": actual_menu[chosen_index], "selected_extra": selected_extra,
            "independent_selected_delta_hp": delta}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, default=BASE / "formal.json")
    parser.add_argument("--out", type=Path, default=BASE / "runtime_verification.json")
    args = parser.parse_args()
    data = json.loads(args.formal.read_text(encoding="utf-8"))
    if data["root_count"] != 48 or len(data["rows"]) != 48 or data["smoke_limited"]:
        raise ValueError("Expected the full preregistered 48-root artifact")
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["AZAI_M52_QUIET_UPGRADE"] = "0"
    c030.configure_env()
    import az_bridge_ai_m52_quiet_upgrade as entry

    bridge = entry.m52.az_bridge_ai

    rows = []
    counts = Counter()
    max_error = 0.0
    for row in data["rows"]:
        player, rnd, seed = int(row["seat"]), int(row["round"]), int(row["seed"])
        source = ROOT / row["source_path"]
        state = next((s for r, p, s in replay_decisions(source, seed, {rnd})
                      if r == rnd and p == player), None)
        if state is None:
            raise ValueError(f"Unable to reconstruct {row['root_id']}")
        trials = []
        for mode in ("0", "quiet", "ppo"):
            os.environ["AZAI_M52_QUIET_UPGRADE"] = mode
            searcher, _, _ = bridge.build_engine(seed, player)
            trial = verify_row(searcher, state.clone(), row, mode)
            max_error = max(max_error, trial["max_stock_score_error_hp"])
            counts[f"{mode}_stock_scores_exact"] += trial["stock_scores_exact"]
            counts[f"{mode}_appended"] += bool(trial["appended"])
            counts[f"{mode}_selected_extra"] += trial["selected_extra"]
            trials.append(trial)
        counts["appended_different"] += trials[1]["appended"] != trials[2]["appended"]
        rows.append({"root_id": row["root_id"], "seed": seed, "seat": player, "round": rnd,
                     "opponent": row["opponent"], "trials": trials})
        print(f"[runtime] {len(rows)}/48 {row['root_id']} appended="
              f"{[v['appended'] for v in trials]}", flush=True)

    independent = {}
    for index, mode in ((1, "quiet"), (2, "ppo")):
        deltas = [r["trials"][index]["independent_selected_delta_hp"] for r in rows]
        independent[mode] = {"mean_hp": mean(deltas), "positive": sum(d > 0 for d in deltas),
                             "negative": sum(d < 0 for d in deltas)}
    summary = {"root_count": len(rows), "search_count": len(rows) * 3, "critic_batch": 32,
               "independent_selected_delta": independent,
               "max_stock_score_error_hp": max_error, "counts": dict(counts)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
