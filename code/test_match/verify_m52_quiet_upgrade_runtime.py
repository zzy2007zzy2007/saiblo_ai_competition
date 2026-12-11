#!/usr/bin/env python3
"""Replay the frozen C051/C052 roots through the battle search entry point."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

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

    searcher.rollout_seed = 53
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
    if any(not error <= SCORE_TOLERANCE_HP for error in errors):
        raise ValueError(f"{root_id}/{mode}: stock candidate score drift {errors}")
    chosen_index = int(result.chosen_index)
    if not expected_extra and chosen_index != row["stock_choice_index"]:
        raise ValueError(f"{root_id}/{mode}: selected a different action with no new candidate")
    if (getattr(searcher, "last_rollouts", 0) != 64 or state_fingerprint(state) != fingerprint
            or searcher._decision_idx != int(row["round"]) + 1):
        raise ValueError(f"{root_id}/{mode}: rollout budget, decision index or root changed")
    return {"mode": mode, "stock_scores_exact": all(error == 0 for error in errors),
            "max_stock_score_error_hp": max(errors, default=0.0), "appended": expected_extra,
            "selected": actual_menu[chosen_index], "selected_extra": chosen_index >= len(menu)}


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

    bridge, _torch = c030.setup_bridge()
    if entry.m52.az_bridge_ai is not bridge:
        raise RuntimeError("The battle wrapper loaded a different bridge")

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

    summary = {"root_count": len(rows), "search_count": len(rows) * 3,
               "max_stock_score_error_hp": max_error, "counts": dict(counts)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
