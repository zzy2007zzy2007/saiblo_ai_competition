"""Evaluate rollout opponent-activity schedules against fixed terminal branches."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from statistics import mean

import c032_lightning_timing as timing
from collect_c030_demolish_build_offline import score_action, setup_bridge
from collect_c031_rollout_policy_terminal_calibration import validate_dataset


SOURCE = timing.OUT_DEFAULT
OUT = timing.ROOT / "training_history/c038_flat_activity_calibration_20261210"
SALTS = (59, 61)
MATCHED = sum(math.exp(-d / 3) for d in range(16)) / 16
ARMS = {"decay": ("decay", MATCHED), "const_equal": ("const", MATCHED),
        "const_high": ("const", 0.38)}


def build_roots():
    candidates = []
    source = validate_dataset(include_states=False)
    for root in source["roots"]:
        if not root["terminal_subset"]:
            continue
        labels = root["branch_labels"]
        candidates.append({**root, "opponent": "runnerup", "path": root["source_log"],
                           "actions": [root["stock_action"], root["runner_up_action"], root["outside_action"]],
                           "terminal_hp": [labels[k]["delta_terminal_hp"]
                                           for k in ("stock", "menu_runner_up", "outside_menu")]})
    for root in json.loads((SOURCE / "roots.json").read_text(encoding="utf-8")):
        if root["opponent"] != "champion" or root["family"] != "HOLD":
            continue
        game = timing.c027._parse_game(timing.ROOT / root["source_path"])
        actions = [root["stock_action"], root["now_action"]]
        outcomes = []
        for variant, action in zip(("stock", "now"), actions):
            paths = list(SOURCE.glob(f"champion_*/raw/{root['id']}_{variant}.log"))
            if len(paths) != 1:
                raise RuntimeError(f"Missing or ambiguous recovered C032 result: {paths}")
            path = paths[0]
            result = timing._parse_result(path.read_text(encoding="utf-8", errors="replace"))
            player = int(root["player"])
            rnd = int(root["round"])
            prefix_ok, detail = timing.c027._check_prefix(game, path, rnd, player)
            if (not result or not result["terminal"] or result["verdict"] != "engine"
                    or result["illegal"] != 0 or not prefix_ok
                    or timing.c027._trace_actions(path).get((rnd, player)) != action):
                raise RuntimeError(f"C032 terminal validation failed: {path}: {detail}")
            outcomes.append(result["base_hp"][player] - result["base_hp"][1 - player])
        candidates.append({**root, "path": root["source_path"], "actions": actions,
                           "terminal_hp": outcomes})
    if sum(row["opponent"] == "runnerup" for row in candidates) != 12 or len(candidates) != 16:
        raise RuntimeError("Wrong terminal calibration cohort")
    return candidates


def score_root(bridge, row):
    player, rnd = int(row["player"]), int(row["round"])
    game = timing.c027._parse_game(timing.ROOT / row["path"])
    if int(game["seed"]) != int(row["seed"]) or game["player"] != player:
        raise RuntimeError(f"Source game mismatch: {row['id']}")
    state = next(state for _, side, state in timing.c027.replay_decisions(
        game["path"], game["seed"], {rnd}) if side == player)
    digest, rng = timing.c027.state_fingerprint(state)
    if digest != row["expected_state_sha256"] or rng != int(row["engine_rng_state"]):
        raise RuntimeError(f"Source fingerprint mismatch: {row['id']}")
    for action in row["actions"]:
        if len(action) > 1 or (action and not state._g.can_apply_cold(player, action[0], [])):
            raise RuntimeError(f"Illegal root candidate: {row['id']}: {action}")
    searcher, _, _ = bridge.build_engine(game["seed"], player)
    if (searcher.rollout_mode != "random" or searcher.rollout_random_side != "opponent"
            or searcher.rollout_prob_mode != "decay" or searcher.rollout_decay_c != 1
            or searcher.rollout_decay_k != 3):
        raise RuntimeError("Calibration runner did not start in C002's decay mode")
    timing._source_stock(searcher, state, player, rnd, row["actions"][0])
    values = {key: {} for key in ARMS}
    seconds = {key: 0.0 for key in ARMS}
    for i, salt in enumerate(SALTS):
        orders = ARMS if i == 0 else reversed(ARMS)
        for key in orders:
            searcher.rollout_prob_mode, searcher.rollout_act_prob = ARMS[key]
            results = [score_action(searcher, state, player, rnd, action, salt)
                       for action in row["actions"]]
            values[key][str(salt)] = [r[0] for r in results]
            seconds[key] += sum(r[1] for r in results)
    return {"id": row["id"], "seed": row["seed"], "opponent": row["opponent"], "player": player,
            "round": rnd, "labels": row["terminal_hp"], "actions": row["actions"],
            "raw_hp_q": values, "elapsed_seconds": seconds}


def summaries(rows):
    per_opponent = {}
    for opp in sorted({row["opponent"] for row in rows}):
        cohort_rows = [row for row in rows if row["opponent"] == opp]
        details = {}
        for arm in ARMS:
            credit = eligible = roots_selected = 0
            regret = []
            for row in cohort_rows:
                labels = row["labels"]
                q = [mean(pair) for pair in zip(*row["raw_hp_q"][arm].values())]
                pred = max(range(len(q)), key=q.__getitem__)
                regret.append(max(labels) - labels[pred])
                roots_selected += labels[pred] == max(labels)
                for a, b in itertools.combinations(range(len(q)), 2):
                    real_delta = labels[a] - labels[b]
                    if abs(real_delta) < 3:
                        continue
                    eligible += 1
                    pred_delta = q[a] - q[b]
                    credit += 0.5 if abs(pred_delta) < 1e-8 else float(real_delta * pred_delta > 0)
            details[arm] = {"roots": len(cohort_rows), "informative_pairs": eligible,
                            "correct_pair_credits": credit, "q_best_real_best_roots": roots_selected,
                            "mean_terminal_regret_hp": mean(regret),
                            "isolated_scoring_seconds": sum(row["elapsed_seconds"][arm] for row in cohort_rows)}
        per_opponent[opp] = details
    gate = {}
    for arm in ("const_equal", "const_high"):
        deltas = [o[arm]["correct_pair_credits"] - o["decay"]["correct_pair_credits"] for o in per_opponent.values()]
        gate[arm] = len(deltas) == 2 and min(deltas) >= 0 and sum(deltas) >= 2
    return {"by_opponent": per_opponent, "timing_trial_gate": gate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    roots = build_roots()
    if args.smoke:
        roots = [next(r for r in roots if r["opponent"] == op) for op in ("runnerup", "champion")]
    bridge, _ = setup_bridge()
    results = []
    started = time.monotonic()
    with (args.out_dir / "scores.jsonl").open("w", encoding="utf-8") as stream:
        for i, row in enumerate(roots, 1):
            result = score_root(bridge, row)
            results.append(result)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(f"[root {i}/{len(roots)}] {row['id']} scores_ok=1", flush=True)
    summary = summaries(results)
    summary.update({"smoke": args.smoke, "roots": len(results), "elapsed_s": time.monotonic() - started,
                    "arms": ARMS, "salts": SALTS})
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
