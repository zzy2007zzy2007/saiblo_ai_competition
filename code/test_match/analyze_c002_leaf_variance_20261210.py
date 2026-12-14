#!/usr/bin/env python3
"""Summarize already captured C002 leaf samples; no engine work is performed."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c002_leaf_variance_20261210"
C031 = ROOT / "training_history" / "c031_rollout_policy_terminal_calibration_20261210"
ALPHAS = (0, .5, .75, 1, 1.25, 1.5, 2, 3)
CANDS = ("stock", "menu_runner_up", "outside_menu")

def main():
    inventory = json.loads((C031 / "inventory.json").read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    with (OUT / "leaf_samples.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            grouped[(r["root_id"], r["candidate"], r["salt"])].append(r)
    means = {}
    term_leaves = defaultdict(int)
    for key, rows in grouped.items():
        if len(rows) != 64 or [r["sample"] for r in rows] != list(range(64)):
            raise ValueError(f"invalid 64-sample order: {key}")
        means[key] = (np.mean([r["x_hp_diff"] for r in rows]),
                      np.mean([r["y_discounted_critic_hp"] for r in rows]))
        term_leaves[key[0]] += sum(bool(r["terminal_leaf"]) for r in rows)
    root_map = {r["id"]: r for r in inventory["roots"]}
    by_root_candidate = {}
    for root in inventory["roots"]:
        for c in CANDS:
            xs, ys = zip(*(means[(root["id"], c, salt)] for salt in (53, 59, 61)))
            by_root_candidate[(root["id"], c)] = (float(np.mean(xs)), float(np.mean(ys)))
    rows = []
    alpha_scores = {}
    per_family_scores = defaultdict(dict)
    early_terminal_branches = 0
    h48_roots_early_term_branch = 0
    for root in inventory["roots"]:
        labs = root["branch_labels"]
        early = any(bool(labs[n]["terminal"]) for n in ("menu_runner_up", "outside_menu"))
        if not root["terminal_subset"] and early:
            h48_roots_early_term_branch += 1
            early_terminal_branches += sum(bool(labs[n]["terminal"]) for n in ("menu_runner_up", "outside_menu"))
        terminal_ok = root["terminal_subset"] and all(labs[n]["terminal"] and labs[n]["delta_terminal_hp"] is not None
                                                        for n in ("menu_runner_up", "outside_menu"))
        h48_ok = all(labs[n]["delta_h48_hp"] is not None for n in ("menu_runner_up", "outside_menu"))
        for alpha in ALPHAS:
            pred = np.asarray([by_root_candidate[(root["id"], c)][0] + alpha*by_root_candidate[(root["id"], c)][1]
                               for c in CANDS])
            pc = pred - pred.mean()
            alpha_scores.setdefault(alpha, {})[root["id"]] = pred.tolist()
            per_family_scores[(alpha, root["family"])][root["id"]] = pred.tolist()
            if terminal_ok:
                lab = np.asarray([0.0, labs["menu_runner_up"]["delta_terminal_hp"], labs["outside_menu"]["delta_terminal_hp"]])
                lc = lab - lab.mean()
                rows.append({"label": "terminal_true_roots", "alpha": alpha,
                             "root_id": root["id"], "squared_error_sum": float(np.sum((pc-lc)**2)), "pairs": 3})
            if h48_ok:
                lab = np.asarray([0.0, labs["menu_runner_up"]["delta_h48_hp"], labs["outside_menu"]["delta_h48_hp"]], float)
                lc = lab - lab.mean()
                rows.append({"label": "h48_all_roots", "alpha": alpha,
                             "root_id": root["id"], "squared_error_sum": float(np.sum((pc-lc)**2)), "pairs": 3})
    mse = {}
    for label in ("terminal_true_roots", "h48_all_roots"):
        for alpha in ALPHAS:
            subset = [r for r in rows if r["label"] == label and r["alpha"] == alpha]
            mse[f"{label}|alpha={alpha}"] = {"roots": len(subset), "root_centered_candidate_mse":
                    float(sum(r["squared_error_sum"] for r in subset) / (3*len(subset))) if subset else None}
    gs = json.loads((OUT / "group_stats.json").read_text(encoding="utf-8"))
    variance = {}
    for terminal_subset in (False, True):
        selected = [r for r in gs if r["terminal_subset"] == terminal_subset]
        variance[str(terminal_subset)] = {
            "root_candidate_salt_groups": len(selected),
            "zero_x_var_groups": sum(r["var_x"] == 0 for r in selected),
            "zero_y_var_groups": sum(r["var_y"] == 0 for r in selected),
            "zero_total_var_groups": sum(r["var_total"] == 0 for r in selected),
            "variance_term_shares_of_summed_total": {
                k: float(sum(r[k] for r in selected) / sum(r["var_total"] for r in selected))
                for k in ("var_x", "var_y", "two_cov")},
            "all_64_leaves_terminal_groups": sum(r["terminal_leaves"] == 64 for r in selected),
            "terminal_leaf_count_sum": sum(r["terminal_leaves"] for r in selected),
        }
    def metrics(alpha, label_kind, family=None):
        selected = [r for r in inventory["roots"] if family is None or r["family"] == family]
        selected = [r for r in selected if (r["terminal_subset"] if label_kind == "terminal" else True)]
        pair_correct = []
        regrets, wins, picks = [], [], []
        for root in selected:
            labs = root["branch_labels"]
            if label_kind == "terminal":
                if not all(labs[n]["terminal"] and labs[n]["delta_terminal_hp"] is not None for n in CANDS[1:]):
                    continue
                actual = [0.0, float(labs[CANDS[1]]["delta_terminal_hp"]), float(labs[CANDS[2]]["delta_terminal_hp"])]
            else:
                if not all(labs[n]["delta_h48_hp"] is not None for n in CANDS[1:]):
                    continue
                actual = [0.0, float(labs[CANDS[1]]["delta_h48_hp"]), float(labs[CANDS[2]]["delta_h48_hp"])]
            q = alpha_scores[alpha][root["id"]]
            for i, j in ((0,1),(0,2),(1,2)):
                d = actual[j]-actual[i]
                if abs(d) >= 3:
                    dq = q[j]-q[i]
                    pair_correct.append(.5 if abs(dq) <= 1e-4 else float(dq*d > 0))
            pick = int(np.argmax(q)); picks.append(CANDS[pick])
            regrets.append(max(actual)-actual[pick])
            if label_kind == "terminal":
                wins.append(bool(labs[CANDS[pick]]["terminal_c002_win"]))
        return {"roots": len(regrets), "informative_pairs": len(pair_correct),
            "correct_pair_equivalents": float(sum(pair_correct)),
            "pair_accuracy_equivalent": float(np.mean(pair_correct)) if pair_correct else None,
            "mean_root_regret_hp": float(np.mean(regrets)) if regrets else None,
            "terminal_top_pick_wins": int(sum(wins)) if label_kind == "terminal" else None,
            "picks": picks}
    ranking = {}
    for alpha in ALPHAS:
        fams = sorted({r["family"] for r in inventory["roots"]})
        ranking[str(alpha)] = {"terminal_true_roots": metrics(alpha, "terminal"),
            "h48_all_roots": metrics(alpha, "h48"),
            "per_family_terminal": {fam: metrics(alpha, "terminal", fam) for fam in fams},
            "per_family_h48": {fam: metrics(alpha, "h48", fam) for fam in fams}}
    result = {"alpha_values": ALPHAS, "root_centered_mse": mse,
        "variance_weighting": variance, "ranking_regret_win_metrics": ranking,
        "root_terminal_status": {"true_terminal_roots": sum(r["terminal_subset"] for r in inventory["roots"]),
            "h48_roots_with_any_naturally_terminal_branch": h48_roots_early_term_branch,
            "naturally_terminal_h48_branches": early_terminal_branches,
            "h48_roots": sum(not r["terminal_subset"] for r in inventory["roots"]),
            "per_root_h16_terminal_leaf_rollout_counts": dict(term_leaves)},
        "mse_note": "Squared errors compare within-root candidate-centered predicted score means to candidate-centered terminal/H48 HP labels; descriptive, no tuning or inference."}
    (OUT / "weighting_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"root_centered_mse": mse, "variance_weighting": variance,
        "ranking_regret_win_metrics": ranking,
        "root_terminal_status": result["root_terminal_status"]}, indent=2))

if __name__ == "__main__": main()
