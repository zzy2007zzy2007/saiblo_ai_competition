#!/usr/bin/env python3
"""Compare fixed QUICK value rankers with C050 seed holdouts and C002 transfer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluate_c050_quick_trigger import ECONOMY, cohort_matrix
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def root_key(row):
    return tuple(int(row[field]) for field in ("seed", "seat", "round"))


def value_model(x, y):
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    return model.fit(x, y)


def metrics(actual, predicted, k):
    if not np.isfinite(np.concatenate((actual, predicted))).all():
        raise ValueError("non-finite score")
    rank = np.argsort(-predicted, kind="stable")[:k]
    positive = actual > 1e-6
    rho = (float(spearmanr(actual, predicted).statistic)
           if np.ptp(actual) and np.ptp(predicted) else None)
    return {"n": len(actual), "positive": int(positive.sum()), "mae_hp": float(np.mean(np.abs(actual - predicted))),
            "spearman": rho, "ap_positive": float(average_precision_score(positive, predicted)) if positive.any() else None,
            "top_n": len(rank), "top_mean_hp": float(np.mean(actual[rank])), "top_positive": int(positive[rank].sum())}


def evaluate(source, transfer):
    train_keys = list(map(root_key, source))
    transfer_keys = list(map(root_key, transfer))
    groups = np.asarray([key[0] for key in train_keys])
    if len(set(train_keys)) != len(source) or len(set(transfer_keys)) != len(transfer):
        raise ValueError("duplicate root in one of the score cohorts")
    if len(source) != 51 or len(set(groups)) != 6 or len(transfer) != 22:
        raise ValueError("expected 51 C050 offers over six seeds and 22 independent C002 roots")
    if set(groups) & {key[0] for key in transfer_keys}:
        raise ValueError("C050 source and C002 transfer seeds overlap")
    cols = tuple(sorted(source[0]["features"]))
    if any(set(row["features"]) != set(cols) for row in [*source, *transfer]):
        raise ValueError("feature schemas differ between C050 and C002")
    train_y = np.asarray([row["teacher_mean_delta_hp"] for row in source], dtype=float)
    transfer_y = np.asarray([row["heldout"] for row in transfer], dtype=float)
    reports = {}
    for name, columns in (("coins_round", ECONOMY), ("full", cols)):
        src_x = cohort_matrix(source, columns)
        out_x = cohort_matrix(transfer, columns)
        predicted = np.full(len(source), np.nan)
        per_seed = []
        for seed in sorted(set(groups)):
            test = groups == seed
            model = value_model(src_x[~test], train_y[~test])
            predicted[test] = model.predict(src_x[test])
            per_seed.append({"seed": int(seed), **metrics(train_y[test], predicted[test], 3)})
        heldout = value_model(src_x, train_y).predict(out_x)
        reports[name] = {"c050_leave_seed_out": metrics(train_y, predicted, 10),
                         "c050_by_seed": per_seed, "c002_transfer": metrics(transfer_y, heldout, 5),
                         "c050_out_of_fold_hp": predicted.tolist(), "c002_predicted_hp": heldout.tolist()}
    return {"columns": cols, "c050_root_keys": train_keys, "c002_root_keys": transfer_keys,
            "c050_observed_hp": train_y.tolist(), "c002_observed_hp": transfer_y.tolist(), "models": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    score_bytes = args.scores.read_bytes()
    transfer_bytes = args.transfer.read_bytes()
    source = sorted(json.loads(score_bytes)["rows"], key=root_key)
    transfer = sorted(json.loads(transfer_bytes)["rows"], key=root_key)
    out = evaluate(source, transfer)
    out["input_sha256"] = {"scores": hashlib.sha256(score_bytes).hexdigest(),
                           "transfer": hashlib.sha256(transfer_bytes).hexdigest()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2)
    print(json.dumps({name: {key: entry[key] for key in ("c050_leave_seed_out", "c002_transfer")}
                      for name, entry in out["models"].items()}), flush=True)


if __name__ == "__main__":
    main()
