#!/usr/bin/env python3
"""Evaluate a local QUICK trigger by leaving paired source seeds out."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from math import ceil
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


QUOTAS = (0.01, 0.05)
ECONOMY = ("coins", "round")


def cohort_matrix(rows, features):
    matrix = np.asarray([[row["features"][name] for name in features] for row in rows], dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite position features")
    return matrix


def estimate_quota(y, score, quota):
    n = max(1, ceil(float(quota) * len(y)))
    order = np.argsort(-score, kind="stable")[:n]
    hits = int(y[order].sum())
    return {"selected": n, "hit": hits, "precision": hits / n,
            "recall": hits / int(y.sum()) if y.sum() else None}


def fitted_scores(train_x, train_y, test_x):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000))
    model.fit(train_x, train_y)
    return model.predict_proba(train_x)[:, 1], model.predict_proba(test_x)[:, 1]


def evaluate(rows, cols):
    y = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    group = np.asarray([int(row["seed"]) for row in rows], dtype=np.int64)
    all_data = cohort_matrix(rows, cols)
    econ_data = cohort_matrix(rows, ECONOMY)
    data = {"frequency": None, "coins_round": econ_data, "full": all_data}
    reports = {}
    for name, features in data.items():
        predictions = np.full(len(rows), np.nan)
        folds = []
        for seed in sorted(set(group)):
            test = group == seed
            train = ~test
            train_y, test_y = y[train], y[test]
            if np.unique(train_y).size != 2:
                raise ValueError(f"cannot train an evaluable seed fold leaving out {seed}")
            if features is None:
                # A constant ranking has AP equal to prevalence, including across folds.
                train_score = np.zeros(int(train.sum()))
                test_score = np.zeros(int(test.sum()))
            else:
                train_score, test_score = fitted_scores(features[train], train_y, features[test])
            predictions[test] = test_score
            thresholds = {}
            for quota in QUOTAS:
                threshold = float(np.quantile(train_score, 1 - quota))
                selected = test_score > threshold
                thresholds[str(quota)] = {"threshold": threshold, "selected": int(selected.sum()),
                                          "hit": int(test_y[selected].sum())}
            folds.append({"seed": int(seed), "n": int(test.sum()), "positive": int(test_y.sum()),
                          "ap": float(average_precision_score(test_y, test_score)) if test_y.sum() else None,
                          "within_seed_quota": {str(q): estimate_quota(test_y, test_score, q) for q in QUOTAS},
                          "trained_threshold": thresholds})
        if not np.isfinite(predictions).all():
            raise ValueError(f"some catalog roots did not get an out-of-fold score for {name}")
        ap = [fold["ap"] for fold in folds if fold["ap"] is not None]
        reports[name] = {"pooled_ap": float(average_precision_score(y, predictions)),
                         "macro_ap_across_positive_seeds": float(np.mean(ap)),
                         "pooled_quota": {str(q): estimate_quota(y, predictions, q) for q in QUOTAS},
                         "folds": folds, "predictions": predictions.tolist()}
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = args.input.read_bytes()
    source = json.loads(payload)
    teacher = source["teacher_proposals"]
    roots = sorted((r for r in source["catalog_eligible"] if r["label"] is not None),
                   key=lambda row: (row["seed"], row["seat"], row["round"]))
    columns = tuple(sorted(roots[0]["features"]))
    if not set(ECONOMY) <= set(columns) or not teacher:
        raise ValueError("missing features or teacher proposals")
    keys = [(r["seed"], r["seat"], r["round"]) for r in roots]
    if len(set(keys)) != len(keys) or len({r["seed"] for r in roots}) != 6:
        raise ValueError("expected unique roots across all six source seeds")
    if any(set(r["features"]) != set(columns) or r["label"] not in (0, 1) for r in roots):
        raise ValueError("unexpected feature or label schema")

    teacher_stats = {}
    for adopted in (False, True):
        subset = [r for r in teacher if bool(r["adopted"]) == adopted]
        teacher_cols = tuple(sorted(teacher[0]["features"]))
        if not subset or any(set(r["features"]) != set(teacher_cols) for r in subset):
            raise ValueError("teacher adoption subsets or schemas are inconsistent")
        values = cohort_matrix(subset, teacher_cols)
        teacher_stats[str(adopted)] = {"n": len(subset),
                                      "by_seed": dict(Counter(r["seed"] for r in subset)),
                                      "feature_median": dict(zip(teacher_cols, np.median(values, axis=0).tolist()))}
    models = evaluate(roots, columns)
    positive = sum(int(row["label"]) for row in roots)
    out = {"source": str(args.input), "source_sha256": hashlib.sha256(payload).hexdigest(),
           "teacher": teacher_stats, "catalog": {"n": len(roots), "positive": positive,
               "prevalence": positive / len(roots), "feature_names": columns},
           "models": models, "prediction_keys": keys}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2)
    print(json.dumps({"teacher": {k: v["n"] for k, v in teacher_stats.items()},
                      "catalog": out["catalog"], "ap": {k: v["pooled_ap"] for k, v in models.items()},
                      "output": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
