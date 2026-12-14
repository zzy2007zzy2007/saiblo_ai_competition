"""Evaluate binary group timing on the frozen C042 expert split."""

import argparse
import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from collect_expert_tower_groups import ROOT  # noqa: E402
from SDK.utils.constants import PLAYER_BASES  # noqa: E402
from SDK.utils.geometry import hex_distance  # noqa: E402

SEED = 34043


def ring_masks(base):
    distances = np.array([[hex_distance(x, y, *base) for y in range(19)] for x in range(19)])
    cuts = np.array([3, 6, 9])
    rings = np.searchsorted(cuts, distances)
    return [(rings == band).astype(np.float32) for band in range(4)]


def features(arrays, player):
    legal_count = arrays["legal_mask"][:, 0].sum(axis=(-2, -1))
    plain = np.column_stack((arrays["stats"], legal_count)).astype(np.float32)
    board = arrays["board"]
    extra = []
    for ours, tower_channel, ant_channel in ((True, 4, 10), (False, 5, 11)):
        tower = board[:, tower_channel].astype(np.float32)
        ant = board[:, ant_channel].astype(np.float32)
        extra.extend(((tower * board[:, channel]).sum(axis=(1, 2)) for channel in (6, 7, 8, 9)))
        extra.append((tower * (board[:, 6] > 0)).sum(axis=(1, 2)))
        extra.append((tower * (board[:, 8] == 0)).sum(axis=(1, 2)))
        base = PLAYER_BASES[player if ours else 1 - player]
        enemy_base = PLAYER_BASES[1 - player if ours else player]
        for mask in (*ring_masks(base), *ring_masks(enemy_base)):
            extra.append((ant * mask).sum(axis=(1, 2)))
    return plain, np.column_stack((plain, *extra))


def load_tables(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    chunks = {}
    for game in manifest["games"]:
        with np.load(root / game["shard"]) as arrays:
            plain, geometry = features(arrays, game["player"])
            group = (arrays["channels"] >= 0).sum(axis=1) > 1
            chunk = {"plain": plain, "geometry": geometry, "target": group,
                     "seed": np.full(len(group), game["seed"])}
            chunks.setdefault((game["opponent"], game["split"]), []).append(chunk)
    return {key: {field: np.concatenate([row[field] for row in rows]) for field in rows[0]}
            for key, rows in chunks.items()}


def threshold_report(target, score, threshold):
    selected = score >= threshold
    tp = int((selected & target).sum())
    return {"threshold": float(threshold), "trigger_rate": float(selected.mean()),
            "precision": tp / max(1, int(selected.sum())),
            "recall": tp / max(1, int(target.sum())),
            "f1": 2 * tp / max(1, int(selected.sum() + target.sum()))}


def fit_model(train, arm):
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=1.0,
                                           early_stopping=False, random_state=SEED)
    return model.fit(train[arm], train["target"])


def analyze(tables):
    result = {}
    for opponent in ("champion", "runnerup"):
        train, val, test = [tables[opponent, split] for split in ("train", "validation", "locked_test")]
        result[opponent] = {}
        for arm in ("plain", "geometry"):
            model = fit_model(train, arm)
            val_score, test_score = (model.predict_proba(table[arm])[:, 1] for table in (val, test))
            precision, recall, thresholds = precision_recall_curve(val["target"], val_score)
            f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(1e-12, precision[:-1] + recall[:-1])
            threshold = thresholds[int(np.argmax(f1))]
            rng = np.random.default_rng(SEED)
            clusters = [np.flatnonzero(test["seed"] == seed) for seed in np.unique(test["seed"])]
            gains = []
            for draw in rng.integers(len(clusters), size=(600, len(clusters))):
                rows = np.concatenate([clusters[i] for i in draw])
                y = test["target"][rows]
                gains.append(average_precision_score(y, test_score[rows]) - y.mean())
            results = {
                "validation_ap": float(average_precision_score(val["target"], val_score)),
                "test_ap": float(average_precision_score(test["target"], test_score)),
                "test_prevalence": float(test["target"].mean()),
                "test_ap_gain_ci": np.quantile(gains, (0.025, 0.975)).tolist(),
                "test_at_val_f1": threshold_report(test["target"], test_score, threshold),
                "test_by_trigger_rate": {str(rate): threshold_report(test["target"], test_score,
                                             np.quantile(test_score, 1 - rate)) for rate in (0.05, 0.1, 0.2, 0.4)},
            }
            result[opponent][arm] = results
            print(f"[{opponent}/{arm}] {json.dumps(results)}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "training_history/c042_expert_tower_groups_20261210/formal")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = load_tables(args.dataset)
    results = analyze(tables)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)


if __name__ == "__main__":
    main()
