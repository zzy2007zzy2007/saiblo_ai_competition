"""Offline cross-RNG ranking and variance diagnostics for lightning quiet scores."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


K = (1, 8, 24)
R = 8
STRATA = ("all", "unique_target", "both_unique")
METRICS = ("recall@1", "recall@8", "recall@24", "regret@1", "regret@8", "regret@24")


def variance_terms(x):
    """Per decision, fixed population of cells, independent draws of the RNG.

    Subtract only the centered variance / R from the squared cell-mean
    contrast. A stream-wide offset cancels from this contrast already.
    """
    # Remove a representative cell first so perfectly flat score rows stay
    # exactly zero after centering, even if their decimal mean rounds.
    delta = x - x[:, :, :1]
    row_delta = delta.mean(axis=2, keepdims=True)
    means = x[:, :, :1] + row_delta
    y = delta - row_delta
    raw = x.var(axis=1, ddof=1).mean(axis=1)
    offset = means[:, :, 0].var(axis=1, ddof=1)
    centered = y.var(axis=1, ddof=1).mean(axis=1)
    signal = np.square(y.mean(axis=1)).mean(axis=1) - centered / x.shape[1]
    if not np.allclose(raw, centered + offset, atol=1e-10, rtol=1e-10):
        raise ArithmeticError("RNG variance decomposition failed")
    return np.column_stack((signal, raw, centered, offset))


def rankings(prediction):
    # Cells are in ascending x*19+y order. Stable sorting preserves this tie rule.
    order = np.argsort(-prediction, axis=2, kind="stable")[:, :, :max(K)]
    unique = np.take_along_axis(prediction, order[:, :, :2], axis=2)
    return order, unique[:, :, 0] != unique[:, :, 1]


def compare(ranked, target, source_indices, target_indices):
    """Sufficient statistics for all requested ordered comparisons in one game."""
    order, unique_source = ranked
    top = order[:, source_indices]
    best = target.max(axis=2)
    unique_target = ((target == best[:, :, None]).sum(axis=2) == 1)[:, target_indices]
    # Index just the shortlisted cells, avoiding a full copy of each repeated target.
    chosen = target[np.arange(len(target))[:, None, None], target_indices[None, :, None], top]
    gap = best[:, target_indices, None] - np.maximum.accumulate(chosen, axis=2)[:, :, np.array(K) - 1]
    metrics = np.concatenate((gap == 0, gap), axis=2)
    strata = (np.ones_like(unique_target), unique_target,
              unique_target & unique_source[:, source_indices])
    return np.array([[mask.sum(), mask.any(axis=1).sum(), *metrics[mask].sum(axis=0)]
                     for mask in strata], dtype=np.float64)


def score_game(scores, logits):
    """Column zero is historical. All other streams are independent replacements."""
    x = scores[:, 1:]
    orig, swapped = rankings(scores[:, :1]), rankings(x)
    orig_net, swapped_net = rankings(logits[:, :1]), rankings(logits[:, 1:])
    left, right = np.where(~np.eye(R, dtype=bool))
    ids, zeros = np.arange(R), np.zeros(R, dtype=int)
    one = zeros[:1]
    metrics = {
        "score_orig_vs_swap": compare(orig, x, zeros, ids),
        "score_swap_vs_other": compare(swapped, x, left, right),
        "score_mean7_vs_heldout": compare(
            rankings(np.stack([np.delete(x, i, axis=1).mean(1) for i in ids], axis=1)),
            x, ids, ids),
        "net_orig_vs_orig": compare(orig_net, scores[:, :1], one, one),
        "net_orig_vs_swap": compare(orig_net, x, zeros, ids),
        "net_swap_matched": compare(swapped_net, x, ids, ids),
        "net_swap_mismatched": compare(swapped_net, x, left, right),
    }
    for size in (2, 4, 8):
        subsets = list(combinations(range(R), size))
        avgs = np.stack([x[:, group].mean(axis=1) for group in subsets], axis=1)
        indices = np.arange(len(subsets))
        metrics[f"net_orig_vs_mean{size}"] = compare(orig_net, avgs, indices * 0, indices)
        if size == 4:
            # In lexicographic order, reverse enumeration gives exact complements.
            if any(set(a) & set(b) for a, b in zip(subsets, reversed(subsets))):
                raise AssertionError("4v4 groups overlap")
            metrics["score_mean4_vs_other4"] = compare(rankings(avgs), avgs, indices, indices[::-1])
    return metrics, variance_terms(x).sum(axis=0)


def estimate(num, den, draws):
    """Ratio of sums, resampling complete games and retaining decision weights."""
    result = float(num.sum() / den.sum()) if den.sum() else None
    if draws is None or result is None or np.count_nonzero(den) < 2:
        return result, None
    d = den[draws].sum(axis=1)
    ok = d > 0
    boot = num[draws].sum(axis=1)[ok] / d[ok]
    return result, np.quantile(boot, [0.025, 0.975]).tolist()


def summarize(games, seed, reps):
    draws = (np.random.default_rng(seed).integers(len(games), size=(reps, len(games)))
             if reps and len(games) >= 2 else None)
    keys = games[0][0].keys()
    stats = {key: np.stack([g[0][key] for g in games]) for key in keys}
    out = {"metrics": {}, "gains": {}}
    for key, matrix in stats.items():
        results = {}
        for j, label in enumerate(STRATA):
            data = matrix[:, j]
            num = data[:, 2:].sum(axis=0)
            n = int(data[:, 0].sum())
            row = {"comparisons": n, "decisions_with_comparisons": int(data[:, 1].sum())}
            row.update({k: float(x / n) if n else None for k, x in zip(METRICS, num)})
            _, row["recall@24_ci95"] = estimate(data[:, 4], data[:, 0], draws)
            results[label] = row
        out["metrics"][key] = results
    for name, control in (("matched_minus_mismatched", "net_swap_mismatched"),
                          ("matched_minus_orig_input", "net_orig_vs_swap")):
        out["gains"][name] = {}
        # All predictors see exactly the same targets, including on unique-target
        # rows. Mismatched prediction has seven comparisons per matched one.
        for j, label in enumerate(STRATA[:2]):
            matched, other = stats["net_swap_matched"][:, j], stats[control][:, j]
            mult = R - 1 if control == "net_swap_mismatched" else 1
            if not np.array_equal(other[:, 0], mult * matched[:, 0]):
                raise AssertionError("unpaired target counts")
            gain = {}
            for k, metric in enumerate(METRICS, 2):
                diff = matched[:, k] - other[:, k] / mult
                gain[metric], gain[metric + "_ci95"] = estimate(diff, matched[:, 0], draws)
            out["gains"][name][label] = gain

    signal, raw, centered, offset = np.stack([g[1] for g in games]).T
    n = int(stats["net_orig_vs_orig"][:, 0, 0].sum())
    terms = {"cell_signal": signal, "raw_rng": raw, "centered_rng": centered,
             "common_offset": offset, "raw_total": signal + raw, "centered_total": signal + centered}
    variance = {k: float(v.sum() / n) for k, v in terms.items()}
    for key, num, den in (("raw_rng_fraction", raw, signal + raw),
                          ("centered_rng_fraction", centered, signal + centered),
                          ("offset_fraction_of_rng", offset, raw)):
        variance[key], variance[key + "_ci95"] = estimate(num, den, draws)
    out["variance"] = variance
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--reps", type=int, default=10000)
    args = parser.parse_args()
    if args.reps < 0 or args.out.exists():
        parser.error("require nonnegative reps and a new output file")
    games, files = [], {}
    for path in sorted(args.data_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            scores, logits = (np.asarray(z[k], dtype=np.float64) for k in ("scores", "logits"))
        if (scores.shape != logits.shape or scores.shape[1:] != (R + 1, 271)
                or not np.isfinite(scores).all() or not np.isfinite(logits).all()):
            raise ValueError(f"invalid scores/logits in {path}: {scores.shape}, {logits.shape}")
        files[path.name] = len(scores)
        if len(scores):
            games.append(score_game(scores, logits))
    if not games:
        parser.error("no lightning rows")
    summary = summarize(games, args.seed, args.reps)
    report = {
        "data_dir": str(args.data_dir), "decisions": sum(files.values()), "files": files,
        "games_with_rows": len(games), "bootstrap_reps": args.reps, "seed": args.seed,
        "notes": [
            "Recall is a fraction hitting any exact maximum. Break prediction ties by smallest cell.",
            "Each eligible ordered comparison has equal weight. 4v4 uses all 70 complementary splits.",
            "Gains are matched minus control. Negative regret differences favor matched.",
            "Bootstrap resamples games with at least one row and keeps all within-game comparisons.",
            "Variance uses only the eight replacements. Units are HP squared per decision.",
            "Signal = population variance across cells of stream means minus centered RNG variance / 8.",
            "RNG terms use sample variance across streams. Fractions are ratios of sums, not clipped.",
        ], **summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"games={len(games)} decisions={report['decisions']}")
    for key, row in summary["metrics"].items():
        print(key, json.dumps(row["all"]))
    print("matched_minus_mismatched", json.dumps(summary["gains"]["matched_minus_mismatched"]["all"]))
    print("variance", json.dumps(summary["variance"]))


if __name__ == "__main__":
    main()
