"""Repeatability of same-family M52 position rankings in the fixed n512 dump."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize_splits(a, b, heldout):
    # Each matrix is [splits, candidate]. Match the deployment argmax tie rule.
    i, j = a.argmax(1), b.argmax(1)
    rows = np.arange(len(a))
    best_a = a[rows, i]
    best_b = b[rows, j]
    top_a = np.isclose(a, best_a[:, None], atol=1e-10, rtol=0)
    top_b = np.isclose(b, best_b[:, None], atol=1e-10, rtol=0)
    unique = (top_a.sum(1) == 1) & (top_b.sum(1) == 1)
    def in_three(q, picks):
        return (np.argsort(-q, axis=1, kind="stable")[:, :3] == picks[:, None]).any(1)

    out = {
        "same_top1": (i == j).mean(),
        "any_common_max": (top_a & top_b).any(1).mean(),
        "both_unique": unique.mean(),
        "same_and_both_unique": ((i == j) & unique).mean(),
        "cross_top3": (in_three(a, j).mean() + in_three(b, i).mean()) / 2,
        # This in-split winner advantage includes the winner's curse.
        "in_split_gap_hp": ((best_a - a[rows, j]) + (best_b - b[rows, i])).mean() / 2,
    }
    if heldout is not None:
        # Neither choice was selected using these scores. Absolute differences
        # still include finite-sample noise, so they are not unbiased regret.
        out["heldout_abs_gap_hp"] = np.abs(heldout[rows, i] - heldout[rows, j]).mean()
    return out


def split_position(values, arms, reps, rng):
    # flat_rollout_greedy uses base + 101 * original_menu_index + sample.
    # Map equal seeds to the same column, then split all arms in lockstep.
    # Each row has exactly one observation per residue modulo 512.
    offsets = 101 * arms[:, None]
    aligned = np.take_along_axis(values, (np.arange(512) - offsets) % 512, axis=1)
    order = np.stack([rng.permutation(512) for _ in range(reps)])
    draws = aligned.T[order]
    result = {}
    for n in (8, 16, 32, 64, 128, 256):
        a, b = draws[:, :n].mean(1), draws[:, n:2*n].mean(1)
        c = draws[:, 2*n:].mean(1) if n < 256 else None
        result[str(n)] = summarize_splits(a, b, c)

    # Deployment n64 has no seed reuse even within a split. As a sensitivity
    # check, give each of the 8 candidates its own nonoverlapping 128-seed
    # interval and randomly divide it into two sets of 64. For arm i, seed
    # offset = 101*i + 27*i + common_start + local = 128*i + start + local.
    if not np.array_equal(arms, np.arange(8)):
        raise ValueError("The independent n64 check requires menu indices 0..7")
    start = rng.integers(512 - 128 - 27 * 7 + 1, size=(reps, 1, 1))
    local = rng.permuted(np.broadcast_to(np.arange(128), (reps, 8, 128)), axis=2)
    samples = values[arms[:, None], start + 27 * arms[:, None] + local]
    result["64_distinct"] = summarize_splits(samples[:, :, :64].mean(2),
                                              samples[:, :, 64:].mean(2), None)
    return result


def aggregate(points):
    # Identical repetitions per position, so averaging rates weights roots equally.
    result = {}
    for n, metrics in points[0]["results"].items():
        means = {k: float(np.mean([p["results"][n][k] for p in points])) for k in metrics}
        unique = means["both_unique"]
        means["same_given_unique"] = means["same_and_both_unique"] / unique if unique else None
        if "heldout_abs_gap_hp" in means:
            mismatch = 1 - means["same_top1"]
            means["heldout_abs_gap_when_different_hp"] = (
                means["heldout_abs_gap_hp"] / mismatch if mismatch else None)
        result[n] = means
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    if args.reps <= 0:
        parser.error("reps must be positive")
    rng = np.random.default_rng(args.seed)
    groups = {"BUILD": [], "LIGHTNING": []}
    with args.input.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for family, points in groups.items():
                arms = np.flatnonzero(np.asarray(rec["candidate_families"]) == family)
                if len(arms) < 2:
                    continue
                values = np.asarray(rec["leaf_values"], dtype=np.float64)[arms]
                if (values.shape != (len(arms), 512) or not np.isfinite(values).all()
                        or not rec["score_mean_parity"]):
                    raise ValueError(f"Invalid n512 dump at {rec['game_log']} round {rec['round']}")
                points.append({"game": rec["game_log"], "player": rec["player"],
                               "round": rec["round"], "arms": arms.tolist(),
                               "results": split_position(values, arms, args.reps, rng)})
    report = {"source": str(args.input), "seed": args.seed, "splits_per_position": args.reps,
              "split_rule": "Permute (101*i+k)%512 together across arms. Within-split seed reuse possible.",
              "64_distinct": "Separate 128-seed interval per arm, all 1024 seeds distinct.",
              "ties": "First argmax, stable top3. Common max and uniqueness use 1e-10 tolerance.",
              "heldout": "Remaining 512-2n per arm. Absolute gap includes heldout noise.",
              "groups": {}}
    for family, points in groups.items():
        if not points:
            raise ValueError(f"Missing multi-candidate {family}")
        summary = aggregate(points)
        report["groups"][family] = {"positions": len(points), "games": len({p['game'] for p in points}),
                                    "summary": summary, "details": points}
        print(f"{family} roots={len(points)}")
        for n, row in summary.items():
            print(n, json.dumps({k: round(v, 6) if v is not None else None for k, v in row.items()}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
