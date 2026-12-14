"""Verify paired-seat external results from explicit native SDK verdicts."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean


def read_engine_result(path: Path, seed: int, seat: int, candidate: str, opponent: str) -> dict:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.lstrip().startswith("RESULT ")]
    if len(lines) != 1:
        raise ValueError(f"expected one SDK result, found {len(lines)}")
    fields = dict(item.split("=", 1) for item in lines[0].split()[1:] if "=" in item)
    if int(fields["seed"]) != seed:
        raise ValueError(f"wrong seed {fields['seed']}")
    if fields[f"p{seat}"] != candidate or fields[f"p{1 - seat}"] != opponent:
        raise ValueError(f"wrong labels or seats: {fields['p0']}, {fields['p1']}")
    if (fields["verdict"] != "engine" or fields["terminal"] != "True"
            or int(fields["illegal"]) != 0):
        raise ValueError(f"invalid terminal verdict: {lines[0]}")
    win_seat = int(fields["engine_winner"])
    if (win_seat not in (0, 1) or fields["winner_side"] != f"p{win_seat}"
            or fields["winner"] != fields[f"p{win_seat}"]):
        raise ValueError(f"inconsistent winner and engine side: {lines[0]}")
    hp = [int(v) for v in fields["base_hp"].split(",")]
    rounds = int(fields["rounds"])
    if len(hp) != 2 or not 1 <= rounds <= 512:
        raise ValueError(f"invalid terminal HP or round count: {lines[0]}")
    return {"seed": seed, "seat": seat, "win": int(win_seat == seat), "hp": hp[seat],
            "opponent_hp": hp[1 - seat], "hp_diff": hp[seat] - hp[1 - seat],
            "rounds": rounds, "winner_side": win_seat, "log": str(path)}


def interval(values: list[float]) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(34039)
    estimates = sorted(mean(rng.choices(values, k=len(values))) for _ in range(20_000))
    return [estimates[499], estimates[19_499]]


def audit_arm(directory: Path, seeds: range, candidate: str, opponent: str) -> dict:
    results = []
    invalid = []
    by_seed = {}
    for seed in seeds:
        for seat, suffix in ((0, ""), (1, "r")):
            path = directory / f"{seed}{suffix}.log"
            try:
                results.append(read_engine_result(path, seed, seat, candidate, opponent))
            except (FileNotFoundError, UnicodeError, ValueError, KeyError) as exc:
                invalid.append({"seed": seed, "seat": seat, "log": str(path), "reason": str(exc)})
    for row in results:
        by_seed.setdefault(row["seed"], []).append(row)
    full_seeds = {seed: rows for seed, rows in by_seed.items() if len(rows) == 2}
    wins = sum(row["win"] for row in results)
    return {"label": candidate, "opponent": opponent, "expected_games": len(seeds) * 2,
            "complete": not invalid, "valid_games": len(results), "wins": wins,
            "win_rate": wins / len(results) if results else None,
            "win_rate_seed_cluster_ci": interval([mean(r["win"] for r in rs) for rs in full_seeds.values()]),
            "mean_hp_diff": mean(r["hp_diff"] for r in results) if results else None,
            "by_seat": {seat: {"games": sum(r["seat"] == seat for r in results),
                                "wins": sum(r["seat"] == seat and r["win"] for r in results)}
                        for seat in (0, 1)},
            "complete_seed_pairs": len(full_seeds), "rows": results, "invalid": invalid}


def paired_effect(left: dict, right: dict, seeds: range) -> dict:
    a = {(r["seed"], r["seat"]): r for r in left["rows"]}
    b = {(r["seed"], r["seat"]): r for r in right["rows"]}
    pairs = []
    for seed in seeds:
        keys = [(seed, 0), (seed, 1)]
        if not all(k in a and k in b for k in keys):
            continue
        pairs.append({"seed": seed, "delta_wins": sum(a[k]["win"] - b[k]["win"] for k in keys),
                      "mean_delta_hp": mean(a[k]["hp_diff"] - b[k]["hp_diff"] for k in keys)})
    wins = [p["delta_wins"] / 2 for p in pairs]
    hp = [p["mean_delta_hp"] for p in pairs]
    return {"complete": len(pairs) == len(seeds), "paired_seeds": len(pairs),
            "win_rate_delta": mean(wins) if pairs else None, "win_rate_delta_seed_cluster_ci": interval(wins),
            "mean_hp_delta": mean(hp) if pairs else None, "hp_delta_seed_cluster_ci": interval(hp),
            "by_seed": pairs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--opponent-label", required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-count", type=int, required=True)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--baseline-label")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed_count <= 0 or (args.baseline_dir is None) != (args.baseline_label is None):
        parser.error("use a positive seed count and provide baseline directory and label together")
    seeds = range(args.seed_start, args.seed_start + args.seed_count)
    candidate = audit_arm(args.candidate_dir, seeds, args.candidate_label, args.opponent_label)
    report = {"candidate": candidate}
    complete = candidate["complete"]
    if args.baseline_dir is not None:
        baseline = audit_arm(args.baseline_dir, seeds, args.baseline_label, args.opponent_label)
        report.update({"baseline": baseline, "paired": paired_effect(candidate, baseline, seeds)})
        complete = complete and baseline["complete"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for key in ("candidate", "baseline"):
        if key in report:
            arm = report[key]
            print(f"[{key}] wins={arm['wins']}/{arm['valid_games']} expected={arm['expected_games']} "
                  f"invalid={len(arm['invalid'])} mean_hp_diff={arm['mean_hp_diff']}")
    print(f"[audit] complete={complete} report={args.out}")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
