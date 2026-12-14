"""Compare two verify_equiv.py runs: bit-level state equality + speedup.

The state part is compared field by field (the timing fields are expected to
differ), so this is the authoritative equivalence check:
  - same number of rounds per seed, same `ended_early` flag
  - per-round SHA-256 fingerprints byte-identical => every observable piece of
    state (rng_state, hp, coins, levels, cds, towers, ants, pheromone bits,
    winner) is bit-identical on every round of every seed.

Usage:
  python code/cpp_engine/prof/compare_equiv.py A.json B.json [--labels base,opt]
"""
from __future__ import annotations

import argparse
import json
import statistics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--labels", default="base,opt")
    args = ap.parse_args()
    la, lb = args.labels.split(",")

    A = json.load(open(args.a))
    B = json.load(open(args.b))

    bad = 0
    total_rounds = 0
    for seed in A["per_seed"]:
        if seed not in B["per_seed"]:
            print(f"seed {seed}: missing in B")
            bad += 1
            continue
        a, b = A["per_seed"][seed], B["per_seed"][seed]
        if a["rounds"] != b["rounds"]:
            print(f"seed {seed}: round count {a['rounds']} vs {b['rounds']}")
            bad += 1
            continue
        if a["ended_early"] != b["ended_early"]:
            print(f"seed {seed}: ended_early differs")
            bad += 1
        fa, fb = a["fingerprints"], b["fingerprints"]
        n = 0
        for i, (x, y) in enumerate(zip(fa, fb)):
            n += 1
            if x != y:
                print(f"seed {seed}: FIRST DIVERGENCE at round {i + 1}\n  {la}={x}\n  {lb}={y}")
                bad += 1
                break
        total_rounds += n

    # speedup: per-seed us/round
    ua = [d["us_per_round"] for d in A["per_seed"].values()]
    ub = [d["us_per_round"] for d in B["per_seed"].values()]
    print()
    print(f"seeds compared          : {len(A['per_seed'])}")
    print(f"rounds compared         : {total_rounds} (fingerprints, 256-bit each)")
    print(f"state mismatches        : {bad}")
    print(f"{la:>8s} us/round mean    : {statistics.mean(ua):8.2f}  sd={statistics.stdev(ua):6.2f}")
    print(f"{lb:>8s} us/round mean    : {statistics.mean(ub):8.2f}  sd={statistics.stdev(ub):6.2f}")
    print(f"speedup ({la}/{lb})     : {statistics.mean(ua) / statistics.mean(ub):.3f}x")
    pairs = [(x - y) for x, y in zip(ua, ub)]
    print(f"paired delta us/round   : mean={statistics.mean(pairs):.2f} "
          f"sd={statistics.stdev(pairs):.2f} n={len(pairs)}")
    print(f"paired speedup median   : {statistics.median([x / y for x, y in zip(ua, ub)]):.3f}x")
    print(f"p50 us/round {la}/{lb}   : {A['us_per_round_p50']:.2f} / {B['us_per_round_p50']:.2f}")
    print()
    print("EQUIVALENT: yes" if bad == 0 else "EQUIVALENT: NO")


if __name__ == "__main__":
    main()
