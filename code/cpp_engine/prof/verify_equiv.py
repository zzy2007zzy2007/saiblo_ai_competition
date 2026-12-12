"""Bit-level equivalence + wall-clock A/B for two native_game builds.

Builds a per-round SHA-256 fingerprint over EVERY observable piece of engine
state and checks that two engine builds (baseline vs optimized) produce
byte-identical fingerprints for the same seed + the same op script.  Also times
`advance_round()` per round so the speedup can be reported on the same runs.

Compared state per round (all bit-exact):
  rng_state, base_hp(0/1), coin(0/1), base_levels(0/1) (speedLv, anthpLv),
  weapon_cds(0/1), full tower_details, full ant_details,
  pheromone_flat() as raw IEEE-754 bits, is_ended, winner.

Usage:
  python code/cpp_engine/prof/verify_equiv.py --pyd-dir DIR --out FILE \
      [--seeds 20] [--rounds 250] [--base-seed 1]

  # then diff the two FILEs (they must be byte-identical) and compare the
  # timings printed at the end.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
import time
from pathlib import Path

OP_TYPES = [11, 12, 13, 21, 22, 23, 24, 31, 32]
VALID_TOWER_TYPES = [1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43]
MAX_OPS = 4


def make_op_script(seed: int, rounds: int):
    """Deterministic per-(seed, round) op script; identical for both builds."""
    script = []
    for r in range(rounds):
        rng = random.Random(seed * 1000003 + r)
        round_ops = []
        for _ in range(2):
            n = rng.randint(0, MAX_OPS)
            ops = []
            for _ in range(n):
                t = rng.choice(OP_TYPES)
                if t == 12:
                    ops.append([t, rng.randint(0, 30), rng.choice(VALID_TOWER_TYPES)])
                else:
                    ops.append([t, rng.randint(0, 18), rng.randint(0, 18)])
            round_ops.append(ops)
        script.append(round_ops)
    return script


def fingerprint(g, round_idx: int) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<QQ", round_idx, g.rng_state_now()))
    h.update(struct.pack("<ii", g.base_hp(0), g.base_hp(1)))
    h.update(struct.pack("<ii", g.coin(0), g.coin(1)))
    for p in (0, 1):
        lv = g.base_levels(p)
        h.update(struct.pack("<ii", lv[0], lv[1]))
        cd = g.weapon_cds(p)
        h.update(struct.pack("<iiii", cd[0], cd[1], cd[2], cd[3]))
    tw = g.tower_details()
    h.update(struct.pack("<i", len(tw)))
    for t in tw:
        h.update(struct.pack("<11i", *t))
    an = g.ant_details()
    h.update(struct.pack("<i", len(an)))
    for a in an:
        h.update(struct.pack("<12i", *a))
    ph = g.pheromone_flat()  # list[float], 2*19*19
    h.update(struct.pack("<i", len(ph)))
    h.update(struct.pack(f"<{len(ph)}d", *ph))
    h.update(struct.pack("<ii", 1 if g.is_ended() else 0, g.winner()))
    return h.hexdigest()


def run(module, seeds, rounds, policy="enhanced"):
    per_seed = {}
    round_times_ns = []
    total_rounds = 0
    for seed in seeds:
        script = make_op_script(seed, rounds)
        g = module.NativeGame()
        g.init_game(seed=seed, movement_policy=policy, cold=True)
        fps = []
        ns_this_seed = 0
        n_rounds = 0
        for r in range(rounds):
            ops0, ops1 = script[r]
            g.apply_operation_list(0, ops0)
            g.apply_operation_list(1, ops1)
            t0 = time.perf_counter_ns()
            cont = g.advance_round()
            t1 = time.perf_counter_ns()
            round_times_ns.append(t1 - t0)
            ns_this_seed += t1 - t0
            n_rounds += 1
            fps.append(fingerprint(g, r + 1))
            if not cont:
                break
        per_seed[seed] = {
            "rounds": n_rounds,
            "fingerprints": fps,
            "final": fps[-1] if fps else None,
            "ended_early": n_rounds < rounds,
            "us_per_round": ns_this_seed / max(n_rounds, 1) / 1000.0,
        }
        total_rounds += n_rounds
    return {
        "per_seed": per_seed,
        "total_rounds": total_rounds,
        "us_per_round_mean": sum(round_times_ns) / max(len(round_times_ns), 1) / 1000.0,
        "us_per_round_p50": sorted(round_times_ns)[len(round_times_ns) // 2] / 1000.0,
        "round_times_ns": round_times_ns,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pyd-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds (1..N)")
    ap.add_argument("--rounds", type=int, default=250)
    ap.add_argument("--policy", default="enhanced")
    ap.add_argument("--dump-script", default=None,
                    help="write per-seed op scripts (ops_seed<N>.json) to this dir and exit")
    args = ap.parse_args()

    if args.dump_script:
        outdir = Path(args.dump_script)
        outdir.mkdir(parents=True, exist_ok=True)
        for seed in range(1, args.seeds + 1):
            script = make_op_script(seed, args.rounds)
            with open(outdir / f"ops_seed{seed}.json", "w") as f:
                json.dump(script, f)
        print(f"wrote {args.seeds} op scripts to {outdir}")
        return

    sys.path.insert(0, str(Path(args.pyd_dir).resolve()))
    import native_game  # noqa: E402

    assert Path(native_game.__file__).resolve().parent == Path(args.pyd_dir).resolve(), (
        f"imported native_game from {native_game.__file__}, expected {args.pyd_dir}")

    seeds = list(range(1, args.seeds + 1))
    res = run(native_game, seeds, args.rounds, args.policy)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=0)

    print(f"pyd={native_game.__file__}")
    print(f"seeds={len(seeds)} rounds_cap={args.rounds} total_rounds={res['total_rounds']} "
          f"mean_us/round={res['us_per_round_mean']:.2f} p50={res['us_per_round_p50']:.2f}")
    for seed, d in res["per_seed"].items():
        print(f"  seed {seed:3d}: rounds={d['rounds']:4d} ended_early={d['ended_early']} "
              f"us/round={d['us_per_round']:.2f} final_fp={d['final'][:16]}")


if __name__ == "__main__":
    main()
