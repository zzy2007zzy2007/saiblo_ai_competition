"""Repeat only the search RNG at recorded lightning roots; preserve game RNG."""
import argparse
import sys
import multiprocessing as mp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import my_ai.az_intent.distill_future_cache  # set up engine paths
from my_ai.az_intent.replay_distill_roots import iter_roots
import torch

DATA = ROOT / "training_history/ppo_e3_adaptive_critic_k8_beta5_noq_12iter_20261130/distill"
CACHE = ROOT / "training_history/qdistill_h16_cache_20261214"
MODEL = ROOT / "checkpoints/position_q_conv3d_h16_ep05_20261214.pt"


def run_game(job):
    path, out, limit = job
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_pos import _random_candidate_ops
    from my_ai.az_intent.adaptive_flat_pos import select
    with np.load(path) as z:
        seed = int(z["seed"])
        cls, ops, offsets = z["cls"], z["candidate_ops"], z["offsets"]
        orig, counts = z["q"], z["random_visits"]
    ids, scores, errors = [], [], []
    for i, state, player in iter_roots(path):
        if cls[i] != 17:
            continue
        candidates = [op for op in _random_candidate_ops(state, player, 17)
                      if state.can_apply_operation(player, op)]
        lo, hi = offsets[i:i+2]
        assert len(candidates) == hi-lo

        def search(key):
            return select(state, player, 17, candidates=candidates, game_seed=key,
                          return_detail=True)[1]

        if not ids:
            control = search(seed)
            err = np.max(np.abs(orig[lo:hi] - np.array(control["q"], dtype=np.float32)))
            same_n = np.array_equal(control["random_visits"], counts[lo:hi])
            if err > 1e-4 or not same_n:
                raise ValueError((path.name, i, err, same_n, orig[lo:lo+3], control["q"][:3]))
            errors.append(float(err))
        fresh = search(seed + 100000000)
        assert sum(fresh["random_visits"]) == counts[lo:hi].sum()
        q = np.full(361, -np.inf, dtype=np.float32)
        xy = ops[lo:hi, 1:3].astype(int)
        q[xy[:, 0]*19+xy[:, 1]] = fresh["q"]
        scores.append(q)
        ids.append(i)
        if limit and len(ids) >= limit:
            break
    np.savez(out / path.name, ids=ids, q=np.asarray(scores).reshape(-1,361), errors=errors)
    return len(ids), max(errors, default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--games-per-iter", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    files = [p for it in (9, 10, 11) for p in
             sorted(DATA.glob(f"iter{it:04d}_game*_seed*.npz"))[:args.games_per_iter]]
    assert len(files) == 3 * args.games_per_iter
    jobs = [(p, args.out, args.limit) for p in files]
    total = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for j, (n, err) in enumerate(pool.imap_unordered(run_game, jobs), 1):
            total += n
            print(f"games={j} decisions={total} control_error={err}", flush=True)


if __name__ == "__main__":
    main()
