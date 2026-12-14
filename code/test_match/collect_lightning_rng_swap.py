"""Rescore each recorded lightning decision under counterfactual engine RNG states."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from my_ai.az_intent import rng_engine

if not rng_engine.enable(verbose=False):
    raise RuntimeError("isolated RNG engine unavailable")
import native_game
from repeat_q_teacher import DATA
from my_ai.az_intent.replay_distill_roots import iter_roots
from my_ai.az_intent.ppo_position_future import future_inputs, load_position_checkpoint
from my_ai.az_intent.ppo_v3_pos import _random_candidate_ops
from my_ai.az_intent.adaptive_flat_pos import _critic_context

MODEL = ROOT / "checkpoints/position_quiet_conv3d_h16_ep05_20261214.pt"
CRITIC = ROOT / "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
NET = None


def evaluate(root, player, ops, key):
    base = root.clone()
    base._g.set_rng_state(int(key))
    assert base._g.rng_state_now() == key
    obs = future_inputs(base, player)
    leaves = []
    for op in ops:
        sim = base.clone()
        sim.apply_operation_list(player, [op])
        for _ in range(16 + player):
            if sim.terminal:
                break
            sim.advance_round()
        leaves.append(sim)
    values = _critic_context().values(leaves, player, root_round=root.round_index)
    return values.astype(np.float32), obs


def collect(job):
    global NET
    path, out, limit = job
    os.environ["AZAI_PPO_V3_ADAPTIVE_CRITIC_CKPT"] = str(CRITIC)
    torch.set_num_threads(1)
    if NET is None:
        NET = load_position_checkpoint(MODEL, device="cpu").eval()
    with np.load(path) as z:
        classes, offsets, candidates = z["cls"], z["offsets"], z["candidate_ops"]
        quiet, boards, seed = z["quiet"], z["board"], int(z["seed"])
    scores, logits, ids, keys, cells, errors, players = [], [], [], [], [], [], []
    for i, state, player in iter_roots(path):
        if classes[i] != 17:
            continue
        lo, hi = offsets[i:i+2]
        xy = candidates[lo:hi, 1:3].astype(int)
        order = (xy[:, 0]*19 + xy[:, 1]).argsort()
        pos = (xy[:, 0]*19 + xy[:, 1])[order]
        ops = [op for op in _random_candidate_ops(state, player, 17)
               if state.can_apply_operation(player, op)]
        assert len(ops) == len(np.unique(pos)) == 271
        rng = np.random.default_rng([20261214, seed, i])
        original = state._g.rng_state_now()
        streams = [original, *rng.integers(0, 1 << 48, 8).tolist()]
        assert len(set(streams)) == len(streams)
        obs, ss = [], []
        for index, key in enumerate(streams):
            q, features = evaluate(state, player, ops, key)
            if index == 0:
                error = float(np.max(np.abs(q - quiet[lo:hi])))
                if not error <= 1e-4:
                    raise ValueError((path.name, i, error, q[:3], quiet[lo:lo+3]))
                errors.append(error)
            ss.append(q[order])
            obs.append(features)
        assert state._g.rng_state_now() == original
        with torch.inference_mode():
            batch = {k: torch.from_numpy(np.stack([o[k] for o in obs])).float() for k in obs[0]}
            b = torch.from_numpy(boards[i].astype(np.float32))[None].expand(len(obs), -1, -1, -1)
            output = NET(b, **batch)["action_map"][:, 17].flatten(1).numpy()[:, pos]
        scores.append(ss)
        logits.append(output)
        cells.append(pos)
        keys.append(streams)
        ids.append(i)
        players.append(player)
        if limit and len(ids) >= limit:
            break
    assert np.isfinite(logits).all() and np.isfinite(scores).all()
    np.savez(out / path.name, scores=np.array(scores).reshape(-1, 9, 271),
             logits=np.array(logits).reshape(-1, 9, 271), cells=cells,
             ids=ids, players=players, keys=np.asarray(keys, dtype=np.uint64), errors=errors)
    return len(ids), max(errors, default=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--games-per-iter", type=int, default=64)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    files = []
    for it in (range(1, 9) if args.split == "train" else (9, 10, 11)):
        group = sorted(DATA.glob(f"iter{it:04d}_game*_seed*.npz"))
        assert len(group) == 64
        files.extend(np.random.default_rng([20261214, it]).permutation(group)[:args.games_per_iter])
    print("engine", native_game.__file__, "games", len(files), flush=True)
    t0 = time.time()
    total = 0
    jobs = [(p, args.out, args.limit) for p in files]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for j, (n, err) in enumerate(pool.imap_unordered(collect, jobs), 1):
            total += n
            print(f"games={j}/{len(files)} decisions={total} error={err} seconds={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
