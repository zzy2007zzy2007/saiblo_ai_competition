"""Same C085 roots, nested budgets, one fixed game seed and independent search seeds."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from audit_quiet_prior import Config, check_root, collect, default_feat, load_critic_leaf, sdk, search
from my_ai.az_intent.quiet_response import search_response


def evaluate(actor, critic, feat, item, mode, seed, budgets):
    state, player, ref, _, _ = item
    before = sdk.PPO.state_to_text(state)
    results = {}
    prev = None
    for budget in budgets:
        args = actor, critic, feat, state, player, Config(budget=budget)
        if mode == "PQ16":
            menu, i, stats = search(*args)
        else:
            menu, i, stats = search_response(*args, mode=mode, seed=seed)
        check_root(menu, ref)
        visits = np.asarray(stats["visits"])
        assert visits.sum() == (0 if ref["forced"] else budget)
        assert prev is None or (visits >= prev).all()
        prev = visits
        assert sdk.PPO.state_to_text(state) == before
        results[budget] = dict(choice=i, cls=int(menu["cls"][i]), **stats)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=8754501)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--budgets", type=int, nargs="+", default=[16, 32, 64])
    args = parser.parse_args()
    if min(args.budgets) < 1 or args.budgets != sorted(set(args.budgets)):
        parser.error("budgets must be positive and strictly increasing")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    actor, _ = sdk.PPO.load_policy_from_ckpt(
        str(sdk._path("checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")), device="cpu")
    feat = default_feat()
    critic = load_critic_leaf(
        ckpt=str(sdk._path("checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")),
        feature_extractor=feat, gamma=.99, hp_scale=1., batch_size=64)
    roots = collect(actor, critic, feat, args.seed, 2, stride=16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf8") as f:
        for mode in ("PQ16", "Reply16", "Sample16"):
            for seed in range(args.seed, args.seed + (args.samples if mode == "Sample16" else 1)):
                runs = []
                for item in roots:
                    data = evaluate(actor, critic, feat, item, mode, seed, args.budgets)
                    runs.append(data)
                    row = dict(mode=mode, game=args.seed, seed=seed, player=item[1],
                               round=int(item[0].round_index), ops=item[2]["ops"], runs=data)
                    print(json.dumps(row, allow_nan=False, default=lambda v: v.tolist()),
                          file=f, flush=True)
                for b in args.budgets:
                    ms = np.array([d[b]["elapsed_s"] * 1000 for d in runs])
                    print(mode, seed, b, "ms mean/p50/p95/max, >=3s",
                          ms.mean(), np.percentile(ms, [50, 95, 100]), sum(ms >= 3000), flush=True)
                for lo, hi in combinations(args.budgets, 2):
                    counts = [sum(d[lo][k] != d[hi][k] for d in runs) for k in ("choice", "cls")]
                    print(mode, seed, lo, hi, "changed/class", *counts, "roots", len(runs), flush=True)


if __name__ == "__main__":
    main()
