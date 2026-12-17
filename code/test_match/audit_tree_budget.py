"""Contrast training Q probabilities and deployed visits at B16 vs B128 on C085 roots."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("AZAI_FEAT_FAST_BOARD", "1")

import numpy as np
import torch

from audit_quiet_prior import Config, collect, default_feat, load_critic_leaf, sdk, search
from my_ai.az_intent.ppo_leaf_model import LeafScorer


def compare(actor, critic, feat, root, net, tau, reverse):
    state, player, ref, _, _ = root
    before = sdk.PPO.state_to_text(state)
    runs = {}
    for budget in ((128, 16) if reverse else (16, 128)):
        start = perf_counter()
        menu, choice, info = search(actor, critic, feat, state, player, Config(budget=budget),
                                    **({} if net is None else {"net": net}))
        ms = (perf_counter() - start) * 1000
        assert menu["ops"] == ref["ops"] and before == sdk.PPO.state_to_text(state)
        ids = info["kept"]
        counts = np.asarray(info["visits"])[ids]
        assert not info["timeout"] and counts.sum() == (0 if menu["forced"] else budget)
        assert choice in ids and counts[ids.index(choice)] == counts.max()
        q = np.asarray(info["q"], dtype=np.float64)
        p = np.exp((q - q.max()) / tau)
        runs[budget] = dict(kept=ids, q=q.tolist(), probs=(p / p.sum()).tolist(),
                            visits=counts.tolist(), choice=int(choice),
                            q_choice=int(info["q_choice"]), ms=ms)
    a, b = runs[16], runs[128]
    assert a["kept"] == b["kept"]
    def tv(x, y):
        return float(np.abs(np.subtract(x, y)).sum() / 2)
    visit_tv = tv(np.asarray(a["visits"]) / 16, np.asarray(b["visits"]) / 128)
    return dict(player=player, round=int(state.round_index), forced=bool(menu["forced"]),
                q_tv=tv(a["probs"], b["probs"]), visit_tv=visit_tv,
                choice_changed=a["choice"] != b["choice"],
                class_changed=int(menu["cls"][a["choice"]]) != int(menu["cls"][b["choice"]]),
                q_choice_changed=a["q_choice"] != b["q_choice"], runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=8754501)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--tau", type=float, default=1.)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (args.stride > 0 and np.isfinite(args.tau) and args.tau > 0):
        parser.error("stride and temperature must be positive")
    start = perf_counter()
    torch.set_num_threads(1)
    actor, _ = sdk.PPO.load_policy_from_ckpt(
        str(sdk._path("checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")), device="cpu")
    feat = default_feat()
    critic = load_critic_leaf(
        ckpt=str(sdk._path("checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")),
        feature_extractor=feat, gamma=.99, hp_scale=1., batch_size=64)
    net = None
    if args.ckpt:
        net = LeafScorer().eval()
        net.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False)["model_state"])
    roots = collect(actor, critic, feat, args.seed, 1, stride=args.stride)
    t = perf_counter()
    rows = [compare(actor, critic, feat, root, net, args.tau, i % 2)
            for i, root in enumerate(roots)]
    active = [r for r in rows if not r["forced"]]
    if not active:
        raise ValueError("no non-forced roots")
    result = dict(seed=args.seed, stride=args.stride, tau=args.tau,
                  checkpoint=str(args.ckpt) if net is not None else None,
                  roots=len(rows), non_forced=len(active), setup_and_collect_s=t-start,
                  audit_s=perf_counter()-t)
    for key in ("choice_changed", "class_changed", "q_choice_changed"):
        result[key] = sum(r[key] for r in active)
    for key in ("q_tv", "visit_tv", 16, 128):
        values = [r["runs"][key]["ms"] if isinstance(key, int) else r[key] for r in active]
        result[f"ms_{key}" if isinstance(key, int) else key] = dict(
            mean=float(np.mean(values)), p50_p95_max=np.percentile(values, [50, 95, 100]).tolist())
    print(json.dumps(result, allow_nan=False, indent=2), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(summary=result, rows=rows), allow_nan=False,
                                       indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
