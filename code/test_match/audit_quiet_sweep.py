"""Single-thread fixed-state diagnostic for C090. No win-rate inference."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from audit_quiet_prior import (
    Config, check_root, collect, default_feat, load_critic_leaf, pos, sdk, search,
)


ARMS = {
    "C090": {}, "D5": dict(depth=5), "K8": dict(width=8), "T2": dict(tau=2.),
    "C4": dict(cpuct=4.), "D5K8": dict(depth=5, width=8),
    "all": dict(depth=5, width=8, tau=2., cpuct=4.),
}
CONFIGS = {f"{name}.{budget}": Config(budget=budget, **params)
           for name, params in ARMS.items() for budget in (16, 64)}


def sweep(actor, critic, feat, root, offset):
    state, player, ref, greedy, _ = root
    before = sdk.PPO.state_to_text(state)
    labels = ref["cls"]
    runs = {}
    keys = list(CONFIGS)
    i = offset % len(keys)
    for key in keys[i:] + keys[:i]:
        cfg = CONFIGS[key]
        menu, choice, stats = search(actor, critic, feat, state, player, cfg)
        check_root(menu, ref)
        assert sdk.PPO.state_to_text(state) == before
        visits = np.asarray(stats["visits"])
        kept = stats["kept"]
        n = int(visits.sum())
        assert not stats["timeout"] and n == (0 if menu["forced"] else cfg.budget)
        assert choice in kept and visits[choice] == visits.max()
        assert set(np.flatnonzero(visits)).issubset(kept)
        assert kept == np.argsort(-np.asarray(ref["base"]), kind="stable")[:cfg.width].tolist()
        op = pos._pos_to_operation(menu["ops"][choice])
        assert op is None or state.can_apply_operation(player, op)
        runs[key] = dict(
            **stats, choice=choice, cls=int(labels[choice]), visited=int(np.count_nonzero(visits)),
            coverage=np.count_nonzero(visits) / len(kept),
            top_share=float(visits.max()) / max(n, 1), repeat_rate=stats["repeat"] / max(n, 1),
            advances=stats["rounds"] + stats["replay"], ms=1000 * stats["elapsed_s"],
            changed_c085=choice != greedy, disagree_q=choice != stats["q_choice"])
    for key, run in runs.items():
        arm, b = key.split(".")
        for label, target in (("c090", "C090.16"), ("b16", arm + ".16"),
                              ("same_budget", "C090." + b)):
            baseline = runs[target]
            run["changed_" + label] = run["choice"] != baseline["choice"]
            run["class_changed_" + label] = run["cls"] != baseline["cls"]
            run["visit_tv_" + label] = float(np.abs(
                np.asarray(run["visits"]) / max(1, sum(run["visits"]))
                - np.asarray(baseline["visits"]) / max(1, sum(baseline["visits"]))).sum() / 2)
    return dict(round=int(state.round_index), player=player, ops=ref["ops"],
                classes=labels.tolist(), base=ref["base"].tolist(), c085=greedy,
                forced=bool(ref["forced"]), runs=runs)


def summarize(rows):
    out = {}
    for key in CONFIGS:
        runs = [row["runs"][key] for row in rows]
        metrics = ["expanded", "scored", "rounds", "replay", "advances", "repeat", "repeat_rate",
                   "max_depth", "visited", "coverage", "top_share", "dropped_hold", "dropped_class",
                   "ms", "eval_s", "disagree_q"]
        metrics.extend(k for k in runs[0] if k.startswith(("changed_", "class_changed_", "visit_tv_")))
        out[key] = {k: float(np.mean([r[k] for r in runs])) for k in metrics}
        out[key]["p50_p95_max_ms"] = np.percentile([r["ms"] for r in runs], [50, 95, 100]).tolist()
    return dict(n=len(rows), forced=sum(r["forced"] for r in rows), means=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="JSONL, one record per root")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    actor, _ = sdk.PPO.load_policy_from_ckpt(
        str(sdk._path("checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")), device="cpu")
    feat = default_feat()
    critic = load_critic_leaf(
        ckpt=str(sdk._path("checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")),
        feature_extractor=feat, gamma=.99, hp_scale=1., batch_size=64)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(configs={k: asdict(v) for k, v in CONFIGS.items()}, groups={})
    with args.out.open("w", encoding="utf8") as log:
        for seed, stride in [(8754500, 0), (8754501, 16)]:
            roots = collect(actor, critic, feat, seed, 2, stride=stride)
            if not stride:
                assert len(roots) == 21
            rows = []
            for i, root in enumerate(roots):
                row = dict(seed=seed, **sweep(actor, critic, feat, root, i))
                rows.append(row)
                print(json.dumps(row, allow_nan=False, default=lambda x: x.tolist()), file=log, flush=True)
                print(f"{seed} root {i+1}/{len(roots)} t={row['round']} P{row['player']} OK", flush=True)
            group = summarize(rows)
            summary["groups"][str(seed)] = group
            for arm, m in group["means"].items():
                print(f"{seed} {arm:10s} vsC090={m['changed_c090']:.1%} vsB16={m['changed_b16']:.1%}"
                      f" coverage={m['coverage']:.1%} expanded={m['expanded']:.1f}"
                      f" advances={m['advances']:.1f} repeat={m['repeat_rate']:.1%} ms={m['ms']:.1f}")
            args.out.with_name("summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
