"""Paired C085 replay and offline P/Q ablation on identical native states."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import ppo_leaf_ai as sdk
from my_ai.az_intent import ppo_v3_pos as pos
from my_ai.az_intent.critic_leaf import load_critic_leaf
from my_ai.az_intent.ppo_leaf_collect import default_feat, greedy_candidate, score_candidates
from my_ai.az_intent.quiet_prior import Config, search


def collect(actor, critic, feat, seed, limit, *, stride=0):
    state = sdk.PPO.GameState.initial(seed=seed, cold_handle_rule_illegal=False)
    pos.assert_cpp_engine(state, what="C085 offline audit")
    groups = defaultdict(list)
    last = {}
    while not state.terminal:
        for player in (0, 1):
            start = perf_counter()
            menu, _, _, _, scores, _ = score_candidates(None, actor, critic, state, player, feat)
            choice = greedy_candidate(menu, scores)
            elapsed = perf_counter() - start
            key = player, int(menu["cls"][choice])
            item = state.clone(), player, menu, choice, elapsed
            if (state.round_index % stride == 0 if stride else len(groups[key]) < limit):
                groups[key].append(item)
            if not stride:
                last[player] = item
            op = pos._pos_to_operation(menu["ops"][choice])
            state.apply_operation_list(player, [] if op is None else [op])
        state.advance_round()
    roots = {(p, int(s.round_index)): (s, p, m, i, t)
             for group in list(groups.values()) + [last.values()]
             for s, p, m, i, t in group}
    print(f"C085 seed={seed} rounds={state.round_index} selected={len(roots)} "
          f"groups={sorted(groups)}", flush=True)
    return list(roots.values())


def check_root(menu, ref):
    assert menu["ops"] == ref["ops"]
    np.testing.assert_array_equal(menu["cls"], ref["cls"])
    if len(ref["ops"]) > 1:
        np.testing.assert_allclose(menu["base"], ref["base"], rtol=0, atol=1e-5)
        np.testing.assert_array_equal(menu["terminal"], ref["terminal"])


def audit(actor, critic, feat, root, budgets, offset):
    state, player, ref, greedy, base_s = root
    before = sdk.PPO.state_to_text(state)
    untouched = state.clone()
    zero, idx, _ = search(actor, critic, feat, state, player, Config(budget=0))
    check_root(zero, ref)
    assert idx == greedy
    n = len(ref["ops"])
    order = np.argsort(-np.asarray(ref["base"]), kind="stable")[:4]
    labels = np.asarray(ref["cls"])
    trimmed = labels[order]
    result = dict(player=player, round=int(state.round_index), ops=ref["ops"],
                  classes=labels.tolist(), cls=int(labels[greedy]), c085=greedy,
                  base=ref["base"].tolist(), base_ms=base_s * 1000,
                  dropped_class=len(set(trimmed)) < len(set(labels)),
                  dropped_hold=pos.HOLD_CLS in labels and pos.HOLD_CLS not in trimmed,
                  terminal_candidates=int(np.sum(ref["terminal"])), runs={})
    arms = ["none", "P", "Q", "PQ"]
    for budget in budgets:
        for arm in arms[offset % 4:] + arms[:offset % 4]:
            cfg = Config(budget=budget, use_p="P" in arm, use_q="Q" in arm)
            start = perf_counter()
            menu, choice, stats = search(actor, critic, feat, state, player, cfg)
            elapsed = perf_counter() - start
            check_root(menu, ref)
            visits = np.asarray(stats["visits"])
            assert visits.shape == (n,) and np.all(visits >= 0)
            assert int(visits.sum()) == (budget if n > 1 else 0)
            assert choice in order and visits[choice] == visits.max()
            assert set(np.flatnonzero(visits)).issubset(order)
            op = pos._pos_to_operation(menu["ops"][choice])
            assert op is None or state.can_apply_operation(player, op)
            assert sdk.PPO.state_to_text(state) == before
            info = {k: stats[k] for k in ("expanded", "scored", "rounds", "q_choice",
                                          "repeat", "eval_s", "max_depth")}
            result["runs"][f"{arm}.{budget}"] = dict(
                **info, choice=int(choice), cls=int(labels[choice]), visits=visits.tolist(),
                changed=choice != greedy, disagree=choice != stats["q_choice"],
                top_share=float(visits.max() / max(1, visits.sum())),
                unvisited=float(np.mean(visits[order] == 0)), ms=elapsed * 1000)
    # A hidden mutation can survive an immediate public-state comparison.
    after = state.clone()
    for _ in range(16):
        if untouched.terminal:
            break
        untouched.advance_round()
        after.advance_round()
        assert sdk.PPO.state_to_text(after) == sdk.PPO.state_to_text(untouched)
    return result


def summarize(rows):
    summary = {}
    for name in rows[0]["runs"]:
        runs = [row["runs"][name] for row in rows]
        summary[name] = {k: float(np.mean([run[k] for run in runs]))
                         for k in ("changed", "disagree", "top_share", "unvisited", "ms",
                                   "expanded", "scored", "rounds", "repeat", "eval_s", "max_depth")}
        summary[name]["p50_p95_max_ms"] = np.percentile(
            [run["ms"] for run in runs], [50, 95, 100]).tolist()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=8754500)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 8, 16])
    args = parser.parse_args()
    if args.per_class < 1 or min(args.budgets) < 1:
        parser.error("positive class count and budgets required")
    torch.set_num_threads(1)
    actor, _ = sdk.PPO.load_policy_from_ckpt(
        str(sdk._path("checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")), device="cpu")
    feat = default_feat()
    critic = load_critic_leaf(
        ckpt=str(sdk._path("checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")),
        feature_extractor=feat, gamma=0.99, hp_scale=1., batch_size=64)
    roots = collect(actor, critic, feat, args.seed, args.per_class)
    rows = []
    for i, root in enumerate(roots):
        rows.append(audit(actor, critic, feat, root, args.budgets, i))
        print(f"root {i + 1}/{len(roots)} P{root[1]} t={root[0].round_index} "
              f"class={rows[-1]['cls']} OK", flush=True)
    overall = summarize(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[f"p{row['player']}"].append(row)
        groups[f"class{row['cls']}"].append(row)
    report = dict(seed=args.seed, roots=len(rows), summary=overall, rows=rows,
                  groups={k: dict(n=len(v), summary=summarize(v)) for k, v in groups.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2,
                                   default=lambda v: v.tolist()), encoding="utf8")
    for name, rec in sorted(overall.items()):
        print(f"{name:8s} changed={rec['changed']:.1%} top={rec['top_share']:.1%} "
              f"unvisited={rec['unvisited']:.1%} rounds={rec['rounds']:.0f} "
              f"p50/p95/max ms={np.round(rec['p50_p95_max_ms'], 1)}")


if __name__ == "__main__":
    main()
