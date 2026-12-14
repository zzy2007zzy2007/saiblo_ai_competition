"""Matched-action-count decay vs constant rollout schedule on M48's prefix tree."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["AZAI_ROLLOUT_SAMPLES"] = "1"  # expose per-candidate tree stats in both arms
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch  # noqa: E402

from my_ai.az_intent.az_selfplay import load_three_models, make_net_fn_from_ckpt  # noqa: E402
from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from my_ai.fireable_features import FeatureExtractor  # noqa: E402

H = 16
P_CONST = sum(math.exp(-r / 3.0) for r in range(H)) / H


def probe(state, mode, feat, net_fn, value_model):
    search = FlatRolloutGreedy(
        net_fn, k=48, rollouts_per_candidate=64, horizon=H,
        max_total_rounds=49152, value_model=value_model,
        feature_extractor=feat, value_batch=32, value_tanh=True,
        eval_mode="net", rollout_mode="random", rollout_random_side="opponent",
        rollout_prob_mode=mode, rollout_decay_c=1.0, rollout_decay_k=3.0,
        rollout_act_prob=P_CONST, rollout_build_ratio=0.7,
        rollout_seed=53, rollout_share_prefix=True)
    depth_actions = [0] * H
    depth_calls = [0] * H
    trees = []
    decide = search._decide_actions
    tree_rollout = search._tree_rollout_value

    def counted_decide(sim, rng, ctx, player, depth):
        ops = decide(sim, rng, ctx, player, depth)
        depth_calls[depth] += 1
        depth_actions[depth] += len(ops)
        return ops

    def counted_tree(child, player, rngs):
        score = tree_rollout(child, player, rngs)
        if search.last_tree_stats is not None:
            trees.append(search.last_tree_stats)
        return score

    search._decide_actions = counted_decide
    search._tree_rollout_value = counted_tree
    start = time.perf_counter()
    result = search.search(state.clone(), 0)
    wall = time.perf_counter() - start
    n_roll = int(search.last_rollouts)
    n_cand = len(result.bundles)
    n_paths = n_roll * n_cand
    row = {
        "mode": mode, "wall_s": wall, "n_cand": n_cand,
        "n_rollouts_per_cand": n_roll, "n_paths": n_paths,
        "tree_nodes": sum(t[0] for t in trees),
        "unique_leaves": sum(t[2] for t in trees),
        "leaf_paths": sum(t[1] for t in trees),
        "actual_actions": sum(depth_actions),
        "actions_per_path": sum(depth_actions) / max(n_paths, 1),
        "early_actions_per_path": sum(depth_actions[:4]) / max(n_paths, 1),
        "late_actions_per_path": sum(depth_actions[8:]) / max(n_paths, 1),
        "depth_calls": depth_calls, "depth_actions": depth_actions,
        "chosen_index": int(result.chosen_index),
        "chosen_bundle": str(result.chosen_bundle),
    }
    print(f"[probe] {mode} cand={n_cand} N={n_roll} nodes={row['tree_nodes']} "
          f"unique={row['unique_leaves']} actions/path={row['actions_per_path']:.3f} "
          f"early={row['early_actions_per_path']:.3f} "
          f"late={row['late_actions_per_path']:.3f} wall={wall:.2f}s", flush=True)
    return row


def main():
    torch.set_num_threads(1)
    ckpt = ROOT / "checkpoints/posnet_A_k5_m32.pt"
    feat = FeatureExtractor(max_actions=96)
    _, net_fn = make_net_fn_from_ckpt(str(ckpt), feat,
                                      value_tanh=True, value_rel_to_abs=0.0)
    _, _, value_model = load_three_models(str(ckpt))
    value_model.eval()
    rows = []
    print(f"[probe] p_const={P_CONST:.9f}; expected attempts/path={H * P_CONST:.6f}",
          flush=True)
    for i, seed in enumerate((10, 11, 12)):
        st = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=True)
        for _ in range(60):
            st.advance_round()
        for mode in (("decay", "const") if i % 2 == 0 else ("const", "decay")):
            row = probe(st, mode, feat, net_fn, value_model)
            row["seed"] = seed
            rows.append(row)
    dest = ROOT / "training_history/flat_prob_schedule_matched_20261129.json"
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[probe] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
