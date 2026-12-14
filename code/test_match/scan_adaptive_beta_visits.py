"""Offline beta sweep for full-legal adaptive critic positioning."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent.adaptive_flat_pos import select  # noqa: E402
from my_ai.az_intent.ppo_v3_collect import collect_game_policy  # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (  # noqa: E402
    _op_to_pos, _random_candidate_ops, set_random_game_seed, step_decision,
)
from my_ai.az_intent.ppo_v3_train import load_ckpt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7000003,7000013,7000023")
    ap.add_argument("--betas", default="0.25,1,2,5,10,20,40")
    ap.add_argument("--max-rounds", type=int, default=384)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    betas = [float(x) for x in args.betas.split(",") if x.strip()]
    if not seeds or not betas or any(x < 0 or not np.isfinite(x) for x in betas):
        raise ValueError("seeds and nonnegative finite betas required")

    os.environ.update({
        "AZAI_PPO_V3_POS_SOURCE": "s1hp",  # Only for collecting fixed frames.
        "AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE": "critic",
        "AZAI_PPO_V3_ADAPTIVE_CRITIC_CKPT":
            "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH": "8",
        "AZAI_PPO_V3_ADAPTIVE_B_PER_CAND": "16",
        "AZAI_PPO_V3_ADAPTIVE_B_CAP": "1024",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS": "1,4,8",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH": "0",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX": "1",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE": "full",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES": "100000",
        "AZAI_FLAT_PROB_MODE": "const",
        "AZAI_FLAT_ACT_PROB": "1",
    })
    policy, _ = load_ckpt(ROOT / "training_history/ppo_v3_e3_long/iter0150.pt",
                          device="cpu")
    frames = []
    for seed in seeds:
        windows = set()

        def decider(state, player, cls, av, macro, _board, _gen):
            window = min(args.per_class - 1,
                         int(state.round_index) * args.per_class // args.max_rounds)
            if cls in (0, 16, 17) and (cls, window) not in windows:
                cands = [op for op in _random_candidate_ops(state, player, cls)
                         if state.can_apply_operation(player, op)]
                if len(cands) > 1:
                    frames.append((seed, state.clone(), int(player), int(cls), cands))
                    windows.add((cls, window))
            op, snap = step_decision(state, player, cls, av=av, macro=macro)
            return op, snap, {}

        collect_game_policy(policy, seed, max_rounds=args.max_rounds,
                            aux=None, position_decider=decider)
        print(f"[beta-sweep] seed={seed} frames={len(windows)} {sorted(windows)}",
              flush=True)
    if not frames:
        raise RuntimeError("No eligible frames")

    rows = []
    for j, (seed, state, player, cls, cands) in enumerate(frames):
        set_random_game_seed(seed)
        ref_op, ref = select(state, player, cls, game_seed=seed,
                             candidates=cands, uniform_flat=True,
                             return_detail=True)
        ref_q = np.asarray(ref["q"], dtype=np.float64)
        result = {"frame": j, "seed": seed, "round": int(state.round_index),
                  "player": player, "cls": cls, "candidates": len(cands),
                  "reference_op": list(_op_to_pos(ref_op)),
                  "reference_q": ref["q"], "reference_wall_s": ref["wall_s"],
                  "reference_random_visits": ref["random_visits"], "arms": []}
        # Rotate order so later betas do not always pay warm/cache effects.
        order = betas[j % len(betas):] + betas[:j % len(betas)]
        for beta in order:
            os.environ["AZAI_PPO_V3_ADAPTIVE_BETA"] = str(beta)
            set_random_game_seed(seed)
            op, detail = select(state, player, cls, game_seed=seed,
                                candidates=cands, return_detail=True)
            visits = np.asarray(detail["random_visits"], dtype=np.int64)
            q = np.asarray(detail["q"], dtype=np.float64)
            chosen = int(detail["selected"])
            p = visits / visits.sum()
            ref_rank = 1 + int(np.count_nonzero(ref_q > ref_q[chosen] + 1e-9))
            arm = {"beta": beta, "op": list(_op_to_pos(op)),
                   "selected": chosen, "visits": visits.tolist(),
                   "q": detail["q"], "wall_s": detail["wall_s"],
                   "sim_rounds": detail["sim_rounds"],
                   "eval_calls": detail["eval_calls"],
                   "min2_frac": float(np.mean(visits == 2)),
                   "max_share": float(p.max()),
                   "effective_candidates": float(1.0 / np.sum(p * p)),
                   "selected_visits": int(visits[chosen]),
                   "visit_q": np.quantile(visits, [0, .25, .5, .75, .9, 1]).tolist(),
                   "reference_q_selected": float(ref_q[chosen]),
                   "reference_regret": float(ref_q.max() - ref_q[chosen]),
                   "reference_rank": ref_rank,
                   "same_as_reference": chosen == int(ref["selected"]),
                   "q_selected": float(q[chosen])}
            result["arms"].append(arm)
            print(f"[beta-sweep] frame={j} cls={cls} m={len(cands)} "
                  f"beta={beta:g} min2={arm['min2_frac']:.2f} "
                  f"maxshare={arm['max_share']:.2f} neff={arm['effective_candidates']:.1f} "
                  f"ref_regret={arm['reference_regret']:.3f} "
                  f"ref_rank={ref_rank} same={arm['same_as_reference']} "
                  f"wall={detail['wall_s']:.2f}s", flush=True)
        rows.append(result)
    dest = Path(args.json)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[beta-sweep] wrote {dest} frames={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
