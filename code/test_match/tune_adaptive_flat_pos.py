"""Replay one E3 self-play game and compare B/beta on fixed decision states."""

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

from my_ai.az_intent.adaptive_flat_pos import select
from my_ai.az_intent.ppo_v3_collect import collect_game_policy
from my_ai.az_intent.ppo_v3_pos import (_op_to_pos, _random_candidate_ops,
                                        set_random_game_seed, step_decision)
from my_ai.az_intent.ppo_v3_train import load_ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-rounds", type=int, default=384)
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "s1hp"
    pol, _ = load_ckpt(ROOT / "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
                       device="cpu")
    frames = []
    counts = {0: 0, 16: 0, 17: 0}
    windows = set()

    def decider(state, player, cls, av, macro, _board, _gen):
        window = min(args.per_class - 1,
                     int(state.round_index) * args.per_class // args.max_rounds)
        if cls in counts and (cls, window) not in windows:
            cands = [op for op in _random_candidate_ops(state, player, cls)
                     if state.can_apply_operation(player, op)]
            if len(cands) > 1:
                frames.append((state.clone(), int(player), int(cls), cands))
                counts[cls] += 1
                windows.add((cls, window))
        op, snap = step_decision(state, player, cls, av=av, macro=macro)
        return op, snap, {}

    collect_game_policy(pol, args.seed, max_rounds=args.max_rounds,
                        aux=None, position_decider=decider)
    print(f"[tune] collected {len(frames)} frames {counts}", flush=True)
    results = []
    for j, (state, player, cls, cands) in enumerate(frames):
        set_random_game_seed(args.seed)
        ref, ref_d = select(state, player, cls, game_seed=args.seed,
                            candidates=cands, uniform_flat=True, return_detail=True)
        row = {"frame": j, "seed": args.seed, "round": int(state.round_index),
               "player": player, "cls": cls, "m": len(cands),
               "reference": {"op": _op_to_pos(ref), "wall_s": ref_d["wall_s"],
                             "sim_rounds": ref_d["sim_rounds"]}, "arms": []}
        for per in (4, 8, 16):
            os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = str(per)
            for beta in (0.25, 0.5, 1.0):
                os.environ["AZAI_PPO_V3_ADAPTIVE_BETA"] = str(beta)
                op, d = select(state, player, cls, game_seed=args.seed,
                               candidates=cands, return_detail=True)
                random_visits = np.asarray(d["random_visits"])
                random_q = (np.asarray(d["q"]) * (1 + random_visits)
                            - np.asarray(d["quiet"])) / random_visits
                row["arms"].append({"per": per, "beta": beta,
                    "op": _op_to_pos(op), "same_as_reference": _op_to_pos(op) == _op_to_pos(ref),
                    "random": d["random"], "wall_s": d["wall_s"],
                    "sim_rounds": d["sim_rounds"],
                    "min_visits": min(d["random_visits"]),
                    "max_visits": max(d["random_visits"]),
                    "merged_vs_random_argmax_same": d["selected"] == int(np.argmax(random_q))})
        results.append(row)
        print(f"[tune] frame={j} round={row['round']} p{player} cls={cls} m={len(cands)} "
              f"reference={_op_to_pos(ref)} {ref_d['wall_s']:.1f}s", flush=True)
    dest = Path(args.json)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tune] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
