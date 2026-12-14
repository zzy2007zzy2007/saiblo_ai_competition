"""Compare small approximate inference batches in adaptive PPO positioning."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if os.environ.get("AZAI_NATIVE_GAME_DIR"):
    sys.path.insert(0, os.environ["AZAI_NATIVE_GAME_DIR"])
    import native_game  # noqa: F401  # Keep the benchmark on the chosen engine.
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
    ap.add_argument("--seed", type=int, default=7000003)
    ap.add_argument("--max-rounds", type=int, default=384)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--batches", default="1,4,8,16")
    ap.add_argument("--beta", type=float, default=0.25)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    batches = [int(s.strip()) for s in args.batches.split(",") if s.strip()]
    if not batches or batches[0] != 1 or len(set(batches)) != len(batches):
        raise ValueError("batches must start with 1 and be unique")
    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "s1hp"
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "16"
    os.environ["AZAI_PPO_V3_ADAPTIVE_BETA"] = str(args.beta)
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_CAP"] = "1024"
    pol, _ = load_ckpt(ROOT / "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
                       device="cpu")
    frames = []
    windows = set()
    classes = {0, 16, 17}

    def decider(state, player, cls, av, macro, _board, _gen):
        window = min(args.per_class - 1,
                     int(state.round_index) * args.per_class // args.max_rounds)
        if cls in classes and (cls, window) not in windows:
            cands = [op for op in _random_candidate_ops(state, player, cls)
                     if state.can_apply_operation(player, op)]
            if len(cands) > 1:
                frames.append((state.clone(), int(player), int(cls), cands))
                windows.add((cls, window))
        op, snap = step_decision(state, player, cls, av=av, macro=macro)
        return op, snap, {}

    collect_game_policy(pol, args.seed, max_rounds=args.max_rounds,
                        aux=None, position_decider=decider)
    print(f"[batch] collected {len(frames)} frames: "
          f"{[(int(s.round_index), p, c, len(ops)) for s, p, c, ops in frames]}",
          flush=True)
    if not frames:
        raise RuntimeError("No eligible frames")
    os.environ["AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH"] = "1"
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "2"
    set_random_game_seed(args.seed)
    select(frames[0][0], frames[0][1], frames[0][2], game_seed=args.seed,
           candidates=frames[0][3])
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "16"

    rows = []
    for j, (state, player, cls, cands) in enumerate(frames):
        for repeat in range(args.repeats):
            results = {}
            order = batches if repeat % 2 == 0 else list(reversed(batches))
            for batch in order:
                os.environ["AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH"] = str(batch)
                set_random_game_seed(args.seed)
                op, detail = select(state, player, cls, game_seed=args.seed,
                                    candidates=cands, return_detail=True)
                results[batch] = {"op": list(_op_to_pos(op)), "detail": detail}
            baseline = results[1]
            for batch in batches:
                result = results[batch]
                q_diff = np.asarray(result["detail"]["q"]) - np.asarray(baseline["detail"]["q"])
                row = {"frame": j, "repeat": repeat, "round": int(state.round_index),
                       "player": player, "cls": cls, "candidates": len(cands),
                       "batch": batch, "order": order, "q_max_abs_diff": float(np.max(np.abs(q_diff))),
                       "changed": result["op"] != baseline["op"], **result}
                rows.append(row)
                d = result["detail"]
                print(f"[batch] frame={j} rep={repeat} cls={cls} m={len(cands)} "
                      f"K={batch} wall={d['wall_s']:.3f}s calls={d['eval_calls']} "
                      f"leaves={d['eval_leaves']} advances={d['sim_rounds']} "
                      f"changed={row['changed']} qmax={row['q_max_abs_diff']:.5f}",
                      flush=True)
    dest = Path(args.json)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for batch in batches:
        group = [row for row in rows if row["batch"] == batch]
        print(f"[batch] K={batch} total_wall={sum(r['detail']['wall_s'] for r in group):.3f}s "
              f"eval_calls={sum(r['detail']['eval_calls'] for r in group)} "
              f"changed={sum(r['changed'] for r in group)}/{len(group)} "
              f"q_max_abs_diff={max(r['q_max_abs_diff'] for r in group):.5f}", flush=True)
    print(f"[batch] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
