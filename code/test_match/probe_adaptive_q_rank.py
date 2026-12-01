"""Measure when adaptive-flat candidate Q rankings stop changing.

Example::

  python code/test_match/probe_adaptive_q_rank.py \
    --log training_history/example/seed123_p0.log --seed 123 \
    --frame 25:0:0 --frame 25:0:17 --frame 150:0:16 \
    --source ppo_stats --out training_history/adaptive_q_rank/probe.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from replay_adaptive_decisions import replay_decisions
from my_ai.az_intent.adaptive_flat_pos import select
from my_ai.az_intent.ppo_v3_pos import _random_candidate_ops


def summarize_trace(trace: list[dict], field: str) -> dict:
    final = trace[-1][field]
    last_change = next((int(trace[i]["random_done"])
                        for i in range(len(trace) - 1, 0, -1)
                        if trace[i][field] != trace[i - 1][field]), 0)
    return {"last_change_random": last_change,
            "fraction": last_change / int(trace[-1]["random_done"]),
            "final": final}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--frame", action="append", required=True,
                    help="round:player:class, repeat for multiple decision points")
    ap.add_argument("--source", choices=("random", "ppo_stats"), default="ppo_stats")
    ap.add_argument("--both", type=int, choices=(0, 1), default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    os.environ.update({
        "AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE": "critic",
        "AZAI_PPO_V3_ADAPTIVE_CRITIC_CKPT": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH": "8",
        "AZAI_PPO_V3_ADAPTIVE_BETA": "5",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS": "1,4,8",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH": str(args.both),
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_ACTION_SOURCE": args.source,
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_MLP_SELECT": "sample",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX": "1",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE": "full",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES": "100000",
        "AZAI_FLAT_PROB_MODE": "const",
        "AZAI_FLAT_ACT_PROB": "1",
        "AZAI_PPO_V3_ADAPTIVE_RANK_TRACE": "1",
    })
    requested: dict[tuple[int, int], list[int]] = {}
    for spec in args.frame:
        r, side, cls = (int(x) for x in spec.split(":"))
        requested.setdefault((r, side), []).append(cls)
    result = []
    for r, side, state in replay_decisions(args.log, args.seed,
                                            {key[0] for key in requested}):
        for cls in requested.get((r, side), []):
            candidates = [op for op in _random_candidate_ops(state, side, cls)
                          if state.can_apply_operation(side, op)]
            if len(candidates) <= 1:
                result.append({"round": r, "side": side, "cls": cls,
                               "candidates": len(candidates), "skipped": "at most one legal position"})
                continue
            entry = {"round": r, "side": side, "cls": cls,
                     "candidates": len(candidates), "runs": []}
            for per_candidate, cap in ((16, 1024), (32, 2048)):
                os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = str(per_candidate)
                os.environ["AZAI_PPO_V3_ADAPTIVE_B_CAP"] = str(cap)
                op, detail = select(state, side, cls, game_seed=args.seed,
                                    candidates=candidates, return_detail=True)
                trace = detail["rank_trace"]
                entry["runs"].append({
                    "per_candidate": per_candidate, "cap": cap,
                    "random": detail["random"], "wall_s": detail["wall_s"],
                    "selected": [int(op.op_type), int(op.arg0), int(op.arg1)],
                    "top1": summarize_trace(trace, "top1"),
                    "top3": summarize_trace(trace, "top3"),
                    "full_rank": summarize_trace(trace, "rank"),
                    "trace": trace,
                })
            entry["same_selection_16_vs_32"] = (entry["runs"][0]["selected"] ==
                                                  entry["runs"][1]["selected"])
            result.append(entry)
            print(f"round={r} p{side} cls={cls} m={len(candidates)} "
                  f"B={entry['runs'][0]['random']}/{entry['runs'][1]['random']} "
                  f"same={entry['same_selection_16_vs_32']}", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
