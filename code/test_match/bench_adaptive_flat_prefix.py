"""Compare identical adaptive-flat rollouts with and without prefix reuse."""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if os.environ.get("AZAI_NATIVE_GAME_DIR"):
    sys.path.insert(0, os.environ["AZAI_NATIVE_GAME_DIR"])
    import native_game  # noqa: F401  # Load the isolated engine before facade imports.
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
    ap.add_argument("--const-prob", type=float, default=0.219418424)
    ap.add_argument("--beta", type=float, default=0.25,
                    help="Adaptive allocation beta (default preserves historical benchmark)")
    ap.add_argument("--prob-modes", default="const,decay",
                    help="Comma-separated rollout probability modes")
    ap.add_argument("--profile-frames", default="",
                    help="Comma-separated frame indices to profile under constant probability")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    if not 0.0 <= args.const_prob <= 1.0:
        raise ValueError("const-prob must be in [0, 1]")
    prob_modes = [x.strip() for x in args.prob_modes.split(",") if x.strip()]
    if not prob_modes or any(x not in ("const", "decay") for x in prob_modes):
        raise ValueError("prob-modes must contain const and/or decay")
    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "s1hp"
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "16"
    os.environ["AZAI_PPO_V3_ADAPTIVE_BETA"] = str(args.beta)
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_CAP"] = "1024"
    os.environ["AZAI_FLAT_ACT_PROB"] = str(args.const_prob)
    os.environ["AZAI_FLAT_DECAY_C"] = "1.0"
    os.environ["AZAI_FLAT_DECAY_K"] = "3.0"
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
    print(f"[prefix] collected {len(frames)} frames: "
          f"{[(int(s.round_index), p, c, len(ops)) for s, p, c, ops in frames]}",
          flush=True)
    if not frames:
        raise RuntimeError("No frames collected")
    # Load the leaf model and warm up Torch/C++ before timed comparisons.
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "2"
    os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX"] = "0"
    os.environ["AZAI_FLAT_PROB_MODE"] = "decay"
    set_random_game_seed(args.seed)
    select(frames[0][0], frames[0][1], frames[0][2], game_seed=args.seed,
           candidates=frames[0][3])
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "16"

    if args.profile_frames:
        selected = [int(x) for x in args.profile_frames.split(",") if x.strip()]
        profiles = []
        for j in selected:
            state, player, cls, cands = frames[j]
            for arm in ("off", "on"):
                os.environ["AZAI_FLAT_PROB_MODE"] = "const"
                os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX"] = "1" if arm == "on" else "0"
                set_random_game_seed(args.seed)
                profiler = cProfile.Profile()
                profiler.enable()
                _op, detail = select(state, player, cls, game_seed=args.seed,
                                     candidates=cands, return_detail=True)
                profiler.disable()
                stats = pstats.Stats(profiler)
                calls = []
                needles = ("clone", "advance_round", "apply_operation_list",
                           "_flatroll_opp_action", "_leaf_values_with", "default_sim",
                           "encode_observation", "forward", "_call_impl", "values",
                           "pheromone_flat", "tower_snapshot", "ant_snapshot")
                for (filename, lineno, name), (primitive, total, own, cum, _) in stats.stats.items():
                    if any(word in name for word in needles):
                        calls.append({"name": name, "file": Path(filename).name,
                                      "calls": total, "self_s": own, "cum_s": cum})
                calls.sort(key=lambda item: -item["cum_s"])
                profiles.append({"frame": j, "round": int(state.round_index),
                                 "cls": cls, "candidates": len(cands), "arm": arm,
                                 "detail": detail, "calls": calls})
                print(f"[profile] frame={j} cls={cls} m={len(cands)} arm={arm} "
                      f"wall={detail['wall_s']:.3f}s "
                      f"advances={detail['sim_rounds']} hits={detail['prefix_hits']} "
                      f"nodes={detail['prefix_nodes']}", flush=True)
                for call in calls[:18]:
                    print(f"[profile]   {call['name']} ({call['file']}) "
                          f"calls={call['calls']} self={call['self_s']:.3f}s "
                          f"cum={call['cum_s']:.3f}s", flush=True)
        dest = Path(args.json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[profile] wrote {dest}", flush=True)
        return

    rows = []
    for j, (state, player, cls, cands) in enumerate(frames):
        for prob_mode in prob_modes:
            for rep in range(args.repeats):
                arms = {}
                order = ("off", "on") if (j + rep) % 2 == 0 else ("on", "off")
                for arm in order:
                    os.environ["AZAI_FLAT_PROB_MODE"] = prob_mode
                    os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX"] = "1" if arm == "on" else "0"
                    set_random_game_seed(args.seed)
                    op, detail = select(state, player, cls, game_seed=args.seed,
                                        candidates=cands, return_detail=True)
                    arms[arm] = {"op": list(_op_to_pos(op)), "detail": detail}
                off, on = arms["off"]["detail"], arms["on"]["detail"]
                err = float(np.max(np.abs(np.asarray(off["q"]) - np.asarray(on["q"]))))
                if (arms["off"]["op"] != arms["on"]["op"]
                        or off["random_visits"] != on["random_visits"] or err > 1e-7
                        or on["logical_rounds"] != off["sim_rounds"]):
                    raise AssertionError(f"prefix changed result: frame={j} mode={prob_mode} "
                                         f"repeat={rep} q_error={err}")
                row = {"frame": j, "repeat": rep, "round": int(state.round_index),
                       "player": player, "cls": cls, "candidates": len(cands),
                       "prob_mode": prob_mode, "const_prob": args.const_prob,
                       "order": list(order),
                       "q_max_error": err, "off": arms["off"], "on": arms["on"]}
                rows.append(row)
                print(f"[prefix] frame={j} r={row['round']} p{player} cls={cls} "
                      f"m={len(cands)} {prob_mode} rep={rep} "
                      f"wall={off['wall_s']:.3f}->{on['wall_s']:.3f}s "
                      f"advances={off['sim_rounds']}->{on['sim_rounds']} "
                      f"hits={on['prefix_hits']} nodes={on['prefix_nodes']} "
                      f"ops_p0p1={on['sparse_ops']} "
                      f"q_err={err:.2g}", flush=True)
    dest = Path(args.json)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for mode in prob_modes:
        subset = [r for r in rows if r["prob_mode"] == mode]
        before = sum(r["off"]["detail"]["wall_s"] for r in subset)
        after = sum(r["on"]["detail"]["wall_s"] for r in subset)
        advances_before = sum(r["off"]["detail"]["sim_rounds"] for r in subset)
        advances_after = sum(r["on"]["detail"]["sim_rounds"] for r in subset)
        print(f"[prefix] {mode} total_wall={before:.3f}->{after:.3f}s "
              f"speedup={before / after:.3f}x "
              f"advances={advances_before}->{advances_after} "
              f"sparse_ops={[int(x) for x in np.sum([r['on']['detail']['sparse_ops'] for r in subset], axis=0)]} "
              f"saved={(1 - advances_after / advances_before) * 100:.1f}%", flush=True)
        for cls, name in ((0, "build"), (16, "downgrade"), (17, "lightning")):
            group = [r for r in subset if r["cls"] == cls]
            if not group:
                continue
            off_s = sum(r["off"]["detail"]["wall_s"] for r in group)
            on_s = sum(r["on"]["detail"]["wall_s"] for r in group)
            off_r = sum(r["off"]["detail"]["sim_rounds"] for r in group)
            on_r = sum(r["on"]["detail"]["sim_rounds"] for r in group)
            cand = sorted({r["candidates"] for r in group})
            print(f"[prefix] {mode} {name} cls={cls} frames={len({r['frame'] for r in group})} "
                  f"candidates={cand} wall={off_s:.3f}->{on_s:.3f}s "
                  f"speedup={off_s / on_s:.3f}x advances={off_r}->{on_r} "
                  f"saved={(1 - on_r / off_r) * 100:.1f}%", flush=True)
    print(f"[prefix] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
