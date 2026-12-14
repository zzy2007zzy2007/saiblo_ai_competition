"""Time identical H32 quiet s1hp leaves with HP or batched E3 critic evaluation."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code/cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent.critic_leaf import hp_diff, load_critic_leaf  # noqa: E402
from my_ai.az_intent.light_s1hp import (  # noqa: E402
    enemy_count_grid, make_build_op, make_lightning_op,
)
from my_ai.az_intent.ppo_v3_collect import collect_game_policy, default_feat  # noqa: E402
from my_ai.az_intent.ppo_v3_pos import _position_mask, step_decision  # noqa: E402
from my_ai.az_intent.ppo_v3_train import load_ckpt  # noqa: E402


def candidates(state, player, cls):
    mask = np.asarray(_position_mask(state, player)[cls], dtype=bool)
    xs, ys = np.nonzero(mask)
    if cls == 17:
        vals = enemy_count_grid(state, player)[xs, ys]
        order = np.lexsort((ys, xs, -vals))[:24]
        make_op = make_lightning_op
    else:
        order = range(len(xs))
        make_op = make_build_op
    return [make_op(int(xs[i]), int(ys[i])) for i in order]


def leaves_for(state, player, ops, horizon):
    t0 = time.perf_counter()
    hold = state.clone()
    for _ in range(horizon):
        if hold.terminal:
            break
        hold.advance_round()
    leaves = [hold]
    for op in ops:
        base = state.clone()
        if not base.can_apply_operation(player, op, []):
            continue
        base.apply_operation_list(player, [op])
        leaf = base.clone()  # same second clone as rollout_hp_us(base, ...)
        for _ in range(horizon):
            if leaf.terminal:
                break
            leaf.advance_round()
        leaves.append(leaf)
    return leaves, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7000003)
    ap.add_argument("--max-rounds", type=int, default=384)
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    pol, _ = load_ckpt(ROOT / "checkpoints/ppo_e3_s1hp_mlp_iter0150.pt", device="cpu")
    frames, windows = [], set()

    def decider(state, player, cls, av, macro, _board, _gen):
        if cls in (0, 17):
            window = min(args.per_class - 1,
                         int(state.round_index) * args.per_class // args.max_rounds)
            if (cls, window) not in windows:
                ops = candidates(state, player, cls)
                if len(ops) > 1:
                    frames.append((state.clone(), int(player), int(cls), ops))
                    windows.add((cls, window))
        op, snap = step_decision(state, player, cls, av=av, macro=macro)
        return op, snap, {}

    collect_game_policy(pol, args.seed, max_rounds=args.max_rounds,
                        aux=None, position_decider=decider)
    print("[s1hp-leaf] frames", [(s.round_index, p, c, len(o)) for s, p, c, o in frames],
          flush=True)
    if not any(c == 0 for _, _, c, _ in frames) or not any(c == 17 for _, _, c, _ in frames):
        raise RuntimeError("need build and lightning frames")
    critic = load_critic_leaf(
        ckpt="checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        feature_extractor=default_feat(), batch_size=64)
    warm, _ = leaves_for(*frames[0][:2], frames[0][3], args.horizon)
    critic.values(warm, frames[0][1], root_round=frames[0][0].round_index,
                  hp_now=hp_diff(frames[0][0], frames[0][1]))

    rows = []
    for j, (state, player, cls, ops) in enumerate(frames):
        for rep in range(args.repeats):
            for arm in (("hp", "critic") if (j + rep) % 2 == 0 else ("critic", "hp")):
                leaves, sim_s = leaves_for(state, player, ops, args.horizon)
                t0 = time.perf_counter()
                if arm == "hp":
                    vals = np.asarray([float(st.bases[player].hp) for st in leaves])
                else:
                    vals = critic.values(leaves, player, root_round=state.round_index,
                                         hp_now=hp_diff(state, player))
                eval_s = time.perf_counter() - t0
                row = dict(frame=j, repeat=rep, cls=cls, round=state.round_index,
                           candidates=len(ops), leaves=len(leaves), arm=arm,
                           sim_s=sim_s, eval_s=eval_s, total_s=sim_s + eval_s,
                           score_range=float(np.max(vals[1:] - vals[0])
                                             - np.min(vals[1:] - vals[0])))
                rows.append(row)
                print("[s1hp-leaf]", row, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(ckpt=critic.ckpt, gamma=critic.gamma,
                                   horizon=args.horizon, rows=rows), indent=2),
                   encoding="utf-8")
    for cls in (0, 17):
        subset = [r for r in rows if r["cls"] == cls]
        hp = [r["total_s"] for r in subset if r["arm"] == "hp"]
        cr = [r["total_s"] for r in subset if r["arm"] == "critic"]
        print(f"[s1hp-leaf] cls={cls} n={len(hp)} mean_ms hp={statistics.mean(hp)*1000:.1f} "
              f"critic={statistics.mean(cr)*1000:.1f} ratio={statistics.mean(cr)/statistics.mean(hp):.3f}x",
              flush=True)


if __name__ == "__main__":
    main()
