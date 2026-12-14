"""Compare PPO actor checkpoints on a fixed C055 vs champion replay panel."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  CUDA_VISIBLE_DEVICES="", AZAI_TORCH_THREADS="1", AZAI_FEAT_FAST_BOARD="1")

import numpy as np
import torch

import replay_adaptive_decisions as replay
from audit_c055_rebuild_margin import _source_games
from c002_branch_common import state_fingerprint
from ppo_v3_ai import load_policy_from_ckpt
from my_ai.az_intent.ppo_cls_prior import actor_observation
from my_ai.az_intent.ppo_v3 import masked_log_softmax
from my_ai.az_intent.ppo_v3_collect import default_feat
from my_ai.az_intent.ppo_v3_pos import available_classes

NAMES = {23: "hold", 0: "build", 16: "downgrade", 17: "lightning"}
PHASES = ("early", "middle", "late")
# FeatureExtractor.summarize (22), followed by encode_stats extras (20).
STATS_GROUPS = {
    "economy": [2, 3, 22, 23],
    "hp": [1, 24, 25],
    "front": [4, 5, 6, 7, 8, 19],
    "kill_age": [13, 14],
    "tower_base": [9, 10, 11, 12, 15, 16, 17, 18, 20, 21],
    "cooldown_usage": list(range(26, 36)),
    "time_seat": [0, *range(36, 42)],
}


def frozen_roots():
    """Sample before looking at model outputs. Audit P0 snapshots before either action."""
    for (seed, seat), game in sorted(_source_games().items()):
        n = game["rounds"]
        selected = {((2*i+1)*n)//96: PHASES[i//16] for i in range(48)}
        if len(selected) != 48 or len(game["actions"]) != 2*n:
            raise ValueError(f"bad round coverage in {game['game']}")
        lines = set(game["path"].read_text(encoding="utf-8").splitlines())
        last = None
        for rnd, side, state in replay.replay_decisions(game["path"], seed, set(selected) | {n-1}):
            if state.terminal:
                raise ValueError(f"early terminal in {game['game']} at {rnd}")
            if side == 0 and rnd:
                towers = [(t.tower_id, t.player, t.x, t.y, int(t.tower_type), t.hp) for t in state.towers]
                ants = [(a.ant_id, a.player, a.x, a.y, a.hp, a.level, int(a.kind)) for a in state.ants][:40]
                prefix = f"  [round {rnd}] "
                if (f"{prefix}towers={towers} coins={list(map(int, state.coins))}" not in lines or
                        (ants and f"{prefix}ants={ants}" not in lines)):
                    raise ValueError(f"state mismatch in {game['game']} at {rnd}")
            if side == seat and rnd in selected:
                yield seed, seat, rnd, selected[rnd], state
            if rnd == n-1 and side == 1:
                last = state
        # replay_decisions yields a clone just before P1, including P0's action.
        ops = [replay.Operation(replay.OperationType(k), a, b) for k, a, b in game["actions"][n-1, 1]]
        last.apply_operation_list(1, ops)
        last.advance_round()
        if (not last.terminal or last.round_index != n or f"p{last.winner}" != game["winner_side"] or
                [last._g.base_hp(p) for p in (0, 1)] != game["base_hp"]):
            raise ValueError(f"terminal mismatch in {game['game']}")


def evaluate(full, small, feat, state, seat, *, ablate=False, stats_groups=False):
    before = state_fingerprint(state)
    macro = full.macro_classes
    legal = available_classes(state, seat, macro=macro)
    ids = [int(c) for _, c in legal]
    mask = torch.zeros(len(macro), dtype=torch.bool)
    mask[[i for i, _ in legal]] = True
    obs = feat.encode_observation(state, seat, np.zeros(96))
    board, stats = (np.asarray(obs[k], dtype=np.float32) for k in ("board", "stats"))

    def score(model, inputs):
        logits = model(inputs).reshape(-1).double()
        logp = masked_log_softmax(logits, mask)[mask]
        if not torch.isfinite(logp).all():
            raise ValueError("non-finite legal log probabilities")
        return logp

    current = actor_observation(small, state, seat, feat, board, stats)
    future = actor_observation(full, state, seat, feat, board, stats)
    scores = {"small": score(small, current), "full16": score(full, future)}
    # OOD sensitivity probe only. Preserve padding and early-terminal information.
    valid = future["future_valid"][0]
    if ablate:
        def base_only(inputs):
            return full.head_logits(full.features(inputs["board"], inputs["stats"]))
        scores["no_branch"] = score(base_only, future)
    replacements = {}
    for key in ("board", "stats"):
        field = "future_" + key
        repeated = future[field].clone()
        repeated[0, valid] = future[key][0].to(repeated.dtype)
        if ablate:
            scores["repeat_" + key] = score(full, {**future, field: repeated})
        replacements[field] = repeated
    scores["repeat"] = score(full, {**future, **replacements})
    ranges = {}
    if stats_groups:
        for name, indices in STATS_GROUPS.items():
            tmp = future["future_stats"].clone()
            values = tmp[0, valid][:, indices].float()
            ranges[name] = [float(values.min()), float(values.max())]
            tmp[..., indices] = replacements["future_stats"][..., indices]
            scores["repeat_" + name] = score(full, {**future, "future_stats": tmp})
    if before != state_fingerprint(state):
        raise ValueError("evaluation modified root state or RNG")
    return {"root": before[0], "legal": ids, "frames": int(valid.sum()),
            **({"ranges": ranges} if stats_groups else {}),
            "top": {k: ids[int(x.argmax())] for k, x in scores.items()},
            "logp": {k: x.tolist() for k, x in scores.items()}}


def comparison(rows, source):
    """Class flow is from source to full16. KL uses natural logs and only legal entries."""
    flows = Counter()
    kl = []
    tv = []
    for row in rows:
        a, b = (np.asarray(row["logp"][k]) for k in (source, "full16"))
        kl.append([np.exp(a) @ (a-b), np.exp(b) @ (b-a)])
        tv.append(0.5 * np.abs(np.exp(a) - np.exp(b)).sum())
        flows[row["top"][source], row["top"]["full16"]] += 1
    changed = sum(n for (a, b), n in flows.items() if a != b)
    direction = {}
    for cls, name in NAMES.items():
        direction[name] = {"out": sum(n for (a, b), n in flows.items() if a == cls != b),
                           "in": sum(n for (a, b), n in flows.items() if a != cls == b),
                           "same": flows[cls, cls]}
    forward, reverse = np.mean(kl, axis=0)
    return {"n": len(rows), "changed": changed, "disagreement": changed/len(rows),
            "kl_source_full16": forward, "kl_full16_source": reverse, "mean_tv": float(np.mean(tv)),
            "direction": direction, "transitions": {f"{i}->{j}": n for (i, j), n in sorted(flows.items())}}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("full16", "small", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ablate", action="store_true", help="probe future board, stats and full residual separately")
    parser.add_argument("--stats-groups", action="store_true", help="repeat one group of future stats at a time")
    args = parser.parse_args()
    if args.stats_groups and sorted(sum(STATS_GROUPS.values(), [])) != list(range(42)):
        raise ValueError("expected a partition of 42 stats")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    full, small = (load_policy_from_ckpt(str(path))[0] for path in (args.full16, args.small))
    if not full.quiet_future or small.quiet_future or tuple(full.macro_classes) != tuple(small.macro_classes):
        raise ValueError("need a full16 actor and a current-frame control with identical macro classes")
    feat = default_feat()
    rows = [{"seed": seed, "seat": seat, "round": rnd, "phase": phase,
             **evaluate(full, small, feat, state, seat, ablate=args.ablate, stats_groups=args.stats_groups)}
            for seed, seat, rnd, phase, state in frozen_roots()]
    if len(rows) != 768 or len({(r["root"], r["seat"]) for r in rows}) != 768:
        raise ValueError("incomplete or duplicate decision panel")
    groups = {"all": rows, **{f"p{s}": [r for r in rows if r["seat"] == s] for s in (0, 1)},
              **{p: [r for r in rows if r["phase"] == p] for p in PHASES}}
    summary = {source: {k: comparison(group, source) for k, group in groups.items()}
               for source in rows[0]["logp"] if source != "full16"}
    models = {k: {"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
              for k, p in (("full16", args.full16), ("small", args.small))}
    report = {"models": models, "summary": summary, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v["all"] for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
