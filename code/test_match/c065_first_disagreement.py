"""Branch at each C065 vs C015 game's first C065-side class disagreement."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  CUDA_VISIBLE_DEVICES="", AZAI_FEAT_FAST_BOARD="1", AZAI_PPO_V3_POS_SOURCE="s1hp",
                  AZAI_PPO_V3_S1HP_H="32", AZAI_S1HP_TOPK="24", AZAI_S1HP_TIEBREAK="x")

import audit_quiet_future_mirror as audit
from c002_branch_common import state_fingerprint
from ppo_v3_ai import load_policy_from_ckpt
from my_ai.az_intent import ppo_v3_pos as pos
from my_ai.az_intent.ppo_cls_prior import actor_observation
from my_ai.az_intent.ppo_v3 import masked_log_softmax
from my_ai.az_intent.ppo_v3_collect import default_feat
import numpy as np
import torch

SOURCE = Path("training_history/c065_vs_c015_direct_s1hp_8751400_20261213")
ACTORS = {"A": "training_history/ppo_quiet_future_frozen_32g_mb512_main_20261213/iter0012.pt",
          "B": "training_history/ppo_v3_e3_long/iter0150.pt"}


def init():
    global full, base, feat
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    full, base = (load_policy_from_ckpt(path)[0] for path in ACTORS.values())
    if not full.quiet_future or base.quiet_future or tuple(full.macro_classes) != tuple(base.macro_classes):
        raise ValueError("actor specification mismatch")
    feat = default_feat()


def select(state, seat, model, *, repeat=False):
    av = pos.available_classes(state, seat, macro=model.macro_classes)
    mask = torch.zeros(model.n_macro, dtype=torch.bool)
    mask[[i for i, _ in av]] = True
    obs = feat.encode_observation(state, seat, np.zeros(96))
    inputs = actor_observation(model, state, seat, feat, np.asarray(obs["board"], dtype=np.float32),
                               np.asarray(obs["stats"], dtype=np.float32), batched=False)
    if repeat:
        for name in ("board", "stats"):
            frames = inputs["future_" + name]
            frames[inputs["future_valid"]] = inputs[name].to(frames.dtype)
    logp = masked_log_softmax(model(inputs), mask)
    if not torch.isfinite(logp[mask]).all():
        raise ValueError("non-finite legal probability")
    return int(model.macro_classes[int(logp.argmax())]), av


def decode(state, seat, cls, av):
    op, _ = pos.step_decision(state, seat, cls, av=av, macro=base.macro_classes)
    return [] if op is None else [op]


def hp(state, seat):
    return int(state._g.base_hp(seat)) - int(state._g.base_hp(1-seat))


def branch(root, seat, first, expected_reply=None):
    state = root.clone()
    steps, delta = 0, {}
    while not state.terminal:
        for pl in range(seat if steps == 0 else 0, 2):
            if not steps and pl == seat:
                ops = first
            else:
                ops = decode(state, pl, *select(state, pl, base))
                if not steps and expected_reply is not None and ops != expected_reply:
                    raise ValueError("C015 did not reproduce the recorded P1 reply")
            state.apply_operation_list(pl, ops)
        state.advance_round()
        steps += 1
        if steps in (16, 32):
            delta[f"h{steps}"] = hp(state, seat)
    if state.winner not in (0, 1) or state.round_index != root.round_index + steps:
        raise ValueError("invalid terminal state")
    final = hp(state, seat)
    return {"win": int(state.winner == seat), "steps": steps, "final": final,
            "h16": delta.get("h16", final), "h32": delta.get("h32", final)}


@torch.inference_mode()
def evaluate(seed, seat):
    path = SOURCE / f"seed{seed}_p{seat}.log"
    original = audit.audit_game(path, seed, seat, ACTORS)
    actions = [audit.parse_action(*m.group(3, 4)) for m in audit.ACTION.finditer(path.read_text(encoding="utf-8"))]
    row = {"seed": seed, "seat": seat, "original_win": original["win"], "round": None}
    state = audit.GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    for rnd in range(original["rounds"]):
        for pl in (0, 1):
            recorded = actions[2*rnd + pl]
            if pl == seat:
                b, bv = select(state, seat, base)
                logged = pos._op_class(recorded[0]) if recorded else pos.HOLD_CLS
                if logged != b:
                    before = state_fingerprint(state)
                    a, av = select(state, seat, full)
                    if a != logged or decode(state, seat, a, av) != recorded:
                        raise ValueError(f"C065 replay mismatch at {seed=} {seat=} {rnd=}")
                    repeat, _ = select(state, seat, full, repeat=True)
                    alt = decode(state, seat, b, bv)
                    test = branch(state, seat, recorded, actions[2*rnd+1] if seat == 0 else None)
                    control = branch(state, seat, alt)
                    if before != state_fingerprint(state):
                        raise ValueError("root state or RNG changed")
                    return {**row, "round": rnd, "root": before[0], "rng": before[1], "hp": hp(state, seat),
                            "c065": a, "c015": b, "repeat": repeat,
                            "direction": f"{pos.CLASS_SHORT[b]}->{pos.CLASS_SHORT[a]}",
                            "op_a": [op.to_protocol_tokens() for op in recorded],
                            "op_b": [op.to_protocol_tokens() for op in alt], "test": test, "control": control}
            state.apply_operation_list(pl, recorded)
        state.advance_round()
    return row


def summary(rows):
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "round_median": median(r["round"] for r in rows),
            "repeat_matches_c015": sum(r["repeat"] == r["c015"] for r in rows),
            "repeat_matches_c065": sum(r["repeat"] == r["c065"] for r in rows),
            "paired_win_test_control": dict(Counter(f"{r['test']['win']}{r['control']['win']}" for r in rows)),
            "wins": {arm: sum(r[arm]["win"] for r in rows) for arm in ("test", "control")},
            "hp": {h: {"test": mean(r["test"][h] for r in rows),
                       "control": mean(r["control"][h] for r in rows),
                       "delta": mean(r["test"][h]-r["control"][h] for r in rows)}
                   for h in ("h16", "h32", "final")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--seeds", type=int, choices=range(1, 33), default=32, help="number of paired seeds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    print(f"pid={os.getpid()} jobs={args.jobs} games={2*args.seeds} output={args.out}", flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=init) as pool, (args.out / "rows.jsonl").open("x") as stream:
        tasks = [pool.submit(evaluate, seed, seat) for seed in range(8751400, 8751400+args.seeds) for seat in (0, 1)]
        for future in as_completed(tasks):
            row = future.result()
            rows.append(row)
            print(json.dumps(row), file=stream, flush=True)
            print(len(rows), row["seed"], row["seat"], row["round"], row.get("direction"), flush=True)
    roots = [r for r in rows if r["round"] is not None]
    report = {"games": len(rows), "no_disagreement": len(rows)-len(roots), "all": summary(roots),
              "seat": {p: summary([r for r in roots if r["seat"] == p]) for p in (0, 1)},
              "direction": {d: summary([r for r in roots if r["direction"] == d])
                            for d in sorted({r["direction"] for r in roots})},
              "repeat_restores_c015": summary([r for r in roots if r["repeat"] == r["c015"]])}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
