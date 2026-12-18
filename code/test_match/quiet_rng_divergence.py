"""Compare no-action and lightning RNG paths on the same physical rounds."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import my_ai.az_intent.distill_future_cache  # set up engine and replay paths
from my_ai.az_intent.quiet_future_obs import HORIZON
from my_ai.az_intent.replay_distill_roots import iter_roots

DATA = ROOT / "training_history/ppo_e3_adaptive_critic_k8_beta5_noq_12iter_20261130/distill"


def path_after(state, player, op=None):
    # Align with encode_quiet_future's offsets +1..+16. In the historical
    # teacher P1 also finished the current round before its 16-step simulation.
    # That extra offset +17 is outside the input window.
    cur = state.clone()
    if op is not None:
        cur.apply_operation_list(player, [op])
    rng = cur._g.rng_state_now
    result = []
    for _ in range(HORIZON):
        if cur.terminal:
            break
        cur.advance_round()
        result.append(int(rng()))  # include the first terminal observation
    if not result:
        raise ValueError("no common future frame at a lightning decision")
    return result


def compare(reference, actual):
    depth = min(len(reference), len(actual))
    first = next((t for t, (a, b) in enumerate(zip(reference, actual), 1) if a != b), 0)
    last = reference[depth - 1] != actual[depth - 1]
    return first, depth, last, len(actual)


def counts(rows):
    first, depth, last, action_depth = rows.T
    full = depth == HORIZON
    return {
        "n": len(rows),
        "first_depth_hist": np.bincount(first, minlength=HORIZON + 1).tolist(),
        "ever_different": int((first > 0).sum()),
        "last_different": int(last.sum()),
        "early": int((~full).sum()),
        "action_early": int((action_depth < HORIZON).sum()),
        "full16_ever_different": int(((first > 0) & full).sum()),
        "full16_last_different": int((last & full).sum()),
    }


def run_game(path):
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_pos import _random_candidate_ops

    with np.load(path, allow_pickle=False) as data:
        cls, offsets, ops = data["cls"], data["offsets"], data["candidate_ops"]
        quiet = data["quiet"].astype(np.float32)
    decisions = []
    for idx, state, player in iter_roots(path):
        if cls[idx] != 17:
            continue
        # iter_roots already validates ordered legal ops, board, stats and round.
        candidates = [op for op in _random_candidate_ops(state, player, 17)
                      if state.can_apply_operation(player, op)]
        lo, hi = offsets[idx:idx + 2]
        scores = quiet[lo:hi]
        if len(candidates) != hi - lo or not np.isfinite(scores).all():
            raise ValueError(f"invalid candidate list at {path.name} row {idx}")
        cells = ops[lo:hi, 1:3].astype(np.int32) @ np.array([19, 1])
        winners = np.flatnonzero(scores == scores.max())
        pick = winners[np.argmin(cells[winners])]
        reference = path_after(state, player)
        rows = np.asarray([compare(reference, path_after(state, player, op))
                           for op in candidates], dtype=np.int32)
        first, depth, last, action_depth = rows[pick]
        decisions.append({
            "file": path.name, "source_row": int(idx), "player": int(player),
            "round": int(state.round_index), "quiet_top1_cell": int(cells[pick]),
            "quiet_top1_ties": len(winners), "first_depth": int(first) or None,
            "reference_depth": len(reference), "action_depth": int(action_depth),
            "common_depth": int(depth), "last_different": bool(last),
            "all": counts(rows), "all_winners": counts(rows[winners]),
        })
    if len(decisions) != int(np.count_nonzero(cls == 17)):
        raise ValueError(f"incomplete lightning replay for {path.name}")
    return decisions


def summarize(decisions):
    if not decisions:
        return {}
    result = {"decisions": len(decisions),
              "tied_decisions": sum(d["quiet_top1_ties"] > 1 for d in decisions),
              "reference_early": sum(d["reference_depth"] < HORIZON for d in decisions)}
    for name in ("all", "all_winners", "quiet_top1"):
        if name == "quiet_top1":
            entry = counts(np.asarray([(d["first_depth"] or 0, d["common_depth"],
                                        d["last_different"], d["action_depth"])
                                       for d in decisions], dtype=np.int32))
        else:
            entry = {k: np.sum([d[name][k] for d in decisions], axis=0).tolist()
                     for k in decisions[0][name]}
        full = entry["n"] - entry["early"]
        for metric in ("ever_different", "last_different"):
            n = entry[metric]
            n_full = entry["full16_" + metric]
            entry[metric + "_pct"] = 100 * n / entry["n"]
            entry["full16_" + metric + "_pct"] = 100 * n_full / full if full else None
            entry["early_" + metric] = n - n_full
        result[name] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-games", type=int, default=192)
    args = parser.parse_args()
    if not (1 <= args.workers <= 16 and 1 <= args.max_games <= 192):
        parser.error("expected 1..16 workers and 1..192 games")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    torch.set_num_threads(1)
    files = []
    for it in (9, 10, 11):
        group = sorted(args.data_dir.glob(f"iter{it:04d}_game*_seed*.npz"))
        if len(group) != 64:
            raise ValueError(f"expected 64 games for iteration {it}")
        files.extend(group)
    files = files[:args.max_games]
    decisions = []
    with mp.get_context("spawn").Pool(min(args.workers, len(files))) as pool:
        for j, group in enumerate(pool.imap(run_game, files), 1):
            decisions.extend(group)
            print(f"games={j}/{len(files)} lightning={len(decisions)}", flush=True)
    report = {
        "games": len(files), "horizon": HORIZON,
        "notes": [
            "Offsets 1..16 from the root, including first terminal frame; omit P1 teacher offset 17.",
            "First depth histogram index 0 means no difference on shared valid frames.",
            "Last means last jointly valid frame. Early means fewer than 16 shared frames.",
            "Top1 breaks exact quiet ties by lowest x*19+y. All winners counts every tied cell.",
        ],
        "summary": summarize(decisions),
        "by_player": {str(p): summarize([d for d in decisions if d["player"] == p])
                      for p in (0, 1)},
        "decisions": decisions,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, allow_nan=False)
    print(json.dumps(report["summary"], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
