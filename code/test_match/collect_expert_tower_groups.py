"""Collect exact, prefix-conditioned tower actions from verified expert games."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

os.environ["AZAI_FEAT_FIREABLE"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

import c032_lightning_timing as sources  # noqa: E402
from collect_expert_single_actions import _decision_context, _split_by_seed, sha256_file  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from SDK.utils.constants import HIGHLAND_CELLS  # noqa: E402
from SDK.utils.features import FeatureExtractor  # noqa: E402

ROOT = sources.ROOT
MAX_STEPS = 3
BUILD, DOWNGRADE, QUICK = 11, 13, 12
QUICK_TYPE = 2
CHANNELS = {BUILD: 0, DOWNGRADE: 1, QUICK: 2}


def prefix_candidates(state, player, prefix):
    """Yield (channel, x, y, operation) checked against the original round."""
    cold = state._g.can_apply_cold
    for x, y in HIGHLAND_CELLS[player]:
        op = [BUILD, int(x), int(y)]
        if cold(player, op, prefix):
            yield CHANNELS[BUILD], int(x), int(y), op
    for tower in state.towers_of(player):
        tower_id, x, y = int(tower.tower_id), int(tower.x), int(tower.y)
        for kind, arg in ((DOWNGRADE, -1), (QUICK, QUICK_TYPE)):
            op = [kind, tower_id, arg]
            if cold(player, op, prefix):
                yield CHANNELS[kind], x, y, op


def tower_group(ops):
    return 0 < len(ops) <= MAX_STEPS and all(
        kind in (BUILD, DOWNGRADE) or (kind == QUICK and arg == QUICK_TYPE)
        for kind, _, arg in ops
    )


def masks_for_prefix(state, player, prefix):
    mask = np.zeros((len(CHANNELS), 19, 19), dtype=np.uint8)
    positions = {}
    for channel, x, y, op in prefix_candidates(state, player, prefix):
        mask[channel, x, y] = 1
        positions[tuple(op)] = (x, y)
    return mask, positions


def collect_game(game, feat, output, split):
    player = 1 - game["player"]
    context = _decision_context(player)
    state = GameStateFacade.initial(seed=game["seed"], cold_handle_rule_illegal=False)
    rounds = game["rounds"]
    if len(game["actions"]) != 2 * rounds:
        raise RuntimeError(f"Incomplete trace: {game['path']}")
    board = np.empty((rounds, 28, 19, 19), dtype=np.float16)
    stats = np.empty((rounds, 42), dtype=np.float16)
    masks = np.zeros((rounds, MAX_STEPS, len(CHANNELS), 19, 19), dtype=np.uint8)
    channels = np.full((rounds, MAX_STEPS), -1, dtype=np.int8)
    xy = np.full((rounds, MAX_STEPS, 2), -1, dtype=np.int8)
    op_offsets = [0]
    raw_ops = []
    counts = Counter()
    zeros = np.zeros(96, dtype=np.int8)

    for rnd in range(rounds):
        if state.terminal or state.round_index != rnd:
            raise RuntimeError(f"Round mismatch in {game['path']} at {rnd}")
        for side in (0, 1):
            ops = game["actions"][rnd, side]
            if side == player:
                obs = feat.encode_observation(state, player, zeros, context=context)
                board[rnd], stats[rnd] = obs["board"], obs["stats"]
                raw_ops.extend(ops)
                op_offsets.append(len(raw_ops))
                supported = tower_group(ops)
                root = masks_for_prefix(state, player, [])
                masks[rnd, 0] = root[0]
                if supported:
                    counts["groups" if len(ops) > 1 else "supported_singles"] += 1
                    pending = []
                    dry_ok = True
                    for step, op in enumerate(ops):
                        mask, positions = root if step == 0 else masks_for_prefix(state, player, pending)
                        key = tuple(op)
                        if key not in positions:
                            raise RuntimeError(f"Label missing from native mask {game['path']} r{rnd}: {pending} + {op}")
                        masks[rnd, step] = mask
                        channels[rnd, step] = CHANNELS[op[0]]
                        xy[rnd, step] = positions[key]
                        dry_ok &= bool(state._g.can_apply_dry(player, op, pending))
                        pending.append(op)
                    counts["dry_cold_mismatch_rows"] += not dry_ok
                elif not ops:
                    counts["hold"] += 1
                else:
                    counts["other"] += 1
            if ops:
                # The native whole-list call preserves used-tower checks across all steps.
                _, accepted = state._g.apply_operation_list(side, ops)
                state._cache.clear()
                if int(accepted) != len(ops):
                    raise RuntimeError(f"Replay rejected operation in {game['path']} r{rnd} p{side}: {ops}")
        state.advance_round()

    hp = [int(state._g.base_hp(side)) for side in (0, 1)]
    winner = int(state._g.winner())
    if not state.terminal or game["base_hp"] != hp or game["winner_side"] != f"p{winner}":
        raise RuntimeError(f"Terminal replay mismatch {game['path']}: {hp} p{winner}")
    if not np.isfinite(board).all() or not np.isfinite(stats).all() or sum(counts[k] for k in (
        "groups", "supported_singles", "hold", "other"
    )) != rounds:
        raise RuntimeError(f"Invalid dataset arrays {game['path']}")
    shard = output / f"{game['source_group']}__{game['token']}.npz"
    np.savez_compressed(shard, board=board, stats=stats, legal_mask=masks, channels=channels, xy=xy,
                        raw_ops=np.asarray(raw_ops, dtype=np.int16).reshape(-1, 3),
                        op_offsets=np.asarray(op_offsets, dtype=np.int32))
    return {"shard": shard.name, "sha256": sha256_file(shard), "source": game["source_path"],
            "source_sha256": sha256_file(game["path"]), "opponent": game["opponent"],
            "seed": game["seed"], "split": split, "player": player, "rounds": rounds,
            "terminal_hp": hp, "winner": winner, "counts": dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--one-game", action="store_true", help="Smoke on champion seed 15 P1")
    args = parser.parse_args()
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    games = sources._games()
    if len(games) != 64:
        raise RuntimeError(f"Expected 64 source games, got {len(games)}")
    split = _split_by_seed(sorted({game["seed"] for game in games}))
    if args.one_game:
        games = [game for game in games if game["opponent"] == "champion" and game["token"] == "15"]
    feat = FeatureExtractor(max_actions=96)
    shards = []
    counts = Counter()
    for game in games:
        row = collect_game(game, feat, output, split[game["seed"]])
        shards.append(row)
        counts.update(row["counts"])
        print(f"[{len(shards)}/{len(games)}] {row['shard']} {row['counts']}", flush=True)
    if args.one_game:
        assert len(shards) == 1 and counts["dry_cold_mismatch_rows"] >= 1
    elif len(shards) != 64 or counts["groups"] != 3699 or counts["dry_cold_mismatch_rows"] != 34:
        raise RuntimeError(f"Frozen inventory mismatch: {counts}")
    engine = Path(importlib.util.find_spec("native_game").origin)
    manifest = {"schema_version": 1, "channels": CHANNELS, "max_steps": MAX_STEPS,
                "sample_index": "Absolute round at expert POV, before its operations",
                "legal_mask": "[round, teacher prefix length, channel, x, y]",
                "engine_sha256": sha256_file(engine), "collector_sha256": sha256_file(Path(__file__)),
                "seed_to_split": split, "games": shards, "counts": dict(counts)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[summary] {counts}", flush=True)


if __name__ == "__main__":
    main()
