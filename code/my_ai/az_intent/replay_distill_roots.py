"""Replay sidecar games and expose the recorded search roots for Q distillation.

The original position search is never run here.  Every multi-candidate search
decision reuses its recorded selected operation while the collector replays
the original torch class sampler and game transitions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator

import numpy as np


ROOT_CLASSES = frozenset((0, 17, 18, 19, 20))


def iter_roots(path: Path) -> Iterator[tuple[int, object, int]]:
    """Replay one NPZ game, yielding ``(source_row, cloned_state, player)``.

    The collector runs one whole game before yielding so its action-class RNG
    and state transitions remain exactly the same as collection.  Roots are
    buffered only for this one game.  Every recorded search decision is
    checked against its board, stats, round, player, class, and ordered legal
    candidate list; any difference raises immediately.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        version = int(z["format_version"])
        if version != 1:
            raise ValueError(f"unsupported distill sidecar version {version}: {path}")
        seed = int(z["seed"])
        game_id = int(z["game_id"])
        policy_iter = int(z["policy_iter"])
        if game_id // 10000 != policy_iter:
            raise ValueError(f"game_id/policy_iter mismatch in {path}: {game_id}/{policy_iter}")
        board = np.asarray(z["board"]).copy()
        stats = np.asarray(z["stats"]).copy()
        classes = np.asarray(z["cls"], dtype=np.int64).copy()
        players = np.asarray(z["player"], dtype=np.int64).copy()
        rounds = np.asarray(z["round"], dtype=np.int64).copy()
        selected = np.asarray(z["selected"], dtype=np.int64).copy()
        offsets = np.asarray(z["offsets"], dtype=np.int64).copy()
        candidate_ops = np.asarray(z["candidate_ops"], dtype=np.int64).copy()

    n = len(classes)
    if not (board.shape[0] == stats.shape[0] == len(players) == len(rounds)
            == len(selected) == n and len(offsets) == n + 1):
        raise ValueError(f"inconsistent sidecar row lengths in {path}")
    if offsets[0] != 0 or offsets[-1] != len(candidate_ops):
        raise ValueError(f"invalid candidate offsets in {path}")

    code_root = Path(__file__).resolve().parents[2]
    for import_root in (code_root.parent, code_root.parent / "Ant-Game", code_root):
        if str(import_root) not in sys.path:
            sys.path.insert(0, str(import_root))
    ckpt = path.parent.parent / f"iter{policy_iter:04d}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"policy checkpoint for sidecar iter {policy_iter} is missing: {ckpt}")

    import torch

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    torch.set_num_threads(1)
    # Collection used adaptive_flat in this run.  The replay callback below
    # intercepts all location classes before adaptive_flat can perform search.
    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "adaptive_flat"

    from my_ai.az_intent.ppo_v3_train import load_ckpt
    from my_ai.az_intent.ppo_v3_collect import collect_game_policy, default_feat
    from my_ai.az_intent.ppo_v3_pos import (
        _op_to_pos,
        _pos_legal_fallback,
        _random_candidate_ops,
        step_decision,
    )

    policy, _meta = load_ckpt(ckpt, device="cpu")
    policy.eval()
    feat = default_feat()
    cursor = 0
    roots: list[tuple[int, object, int]] = []

    def replay_decider(state, player, cls, av, macro, board_in, _gen):
        nonlocal cursor
        cls, player = int(cls), int(player)
        # 21/22 and HOLD do not carry a positional candidate list.
        if 0 <= cls <= 20:
            candidates = [op for op in _random_candidate_ops(state, player, cls)
                          if state.can_apply_operation(player, op)]
        else:
            candidates = []

        pos_fn = None
        if len(candidates) > 1:
            if cursor >= n:
                raise AssertionError(
                    f"replay produced an unrecorded multi-candidate decision: "
                    f"{path.name} row-end cls={cls} round={state.round_index} player={player}"
                )
            lo, hi = int(offsets[cursor]), int(offsets[cursor + 1])
            recorded_ops = candidate_ops[lo:hi]
            got_ops = np.asarray([_op_to_pos(op) for op in candidates], dtype=np.int64)
            if not np.array_equal(got_ops, recorded_ops):
                raise AssertionError(
                    f"candidate order/content mismatch: {path.name} row={cursor} "
                    f"round={state.round_index} player={player} cls={cls} "
                    f"got={got_ops.tolist()} expected={recorded_ops.tolist()}"
                )
            got_board = np.asarray(board_in, dtype=np.float16)
            if not np.array_equal(got_board, board[cursor]):
                delta = float(np.max(np.abs(got_board.astype(np.float32)
                                            - board[cursor].astype(np.float32))))
                raise AssertionError(f"board fp16 mismatch: {path.name} row={cursor} max_abs={delta}")
            obs_stats = np.asarray(
                feat.encode_observation(state, player, np.zeros(96))["stats"],
                dtype=np.float32,
            )
            if not np.array_equal(obs_stats, stats[cursor]):
                raise AssertionError(f"stats mismatch: {path.name} row={cursor}")
            if (int(state.round_index) != int(rounds[cursor])
                    or player != int(players[cursor]) or cls != int(classes[cursor])):
                raise AssertionError(
                    f"decision metadata mismatch: {path.name} row={cursor} "
                    f"got=(round={state.round_index}, player={player}, cls={cls}) "
                    f"expected=(round={rounds[cursor]}, player={players[cursor]}, cls={classes[cursor]})"
                )
            pick = int(selected[cursor])
            if not 0 <= pick < len(candidates):
                raise AssertionError(f"selected candidate index out of range: {path.name} row={cursor}")
            chosen = tuple(int(x) for x in recorded_ops[pick])
            if tuple(_op_to_pos(candidates[pick])) != chosen:
                raise AssertionError(f"selected action mismatch: {path.name} row={cursor}")
            if cls in ROOT_CLASSES:
                roots.append((cursor, state.clone(), player))
            cursor += 1
            pos_fn = lambda _st, _pl, _cls, chosen=chosen: chosen
        elif len(candidates) == 1:
            chosen = _op_to_pos(candidates[0])
            pos_fn = lambda _st, _pl, _cls, chosen=chosen: chosen
        elif 0 <= cls <= 20:
            chosen = _pos_legal_fallback(state, player, cls)
            pos_fn = lambda _st, _pl, _cls, chosen=chosen: chosen

        op, snap = step_decision(state, player, cls, av=av, macro=macro, pos_fn=pos_fn)
        return op, snap, {}

    collect_game_policy(
        policy,
        seed,
        game_id=game_id,
        max_rounds=512,
        board_dtype="fp32",
        position_decider=replay_decider,
    )
    if cursor != n:
        raise AssertionError(f"replay consumed {cursor}/{n} sidecar rows: {path}")
    yield from roots

