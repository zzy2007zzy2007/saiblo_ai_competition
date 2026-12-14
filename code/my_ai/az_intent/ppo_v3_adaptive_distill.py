"""Optional per-game sidecars for adaptive-flat PPO position distillation.

The sidecar records the search that already happened during collection.  It
never evaluates extra leaves or changes the PPO buffer/reward columns.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def position_decider(state: Any, player: int, cls: int, av: Any, macro: Any,
                     _board: Any, _gen: Any) -> tuple[Any, dict, dict]:
    """Use the production decoder while capturing its chosen class's search."""
    from my_ai.az_intent.adaptive_flat_pos import select
    from my_ai.az_intent.ppo_v3_pos import (
        _op_to_pos, _pos_legal_fallback, _random_candidate_ops,
        random_game_seed, step_decision,
    )

    trace: dict[str, Any] | None = None

    def choose(st: Any, pl: int, c: int) -> tuple[int, int, int] | None:
        nonlocal trace
        candidates = [op for op in _random_candidate_ops(st, pl, c)
                      if st.can_apply_operation(pl, op)]
        if not candidates:
            return _pos_legal_fallback(st, pl, c)
        if len(candidates) == 1:
            return _op_to_pos(candidates[0])
        chosen, detail = select(st, pl, c, game_seed=random_game_seed(),
                                candidates=candidates, return_detail=True)
        picked = int(detail["selected"])
        if candidates[picked] is not chosen:
            raise AssertionError("adaptive trace selected index disagrees with op")
        trace = {
            "candidates": [_op_to_pos(op) for op in candidates],
            "q": detail["q"],
            "quiet": detail["quiet"],
            "initial_source": detail.get("initial_source", "quiet_leaf"),
            "random_visits": detail["random_visits"],
            "selected": picked,
            "random_budget": int(detail["random"]),
        }
        return _op_to_pos(chosen)

    op, snap = step_decision(state, player, cls, av=av, macro=macro, pos_fn=choose)
    if trace is not None:
        got = _op_to_pos(op)
        if tuple(trace["candidates"][trace["selected"]]) != got:
            raise AssertionError("adaptive trace decoded operation mismatch")
    return op, snap, ({} if trace is None else {"adaptive_distill": trace})


def save_game(rows: list[dict], *, seed: int, game_id: int,
              out_dir: str | os.PathLike[str]) -> tuple[int, int]:
    """Atomically save only positional decisions and remove trace from rows."""
    chosen_rows = []
    traces = []
    for row in rows:
        tr = row.pop("adaptive_distill", None)
        if tr is not None:
            chosen_rows.append(row)
            traces.append(tr)
    if not traces:
        return 0, 0

    offsets = [0]
    candidates, q_values, quiet_values, visits = [], [], [], []
    selected = []
    budgets = []
    initial_sources = []
    for row, tr in zip(chosen_rows, traces):
        ops = np.asarray(tr["candidates"], dtype=np.int32).reshape(-1, 3)
        m = len(ops)
        q = np.asarray(tr["q"], dtype=np.float32)
        quiet = np.asarray(tr["quiet"], dtype=np.float32)
        n = np.asarray(tr["random_visits"], dtype=np.uint16)
        pick = int(tr["selected"])
        if not (m > 1 and q.shape == quiet.shape == n.shape == (m,)
                and 0 <= pick < m and np.isfinite(q).all()
                and np.isfinite(quiet).all()):
            raise AssertionError("invalid adaptive distillation trace arrays")
        if int(n.sum()) != int(tr["random_budget"]):
            raise AssertionError("adaptive trace visit sum differs from budget")
        if tuple(int(x) for x in ops[pick]) != tuple(int(x) for x in row["op"]):
            raise AssertionError("adaptive trace selected operation differs from PPO row")
        candidates.append(ops)
        q_values.append(q)
        quiet_values.append(quiet)
        visits.append(n)
        selected.append(pick)
        budgets.append(int(tr["random_budget"]))
        initial_sources.append(str(tr.get("initial_source", "quiet_leaf")))
        offsets.append(offsets[-1] + m)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    it = int(game_id) // 10000
    path = out / f"iter{it:04d}_game{int(game_id) % 10000:03d}_seed{int(seed)}.npz"
    tmp = path.with_suffix(".npz.tmp")
    if path.exists():
        raise FileExistsError(f"adaptive distillation sidecar exists: {path}")
    try:
        search_config = {
            "position_source": "adaptive_flat",
            "leaf_source": os.environ.get("AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE", "legacy"),
            "critic_ckpt": os.environ.get("AZAI_PPO_V3_ADAPTIVE_CRITIC_CKPT", ""),
            "beta": float(os.environ.get("AZAI_PPO_V3_ADAPTIVE_BETA", "0.5")),
            "eval_batch": int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH", "1")),
            "b_per_candidate": int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_B_PER_CAND", "16")),
            "b_cap": int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_B_CAP", "1024")),
            "sparse_rounds": os.environ.get("AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS", ""),
            "sparse_both": os.environ.get("AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH", "0"),
            "prefix_mode": os.environ.get("AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE", "full"),
            "prefix_max_nodes": os.environ.get("AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES", "4096"),
            "flat_prob_mode": os.environ.get("AZAI_FLAT_PROB_MODE", "decay"),
            "flat_act_prob": os.environ.get("AZAI_FLAT_ACT_PROB", ""),
            "initial_source_env": os.environ.get("AZAI_PPO_V3_ADAPTIVE_PRIOR_CKPT", ""),
            "q_semantics": "mean(initial_score, random_leaves) in HP units; initial_source identifies quiet_leaf or centered position prior; total_visits=1+random_visits",
        }
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                format_version=np.asarray(1, dtype=np.uint8),
                search_config_json=np.asarray(json.dumps(search_config, sort_keys=True)),
                seed=np.asarray(seed, dtype=np.int64),
                game_id=np.asarray(game_id, dtype=np.int32),
                policy_iter=np.asarray(it, dtype=np.int32),
                board=np.stack([np.asarray(r["board"], dtype=np.float16)
                                for r in chosen_rows]),
                stats=np.stack([np.asarray(r["stats"], dtype=np.float32)
                                for r in chosen_rows]),
                cls=np.asarray([r["cls"] for r in chosen_rows], dtype=np.uint8),
                player=np.asarray([r["player"] for r in chosen_rows], dtype=np.uint8),
                round=np.asarray([r["round"] for r in chosen_rows], dtype=np.uint16),
                selected=np.asarray(selected, dtype=np.uint16),
                random_budget=np.asarray(budgets, dtype=np.uint16),
                offsets=np.asarray(offsets, dtype=np.int32),
                candidate_ops=np.concatenate(candidates),
                q=np.concatenate(q_values),
                quiet=np.concatenate(quiet_values),
                initial_source=np.asarray(initial_sources, dtype="U16"),
                random_visits=np.concatenate(visits),
            )
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return len(chosen_rows), path.stat().st_size
