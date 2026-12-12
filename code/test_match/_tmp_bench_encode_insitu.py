"""Temporary in-situ encode bench: how much of a leaf encode is (a) facade cache building
(C++ -> Python marshalling), (b) the official 19x19 python loops, (c) the fast board.

Leaf states are the REAL ones produced by one C002 search at a real decision point
(replayed from the match trace). Each measurement starts from `leaf.clone()` so the
facade's per-version cache is cold, exactly like during the search.

Usage:
    python code/test_match/_tmp_bench_encode_insitu.py --trace ... --round 25 --player 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "Ant-Game", REPO / "code", REPO / "code" / "cpp_engine",
           REPO / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
os.add_dll_directory(r"C:/mingw64/bin")

import numpy as np  # noqa: E402

from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import OperationType  # noqa: E402
from SDK.utils.features import FeatureExtractor as SDKFeat  # noqa: E402
from my_ai.az_intent.fast_board import fast_encode_board  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402


def to_ops(tokens):
    out = []
    for t in tokens:
        if t is None:
            continue
        t = [int(v) for v in t]
        out.append(Operation(OperationType(t[0]), *t[1:]))
    return out


def replay_to(trace, round_idx, player):
    hist = trace["ops_history"]
    st = GameStateFacade.initial(seed=int(trace["seed"]), cold_handle_rule_illegal=True)
    for r in range(round_idx):
        cut = hist[r].index(None)
        st.apply_operation_list(0, to_ops(hist[r][:cut]))
        st.apply_operation_list(1, to_ops(hist[r][cut + 1:]))
        st.advance_round()
    if player == 1:
        cut = hist[round_idx].index(None)
        st.apply_operation_list(0, to_ops(hist[round_idx][:cut]))
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--player", type=int, required=True)
    ap.add_argument("--max-states", type=int, default=200)
    ap.add_argument("--stash-call", type=int, default=0,
                    help="which `_leaf_values` batch to stash (0=first candidate, 1=second, ...)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    import az_bridge_ai_m52_criticleaf  # noqa: F401
    import az_bridge_ai

    mcts, model, feat = az_bridge_ai.build_engine(int(trace["seed"]), int(args.player))
    st = replay_to(trace, args.round, args.player)
    mcts._decision_idx = int(args.round)

    stash: list = []
    calls = {"n": 0}
    crit = mcts.critic_leaf
    orig_values = crit.values

    def values_wrap(states, root_player, **kw):
        calls["n"] += 1
        if calls["n"] - 1 == args.stash_call and not stash:
            stash.extend(list(states)[: args.max_states])
        return orig_values(states, root_player, **kw)

    crit.values = values_wrap
    t0 = time.perf_counter()
    res = mcts.search(st, int(args.player))
    print(f"[insitu] search r{args.round}p{args.player} {time.perf_counter() - t0:.2f}s "
          f"cand={len(res.bundles)} stashed={len(stash)}", flush=True)
    crit.values = orig_values
    if not stash:
        print("[insitu] no leaf states captured", flush=True)
        return 1

    zeros = np.zeros(96)
    n = len(stash)
    official = SDKFeat(max_actions=96)

    # ── equality on the REAL leaf states (they include super-weapon effects) ──
    mismatch = 0
    with_eff = 0
    for s in stash:
        for pl in (0, 1):
            a = official.encode_board(s, pl)
            b = fast_encode_board(s, pl)
            if not (a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)):
                mismatch += 1
                bad = np.argwhere(a != b)
                print(f"[insitu] MISMATCH player={pl} cells={len(bad)} first={bad[:3].tolist()}",
                      flush=True)
        if s.active_effects:
            with_eff += 1
    print(f"[insitu] leaf-state equality: n={n} x2 players, effects_in={with_eff}, "
          f"mismatched_boards={mismatch}", flush=True)

    # warm everything
    for s in stash[:8]:
        official.encode_board(s.clone(), 0)
        fast_encode_board(s.clone(), 0)
        feat.encode_stats(s.clone(), 0)

    def bench(fn, key):
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            for s in stash:
                fn(s)
            best = min(best, (time.perf_counter() - t) / n)
        return best * 1e6

    rows = {}
    rows["clone_only_us"] = bench(lambda s: s.clone(), "clone")
    rows["cache_only_us"] = bench(lambda s: _cache_only(s.clone()), "cache")
    rows["official_board_us"] = bench(lambda s: official.encode_board(s.clone(), 0), "off")
    rows["fast_board_us"] = bench(lambda s: fast_encode_board(s.clone(), 0), "fast")
    rows["official_stats_us"] = bench(lambda s: feat.encode_stats(s.clone(), 0), "stats")
    rows["official_obs_us"] = bench(lambda s: feat.encode_observation(s.clone(), 0, zeros), "obs")
    os.environ["AZAI_FEAT_FAST_BOARD"] = "1"
    rows["fast_obs_us"] = bench(lambda s: feat.encode_observation(s.clone(), 0, zeros), "fobs")
    del os.environ["AZAI_FEAT_FAST_BOARD"]
    print(f"[insitu] n_states={n} ants={np.mean([len(s.ants) for s in stash]):.1f} "
          f"towers={np.mean([len(s.towers) for s in stash]):.1f} "
          f"effects={np.mean([len(s.active_effects) for s in stash]):.2f}", flush=True)
    for k, v in rows.items():
        print(f"[insitu] {k:20s} {v:8.1f} us/leaf", flush=True)
    rows["n_states"] = n
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


def _cache_only(s):
    """Cost of just materialising the facade's derived views (cold cache)."""
    _ = s.pheromone
    _ = s.towers
    _ = s.ants
    _ = s.active_effects
    _ = s.bases
    _ = s.weapon_cooldowns
    return None


if __name__ == "__main__":
    raise SystemExit(main())
