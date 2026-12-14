"""Temporary verifier: fast `encode_board` vs official, bitwise; plus encode micro-bench.

Checks
  1. `fast_board.DIST` == scalar `SDK.utils.geometry.hex_distance` over all 19^4 pairs.
  2. For every replayed state (from a real C002 trace) and both players:
     `np.array_equal(official, fast)` and `dtype`/`shape` identical.
  3. States with **active super-weapon effects** are covered explicitly (they are the
     expensive branch).
  4. Micro-bench: us/board official vs fast, split by "has effect" / "no effect";
     plus `encode_stats` cost for the same states (so §3 can say board-vs-stats).

Usage:
    python code/test_match/_tmp_verify_fast_board.py --trace _tmp/featprof/c002_trace_s7.json
    python code/test_match/_tmp_verify_fast_board.py --synthetic      # no trace needed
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
from SDK.utils.constants import HIGHLAND_CELLS, MAP_SIZE, OperationType  # noqa: E402
from SDK.utils.features import FeatureExtractor as SDKFeat  # noqa: E402
from SDK.utils.geometry import hex_distance  # noqa: E402
from my_ai.az_intent.fast_board import DIST, fast_encode_board  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402


def check_dist() -> None:
    t0 = time.perf_counter()
    bad = 0
    for x0 in range(MAP_SIZE):
        for y0 in range(MAP_SIZE):
            for x1 in range(MAP_SIZE):
                for y1 in range(MAP_SIZE):
                    if int(DIST[x0, y0, x1, y1]) != hex_distance(x0, y0, x1, y1):
                        bad += 1
    print(f"[dist] 19^4 pairs checked, mismatches={bad} ({time.perf_counter() - t0:.2f}s)",
          flush=True)
    assert bad == 0, "hex_distance table mismatch"


def replay_to(trace, round_idx, player):
    st = GameStateFacade.initial(seed=int(trace["seed"]), cold_handle_rule_illegal=True)
    hist = trace["ops_history"]
    for r in range(round_idx):
        cut = hist[r].index(None)
        for p, toks in ((0, hist[r][:cut]), (1, hist[r][cut + 1:])):
            ops = [Operation(OperationType(int(t[0])), *[int(v) for v in t[1:]])
                   for t in toks if t is not None]
            st.apply_operation_list(p, ops)
        st.advance_round()
    if player == 1:
        cut = hist[round_idx].index(None)
        ops = [Operation(OperationType(int(t[0])), *[int(v) for v in t[1:]])
               for t in hist[round_idx][:cut] if t is not None]
        st.apply_operation_list(0, ops)
    return st


def collect_states(trace, stride=7, max_round=120):
    out = []
    hist = trace["ops_history"]
    for r in range(0, min(max_round, len(hist)), stride):
        for p in (0, 1):
            try:
                out.append((f"r{r}p{p}", replay_to(trace, r, p)))
            except Exception as exc:                       # noqa: BLE001
                print(f"[warn] replay r{r}p{p}: {type(exc).__name__}: {exc}", flush=True)
    return out


def synthetic_states():
    """States built by hand: empty / towers / ants / **each effect type**. No trace needed."""
    out = []
    st = GameStateFacade.initial(seed=7, cold_handle_rule_illegal=True)
    out.append(("syn-empty", st.clone()))
    cells = list(HIGHLAND_CELLS[0])
    st2 = st.clone()
    for (x, y) in cells[:6]:
        st2.apply_operation_list(0, [Operation(OperationType.BUILD_TOWER, x, y)])
    for (x, y) in list(HIGHLAND_CELLS[1])[:6]:
        st2.apply_operation_list(1, [Operation(OperationType.BUILD_TOWER, x, y)])
    out.append(("syn-towers", st2.clone()))
    for _ in range(30):
        st2.advance_round()
    out.append(("syn-ants", st2.clone()))
    # force every super weapon we can afford / is off cooldown
    for op_type, tag in ((OperationType.USE_LIGHTNING_STORM, "lightning"),
                         (OperationType.USE_EMP_BLASTER, "emp"),
                         (OperationType.USE_DEFLECTOR, "deflector"),
                         (OperationType.USE_EMERGENCY_EVASION, "evasion")):
        st3 = st2.clone()
        ok = False
        for (x, y) in cells:
            op = Operation(op_type, x, y)
            if st3.can_apply_operation(0, op, []):
                st3.apply_operation_list(0, [op])
                ok = True
                break
        if ok:
            out.append((f"syn-{tag}", st3.clone()))
    return out


def cmp_states(states, label):
    n_bad = 0
    for tag, st in states:
        for p in (0, 1):
            off = SDKFeat(max_actions=96).encode_board(st, p)
            fast = fast_encode_board(st, p)
            same = (off.shape == fast.shape and off.dtype == fast.dtype
                    and np.array_equal(off, fast))
            if not same:
                n_bad += 1
                diff = np.argwhere(off != fast)
                print(f"[FAIL] {label} {tag} p{p}: {len(diff)} cells differ, first={diff[:3]}",
                      flush=True)
    print(f"[cmp] {label}: states={len(states)} x2 players, mismatched boards={n_bad}",
          flush=True)
    return n_bad


def bench(states, reps=3):
    feat = SDKFeat(max_actions=96)
    groups = {"no_effect": [], "effect": []}
    for tag, st in states:
        key = "effect" if st.active_effects else "no_effect"
        groups[key].append((tag, st))
    rows = []
    for key, items in groups.items():
        if not items:
            continue
        for name, fn in (("official", lambda s: feat.encode_board(s, 0)),
                         ("fast", lambda s: fast_encode_board(s, 0))):
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                for _tag, st in items:
                    fn(st)
                best = min(best, (time.perf_counter() - t0) / len(items))
            rows.append((key, name, best * 1e6, len(items),
                         np.mean([len(st.ants) for _t, st in items])))
        for name, fn in (("official_stats", lambda s: feat.encode_stats(s, 0)),
                         ("fast_stats", lambda s: feat.encode_stats(s, 0))):
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                for _tag, st in items:
                    fn(st)
                best = min(best, (time.perf_counter() - t0) / len(items))
            rows.append((key, name, best * 1e6, len(items),
                         np.mean([len(st.ants) for _t, st in items])))
    print(f"{'group':10s} {'fn':15s} {'us/state':>9s} {'n':>4s} {'ants':>6s}", flush=True)
    for key, name, us, n, ants in rows:
        print(f"{key:10s} {name:15s} {us:9.2f} {n:4d} {ants:6.1f}", flush=True)
    return rows


def per_state_cost(states):
    """Per-state encode cost vs state size (ants / towers / active effects).

    Answers "what does per-encode cost scale with": it is the *state content* (ants,
    towers, and above all active effects), not the horizon or the candidate count.
    """
    feat = SDKFeat(max_actions=96)
    rows = []
    for tag, st in states:
        s = st.clone()
        t0 = time.perf_counter()
        feat.encode_board(s, 0)
        t_off = (time.perf_counter() - t0) * 1e6
        s2 = st.clone()
        t0 = time.perf_counter()
        fast_encode_board(s2, 0)
        t_fast = (time.perf_counter() - t0) * 1e6
        rows.append((tag, len(st.ants), len(st.towers), len(st.active_effects), t_off, t_fast))
    buckets: dict = {}
    for tag, ants, tw, eff, t_off, t_fast in rows:
        key = f"eff={min(eff, 1)} ants<={_ant_bucket(ants)}"
        buckets.setdefault(key, []).append((t_off, t_fast))
    print(f"{'bucket':22s} {'n':>4s} {'official us':>12s} {'fast us':>9s}", flush=True)
    for key in sorted(buckets):
        v = buckets[key]
        print(f"{key:22s} {len(v):4d} {np.mean([x[0] for x in v]):12.1f} "
              f"{np.mean([x[1] for x in v]):9.1f}", flush=True)
    return rows, buckets


def _ant_bucket(n: int) -> int:
    for edge in (5, 10, 20, 40):
        if n <= edge:
            return edge
    return 999


def tensor_check(states):
    """Protocol ①: the *tensor* handed to the network must be identical too.

    Mirrors `CriticLeaf.values`: `torch.from_numpy(np.stack(boards)).float()`.
    """
    import torch

    feat = SDKFeat(max_actions=96)
    zeros = np.zeros(96)
    off = np.stack([feat.encode_observation(st, 0, zeros)["board"] for _t, st in states])
    os.environ["AZAI_FEAT_FAST_BOARD"] = "1"
    try:
        from my_ai.fireable_features import FeatureExtractor as FF
        on = np.stack([FF(max_actions=96).encode_observation(st, 0, zeros)["board"]
                       for _t, st in states])
    finally:
        os.environ.pop("AZAI_FEAT_FAST_BOARD", None)
    t_off = torch.from_numpy(off).float()
    t_on = torch.from_numpy(on).float()
    print(f"[tensor] batch={tuple(t_off.shape)} dtype={t_off.dtype}/{t_on.dtype} "
          f"device={t_off.device}/{t_on.device} torch.equal={bool(torch.equal(t_off, t_on))} "
          f"np.array_equal={bool(np.array_equal(off, on))}", flush=True)
    return bool(torch.equal(t_off, t_on))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--skip-dist", action="store_true")
    ap.add_argument("--stride", type=int, default=7)
    ap.add_argument("--max-round", type=int, default=120)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    payload = {"dist_ok": None, "compare": [], "bench": []}
    if not args.skip_dist:
        check_dist()
        payload["dist_ok"] = True

    bad = 0
    if args.synthetic or not args.trace:
        syn = synthetic_states()
        print(f"[syn] states={len(syn)} tags={[t for t, _ in syn]}", flush=True)
        for tag, st in syn:
            print(f"[syn] {tag}: towers={[len(st.towers_of(p)) for p in (0, 1)]} "
                  f"ants={[len(st.ants_of(p)) for p in (0, 1)]} "
                  f"effects={[(int(e.weapon_type), e.player, e.x, e.y, e.remaining_turns) for e in st.active_effects]}",
                  flush=True)
        bad += cmp_states(syn, "synthetic")
        payload["bench"] += [list(r) for r in bench(syn)]

    if args.trace:
        trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
        states = collect_states(trace, stride=args.stride, max_round=args.max_round)
        print(f"[trace] replayed states={len(states)} "
              f"(effects present in {sum(1 for _t, s in states if s.active_effects)})",
              flush=True)
        bad += cmp_states(states, "trace")
        payload["bench"] += [list(r) for r in bench(states)]
        rows, _buckets = per_state_cost(states)
        payload["per_state"] = rows
        payload["tensor_equal"] = tensor_check(states)

    payload["mismatch_total"] = bad
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[result] total mismatched boards = {bad}", flush=True)
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
