"""Temporary profiler: split one flat-rollout decision (C002 / M52-E3-critic) into
   1 advance_round  2 clone  3 feature encoding  4 network forward  5 other.

Positions come from a real C002 match trace (`seed` + per-round ops), replayed with
`GameStateFacade.initial(seed)` -> apply p0 ops -> apply p1 ops -> advance_round, which is
bit-identical to the live game (engine determinism): replaying all 120 rounds reproduces the
match RESULT line's `base_hp=[38,41] coins=[110,203]` exactly.

Timing notes
* `time.process_time()` on this Windows box has ~15.6 ms granularity (a 5 ms CPU loop
  measures as 0.0), so every timer uses `perf_counter`.
* Each decision is run `--repeat` times; the **minimum** total is reported with that rep's
  components (min removes co-tenant preemption spikes).
* The PPO menu's per-state bundle cache is cleared before every rep: in a real game each
  decision sees a fresh state, so stage-1 candidate generation (incl. the S1HP pre-screen,
  ~150 ms) always misses.
* `_decision_idx` is reset before every rep: `search()` increments it and it seeds every
  rollout RNG, so otherwise rep 2/3 sample different trees than the live game did.

Usage:
    python code/test_match/_tmp_profile_flat_rollout.py \
        --trace _tmp/featprof/c002_trace_s7.json --out _tmp/featprof/prof_s7.json
    python code/test_match/_tmp_profile_flat_rollout.py --trace ... --ab-fast-board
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

_KEYS = ("adv", "clone", "apply_ops", "board", "stats", "encobs", "fwd_critic", "fwd_root",
         "leaf_eval", "from_numpy", "np_stack", "decide", "terminal", "fast_board")
ACC = {k: 0.0 for k in _KEYS}
CNT = {k: 0 for k in ("adv", "clone", "apply_ops", "board", "stats", "encobs", "fwd_critic",
                      "fwd_root", "leaf_eval", "from_numpy", "np_stack", "decide", "terminal",
                      "fast_board", "leaf_states", "leaf_unique")}
ENABLED = {"on": False}

_OP_NAME = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHTNING", 22: "EMP",
            23: "DEFLECTOR", 24: "EVASION", 31: "BASE_GEN", 32: "BASE_ANT"}


def _wrap_simple(obj, name, key):
    orig = getattr(obj, name)

    def wrapper(*a, **kw):
        if not ENABLED["on"]:
            return orig(*a, **kw)
        t0 = time.perf_counter()
        try:
            return orig(*a, **kw)
        finally:
            ACC[key] += time.perf_counter() - t0
            CNT[key] += 1

    setattr(obj, name, wrapper)
    return orig


def _wrap_leaf_values(mcts, key="leaf_eval"):
    """Time `_leaf_values` and count unique leaf states (duplicate-encode potential)."""
    cls = type(mcts)
    orig = cls._leaf_values

    def wrapper(self, states, root_player):
        if not ENABLED["on"]:
            return orig(self, states, root_player)
        CNT["leaf_states"] += len(states)
        CNT["leaf_unique"] += len({id(s) for s in states})
        t0 = time.perf_counter()
        try:
            return orig(self, states, root_player)
        finally:
            ACC[key] += time.perf_counter() - t0
            CNT[key] += 1

    cls._leaf_values = wrapper
    return orig


def _wrap_terminal_property():
    """Wrap `GameStateFacade.terminal` (a property) with a timer."""
    from my_ai.az_intent.game_state_facade import GameStateFacade

    prop = GameStateFacade.__dict__["terminal"]
    getter = prop.fget

    def wget(self):
        if not ENABLED["on"]:
            return getter(self)
        t0 = time.perf_counter()
        try:
            return getter(self)
        finally:
            ACC["terminal"] += time.perf_counter() - t0
            CNT["terminal"] += 1

    GameStateFacade.terminal = property(wget)
    return prop


def install(mcts):
    from my_ai.az_intent.game_state_facade import GameStateFacade
    from SDK.utils.features import FeatureExtractor as SDKFeat
    import my_ai.fireable_features as _ff
    import my_ai.az_intent.fast_board as _fb
    import numpy as _np
    import torch as _torch

    saved = []
    saved.append((GameStateFacade, "advance_round",
                  _wrap_simple(GameStateFacade, "advance_round", "adv")))
    saved.append((GameStateFacade, "clone", _wrap_simple(GameStateFacade, "clone", "clone")))
    saved.append((GameStateFacade, "apply_operation_list",
                  _wrap_simple(GameStateFacade, "apply_operation_list", "apply_ops")))
    saved.append((SDKFeat, "encode_board", _wrap_simple(SDKFeat, "encode_board", "board")))
    saved.append((SDKFeat, "encode_stats", _wrap_simple(SDKFeat, "encode_stats", "stats")))
    saved.append((SDKFeat, "encode_observation",
                  _wrap_simple(SDKFeat, "encode_observation", "encobs")))
    saved.append((mcts, "net_fn", _wrap_simple(mcts, "net_fn", "fwd_root")))
    crit = getattr(mcts, "critic_leaf", None)
    if crit is not None:
        saved.append((crit.policy, "forward_value",
                      _wrap_simple(crit.policy, "forward_value", "fwd_critic")))
    saved.append((type(mcts), "_leaf_values", _wrap_leaf_values(mcts)))
    saved.append((type(mcts), "_decide_actions",
                  _wrap_simple(type(mcts), "_decide_actions", "decide")))
    # tensor-assembly timers (profiler-process-local monkeypatch of the numpy/torch entry points)
    saved.append((_torch, "from_numpy", _wrap_simple(_torch, "from_numpy", "from_numpy")))
    saved.append((_np, "stack", _wrap_simple(_np, "stack", "np_stack")))
    saved.append((GameStateFacade, "terminal", _wrap_terminal_property()))

    # The fast board bypasses `SDKFeat.encode_board` entirely, so time it through the
    # cached callable that `fireable_features.FeatureExtractor.encode_board` actually uses.
    orig_impl = _ff._FAST_BOARD_IMPL
    orig_fast = _fb.fast_encode_board

    def timed_fast(state, player):
        if not ENABLED["on"]:
            return orig_fast(state, player)
        t0 = time.perf_counter()
        try:
            return orig_fast(state, player)
        finally:
            ACC["fast_board"] += time.perf_counter() - t0
            CNT["fast_board"] += 1

    _ff._FAST_BOARD_IMPL = (_fb.fast_board_enabled, timed_fast)
    saved.append((_ff, "_FAST_BOARD_IMPL", orig_impl))
    return saved


def restore(saved):
    for obj, name, orig in saved:
        setattr(obj, name, orig)


# ── trace replay ─────────────────────────────────────────────────────────────
def _to_ops(tokens):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    out = []
    for tok in tokens:
        if tok is None:
            continue
        t = int(tok[0])
        if len(tok) == 1:
            out.append(Operation(OperationType(t)))
        elif len(tok) == 2:
            out.append(Operation(OperationType(t), int(tok[1])))
        else:
            out.append(Operation(OperationType(t), int(tok[1]), int(tok[2])))
    return out


def replay_to(trace, round_idx, player):
    """State as seen by `player` at the start of `round_idx`'s decision."""
    from my_ai.az_intent.game_state_facade import GameStateFacade

    st = GameStateFacade.initial(seed=int(trace["seed"]), cold_handle_rule_illegal=True)
    hist = trace["ops_history"]
    for r in range(round_idx):
        cut = hist[r].index(None)
        st.apply_operation_list(0, _to_ops(hist[r][:cut]))
        st.apply_operation_list(1, _to_ops(hist[r][cut + 1:]))
        st.advance_round()
    if player == 1:
        cut = hist[round_idx].index(None)
        st.apply_operation_list(0, _to_ops(hist[round_idx][:cut]))
    return st


def trace_side_ops(trace, round_idx, player):
    row = trace["ops_history"][round_idx]
    cut = row.index(None)
    toks = row[:cut] if player == 0 else row[cut + 1:]
    return [int(t[0]) for t in toks if t is not None]


def classify(tokens):
    """`tokens` = op-type ints (from `trace_side_ops`) or raw token rows."""
    types = [int(t[0]) if isinstance(t, (list, tuple)) else int(t)
             for t in tokens if t is not None]
    if types == [11]:
        return "build"
    if types == [13]:
        return "demolish"
    if types == [21]:
        return "lightning"
    return None


def reset_menu_cache(mcts):
    """Clear the PPO menu's per-state bundle cache.

    In a real game every decision sees a fresh state, so the menu (stage-1 candidate
    generation, incl. the S1HP pre-screen) always misses. Repeating the *same* decision
    warms that cache and would hide ~150 ms of `_expand` from the 5-other item.
    """
    menu = getattr(mcts, "candidate_fn", None)
    cache = getattr(menu, "_cache", None)
    if isinstance(cache, dict):
        cache.clear()


def reset():
    for k in ACC:
        ACC[k] = 0.0
    for k in CNT:
        CNT[k] = 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--picks", default="", help="explicit round:player list, e.g. 30:0,41:1")
    ap.add_argument("--per-kind", type=int, default=0,
                    help="pick up to N real decisions of each of build/demolish/lightning")
    ap.add_argument("--max-round", type=int, default=400)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--ab-fast-board", action="store_true",
                    help="interleave AZAI_FEAT_FAST_BOARD=0/1 reps on the same decisions")
    args = ap.parse_args()

    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    hist = trace["ops_history"]
    print(f"[prof] trace seed={trace['seed']} rounds={len(hist)}", flush=True)

    picks: list[tuple[int, int, str]] = []
    if args.picks:
        for part in args.picks.split(","):
            r, p = part.split(":")
            picks.append((int(r), int(p), "forced"))
    else:
        want = {"build": 3, "demolish": 3, "lightning": 3}
        if args.per_kind:
            want = {k: args.per_kind for k in want}
        for r in range(min(args.max_round, len(hist))):
            for p in (0, 1):
                kind = classify(trace_side_ops(trace, r, p))
                if kind and want.get(kind, 0) > 0:
                    want[kind] -= 1
                    picks.append((r, p, kind))
    print(f"[prof] picks={picks}", flush=True)

    import az_bridge_ai_m52_criticleaf  # noqa: F401  (sets the exact C002 env)
    import az_bridge_ai

    rows = []
    for round_idx, player, kind in picks:
        mcts, model, feat = az_bridge_ai.build_engine(int(trace["seed"]), int(player))
        st = replay_to(trace, round_idx, player)
        if bool(st.terminal):
            print(f"[prof] round={round_idx} p{player} terminal, skip", flush=True)
            continue
        saved = install(mcts)
        ENABLED["on"] = True
        reps = {"off": [], "on": []}
        for _ in range(max(1, args.repeat)):
            for arm in (("off", "on") if args.ab_fast_board else ("off",)):
                if args.ab_fast_board:
                    os.environ["AZAI_FEAT_FAST_BOARD"] = "1" if arm == "on" else "0"
                reset()
                reset_menu_cache(mcts)
                mcts._decision_idx = int(round_idx)
                t0 = time.perf_counter()
                res = mcts.search(st, int(player))
                total = time.perf_counter() - t0
                reps[arm].append((total, res, dict(ACC), dict(CNT),
                                  float(getattr(mcts, "last_rounds", 0) or 0),
                                  int(getattr(mcts, "last_rollouts", 0) or 0),
                                  dict(getattr(mcts, "last_timing", {}) or {}),
                                  [float(x) for x in getattr(mcts, "last_scores", ())],
                                  int(res.chosen_index)))
        ENABLED["on"] = False
        restore(saved)
        if args.ab_fast_board:
            os.environ.pop("AZAI_FEAT_FAST_BOARD", None)

        def pick(arm):
            rs = sorted(reps[arm], key=lambda x: x[0])
            return rs[0] if rs else None

        total, res, acc, cnt, n_rounds, n_roll, timing, scores, chosen_idx = pick("off")
        rec_types = trace_side_ops(trace, round_idx, player)
        chosen = [int(x[0]) for x in (res.chosen_bundle or ())]
        enc = acc["board"] + acc["stats"]
        leaf_ovh = acc["leaf_eval"] - enc - acc["fwd_critic"]
        expand = float(timing.get("expand_s") or 0.0)
        off_totals = [r[0] for r in reps["off"]]
        row = {
            "round": int(round_idx), "player": int(player), "kind": kind,
            "trace_ops": rec_types, "chosen_types": chosen,
            "chosen_matches_trace": chosen == rec_types,
            "op_names": [_OP_NAME.get(t, str(t)) for t in chosen],
            "n_cand": len(res.bundles), "n_rollouts": int(n_roll),
            "n_rounds": int(n_rounds), "total_s": total,
            "expand_s": expand, "rollout_s": timing.get("rollout_s"),
            "expand_other_s": round(expand - acc["fwd_root"], 6),
            "n_towers": [len(st.towers_of(0)), len(st.towers_of(1))],
            "n_ants": [len(st.ants_of(0)), len(st.ants_of(1))],
            "n_effects": len(st.active_effects),
            "round_start": int(st.round_index),
            "acc": {k: round(v, 6) for k, v in acc.items()},
            "cnt": cnt,
            "enc_s": round(enc, 6),
            "leaf_ovh_s": round(leaf_ovh, 6),
            "other_s": round(total - acc["adv"] - acc["clone"] - enc
                             - acc["fwd_critic"] - acc["fwd_root"], 6),
            "chosen_index": int(chosen_idx),
            "scores": scores,
        }
        if args.ab_fast_board:
            onn = pick("on")
            t_on, _res_on, acc_on, cnt_on, _nr_on, _nrol_on, _tm_on, scores_on, idx_on = onn
            row["ab"] = {
                "total_on_s": t_on,
                "speedup": round(total / t_on, 4),
                "enc_on_s": round(acc_on["board"] + acc_on["stats"] + acc_on["fast_board"], 6),
                "fast_board_on_s": round(acc_on["fast_board"], 6),
                "board_on_s": round(acc_on["board"], 6),
                "stats_on_s": round(acc_on["stats"], 6),
                "adv_on_s": round(acc_on["adv"], 6),
                "clone_on_s": round(acc_on["clone"], 6),
                "scores_equal": scores_on == scores,
                "chosen_equal": int(idx_on) == int(chosen_idx),
                "n_board_on": int(cnt_on["fast_board"]),
                "totals_on": [round(r[0], 6) for r in reps["on"]],
                "totals_off": [round(t, 6) for t in off_totals],
            }
        rows.append(row)
        ab = row.get("ab") or {}
        print(f"[prof] r{round_idx}p{player} {kind:9s} cand={row['n_cand']:2d} "
              f"roll={row['n_rollouts']:3d} rounds={row['n_rounds']:5d} "
              f"total={total * 1e3:8.1f}ms "
              f"adv={acc['adv'] * 1e3:7.1f} clone={acc['clone'] * 1e3:6.2f} "
              f"board={acc['board'] * 1e3:7.1f}({cnt['board']}) "
              f"stats={acc['stats'] * 1e3:6.1f}({cnt['stats']}) "
              f"fwd={acc['fwd_critic'] * 1e3:6.1f}+{acc['fwd_root'] * 1e3:6.1f} "
              f"expandovh={row['expand_other_s'] * 1e3:6.1f} "
              f"leafovh={leaf_ovh * 1e3:6.1f} npstack={acc['np_stack'] * 1e3:5.1f} "
              f"other={row['other_s'] * 1e3:6.1f} "
              f"leaf={cnt['leaf_states']}/{cnt['leaf_unique']}u "
              f"match={row['chosen_matches_trace']}"
              + (f" | on={ab['total_on_s'] * 1e3:7.1f}ms x{ab['speedup']:.2f} "
                 f"enc_on={ab['enc_on_s'] * 1e3:6.1f} "
                 f"eq_scores={ab['scores_equal']} eq_choice={ab['chosen_equal']}"
                 if ab else ""), flush=True)

    payload = {"trace": str(args.trace), "rows": rows}
    if args.out:
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(f"[prof] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
