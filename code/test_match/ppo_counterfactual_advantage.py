#!/usr/bin/env python3
"""Offline short-horizon counterfactual probe for a frozen hybrid PPO checkpoint.

This probe never constructs an optimizer or calls PPO update. It replays one RPLS
collection, joins buffer rows by (game_id, seat, round), then runs paired root
action branches with frozen PPO action sampling and the configured position
decoder. See docs/plan_ppo_counterfactual_advantage_20261203.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
          ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _u01(*parts: object) -> float:
    raw = "|".join(map(str, parts)).encode("utf-8")
    n = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
    return (n + 0.5) / (2**64)


def _set_replay_position_config() -> None:
    # Clear inherited per-class overrides. The C013 training route is s1hp for
    # BUILD/LIGHTNING, catalog for tower upgrade/downgrade, and catalog's source
    # default tie key (`first`). These are the production decoder functions.
    for key in list(os.environ):
        if key.startswith("AZAI_PPO_V3_POS_SOURCE") or key in {
            "AZAI_PPO_V3_CATALOG_TIEBREAK", "AZAI_PPO_V3_S1HP_H",
            "AZAI_S1HP_H", "AZAI_PPO_V3_POS_RANDOM_GAME_SEED",
        }:
            os.environ.pop(key, None)
    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "s1hp"
    os.environ["AZAI_PPO_V3_S1HP_H"] = "32"
    os.environ["AZAI_PPO_V3_CATALOG_TIEBREAK"] = "first"


def _initialize(ckpt: str, rpls: str) -> None:
    global G
    import torch

    torch.set_num_threads(1)
    _set_replay_position_config()
    from test_match.replay_min import ShardReader
    from test_match.ppo_v3_ai import load_policy_from_ckpt
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.ppo_v3_pos import (available_classes, set_random_game_seed,
                                            step_decision, macro_classes)
    from my_ai.az_intent.ppo_hybrid_observation import encode_entities
    from my_ai.az_intent.ppo_v3_collect import quantize_board
    from my_ai.az_intent.game_state_facade import GameStateFacade
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.ppo_v3 import masked_log_softmax

    policy, meta = load_policy_from_ckpt(ckpt, device="cpu")
    if str(getattr(policy, "arch", "")) != "hybrid" or str(getattr(policy, "critic", "")) != "vsep":
        raise RuntimeError(f"expected hybrid/vsep checkpoint, got {policy.arch}/{policy.critic}")
    if not hasattr(policy, "forward_value"):
        raise RuntimeError("checkpoint has no frozen value critic")
    G = {"torch": torch, "policy": policy.eval(), "meta": meta,
         "macro": tuple(int(x) for x in policy.macro_classes), "feat": default_feat(),
         "available": available_classes, "step": step_decision,
         "encode_entities": encode_entities, "quantize_board": quantize_board,
         "reader": ShardReader(rpls), "Facade": GameStateFacade,
         "Operation": Operation, "OperationType": OperationType,
         "logsm": masked_log_softmax, "set_random_game_seed": set_random_game_seed,
         "game_cache": {}}
    print(f"[worker] loaded {ckpt}; arch=hybrid critic=vsep device=cpu macro={G['macro']}", flush=True)


def _op(tokens: list[int]):
    G = globals()["G"]
    vals = [int(x) for x in tokens]
    return G["Operation"](G["OperationType"](vals[0]),
                           vals[1] if len(vals) > 1 else -1,
                           vals[2] if len(vals) > 2 else -1)


def _reconstruct(gid: int, round_no: int, seat: int):
    """Return exact (pre-action snapshot, recorded root operations, decoded game)."""
    G = globals()["G"]
    game = G["game_cache"].get(int(gid))
    if game is None:
        blob = G["reader"].get_game_blob(game_id=int(gid))
        from test_match.replay_min import decode_game
        game = decode_game(blob)
        G["game_cache"][int(gid)] = game
    st = G["Facade"].initial(seed=int(game["seed"]), cold_handle_rule_illegal=True)
    for r, ops0, ops1 in game["rounds"]:
        if int(r) != int(st.round_index):
            raise AssertionError(f"state round {st.round_index} != replay round {r} (game={gid})")
        if int(r) == int(round_no):
            if int(seat) == 0:
                return st.clone(), ops0, game
            for tok in ops0:
                st.apply_operation_list(0, [_op(tok)])
            return st.clone(), ops1, game
        for tok in ops0:
            st.apply_operation_list(0, [_op(tok)])
        if st.terminal:
            break
        for tok in ops1:
            st.apply_operation_list(1, [_op(tok)])
        if not st.terminal:
            st.advance_round()
        if st.terminal:
            break
    raise KeyError(f"root snapshot not found: game={gid} round={round_no} seat={seat}")


def _obs(st, player: int):
    G = globals()["G"]
    import numpy as np
    import torch

    raw = G["feat"].encode_observation(st, int(player), np.zeros(96, dtype=np.float32))
    board = np.asarray(raw["board"], dtype=np.float32)
    _stored, board = G["quantize_board"](board, getattr(G["policy"], "board_dtype", "fp32"))
    stats = np.asarray(raw["stats"], dtype=np.float32)
    ents = np.asarray(G["encode_entities"](st, int(player)), dtype=np.float32)
    obs = {"board": torch.from_numpy(board), "stats": torch.from_numpy(stats),
           "entities": torch.from_numpy(ents)}
    return obs, board, stats, ents


def _dist(st, player: int):
    G = globals()["G"]
    import numpy as np
    import torch

    av = G["available"](st, int(player), macro=G["macro"])
    mask = np.zeros(len(G["macro"]), dtype=bool)
    for m_id, _cls in av:
        mask[int(m_id)] = True
    if not bool(mask.any()):
        raise AssertionError(f"empty legal action set at p={player} round={st.round_index}")
    obs, *_ = _obs(st, player)
    with torch.no_grad():
        logits = G["policy"](obs)
        logp = G["logsm"](logits.view(1, -1), torch.from_numpy(mask).view(1, -1))[0]
        probs = logp.exp().cpu().numpy().astype(np.float64)
    probs /= probs.sum()
    return av, probs, obs


def _sample_slot(probs, u: float) -> int:
    import numpy as np
    return min(len(probs) - 1, int(np.searchsorted(np.cumsum(probs), float(u), side="right")))


def _actor_step(st, player: int, seed_key: str, stream: str) -> tuple[int, float, float]:
    G = globals()["G"]
    av, probs, _ = _dist(st, player)
    slot = _sample_slot(probs, _u01(seed_key, int(st.round_index), int(player), stream))
    cls = int(G["macro"][slot])
    t0 = time.perf_counter()
    op, _snap = G["step"](st, int(player), cls, av=av, macro=G["macro"])
    pos_ms = (time.perf_counter() - t0) * 1000.0
    if op is not None:
        if not st.can_apply_operation(int(player), op):
            raise AssertionError(f"illegal S1HP/catalog decoded op: {op} round={st.round_index}")
        st.apply_operation_list(int(player), [op])
    return cls, pos_ms, float(probs[slot])


def _v(st, player: int) -> float:
    G = globals()["G"]
    import torch
    obs, *_ = _obs(st, player)
    with torch.no_grad():
        value = G["policy"].forward_value({"board": obs["board"], "stats": obs["stats"]})
    return float(value.reshape(-1)[0].item())


def _diff(st, player: int) -> float:
    return float(int(st.bases[player].hp) - int(st.bases[1 - player].hp))


def _q_cutoff(discounted_return: float, n_steps: int, value: float,
              terminal: bool, gamma: float = 0.99) -> float:
    return float(discounted_return if terminal else discounted_return + (gamma ** int(n_steps)) * value)


def _score_math_self_check() -> None:
    g = 0.99
    ret = 1.0 + g * 2.0 + (g ** 2) * -0.5
    expected = ret + (g ** 3) * 4.0
    if not math.isclose(_q_cutoff(ret, 3, 4.0, False, g), expected, rel_tol=0, abs_tol=1e-12):
        raise AssertionError("nonterminal Q cutoff / discount self-check failed")
    if not math.isclose(_q_cutoff(ret, 3, 4.0, True, g), ret, rel_tol=0, abs_tol=1e-12):
        raise AssertionError("terminal Q cutoff must not bootstrap")


def _branch(root, player: int, root_op_tokens: list[list[int]], sample_key: str,
            branch_tag: str, horizons: list[int], *, independent: bool = False,
            to_terminal: bool = False, max_rounds: int = 512) -> dict:
    G = globals()["G"]
    st = root.clone()
    for tok in root_op_tokens:
        op = _op(tok)
        if not st.can_apply_operation(int(player), op):
            raise AssertionError(f"illegal root counterfactual operation {tok}")
        st.apply_operation_list(int(player), [op])
    if len(root_op_tokens) > 1:
        raise AssertionError("collector root action has >1 operation; first probe assumes one class/op")

    # Paired pass shares draws across root classes. The second RNG group is
    # also paired across classes, but independent from the first group.
    seed_key = f"{sample_key}|reference2" if independent else sample_key
    init_diff = _diff(root, player)
    ret = 0.0
    gamma = 0.99
    n_intervals = 0
    n_actor_decisions = 0
    pos_ms_by_class = Counter()
    actor_seat_order = []
    scores: dict[str, float] = {}
    branch_t0 = time.perf_counter()
    h_time_s: dict[str, float] = {}
    max_h = max(horizons) if horizons else 0
    stop_h = max(0, int(max_rounds) - int(root.round_index)) if to_terminal else max_h
    while not st.terminal and n_intervals < stop_h:
        # At a decision boundary for the root seat: execute the other seat at
        # this round iff the root seat is P0; for P1, advance then let P0 act.
        alive = True
        if int(player) == 0:
            cls, dt, _ = _actor_step(st, 1, seed_key, "policy")
            actor_seat_order.append(1)
            n_actor_decisions += 1; pos_ms_by_class[cls] += dt
            if st.terminal:
                alive = False
            else:
                st.advance_round()
                if st.terminal:
                    alive = False
        else:
            st.advance_round()
            if st.terminal:
                alive = False
            else:
                cls, dt, _ = _actor_step(st, 0, seed_key, "policy")
                actor_seat_order.append(0)
                n_actor_decisions += 1; pos_ms_by_class[cls] += dt
                if st.terminal:
                    alive = False

        next_diff = _diff(st, player)
        reward = next_diff - init_diff
        ret += (gamma ** n_intervals) * reward
        n_intervals += 1
        init_diff = next_diff
        if not alive or st.terminal:
            break
        for h in horizons:
            if n_intervals == int(h):
                scores[f"h{h}"] = _q_cutoff(ret, n_intervals, _v(st, player), False, gamma)
                h_time_s[str(h)] = time.perf_counter() - branch_t0
        if not to_terminal and n_intervals >= max_h:
            break
        # Continue from the next *root-seat decision boundary*. The forced
        # root action is only used for interval zero; later intervals require
        # both frozen actors. For P0 this is the just-reached next round before
        # P0, for P1 it is after the next P0 policy action.
        cls, dt, _ = _actor_step(st, int(player), seed_key, "policy")
        actor_seat_order.append(int(player))
        n_actor_decisions += 1; pos_ms_by_class[cls] += dt
        if st.terminal:
            final_diff = _diff(st, player)
            ret += (gamma ** n_intervals) * (final_diff - init_diff)
            n_intervals += 1
            break
    if to_terminal:
        scores["terminal"] = _q_cutoff(ret, n_intervals, _v(st, player), st.terminal, gamma)
        scores["terminal_reached"] = bool(st.terminal)
    # If a branch terminally ended before a requested horizon, it has the same
    # discounted terminal return for every longer prefix (no bootstrap).
    if st.terminal:
        for h in horizons:
            scores.setdefault(f"h{h}", float(ret))
            h_time_s.setdefault(str(h), time.perf_counter() - branch_t0)
    # A nonterminal horizon should have a critic bootstrap. Missing indicates a
    # loop/boundary bug and is not silently papered over.
    missing = [h for h in horizons if f"h{h}" not in scores]
    if missing:
        raise AssertionError(f"missing h cutoffs {missing}, intervals={n_intervals}, terminal={st.terminal}")
    return {"scores": scores, "intervals": n_intervals, "actor_decisions": n_actor_decisions,
            "actor_seat_order_prefix": actor_seat_order[:8],
            "horizon_time_s": h_time_s, "branch_time_s": time.perf_counter() - branch_t0,
            "pos_ms_by_class": {str(k): float(v) for k, v in pos_ms_by_class.items()},
            "terminal": bool(st.terminal)}


def _actual_class(tokens: list[list[int]]) -> int:
    if not tokens:
        return 23
    if len(tokens) != 1:
        raise AssertionError(f"expected single collector op, got {tokens}")
    from my_ai.az_intent.ppo_v3_pos import _op_class
    cls = _op_class(_op(tokens[0]))
    return -999 if cls is None else int(cls)


def _class_label(cls: int) -> str:
    c = int(cls)
    if c == 0: return "BUILD"
    if c == 16: return "DOWNGRADE"
    if c == 17: return "LIGHTNING"
    if 1 <= c <= 15: return f"UPGRADE_{c}"
    return {18: "EMP", 19: "DEFLECTOR", 20: "EVASION",
            21: "BASE_GEN", 22: "BASE_ANT", 23: "HOLD"}.get(c, f"CLASS_{c}")


def _task(task: dict) -> dict:
    G = globals()["G"]
    import numpy as np
    import torch

    t0 = time.perf_counter()
    root, root_tokens, game = _reconstruct(task["game_id"], task["round"], task["seat"])
    if root.terminal:
        raise AssertionError("sampled a terminal root")
    player = int(task["seat"])
    av, probs, obs = _dist(root, player)
    legal_cls = sorted({int(c) for _m, c in av})
    row_cls = int(task["actual_class"])
    replay_cls = _actual_class(root_tokens)
    if replay_cls != row_cls:
        raise AssertionError(f"buffer class {row_cls} != replay op class {replay_cls}; {task}")
    if row_cls not in legal_cls:
        raise AssertionError(f"actual class {row_cls} absent from legal class set {legal_cls}")

    # Check root observation and stored PPO logp exactly enough to prove the
    # replay-to-buffer join and fp16 board path are the same training input.
    _obs_now, board_q, stats, ents = _obs(root, player)
    b = np.asarray(task["board"], dtype=np.float16)
    if not np.array_equal(board_q.astype(np.float16), b):
        raise AssertionError(f"root board differs from buffer row {task['row_index']}")
    if not np.allclose(stats, np.asarray(task["stats"], dtype=np.float32), atol=1e-6, rtol=0):
        raise AssertionError(f"root stats differ from buffer row {task['row_index']}")
    if task.get("entities") is not None and not np.array_equal(ents, np.asarray(task["entities"], dtype=np.float32)):
        raise AssertionError(f"root entities differ from buffer row {task['row_index']}")
    mask = np.zeros(len(G["macro"]), dtype=bool)
    for mid, _ in av: mask[int(mid)] = True
    stored_mask = np.asarray(task["avail_mask"], dtype=bool)
    if not np.array_equal(mask, stored_mask):
        raise AssertionError(f"root availability differs from buffer row {task['row_index']}")
    with torch.no_grad():
        logits = G["policy"](_obs_now)
        logp = G["logsm"](logits.view(1, -1), torch.from_numpy(mask).view(1, -1))[0]
    logp_err = abs(float(logp[int(task["macro_id"])]) - float(task["logp_old"]))
    if logp_err > 2e-5:
        raise AssertionError(f"root logp mismatch {logp_err:.3g} at buffer row {task['row_index']}")

    sample_key = f"{task['game_id']}|{player}|{task['round']}"
    branch_specs = [("actual", root_tokens, row_cls)]
    actual_pos_t0 = time.perf_counter()
    decoded_actual, _ = G["step"](root, player, row_cls, av=av, macro=G["macro"])
    actual_decode_s = time.perf_counter() - actual_pos_t0
    decoded_tokens = [] if decoded_actual is None else [decoded_actual.to_protocol_tokens()]
    actual_position_match = decoded_tokens == root_tokens
    # Independent T=1 legal-class draws make the policy-weighted baseline. A
    # draw may duplicate the observed class and retains its probability mass.
    root_decode_times = {"actual": actual_decode_s}
    for k in range(int(task["k_baseline"])):
        slot = _sample_slot(probs, _u01(sample_key, "root-baseline", k))
        cls = int(G["macro"][slot])
        pos_t0 = time.perf_counter()
        act, _ = G["step"](root, player, cls, av=av, macro=G["macro"])
        root_decode_times[f"pi{k}"] = time.perf_counter() - pos_t0
        toks = [] if act is None else [act.to_protocol_tokens()]
        branch_specs.append((f"pi{k}", toks, cls))
    # HOLD is an explicit fixed diagnostic only; it is excluded from π baseline.
    branch_specs.append(("hold", [], 23))

    horizons = [16, 32, 128]
    branch_rows = {}
    shared_cache, independent_cache = {}, {}
    for tag, toks, root_cls in branch_specs:
        op_key = tuple(tuple(int(v) for v in op) for op in toks)
        shared = shared_cache.get(op_key)
        if shared is None:
            shared = _branch(root, player, toks, sample_key, tag, horizons,
                             independent=False, to_terminal=bool(task.get("terminal_ref", False)))
            shared_cache[op_key] = shared
        branch_rows[tag] = {"root_class": int(root_cls), "root_tokens": toks, "shared": shared}
        if task.get("independent_ref"):
            independent = independent_cache.get(op_key)
            if independent is None:
                independent = _branch(root, player, toks, sample_key, tag, [128],
                                       independent=True, to_terminal=False)
                independent_cache[op_key] = independent
            branch_rows[tag]["independent"] = independent

    expected_seats = [1, 0, 1, 0] if player == 0 else [0, 1, 0, 1]
    for tag, branch in branch_rows.items():
        for mode in ("shared", "independent"):
            rec = branch.get(mode)
            if rec is not None and int(rec["intervals"]) >= 3:
                got = rec["actor_seat_order_prefix"][:4]
                if got != expected_seats:
                    raise AssertionError(f"actor seat phase sequence wrong: root={player} got={got} "
                                         f"expected={expected_seats} tag={tag}/{mode}")

    pi_tags = [name for name, _, _ in branch_specs if name.startswith("pi")]
    score_rows = {}
    for h in horizons:
        actual_q = branch_rows["actual"]["shared"]["scores"][f"h{h}"]
        pi_q = [branch_rows[n]["shared"]["scores"][f"h{h}"] for n in pi_tags]
        hold_q = branch_rows["hold"]["shared"]["scores"][f"h{h}"]
        score_rows[str(h)] = {"q_actual": actual_q, "q_pi_samples": pi_q,
                              "q_pi_mean": float(np.mean(pi_q)),
                              "a_cf_pi": float(actual_q - np.mean(pi_q)),
                              "q_hold": hold_q, "a_actual_hold_diagnostic": float(actual_q - hold_q)}
    independent_scores = None
    if task.get("independent_ref"):
        h = 128
        q_actual = branch_rows["actual"]["independent"]["scores"]["h128"]
        q_pi = [branch_rows[n]["independent"]["scores"]["h128"] for n in pi_tags]
        independent_scores = {"a_cf_pi": float(q_actual - np.mean(q_pi)),
                              "q_actual": q_actual, "q_pi_samples": q_pi}
    v_root = _v(root, player)
    sample = {k: task[k] for k in ("row_index", "game_id", "round", "seat", "actual_class", "gae")}
    sample["action_family"] = ("BUILD" if row_cls == 0 else "DOWNGRADE" if row_cls == 16
                               else "LIGHTNING" if row_cls == 17 else "UPGRADE" if 1 <= row_cls <= 15
                               else "OTHER")
    return {"sample": sample,
            "root": {"seed": int(game["seed"]), "actual_tokens": root_tokens,
                     "decoder_tokens": decoded_tokens,
                     "actual_position_match": actual_position_match,
                     "actual_position_decode_s": actual_decode_s,
                     "legal_classes": legal_cls, "legal_class_count": len(legal_cls),
                     "policy_probabilities": {str(int(G["macro"][i])): float(p)
                                               for i, p in enumerate(probs) if mask[i]},
                     "logp_old_abs_error": logp_err,
                     "coins": int(root.coins[player]),
                     "hp_diff": _diff(root, player)},
            "v_root": v_root, "root_decode_time_s": root_decode_times,
            "scores": {h: {**s, "a_actual_v": float(s["q_actual"] - v_root)}
                       for h, s in score_rows.items()},
            "branches": branch_rows,
            "independent_h128": independent_scores,
            "timing_s": float(time.perf_counter() - t0)}


def _values_and_gae(ckpt: str, buffer_path: str) -> tuple[dict, list[dict]]:
    import torch
    import numpy as np
    from test_match.ppo_v3_ai import load_policy_from_ckpt
    from my_ai.az_intent.ppo_v3_collect import load_buffer
    from my_ai.az_intent.ppo_v3 import compute_gae

    torch.set_num_threads(1)
    policy, meta = load_policy_from_ckpt(ckpt, device="cpu")
    policy.eval()
    buf = load_buffer(buffer_path)
    cols = buf.tensors()
    n = len(buf)
    vals = []
    with torch.no_grad():
        for i in range(0, n, 512):
            vals.append(policy.forward_value({"board": cols["board"][i:i+512].float(),
                                              "stats": cols["stats"][i:i+512].float()}).double().cpu())
    values = torch.cat(vals)
    adv = compute_gae(buf, values, gamma=0.99, lam=1.0).cpu().numpy()
    arrays = {k: v.cpu().numpy() for k, v in cols.items()}
    macro = tuple(int(x) for x in policy.macro_classes)
    tasks = []
    for i in range(n):
        slot = int(arrays["macro_id"][i])
        rec = {"row_index": i, "game_id": int(arrays["game_id"][i]),
               "round": int(arrays["round"][i]), "seat": int(arrays["seat"][i]),
               "macro_id": slot, "actual_class": int(macro[slot]),
               "gae": float(adv[i]), "logp_old": float(arrays["logp_old"][i]),
               "board": arrays["board"][i], "stats": arrays["stats"][i],
               "avail_mask": arrays["avail_mask"][i], "k_baseline": 2,
               "entities": arrays["entities"][i] if "entities" in arrays else None}
        tasks.append(rec)
    return {"meta": meta, "n": n, "gae_mean": float(np.mean(adv)),
            "gae_std": float(np.std(adv)), "macro": macro,
            "value_mean": float(values.mean()), "value_std": float(values.std(unbiased=False))}, tasks


def _select(tasks: list[dict], n: int, seed: int) -> list[dict]:
    """For the formal 64-point batch, enrich executed BUILD/DOWN/LIGHT/UP groups.

    Six examples per (seat, action family) across early/mid/late, plus a few
    unstratified points per seat. Smaller profile runs remain seat/phase balanced.
    This is diagnostic enrichment, not a prevalence estimate.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    if n >= 60:
        fam = lambda c: ("build" if c == 0 else "down" if c == 16 else
                         "lightning" if c == 17 else "upgrade" if 1 <= c <= 15 else "other")
        by_seat = defaultdict(list)
        for r in tasks:
            by_seat[int(r["seat"])].append(r)
        selected, used = [], set()
        for seat in (0, 1):
            rows = by_seat[seat]
            rounds = np.asarray([r["round"] for r in rows], dtype=np.float64)
            q1, q2 = np.quantile(rounds, [1/3, 2/3])
            for family in ("build", "down", "lightning", "upgrade", "other"):
                phase_bins = [[], [], []]
                for row in rows:
                    if fam(int(row["actual_class"])) != family:
                        continue
                    phase = 0 if row["round"] <= q1 else (1 if row["round"] <= q2 else 2)
                    phase_bins[phase].append(row)
                for bucket in phase_bins:
                    rng.shuffle(bucket)
                # Two per phase yields six points in each seat/family cell.
                picked = []
                for bucket in phase_bins:
                    picked.extend(bucket[:2])
                if len(picked) < 6:
                    picked_ids = {id(r) for r in picked}
                    rest = [r for bucket in phase_bins for r in bucket if id(r) not in picked_ids]
                    rng.shuffle(rest); picked.extend(rest[:6-len(picked)])
                for row in picked:
                    key = (row["game_id"], row["seat"], row["round"])
                    if key not in used:
                        selected.append(row); used.add(key)
        rest_by_seat = {s: [r for r in by_seat[s]
                            if (r["game_id"], r["seat"], r["round"]) not in used]
                        for s in (0, 1)}
        for seat in (0, 1): rng.shuffle(rest_by_seat[seat])
        # Quotas use 60 rows, leaving 2 representative rows per seat by default.
        add_each = max(0, (n-len(selected)) // 2)
        for seat in (0, 1):
            selected.extend(rest_by_seat[seat][:add_each])
        if len(selected) < n:
            remaining = [r for s in (0, 1) for r in rest_by_seat[s][add_each:]]
            rng.shuffle(remaining); selected.extend(remaining[:n-len(selected)])
        rng.shuffle(selected)
        return selected[:n]

    by_seat = defaultdict(list)
    for t in tasks:
        by_seat[int(t["seat"])].append(t)
    bins = defaultdict(list)
    for seat, rows in by_seat.items():
        rounds = np.asarray([r["round"] for r in rows], dtype=np.float64)
        q1, q2 = np.quantile(rounds, [1/3, 2/3])
        for r in rows:
            phase = 0 if r["round"] <= q1 else (1 if r["round"] <= q2 else 2)
            bins[(seat, phase)].append(r)
    per = max(1, n // 6)
    selected = []
    used = set()
    keys = list(bins)
    rng.shuffle(keys)
    for key in keys:
        rows = bins[key]
        rng.shuffle(rows)
        take = 0
        for row in rows:
            k = (row["game_id"], row["seat"], row["round"])
            if k in used: continue
            selected.append(row); used.add(k); take += 1
            if take >= per: break
    if len(selected) < n:
        rest = [r for rows in bins.values() for r in rows
                if (r["game_id"], r["seat"], r["round"]) not in used]
        rng.shuffle(rest)
        selected.extend(rest[:n-len(selected)])
    if len(selected) > n:
        rng.shuffle(selected); selected = selected[:n]
    return selected


def _reference_keys(selected: list[dict], n_independent: int, n_terminal: int,
                    seed: int) -> tuple[set[tuple[int,int,int]], set[tuple[int,int,int]]]:
    import numpy as np
    rng = np.random.default_rng(seed)
    key = lambda r: (int(r["game_id"]), int(r["seat"]), int(r["round"]))
    independent: set[tuple[int,int,int]] = set()
    terminal: set[tuple[int,int,int]] = set()
    if len(selected) >= 60:
        family = lambda c: ("BUILD" if c == 0 else "DOWNGRADE" if c == 16 else
                            "LIGHTNING" if c == 17 else "UPGRADE" if 1 <= c <= 15 else "OTHER")
        quotas = {"BUILD": 2, "DOWNGRADE": 2, "LIGHTNING": 2, "UPGRADE": 1, "OTHER": 1}
        for seat in (0, 1):
            for fam, q in quotas.items():
                pool = [r for r in selected if int(r["seat"]) == seat
                        and family(int(r["actual_class"])) == fam]
                rng.shuffle(pool)
                independent.update(key(r) for r in pool[:q])
        terminal_wants = ((0, "BUILD"), (1, "DOWNGRADE"), (0, "LIGHTNING"), (1, "UPGRADE"))
        for seat, fam in terminal_wants[:n_terminal]:
            pool = [r for r in selected if int(r["seat"]) == seat
                    and family(int(r["actual_class"])) == fam and key(r) not in terminal]
            if pool:
                terminal.add(key(pool[int(rng.integers(len(pool)))]))
    if len(independent) < n_independent:
        rest = [r for r in selected if key(r) not in independent]
        rng.shuffle(rest); independent.update(key(r) for r in rest[:n_independent-len(independent)])
    if len(terminal) < n_terminal:
        rest = [r for r in selected if key(r) not in terminal]
        rng.shuffle(rest); terminal.update(key(r) for r in rest[:n_terminal-len(terminal)])
    return set(sorted(independent)[:n_independent]), set(sorted(terminal)[:n_terminal])


def _summarize(rows: list[dict]) -> dict:
    import numpy as np
    out = {"n": len(rows), "by_actual_class": {}, "horizons": {}, "root_errors_max": 0.0,
           "root_position_decoder_match": {"n": 0, "mismatch": 0, "mismatch_examples": []},
           "timing_task_sum_s": float(sum(r["timing_s"] for r in rows)),
           "sample_timing_median_s": float(np.median([r["timing_s"] for r in rows])) if rows else None,
           "root_pair_comparisons": {}, "timing_by_horizon": {}}
    groups = defaultdict(list)
    pair_groups = defaultdict(list)
    timings = defaultdict(list)
    pos_by_cls = Counter()
    root_pos_by_cls = Counter()
    for r in rows:
        groups[str(r["sample"]["actual_class"])].append(r)
        out["root_errors_max"] = max(out["root_errors_max"], r["root"]["logp_old_abs_error"])
        out["root_position_decoder_match"]["n"] += 1
        if not r["root"]["actual_position_match"]:
            out["root_position_decoder_match"]["mismatch"] += 1
            out["root_position_decoder_match"]["mismatch_examples"].append({
                "game_id": r["sample"]["game_id"], "seat": r["sample"]["seat"],
                "round": r["sample"]["round"], "class": r["sample"]["actual_class"],
                "actual": r["root"]["actual_tokens"], "decoder": r["root"]["decoder_tokens"]})
        br = r["branches"]
        # Deduplicate identical root operations before counting distinct action pairs
        # or cost. Their probabilities remain duplicated in the π baseline mean.
        seen_ops = set()
        for tag, branch in br.items():
            op_key = tuple(tuple(int(v) for v in op) for op in branch["root_tokens"])
            if op_key in seen_ops: continue
            seen_ops.add(op_key)
            shared = branch["shared"]
            for h, sec in shared.get("horizon_time_s", {}).items():
                timings[str(h)].append(float(sec))
            for cls, ms in shared.get("pos_ms_by_class", {}).items():
                pos_by_cls[cls] += float(ms)
            if tag in r.get("root_decode_time_s", {}):
                root_pos_by_cls[str(branch["root_class"])] += 1000.0 * float(r["root_decode_time_s"][tag])
        names = ["actual", "hold", "pi0", "pi1"]
        seen_pairs = set()
        for left in ["actual"]:
            for right in ("hold", "pi0", "pi1"):
                if right not in br: continue
                op_l = tuple(tuple(int(v) for v in op) for op in br[left]["root_tokens"])
                op_r = tuple(tuple(int(v) for v in op) for op in br[right]["root_tokens"])
                if op_l == op_r: continue
                pair_key = (op_l, op_r)
                if pair_key in seen_pairs: continue
                seen_pairs.add(pair_key)
                cls_l, cls_r = br[left]["root_class"], br[right]["root_class"]
                pair_name = f"{_class_label(cls_l)} vs {_class_label(cls_r)}"
                ql = br[left]["shared"]["scores"]
                qr = br[right]["shared"]["scores"]
                diffs = {str(h): float(ql[f"h{h}"] - qr[f"h{h}"]) for h in (16, 32, 128)}
                independent_diff = None
                if (br[left].get("independent") is not None
                        and br[right].get("independent") is not None):
                    independent_diff = float(br[left]["independent"]["scores"]["h128"]
                                             - br[right]["independent"]["scores"]["h128"])
                pair_groups[pair_name].append({"diffs": diffs, "independent_h128": independent_diff})
    for cls, rr in groups.items():
        out["by_actual_class"][cls] = {
            "label": _class_label(int(cls)), "n": len(rr),
            "mean_gae": float(np.mean([x["sample"]["gae"] for x in rr])),
            **{f"mean_a_cf_pi_h{h}": float(np.mean([x["scores"][str(h)]["a_cf_pi"] for x in rr]))
               for h in (16, 32, 128)},
            **{f"mean_a_actual_hold_h{h}": float(np.mean([
                x["scores"][str(h)]["a_actual_hold_diagnostic"] for x in rr])) for h in (16, 32, 128)},
        }
    for h in (16, 32, 128):
        diffs = np.asarray([r["scores"][str(h)]["a_cf_pi"] for r in rows], dtype=np.float64)
        gae = np.asarray([r["sample"]["gae"] for r in rows], dtype=np.float64)
        out["horizons"][str(h)] = {"cf_adv_mean": float(diffs.mean()),
                                     "cf_adv_std": float(diffs.std()),
                                     "cf_adv_median": float(np.median(diffs)),
                                     "gae_cf_pearson": float(np.corrcoef(gae, diffs)[0, 1])
                                     if np.std(gae) > 0 and np.std(diffs) > 0 else None,
                                     "gae_cf_sign_agreement": float(np.mean(np.sign(gae) == np.sign(diffs)))}
    for h, ref in ((16, 128), (32, 128)):
        pairs = [(r["scores"][str(h)]["a_cf_pi"], r["scores"][str(ref)]["a_cf_pi"]) for r in rows]
        err = np.asarray([a-b for a,b in pairs], dtype=np.float64)
        qualified = [(a,b) for a,b in pairs if abs(b) >= 0.5]
        out["horizons"][f"h{h}_vs_h{ref}"] = {
            "mae_adv_error": float(np.mean(np.abs(err))), "rmse_adv_error": float(np.sqrt(np.mean(err**2))),
            "sign_agreement_all": float(np.mean([np.sign(a) == np.sign(b) for a,b in pairs])),
            "n_ref_abs_ge_0_5": len(qualified),
            "sign_agreement_ref_abs_ge_0_5": (float(np.mean([np.sign(a)==np.sign(b) for a,b in qualified]))
                                                if qualified else None)}
    for name, pp in pair_groups.items():
        rec = {"n_distinct_pairs": len(pp), "by_horizon": {}}
        for h in (16, 32, 128):
            vals = np.asarray([p["diffs"][str(h)] for p in pp], dtype=np.float64)
            rec["by_horizon"][str(h)] = {"mean_delta_hp": float(vals.mean()),
                                          "non_tie_abs_ge_0_5": int(np.count_nonzero(np.abs(vals) >= 0.5)),
                                          "positive": int(np.count_nonzero(vals >= 0.5)),
                                          "negative": int(np.count_nonzero(vals <= -0.5)),
                                          "near_tie": int(np.count_nonzero(np.abs(vals) < 0.5))}
        for h in (16, 32):
            qualified = [p for p in pp if abs(p["diffs"]["128"]) >= 0.5]
            rec[f"h{h}_vs_h128"] = {
                "mae_delta_error": float(np.mean([abs(p["diffs"][str(h)]-p["diffs"]["128"]) for p in pp])),
                "sign_agreement_ref_abs_ge_0_5": (float(np.mean([
                    np.sign(p["diffs"][str(h)]) == np.sign(p["diffs"]["128"]) for p in qualified]))
                    if qualified else None),
                "n_ref_non_tie": len(qualified)}
        independent = [p for p in pp if p["independent_h128"] is not None]
        rec["shared_vs_independent_h128"] = {
            "n": len(independent),
            "sign_agreement": (float(np.mean([np.sign(p["diffs"]["128"]) == np.sign(p["independent_h128"])
                                                for p in independent])) if independent else None),
            "mean_abs_delta_difference": (float(np.mean([abs(p["diffs"]["128"]-p["independent_h128"])
                                                           for p in independent])) if independent else None)}
        out["root_pair_comparisons"][name] = rec
    for h, samples in timings.items():
        arr = np.asarray(samples, dtype=np.float64)
        out["timing_by_horizon"][h] = {"n_branch_prefixes": len(arr),
                                        "sum_s": float(arr.sum()), "median_s": float(np.median(arr)),
                                        "p95_s": float(np.quantile(arr, 0.95))}
    out["continuation_position_ms_by_class"] = {str(k): float(v) for k,v in pos_by_cls.items()}
    out["root_candidate_position_ms_by_class"] = {str(k): float(v) for k,v in root_pos_by_cls.items()}
    independent = [r for r in rows if r["independent_h128"] is not None]
    if independent:
        out["shared_vs_independent_h128"] = {
            "n": len(independent),
            "sign_agreement": float(np.mean([
                np.sign(r["scores"]["128"]["a_cf_pi"]) == np.sign(r["independent_h128"]["a_cf_pi"])
                for r in independent])),
            "mean_abs_difference": float(np.mean([
                abs(r["scores"]["128"]["a_cf_pi"] - r["independent_h128"]["a_cf_pi"])
                for r in independent]))}
        qualified = [r for r in independent if abs(r["scores"]["128"]["a_cf_pi"]) >= 0.5]
        stable = [r for r in qualified if np.sign(r["scores"]["128"]["a_cf_pi"])
                  == np.sign(r["independent_h128"]["a_cf_pi"])]
        game_counts = Counter(int(r["sample"]["game_id"]) for r in qualified)
        game_stable = Counter(int(r["sample"]["game_id"]) for r in stable)
        out["stable_large_reference"] = {
            "criterion": "shared H128 |A_cf_pi|>=0.5 and same sign under second independent-but-paired H128 group",
            "n_reference_points": len(independent), "n_shared_non_tie": len(qualified),
            "n_stable": len(stable), "stable_fraction_of_non_ties": (len(stable)/len(qualified) if qualified else None),
            "games_with_qualified_points": len(game_counts),
            "games_with_any_stable_point": len(game_stable),
            "by_game": {str(g): {"n_non_tie": game_counts[g], "n_stable": game_stable.get(g, 0)}
                        for g in sorted(game_counts)},
            "by_seat": {str(s): {"n_non_tie": sum(1 for r in qualified if int(r["sample"]["seat"])==s),
                                  "n_stable": sum(1 for r in stable if int(r["sample"]["seat"])==s)}
                        for s in (0,1)}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--rpls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--independent-n", type=int, default=16)
    ap.add_argument("--terminal-n", type=int, default=4)
    args = ap.parse_args()
    _score_math_self_check()
    print("[self-check] Q cutoff discounts and terminal/no-bootstrap semantics passed", flush=True)
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _set_replay_position_config()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    meta, all_tasks = _values_and_gae(args.ckpt, args.buffer)
    selected = _select(all_tasks, args.n, args.seed)
    independent_keys, terminal_keys = _reference_keys(selected, args.independent_n,
                                                       args.terminal_n, args.seed + 1)
    for task in selected:
        key = (int(task["game_id"]), int(task["seat"]), int(task["round"]))
        task["independent_ref"] = key in independent_keys
        task["terminal_ref"] = key in terminal_keys
    print(f"[probe] buffer rows={meta['n']} selected={len(selected)} workers={args.workers}; "
          f"T=1 π baseline K=2, HOLD diagnostic excluded from baseline; horizons=16/32/128",
          flush=True)
    print(f"[probe] collect input is fresh iter100 self-play, checkpoint C013 iter0100; "
          f"position: build/lightning=s1hp H32, upgrade/downgrade=catalog, catalog tie=first",
          flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_initialize,
                             initargs=(args.ckpt, args.rpls)) as pool:
        futs = {pool.submit(_task, t): t for t in selected}
        for done_n, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            rows.append(row)
            print(f"[probe] {done_n}/{len(selected)} gid={row['sample']['game_id']} "
                  f"p={row['sample']['seat']} r={row['sample']['round']} "
                  f"cls={row['sample']['actual_class']} elapsed={row['timing_s']:.2f}s",
                  flush=True)
    rows.sort(key=lambda r: (r["sample"]["game_id"], r["sample"]["seat"], r["sample"]["round"]))
    summary = {"checkpoint": args.ckpt, "buffer": args.buffer, "rpls": args.rpls,
               "sample_protocol": "real C++ replay; exact buffer row join; frozen hybrid actor T=1; "
                                 "HOLD diagnostic excluded from policy baseline",
               "position": {"build": "s1hp", "lightning": "s1hp", "upgrade": "catalog",
                            "downgrade": "catalog", "s1hp_H": 32, "catalog_tie": "first"},
               "collect_is_fresh_iter100": True, "n_buffer_rows": meta["n"],
               "gae_and_value": {k:v for k,v in meta.items() if k not in ("macro",)},
               "workers": args.workers, "wall_s": time.perf_counter()-started,
               "stats": _summarize(rows)}
    (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[summary] " + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"[probe] rows -> {out / 'rows.json'}; summary -> {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
