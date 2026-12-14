"""Full-legal, per-decision flat rollout position search for PPO's chosen class.

The class policy has already sampled a class.  This module only compares legal
operations within that class; it never inserts HOLD or changes PPO log-probability.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
_LEAF: dict[str, Any] = {}
_CRITIC: dict[str, Any] = {}
_POSITION_PRIOR: dict[str, Any] = {}
_STATS = {"calls": 0, "candidates": 0, "quiet": 0, "random": 0,
          "prior": 0, "sim_rounds": 0, "wall_s": 0.0}


def _leaf_context():
    """Load only M48's value network, with the deployed tanh/terminal semantics."""
    if _LEAF:
        return _LEAF
    import torch
    from my_ai.network import create_model, model_kwargs_from_ckpt
    from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy
    from my_ai.az_intent.ppo_v3_collect import default_feat

    path = Path(os.environ.get("AZAI_PPO_V3_ADAPTIVE_LEAF_CKPT",
                               "checkpoints/posnet_A_k5_m32.pt"))
    if not path.is_absolute():
        path = ROOT / path
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "value_state" not in ckpt:
        raise ValueError(f"adaptive_flat requires a three-network value_state: {path}")
    kw = model_kwargs_from_ckpt(ckpt)
    kw.update(no_bn=bool(ckpt.get("value_no_bn", False)),
              gn=bool(ckpt.get("value_gn", False)),
              gn_groups=int(ckpt.get("value_gn_groups", 8)),
              value_pool=str(ckpt.get("value_value_pool", kw.get("value_pool", "gap"))))
    vm = create_model(**kw)
    vm.load_state_dict(ckpt["value_state"])
    vm.eval()
    leaf = FlatRolloutGreedy.__new__(FlatRolloutGreedy)
    leaf.critic_leaf = None
    leaf.value_tanh = True
    leaf.value_batch = 64
    leaf.eval_mode = "net"
    leaf.leaf_coin_alpha = 0.0
    leaf.leaf_ant_k = 0.0
    leaf.leaf_hp_k = 0.0
    _LEAF.update(model=vm, feature=default_feat(), evaluator=leaf)
    return _LEAF


def _critic_context():
    """Load E3's small critic with the existing leaf-HP semantics."""
    if _CRITIC:
        return _CRITIC["evaluator"]
    from my_ai.az_intent.critic_leaf import load_critic_leaf
    from my_ai.az_intent.ppo_v3_collect import default_feat

    ckpt = os.environ.get("AZAI_PPO_V3_ADAPTIVE_CRITIC_CKPT",
                          "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")
    critic = load_critic_leaf(ckpt=ckpt, feature_extractor=default_feat(),
                              batch_size=64)
    _CRITIC["evaluator"] = critic
    return critic


def _seed(game_seed: int, round_index: int, player: int, cls: int,
          op: Any, sample: int) -> int:
    identity = (game_seed, round_index, player, cls, int(op.op_type),
                int(op.arg0), int(op.arg1), sample)
    raw = ",".join(map(str, identity)).encode("ascii")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


def _budget(m: int) -> int:
    per_candidate = int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_B_PER_CAND", "8"))
    absolute = int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_B_CAP", "1024"))
    max_random = min(absolute, 49152 // 16 - m)
    if per_candidate < 2 or max_random < 2 * m:
        raise ValueError(f"adaptive_flat budget cannot provide two random visits: m={m}, "
                         f"per_candidate={per_candidate}, cap={absolute}")
    return min(per_candidate * m, max_random)


def _quiet_topk_budget(m: int, k: int, mode: str) -> int:
    """Random rollout budget after quiet screening (mode: full|short)."""
    per_candidate = int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_B_PER_CAND", "8"))
    absolute = int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_B_CAP", "1024"))
    max_random = min(absolute, 49152 // 16 - m)
    scale = m if mode == "full" else k
    budget = min(per_candidate * scale, max_random)
    if budget < 2 * k:
        raise ValueError(f"quiet top-k budget cannot provide two random visits: "
                         f"m={m}, k={k}, mode={mode}, budget={budget}")
    return budget


def _best(scores: np.ndarray, ops: list[Any]) -> int:
    return min(range(len(ops)), key=lambda i: (-float(scores[i]),
               int(ops[i].op_type), int(ops[i].arg0), int(ops[i].arg1)))


def _position_prior(state: Any, player: int, cls: int,
                    candidates: list[Any]) -> np.ndarray | None:
    """Return relative HP priors for direct-cell classes supported by training."""
    raw = os.environ.get("AZAI_PPO_V3_ADAPTIVE_PRIOR_CKPT", "").strip()
    if not raw or int(cls) not in (0, 17):
        return None
    import torch
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.train_pos_rng import make_small_posnet

    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    key = str(path.resolve())
    ctx = _POSITION_PRIOR.get(key)
    if ctx is None:
        blob = torch.load(key, map_location="cpu", weights_only=False)
        if blob.get("format") != "adaptive_position_distill/1" or blob.get("target") != "q":
            raise ValueError(f"adaptive position prior needs Q-distilled checkpoint: {path}")
        spec = dict(blob["spec"])
        if (spec.get("in_ch"), spec.get("ch"), spec.get("n_conv"),
                spec.get("n_out"), spec.get("dropout")) != (28, 32, 6, 24, 0.0):
            raise ValueError(f"unsupported adaptive prior architecture in {path}: {spec}")
        model = make_small_posnet(**spec)
        model.load_state_dict(blob["model_state"], strict=True)
        model.eval().requires_grad_(False)
        ctx = {"model": model, "temperature": float(blob.get("q_temperature", 0.25)),
               "feature": default_feat()}
        _POSITION_PRIOR[key] = ctx
        import sys
        print(f"[adaptive_prior] loaded {key} target=q temperature="
              f"{ctx['temperature']:g} classes=0,17", file=sys.stderr, flush=True)
    obs = ctx["feature"].encode_observation(state, int(player),
                                            np.zeros(96, dtype=np.float32))
    board = np.asarray(obs["board"], dtype=np.float32)
    with torch.no_grad():
        maps = ctx["model"](torch.from_numpy(board)[None])["action_map"][0, int(cls)].numpy()
    scores = []
    for op in candidates:
        x, y = int(op.arg0), int(op.arg1)
        if not (0 <= x < 19 and 0 <= y < 19):
            raise ValueError(f"class {cls} prior cannot map operation to a cell: {op}")
        scores.append(float(maps[x, y]))
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ValueError("adaptive position prior produced invalid candidate scores")
    return (scores - scores.mean()) * ctx["temperature"]


def select(state: Any, player: int, cls: int, *, game_seed: int,
           candidates: list[Any], simulate=None, evaluate=None,
           return_detail: bool = False, uniform_flat: bool = False,
           uniform_budget: bool = False, prior_scores=None):
    """Choose one legal operation; optional callbacks support deterministic tests.

    `simulate(op, sample)` returns a leaf state.  Sample 0 supplies the quiet
    initial leaf when no `prior_scores` are passed; positive samples are random
    opponent rollouts.  `evaluate(states, player)` returns leaf values in M48
    tanh units.
    """
    if not candidates:
        raise ValueError("adaptive_flat received no legal candidates")
    if len(candidates) == 1:
        return (candidates[0], {"candidates": 1, "random": 0}) if return_detail else candidates[0]

    from SDK.utils.constants import HIGHLAND_CELLS
    from my_ai.az_intent.ppo_v3_pos import _flatroll_opp_action, _flatroll_prob

    t0 = time.perf_counter()
    m, pl = len(candidates), int(player)
    original_ids = list(range(m))
    round_index = int(state.round_index)
    quiet_topk = int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK", "0"))
    quiet_budget_mode = os.environ.get("AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK_BUDGET", "full").strip().lower()
    if quiet_topk < 0 or quiet_budget_mode not in ("full", "short"):
        raise ValueError("quiet top-k must be nonnegative and budget mode full|short")
    quiet_topk = min(quiet_topk, m)
    screening = quiet_topk > 0 and not uniform_flat and not uniform_budget and m > quiet_topk
    b = (_quiet_topk_budget(m, quiet_topk, quiet_budget_mode) if screening
         else _budget(m) if not uniform_flat else 0)
    beta = float(os.environ.get("AZAI_PPO_V3_ADAPTIVE_BETA", "0.5"))
    if beta < 0 or not math.isfinite(beta):
        raise ValueError(f"adaptive_flat beta must be finite and nonnegative: {beta}")
    eval_batch = int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH", "1"))
    if not 1 <= eval_batch <= 64:
        raise ValueError("adaptive_flat eval batch must be in [1, 64]")
    leaf_source = os.environ.get("AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE", "legacy").strip().lower()
    if leaf_source not in ("legacy", "critic"):
        raise ValueError(f"adaptive_flat leaf source must be legacy or critic: {leaf_source}")
    bases = []
    for op in candidates:
        base = state.clone()
        base.apply_operation_list(pl, [op])
        # After P1 acts, the real game finishes this round before the next turn.
        if pl == 1 and not base.terminal:
            base.advance_round()
        bases.append(base)
    cells = {0: list(HIGHLAND_CELLS[0]), 1: list(HIGHLAND_CELLS[1])}
    rounds = 0
    logical_rounds = 0
    prefix_on = simulate is None and os.environ.get("AZAI_PPO_V3_ADAPTIVE_PREFIX", "0") == "1"
    prefix_mode = os.environ.get("AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE", "full") if prefix_on else "off"
    if prefix_mode not in ("off", "full", "quiet"):
        raise ValueError(f"adaptive_flat prefix mode must be full or quiet: {prefix_mode}")
    prefix_depth = int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_PREFIX_DEPTH", "16")) if prefix_on else 0
    if not 0 <= prefix_depth <= 16:
        raise ValueError("adaptive_flat prefix depth must be in [0, 16]")
    prefix_max_nodes = int(os.environ.get("AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES", "4096")) if prefix_on else 0
    if prefix_on and prefix_max_nodes < 1:
        raise ValueError("adaptive_flat prefix node cap must be positive")
    sparse_raw = os.environ.get("AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS", "").strip()
    sparse_rounds = tuple(sorted({int(x.strip()) - 1 for x in sparse_raw.split(",") if x.strip()})) if sparse_raw else ()
    if any(r < 0 or r >= 16 for r in sparse_rounds):
        raise ValueError("adaptive_flat sparse rounds must be 1-based within [1, 16]")
    sparse_both = os.environ.get("AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH", "0") == "1"
    if sparse_both and not sparse_rounds:
        raise ValueError("adaptive_flat sparse both requires sparse rounds")
    sparse_action_source = os.environ.get("AZAI_PPO_V3_ADAPTIVE_SPARSE_ACTION_SOURCE", "random").strip().lower()
    if sparse_action_source not in ("random", "ppo_stats"):
        raise ValueError(f"adaptive_flat sparse action source must be random|ppo_stats: {sparse_action_source}")
    sparse_mlp_select = os.environ.get("AZAI_PPO_V3_ADAPTIVE_SPARSE_MLP_SELECT", "sample").strip().lower()
    if sparse_action_source == "ppo_stats" and sparse_mlp_select not in ("sample", "top1"):
        raise ValueError(f"adaptive_flat sparse MLP select must be sample|top1: {sparse_mlp_select}")
    if sparse_action_source == "ppo_stats" and not sparse_rounds:
        raise ValueError("adaptive_flat sparse PPO-stats actions require sparse rounds")
    root_opp_prob_raw = os.environ.get("AZAI_PPO_V3_ADAPTIVE_SPARSE_ROOT_OPP_PROB", "").strip()
    root_opp_prob = float(root_opp_prob_raw) if root_opp_prob_raw else None
    if root_opp_prob is not None and (not math.isfinite(root_opp_prob) or not 0 <= root_opp_prob <= 1):
        raise ValueError("adaptive_flat sparse root opponent probability must be in [0, 1]")
    if sparse_rounds and prefix_on and prefix_mode != "full":
        raise ValueError("adaptive_flat sparse prefix supports full mode only")
    # Root i is the state after candidate i.  Child ids are unique across all
    # candidates, so (parent id, opponent action) is an exact path key.
    nodes = list(bases) if prefix_on else []
    edges: dict[tuple[Any, ...], int] = {}
    sparse_edge_rounds: dict[int, int] = {}
    prefix_hits = 0
    prefix_nodes = 0
    sparse_ops = [0, 0]
    sparse_cls_counts = [[0] * 24, [0] * 24]

    def sparse_action(st, side: int, rng, p: float, sample: int):
        if not sample:
            return None
        if sparse_action_source == "random":
            return _flatroll_opp_action(st, side, rng, p, cells)
        if float(rng.random()) >= p:
            return None
        from my_ai.az_intent.adaptive_rollout_policy import choose_action
        action, cls_id = choose_action(st, side, rng, select_mode=sparse_mlp_select)
        sparse_cls_counts[side][cls_id] += 1
        return action

    def sparse_step(cur, sim, phase: str, side: int, action, advances: int):
        """One cached action edge; a P1 edge also spans the following idle rounds."""
        nonlocal rounds, logical_rounds, prefix_hits, prefix_nodes
        st = nodes[cur] if cur is not None else sim
        key = None
        if cur is not None:
            token = None if action is None else (int(action.op_type), int(action.arg0), int(action.arg1))
            key = (cur, phase, token)
            child = edges.get(key)
            if child is not None:
                prefix_hits += 1
                logical_rounds += sparse_edge_rounds[child]
                return child, None
            sim = st.clone() if action is not None or advances else st
        if action is not None:
            try:
                sim.apply_operation_list(side, [action])
            except Exception:  # Same fail-as-HOLD behavior as the ordinary simulator.
                pass
        n_advanced = 0
        for _ in range(advances):
            if sim.terminal:
                break
            sim.advance_round()
            n_advanced += 1
        rounds += n_advanced
        logical_rounds += n_advanced
        if key is not None and prefix_nodes < prefix_max_nodes:
            child = len(nodes)
            nodes.append(sim)
            edges[key] = child
            sparse_edge_rounds[child] = n_advanced
            prefix_nodes += 1
            return child, None
        return None, sim

    def sparse_sim(op_index: int, sample: int):
        nonlocal rounds, logical_rounds
        sim = None if prefix_on else bases[op_index].clone()
        cur = original_ids[op_index] if prefix_on else None
        rng = np.random.default_rng(_seed(game_seed, round_index, pl, cls,
                                          candidates[op_index], sample))
        first = sparse_rounds[0]
        if first:
            cur, sim = sparse_step(cur, sim, "prelude", 0, None, first)
        for j, r in enumerate(sparse_rounds):
            st = nodes[cur] if cur is not None else sim
            if st.terminal:
                break
            next_r = sparse_rounds[j + 1] if j + 1 < len(sparse_rounds) else 16
            p = _flatroll_prob(r)
            if sparse_both:
                # The root candidate already supplied P0's move in round 1.
                if not (pl == 0 and r == 0):
                    a0 = sparse_action(st, 0, rng, p, sample)
                    sparse_ops[0] += int(a0 is not None)
                    cur, sim = sparse_step(cur, sim, "p0", 0, a0, 0)
                st = nodes[cur] if cur is not None else sim
                if st.terminal:
                    break
                # P0 already played the root candidate in the first rollout
                # round, so only P1 has a random-action gate there.  An
                # optional override can match the old one-opponent budget.
                p1 = root_opp_prob if pl == 0 and r == 0 and root_opp_prob is not None else p
                a1 = sparse_action(st, 1, rng, p1, sample)
                sparse_ops[1] += int(a1 is not None)
                cur, sim = sparse_step(cur, sim, "p1", 1, a1, next_r - r)
            else:
                side = 1 - pl
                action = sparse_action(st, side, rng, p, sample)
                sparse_ops[side] += int(action is not None)
                cur, sim = sparse_step(cur, sim, "single", side, action, next_r - r)
        return nodes[cur] if cur is not None else sim

    def default_sim(op_index: int, sample: int):
        nonlocal rounds, logical_rounds, prefix_hits, prefix_nodes
        sim = None if prefix_on else bases[op_index].clone()
        cur = original_ids[op_index] if prefix_on else None
        rng = np.random.default_rng(_seed(game_seed, round_index, pl, cls,
                                          candidates[op_index], sample))
        for r in range(16):
            st = nodes[cur] if cur is not None else sim
            if st.terminal:
                break
            a = None
            if sample != 0:
                a = _flatroll_opp_action(st, 1 - pl, rng, _flatroll_prob(r), cells)
            logical_rounds += 1
            parent = cur
            key = None
            if parent is not None:
                if r < prefix_depth:
                    token = None if a is None else (int(a.op_type), int(a.arg0), int(a.arg1))
                    key = (parent, token)
                    child = edges.get(key)
                    if child is not None:
                        prefix_hits += 1
                        cur = child
                        continue
                sim = st.clone()
                cur = None
            if a is not None:
                try:
                    sim.apply_operation_list(1 - pl, [a])
                except Exception:  # Random opponent can propose an unaffordable action.
                    pass
            sim.advance_round()
            rounds += 1
            # A random action is usually a nearly unique branch.  In quiet
            # mode, cache only the shared no-op run and then simulate in place.
            if (key is not None and prefix_nodes < prefix_max_nodes
                    and (prefix_mode == "full" or a is None)):
                cur = len(nodes)
                nodes.append(sim)
                edges[key] = cur
                prefix_nodes += 1
        return nodes[cur] if cur is not None else sim

    def default_eval(leaves):
        if leaf_source == "critic":
            return _critic_context().values(leaves, pl, root_round=round_index)
        ctx = _leaf_context()
        return ctx["evaluator"]._leaf_values_with(ctx["model"], ctx["feature"], leaves, pl)

    get_leaf = (sparse_sim if sparse_rounds else default_sim) if simulate is None else lambda i, k: simulate(candidates[i], k)
    eval_calls = 0
    eval_leaves = 0

    def get_values(leaves):
        nonlocal eval_calls, eval_leaves
        eval_calls += 1
        eval_leaves += len(leaves)
        return default_eval(leaves) if evaluate is None else evaluate(leaves, pl)
    if uniform_flat:
        # High-budget reference: full legal set, equal random rollouts per
        # candidate, no quiet sample.  Same simulator and leaf as adaptive.
        n = min(64, max(1, 49152 // (16 * m)))
        q = np.empty(m, dtype=np.float64)
        for ci in range(m):
            vals = np.asarray(get_values([get_leaf(ci, k) for k in range(1, n + 1)]),
                              dtype=np.float64)
            if vals.shape != (n,) or not np.all(np.isfinite(vals)):
                raise ValueError("uniform_flat leaf values invalid")
            q[ci] = float(vals.mean())
        i = _best(q, candidates)
        elapsed = time.perf_counter() - t0
        detail = {"candidates": m, "random": n * m, "random_visits": [n] * m,
                  "q": q.tolist(), "selected": i, "sim_rounds": rounds,
                  "logical_rounds": logical_rounds, "prefix_mode": prefix_mode,
                  "prefix_depth": prefix_depth,
                  "prefix_hits": prefix_hits,
                  "prefix_nodes": prefix_nodes, "sparse_rounds": [r + 1 for r in sparse_rounds],
                  "sparse_both": sparse_both, "sparse_ops": sparse_ops[:],
                  "sparse_root_opp_prob": root_opp_prob,
                  "sparse_action_source": sparse_action_source,
                  "sparse_mlp_select": sparse_mlp_select if sparse_action_source == "ppo_stats" else None,
                  "sparse_cls_counts": sparse_cls_counts,
                  "eval_batch": eval_batch, "eval_calls": eval_calls,
                  "eval_leaves": eval_leaves, "wall_s": elapsed}
        return (candidates[i], detail) if return_detail else candidates[i]
    if uniform_budget:
        quiet = np.asarray(get_values([get_leaf(i, 0) for i in range(m)]), dtype=np.float64)
        total = quiet.copy()
        visits = np.ones(m, dtype=np.int64)
        for k in range(1, b // m + 2):
            indices = [i for i in range(m) if (k - 1) * m + i < b]
            if not indices:
                break
            vals = np.asarray(get_values([get_leaf(i, k) for i in indices]), dtype=np.float64)
            if vals.shape != (len(indices),) or not np.all(np.isfinite(vals)):
                raise ValueError("uniform_budget leaf values invalid")
            total[indices] += vals
            visits[indices] += 1
        q = total / visits
        i = _best(q, candidates)
        elapsed = time.perf_counter() - t0
        detail = {"candidates": m, "random": b, "quiet": quiet.tolist(),
                  "random_visits": (visits - 1).tolist(), "q": q.tolist(),
                  "selected": i, "sim_rounds": rounds,
                  "logical_rounds": logical_rounds, "prefix_mode": prefix_mode,
                  "prefix_depth": prefix_depth,
                  "prefix_hits": prefix_hits,
                  "prefix_nodes": prefix_nodes, "sparse_rounds": [r + 1 for r in sparse_rounds],
                  "sparse_both": sparse_both, "sparse_ops": sparse_ops[:],
                  "sparse_root_opp_prob": root_opp_prob,
                  "sparse_action_source": sparse_action_source,
                  "sparse_mlp_select": sparse_mlp_select if sparse_action_source == "ppo_stats" else None,
                  "sparse_cls_counts": sparse_cls_counts,
                  "eval_batch": eval_batch, "eval_calls": eval_calls,
                  "eval_leaves": eval_leaves, "wall_s": elapsed}
        return (candidates[i], detail) if return_detail else candidates[i]
    if prior_scores is None:
        initial = np.asarray(get_values([get_leaf(i, 0) for i in range(m)]), dtype=np.float64)
        initial_source = "quiet_leaf"
    else:
        initial = np.asarray(prior_scores, dtype=np.float64)
        initial_source = "position_prior"
    if initial.shape != (m,) or not np.all(np.isfinite(initial)):
        raise ValueError(f"adaptive_flat {initial_source} values invalid")
    original_candidates = candidates
    original_m = m
    original_initial = initial
    original_ids = list(range(m))
    if screening:
        quiet_order = sorted(range(m), key=lambda j: (-float(initial[j]),
                              int(candidates[j].op_type), int(candidates[j].arg0),
                              int(candidates[j].arg1)))
        original_ids = quiet_order[:quiet_topk]
        candidates = [original_candidates[j] for j in original_ids]
        bases = [bases[j] for j in original_ids]
        initial = initial[original_ids]
        m = len(candidates)
    total = np.zeros(m, dtype=np.float64)
    visits = np.zeros(m, dtype=np.int64)
    total += initial
    visits += 1

    rank_diag = os.environ.get("AZAI_PPO_V3_ADAPTIVE_RANK_TRACE", "0") == "1"
    rollout_trace_dir = os.environ.get("AZAI_PPO_V3_ADAPTIVE_ROLLOUT_LOG_DIR", "").strip()
    rollout_trace = [] if rollout_trace_dir else None
    rank_rows = [] if rank_diag and return_detail else None
    prev_order = None
    last_top1_change = 0
    last_top3_change = 0
    last_full_change = 0
    top1_changes = []

    def rank_snapshot():
        nonlocal prev_order, last_top1_change, last_top3_change, last_full_change
        if not rank_diag:
            return
        now = total / visits
        order = tuple(sorted(range(m), key=lambda j: (-float(now[j]),
                            int(candidates[j].op_type), int(candidates[j].arg0),
                            int(candidates[j].arg1))))
        random_done = int(visits.sum()) - m
        top3 = tuple(sorted(order[:3]))
        if prev_order is not None:
            if order[0] != prev_order[0]:
                last_top1_change = random_done
                top1_changes.append([random_done, int(order[0])])
            if top3 != tuple(sorted(prev_order[:3])):
                last_top3_change = random_done
            if order != prev_order:
                last_full_change = random_done
        prev_order = order
        if rank_rows is not None:
            rank_rows.append({"random_done": random_done, "top1": int(order[0]),
                              "top3": list(top3), "rank": list(order),
                              "q_gap": float(now[order[0]] - now[order[1]])})

    rank_snapshot()  # Quiet first evaluation for every candidate.

    # Guaranteed random visits: deterministic candidate and sample order.
    leaves = [get_leaf(i, k) for k in (1, 2) for i in range(m)]
    warm = np.asarray(get_values(leaves), dtype=np.float64)
    if warm.shape != (2 * m,) or not np.all(np.isfinite(warm)):
        raise ValueError("adaptive_flat warmup leaf values invalid")
    if rollout_trace is not None:
        for sample in (1, 2):
            offset = (sample - 1) * m
            for candidate_index in range(m):
                rollout_trace.append({
                    "candidate": candidate_index,
                    "sample": sample,
                    "stage": "guaranteed_visit",
                    "score": float(warm[offset + candidate_index]),
                })
    total += warm[:m] + warm[m:]
    visits += 2
    rank_snapshot()  # Guaranteed two random visits per candidate.
    if eval_batch == 1:
        # Preserve the original sequential PUCT allocation exactly.
        for _ in range(b - 2 * m):
            q = total / visits
            t = int(visits.sum())
            u = q + beta * math.sqrt(t / (m + b)) / (1.0 + visits)
            i = _best(u, candidates)
            sample = int(visits[i])
            value = float(np.asarray(get_values([get_leaf(i, sample)]), dtype=np.float64)[0])
            if not math.isfinite(value):
                raise ValueError("adaptive_flat random leaf value invalid")
            if rollout_trace is not None:
                rollout_trace.append({"candidate": i, "sample": sample,
                                      "stage": "ucb", "score": value})
            total[i] += value
            visits[i] += 1
            rank_snapshot()
    else:
        remaining = b - 2 * m
        while remaining:
            indices = []
            leaves = []
            virtual_total = total.copy()
            virtual_visits = visits.copy()
            for _ in range(min(eval_batch, remaining)):
                q_virtual = virtual_total / virtual_visits
                t = int(virtual_visits.sum())
                u = q_virtual + beta * math.sqrt(t / (m + b)) / (1.0 + virtual_visits)
                i = _best(u, candidates)
                sample = int(virtual_visits[i])
                indices.append(i)
                leaves.append(get_leaf(i, sample))
                # A pending evaluation adds one virtual visit at the current
                # mean, discouraging duplicate allocation without guessing
                # whether the not-yet-evaluated leaf will be good or bad.
                virtual_total[i] += q_virtual[i]
                virtual_visits[i] += 1
            values = np.asarray(get_values(leaves), dtype=np.float64)
            if values.shape != (len(indices),) or not np.all(np.isfinite(values)):
                raise ValueError("adaptive_flat batched leaf values invalid")
            for i, value in zip(indices, values):
                if rollout_trace is not None:
                    rollout_trace.append({"candidate": i,
                                          "sample": int(visits[i]),
                                          "stage": "ucb", "score": float(value)})
                total[i] += float(value)
                visits[i] += 1
            rank_snapshot()
            remaining -= len(indices)
    q = total / visits
    i = _best(q, candidates)
    elapsed = time.perf_counter() - t0
    if rollout_trace_dir:
        initial_order = sorted(range(original_m), key=lambda j: (-float(original_initial[j]),
                              int(original_candidates[j].op_type), int(original_candidates[j].arg0),
                              int(original_candidates[j].arg1)))
        active_order = sorted(range(m), key=lambda j: (-float(q[j]),
                              int(candidates[j].op_type), int(candidates[j].arg0),
                              int(candidates[j].arg1)))
        final_q = [None] * original_m
        all_visits = [0] * original_m
        for local, original_id in enumerate(original_ids):
            final_q[original_id] = float(q[local])
            all_visits[original_id] = int(visits[local])
        mapped_rollouts = []
        for item in rollout_trace:
            mapped = dict(item)
            mapped["active_candidate"] = int(item["candidate"])
            mapped["candidate"] = int(original_ids[int(item["candidate"])])
            mapped_rollouts.append(mapped)
        final_top1_original = int(original_ids[i])
        final_rank = {int(original_ids[local]): rank + 1
                      for rank, local in enumerate(active_order)}
        trace_row = {
            "seed": int(game_seed), "round": round_index, "side": pl,
            "cls": int(cls), "candidate_count": original_m, "active_candidate_count": m,
            "quiet_topk": quiet_topk if screening else 0,
            "quiet_budget_mode": quiet_budget_mode if screening else None,
            "active_original_ids": original_ids,
            "candidate_count": original_m, "random_budget": b,
            "batch": eval_batch, "beta": beta,
            "initial_source": initial_source,
            "candidates": [{"id": j, "op_type": int(op.op_type),
                            "arg0": int(op.arg0), "arg1": int(op.arg1)}
                           for j, op in enumerate(original_candidates)],
            "initial_scores": [float(x) for x in original_initial],
            "rollouts": mapped_rollouts,
            "final_q": final_q,
            "visits": all_visits,
            "initial_top1": int(initial_order[0]),
            "final_top1": final_top1_original,
            "final_top1_initial_rank": int(initial_order.index(final_top1_original) + 1),
            "final_top1_initial_score": float(original_initial[final_top1_original]),
            "initial_top1_final_rank": final_rank.get(int(initial_order[0])),
            "selected_q": float(q[i]), "wall_s": elapsed,
        }
        try:
            trace_dir = Path(rollout_trace_dir)
            if not trace_dir.is_absolute():
                trace_dir = ROOT / trace_dir
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_path = trace_dir / f"seed{int(game_seed)}_p{pl}.jsonl"
            with trace_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(trace_row, separators=(",", ":"),
                                    allow_nan=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            print(f"[adaptive_rollout_log] write failed seed={game_seed} "
                  f"side={pl} round={round_index}: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
    if rank_diag:
        payload = {"seed": int(game_seed), "round": round_index, "side": pl,
                   "cls": int(cls), "candidates": m, "random": b,
                   "batch": eval_batch, "source": sparse_action_source,
                   "both": sparse_both, "selected": i,
                   "last_top1_change": last_top1_change,
                   "last_top3_change": last_top3_change,
                   "last_full_change": last_full_change,
                   "top1_changes": top1_changes,
                   "q_gap": float(q[prev_order[0]] - q[prev_order[1]]),
                   "wall_s": elapsed}
        print("[adaptive_rank] " + json.dumps(payload, separators=(",", ":")),
              file=sys.stderr, flush=True)
    _STATS["calls"] += 1
    _STATS["candidates"] += m
    _STATS["quiet"] += m if initial_source == "quiet_leaf" else 0
    _STATS["prior"] += m if initial_source == "position_prior" else 0
    _STATS["random"] += b
    _STATS["sim_rounds"] += rounds
    _STATS["wall_s"] += elapsed
    full_q = [None] * original_m
    full_visits = [0] * original_m
    full_random_visits = [0] * original_m
    for local, original_id in enumerate(original_ids):
        full_q[original_id] = float(q[local])
        full_visits[original_id] = int(visits[local])
        full_random_visits[original_id] = int(visits[local] - 1)
    detail = {"candidates": original_m, "active_candidates": m, "random": b,
              "quiet_topk": quiet_topk if screening else 0,
              "quiet_budget_mode": quiet_budget_mode if screening else None,
              "active_original_ids": original_ids,
              "quiet": original_initial.tolist(),
              "initial_source": initial_source,
              "random_visits": full_random_visits, "visits": full_visits,
              "q": full_q, "selected": int(original_ids[i]), "sim_rounds": rounds,
              "logical_rounds": logical_rounds, "prefix_mode": prefix_mode,
              "prefix_depth": prefix_depth,
              "prefix_hits": prefix_hits,
              "prefix_nodes": prefix_nodes, "sparse_rounds": [r + 1 for r in sparse_rounds],
              "sparse_both": sparse_both, "sparse_ops": sparse_ops[:],
              "sparse_root_opp_prob": root_opp_prob,
              "sparse_action_source": sparse_action_source,
              "sparse_mlp_select": sparse_mlp_select if sparse_action_source == "ppo_stats" else None,
              "sparse_cls_counts": sparse_cls_counts,
              "eval_batch": eval_batch, "eval_calls": eval_calls,
              "eval_leaves": eval_leaves, "wall_s": elapsed}
    if rank_rows is not None:
        detail["rank_trace"] = rank_rows
    if os.environ.get("AZAI_PPO_V3_ADAPTIVE_TRACE", "") == "1":
        print(f"[adaptive_flat] p{pl} round={round_index} cls={cls} m={m} "
              f"B={b} beta={beta:g} best={i} Q={q[i]:+.4f} "
              f"visits={visits[i]} sim_rounds={rounds}/{logical_rounds} "
              f"prefix_hits={prefix_hits} prefix_nodes={prefix_nodes} wall_s={elapsed:.3f}",
              file=sys.stderr, flush=True)
    return (candidates[i], detail) if return_detail else candidates[i]
