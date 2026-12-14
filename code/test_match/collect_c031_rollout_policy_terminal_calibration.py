#!/usr/bin/env python3
"""Offline C031 calibration of M52 rollout ordering against C027 branches."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import MethodType

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c031_rollout_policy_terminal_calibration_20261210"
SOURCE_OUT = ROOT / "training_history" / "c002_runnerup_same_state_branch_20261209"
SALTS = (53, 59, 61)
CANDIDATES = ("stock", "menu_runner_up", "outside_menu")
ARMS = ("canonical_c002", "scheduled_random_both", "scheduled_ppo_both")
SCHEDULE = (0, 4, 8, 12)
ACTION_GATE_P = 0.6
BUILD_P = 0.7
CRITIC = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
POLICY = "checkpoints/ppo_cls_prior_statsmlp_distilled.pt"
CKPT = "training_history/ppo_v3_e3_long/iter0150.pt"
SOURCE_ROOT = ROOT / "match_results" / "ladder_logs" / "C002_M52_RU_15_22_J8_20261203"
for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game",
           ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import branch_c002_vs_runnerup as c027  # noqa: E402


def configure_env() -> None:
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "AZAI_LEAF_CRITIC_CKPT": CRITIC, "AZAI_LEAF_CRITIC_GAMMA": "0.99",
        "AZAI_LEAF_CRITIC_HP_SCALE": "1.0", "AZAI_TORCH_THREADS": "1",
        "AZAI_TRACE": "0", "AZAI_VERIFY": "0",
        "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_HORIZON": "16",
        "AZAI_FLAT_ROLLOUT_MODE": "random", "AZAI_FLAT_RANDOM_SIDE": "opponent",
        "AZAI_FLAT_PROB_MODE": "decay", "AZAI_FLAT_DECAY_C": "1.0",
        "AZAI_FLAT_DECAY_K": "3.0", "AZAI_FLAT_SHARE_PREFIX": "1",
        "AZAI_FLAT_UCB1_C": "0", "AZAI_FLAT_CLASS_LOGP_BONUS_HP": "0",
        "AZAI_FLAT_SPARSE_UCB": "0", "AZAI_C029_SNIPER_LEAF_BONUS_HP": "0",
        "AZAI_POSPIN_PPO_KPOS": "8", "AZAI_POSPIN_PPO_TOPK": "1",
        "AZAI_POSPIN_PPO_CKPT": CKPT,
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_MLP_CKPT": POLICY,
        # The C002 PPO-menu position path remains untouched; scheduled PPO uses
        # adaptive_rollout_policy's explicit uniform-legal operation sampler.
    })


def setup_bridge():
    configure_env()
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return c027._setup_bridge(), torch


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


RESULT_RE = re.compile(r"RESULT seed=(\d+) p0=(\S+) p1=(\S+) winner=(\S+) "
    r"winner_side=(\S+) verdict=(\S+) engine_winner=(\S+) rounds=(\d+) "
    r"terminal=(\w+) base_hp=(\d+),(\d+).*?illegal=(\d+)")


def parse_result_line(log_path: Path) -> dict:
    found = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = RESULT_RE.search(line)
        if match:
            found.append(match.groups())
    if len(found) != 1:
        raise RuntimeError(f"expected one RESULT line in {log_path}, got {len(found)}")
    (seed,p0,p1,winner,winner_side,verdict,engine_winner,rounds,terminal,hp0,hp1,illegal)=found[0]
    return {"seed":int(seed),"p0":p0,"p1":p1,"winner":winner,"winner_side":winner_side,
        "verdict":verdict,"engine_winner":engine_winner,"rounds":int(rounds),
        "terminal":terminal=="True","base_hp":[int(hp0),int(hp1)],"illegal":int(illegal)}


def validate_dataset(*, include_states: bool = True, out_dir: Path | None = None) -> dict:
    roots = json.loads((SOURCE_OUT / "roots.json").read_text(encoding="utf-8"))
    branches = _read_jsonl(SOURCE_OUT / "raw" / "branch_results.jsonl")
    summary = json.loads((SOURCE_OUT / "run_summary.json").read_text(encoding="utf-8"))
    if len(roots) != 36 or len(branches) != 72 or summary.get("branch_valid") != 72:
        raise RuntimeError(f"C027 artifact counts mismatch: roots={len(roots)} branches={len(branches)}")
    family_counts = dict(Counter(r["family"] for r in roots))
    terminal_roots = [r for r in roots if r.get("terminal_subset")]
    if family_counts != {"BUILD": 12, "LIGHTNING": 12, "DOWNGRADE_VETO": 12}:
        raise RuntimeError(f"C027 family counts mismatch: {family_counts}")
    terminal_counts = dict(Counter(r["family"] for r in terminal_roots))
    if len(terminal_roots) != 12 or terminal_counts != {"BUILD": 4, "LIGHTNING": 4, "DOWNGRADE_VETO": 4}:
        raise RuntimeError(f"C027 terminal subset mismatch: {terminal_counts}")
    branch_map = {(r["root_id"], r["variant"]): r for r in branches}
    if len(branch_map) != 72:
        raise RuntimeError("C027 branch result keys are not unique")
    games = {}
    validated = []
    bridge = None
    if include_states:
        bridge, torch = setup_bridge()
        if not Path(POLICY).is_file() or not Path(CRITIC).is_file():
            raise RuntimeError("C031 policy/critic checkpoint missing")
    for root in roots:
        source_path = SOURCE_ROOT / root["game"]
        game = games.get(root["game"])
        if game is None:
            game = c027._parse_game(source_path)
            games[root["game"]] = game
        if (int(root["seed"]) != game["seed"] or int(root["player"]) != game["player"]
                or bool(root["runnerup_first"]) != game["runnerup_first"]):
            raise RuntimeError(f"source seed/seat mismatch: {root['id']}")
        rnd, player = int(root["round"]), int(root["player"])
        source_action = game["actions"].get((rnd, player))
        if source_action != root["stock_action"]:
            raise RuntimeError(f"source stock triple mismatch: {root['id']} {source_action} != {root['stock_action']}")
        trio = [root["stock_action"], root["runner_up_action"], root["outside_action"]]
        keys = [json.dumps(x, separators=(",", ":")) for x in trio]
        if len(set(keys)) != 3:
            raise RuntimeError(f"three candidate actions are not unique: {root['id']}")
        for variant, action in (("menu_runner_up", root["runner_up_action"]), ("outside", root["outside_action"])):
            branch = branch_map.get((root["id"], variant))
            if not branch or not branch.get("valid") or not branch.get("prefix_exact"):
                raise RuntimeError(f"invalid C027 branch row: {root['id']} {variant}")
            if int(branch["seed"]) != int(root["seed"]) or int(branch["player"]) != player:
                raise RuntimeError(f"branch identity mismatch: {root['id']} {variant}")
            if int(branch.get("illegal", -1)) != 0:
                raise RuntimeError(f"branch engine/illegal mismatch: {root['id']} {variant}")
            if branch.get("terminal"):
                if branch.get("verdict") != "engine":
                    raise RuntimeError(f"terminal branch lacks engine verdict: {root['id']} {variant}")
            elif branch.get("verdict") not in ("hp_tiebreak", "engine"):
                raise RuntimeError(f"unexpected truncated branch verdict: {root['id']} {variant}")
            log_path = ROOT / branch["log"]
            result_line = parse_result_line(log_path)
            c002_side = (0 if result_line["p0"] == c027.LABEL else
                         1 if result_line["p1"] == c027.LABEL else None)
            if (result_line["seed"] != int(root["seed"]) or c002_side != player
                    or result_line["illegal"] != 0 or result_line["rounds"] != int(branch["rounds"])
                    or result_line["terminal"] != bool(branch["terminal"])
                    or result_line["verdict"] != branch["verdict"]
                    or result_line["winner_side"] != branch["winner_side"]):
                raise RuntimeError(f"branch RESULT/header mismatch: {root['id']} {variant} {result_line}")
            expected_c002_hp = result_line["base_hp"][player] - result_line["base_hp"][1-player]
            if int(branch["c002_hp_diff"]) != expected_c002_hp:
                raise RuntimeError(f"branch C002 HP sign mismatch: {root['id']} {variant}")
            prefix_ok, note = c027._check_prefix(game, log_path, rnd, player)
            trace = c027._trace_actions(log_path)
            if not prefix_ok or trace.get((rnd, player)) != action:
                raise RuntimeError(f"branch trace mismatch: {root['id']} {variant} {note}")
            if root.get("terminal_subset") and not branch.get("terminal"):
                raise RuntimeError(f"planned terminal row did not end terminal: {root['id']} {variant}")
            if not branch.get("terminal"):
                expected_cutoff = min(512, rnd + 48)
                if int(branch.get("rounds", -1)) != expected_cutoff:
                    raise RuntimeError(f"H48 cutoff mismatch {root['id']} {variant}: "
                                       f"{branch.get('rounds')} != {expected_cutoff}")
        if include_states:
            state_rows = [s for rr, pp, s in c027.replay_decisions(source_path, game["seed"], {rnd})
                          if int(rr) == rnd and int(pp) == player]
            if len(state_rows) != 1:
                raise RuntimeError(f"root replay missing/duplicate: {root['id']}")
            state = state_rows[0]
            fp, rng = c027.state_fingerprint(state)
            if fp != root["expected_state_sha256"] or rng != int(root["engine_rng_state"]):
                raise RuntimeError(f"root hash/RNG mismatch: {root['id']}")
            for action in trio:
                if not action:
                    continue
                if len(action) != 1 or not c027._is_legal(state, player, action[0]):
                    raise RuntimeError(f"candidate legality mismatch: {root['id']} {action}")
        rec = dict(root)
        rec["source_log"] = str(source_path.relative_to(ROOT))
        rec["branch_labels"] = {}
        for variant, action_name in (("menu_runner_up", "menu_runner_up"), ("outside", "outside_menu")):
            branch = branch_map[(root["id"], variant)]
            rec["branch_labels"][action_name] = {
                "delta_terminal_hp": (int(branch["c002_hp_diff"]) - int(root["source_final_hp_diff_c002"]))
                    if branch.get("terminal") else None,
                "terminal_c002_win": bool(branch.get("winner_side") == f"p{player}")
                    if branch.get("terminal") else None,
                "terminal": bool(branch.get("terminal")),
                "delta_h48_hp": branch.get("delta_hp_h48_vs_source"),
                "branch_log": branch["log"],
                "branch_job_id": branch["job_id"],
            }
        rec["branch_labels"]["stock"] = {
            "delta_terminal_hp": 0.0, "terminal_c002_win": bool(root["source_c002_win"]),
            "terminal": True, "delta_h48_hp": 0.0, "branch_log": str(source_path.relative_to(ROOT)),
            "branch_job_id": f"{root['id']}_source_stock"}
        validated.append(rec)
    inventory = {
        "c027_roots": len(roots), "c027_branch_rows": len(branches),
        "source_games": len(games), "source_seeds": sorted({int(r["seed"]) for r in roots}),
        "roots_by_family": family_counts, "terminal_roots": len(terminal_roots),
        "terminal_by_family": terminal_counts,
        "terminal_distinct_seeds": len({int(r["seed"]) for r in terminal_roots}),
        "terminal_p0_p1": dict(Counter(f"p{r['player']}" for r in terminal_roots)),
        "validation": "all 72 branch rows valid, prefix exact, trace action exact, engine verdict, zero illegal; 24 planned terminal branches terminal; every root fingerprint+RNG and candidate legality rechecked" if include_states else "metadata-only",
        "roots": validated,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    return inventory


def _to_triple(op) -> list[int]:
    return [int(op.op_type), int(op.arg0), int(op.arg1)]


def _valid_native_op(sim, player: int, triple: list[int]) -> bool:
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    op = Operation(OperationType(int(triple[0])), int(triple[1]), int(triple[2]))
    try:
        dry = bool(sim.can_apply_operation(int(player), op))
        cold_fn = getattr(getattr(sim, "_g", None), "can_apply_cold", None)
        cold = bool(cold_fn(int(player), triple, [])) if cold_fn is not None else dry
        return dry and cold and dry == cold
    except Exception:  # noqa: BLE001
        return False


def _random_both_action(sim, side: int, rng: np.random.Generator) -> list[int] | None:
    from SDK.utils.constants import HIGHLAND_CELLS
    side = int(side)
    if float(rng.random()) < BUILD_P:
        try:
            cost = int(sim.build_tower_cost(sim.tower_count(side)))
            coins = int(sim.coins[side])
        except Exception:  # noqa: BLE001
            cost, coins = -1, -1
        if cost >= 0 and coins >= cost:
            occupied = {(int(t.x), int(t.y)) for t in sim.towers_of(side)}
            cells = [(int(x), int(y)) for x, y in HIGHLAND_CELLS[side] if (int(x), int(y)) not in occupied]
            if cells:
                x, y = cells[int(rng.integers(len(cells)))]
                triple = [11, x, y]
                if _valid_native_op(sim, side, triple):
                    return triple
    towers = list(sim.towers_of(side))
    if towers:
        tower = towers[int(rng.integers(len(towers)))]
        triple = [13, int(tower.tower_id), -1]
        if _valid_native_op(sim, side, triple):
            return triple
    return None


def _install_decision_policy(searcher, arm: str, root_player: int, counter: Counter):
    from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy

    original = FlatRolloutGreedy._decide_actions.__get__(searcher, FlatRolloutGreedy)
    searcher.rollout_mode = "random"
    searcher.rollout_share_prefix = False  # retain per-trajectory action telemetry for all three arms
    if arm == "canonical_c002":
        searcher.rollout_random_side = "opponent"
        searcher.rollout_prob_mode = "decay"
        searcher.rollout_decay_c, searcher.rollout_decay_k = 1.0, 3.0
        def wrapped(sim, rng, ctx, root_player=None, round_idx=0):
            ops = original(sim, rng, ctx, root_player=root_player, round_idx=round_idx)
            counter["rollout_round_visits"] += 1
            counter["action_opportunities"] += 1
            counter["accepted_ops"] += len(ops)
            for pl, op_type, _a0, _a1 in ops:
                counter[f"p{int(pl)}_op{int(op_type)}"] += 1
            return ops
        searcher._decide_actions = wrapped
        return original

    searcher.rollout_random_side = "both"
    searcher.rollout_prob_mode = "const"
    searcher.rollout_act_prob = ACTION_GATE_P
    schedule = set(SCHEDULE)

    def wrapped(sim, rng, ctx, root_player=None, round_idx=0):
        if int(round_idx) not in schedule:
            return []
        ops = []
        # The current side's policy sees earlier actions at this same round.
        # This keeps P1's observation after P0's operation while deferring the
        # actual simulator apply to the canonical _random_actions caller.
        decision_state = sim.clone()
        for side in (0, 1):
            # B and C consume the same reserved gate and action-seed streams.
            gate = float(rng.random())
            action_seed = int(rng.integers(0, 2**32, dtype=np.uint64))
            counter["scheduled_slots"] += 1
            counter[f"p{side}_scheduled_slots"] += 1
            if int(round_idx) == 0 and int(root_player) == 0 and side == 0:
                counter["root_same_side_slot_skipped"] += 1
                continue
            counter["eligible_opportunities"] += 1
            counter[f"p{side}_eligible_opportunities"] += 1
            if gate >= ACTION_GATE_P:
                counter["gate_misses"] += 1
                continue
            counter["gate_passes"] += 1
            counter[f"p{side}_gate_passes"] += 1
            action_rng = np.random.default_rng(action_seed)
            triple = None
            if arm == "scheduled_random_both":
                triple = _random_both_action(decision_state, side, action_rng)
                if triple is None:
                    counter["random_no_legal_op"] += 1
            else:
                from my_ai.az_intent.adaptive_rollout_policy import choose_action
                op, cls = choose_action(decision_state, side, action_rng, select_mode="sample")
                counter[f"p{side}_class{int(cls)}"] += 1
                if op is None:
                    counter["policy_hold"] += 1
                else:
                    triple = _to_triple(op)
                    if not _valid_native_op(sim, side, triple):
                        counter["policy_invalid_op"] += 1
                        triple = None
            if triple is not None:
                from SDK.backend.model import Operation
                from SDK.utils.constants import OperationType
                op = Operation(OperationType(int(triple[0])), int(triple[1]), int(triple[2]))
                decision_state.apply_operation_list(side, [op])
                ops.append((side, int(triple[0]), int(triple[1]), int(triple[2])))
                counter["accepted_ops"] += 1
                counter[f"p{side}_op{int(triple[0])}"] += 1
        counter["rollout_round_visits"] += 1
        return ops

    searcher._decide_actions = wrapped
    return original


def _clear_policy_cache() -> None:
    from my_ai.az_intent import adaptive_rollout_policy as policy
    policy._MODELS.clear()


def score_one_root(root: dict, state, bridge, smoke: bool = False) -> dict:
    player, rnd = int(root["player"]), int(root["round"])
    searcher, _, _ = bridge.build_engine(int(root["seed"]), player)
    critic = getattr(searcher, "critic_leaf", None)
    checks = {
        "horizon": int(searcher.horizon) == 16,
        "n64": int(searcher.rollouts_per_candidate) == 64,
        "g99": critic is not None and abs(float(critic.gamma) - 0.99) <= 1e-10,
        "critic_hp_scale": critic is not None and abs(float(getattr(critic, "hp_scale", 1.0)) - 1.0) < 1e-10,
    }
    if not all(checks.values()):
        raise RuntimeError(f"canonical C002 scorer mismatch {root['id']}: {checks}")
    trio = [root["stock_action"], root["runner_up_action"], root["outside_action"]]
    extras = [tuple(tuple(int(x) for x in op) for op in action) for action in trio]
    searcher.set_only_extra(True)
    searcher.set_extra_bundles(extras)

    q = np.full((len(ARMS), len(SALTS), len(CANDIDATES)), np.nan, dtype=np.float32)
    search_wall = np.zeros((len(ARMS), len(SALTS)), dtype=np.float32)
    counters = []
    diagnostics = []
    t_all = time.perf_counter()
    run_salts = SALTS[:1] if smoke else SALTS
    for ai, arm in enumerate(ARMS):
        for si, salt in enumerate(run_salts):
            counter = Counter()
            old_decider = _install_decision_policy(searcher, arm, player, counter)
            prior_share = bool(searcher.rollout_share_prefix)
            searcher.rollout_seed = int(salt)
            searcher._decision_idx = rnd
            started = time.perf_counter()
            result = searcher.search(state, player, temperature=1e-6)
            dt = time.perf_counter() - started
            searcher._decide_actions = old_decider
            searcher.rollout_share_prefix = prior_share
            bundles = [c027._bundle_ops(b) for b in result.bundles]
            if bundles != trio:
                raise RuntimeError(f"C031 candidate order changed at {root['id']}: {bundles} != {trio}")
            vals = np.asarray(searcher.last_scores, dtype=np.float64)
            if vals.shape != (3,) or not np.isfinite(vals).all():
                raise RuntimeError(f"nonfinite/misaligned score at {root['id']} {arm} seed={salt}: {vals}")
            q[ai, si, :] = vals.astype(np.float32)
            search_wall[ai, si] = float(dt)
            # In the direct N×H path, every candidate is expected to consume N64×H16.
            if int(getattr(searcher, "last_rollouts", 0)) != 64:
                raise RuntimeError(f"per-candidate rollout count mismatch {root['id']} {arm} {salt}: {searcher.last_rollouts}")
            counters.append({"arm": arm, "salt": salt, "actions": dict(counter),
                "search_wall_s": dt, "last_rounds": int(searcher.last_rounds),
                "last_rollouts_per_candidate": int(searcher.last_rollouts),
                "last_tree_nodes": int(getattr(searcher, "last_tree_nodes", 0)),
                "direct_no_prefix_sharing": True})
            if smoke:
                # Validate against the exact canonical prefix-tree implementation once.
                if arm == "canonical_c002" and si == 0:
                    searcher.rollout_share_prefix = True
                    searcher.rollout_seed = int(salt)
                    searcher._decision_idx = rnd
                    searcher._decide_actions = old_decider
                    started_shared = time.perf_counter()
                    shared = searcher.search(state, player, temperature=1e-6)
                    shared_dt = time.perf_counter() - started_shared
                    shared_vals = np.asarray(searcher.last_scores, dtype=np.float64)
                    if [c027._bundle_ops(b) for b in shared.bundles] != trio:
                        raise RuntimeError("shared-prefix candidate mapping changed")
                    max_abs = float(np.max(np.abs(shared_vals - vals)))
                    if not np.isfinite(max_abs) or max_abs > 2e-5:
                        raise RuntimeError(f"canonical shared/direct score mismatch {max_abs:.8g}")
                    diagnostics.append({"canonical_shared_direct_max_abs_hp": max_abs,
                        "shared_search_wall_s": shared_dt})
                    searcher.rollout_share_prefix = False
            if arm == "canonical_c002" and ai == 0 and smoke:
                pass
    # complete the 3-salt array for smoke by repeating the fixed verified salt transparently
    if smoke:
        q[:, 1:, :] = q[:, :1, :]
        search_wall[:, 1:] = search_wall[:, :1]
    out = {
        "id": root["id"], "family": root["family"], "seed": int(root["seed"]),
        "player": player, "round": rnd, "stage": root["stage"],
        "terminal_subset": bool(root["terminal_subset"]), "stock_action": trio[0],
        "menu_runner_up_action": trio[1], "outside_menu_action": trio[2],
        "actual": root["branch_labels"], "checks": checks,
        "q_scores_hp": q.tolist(), "q_mean_hp": np.mean(q, axis=1).tolist(),
        "search_wall_seconds_by_arm_salt": search_wall.tolist(), "timing_counters": counters,
        "scoring_wall_s": time.perf_counter()-t_all, "scorer_settings": {
            "H": 16, "N": 64, "gamma": .99, "hp_scale": 1.0,
            "rollout_seeds": list(run_salts), "rollout_seed_means": "mean Q across salts",
            "candidate_order": list(CANDIDATES), "schedule": list(SCHEDULE),
            "gate_probability": ACTION_GATE_P, "build_ratio_random_control": BUILD_P,
            "policy_ckpt": POLICY,
        },
        "smoke_diagnostics": diagnostics,
    }
    return out


def _q_metrics(rows: list[dict], *, actual_key: str) -> dict:
    # Candidate action values are all expressed against the source stock outcome.
    pairs = []
    pair_names = ((0, 1, "stock_vs_menu"), (0, 2, "stock_vs_outside"),
                  (1, 2, "menu_vs_outside"))
    for row in rows:
        labels = [float(row["actual"][name][actual_key]) for name in CANDIDATES]
        q = np.asarray(row["q_mean_hp"], dtype=np.float64)
        for i, j, name in pair_names:
            actual = labels[j] - labels[i]
            predicted = float(q[j] - q[i])
            pairs.append({"root_id": row["id"], "seed": int(row["seed"]), "family": row["family"],
                "pair": name, "actual_delta_hp": actual, "predicted_delta_q_hp": predicted,
                "informative_ge3": abs(actual) >= 3.0,
                "actual_tie": actual == 0.0, "predicted_tie": abs(predicted) <= 1e-4,
                "correct": (.5 if abs(predicted) <= 1e-4 else 1.0 if predicted * actual > 0 else 0.0)
                    if abs(actual) >= 3.0 else None})
    informative = [p for p in pairs if p["informative_ge3"]]
    signs = {"n": len(informative),
        "strict_correct": sum(p["correct"] == 1.0 for p in informative),
        "strict_wrong": sum(p["correct"] == 0.0 for p in informative),
        "predicted_ties": sum(p["correct"] == .5 for p in informative),
        "correct_pair_equivalents": sum(float(p["correct"]) for p in informative),
        "accuracy_equivalent": float(np.mean([p["correct"] for p in informative])) if informative else None}
    pred_ties = [p for p in pairs if p["actual_tie"]]
    root_metrics = []
    for row in rows:
        actual = np.asarray([float(row["actual"][name][actual_key]) for name in CANDIDATES])
        q = np.asarray(row["q_mean_hp"], dtype=np.float64)
        picked = int(np.argmax(q))
        best = float(np.max(actual))
        root_metrics.append({"id": row["id"], "seed": int(row["seed"]), "family": row["family"],
            "picked_index": picked, "picked_candidate": CANDIDATES[picked],
            "actual_picked_delta_hp": float(actual[picked]), "best_actual_delta_hp": best,
            "regret_hp": best-float(actual[picked]),
            "picked_actual_win": bool(row["actual"][CANDIDATES[picked]]["terminal_c002_win"])
                if actual_key == "delta_terminal_hp" else None,
            "best_actual_win_available": any(bool(row["actual"][n]["terminal_c002_win"])
                for n in CANDIDATES) if actual_key == "delta_terminal_hp" else None})
    def pair_sign_stats(selected):
        xs = [p for p in selected if p["informative_ge3"]]
        return {"n": len(xs), "strict_correct": sum(p["correct"] == 1.0 for p in xs),
            "strict_wrong": sum(p["correct"] == 0.0 for p in xs),
            "predicted_ties": sum(p["correct"] == .5 for p in xs),
            "correct_pair_equivalents": sum(float(p["correct"]) for p in xs),
            "accuracy_equivalent": float(np.mean([p["correct"] for p in xs])) if xs else None}

    per_family = {}
    for family in sorted({r["family"] for r in rows}):
        per_family[family] = {"pairs": pair_sign_stats([p for p in pairs if p["family"] == family]),
            "root_n": sum(r["family"] == family for r in root_metrics) if root_metrics else 0}
        fam_roots = [r for r in root_metrics if r["family"] == family]
        per_family[family]["mean_root_regret_hp"] = float(np.mean([r["regret_hp"] for r in fam_roots])) if fam_roots else None
    per_seat = {}
    for player in (0, 1):
        ids = {r["id"] for r in rows if int(r["player"]) == player}
        ps = [p for p in pairs if p["root_id"] in ids]
        rs = [r for r in root_metrics if r["id"] in ids]
        per_seat[f"p{player}"] = {"pairs": pair_sign_stats(ps), "root_n": len(rs),
            "mean_root_regret_hp": float(np.mean([r["regret_hp"] for r in rs])) if rs else None}
    by_seed_pairs = defaultdict(list)
    by_seed_roots = defaultdict(list)
    for p in informative:
        by_seed_pairs[int(p["seed"])].append(float(p["correct"]))
    for r in root_metrics:
        by_seed_roots[int(r["seed"])].append(float(r["regret_hp"]))
    seeds = sorted(set(by_seed_pairs) | set(by_seed_roots))
    cluster_ci = {"seeds": len(seeds), "bootstrap_replicates": 10000,
        "accuracy_equivalent_95": None, "mean_regret_hp_95": None}
    if seeds:
        rng = np.random.default_rng(31020261210)
        acc_samples, regret_samples = [], []
        for _ in range(10000):
            sampled = rng.choice(seeds, size=len(seeds), replace=True)
            pair_vals = [v for s in sampled for v in by_seed_pairs[int(s)]]
            root_vals = [v for s in sampled for v in by_seed_roots[int(s)]]
            if pair_vals: acc_samples.append(float(np.mean(pair_vals)))
            if root_vals: regret_samples.append(float(np.mean(root_vals)))
        if acc_samples:
            cluster_ci["accuracy_equivalent_95"] = [float(x) for x in np.quantile(acc_samples, [.025,.975])]
        if regret_samples:
            cluster_ci["mean_regret_hp_95"] = [float(x) for x in np.quantile(regret_samples, [.025,.975])]
    return {"pairs": pairs, "informative_signs": signs,
        "actual_tie_pairs": len(pred_ties),
        "informative_pairs_by_family": {f: v["pairs"] for f,v in per_family.items()},
        "informative_pairs_by_seat": {k:v["pairs"] for k,v in per_seat.items()},
        "seed_cluster_bootstrap_95": cluster_ci,
        "root_top_choice": {"n": len(root_metrics),
            "mean_regret_hp": float(np.mean([r["regret_hp"] for r in root_metrics])) if root_metrics else None,
            "median_regret_hp": float(np.median([r["regret_hp"] for r in root_metrics])) if root_metrics else None,
            "selected_actual_hp_wins": sum(bool(r["picked_actual_win"]) for r in root_metrics if r["picked_actual_win"] is not None),
            "best_actual_win_available_roots": sum(bool(r["best_actual_win_available"]) for r in root_metrics
                if r["best_actual_win_available"] is not None),
            "regret_by_family_hp": {f:v["mean_root_regret_hp"] for f,v in per_family.items()},
            "regret_by_seat_hp": {k:v["mean_root_regret_hp"] for k,v in per_seat.items()},
            "roots": root_metrics}}


def summarize(rows: list[dict], inventory: dict, output: Path, smoke: bool = False) -> dict:
    terminal = [r for r in rows if r["terminal_subset"]]
    result = {"valid_roots": len(rows), "terminal_scored_roots": len(terminal),
        "inventory": {k:v for k,v in inventory.items() if k != "roots"},
        "primary_terminal": {}, "secondary_h48": {}, "arm_comparisons": {},
        "go_gate": {"predeclared": "C scheduled PPO vs A canonical: +3 correct-pair equivalents across the 24 informative pairs among all 3-candidate terminal pairings; reduce mean root regret by >=0.75 HP; both directions persist in each leave-one-seed-out sample.",
            "triggered": False, "this_is_only_a_followup_screen": True}}
    for arm_i, arm in enumerate(ARMS):
        arm_rows = [{**r, "q_mean_hp": np.asarray(r["q_mean_hp"][arm_i], dtype=np.float64).tolist()}
                    for r in terminal]
        result["primary_terminal"][arm] = _q_metrics(arm_rows, actual_key="delta_terminal_hp")
        h48_rows = [r for r in rows if all(r["actual"][name]["delta_h48_hp"] is not None
                                           for name in CANDIDATES)]
        if h48_rows:
            adjusted = []
            for r in h48_rows:
                cp = dict(r)
                cp["q_mean_hp"] = np.asarray(r["q_mean_hp"][arm_i], dtype=np.float64).tolist()
                cp["actual"] = {name: {"delta_h48_hp": 0.0 if name == "stock" else
                    float(r["actual"][name]["delta_h48_hp"]), "terminal_c002_win": None} for name in CANDIDATES}
                adjusted.append(cp)
            result["secondary_h48"][arm] = _q_metrics(adjusted, actual_key="delta_h48_hp")
    # Compare primary policy actions as fixed preregistered gates; no threshold tuning.
    metric = result["primary_terminal"]
    a, b = metric["canonical_c002"], metric["scheduled_ppo_both"]
    a_sign = a["informative_signs"]["correct_pair_equivalents"]
    b_sign = b["informative_signs"]["correct_pair_equivalents"]
    a_regret = a["root_top_choice"]["mean_regret_hp"]
    b_regret = b["root_top_choice"]["mean_regret_hp"]
    informative_n = a["informative_signs"]["n"]
    result["arm_comparisons"]["scheduled_ppo_vs_canonical"] = {
        "correct_pair_equivalent_delta": b_sign-a_sign,
        "mean_regret_delta_hp": (b_regret-a_regret) if a_regret is not None and b_regret is not None else None,
        "informative_pairs": informative_n,
        "gate_passes_point_estimates": bool(a_regret is not None and b_regret is not None
            and b_sign-a_sign >= 3.0 and a_regret-b_regret >= .75),
    }
    # Leave one seed out to expose leverage from the very small six-seed terminal sample.
    seeds = sorted({int(r["seed"]) for r in terminal})
    loso = []
    for seed in seeds:
        sub = [r for r in terminal if int(r["seed"]) != seed]
        met = {}
        for arm_i, arm in enumerate(ARMS):
            ar = [{**r, "q_mean_hp": np.asarray(r["q_mean_hp"][arm_i], dtype=np.float64).tolist()} for r in sub]
            met[arm] = _q_metrics(ar, actual_key="delta_terminal_hp")
        sign_delta = (met["scheduled_ppo_both"]["informative_signs"]["correct_pair_equivalents"]
                      - met["canonical_c002"]["informative_signs"]["correct_pair_equivalents"])
        ppo_regret = met["scheduled_ppo_both"]["root_top_choice"]["mean_regret_hp"]
        c002_regret = met["canonical_c002"]["root_top_choice"]["mean_regret_hp"]
        regret_delta = (ppo_regret-c002_regret) if ppo_regret is not None and c002_regret is not None else None
        loso.append({"omitted_seed": seed, "informative_pairs": met["canonical_c002"]["informative_signs"]["n"],
                     "correct_equiv_delta_C_minus_A": sign_delta,
                     "mean_regret_delta_C_minus_A_hp": regret_delta})
    result["leave_one_seed_out"] = loso
    comparison = result["arm_comparisons"]["scheduled_ppo_vs_canonical"]
    result["arm_comparisons"]["scheduled_ppo_vs_canonical"]["gate_passes_all_loso_direction"] = bool(
        loso and all(x["correct_equiv_delta_C_minus_A"] > 0
            and x["mean_regret_delta_C_minus_A_hp"] is not None
            and x["mean_regret_delta_C_minus_A_hp"] < 0 for x in loso))
    comparison["gate_triggered"] = bool(comparison["gate_passes_point_estimates"]
        and result["arm_comparisons"]["scheduled_ppo_vs_canonical"]["gate_passes_all_loso_direction"])
    result["go_gate"]["triggered"] = comparison["gate_triggered"]
    if not smoke:
        output.mkdir(parents=True, exist_ok=True)
        (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _worker(targets_file: Path, part_dir: Path, smoke: bool = False) -> None:
    bridge, torch = setup_bridge()
    _clear_policy_cache()
    # Load verified stats42 checkpoint before processing any root.
    from my_ai.az_intent.adaptive_rollout_policy import _model
    _model()
    roots = json.loads(targets_file.read_text(encoding="utf-8"))
    by_game = defaultdict(list)
    for root in roots:
        by_game[root["game"]].append(root)
    rows = []
    for game_name, game_roots in sorted(by_game.items()):
        source_path = SOURCE_ROOT / game_name
        wanted = {int(r["round"]) for r in game_roots}
        states = {(int(rnd), int(pl)): state for rnd, pl, state in c027.replay_decisions(
            source_path, int(game_roots[0]["seed"]), wanted) if int(pl) == int(game_roots[0]["player"])}
        for root in sorted(game_roots, key=lambda x:int(x["round"])):
            state = states.get((int(root["round"]), int(root["player"])))
            if state is None:
                raise RuntimeError(f"missing replay state {root['id']}")
            fp, rng = c027.state_fingerprint(state)
            if fp != root["expected_state_sha256"] or rng != int(root["engine_rng_state"]):
                raise RuntimeError(f"worker root fingerprint drift {root['id']}")
            row = score_one_root(root, state, bridge, smoke=smoke)
            rows.append(row)
            path_stub = root["id"]
            np.savez_compressed(part_dir / f"{path_stub}.npz",
                q_scores_hp=np.asarray(row["q_scores_hp"], dtype=np.float32),
                q_mean_hp=np.asarray(row["q_mean_hp"], dtype=np.float32),
                search_wall_seconds_by_arm_salt=np.asarray(row["search_wall_seconds_by_arm_salt"], dtype=np.float32))
            (part_dir / f"{path_stub}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            with (part_dir / "worker_results.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": row["id"], "scoring_wall_s": row["scoring_wall_s"],
                    "terminal_subset": row["terminal_subset"], "q_mean_hp": row["q_mean_hp"]}, ensure_ascii=False)+"\n")
                fh.flush()
            print(f"[root] {root['id']} valid H16/N64 scores; terminal={row['terminal_subset']} "
                  f"wall={row['scoring_wall_s']:.1f}s", flush=True)
            if smoke:
                return
    (part_dir / "worker_meta.json").write_text(json.dumps({"rows": rows,
        "torch_version": str(torch.__version__), "torch_threads": torch.get_num_threads(),
        "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "smoke": smoke},
        ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "run", "worker"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--targets-file", type=Path)
    ap.add_argument("--worker-out", type=Path)
    args = ap.parse_args()
    if not 1 <= args.workers <= 8:
        ap.error("workers must be between 1 and 8")
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.phase == "worker":
        if args.targets_file is None or args.worker_out is None:
            ap.error("worker requires --targets-file and --worker-out")
        args.worker_out.mkdir(parents=True, exist_ok=True)
        _worker(args.targets_file, args.worker_out, smoke=False)
        return 0
    if args.phase == "smoke":
        inventory = validate_dataset(include_states=True, out_dir=out)
        terminal = [r for r in inventory["roots"] if r["terminal_subset"]]
        targets = [min((r for r in terminal if int(r["player"]) == side),
            key=lambda x:(int(x["seed"]), int(x["round"]))) for side in (0, 1)]
        target_path = out / "smoke_target.json"
        target_path.write_text(json.dumps(targets, ensure_ascii=False, indent=2), encoding="utf-8")
        part = out / "smoke"
        part.mkdir(parents=True, exist_ok=True)
        bridge, torch = setup_bridge()
        _clear_policy_cache()
        from my_ai.az_intent.adaptive_rollout_policy import _model
        _model()
        smoke_rows = []
        for target in targets:
            state_rows = [s for rr, pp, s in c027.replay_decisions(SOURCE_ROOT / target["game"], target["seed"], {target["round"]})
                          if int(rr)==int(target["round"]) and int(pp)==int(target["player"])]
            row = score_one_root(target, state_rows[0], bridge, smoke=True)
            smoke_rows.append(row)
            (part / f"{target['id']}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            np.savez_compressed(part / f"{target['id']}.npz", q_scores_hp=np.asarray(row["q_scores_hp"], np.float32),
                                q_mean_hp=np.asarray(row["q_mean_hp"], np.float32),
                                search_wall_seconds_by_arm_salt=np.asarray(row["search_wall_seconds_by_arm_salt"], np.float32))
            # Validate matched gate counts and both seat-specific first-slot rules.
            b = row["timing_counters"][1]["actions"]
            c = row["timing_counters"][2]["actions"]
            if b.get("scheduled_slots", 0) <= 0 or b.get("gate_passes") != c.get("gate_passes"):
                raise RuntimeError(f"B/C scheduled slots or reserved gates differ: {target['id']}")
            skipped = int(b.get("root_same_side_slot_skipped", 0))
            if target["player"] == 0 and skipped <= 0:
                raise RuntimeError(f"P0 first simulated slot was not protected: {target['id']}")
            if target["player"] == 1 and skipped != 0:
                raise RuntimeError(f"P1 next-round slot incorrectly skipped: {target['id']}")
        _clear_policy_cache()
        print(f"[smoke] PASS roots={[r['id'] for r in smoke_rows]} Q_shape={np.asarray(smoke_rows[0]['q_scores_hp']).shape} "
              f"A_shared_direct={smoke_rows[0]['smoke_diagnostics']} data_roots={inventory['c027_roots']} "
              f"terminal_roots={inventory['terminal_roots']}", flush=True)
        return 0

    inventory_path = out / "inventory.json"
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        print(f"[inventory] reused {inventory['c027_roots']} exact roots", flush=True)
    else:
        inventory = validate_dataset(include_states=True, out_dir=out)
        print(f"[inventory] verified {inventory['c027_roots']} roots, terminal={inventory['terminal_roots']} "
              f"seeds={inventory['terminal_distinct_seeds']}", flush=True)
    roots = inventory["roots"]
    workers = min(args.workers, len(roots))
    parts = [[] for _ in range(workers)]
    for i, root in enumerate(roots):
        parts[i % workers].append(root)
    futures = []
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, subset in enumerate(parts):
            part = out / f"part_{idx:02d}"
            part.mkdir(parents=True, exist_ok=True)
            target_file = part / "targets.json"
            target_file.write_text(json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8")
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--phase", "worker",
                   "--targets-file", str(target_file), "--worker-out", str(part), "--out-dir", str(out)]
            log = (part / "worker.log").open("wb")
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            futures.append((pool.submit(proc.wait), proc, log, idx))
        done = 0
        while done < len(futures):
            for fut, proc, log, idx in futures:
                if fut.done() and not getattr(fut, "_c031_seen", False):
                    fut._c031_seen = True
                    log.close()
                    done += 1
                    if proc.returncode != 0:
                        raise RuntimeError(f"C031 worker {idx} exited {proc.returncode}; see {out / f'part_{idx:02d}' / 'worker.log'}")
                    print(f"[workers] finished={done}/{workers} elapsed={time.perf_counter()-started:.0f}s", flush=True)
            time.sleep(2)
    rows = []
    for idx in range(workers):
        meta = json.loads((out / f"part_{idx:02d}" / "worker_meta.json").read_text(encoding="utf-8"))
        rows.extend(meta["rows"])
    ids = [r["id"] for r in rows]
    if len(ids) != 36 or len(set(ids)) != 36:
        raise RuntimeError(f"scored root inventory mismatch {len(ids)} unique={len(set(ids))}")
    result = summarize(rows, inventory, out)
    print(f"[summary] terminal={result['terminal_scored_roots']} valid={len(rows)} "
          f"A_correct={result['primary_terminal']['canonical_c002']['informative_signs']} "
          f"C_correct={result['primary_terminal']['scheduled_ppo_both']['informative_signs']} "
          f"gate={result['go_gate']['triggered']} elapsed={time.perf_counter()-started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
