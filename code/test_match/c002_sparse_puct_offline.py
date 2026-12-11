#!/usr/bin/env python3
"""Offline M52 sparse PUCT comparison on frozen C002/C031 terminal roots."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c002_sparse_puct_20261211"
C002_DIR = ROOT / "training_history" / "c002_downgrade_hold_terminal_20261210"
C002_DATA = ROOT / "training_history" / "c002_downgrade_veto_build_20261210" / "raw.jsonl"
C031_DIR = ROOT / "training_history" / "c031_rollout_policy_terminal_calibration_20261210"
CRITIC = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
PRIOR = "checkpoints/ppo_cls_prior_statsmlp_distilled.pt"
FLAT_SALTS = (53,)
CALIBRATION_BUDGETS = (16, 32, 64)
for p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK", ROOT / "code" / "test_match"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import branch_c002_vs_runnerup as c027  # noqa: E402
import collect_c031_rollout_policy_terminal_calibration as c031  # noqa: E402
from my_ai.az_intent import sparse_ucb as su  # noqa: E402


def configure() -> None:
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "AZAI_LEAF_CRITIC_CKPT": CRITIC, "AZAI_LEAF_CRITIC_GAMMA": "0.99",
        "AZAI_LEAF_CRITIC_HP_SCALE": "1.0", "AZAI_TORCH_THREADS": "1",
        "AZAI_TRACE": "0", "AZAI_VERIFY": "0", "AZAI_FLAT_ROLLOUTS": "64",
        "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_ROLLOUT_MODE": "random",
        "AZAI_FLAT_RANDOM_SIDE": "opponent", "AZAI_FLAT_PROB_MODE": "decay",
        "AZAI_FLAT_DECAY_C": "1.0", "AZAI_FLAT_DECAY_K": "3.0",
        "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_FLAT_UCB1_C": "0",
        "AZAI_FLAT_CLASS_LOGP_BONUS_HP": "0", "AZAI_FLAT_SPARSE_UCB": "0",
        "AZAI_C029_SNIPER_LEAF_BONUS_HP": "0", "AZAI_POSPIN_PPO_KPOS": "8",
        "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_MLP_CKPT": PRIOR,
    })


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_roots() -> list[dict]:
    c002_raw = {r["id"]: r for r in _read_jsonl(C002_DATA)}
    c002_roots = json.loads((C002_DIR / "roots.json").read_text(encoding="utf-8"))
    c002_results = _read_jsonl(C002_DIR / "branch_results.jsonl")
    result_map = {(r["root_id"], r["variant"]): r for r in c002_results}
    roots = []
    for root in c002_roots:
        row = c002_raw[root["id"]]
        actions = list(row["stock_menu"])
        action_name = {json.dumps(root["stock_action"]): "stock_hold",
                       json.dumps(root["now_action"]): "frozen_downgrade"}
        if len(actions) != 2 or set(map(json.dumps, actions)) != set(action_name):
            raise RuntimeError(f"frozen HOLD/DOWNGRADE candidate menu changed: {root['id']}")
        labels = {}
        for action in actions:
            name = action_name[json.dumps(action)]
            variant = "stock" if name == "stock_hold" else "now"
            result = result_map[(root["id"], variant)]
            if not result.get("valid") or not result.get("terminal") or result.get("illegal") != 0:
                raise RuntimeError(f"invalid frozen terminal label {root['id']} {variant}")
            labels[name] = {"terminal_hp_diff": int(result["c002_hp_diff"]),
                            "terminal_win": bool(result["c002_win"]), "action": action,
                            "source": result["log"]}
        roots.append({"id": root["id"], "cohort": "c002_downgrade_hold", "family": "DOWNGRADE_VETO",
            "opponent": root["opponent"], "seed": int(root["seed"]), "player": int(root["player"]),
            "round": int(root["round"]), "source_path": root["source_path"],
            "expected_state_sha256": root["expected_state_sha256"], "engine_rng_state": root["engine_rng_state"],
            "actions": actions, "action_names": [action_name[json.dumps(a)] for a in actions],
            "outside_menu": [False, False], "outcomes": labels,
            "q_downgrade_minus_hold_seed53_hp": root["q_downgrade_minus_hold_seed53_hp"],
            "legacy_root_record": row})
    inv = json.loads((C031_DIR / "inventory.json").read_text(encoding="utf-8"))
    for root in inv["roots"]:
        actions = [root["stock_action"], root["runner_up_action"], root["outside_action"]]
        bl = root["branch_labels"]
        outcomes = {}
        for name, key, action in (("stock", "stock", actions[0]), ("menu_runner_up", "menu_runner_up", actions[1]),
                                  ("outside_menu", "outside_menu", actions[2])):
            label = bl[key]
            if root.get("terminal_subset"):
                if not label.get("terminal") or label.get("delta_terminal_hp") is None:
                    raise RuntimeError(f"C031 terminal outcome missing {root['id']} {key}")
                outcomes[name] = {"terminal_hp_diff": int(root["source_final_hp_diff_c002"] + label["delta_terminal_hp"]),
                                  "terminal_win": bool(label["terminal_c002_win"]), "action": action,
                                  "source": label["branch_log"]}
        roots.append({"id": root["id"], "cohort": "c031_terminal" if root.get("terminal_subset") else "c031_calibration", "family": root["family"],
            "opponent": "runnerup", "seed": int(root["seed"]), "player": int(root["player"]),
            "round": int(root["round"]), "source_path": str((c031.SOURCE_ROOT / root["game"]).relative_to(ROOT)),
            "expected_state_sha256": root["expected_state_sha256"], "engine_rng_state": root["engine_rng_state"],
            "actions": actions, "action_names": ["stock", "menu_runner_up", "outside_menu"],
            "outside_menu": [False, False, not bool(root.get("outside_is_in_ordinary_menu"))],
            "outcomes": outcomes, "legacy_root_record": root})
    if len(c002_roots) != 16 or sum(r["cohort"] == "c031_terminal" for r in roots) != 12:
        raise RuntimeError("frozen source cohort counts changed")
    return roots


def _replay_state(root: dict):
    source = ROOT / root["source_path"]
    rows = [st for rnd, player, st in c027.replay_decisions(source, int(root["seed"]), {int(root["round"])})
            if int(rnd) == int(root["round"]) and int(player) == int(root["player"])]
    if len(rows) != 1:
        raise RuntimeError(f"root replay missing/duplicate {root['id']}: {len(rows)}")
    state = rows[0]
    fp, rng = c027.state_fingerprint(state)
    if fp != root["expected_state_sha256"] or int(rng) != int(root["engine_rng_state"]):
        raise RuntimeError(f"root fingerprint/RNG mismatch {root['id']}")
    return state


def _setup_bridge():
    configure()
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bridge = c027._setup_bridge()
    return bridge


class AlignedTree(su.SparseUcbTree):
    """Align each internal decision state to its scheduled round before mask/generation."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actor_ops = Counter()
        self.gen_no_candidates = Counter()
        self.generated_rejects = Counter()
        self.generated_cold_rejects = Counter()
        self.engine_apply_rejects = Counter()
        self.internal_action_attempts = Counter()

    def _align(self, node):
        if node.cand_root or node.ply >= self.cfg.max_ply:
            return
        schedule = int(self.cfg.rounds[node.ply // 2])
        target_done = schedule - 1
        if node.rounds_done >= target_done:
            return
        st = node.state.clone()
        while node.rounds_done < target_done and not st.terminal:
            st.advance_round()
            node.rounds_done += 1
            self.n_advances += 1
        node.state = st

    def _prepare(self, node):
        self._align(node)
        if node.state.terminal and not node.cand_root and node.classes is None:
            node.classes, node.priors = [su.HOLD], np.asarray([1.0], dtype=np.float64)
            return
        return super()._prepare(node)

    def _make_op(self, node, cls):
        side = int(node.mover)
        if node.state.terminal or int(cls) == su.HOLD:
            return []
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType
        attempts = 0
        for _ in range(self.cfg.op_tries):
            ops = su.sample_op_for_class(node.state, side, int(cls), self.rng)
            if ops is None:
                self.gen_no_candidates[(side, int(cls))] += 1
                return []
            if not ops:
                return []
            attempts += 1
            try:
                op = Operation(OperationType(int(ops[0][0])), int(ops[0][1]), int(ops[0][2]))
                dry = bool(node.state.can_apply_operation(side, op))
                cold_fn = getattr(getattr(node.state, "_g", None), "can_apply_cold", None)
                cold = bool(cold_fn(side, ops[0], [])) if cold_fn is not None else dry
                if dry and cold and dry == cold:
                    self.internal_action_attempts[(side, int(ops[0][0]))] += 1
                    return ops
                if dry != cold or not cold:
                    self.generated_cold_rejects[(side, int(cls))] += 1
            except Exception:
                pass
            self.generated_rejects[(side, int(cls))] += 1
        self.n_illegal += 1
        return []

    def _expand(self, node, edge):
        if node.cand_root:
            if edge.op:
                for op in edge.op:
                    from SDK.backend.model import Operation
                    from SDK.utils.constants import OperationType
                    dry = bool(node.state.can_apply_operation(self.root_player,
                            Operation(OperationType(int(op[0])), int(op[1]), int(op[2]))))
                    cold_fn = getattr(getattr(node.state, "_g", None), "can_apply_cold", None)
                    cold = bool(cold_fn(self.root_player, op, [])) if cold_fn is not None else dry
                    if not dry or not cold or dry != cold:
                        self.engine_apply_rejects[(self.root_player, int(op[0]))] += 1
                        raise RuntimeError(f"illegal fixed root candidate reached tree: {op}")
        else:
            self._align(node)
            if edge.op:
                from SDK.backend.model import Operation
                from SDK.utils.constants import OperationType
                for op in edge.op:
                    dry = bool(node.state.can_apply_operation(node.mover,
                            Operation(OperationType(int(op[0])), int(op[1]), int(op[2]))))
                    cold_fn = getattr(getattr(node.state, "_g", None), "can_apply_cold", None)
                    cold = bool(cold_fn(int(node.mover), op, [])) if cold_fn is not None else dry
                    if not dry or not cold or dry != cold:
                        self.engine_apply_rejects[(int(node.mover), int(op[0]))] += 1
                        raise RuntimeError(f"illegal generated op at apply time: {op}")
        mover = self.root_player if node.cand_root else int(node.mover)
        if edge.op:
            for op in edge.op:
                self.actor_ops[(mover, int(op[0]))] += 1
        else:
            self.actor_ops[(mover, "HOLD")] += 1
        return super()._expand(node, edge)


def _hp_diff(st, player: int) -> float:
    return float(int(st.bases[player].hp) - int(st.bases[1-player].hp))


def score_root(root: dict, state, bridge, budgets: list[int], *, smoke: bool = False, tree_factory=None) -> dict:
    player, rnd = int(root["player"]), int(root["round"])
    searcher, _, _ = bridge.build_engine(int(root["seed"]), player)
    critic = searcher.critic_leaf
    if (searcher.horizon != 16 or searcher.rollouts_per_candidate != 64 or critic is None
            or abs(float(critic.gamma)-.99) > 1e-10 or abs(float(critic.hp_scale)-1.) > 1e-10):
        raise RuntimeError(f"C002 flat/critic settings mismatch at {root['id']}")
    actions = root["actions"]
    for action in actions:
        if len(action) > 1 or (action and not c027._is_legal(state, player, action[0])):
            raise RuntimeError(f"root fixed candidate is SDK-illegal {root['id']} {action}")
    menu = [[tuple(int(v) for v in op) for op in a] for a in actions]
    searcher.set_only_extra(True)
    searcher.set_extra_bundles(menu)
    searcher.rollout_share_prefix = True
    searcher._critic_root_round = int(state.round_index)
    root_hp = _hp_diff(state, player)
    searcher._critic_hp_now = root_hp
    flat = {}
    if root["cohort"].startswith("c031"):
        ref_path = next(iter(sorted(C031_DIR.glob(f"part_*/{root['id']}.json"))), None)
        if ref_path is None:
            raise FileNotFoundError(f"C031 Q reference missing: {root['id']}")
        ref_scores = [float(x) for x in json.loads(ref_path.read_text(encoding="utf-8"))["q_scores_hp"][0][0]]
    else:
        raw = root["legacy_root_record"]
        qref = {json.dumps(a): float(s) for a, s in zip(raw["stock_menu"], raw["stock_scores_seed53_hp"])}
        ref_scores = [qref[json.dumps(a)] for a in actions]
    for n in sorted(set(budgets + [64])):
        searcher.rollouts_per_candidate = int(n)
        per_salt = []
        for salt in FLAT_SALTS:
            searcher.rollout_seed = int(salt)
            searcher._decision_idx = rnd
            before_eval = int(critic.n_states)
            before_nodes = int(getattr(searcher, "last_tree_nodes", 0))
            leaf_count = {"n": 0, "terminal": 0}
            original_leaf = searcher._leaf_values
            def capture_leaf(states, root_player):
                leaf_count["n"] += len(states)
                leaf_count["terminal"] += sum(bool(st.terminal) for st in states)
                return original_leaf(states, root_player)
            searcher._leaf_values = capture_leaf
            t0 = time.perf_counter()
            result = searcher.search(state, player, temperature=1e-6)
            elapsed = time.perf_counter() - t0
            searcher._leaf_values = original_leaf
            got = [c027._bundle_ops(b) for b in result.bundles]
            if got != actions:
                raise RuntimeError(f"flat fixed-menu mapping changed at {root['id']}: {got} != {actions}")
            q = np.asarray(searcher.last_scores, dtype=np.float64)
            if q.shape != (len(actions),) or not np.isfinite(q).all():
                raise RuntimeError(f"bad C002 flat scores {root['id']} {q}")
            parity = float(np.max(np.abs(q - np.asarray(ref_scores, dtype=np.float64))))
            if n == 64 and parity > 2e-5:
                raise RuntimeError(f"flat N64 Q parity failed {root['id']}: max_abs_hp={parity:.8g}")
            per_salt.append({"salt": salt, "q_hp": q.tolist(), "q_reference_max_abs_hp": parity,
                "wall_s": elapsed, "leaf_value_evals": leaf_count["n"],
                "terminal_leaf_values": leaf_count["terminal"], "critic_network_states": int(critic.n_states)-before_eval,
                "unique_prefix_nodes": int(searcher.last_tree_nodes)-before_nodes,
                "engine_advances": max(0, int(searcher.last_tree_nodes)-before_nodes-len(actions)
                                        + (len(actions) if player == 1 else 0)),
                "n_rollouts_per_candidate": int(searcher.last_rollouts)})
        flat[str(n)] = per_salt[0]

    puct = {}
    for budget in sorted(set(budgets)):
        cfg = su.SparseUcbConfig(rounds=(1, 4, 8), horizon=16, c_puct=1.0,
            prior_mode="prob", prior_ckpt=PRIOR, mask_mode="fireable", opp_minimax=True,
            seed=(int(root["seed"])*1000003 + rnd*101 + player), op_tries=8, topk=3, keep_hold=True,
            root_c_puct=2.0, min_visit=1)
        cfg._leaf_feat = critic.feature_extractor
        def centered_leaf(states):
            return np.asarray(critic.values(states, player, root_round=int(state.round_index), hp_now=root_hp),
                              dtype=np.float64) - root_hp
        tree_cls = tree_factory or AlignedTree
        tree = tree_cls(state.clone(), player, 16, cfg, centered_leaf,
                        seed=(int(root["seed"])*1000003 + rnd*101 + player), candidates=menu)
        critic_before_tree = int(critic.n_states)
        iters = len(actions) * int(budget)
        t0 = time.perf_counter()
        out = tree.run(iters)
        elapsed = time.perf_counter() - t0
        child_n = list(out["cand_n"])
        if len(child_n) != len(actions) or any(n <= 0 for n in child_n):
            raise RuntimeError(f"PUCT failed to sample all root candidates {root['id']} N={budget}: {child_n}")
        q = [None if x is None else float(x)+root_hp for x in out["cand_q"]]
        chosen = max(range(len(actions)), key=lambda i: (q[i] if q[i] is not None else -float("inf"), -i))
        puct[str(budget)] = {"q_hp": q, "q_centered_hp": out["cand_q"], "visits": child_n,
            "chosen_index": chosen, "chosen_action": actions[chosen], "wall_s": elapsed,
            "leaf_evals": int(out["n_leaf_evals"]), "critic_network_states": int(critic.n_states)-critic_before_tree,
            "engine_advances": int(out["n_advances"]),
            "nodes": int(out["n_nodes"]), "generated_illegal_retries": int(out["n_illegal"]),
            "generated_rejections_by_side_class": {f"p{s}_c{c}": n for (s,c),n in tree.generated_rejects.items()},
            "cold_generated_rejections_by_side_class": {f"p{s}_c{c}": n for (s,c),n in tree.generated_cold_rejects.items()},
            "no_candidate_by_side_class": {f"p{s}_c{c}": n for (s,c),n in tree.gen_no_candidates.items()},
            "apply_illegal_by_side_type": {f"p{s}_op{c}": n for (s,c),n in tree.engine_apply_rejects.items()},
            "actual_ops_by_side_type": {f"p{s}_{c}": n for (s,c),n in tree.actor_ops.items()},
            "actual_action_attempts_by_side_type": {f"p{s}_op{c}": n for (s,c),n in tree.internal_action_attempts.items()},
            "leaf_score_view": "critic HP outcome minus root HP difference while traversing; root constant added back in candidate Q"}
    row = {"id": root["id"], "cohort": root["cohort"], "family": root["family"], "seed": root["seed"],
        "player": player, "round": rnd, "actions": actions, "action_names": root["action_names"],
        "outside_menu": root["outside_menu"], "outcomes": root["outcomes"], "root_hp_diff": root_hp,
        "flat": flat, "puct": puct, "root_fingerprint": root["expected_state_sha256"],
        "config": {"critic": CRITIC, "gamma": .99, "hp_scale": 1., "prior": PRIOR,
            "mask_mode": "fireable", "action_generation": "sparse_ucb.sample_op_for_class (uniform legal position; SDK can_apply checked)",
            "rounds": [1,4,8], "max_classes": 3, "keep_hold": True, "c_puct": 1.,
            "opponent_minimax": True, "root_firstvisit": True, "root_c_puct": 2.,
            "rollout_salt": 53, "flat_prefix_cache": True, "visits_per_candidate_target": budgets}}
    return row


def _ranking(row: dict, arm: str, budget: int | None = None) -> dict:
    if arm == "flat":
        scores = row["flat"]["64"]["q_hp"]
    else:
        scores = row["puct"][str(budget)]["q_hp"]
    chosen = max(range(len(scores)), key=lambda i: (scores[i] if scores[i] is not None else -float("inf"), -i))
    name = row["action_names"][chosen]
    outcome = row["outcomes"][name]
    hp = [row["outcomes"][n]["terminal_hp_diff"] for n in row["action_names"]]
    best = max(hp)
    hits = [i for i,v in enumerate(hp) if v == best]
    pair_scores = []
    for i in range(len(scores)):
        for j in range(i+1, len(scores)):
            actual_delta = hp[i]-hp[j]
            if abs(actual_delta) < 3:
                continue
            pred_delta = scores[i]-scores[j]
            pair_scores.append(1.0 if pred_delta*actual_delta > 0 else (.5 if pred_delta == 0 else 0.0))
    return {"selected_index": chosen, "selected_name": name, "selected_q_hp": scores[chosen],
        "selected_terminal_hp_diff": outcome["terminal_hp_diff"], "selected_win": outcome["terminal_win"],
        "best_terminal_hp_diff": best, "terminal_regret_hp": best-outcome["terminal_hp_diff"],
        "best_action_hit": chosen in hits, "selected_outside_menu": bool(row["outside_menu"][chosen]),
        "informative_pair_order_scores": pair_scores}


def summarize(rows: list[dict], main_budget: int) -> dict:
    summaries = {}
    for cohort in ("c002_downgrade_hold", "c031_terminal", "all"):
        subset = rows if cohort == "all" else [r for r in rows if r["cohort"] == cohort]
        if not subset:
            continue
        arms = {"flat_n64": [_ranking(r, "flat") for r in subset],
                f"puct_n{main_budget}": [_ranking(r, "puct", main_budget) for r in subset]}
        summaries[cohort] = {}
        for name, data in arms.items():
            regrets = [r["terminal_regret_hp"] for r in data]
            pair_scores = [v for r in data for v in r["informative_pair_order_scores"]]
            summaries[cohort][name] = {"n": len(data), "best_terminal_action_hits": sum(r["best_action_hit"] for r in data),
                "mean_regret_hp": statistics.mean(regrets), "median_regret_hp": statistics.median(regrets),
                "selected_mean_terminal_hp_diff": statistics.mean(r["selected_terminal_hp_diff"] for r in data),
                "selected_wins": sum(bool(r["selected_win"]) for r in data),
                "outside_menu_selections": sum(bool(r["selected_outside_menu"]) for r in data),
                "informative_pair_order_n": len(pair_scores),
                "informative_pair_order_score_tie_half": statistics.mean(pair_scores) if pair_scores else None}
        summaries[cohort]["puct_vs_flat"] = {
            "selected_actions_differ": sum(arms[f"puct_n{main_budget}"][i]["selected_index"] != arms["flat_n64"][i]["selected_index"] for i in range(len(subset))),
            "regret_better_equal_worse": [sum(arms[f"puct_n{main_budget}"][i]["terminal_regret_hp"] < arms["flat_n64"][i]["terminal_regret_hp"] for i in range(len(subset))),
                sum(arms[f"puct_n{main_budget}"][i]["terminal_regret_hp"] == arms["flat_n64"][i]["terminal_regret_hp"] for i in range(len(subset))),
                sum(arms[f"puct_n{main_budget}"][i]["terminal_regret_hp"] > arms["flat_n64"][i]["terminal_regret_hp"] for i in range(len(subset)))]}
    return summaries


def run(roots: list[dict], out: Path, phase: str, workers: int = 1) -> dict:
    if workers != 1:
        raise ValueError("this run uses one CPU worker to keep Torch and the engine under the project process limit")
    bridge = _setup_bridge()
    # Smoke wires representative roots; calibration uses four nonterminal C031 roots; full uses 28 terminal roots.
    if phase == "smoke":
        chosen = [roots[0], next(r for r in roots if r["cohort"] == "c031_terminal")]
        budgets = [16]
    elif phase == "calibrate":
        calibration_roots = [r for r in roots if r["cohort"] == "c031_calibration"]
        chosen = []
        for family in ("BUILD", "LIGHTNING", "DOWNGRADE_VETO"):
            for player in (0, 1):
                pool = [r for r in calibration_roots if r["family"] == family and int(r["player"]) == player]
                if not pool:
                    raise RuntimeError(f"C031 calibration stratum missing {family}/P{player}")
                chosen.append(pool[0])
        budgets = [16, 32, 64]
    else:
        chosen = [r for r in roots if r["cohort"] in ("c002_downgrade_hold", "c031_terminal")]
        prior = json.loads((out.parent / "calibrate" / "calibration_summary.json").read_text(encoding="utf-8"))
        budgets = [int(prior["chosen_budget"])]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scores.jsonl"
    path.write_text("", encoding="utf-8")
    rows = []
    for i, root in enumerate(chosen, 1):
        row = score_root(root, _replay_state(root), bridge, budgets, smoke=phase == "smoke")
        rows.append(row)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[root] {i}/{len(chosen)} {root['id']} puct={budgets} leaves="+
              ",".join(f"{k}:{v['leaf_evals']}" for k,v in row['puct'].items()), flush=True)
    if phase == "calibrate":
        ratios = {}
        for b in budgets:
            vals = [r["puct"][str(b)]["wall_s"] / max(1e-9, r["flat"]["64"]["wall_s"]) for r in rows]
            ratios[str(b)] = {"n": len(vals), "median_puct_over_flat": statistics.median(vals),
                              "ratios": vals}
        chosen_budget = min(budgets, key=lambda b: (abs(ratios[str(b)]["median_puct_over_flat"]-1.0), b))
        if ratios["64"]["median_puct_over_flat"] < .8:
            for i, root in enumerate(chosen):
                rows[i] = score_root(root, _replay_state(root), bridge, [128])
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
            vals128 = [r["puct"]["128"]["wall_s"] / max(1e-9, r["flat"]["64"]["wall_s"]) for r in rows]
            ratios["128"] = {"n": len(vals128), "median_puct_over_flat": statistics.median(vals128), "ratios": vals128}
            chosen_budget = min((16,32,64,128), key=lambda b: (abs(ratios[str(b)]["median_puct_over_flat"]-1.0), b))
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows)+"\n", encoding="utf-8")
        summary = {"phase": phase, "roots": [r["id"] for r in chosen], "wall_ratios": ratios,
                   "chosen_budget": chosen_budget,
                   "median_ratio_below_80pct_at_64_and_128": bool(ratios["64"]["median_puct_over_flat"] < .8
                        and ratios.get("128", {}).get("median_puct_over_flat", 1.0) < .8),
                   "wall_match_achieved": bool(.8 <= ratios[str(chosen_budget)]["median_puct_over_flat"] <= 1.2),
                   "selection_rule": "ratio denominator is flat N64; median wall ratio nearest 1.0 among 16/32/64, extending to 128 only if median PUCT64/flat64 <0.8; if both 64 and 128 remain below 0.8 report the tested PUCT budget as cheaper rather than wall-matched"}
        (out / "calibration_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        main_budget = budgets[0]
        summary = {"phase": phase, "roots": len(rows), "main_budget": main_budget,
            "arm_summary": summarize(rows, main_budget),
            "timing": {arm: {"n": len(rows), "median_s": statistics.median(
                [r["flat"]["64"]["wall_s"] for r in rows] if arm == "flat_n64" else
                [r["puct"][str(main_budget)]["wall_s"] for r in rows]),
                "p95_s": float(np.percentile([r["flat"]["64"]["wall_s"] for r in rows] if arm == "flat_n64" else
                [r["puct"][str(main_budget)]["wall_s"] for r in rows], 95))}
                for arm in ("flat_n64", f"puct_n{main_budget}")},
            "engine_advances": {"flat_median": statistics.median([r["flat"]["64"]["engine_advances"] for r in rows]),
                "puct_median": statistics.median([r["puct"][str(main_budget)]["engine_advances"] for r in rows])},
            "unique_leaf_evals": {"flat_median": statistics.median([r["flat"]["64"]["leaf_value_evals"] for r in rows]),
                "puct_median": statistics.median([r["puct"][str(main_budget)]["leaf_evals"] for r in rows])},
            "critic_network_states": {"flat_median": statistics.median([r["flat"]["64"]["critic_network_states"] for r in rows]),
                "puct_median": statistics.median([r["puct"][str(main_budget)]["critic_network_states"] for r in rows])},
            "selected_reads": [_ranking(r,"flat") | {"id":r["id"]} for r in rows],
            "max_flat_q_reference_error_hp": max(r["flat"]["64"]["q_reference_max_abs_hp"] for r in rows),
            "puct_reads": [_ranking(r,"puct",main_budget) | {"id":r["id"]} for r in rows]}
        (out / ("smoke_summary.json" if phase == "smoke" else "run_summary.json")).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "calibrate", "run"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    roots = load_roots()
    sub = args.out_dir / args.phase
    summary = run(roots, sub, args.phase, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
