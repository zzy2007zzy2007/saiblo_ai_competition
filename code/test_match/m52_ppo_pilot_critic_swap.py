#!/usr/bin/env python3
"""Single-process fixed-menu replay comparing C002, C048 and C049 critics."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import c002_sparse_puct_offline as base  # noqa: E402

CRITICS = {
    "C002": base.CRITIC,
    "C048": "checkpoints/ppo_m52_selfplay_pilot8_seed740.pt",
    "C049": "checkpoints/ppo_m52_runnerupmix25_pilot8_seed740.pt",
}
SALTS = (53, 59)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _references(root: dict) -> list[float]:
    if root["cohort"] == "c002_downgrade_hold":
        record = root["legacy_root_record"]
        by_action = {json.dumps(action): float(score)
                     for action, score in zip(record["stock_menu"], record["stock_scores_seed53_hp"])}
        return [by_action[json.dumps(action)] for action in root["actions"]]
    path = next(iter(sorted(base.C031_DIR.glob(f"part_*/{root['id']}.json"))), None)
    if path is None:
        raise FileNotFoundError(f"C031 Q reference missing for {root['id']}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return [float(x) for x in data["q_scores_hp"][0][0]]


def _pair_order(scores: list[float], outcomes: list[float]) -> list[float]:
    result = []
    for i in range(len(scores)):
        for j in range(i + 1, len(scores)):
            actual_delta = outcomes[i] - outcomes[j]
            if abs(actual_delta) < 3:
                continue
            predicted = scores[i] - scores[j]
            result.append(1.0 if predicted * actual_delta > 0 else (0.5 if predicted == 0 else 0.0))
    return result


def _rank(root: dict, scores: list[float]) -> dict:
    if len(scores) != len(root["action_names"]) or not np.isfinite(scores).all():
        raise RuntimeError(f"non-finite/wrong-size scores at {root['id']}: {scores}")
    chosen = max(range(len(scores)), key=lambda i: (scores[i], -i))
    name = root["action_names"][chosen]
    terminal = [int(root["outcomes"][n]["terminal_hp_diff"]) for n in root["action_names"]]
    best = max(terminal)
    pairs = _pair_order(scores, terminal)
    return {"selected_index": chosen, "selected_name": name, "selected_q_hp": float(scores[chosen]),
            "selected_terminal_hp_diff": terminal[chosen],
            "selected_win": bool(root["outcomes"][name]["terminal_win"]),
            "best_terminal_hp_diff": best, "terminal_regret_hp": best - terminal[chosen],
            "best_action_hit": terminal[chosen] == best,
            "informative_pair_order_n": len(pairs),
            "informative_pair_order_score_tie_half": statistics.mean(pairs) if pairs else None}


def _make_searcher(bridge, root: dict, state):
    player = int(root["player"])
    searcher, _, _ = bridge.build_engine(int(root["seed"]), player)
    canonical = searcher.critic_leaf
    if (canonical is None or int(searcher.rollouts_per_candidate) != 64 or int(searcher.horizon) != 16
            or abs(float(canonical.gamma) - .99) > 1e-10 or abs(float(canonical.hp_scale) - 1.) > 1e-10):
        raise RuntimeError(f"expected fixed C002 N64/H16/G99/HP1 scorer at {root['id']}")
    fixed = (searcher.eval_mode == "net" and int(searcher.value_batch) == 32
        and searcher.rollout_mode == "random" and searcher.rollout_random_side == "opponent"
        and searcher.rollout_prob_mode == "decay" and abs(float(searcher.rollout_decay_c)-1.) < 1e-12
        and abs(float(searcher.rollout_decay_k)-3.) < 1e-12 and searcher.rollout_share_prefix
        and not searcher.rollout_dedupe_weight and abs(float(searcher.flat_ucb1_c)) < 1e-12
        and int(searcher.max_total_rounds) == 49152)
    if not fixed:
        raise RuntimeError(f"C002 production shared-prefix flat config drift at {root['id']}")
    actions = root["actions"]
    for action in actions:
        if len(action) > 1 or (action and not base.c027._is_legal(state, player, action[0])):
            raise RuntimeError(f"fixed menu contains an SDK-illegal candidate at {root['id']}: {action}")
    menu = [[tuple(int(v) for v in op) for op in action] for action in actions]
    searcher.set_only_extra(True)
    searcher.set_extra_bundles(menu)
    searcher.rollout_share_prefix = True
    searcher.rollouts_per_candidate = 64
    searcher._critic_root_round = int(state.round_index)
    searcher._critic_hp_now = base._hp_diff(state, player)
    return searcher, canonical, menu


def _score_once(searcher, critic, root: dict, state, menu: list, salt: int) -> dict:
    player, round_no = int(root["player"]), int(root["round"])
    searcher.critic_leaf = critic
    searcher.rollout_seed = int(salt)
    searcher._decision_idx = round_no
    searcher.rollouts_per_candidate = 64
    before_states = int(critic.n_states)
    before_nodes = int(getattr(searcher, "last_tree_nodes", 0))
    leaves = {"n": 0, "terminal": 0}
    original_leaf = searcher._leaf_values

    def capture_leaf(states, root_player):
        leaves["n"] += len(states)
        leaves["terminal"] += sum(bool(st.terminal) for st in states)
        return original_leaf(states, root_player)

    searcher._leaf_values = capture_leaf
    started = time.perf_counter()
    try:
        result = searcher.search(state, player, temperature=1e-6)
    finally:
        searcher._leaf_values = original_leaf
    elapsed = time.perf_counter() - started
    got = [base.c027._bundle_ops(bundle) for bundle in result.bundles]
    if got != root["actions"]:
        raise RuntimeError(f"fixed menu/order changed at {root['id']}: {got} != {root['actions']}")
    scores = np.asarray(searcher.last_scores, dtype=np.float64)
    if scores.shape != (len(menu),) or not np.isfinite(scores).all():
        raise RuntimeError(f"invalid candidate scores at {root['id']} salt={salt}: {scores}")
    node_delta = int(getattr(searcher, "last_tree_nodes", 0)) - before_nodes
    return {"scores_hp": scores.tolist(), "ranking": _rank(root, scores.tolist()),
            "counters": {"wall_s": elapsed, "leaf_eval_states": leaves["n"],
                "terminal_leaf_states": leaves["terminal"],
                "critic_network_states": int(critic.n_states) - before_states,
                "rollouts": int(searcher.last_rollouts), "nominal_rounds": int(searcher.last_rounds),
                "engine_advances": max(0, node_delta - len(menu) + (len(menu) if player == 1 else 0)),
                "prefix_nodes_including_roots": node_delta}}


def _arm_summary(rows: list[dict], cohort: str | None) -> dict:
    subset = [r for r in rows if cohort is None or r["cohort"] == cohort]
    output = {}
    for arm in CRITICS:
        for salt in SALTS:
            ranks = [r["per_salt"][str(salt)][arm]["ranking"] for r in subset]
            output[f"{arm}_salt{salt}"] = _aggregate_rankings(ranks)
        ranks = [r["primary"][arm]["ranking"] for r in subset]
        output[f"{arm}_mean_salts"] = _aggregate_rankings(ranks)
    for challenger in ("C048", "C049"):
        for salt in SALTS:
            changes = sum(r["per_salt"][str(salt)][challenger]["ranking"]["selected_index"] !=
                          r["per_salt"][str(salt)]["C002"]["ranking"]["selected_index"] for r in subset)
            output[f"{challenger}_vs_C002_salt{salt}_selected_changes"] = changes
        output[f"{challenger}_vs_C002_mean_salts_selected_changes"] = sum(
            r["primary"][challenger]["ranking"]["selected_index"] !=
            r["primary"]["C002"]["ranking"]["selected_index"] for r in subset)
    return output


def _aggregate_rankings(ranks: list[dict]) -> dict:
    if not ranks:
        return {"n": 0}
    pair_values = [r["informative_pair_order_score_tie_half"] for r in ranks
                   if r["informative_pair_order_score_tie_half"] is not None]
    pair_n = sum(r["informative_pair_order_n"] for r in ranks)
    pair_hits = sum(r["informative_pair_order_n"] * (r["informative_pair_order_score_tie_half"] or 0)
                    for r in ranks)
    return {"n": len(ranks), "mean_regret_hp": statistics.mean(r["terminal_regret_hp"] for r in ranks),
            "median_regret_hp": statistics.median(r["terminal_regret_hp"] for r in ranks),
            "selected_wins": sum(r["selected_win"] for r in ranks),
            "best_action_hits": sum(r["best_action_hit"] for r in ranks),
            "selected_mean_terminal_hp_diff": statistics.mean(r["selected_terminal_hp_diff"] for r in ranks),
            "informative_pair_order_score_tie_half": statistics.mean(pair_values) if pair_values else None,
            "informative_pair_order_roots": len(pair_values), "informative_pairs": pair_n,
            "informative_pair_hits": pair_hits}


def run(phase: str, out_dir: Path) -> dict:
    if phase not in ("smoke", "full"):
        raise ValueError(phase)
    base.configure()
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bridge = base._setup_bridge()
    roots = [r for r in base.load_roots() if r["cohort"] in ("c002_downgrade_hold", "c031_terminal")]
    if len(roots) != 28:
        raise RuntimeError(f"expected 28 frozen terminal roots, got {len(roots)}")
    if phase == "smoke":
        chosen = [next(r for r in roots if int(r["player"]) == seat) for seat in (0, 1)]
    else:
        chosen = roots
    out_dir.mkdir(parents=True, exist_ok=False)
    scores_path = out_dir / "scores.jsonl"
    rows = []
    critics = {}
    from my_ai.az_intent.critic_leaf import load_critic_leaf
    for index, root in enumerate(chosen, 1):
        state = base._replay_state(root)
        searcher, canonical, menu = _make_searcher(bridge, root, state)
        if not critics:
            critics["C048"] = load_critic_leaf(ckpt=CRITICS["C048"],
                feature_extractor=canonical.feature_extractor, gamma=.99, hp_scale=1.0, batch_size=32)
            critics["C049"] = load_critic_leaf(ckpt=CRITICS["C049"],
                feature_extractor=canonical.feature_extractor, gamma=.99, hp_scale=1.0, batch_size=32)
            for label, critic in (("C002", canonical), ("C048", critics["C048"]), ("C049", critics["C049"])):
                if critic.kind != "vsep" or abs(float(critic.gamma)-.99)>1e-10 or abs(float(critic.hp_scale)-1)>1e-10:
                    raise RuntimeError(f"{label} checkpoint does not have fixed vsep/G99/HP1 settings")
        per_salt = {}
        ref = _references(root)
        for salt in SALTS:
            per_salt[str(salt)] = {}
            for label in CRITICS:
                critic = canonical if label == "C002" else critics[label]
                result = _score_once(searcher, critic, root, state, menu, salt)
                if label == "C002" and salt == 53:
                    err = float(np.max(np.abs(np.asarray(result["scores_hp"]) - np.asarray(ref))))
                    result["reference_max_abs_hp"] = err
                    if err > 1e-4:
                        raise RuntimeError(f"C002 salt53 replay parity failed {root['id']}: {err:.8g} HP")
                per_salt[str(salt)][label] = result
            for label in ("C048", "C049"):
                expected = per_salt[str(salt)]["C002"]["counters"]
                actual = per_salt[str(salt)][label]["counters"]
                for metric in ("leaf_eval_states", "terminal_leaf_states", "critic_network_states",
                               "rollouts", "engine_advances"):
                    if actual[metric] != expected[metric]:
                        raise RuntimeError(f"rollout counter {metric} changed at {root['id']} {salt=} {label=}")
        primary = {}
        for label in CRITICS:
            avg = np.mean([per_salt[str(s)][label]["scores_hp"] for s in SALTS], axis=0).tolist()
            primary[label] = {"scores_hp": avg, "ranking": _rank(root, avg)}
        row = {"id": root["id"], "cohort": root["cohort"], "opponent": root["opponent"],
               "family": root["family"], "seed": root["seed"], "player": root["player"],
               "round": root["round"], "root_fingerprint": root["expected_state_sha256"],
               "action_names": root["action_names"], "outcomes": root["outcomes"],
               "per_salt": per_salt, "primary": primary}
        rows.append(row)
        with scores_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[root] {index}/{len(chosen)} {root['id']} P{root['player']} scores completed", flush=True)
    summary = {"phase": phase, "roots": len(rows), "salt_values": list(SALTS),
        "primary_readout": "ranking from arithmetic mean of salt 53 and 59 candidate HP scores",
        "fixed_search": {"menu": "frozen actions in archived order", "N": 64, "H": 16,
            "batch": 32, "eval": "net", "rollout_mode": "random", "random_side": "opponent",
            "prob_mode": "decay", "decay_c": 1.0, "decay_k": 3.0,
            "shared_prefix": True, "dynamic_tree": False},
        "max_c002_salt53_reference_error_hp": max(
            float(r["per_salt"]["53"]["C002"]["reference_max_abs_hp"]) for r in rows),
        "critics": {k: {"checkpoint": v, "sha256": _sha256(ROOT / v)} for k, v in CRITICS.items()},
        "overall": _arm_summary(rows, None),
        "by_opponent": {op: _arm_summary([r for r in rows if r["opponent"] == op], None)
                        for op in sorted({r["opponent"] for r in rows})},
        "by_cohort": {cohort: _arm_summary(rows, cohort)
                      for cohort in sorted({r["cohort"] for r in rows})},
        "root_detail": [{"id": r["id"], "opponent": r["opponent"], "cohort": r["cohort"],
            "player": r["player"], "per_salt": {salt: {arm: val["ranking"]
                for arm, val in arms.items()} for salt, arms in r["per_salt"].items()},
            "primary": {arm: val["ranking"] for arm, val in r["primary"].items()}}
            for r in rows]}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "training_history" / "m52_ppo_pilot_critic_swap_20261211")
    args = parser.parse_args()
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    run(args.phase, out / args.phase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
