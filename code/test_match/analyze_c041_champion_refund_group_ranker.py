#!/usr/bin/env python3
"""Four-fold, seed-grouped offline C041 ranking audit on the 94 C040 positives."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training_history" / "c040_expert_refund_frequency_20261210.json"
OUT = ROOT / "training_history" / "c041_champion_refund_group_ranker_20261210"
os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                   "AZAI_TORCH_THREADS": "1"})
for p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game",
          ROOT / "code" / "test_match"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import c032_lightning_timing as c032  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402
import collect_c034_refund_quick as c034  # noqa: E402
import collect_c030_demolish_build_offline as c030  # noqa: E402

MODEL_L2 = 0.05
MODEL_LR = 0.03
MODEL_STEPS = 500
BOOTSTRAP_REPS = 20_000
BOOTSTRAP_SEED = 41041
NEAR_RADIUS = 4


def _tower_map(state, player: int) -> dict[int, object]:
    return {int(t.tower_id): t for t in state.towers_of(int(player))}


def _features(state, player: int, group: list[list[int]], quiet: float | None = None) -> np.ndarray:
    from SDK.utils.geometry import hex_distance

    towers = _tower_map(state, player)
    down = towers.get(int(group[0][1]))
    target = towers.get(int(group[1][1]))
    if down is None or target is None:
        raise RuntimeError(f"refund candidate references missing tower: {group}")
    base = state.bases[int(player)]
    ants = [a for a in state.ants_of(1 - int(player)) if a.is_alive()]

    def local(center):
        near = [a for a in ants if hex_distance(int(center.x), int(center.y), int(a.x), int(a.y)) <= NEAR_RADIUS]
        return len(near) / 8.0, sum(int(a.hp) for a in near) / 120.0

    down_local = local(down)
    target_local = local(target)
    refund = int(state.destroy_tower_income(len(towers), down))
    down_base = int(hex_distance(int(down.x), int(down.y), int(base.x), int(base.y)))
    target_base = int(hex_distance(int(target.x), int(target.y), int(base.x), int(base.y)))
    values = [
        (int(target.x) - int(down.x)) / 15.0,
        (int(target.y) - int(down.y)) / 15.0,
        int(hex_distance(int(down.x), int(down.y), int(target.x), int(target.y))) / 20.0,
        int(down.hp) / max(1.0, float(down.max_hp)),
        int(target.hp) / max(1.0, float(target.max_hp)),
        refund / 120.0,
        down_base / 20.0,
        target_base / 20.0,
        *down_local,
        *target_local,
    ]
    if quiet is not None:
        values.append(float(quiet) / 50.0)
    return np.asarray(values, dtype=np.float64)


def _make_rows(smoke: bool = False) -> tuple[list[dict], dict]:
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    events = [e for e in payload["events"] if e.get("opponent") == "champion"
              and e.get("c040_exact_pair") is True]
    if len(events) != 94:
        raise RuntimeError(f"expected 94 C040 exact-pair champion rows, got {len(events)}")
    games = [g for g in c032._games() if g.get("opponent") == "champion"]
    game_by_identity = {(int(g["seed"]), str(g["token"])): g for g in games}
    pending = []
    for event in events:
        seed = int(str(event["token"]).rstrip("r"))
        game = game_by_identity.get((seed, str(event["token"])))
        if game is None:
            raise RuntimeError(f"source game missing for token={event['token']}")
        player = int(event["role"])
        if player != 1 - int(game["player"]):
            raise RuntimeError(f"expert seat mismatch event={event} C002seat={game['player']}")
        pending.append((event, game))

    states_by_game: dict[tuple[int, str], dict[int, object]] = {}
    for event, game in pending:
        key = (int(game["seed"]), str(game["token"]))
        states_by_game.setdefault(key, {})
        states_by_game[key].setdefault(int(event["round"]), None)
    for key, state_map in states_by_game.items():
        game = game_by_identity[key]
        wanted = set(state_map)
        for rnd, player, state in c027.replay_decisions(Path(game["path"]), int(game["seed"]), wanted):
            if int(player) == (int(game["player"]) ^ 1) and int(rnd) in wanted:
                state_map[int(rnd)] = state
        if any(value is None for value in state_map.values()):
            missing = [rnd for rnd, value in state_map.items() if value is None]
            raise RuntimeError(f"missing champion decision states {key}: {missing}")

    bridge, torch = c030.setup_bridge()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, audit = [], Counter()
    roots_by_seed = defaultdict(list)
    started = time.perf_counter()
    selected_events = pending[:1] if smoke else pending
    for idx, (event, game) in enumerate(selected_events, 1):
        key = (int(game["seed"]), str(game["token"]))
        state, player, rnd = states_by_game[key][int(event["round"])], int(event["role"]), int(event["round"])
        actual = [[int(v) for v in op] for op in event["ops"]]
        groups = c034.refund_groups(state, player)
        if actual not in groups:
            raise RuntimeError(f"C040 exact positive not in replay candidates: {key} r{rnd} {actual}")
        searcher, _, _ = bridge.build_engine(int(game["seed"]), int(game["player"]))
        critic = getattr(searcher, "critic_leaf", None)
        if (int(searcher.horizon), int(searcher.rollouts_per_candidate)) != (16, 64) \
                or critic is None or abs(float(critic.gamma) - .99) > 1e-10:
            raise RuntimeError("C041 Quiet scorer is not the C002 N64/H16/G99 engine")
        quiet_values = np.asarray(searcher.idle_rollout_values(
            state, player, [tuple(tuple(int(v) for v in op) for op in group) for group in groups], horizon=16),
            dtype=np.float64)
        if quiet_values.shape != (len(groups),) or not np.isfinite(quiet_values).all():
            raise RuntimeError(f"invalid quiet scores at {key} r{rnd}")
        truth_idx = groups.index(actual)
        feats_base = np.stack([_features(state, player, group) for group in groups])
        feats_quiet = np.stack([_features(state, player, group, float(q))
                                for group, q in zip(groups, quiet_values)])
        basic_map = _tower_map(state, player)
        refunds = [int(state.destroy_tower_income(len(basic_map), basic_map[int(g[0][1])])) for g in groups]
        row = {"row_id": f"{event['token']}_p{player}_r{rnd}", "seed": int(game["seed"]),
               "token": str(event["token"]), "source_group": str(game["source_group"]),
               "source_path": str(game["source_path"]), "round": rnd, "player": player,
               "groups": groups, "true_group": actual, "true_index": truth_idx,
               "n_groups": len(groups), "quiet_scores": quiet_values.tolist(),
               "refunds": refunds, "features": feats_base.tolist(), "features_quiet": feats_quiet.tolist(),
               "target_tower_true": int(actual[1][1]), "single_candidate": len(groups) == 1}
        rows.append(row)
        roots_by_seed[str(int(game["seed"]))].append(row)
        audit[f"groups_{len(groups)}"] += 1
        if not smoke and (idx % 10 == 0 or idx == len(selected_events)):
            print(f"[collect] {idx}/{len(selected_events)} roots groups={len(groups)} "
                  f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
    metadata = {"event_rows": len(selected_events), "expected_event_rows": 94,
                "eligible_multi_candidate": sum(r["n_groups"] >= 2 for r in rows),
                "single_candidate": sum(r["n_groups"] == 1 for r in rows),
                "candidate_histogram": dict(sorted(audit.items())),
                "distinct_seeds": len({r["seed"] for r in rows}),
                "quiet": {"critic": "ppo_e3_vsep_g99_tierandom_iter0050.pt", "gamma": .99,
                          "rollouts": 64, "horizon": 16, "type": "idle_rollout_values"}}
    return rows, metadata


def _fit_softmax(train_rows: list[dict], feature_key: str) -> tuple[np.ndarray, np.ndarray]:
    matrices = [np.asarray(r[feature_key], dtype=np.float64) for r in train_rows]
    all_x = np.concatenate(matrices, axis=0)
    mean = all_x.mean(axis=0)
    scale = all_x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    xrows = [(x - mean) / scale for x in matrices]
    dim = int(all_x.shape[1])
    weights = np.zeros(dim, dtype=np.float64)
    bias = 0.0
    m_w = np.zeros_like(weights)
    v_w = np.zeros_like(weights)
    m_b = v_b = 0.0
    beta1, beta2, eps = .9, .999, 1e-8
    for step in range(1, MODEL_STEPS + 1):
        grad_w = np.zeros_like(weights)
        grad_b = 0.0
        for row, x in zip(train_rows, xrows):
            logits = x @ weights + bias
            logits -= logits.max()
            probs = np.exp(logits)
            probs /= probs.sum()
            probs[int(row["true_index"])] -= 1.0
            grad_w += x.T @ probs
            grad_b += float(probs.sum())
        inv_n = 1.0 / len(train_rows)
        grad_w = grad_w * inv_n + MODEL_L2 * weights
        grad_b *= inv_n
        m_w = beta1 * m_w + (1.0 - beta1) * grad_w
        v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
        m_b = beta1 * m_b + (1.0 - beta1) * grad_b
        v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
        mwh = m_w / (1.0 - beta1 ** step)
        vwh = v_w / (1.0 - beta2 ** step)
        mbh = m_b / (1.0 - beta1 ** step)
        vbh = v_b / (1.0 - beta2 ** step)
        weights -= MODEL_LR * mwh / (np.sqrt(vwh) + eps)
        bias -= MODEL_LR * mbh / (np.sqrt(vbh) + eps)
    return np.r_[weights, bias], np.stack([mean, scale])


def _rank_top(scores: np.ndarray) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))


def _evaluate(rows: list[dict]) -> dict:
    seeds = sorted({int(r["seed"]) for r in rows})
    seed_fold = {seed: i % 4 for i, seed in enumerate(seeds)}
    eligible = [r for r in rows if int(r["n_groups"]) >= 2]
    scored: dict[str, dict[str, list[dict]]] = {
        name: defaultdict(list) for name in ("refund_min", "quiet", "linear", "linear_quiet")}
    for fold in range(4):
        train = [r for r in eligible if seed_fold[int(r["seed"])] != fold]
        test = [r for r in eligible if seed_fold[int(r["seed"])] == fold]
        if not train or not test:
            raise RuntimeError(f"empty C041 fold {fold}: train={len(train)} test={len(test)}")
        base_params, base_stats = _fit_softmax(train, "features")
        quiet_params, quiet_stats = _fit_softmax(train, "features_quiet")
        for row in test:
            n = int(row["n_groups"])
            truth_idx = int(row["true_index"])
            refunds = np.asarray(row["refunds"], dtype=np.float64)
            quiet = np.asarray(row["quiet_scores"], dtype=np.float64)
            x0 = (np.asarray(row["features"], dtype=np.float64) - base_stats[0]) / base_stats[1]
            xq = (np.asarray(row["features_quiet"], dtype=np.float64) - quiet_stats[0]) / quiet_stats[1]
            predictions = {
                "refund_min": _rank_top(-refunds),
                "quiet": _rank_top(quiet),
                "linear": _rank_top(x0 @ base_params[:-1] + base_params[-1]),
                "linear_quiet": _rank_top(xq @ quiet_params[:-1] + quiet_params[-1]),
            }
            for name, ranking in predictions.items():
                pred_idx = int(ranking[0])
                scored[name]["roots"].append({
                    "row_id": row["row_id"], "seed": int(row["seed"]), "fold": fold,
                    "n_groups": n, "true_index": truth_idx, "top1_index": pred_idx,
                    "exact_top1": pred_idx == truth_idx,
                    "target_top1": int(row["groups"][pred_idx][1][1]) == int(row["target_tower_true"]),
                    "exact_recall2": truth_idx in ranking[:2],
                    "top1_action": row["groups"][pred_idx], "true_action": row["true_group"],
                    "candidate_ranking": ranking,
                })
    metric_rows = {}
    for name, bundle in scored.items():
        detail = bundle["roots"]
        metric_rows[name] = {
            "n": len(detail),
            "exact_top1": float(np.mean([r["exact_top1"] for r in detail])) if detail else None,
            "target_top1": float(np.mean([r["target_top1"] for r in detail])) if detail else None,
            "exact_recall_at_2": float(np.mean([r["exact_recall2"] for r in detail])) if detail else None,
            "details": detail,
        }
    # Seed-cluster bootstrap for fixed, paired out-of-fold predictions.
    by_name_seed = {name: defaultdict(list) for name in scored}
    for name, bundle in scored.items():
        for r in bundle["roots"]:
            by_name_seed[name][int(r["seed"])].append(float(r["exact_top1"]))
    seeds_eval = sorted({int(r["seed"]) for r in eligible})
    seed_metric = {name: {seed: float(np.mean(by_name_seed[name][seed])) for seed in seeds_eval}
                   for name in scored}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    paired_ci = {}
    for name in ("linear", "linear_quiet", "refund_min"):
        delta = np.asarray([seed_metric[name][s] - seed_metric["quiet"][s] for s in seeds_eval])
        draws = rng.integers(0, len(seeds_eval), size=(BOOTSTRAP_REPS, len(seeds_eval)))
        boot = delta[draws].mean(axis=1)
        paired_ci[name] = {"delta_exact_top1_vs_quiet": float(
            metric_rows[name]["exact_top1"] - metric_rows["quiet"]["exact_top1"]),
            "seed_cluster_95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "seed_deltas": {str(s): float(seed_metric[name][s] - seed_metric["quiet"][s]) for s in seeds_eval}}
    # Count disagreement roots against strongest non-learning policy (selected on this descriptive set).
    best_nonlearn = max(("refund_min", "quiet"), key=lambda k: metric_rows[k]["exact_top1"])
    strongest = scored[best_nonlearn]["roots"]
    disagreements = {}
    for name in ("linear", "linear_quiet"):
        model_rows = {r["row_id"]: r for r in scored[name]["roots"]}
        disagreements[name] = sum(model_rows[r["row_id"]]["top1_index"] != r["top1_index"] for r in strongest)
    return {"folds": {str(seed): seed_fold[seed] for seed in seeds}, "eligible_roots": len(eligible),
            "single_candidate_roots": sum(int(r["n_groups"]) == 1 for r in rows),
            "all_roots": len(rows), "metrics": metric_rows, "best_nonlearning_by_exact_top1": best_nonlearn,
            "disagreement_roots_vs_best_nonlearning": disagreements, "paired_seed_bootstrap_vs_quiet": paired_ci,
            "fit": {"type": "linear group softmax", "l2": MODEL_L2, "adam_steps": MODEL_STEPS,
                    "learning_rate": MODEL_LR, "features_standardized_on_train_folds_only": True,
                    "seed_assignment": "sorted distinct seeds, fold=index%4; both seats remain together"}}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="replay and check the first row only")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, metadata = _make_rows(smoke=args.smoke)
    (OUT / ("smoke_rows.json" if args.smoke else "rows.json")).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata.update({"model_l2": MODEL_L2, "model_lr": MODEL_LR, "model_steps": MODEL_STEPS,
                     "feature_radius": NEAR_RADIUS, "smoke": bool(args.smoke)})
    if not args.smoke:
        metadata["evaluation"] = _evaluate(rows)
        (OUT / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    else:
        (OUT / "smoke_summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps(metadata if args.smoke else {k: v for k, v in metadata.items() if k != "evaluation"},
                     ensure_ascii=False), flush=True)
    if not args.smoke:
        print(json.dumps({k: v for k, v in metadata["evaluation"].items() if k != "metrics"},
                         ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
