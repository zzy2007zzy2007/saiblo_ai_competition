"""Cross-evaluate Q and quiet-score position nets on the held-out split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for item in (ROOT, ROOT / "code", ROOT / "Ant-Game", HERE):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import eval_future_q_distill as old_eval  # noqa: E402
from my_ai.az_intent.train_adaptive_position_distill import (  # noqa: E402
    load_rows, manifest, logits_for,
)
from my_ai.az_intent.ppo_position_future import FuturePositionNet, load_position_checkpoint  # noqa: E402

VAL_ITERS = (9, 10, 11)
Q_TEMPERATURE = 0.25
GROUPS = {"build": 0, "lightning": 17}
TARGETS = {"q": ("q", "target_q"), "quiet": ("quiet", "target_quiet")}
KS = (1, 8, 24)


def score_net(net, rows: dict, cache, raw_stats: np.ndarray, device: str,
              batch_size: int, *, future_mode: str) -> np.ndarray:
    """Return masked location scores for every filtered row in source order."""
    n = len(rows["cls"])
    scores = np.empty((n, 361), dtype=np.float32)
    net.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            ix = np.arange(start, stop)
            board = torch.from_numpy(rows["board"][ix].astype(np.float32)).to(device)
            cls = torch.from_numpy(rows["cls"][ix]).to(device)
            mask = torch.from_numpy(rows["mask"][ix]).to(device)
            future = cache.batch(ix, device)
            if not isinstance(future, dict) or set(
                    ("future_board", "future_stats", "future_valid")) - future.keys():
                raise ValueError("FutureCache.batch omitted a future input tensor")
            if future_mode == "repeat_both":
                current_stats = torch.from_numpy(raw_stats[ix].astype(np.float32)).to(device)
                future = old_eval.make_future_variant(future, board, current_stats, "repeat_both")
            elif future_mode != "real":
                raise ValueError(f"unknown future mode: {future_mode}")
            scores[ix] = logits_for(net, board, cls, mask, future).float().cpu().numpy()
    return scores


def target_metrics(scores: np.ndarray, rows: dict, target_name: str) -> dict:
    raw_key, prob_key = TARGETS[target_name]
    raw = rows[raw_key]
    probs = rows[prob_key]
    legal = rows["mask"]
    n = len(rows["cls"])
    values = {f"recall@{k}_pct": np.zeros(n, dtype=np.float64) for k in KS}
    values.update({f"set_nll@{k}": np.zeros(n, dtype=np.float64) for k in KS})
    values.update({f"regret@{k}": np.zeros(n, dtype=np.float64) for k in KS})
    tie_count = np.zeros(n, dtype=np.int32)
    teacher_ce = np.zeros(n, dtype=np.float64)
    for i in range(n):
        cells = np.flatnonzero(legal[i])
        row_scores = scores[i, cells]
        order = np.argsort(-row_scores, kind="stable")
        ranked_cells = cells[order]
        max_score = np.max(raw[i, cells])
        ties = int(np.count_nonzero(raw[i, cells] == max_score))
        tie_count[i] = ties
        # Cross entropy against the target soft label, matching trainer loss.
        selected_scores = row_scores - np.max(row_scores)
        log_norm = np.log(np.exp(selected_scores).sum()) + np.max(row_scores)
        teacher_ce[i] = -float(np.sum(probs[i, cells] * (row_scores - log_norm)))
        for k in KS:
            top = ranked_cells[:min(k, len(cells))]
            values[f"recall@{k}_pct"][i] = 100.0 * float(np.any(raw[i, top] == max_score))
            target_mass = float(probs[i, top].sum())
            values[f"set_nll@{k}"][i] = -float(np.log(max(target_mass, 1e-30)))
            values[f"regret@{k}"][i] = float(max_score - np.max(raw[i, top]))

    values["teacher_ce"] = teacher_ce
    values["tie_count"] = tie_count.astype(np.float64)
    values["tie_rate_pct"] = 100.0 * (tie_count > 1).astype(np.float64)
    return values


def grouped_summary(metrics: dict[str, np.ndarray], rows: dict) -> dict:
    class_masks = {str(c): rows["cls"] == c for c in (0, 17, 18, 19, 20)}
    masks = {"all": np.ones(len(rows["cls"]), dtype=bool),
             "build": class_masks["0"],
             "super": np.isin(rows["cls"], [17, 18, 19, 20]), **class_masks}
    out = {}
    for name, take in masks.items():
        if not take.any():
            continue
        out[name] = {"n": int(take.sum()),
                     **{key: float(values[take].mean()) for key, values in metrics.items()}}
    return out


def bootstrap_diff(left: np.ndarray, right: np.ndarray, rows: dict, game_ids: np.ndarray,
                   cls: int, *, reps: int, seed: int, left_name: str, right_name: str) -> dict:
    selected = rows["cls"] == cls
    per_game = {}
    for game_id in np.unique(game_ids[selected]):
        take = selected & (game_ids == game_id)
        per_game[int(game_id)] = (float(left[take].sum()), float(right[take].sum()), int(take.sum()))
    if len(per_game) < 2:
        raise RuntimeError(f"paired bootstrap needs at least two games for class {cls}")
    ids = np.asarray(sorted(per_game), dtype=np.int32)
    grouped = np.asarray([per_game[int(i)] for i in ids], dtype=np.float64)
    delta = grouped[:, 0] - grouped[:, 1]
    counts = grouped[:, 2]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(reps, len(ids)))
    boot = delta[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"difference_left_minus_right": float(delta.sum() / counts.sum()),
            "left": left_name, "right": right_name,
            "direction": f"positive favors {left_name}; negative favors {right_name}",
            "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "games": len(ids), "decisions": int(selected.sum()),
            "bootstrap_reps": reps, "seed": seed}


def source_metadata(files: list[Path], rows: dict) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    stats_rows, ids, source_files, source_rows = [], [], [], []
    for file_id, path in enumerate(files):
        with np.load(path, allow_pickle=False) as z:
            classes = z["cls"]
            stats = z["stats"]
            if stats.shape != (len(classes), 42):
                raise ValueError(f"unexpected stats shape in {path}: {stats.shape}")
            for source_row, cls in enumerate(classes):
                if int(cls) in (0, 17, 18, 19, 20):
                    ids.append(file_id)
                    stats_rows.append(np.asarray(stats[source_row]))
                    source_files.append(str(path))
                    source_rows.append(source_row)
    if len(ids) != len(rows["cls"]):
        raise RuntimeError("game-ID mapping does not align with filtered rows")
    return (np.stack(stats_rows), np.asarray(ids, dtype=np.int32), source_files,
            np.asarray(source_rows, dtype=np.int32))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--future-cache", type=Path, required=True)
    parser.add_argument("--q-checkpoint", type=Path, required=True)
    parser.add_argument("--quiet-checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261214)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap_reps < 1:
        parser.error("batch size and bootstrap repetitions must be positive")
    torch.set_num_threads(2)

    _train_files, files = manifest(args.data_dir, (), VAL_ITERS)
    rows = load_rows(files, q_temperature=Q_TEMPERATURE, include_quiet=True)
    if "quiet" not in rows or "target_quiet" not in rows:
        raise RuntimeError("load_rows(include_quiet=True) did not return quiet targets")
    if not np.isfinite(rows["quiet"][rows["mask"]]).all():
        raise ValueError("quiet target scores contain non-finite legal values")
    if not np.allclose(rows["target_quiet"].sum(1), 1.0, atol=1e-5):
        raise ValueError("quiet soft targets are not normalized")

    raw_stats, game_ids, source_files, source_rows = source_metadata(files, rows)
    from my_ai.az_intent.distill_future_cache import FutureCache

    cache = FutureCache(args.future_cache, files)
    if len(cache) != len(rows["cls"]):
        raise RuntimeError("future-cache rows do not align with validation rows")

    q_net = load_position_checkpoint(args.q_checkpoint, device=args.device)
    quiet_net = load_position_checkpoint(args.quiet_checkpoint, device=args.device)
    if not isinstance(q_net, FuturePositionNet):
        raise ValueError("Q checkpoint must be a FuturePositionNet")
    if not isinstance(quiet_net, FuturePositionNet):
        raise ValueError("quiet checkpoint must be a FuturePositionNet")

    score_sets = {
        "q_model_real": score_net(q_net, rows, cache, raw_stats, args.device,
                                   args.batch_size, future_mode="real"),
        "q_model_repeat_both": score_net(q_net, rows, cache, raw_stats, args.device,
                                          args.batch_size, future_mode="repeat_both"),
        "quiet_model_real": score_net(quiet_net, rows, cache, raw_stats, args.device,
                                       args.batch_size, future_mode="real"),
        "quiet_model_repeat_both": score_net(quiet_net, rows, cache, raw_stats, args.device,
                                              args.batch_size, future_mode="repeat_both"),
    }
    reports = {}
    metrics_by_arm_target = {}
    for arm, scores in score_sets.items():
        arm_report = {}
        for target in TARGETS:
            metrics = target_metrics(scores, rows, target)
            metrics_by_arm_target[(arm, target)] = metrics
            arm_report[target] = grouped_summary(metrics, rows)
        reports[arm] = arm_report

    bootstraps = {}
    for target in TARGETS:
        for group, cls, k in (("lightning", 17, 24), ("build", 0, 8)):
            metric = f"recall@{k}_pct"
            qv = metrics_by_arm_target[("q_model_real", target)][metric]
            qr = metrics_by_arm_target[("q_model_repeat_both", target)][metric]
            rv = metrics_by_arm_target[("quiet_model_real", target)][metric]
            repeat = metrics_by_arm_target[("quiet_model_repeat_both", target)][metric]
            key = f"{target}_{group}_recall@{k}"
            bootstraps[key] = {
                "quiet_minus_q_real": bootstrap_diff(
                    rv, qv, rows, game_ids, cls, reps=args.bootstrap_reps,
                    seed=args.bootstrap_seed, left_name="quiet_model_real", right_name="q_model_real"),
                "q_real_minus_repeat_both": bootstrap_diff(
                    qv, qr, rows, game_ids, cls, reps=args.bootstrap_reps,
                    seed=args.bootstrap_seed, left_name="q_model_real", right_name="q_model_repeat_both"),
                "quiet_real_minus_repeat_both": bootstrap_diff(
                    rv, repeat, rows, game_ids, cls, reps=args.bootstrap_reps,
                    seed=args.bootstrap_seed, left_name="quiet_model_real", right_name="quiet_model_repeat_both"),
            }

    lightning = rows["cls"] == GROUPS["lightning"]
    q_q24 = metrics_by_arm_target[("q_model_real", "q")]["recall@24_pct"]
    quiet_quiet24 = metrics_by_arm_target[("quiet_model_real", "quiet")]["recall@24_pct"]
    per_lightning = [
        {"file": source_files[i], "source_row": int(source_rows[i]),
         "quiet_model_quiet_recall@24": bool(quiet_quiet24[i] > 0),
         "q_model_q_recall@24": bool(q_q24[i] > 0)}
        for i in np.flatnonzero(lightning)
    ]

    report = {
        "data_dir": str(args.data_dir), "future_cache": str(args.future_cache),
        "val_iters": list(VAL_ITERS), "q_temperature": Q_TEMPERATURE,
        "games": len(files), "samples": int(len(rows["cls"])),
        "q_checkpoint": str(args.q_checkpoint), "quiet_checkpoint": str(args.quiet_checkpoint),
        "metrics_definition": {
            "recall": "any model top-K legal cell with target's exact maximum score; ties count as hits",
            "set_nll": "mean -log(target soft-label mass covered by the model's legal top-K set)",
            "regret": "target best legal score minus best target score in the model's legal top-K set",
            "teacher_ce": "full soft-label cross entropy, same masked logits as the trainer",
            "tie_rate": "fraction of decisions with multiple legal candidates exactly tied at target maximum",
            "bootstrap": "paired game resampling, decision-weighted",
        },
        "models": reports,
        "paired_bootstrap": bootstraps,
        "per_lightning_decision": per_lightning,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm in ("q_model_real", "q_model_repeat_both", "quiet_model_real", "quiet_model_repeat_both"):
        for target in TARGETS:
            for group in ("build", "lightning"):
                values = reports[arm][target][group]
                print(f"[{arm}/{target}/{group}] n={values['n']} " + " ".join(
                    f"R@{k}={values[f'recall@{k}_pct']:.2f}% SetNLL@{k}={values[f'set_nll@{k}']:.4f}"
                    for k in KS) + f" ties={values['tie_rate_pct']:.2f}%", flush=True)
    print(f"[saved] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
