"""Evaluate quiet-future Q distillation against the matched CNN baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for item in (ROOT, ROOT / "code", ROOT / "Ant-Game"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from my_ai.az_intent.train_adaptive_position_distill import load_rows, manifest, logits_for  # noqa: E402
from my_ai.az_intent.ppo_position_future import FuturePositionNet, load_position_checkpoint  # noqa: E402
from my_ai.az_intent.train_pos_rng import make_small_posnet  # noqa: E402

SPATIAL_CLASSES = frozenset((0, 17, 18, 19, 20))
GROUPS = {"build": 0, "lightning": 17}


def load_row_metadata(files: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Read current stats and source-file IDs in load_rows' filtered row order."""
    stats_rows, game_ids = [], []
    for file_id, path in enumerate(files):
        with np.load(path, allow_pickle=False) as z:
            if "stats" not in z:
                raise KeyError(f"{path} has no raw stats array required for ablations")
            stats = z["stats"]
            classes = z["cls"]
            if len(stats) != len(classes) or stats.ndim != 2 or stats.shape[1] != 42:
                raise ValueError(f"unexpected stats shape in {path}: {stats.shape}")
            for i, cls in enumerate(classes):
                if int(cls) in SPATIAL_CLASSES:
                    stats_rows.append(np.asarray(stats[i]))
                    game_ids.append(file_id)
    if not stats_rows:
        raise RuntimeError("no filtered position rows found while loading stats")
    return np.stack(stats_rows), np.asarray(game_ids, dtype=np.int32)


def load_baseline(path: Path, device: str) -> torch.nn.Module:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or not isinstance(blob.get("model_state"), dict):
        raise ValueError(f"baseline checkpoint has no model_state: {path}")
    net = make_small_posnet(dropout=0.0)
    net.load_state_dict(blob["model_state"], strict=True)
    return net.to(device).eval()


def make_future_variant(future: dict[str, torch.Tensor], board: torch.Tensor,
                        stats: torch.Tensor, mode: str) -> dict[str, torch.Tensor]:
    if mode == "real":
        return future
    out = dict(future)
    valid = future["future_valid"]
    if mode in ("repeat_board", "repeat_both"):
        current = board.to(dtype=future["future_board"].dtype)[:, None]
        out["future_board"] = current.expand_as(future["future_board"])
    if mode in ("repeat_stats", "repeat_both"):
        current = stats.to(dtype=future["future_stats"].dtype)[:, None]
        out["future_stats"] = current.expand_as(future["future_stats"])
    out["future_valid"] = valid
    return out


@torch.inference_mode()
def score_rows(net: torch.nn.Module, rows: dict, cache, raw_stats: np.ndarray,
               device: str, batch_size: int, *, future_mode: str = "real") -> dict:
    n = len(rows["cls"])
    scores = np.empty((n, 361), dtype=np.float32)
    net.eval()
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        ix = np.arange(start, stop)
        board = torch.from_numpy(rows["board"][ix].astype(np.float32)).to(device)
        cls = torch.from_numpy(rows["cls"][ix]).to(device)
        mask = torch.from_numpy(rows["mask"][ix]).to(device)
        if future_mode == "none":
            future = None
        else:
            future = cache.batch(ix, device)
            if not isinstance(future, dict) or set(("future_board", "future_stats", "future_valid")) - future.keys():
                raise ValueError("FutureCache.batch must return future_board/stats/valid tensors")
            current_stats = torch.from_numpy(raw_stats[ix].astype(np.float32)).to(device)
            future = make_future_variant(future, board, current_stats, future_mode)
        scores[ix] = logits_for(net, board, cls, mask, future).float().cpu().numpy()
    return summarize_scores(scores, rows)


def summarize_scores(scores: np.ndarray, rows: dict) -> dict:
    n = len(rows["cls"])
    q = rows["q"]
    legal = rows["mask"]
    best_q = q.max(axis=1)
    ranked = np.argsort(-scores, axis=1, kind="stable")
    metrics = {f"q_recall@{k}": np.zeros(n, dtype=np.float64)
               for k in (1, 8, 24)}
    metrics.update({f"q_top3_any@{k}": np.zeros(n, dtype=np.float64)
                    for k in (1, 8, 24)})
    metrics.update({f"q_regret@{k}": np.zeros(n, dtype=np.float64)
                    for k in (1, 8, 24)})
    for i in range(n):
        valid_cells = np.flatnonzero(legal[i])
        teacher_top3 = valid_cells[np.argsort(-q[i, valid_cells], kind="stable")[:3]]
        for k in (1, 8, 24):
            top = ranked[i, :min(k, len(valid_cells))]
            if not legal[i, top].all():
                raise AssertionError("model top-K contains an illegal position")
            metrics[f"q_recall@{k}"][i] = float(np.any(q[i, top] == best_q[i]))
            metrics[f"q_top3_any@{k}"][i] = float(np.isin(top, teacher_top3).any())
            metrics[f"q_regret@{k}"][i] = float(best_q[i] - q[i, top].max())
    return metrics


def summarize_groups(metrics: dict[str, np.ndarray], rows: dict) -> dict:
    result = {}
    for group, cls in GROUPS.items():
        take = rows["cls"] == cls
        if not take.any():
            raise RuntimeError(f"evaluation split has no {group} rows (class {cls})")
        result[group] = {"n": int(take.sum()),
                         **{name: float(values[take].mean())
                            for name, values in metrics.items()}}
    return result


def paired_game_bootstrap(base: np.ndarray, future: np.ndarray, rows: dict,
                          game_ids: np.ndarray, *, reps: int, seed: int) -> dict:
    lightning = rows["cls"] == GROUPS["lightning"]
    per_game = {}
    for game_id in np.unique(game_ids[lightning]):
        take = lightning & (game_ids == game_id)
        per_game[int(game_id)] = (base[take].sum(), future[take].sum(), take.sum())
    if len(per_game) < 2:
        raise RuntimeError(f"paired bootstrap needs at least two lightning games; found {len(per_game)}")
    ids = np.asarray(sorted(per_game), dtype=np.int32)
    pair = np.asarray([per_game[int(i)] for i in ids], dtype=np.float64)
    delta = pair[:, 1] - pair[:, 0]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(reps, len(ids)))
    # Resample whole games but keep the reported estimand per decision.
    counts = pair[:, 2]
    boot = delta[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"metric": "lightning_q_recall@24",
            "difference_future_minus_baseline": float(delta.sum() / counts.sum()),
            "hits_baseline": int(pair[:, 0].sum()), "hits_future": int(pair[:, 1].sum()),
            "equal_game_weight_difference": float((delta / counts).mean()),
            "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "games": int(len(ids)), "samples": int(lightning.sum()),
            "bootstrap_reps": int(reps), "seed": int(seed)}


def paired_checkpoint_bootstrap(main: np.ndarray, compare: np.ndarray, rows: dict,
                                game_ids: np.ndarray, *, reps: int, seed: int) -> dict:
    """Paired, decision-weighted game bootstrap for main checkpoint minus comparator."""
    lightning = rows["cls"] == GROUPS["lightning"]
    per_game = {}
    for game_id in np.unique(game_ids[lightning]):
        take = lightning & (game_ids == game_id)
        per_game[int(game_id)] = (main[take].sum(), compare[take].sum(), take.sum())
    if len(per_game) < 2:
        raise RuntimeError(f"paired bootstrap needs at least two lightning games; found {len(per_game)}")
    ids = np.asarray(sorted(per_game), dtype=np.int32)
    pair = np.asarray([per_game[int(i)] for i in ids], dtype=np.float64)
    delta = pair[:, 0] - pair[:, 1]
    counts = pair[:, 2]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(reps, len(ids)))
    boot = delta[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"metric": "lightning_q_recall@24",
            "contrast": "main_checkpoint_minus_compare_future",
            "direction": "positive favors --checkpoint; negative favors --compare-future",
            "difference": float(delta.sum() / counts.sum()),
            "hits_main": int(pair[:, 0].sum()), "hits_compare": int(pair[:, 1].sum()),
            "equal_game_weight_difference": float((delta / counts).mean()),
            "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "games": int(len(ids)), "samples": int(lightning.sum()),
            "bootstrap_reps": int(reps), "seed": int(seed)}


def future_arm_key(net: FuturePositionNet) -> str:
    if net.future_variant not in ("linear", "conv3d"):
        raise ValueError(f"unsupported future position variant: {net.future_variant!r}")
    return f"future_{net.future_variant}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--future-cache", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--compare-future", type=Path, default=None,
                         help="optional future-position checkpoint compared to --checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--val-iters", type=int, nargs="+", default=[9, 10, 11])
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261214)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.bootstrap_reps <= 0:
        parser.error("--batch-size and --bootstrap-reps must be positive")
    torch.set_num_threads(2)

    _train_files, files = manifest(args.data_dir, (), tuple(args.val_iters))
    rows = load_rows(files, q_temperature=0.25)
    raw_stats, game_ids = load_row_metadata(files)
    if len(raw_stats) != len(rows["cls"]) or len(game_ids) != len(rows["cls"]):
        raise RuntimeError("raw stats/game mapping do not align with load_rows filtered order")

    from my_ai.az_intent.distill_future_cache import FutureCache

    cache = FutureCache(args.future_cache, files)
    if len(cache) != len(rows["cls"]):
        raise RuntimeError(f"future cache is short: {len(cache)} rows for {len(rows['cls'])} filtered samples")

    baseline = load_baseline(args.baseline, args.device)
    future_net = load_position_checkpoint(args.checkpoint, device=args.device)
    if not isinstance(future_net, FuturePositionNet):
        raise ValueError("--checkpoint must be a FuturePositionNet checkpoint")
    primary_key = future_arm_key(future_net)
    compare_net = None
    compare_key = None
    if args.compare_future is not None:
        compare_net = load_position_checkpoint(args.compare_future, device=args.device)
        if not isinstance(compare_net, FuturePositionNet):
            raise ValueError("--compare-future must be a FuturePositionNet checkpoint")
        compare_key = f"compare_{future_arm_key(compare_net)}"

    base_metrics = score_rows(baseline, rows, cache, raw_stats, args.device,
                              args.batch_size, future_mode="none")
    future_metrics = score_rows(future_net, rows, cache, raw_stats, args.device,
                                args.batch_size, future_mode="real")
    compare_metrics = None
    if compare_net is not None:
        compare_metrics = score_rows(compare_net, rows, cache, raw_stats, args.device,
                                     args.batch_size, future_mode="real")
    ablations = {}
    for mode in ("repeat_board", "repeat_stats", "repeat_both"):
        ablations[mode] = score_rows(future_net, rows, cache, raw_stats, args.device,
                                     args.batch_size, future_mode=mode)

    report = {
        "data_dir": str(args.data_dir), "future_cache": str(args.future_cache),
        "val_iters": list(args.val_iters), "games": len(files),
        "samples": int(len(rows["cls"])), "batch_size": args.batch_size,
        "baseline": {"checkpoint": str(args.baseline),
                     "by_group": summarize_groups(base_metrics, rows)},
        primary_key: {"checkpoint": str(args.checkpoint), "variant": future_net.future_variant,
                      "by_group": summarize_groups(future_metrics, rows)},
        "future_ablation": {mode: summarize_groups(metrics, rows)
                            for mode, metrics in ablations.items()},
        "paired_bootstrap": paired_game_bootstrap(
            base_metrics["q_recall@24"], future_metrics["q_recall@24"], rows, game_ids,
            reps=args.bootstrap_reps, seed=args.bootstrap_seed),
    }
    report["paired_bootstrap"]["direction"] = "difference_future_minus_baseline; positive favors --checkpoint"
    report["paired_bootstrap"]["main_checkpoint"] = str(args.checkpoint)
    if compare_metrics is not None:
        report[compare_key] = {"checkpoint": str(args.compare_future),
                               "variant": compare_net.future_variant,
                               "by_group": summarize_groups(compare_metrics, rows)}
        report["paired_future_bootstrap"] = paired_checkpoint_bootstrap(
            future_metrics["q_recall@24"], compare_metrics["q_recall@24"], rows, game_ids,
            reps=args.bootstrap_reps, seed=args.bootstrap_seed)
        report["paired_future_bootstrap"]["main_checkpoint"] = str(args.checkpoint)
        report["paired_future_bootstrap"]["compare_checkpoint"] = str(args.compare_future)
    arms_to_print = ["baseline", primary_key]
    if compare_key is not None:
        arms_to_print.append(compare_key)
    for arm in arms_to_print:
        for group in ("build", "lightning"):
            g = report[arm]["by_group"][group]
            print(f"[{arm}] {group} n={g['n']} " + " ".join(
                f"@{k} Q={g[f'q_recall@{k}']:.4f} Q3={g[f'q_top3_any@{k}']:.4f} "
                f"Qreg={g[f'q_regret@{k}']:.4f}" for k in (1, 8, 24)), flush=True)
    print("[paired-bootstrap] " + json.dumps(report["paired_bootstrap"]), flush=True)
    if "paired_future_bootstrap" in report:
        print("[paired-future-bootstrap] " + json.dumps(report["paired_future_bootstrap"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
