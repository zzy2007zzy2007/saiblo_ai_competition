"""Train matched quiet-future nets for original-flow and 8-flow lightning labels."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for item in (ROOT, ROOT / "code", ROOT / "Ant-Game", HERE):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from my_ai.az_intent.ppo_position_future import FuturePositionNet  # noqa: E402
from my_ai.az_intent.train_adaptive_position_distill import SPATIAL_CLASSES  # noqa: E402

SEED = 20261130
Q_TEMPERATURE = 0.25
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 3e-4
BETAS = (0.9, 0.95)
VAL_ITERS = (9, 10, 11)
LABELS = ("original_rng", "mean8_including_original", "mean8_replacements_only")


class PerGameFuture:
    """Bounded LRU of one-game FutureCaches; batch access keeps H16 decode bounded."""

    def __init__(self, cache_dir: Path, game_paths: list[Path], spatial_rows: list[np.ndarray],
                 *, max_open_games: int = 192):
        from my_ai.az_intent.distill_future_cache import FutureCache

        self.cache_dir = Path(cache_dir)
        self.game_paths = game_paths
        self.spatial_rows = spatial_rows
        self.max_open_games = max_open_games
        self.cache_type = FutureCache
        self.open: OrderedDict[int, object] = OrderedDict()

    def _cache_for(self, game_id: int):
        cache = self.open.pop(game_id, None)
        if cache is None:
            cache = self.cache_type(self.cache_dir, [self.game_paths[game_id]])
            if len(cache) != len(self.spatial_rows[game_id]):
                raise RuntimeError(f"future cache row count mismatch: {self.game_paths[game_id]}")
        self.open[game_id] = cache
        while len(self.open) > self.max_open_games:
            self.open.popitem(last=False)
        return cache

    def batch(self, dataset: dict, indices: np.ndarray, device: str) -> dict[str, torch.Tensor]:
        slots: dict[str, list[torch.Tensor | None]] = {}
        local_games = dataset["game_id"][indices]
        for game_id in np.unique(local_games):
            positions = np.flatnonzero(local_games == game_id)
            source_ids = dataset["source_row"][indices[positions]]
            spatial = self.spatial_rows[int(game_id)]
            local_rows = np.searchsorted(spatial, source_ids)
            if (np.any(local_rows >= len(spatial))
                    or not np.array_equal(spatial[local_rows], source_ids)):
                raise RuntimeError(f"source decisions missing from H16 cache for game {game_id}")
            features = self._cache_for(int(game_id)).batch(local_rows, device)
            for key, tensor in features.items():
                values = slots.setdefault(key, [None] * len(indices))
                for j, position in enumerate(positions):
                    values[int(position)] = tensor[j]
        if not slots or any(any(value is None for value in values) for values in slots.values()):
            raise RuntimeError("incomplete per-game future batch assembly")
        return {key: torch.stack(values) for key, values in slots.items()}


def read_split(output_dir: Path, source_dir: Path) -> dict:
    output_files = sorted(Path(output_dir).glob("*.npz"))
    if not output_files:
        raise FileNotFoundError(f"no RNG-swap NPZ files in {output_dir}")
    boards, stats, cells, scores = [], [], [], []
    game_ids, source_rows, game_paths, spatial_rows = [], [], [], []
    per_game_counts = {}
    for game_id, output_path in enumerate(output_files):
        source_path = Path(source_dir) / output_path.name
        if not source_path.is_file():
            raise FileNotFoundError(f"missing corresponding source NPZ: {source_path}")
        with np.load(output_path, allow_pickle=False) as result, np.load(source_path, allow_pickle=False) as src:
            ids = np.asarray(result["ids"], dtype=np.int64)
            score = np.asarray(result["scores"], dtype=np.float32)
            cell = np.asarray(result["cells"], dtype=np.int64)
            classes = src["cls"]
            offsets, ops, quiet = src["offsets"], src["candidate_ops"], src["quiet"]
            if score.shape != (len(ids), 9, 271) or cell.shape != (len(ids), 271):
                raise ValueError(f"bad RNG-swap score/cell shape in {output_path}: {score.shape}, {cell.shape}")
            if not np.isfinite(score).all() or np.any(cell < 0) or np.any(cell >= 361):
                raise ValueError(f"non-finite scores or invalid cells in {output_path}")
            if len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= len(classes)):
                raise ValueError(f"invalid source row IDs in {output_path}")
            expected = np.flatnonzero(classes == 17)
            if not np.array_equal(ids, expected):
                raise ValueError(f"RNG-swap IDs do not match lightning source rows: {output_path}")
            spatial = np.flatnonzero(np.isin(classes, list(SPATIAL_CLASSES))).astype(np.int64)
            if len(ids):
                xy_all = np.asarray(ops[:, 1:3], dtype=np.int64)
                for j, source_row in enumerate(ids):
                    lo, hi = int(offsets[source_row]), int(offsets[source_row + 1])
                    flat = xy_all[lo:hi, 0] * 19 + xy_all[lo:hi, 1]
                    order = np.argsort(flat, kind="stable")
                    if (len(flat) != 271 or not np.array_equal(flat[order], cell[j])
                            or len(np.unique(cell[j])) != 271):
                        raise ValueError(f"candidate cells mismatch at {output_path.name}:{source_row}")
                    if not np.allclose(score[j, 0], quiet[lo:hi][order], atol=1e-4, rtol=0):
                        raise ValueError(f"original RNG score mismatch at {output_path.name}:{source_row}")
                boards.append(np.asarray(src["board"][ids]))
                stats.append(np.asarray(src["stats"][ids]))
                cells.append(cell)
                scores.append(score)
                game_ids.extend([game_id] * len(ids))
                source_rows.extend(ids.tolist())
            game_paths.append(source_path)
            spatial_rows.append(spatial)
            per_game_counts[output_path.name] = len(ids)
    if not scores:
        raise RuntimeError(f"no lightning rows in {output_dir}")
    score_rows = np.concatenate(scores)
    return {
        "board": np.concatenate(boards).astype(np.float16, copy=False),
        "stats": np.concatenate(stats).astype(np.float16, copy=False),
        "cells": np.concatenate(cells).astype(np.int64, copy=False),
        "scores": score_rows,
        "target_original_rng": score_rows[:, 0],
        "target_mean8_including_original": score_rows[:, :8].mean(axis=1),
        "target_mean8_replacements_only": score_rows[:, 1:].mean(axis=1),
        "game_id": np.asarray(game_ids, dtype=np.int32),
        "source_row": np.asarray(source_rows, dtype=np.int32),
        "game_paths": game_paths,
        "spatial_rows": spatial_rows,
        "counts": per_game_counts,
    }


def make_permutations(n: int, epochs: int) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    return [rng.permutation(n).astype(np.int64) for _ in range(epochs)]


def training_batch(net, optimizer, dataset: dict, indices: np.ndarray, future_provider: PerGameFuture,
                   device: str, target_name: str) -> float:
    board = torch.from_numpy(dataset["board"][indices].astype(np.float32)).to(device)
    cells = torch.from_numpy(dataset["cells"][indices]).to(device=device, dtype=torch.long)
    target = torch.from_numpy(dataset[f"target_{target_name}"][indices].copy()).to(device)
    future = future_provider.batch(dataset, indices, device)
    labels = torch.softmax((target - target.max(dim=1, keepdim=True).values) / Q_TEMPERATURE, dim=1)
    logits = net(board, **future)["action_map"][:, 17].flatten(1).gather(1, cells)
    logp = torch.log_softmax(logits, dim=1)
    loss = -(labels * logp).sum(dim=1).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())


def predict(net, dataset: dict, future_provider: PerGameFuture, device: str,
            batch_size: int) -> np.ndarray:
    n = len(dataset["game_id"])
    output = np.empty((n, 271), dtype=np.float32)
    net.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            indices = np.arange(start, min(n, start + batch_size), dtype=np.int64)
            board = torch.from_numpy(dataset["board"][indices].astype(np.float32)).to(device)
            cells = torch.from_numpy(dataset["cells"][indices]).to(device=device, dtype=torch.long)
            future = future_provider.batch(dataset, indices, device)
            logits = net(board, **future)["action_map"][:, 17].flatten(1).gather(1, cells)
            output[indices] = logits.float().cpu().numpy()
    return output


def score_predictions(predictions: np.ndarray, dataset: dict, *, final: bool) -> dict:
    ks = (1, 8, 24) if final else (24,)
    result = {}
    arrays = {}
    for label in LABELS:
        target = dataset[f"target_{label}"]
        metrics = {f"recall@{k}_pct": np.zeros(len(target), dtype=np.float64) for k in ks}
        metrics.update({f"regret@{k}": np.zeros(len(target), dtype=np.float64) for k in ks})
        for i in range(len(target)):
            order = np.argsort(-predictions[i], kind="stable")
            best = np.max(target[i])
            for k in ks:
                chosen = target[i, order[:k]]
                metrics[f"recall@{k}_pct"][i] = 100.0 * float(np.any(chosen == best))
                metrics[f"regret@{k}"][i] = float(best - np.max(chosen))
        arrays[label] = metrics
        result[label] = {key: float(values.mean()) for key, values in metrics.items()}
    return {"summary": result, "arrays": arrays}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, game_ids: np.ndarray,
                     *, reps: int, seed: int) -> dict:
    game_sums = []
    for game in np.unique(game_ids):
        take = game_ids == game
        game_sums.append((float(a[take].sum()), float(b[take].sum()), int(take.sum())))
    grouped = np.asarray(game_sums, dtype=np.float64)
    if len(grouped) < 2:
        raise RuntimeError("paired bootstrap requires lightning samples from at least two games")
    delta = grouped[:, 0] - grouped[:, 1]
    counts = grouped[:, 2]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(grouped), size=(reps, len(grouped)))
    boot = delta[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"difference_A_minus_B": float(delta.sum() / counts.sum()),
            "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "equal_game_weight_difference": float((delta / counts).mean()),
            "games": int(len(grouped)), "decisions": int(counts.sum()),
            "bootstrap_reps": reps, "seed": seed}


def atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def train_arm(name: str, target_name: str, initial_state: dict, train: dict, val: dict,
              train_future: PerGameFuture, val_future: PerGameFuture, permutations: list[np.ndarray],
              device: str, out_dir: Path, history: list[dict], *, batch_size: int) -> tuple[dict, dict]:
    net = FuturePositionNet(variant="conv3d", train_base=True).to(device)
    net.load_state_dict(initial_state, strict=True)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, betas=BETAS)
    epoch_records = []
    for epoch, order in enumerate(permutations, 1):
        net.train()
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            loss_sum += training_batch(net, optimizer, train, indices, train_future,
                                       device, target_name) * len(indices)
        predictions = predict(net, val, val_future, device, batch_size)
        val_metrics = score_predictions(predictions, val, final=False)["summary"]
        row = {"arm": name, "epoch": epoch, "train_loss": loss_sum / len(order),
               "validation": val_metrics}
        epoch_records.append(row)
        history.append(row)
        atomic_json(out_dir / "progress.json", {"epochs": history})
        print(f"[{name}] epoch={epoch:02d} train_loss={row['train_loss']:.6f} "
              f"val24={json.dumps(val_metrics, ensure_ascii=False)}", flush=True)

    final_predictions = predict(net, val, val_future, device, batch_size)
    final_eval = score_predictions(final_predictions, val, final=True)
    checkpoint = {"format": "ppo_independent_position_future/1",
                  "config": {"future_variant": "conv3d", "train_base": True},
                  "target": target_name, "arm": name, "model_state": net.state_dict(),
                  "final_epoch": EPOCHS, "train_iters": list(range(1, 9)),
                  "val_iters": list(VAL_ITERS), "q_temperature": Q_TEMPERATURE,
                  "training": {"seed": SEED, "epochs": EPOCHS, "batch_size": batch_size,
                               "lr": LEARNING_RATE, "betas": list(BETAS),
                               "selection": "fixed epoch 20; no validation-based selection"}}
    ckpt_path = out_dir / f"position_{name}.pt"
    torch.save(checkpoint, ckpt_path)
    return {"checkpoint": str(ckpt_path), "final_epoch": EPOCHS,
            "train_loss_last": epoch_records[-1]["train_loss"],
            "validation": final_eval["summary"]}, final_eval["arrays"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path,
                        default=ROOT / "training_history/lightning_rng_swap_train_128_20261214")
    parser.add_argument("--val-dir", type=Path,
                        default=ROOT / "training_history/lightning_rng_swap_192_20261214")
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "training_history/lightning_rng_swap_equal_train_20261214")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261214)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.epochs != EPOCHS or args.bootstrap_reps <= 0:
        parser.error("batch size/bootstrap reps must be positive and epochs are fixed at 20")
    from repeat_q_teacher import CACHE, DATA

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"out-dir must be empty or absent: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)

    train = read_split(args.train_dir, DATA)
    val = read_split(args.val_dir, DATA)
    def check_game_split(dataset: dict, expected: dict[int, int], name: str) -> None:
        counts: dict[int, int] = {}
        for source in dataset["game_paths"]:
            match = re.match(r"iter(\d{4})_game", source.name)
            if not match:
                raise ValueError(f"unexpected source-game filename: {source.name}")
            iteration = int(match.group(1))
            counts[iteration] = counts.get(iteration, 0) + 1
        if counts != expected:
            raise ValueError(f"{name} game split mismatch: got={counts}, expected={expected}")

    check_game_split(train, {it: 16 for it in range(1, 9)}, "training")
    check_game_split(val, {it: 64 for it in VAL_ITERS}, "validation")
    train_future = PerGameFuture(CACHE, train["game_paths"], train["spatial_rows"])
    val_future = PerGameFuture(CACHE, val["game_paths"], val["spatial_rows"])
    permutations = make_permutations(len(train["game_id"]), args.epochs)

    # Both arms begin from the exact same conv3d state and consume the same row permutations.
    torch.manual_seed(SEED)
    init_net = FuturePositionNet(variant="conv3d", train_base=True)
    initial_state = copy.deepcopy(init_net.state_dict())
    del init_net
    history: list[dict] = []
    arms, per_row = {}, {}
    for name, target_name in (("A_mean8", "mean8_including_original"),
                              ("B_original", "original_rng")):
        arm, arrays = train_arm(name, target_name, initial_state, train, val,
                                train_future, val_future, permutations, args.device,
                                args.out_dir, history, batch_size=args.batch_size)
        arms[name] = arm
        per_row[name] = arrays

    bootstrap = {}
    for target in LABELS:
        for metric, ks in (("recall@{}_pct", (1, 8, 24)), ("regret@{}", (1, 8, 24))):
            for k in ks:
                key = metric.format(k)
                bootstrap[f"{target}_{key}"] = paired_bootstrap(
                    per_row["A_mean8"][target][key], per_row["B_original"][target][key],
                    val["game_id"], reps=args.bootstrap_reps, seed=args.bootstrap_seed)
                bootstrap[f"{target}_{key}"]["direction"] = (
                    "A minus B; positive recall difference favors A; positive regret difference favors B")
    report = {
        "train_dir": str(args.train_dir), "val_dir": str(args.val_dir),
        "source_data": str(DATA), "future_cache": str(CACHE),
        "train_games": len(train["game_paths"]), "train_decisions": len(train["game_id"]),
        "train_per_game_counts": train["counts"],
        "val_games": len(val["game_paths"]), "val_decisions": len(val["game_id"]),
        "val_per_game_counts": val["counts"],
        "config": {"seed": SEED, "q_temperature": Q_TEMPERATURE, "epochs": EPOCHS,
                   "batch_size": args.batch_size, "lr": LEARNING_RATE, "betas": list(BETAS),
                   "future_variant": "conv3d", "updates_per_epoch": int(np.ceil(len(train["game_id"]) / args.batch_size)),
                   "A_target": "mean of scores[:,0:8] (original plus seven replacements)",
                   "B_target": "scores[:,0] (original RNG)",
                   "validation_targets": list(LABELS),
                   "selection": "fixed epoch 20; no validation-based model selection"},
        "epochs": history,
        "arms": arms,
        "paired_bootstrap_A_minus_B": bootstrap,
    }
    atomic_json(args.out_dir / "report.json", report)
    print(f"[done] train={report['train_decisions']} val={report['val_decisions']} "
          f"report={args.out_dir / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
