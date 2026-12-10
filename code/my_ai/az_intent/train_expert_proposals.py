#!/usr/bin/env python3
"""Train and locked-test a small masked single-action expert proposal model.

Only CPU, one Python process and one Torch thread are used. Train/validation
files are loaded first; locked-test NPZ labels are opened only after the one
best-validation checkpoint has been saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

OP_BUILD = 11
OP_DOWNGRADE = 13
OP_TO_SLOT = {OP_BUILD: 0, OP_DOWNGRADE: 1}
SLOT_TO_NAME = {0: "BUILD", 1: "DOWNGRADE"}
OPPONENTS = ("runnerup", "champion")
KS = (1, 2, 4)
TRAIN_SEEDS = (17, 31, 47)
MAX_EPOCHS = 40
PATIENCE = 6
MIN_IMPROVEMENT = 0.001
FAMILY_NAMES = ("BUILD", "DOWNGRADE")


class ProposalCNN(nn.Module):
    """Small spatial policy with player-relative board and state-level stats."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(28, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(),
        )
        self.stats = nn.Sequential(nn.Linear(42, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Conv2d(64, 32, 1), nn.ReLU(), nn.Conv2d(32, 2, 1))

    def forward(self, board, stats):
        spatial = self.encoder(board)
        context = self.stats(stats).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 19, 19)
        return self.head(torch.cat((spatial, context), dim=1))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_metadata(data_dir: Path) -> tuple[dict, dict, dict[str, list[dict]]]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    census = json.loads((data_dir / "census.json").read_text(encoding="utf-8"))
    split_map = manifest["seed_split"]["seed_to_split"]
    files: dict[str, list[dict]] = {"train": [], "validation": [], "locked_test": []}
    for game in census["games"]:
        split = split_map[str(game["seed"])]
        if split not in files:
            raise ValueError(f"unknown seed split {split!r}")
        files[split].append(game)
    if any(not files[name] for name in files):
        raise ValueError(f"missing split files: { {k: len(v) for k, v in files.items()} }")
    return manifest, census, files


def _load_split(data_dir: Path, records: list[dict]) -> dict[str, np.ndarray]:
    chunks: dict[str, list[np.ndarray]] = {}
    required = {"board", "stats", "legal_mask", "legal_count", "action_type", "action_xy",
                "chosen_op", "round", "player", "opponent", "seed", "split", "catalog_rank", "catalog_count"}
    for record in records:
        path = data_dir / record["dataset_file"]
        with np.load(path, allow_pickle=False) as z:
            missing = required - set(z.files)
            if missing:
                raise ValueError(f"{path.name} missing required arrays: {sorted(missing)}")
            for key in required:
                value = np.asarray(z[key])
                chunks.setdefault(key, []).append(value)
    data = {key: np.concatenate(value, axis=0) for key, value in chunks.items()}
    _validate_data(data)
    return data


def _validate_data(data: dict[str, np.ndarray]) -> None:
    n = int(data["action_type"].shape[0])
    expected = {
        "board": (n, 28, 19, 19), "stats": (n, 42), "legal_mask": (n, 2, 19, 19),
        "legal_count": (n, 2), "action_type": (n,), "action_xy": (n, 2),
        "chosen_op": (n, 3), "round": (n,), "player": (n,), "opponent": (n,),
        "seed": (n,), "split": (n,), "catalog_rank": (n, 2, 19, 19), "catalog_count": (n, 2),
    }
    for key, shape in expected.items():
        if data[key].shape != shape:
            raise ValueError(f"{key} shape {data[key].shape}, expected {shape}")
    if not np.isfinite(data["board"]).all() or not np.isfinite(data["stats"]).all():
        raise ValueError("nonfinite board/stats features")
    if set(np.unique(data["action_type"]).tolist()) - set(OP_TO_SLOT):
        raise ValueError(f"unsupported target action types: {np.unique(data['action_type'])}")
    if not np.array_equal(data["chosen_op"][:, 0].astype(np.int64), data["action_type"].astype(np.int64)):
        raise ValueError("raw operation type and target family diverged")
    if not np.array_equal(data["chosen_op"][:, 1:3].astype(np.int64), data["action_xy"].astype(np.int64)):
        # DOWNGRADE arg0 is tower_id, so only BUILD raw coordinates should equal action_xy.
        is_build = data["action_type"] == OP_BUILD
        if not np.array_equal(data["chosen_op"][is_build, 1:3].astype(np.int64),
                              data["action_xy"][is_build].astype(np.int64)):
            raise ValueError("BUILD raw op coordinates and spatial target diverged")
    for i, (op_type, xy) in enumerate(zip(data["action_type"], data["action_xy"])):
        slot = OP_TO_SLOT[int(op_type)]
        x, y = map(int, xy)
        if not (0 <= x < 19 and 0 <= y < 19):
            raise ValueError(f"out-of-range action_xy row={i}: {(x, y)}")
        if int(data["legal_mask"][i, slot, x, y]) != 1:
            raise ValueError(f"chosen action is not enabled in exact legal mask row={i}")
        if int(data["catalog_rank"][i].max()) >= 0:
            if np.any(data["catalog_rank"][i][data["catalog_rank"][i] >= 0] < 0):
                raise ValueError(f"invalid catalog ranks row={i}")
            for cat_slot in (0, 1):
                present = data["catalog_rank"][i, cat_slot] >= 0
                if np.any(present & (data["legal_mask"][i, cat_slot] == 0)):
                    raise ValueError(f"catalog baseline includes illegal cell row={i} slot={cat_slot}")
                ranks = np.sort(data["catalog_rank"][i, cat_slot][present])
                if ranks.size and not np.array_equal(ranks, np.arange(ranks.size, dtype=ranks.dtype)):
                    raise ValueError(f"catalog ranks are not contiguous row={i} slot={cat_slot}")


def _canonicalize_stats(data: dict[str, np.ndarray]) -> None:
    """Replace absolute actor/to-play id bits with player-relative self bits."""
    stats = data["stats"].astype(np.float32)
    player = data["player"].astype(np.int64)
    expected_actor = np.stack((player == 0, player == 1), axis=1).astype(np.float32)
    if not np.array_equal(stats[:, 36:38], expected_actor):
        raise ValueError("stats[36:38] player identity disagrees with replay player metadata")
    if not np.array_equal(stats[:, 38:40], expected_actor):
        raise ValueError("stats[38:40] to-play identity disagrees with expert decision player")
    stats[:, 36:40] = np.asarray([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    data["stats"] = stats.astype(np.float16)


def _slot_array(data: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray([OP_TO_SLOT[int(v)] for v in data["action_type"]], dtype=np.int64)


def _frequency_ranks(train: dict[str, np.ndarray]) -> np.ndarray:
    counts = np.zeros((2, 19, 19), dtype=np.int64)
    for op_type, xy in zip(train["action_type"], train["action_xy"]):
        counts[OP_TO_SLOT[int(op_type)], int(xy[0]), int(xy[1])] += 1
    return counts


def _target_rank(data: dict[str, np.ndarray], rows: np.ndarray, proposal: str,
                 frequency: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return target rank, selected-candidate count, and legal action count per row."""
    target_ranks = np.full(len(rows), -1, dtype=np.int32)
    selected = np.zeros(len(rows), dtype=np.int32)
    legal_counts = np.zeros(len(rows), dtype=np.int32)
    for j, row in enumerate(rows):
        slot = OP_TO_SLOT[int(data["action_type"][row])]
        mask = data["legal_mask"][row, slot].astype(bool, copy=False)
        legal = int(mask.sum())
        legal_counts[j] = legal
        x, y = map(int, data["action_xy"][row])
        if proposal == "catalog":
            ranks = data["catalog_rank"][row, slot]
            target_ranks[j] = int(ranks[x, y])
            selected[j] = int(min(KS[-1], int(data["catalog_count"][row, slot])))
        elif proposal == "frequency":
            assert frequency is not None
            points = np.argwhere(mask)
            ordered = sorted(points.tolist(), key=lambda xy: (-int(frequency[slot, xy[0], xy[1]]), xy[0], xy[1]))
            target_ranks[j] = next((rank for rank, point in enumerate(ordered) if point == [x, y]), -1)
            selected[j] = min(KS[-1], len(ordered))
        elif proposal == "uniform":
            target_ranks[j] = -2  # handled as expectation, not sampled per row
            selected[j] = min(KS[-1], legal)
        else:
            raise ValueError(proposal)
    return target_ranks, selected, legal_counts


def _metrics_from_ranks(data: dict[str, np.ndarray], rows: np.ndarray, ranks: np.ndarray,
                        selected_maxk: np.ndarray, legal_counts: np.ndarray,
                        opponent_totals: dict[str, int]) -> dict:
    result: dict[str, dict] = {"by_family_opponent": {}, "macro_by_k": {}}
    macro_cells: dict[int, list[float]] = {k: [] for k in KS}
    for slot, family in SLOT_TO_NAME.items():
        for opponent in OPPONENTS:
            local = np.asarray([j for j, row in enumerate(rows)
                                if OP_TO_SLOT[int(data["action_type"][row])] == slot
                                and str(data["opponent"][row]) == opponent], dtype=np.int64)
            if not len(local):
                continue
            cell: dict[str, object] = {"n_labels": int(len(local)), "hits": {}}
            for k in KS:
                hits_mask = (ranks[local] >= 0) & (ranks[local] < k)
                hits = int(hits_mask.sum())
                available = np.minimum(k, selected_maxk[local])
                proposal_count = int(available.sum())
                recall = hits / len(local)
                precision = hits / proposal_count if proposal_count else 0.0
                reciprocal_rank = np.zeros(len(local), dtype=np.float64)
                valid = ranks[local] >= 0
                reciprocal_rank[valid] = 1.0 / (ranks[local][valid] + 1)
                cell["hits"][str(k)] = {
                    "hits": hits, "recall": recall, "precision": precision,
                    "mrr": float(np.mean(reciprocal_rank)),
                    "proposal_count": proposal_count,
                    "eligible_fraction_of_all_opponent_decisions": hits / max(1, opponent_totals[opponent]),
                }
                macro_cells[k].append(recall)
            result["by_family_opponent"][f"{family}::{opponent}"] = cell
    for k in KS:
        result["macro_by_k"][str(k)] = float(np.mean(macro_cells[k])) if macro_cells[k] else None
    result["macro_cells"] = {str(k): len(macro_cells[k]) for k in KS}
    return result


def _bootstrap_seed_ci(data: dict[str, np.ndarray], rows: np.ndarray, ranks: np.ndarray,
                       selected: np.ndarray, *, proposal: str, seed_salt: int,
                       repeats: int = 2000) -> dict:
    rng = np.random.default_rng(seed_salt)
    out = {}
    for slot, family in SLOT_TO_NAME.items():
        for opponent in OPPONENTS:
            local = np.asarray([j for j, row in enumerate(rows)
                                if OP_TO_SLOT[int(data["action_type"][row])] == slot
                                and str(data["opponent"][row]) == opponent], dtype=np.int64)
            seeds = sorted({int(data["seed"][rows[j]]) for j in local})
            if not seeds:
                continue
            k_samples: dict[str, list[float]] = {str(k): [] for k in KS}
            by_seed = {}
            for seed in seeds:
                loc = [j for j in local if int(data["seed"][rows[j]]) == seed]
                by_seed[seed] = {
                    k: (int(np.sum((ranks[loc] >= 0) & (ranks[loc] < k))),
                        int(np.minimum(k, selected[loc]).sum()), len(loc))
                    for k in KS
                }
            for _ in range(repeats):
                sample = rng.choice(seeds, size=len(seeds), replace=True)
                for k in KS:
                    hits = sum(by_seed[int(seed)][k][0] for seed in sample)
                    total = sum(by_seed[int(seed)][k][2] for seed in sample)
                    k_samples[str(k)].append(hits / total if total else 0.0)
            out[f"{family}::{opponent}"] = {
                "seed_clusters": len(seeds),
                "seed_cluster_bootstrap_repeats": repeats,
                "recall_ci95": {
                    k: [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
                    for k, vals in k_samples.items()
                },
            }
    return out


def _rank_model(data: dict[str, np.ndarray], rows: np.ndarray, model, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    model.eval()
    ranks = np.full(len(rows), -1, dtype=np.int32)
    selected = np.zeros(len(rows), dtype=np.int32)
    legal_counts = np.zeros(len(rows), dtype=np.int32)
    with torch.no_grad():
        for start in range(0, len(rows), 128):
            batch_rows = rows[start:start + 128]
            board = torch.as_tensor(data["board"][batch_rows], dtype=torch.float32, device=device)
            stats = torch.as_tensor(data["stats"][batch_rows], dtype=torch.float32, device=device)
            logits = model(board, stats).cpu().numpy()
            for offset, row in enumerate(batch_rows):
                slot = OP_TO_SLOT[int(data["action_type"][row])]
                mask = data["legal_mask"][row, slot].astype(bool, copy=False)
                score = np.where(mask, logits[offset, slot], -np.inf)
                order = np.argsort(-score, axis=None, kind="stable")
                x, y = map(int, data["action_xy"][row])
                target = int(np.flatnonzero(order == x * 19 + y)[0])
                ranks[start + offset] = target
                selected[start + offset] = min(KS[-1], int(mask.sum()))
                legal_counts[start + offset] = int(mask.sum())
    return ranks, selected, legal_counts


def _macro_recall1(metrics: dict) -> float:
    value = metrics["macro_by_k"]["1"]
    return float(value) if value is not None else float("-inf")


def _prepare_arrays(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    family = _slot_array(data)
    target = data["action_xy"][:, 0].astype(np.int64) * 19 + data["action_xy"][:, 1].astype(np.int64)
    return family, target, np.arange(len(target), dtype=np.int64)


def _train_one(data: dict[str, np.ndarray], validation: dict[str, np.ndarray],
               train_rows: np.ndarray, val_rows: np.ndarray, seed: int, out_dir: Path,
               opponent_totals: dict[str, int], device: str) -> dict:
    import copy
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    if set(np.unique(data["split"]).tolist()) != {"train"}:
        raise RuntimeError("_train_one data must contain train rows only")
    if set(np.unique(validation["split"]).tolist()) != {"validation"}:
        raise RuntimeError("_train_one validation data must contain validation rows only")
    train_seeds = set(map(int, np.unique(data["seed"])))
    validation_seeds = set(map(int, np.unique(validation["seed"])))
    if train_seeds & validation_seeds:
        raise RuntimeError(f"train/validation seed leakage: {sorted(train_seeds & validation_seeds)}")
    if len(train_rows) != len(data["action_type"]) or len(val_rows) != len(validation["action_type"]):
        raise RuntimeError("row indices do not cover their actual train/validation arrays")

    model = ProposalCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    slot_all, target_all, _ = _prepare_arrays(data)
    best_score = float("-inf")
    best_epoch = 0
    best_state = None
    best_metrics = None
    stale = 0
    history_path = out_dir / f"seed{seed}_metrics.jsonl"
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            order = torch.randperm(len(train_rows), generator=generator).numpy()
            epoch_losses = []
            for start in range(0, len(order), 128):
                batch_rows = train_rows[order[start:start + 128]]
                board = torch.as_tensor(data["board"][batch_rows], dtype=torch.float32, device=device)
                stats = torch.as_tensor(data["stats"][batch_rows], dtype=torch.float32, device=device)
                mask = torch.as_tensor(data["legal_mask"][batch_rows], dtype=torch.bool, device=device)
                slots = torch.as_tensor(slot_all[batch_rows], dtype=torch.long, device=device)
                target = torch.as_tensor(target_all[batch_rows], dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(board, stats)
                row_index = torch.arange(len(batch_rows), device=device)
                selected = logits[row_index, slots].flatten(start_dim=1)
                selected_mask = mask[row_index, slots].flatten(start_dim=1)
                if not bool(selected_mask[row_index, target].all()):
                    raise RuntimeError("masked target absent from legal positions")
                selected = selected.masked_fill(~selected_mask, -1e4)
                loss = F.cross_entropy(selected, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))

            val_ranks, val_selected, val_legal = _rank_model(validation, val_rows, model, device)
            val_metrics = _metrics_from_ranks(validation, val_rows, val_ranks, val_selected, val_legal, opponent_totals)
            score = _macro_recall1(val_metrics)
            row = {"seed": seed, "epoch": epoch, "train_loss": float(np.mean(epoch_losses)),
                   "validation_macro_recall_at_1": score, "validation": val_metrics}
            history.write(json.dumps(row, ensure_ascii=False) + "\n")
            history.flush()
            print(f"[train seed={seed}] epoch={epoch} loss={row['train_loss']:.5f} "
                  f"val_macro_r1={score:.5f}", flush=True)
            previous_best = best_score
            if score > best_score + 1e-12:
                best_score = score
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_metrics = val_metrics
            if score >= previous_best + MIN_IMPROVEMENT or not np.isfinite(previous_best):
                stale = 0
            else:
                stale += 1
            if stale >= PATIENCE:
                print(f"[early-stop seed={seed}] epoch={epoch} best_epoch={best_epoch} "
                      f"best_val_macro_r1={best_score:.5f}", flush=True)
                break
    if best_state is None:
        raise RuntimeError(f"seed {seed} did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    return {"seed": seed, "best_epoch": best_epoch, "best_validation_macro_recall_at_1": best_score,
            "best_validation_metrics": best_metrics, "state_dict": best_state, "model": model}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="training_history/expert_single_actions_20261210_catalog")
    parser.add_argument("--out-dir", default="training_history/expert_proposal_training_20261210")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if args.device == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    data_dir = (ROOT / args.data_dir).resolve()
    out_dir = (ROOT / args.out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"output already exists; choose a fresh path: {out_dir}")
    out_dir.mkdir(parents=True)
    manifest, census, records = _load_metadata(data_dir)
    if not manifest.get("catalog_baselines"):
        raise ValueError("dataset manifest lacks --catalog-baselines; re-extract to a fresh output directory")
    print(f"[data] train_games={len(records['train'])} val_games={len(records['validation'])} "
          f"locked_games={len(records['locked_test'])} locked labels are not loaded yet", flush=True)
    train = _load_split(data_dir, records["train"])
    val = _load_split(data_dir, records["validation"])
    _canonicalize_stats(train)
    _canonicalize_stats(val)
    if set(np.unique(train["split"]).tolist()) != {"train"} or set(np.unique(val["split"]).tolist()) != {"validation"}:
        raise RuntimeError("seed-group split metadata does not match train/validation partitions")
    train_rows = np.arange(len(train["action_type"]), dtype=np.int64)
    val_rows = np.arange(len(val["action_type"]), dtype=np.int64)
    train_frequency = _frequency_ranks(train)
    opponent_totals = {name: 0 for name in OPPONENTS}
    for game in census["games"]:
        opponent_totals[str(game["opponent"])] += int(game["decision_census"]["expert_decisions"])
    training_baselines = {}
    for split_name, data, rows in (("validation", val, val_rows),):
        freq_ranks, freq_sel, freq_legal = _target_rank(data, rows, "frequency", train_frequency)
        cat_ranks, cat_sel, cat_legal = _target_rank(data, rows, "catalog")
        training_baselines[split_name] = {
            "frequency": _metrics_from_ranks(data, rows, freq_ranks, freq_sel, freq_legal, opponent_totals),
            "catalog": _metrics_from_ranks(data, rows, cat_ranks, cat_sel, cat_legal, opponent_totals),
        }

    started = time.time()
    trained = []
    for seed in TRAIN_SEEDS:
        trained.append(_train_one(train, val, train_rows, val_rows, seed, out_dir, opponent_totals, args.device))
    trained.sort(key=lambda item: (-item["best_validation_macro_recall_at_1"], item["best_epoch"], item["seed"]))
    selected = trained[0]
    checkpoint_path = out_dir / "best_validation_provisional.pt"
    selected_model = selected["model"]
    checkpoint = {
        "model_state": selected["state_dict"],
        "model_config": {"board_channels": 28, "stats_dim": 42, "width": 32,
                         "conv_layers": 4, "spatial_shape": [19, 19],
                         "output_slots": ["BUILD", "DOWNGRADE"],
                         "stats_transform": "assert raw [36:40] matches player; replace with [1,0,1,0]; preserve [40:42]"},
        "training": {"seed": selected["seed"], "best_epoch": selected["best_epoch"],
                     "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                     "selection_metric": "validation macro recall@1 over BUILD/DOWNGRADE × runnerup/champion",
                     "best_validation_macro_recall_at_1": selected["best_validation_macro_recall_at_1"]},
        "data_manifest_sha256": _sha256(data_dir / "manifest.json"),
        "dataset_census_sha256": _sha256(data_dir / "census.json"),
        "training_seeds": list(TRAIN_SEEDS),
        "locked_test_opened_after_checkpoint": True,
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"[selected] seed={selected['seed']} epoch={selected['best_epoch']} "
          f"val_macro_r1={selected['best_validation_macro_recall_at_1']:.5f} "
          f"checkpoint={checkpoint_path}", flush=True)

    # Locked-test files and labels are read only after checkpoint selection/final save.
    locked = _load_split(data_dir, records["locked_test"])
    _canonicalize_stats(locked)
    if set(np.unique(locked["split"]).tolist()) != {"locked_test"}:
        raise RuntimeError("locked-test files contain a different split")
    test_rows = np.arange(len(locked["action_type"]), dtype=np.int64)
    model_ranks, model_sel, model_legal = _rank_model(locked, test_rows, selected_model, args.device)
    model_metrics = _metrics_from_ranks(locked, test_rows, model_ranks, model_sel, model_legal, opponent_totals)
    model_ci = _bootstrap_seed_ci(locked, test_rows, model_ranks, model_sel,
                                  proposal="learned", seed_salt=20261210)
    freq_ranks, freq_sel, freq_legal = _target_rank(locked, test_rows, "frequency", train_frequency)
    cat_ranks, cat_sel, cat_legal = _target_rank(locked, test_rows, "catalog")
    uniform_ranks, uniform_sel, uniform_legal = _target_rank(locked, test_rows, "uniform")
    baseline_metrics = {
        "uniform_legal_expected": _metrics_from_ranks(
            locked, test_rows,
            np.asarray([-1 if rank == -2 else rank for rank in uniform_ranks], dtype=np.int32),
            uniform_sel, uniform_legal, opponent_totals,
        ),
        "train_only_position_frequency": _metrics_from_ranks(
            locked, test_rows, freq_ranks, freq_sel, freq_legal, opponent_totals,
        ),
        "ActionCatalog_simple": _metrics_from_ranks(
            locked, test_rows, cat_ranks, cat_sel, cat_legal, opponent_totals,
        ),
    }
    # Replace the pseudo ranks with exact random expected recall and precision.
    uniform_expected = {"by_family_opponent": {}, "macro_by_k": {}, "macro_cells": {}}
    for slot, family in SLOT_TO_NAME.items():
        for opponent in OPPONENTS:
            local = np.asarray([i for i, row in enumerate(test_rows)
                                if OP_TO_SLOT[int(locked["action_type"][row])] == slot
                                and str(locked["opponent"][row]) == opponent], dtype=np.int64)
            if not len(local):
                continue
            legal_counts = uniform_legal[local]
            cell = {"n_labels": int(len(local)), "hits": {}}
            for k in KS:
                expected_hits = float(np.sum(np.minimum(k, legal_counts) / legal_counts))
                proposals = int(np.minimum(k, legal_counts).sum())
                recall = expected_hits / len(local)
                cell["hits"][str(k)] = {
                    "expected_hits": expected_hits, "recall": recall,
                    "precision": expected_hits / proposals if proposals else 0.0,
                    "mrr": None, "proposal_count": proposals,
                    "eligible_fraction_of_all_opponent_decisions": expected_hits / opponent_totals[opponent],
                }
                uniform_expected["macro_by_k"].setdefault(str(k), []).append(recall)
            uniform_expected["by_family_opponent"][f"{family}::{opponent}"] = cell
    uniform_expected["macro_cells"] = {k: len(v) for k, v in uniform_expected["macro_by_k"].items()}
    uniform_expected["macro_by_k"] = {k: float(np.mean(v)) for k, v in uniform_expected["macro_by_k"].items()}
    baseline_metrics["uniform_legal_expected"] = uniform_expected
    selected_val = selected["best_validation_metrics"]
    decision = {
        "beats_uniform_macro_recall_at_1": model_metrics["macro_by_k"]["1"] > uniform_expected["macro_by_k"]["1"],
        "beats_train_only_frequency_macro_recall_at_1": model_metrics["macro_by_k"]["1"] > baseline_metrics["train_only_position_frequency"]["macro_by_k"]["1"],
        "beats_catalog_macro_recall_at_1": model_metrics["macro_by_k"]["1"] > baseline_metrics["ActionCatalog_simple"]["macro_by_k"]["1"],
        "eligible_for_future_strength_plan": all((
            model_metrics["macro_by_k"]["1"] > uniform_expected["macro_by_k"]["1"],
            model_metrics["macro_by_k"]["1"] > baseline_metrics["train_only_position_frequency"]["macro_by_k"]["1"],
            model_metrics["macro_by_k"]["1"] > baseline_metrics["ActionCatalog_simple"]["macro_by_k"]["1"],
        )),
        "ordinary_menu_overlap": "unknown / not measured",
        "full_policy_accuracy": "not measured: HOLD/multi-op states have no stored feature rows",
        "strength_claim": False,
    }
    result = {
        "plan": "docs/plan_expert_proposal_training_20261210.md",
        "data_dir": str(data_dir.relative_to(ROOT)),
        "data_manifest_sha256": checkpoint["data_manifest_sha256"],
        "locked_test_split_seeds": sorted({int(x) for x in locked["seed"]}),
        "split_seed_counts": manifest["seed_split"]["counts"],
        "training": [{k: v for k, v in item.items() if k not in ("state_dict", "model")}
                     for item in trained],
        "selected_validation": selected_val,
        "validation_baselines_train_only": training_baselines["validation"],
        "locked_test_model": model_metrics,
        "locked_test_seed_cluster_ci": model_ci,
        "locked_test_baselines": baseline_metrics,
        "decision": decision,
        "elapsed_seconds": time.time() - started,
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "runtime": {"device": args.device, "torch_threads": 1, "train_seeds": list(TRAIN_SEEDS),
                    "max_epochs": MAX_EPOCHS, "patience": PATIENCE},
    }
    (out_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = out_dir / "summary.md"
    lines = [
        "# 专家补充提案器离线评估（自动生成）", "",
        f"选择的模型：seed `{selected['seed']}` / epoch `{selected['best_epoch']}`；validation 四单元 macro Recall@1 = `{selected['best_validation_macro_recall_at_1']:.4f}`。",
        "", "## Locked test macro recall", "", "| 提案方法 | Recall@1 | Recall@2 | Recall@4 |", "|---|---:|---:|---:|",
    ]
    for name, metrics in (("Learned", model_metrics), ("Uniform expected", uniform_expected),
                          ("Train-only frequency", baseline_metrics["train_only_position_frequency"]),
                          ("ActionCatalog simple", baseline_metrics["ActionCatalog_simple"])):
        cells = metrics["macro_by_k"]
        lines.append(f"| {name} | {cells['1']:.4f} | {cells['2']:.4f} | {cells['4']:.4f} |")
    lines += ["", "## Decision and limits", "",
              f"Future mirror follow-up gate: `{decision['eligible_for_future_strength_plan']}`.",
              "This measures candidate coverage of expert single-operation BUILD/DOWNGRADE labels, not action value or win rate. "
              "C002 ordinary-menu overlap, HOLD/multi-op input states, and external strength were not measured.",
              "All test intervals are seed-clustered; runnerup has 3 locked-test seed clusters and champion has 4, so intervals are descriptive with very few independent clusters."]
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[locked-test] learned={model_metrics['macro_by_k']} "
          f"uniform={uniform_expected['macro_by_k']} frequency={baseline_metrics['train_only_position_frequency']['macro_by_k']} "
          f"catalog={baseline_metrics['ActionCatalog_simple']['macro_by_k']}", flush=True)
    print(f"[done] output={out_dir} checkpoint_sha256={result['checkpoint_sha256']} "
          f"future_gate={decision['eligible_for_future_strength_plan']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
