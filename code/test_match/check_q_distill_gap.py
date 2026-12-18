"""Measure train/validation gap for the matched Q-distillation checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for item in (ROOT, ROOT / "code", ROOT / "Ant-Game", HERE):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import eval_future_q_distill as future_eval  # noqa: E402
from my_ai.az_intent.train_adaptive_position_distill import load_rows, manifest, summarize  # noqa: E402
from my_ai.az_intent.ppo_position_future import FuturePositionNet, load_position_checkpoint  # noqa: E402

TRAIN_ITERS = tuple(range(1, 9))
VAL_ITERS = (9, 10, 11)
Q_TEMPERATURE = 0.25
BATCH_SIZE = 256


def load_metadata(path: Path) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or not isinstance(blob.get("model_state"), dict):
        raise ValueError(f"invalid Q-distillation checkpoint: {path}")
    if blob.get("target") != "q":
        raise ValueError(f"checkpoint is not a Q target: {path} target={blob.get('target')!r}")
    if "val" not in blob or not isinstance(blob["val"], dict):
        raise ValueError(f"checkpoint has no stored validation report: {path}")
    train_iters = tuple(blob.get("train_iters", ()))
    val_iters = tuple(blob.get("val_iters", ()))
    temperature = float(blob.get("q_temperature", float("nan")))
    if train_iters != TRAIN_ITERS or val_iters != VAL_ITERS:
        raise ValueError(f"checkpoint split mismatch for {path}: train={train_iters}, val={val_iters}")
    if abs(temperature - Q_TEMPERATURE) > 1e-8:
        raise ValueError(f"checkpoint Q temperature mismatch for {path}: {temperature}")
    return {"blob": blob, "train_iters": train_iters, "val_iters": val_iters,
            "q_temperature": temperature}


def eval_arm(name: str, path: Path, device: str, train_rows: dict, train_cache,
             batch_size: int) -> dict:
    meta = load_metadata(path)
    blob = meta["blob"]
    if name == "baseline":
        net = future_eval.load_baseline(path, device)
        if blob.get("format") not in ("adaptive_position_distill/1", "ppo_independent_position/1"):
            raise ValueError(f"unexpected baseline checkpoint format: {blob.get('format')!r}")
        if train_cache is not None:
            raise AssertionError("baseline evaluation must not consume future cache")
    else:
        net = load_position_checkpoint(path, device=device)
        if not isinstance(net, FuturePositionNet) or net.future_variant != name:
            raise ValueError(f"{name} checkpoint has incompatible future variant")
        if blob.get("format") != "ppo_independent_position_future/1":
            raise ValueError(f"unexpected future checkpoint format: {blob.get('format')!r}")

    train_report = summarize(net, train_rows, "q", device, batch_size,
                             future_cache=train_cache)
    return {"checkpoint": str(path), "format": blob.get("format"),
            "best_epoch": blob.get("best_epoch"), "train": train_report,
            # Keep the exact stored held-out report used for model selection.
            "val": blob["val"],
            "split": {"train_iters": list(meta["train_iters"]),
                      "val_iters": list(meta["val_iters"]),
                      "q_temperature": meta["q_temperature"]}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--future-cache", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--linear", type=Path, required=True)
    parser.add_argument("--conv3d", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(2)

    train_files, val_files = manifest(args.data_dir, TRAIN_ITERS, VAL_ITERS)
    train_rows = load_rows(train_files, q_temperature=Q_TEMPERATURE)
    from my_ai.az_intent.distill_future_cache import FutureCache

    train_cache = FutureCache(args.future_cache, train_files)
    if len(train_cache) != len(train_rows["cls"]):
        raise RuntimeError("training future-cache rows do not align with filtered load_rows order")

    report = {
        "data_dir": str(args.data_dir), "future_cache": str(args.future_cache),
        "train_iters": list(TRAIN_ITERS), "val_iters": list(VAL_ITERS),
        "q_temperature": Q_TEMPERATURE, "train_games": len(train_files),
        "val_games": len(val_files), "train_samples": int(len(train_rows["cls"])),
        "batch_size": args.batch_size,
        "baseline": eval_arm("baseline", args.baseline, args.device, train_rows,
                              None, args.batch_size),
        "linear": eval_arm("linear", args.linear, args.device, train_rows,
                           train_cache, args.batch_size),
        "conv3d": eval_arm("conv3d", args.conv3d, args.device, train_rows,
                           train_cache, args.batch_size),
    }
    val_sizes = {name: report[name]["val"].get("all", {}).get("n")
                 for name in ("baseline", "linear", "conv3d")}
    if None in val_sizes.values() or len(set(val_sizes.values())) != 1:
        raise RuntimeError(f"checkpoint validation reports do not align: {val_sizes}")
    report["val_samples"] = int(next(iter(val_sizes.values())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("baseline", "linear", "conv3d"):
        arm = report[name]
        print(f"[{name}] best_epoch={arm['best_epoch']} train_balanced_ce="
              f"{arm['train']['balanced_ce']:.6f} val_balanced_ce="
              f"{arm['val']['balanced_ce']:.6f}", flush=True)
    print(f"[saved] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
