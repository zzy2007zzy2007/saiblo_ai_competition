"""Compare Q and visit-count position distillation on completed PPO sidecars."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
for item in (ROOT, ROOT / "Ant-Game", ROOT / "code"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from my_ai.az_intent.train_pos_rng import make_small_posnet  # noqa: E402

SPATIAL_CLASSES = frozenset((0, 17, 18, 19, 20))
FORMAT = "adaptive_position_distill/1"
FUTURE_FORMAT = "ppo_independent_position_future/1"


def manifest(data_dir: Path, train_iters: tuple[int, ...],
             val_iters: tuple[int, ...]) -> tuple[list[Path], list[Path]]:
    by_iter = {}
    for it in (*train_iters, *val_iters):
        files = sorted(data_dir.glob(f"iter{it:04d}_game*_seed*.npz"))
        if len(files) != 64:
            raise RuntimeError(f"iter {it}: expected 64 completed game files, found {len(files)}")
        by_iter[it] = files
    return ([p for it in train_iters for p in by_iter[it]],
            [p for it in val_iters for p in by_iter[it]])


def load_rows(files: list[Path], *, q_temperature: float, max_samples: int = 0,
              include_quiet: bool = False) -> dict:
    quiet_rows = []
    boards, classes, masks, qs, ns, tq, tn = [], [], [], [], [], [], []
    selected, sizes, counters = [], [], Counter()
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            file_boards = z["board"]
            cls = z["cls"]
            offsets = z["offsets"]
            ops = z["candidate_ops"]
            q = z["q"]
            if include_quiet:
                quiet = z["quiet"]
                if quiet.shape != q.shape or not np.isfinite(quiet).all():
                    raise ValueError(f"invalid quiet scores in {path}")
            visits = z["random_visits"]
            file_selected = z["selected"]
            if len(offsets) != len(cls) + 1 or offsets[-1] != len(ops) or len(q) != len(ops):
                raise AssertionError(f"invalid offsets in {path}")
            for i, c0 in enumerate(cls):
                c = int(c0)
                if c not in SPATIAL_CLASSES:
                    counters[f"skipped_{c}"] += 1
                    continue
                lo, hi = int(offsets[i]), int(offsets[i + 1])
                xy = np.asarray(ops[lo:hi, 1:3], dtype=np.int32)
                if len(xy) < 2 or np.any(xy < 0) or np.any(xy >= 19):
                    raise AssertionError(f"invalid spatial candidates in {path}, row {i}")
                cells = xy[:, 0] * 19 + xy[:, 1]
                if len(np.unique(cells)) != len(cells):
                    raise AssertionError(f"duplicate spatial candidate in {path}, row {i}")
                qi = np.asarray(q[lo:hi], dtype=np.float32)
                ni = np.asarray(visits[lo:hi], dtype=np.float32) + 1.0
                if not np.isfinite(qi).all() or np.any(ni < 1):
                    raise AssertionError(f"invalid Q/N in {path}, row {i}")
                qi0 = np.exp(np.clip((qi - qi.max()) / q_temperature, -80, 0))
                qi0 /= qi0.sum()
                ni /= ni.sum()
                mask = np.zeros(361, dtype=np.bool_)
                mask[cells] = True
                qrow = np.full(361, -np.inf, dtype=np.float32)
                if include_quiet:
                    silent = qrow.copy()
                    silent[cells] = quiet[lo:hi]
                    quiet_rows.append(silent)
                qrow[cells] = qi
                nrow = np.zeros(361, dtype=np.float32)
                nrow[cells] = ni
                qtarget = np.zeros(361, dtype=np.float32)
                qtarget[cells] = qi0
                boards.append(file_boards[i])
                classes.append(c)
                masks.append(mask)
                qs.append(qrow)
                ns.append(nrow)
                tq.append(qtarget)
                tn.append(nrow)
                selected.append(int(cells[int(file_selected[i])]))
                sizes.append(len(cells))
                counters[c] += 1
                if max_samples and len(boards) >= max_samples:
                    break
        if max_samples and len(boards) >= max_samples:
            break
    if not boards:
        raise RuntimeError("no spatial position samples")
    rows = {"board": np.stack(boards), "cls": np.asarray(classes, dtype=np.int64),
            "mask": np.stack(masks), "q": np.stack(qs), "n": np.stack(ns),
            "target_q": np.stack(tq), "target_n": np.stack(tn),
            "selected": np.asarray(selected, dtype=np.int64),
            "size": np.asarray(sizes, dtype=np.int16), "counts": dict(counters)}
    if not np.allclose(rows["target_q"].sum(1), 1, atol=1e-5):
        raise AssertionError("Q targets do not sum to 1")
    if not np.allclose(rows["target_n"].sum(1), 1, atol=1e-5):
        raise AssertionError("N targets do not sum to 1")
    if not np.all(rows["mask"][np.arange(len(boards)), rows["selected"]]):
        raise AssertionError("selected action is not a legal candidate")
    if include_quiet:
        rows["quiet"] = np.stack(quiet_rows)
        weights = (rows["quiet"] - rows["quiet"].max(1, keepdims=True)) / q_temperature
        np.clip(weights, -80, 0, out=weights)
        np.exp(weights, out=weights)
        weights[~rows["mask"]] = 0
        weights /= weights.sum(1, keepdims=True)
        rows["target_quiet"] = weights
    return rows


def batches(rows: dict, indices: np.ndarray, device: str, target_name: str,
            future_cache=None) -> tuple:
    board = torch.from_numpy(rows["board"][indices].astype(np.float32)).to(device)
    cls = torch.from_numpy(rows["cls"][indices]).to(device)
    mask = torch.from_numpy(rows["mask"][indices]).to(device)
    target = torch.from_numpy(rows[f"target_{target_name}"][indices]).to(device)
    future = future_cache.batch(indices, device) if future_cache is not None else None
    return board, cls, mask, target, future


def logits_for(net, board, cls, mask, future=None):
    out = net(board, **(future or {}))["action_map"][torch.arange(len(cls), device=board.device), cls]
    return out.reshape(-1, 361).masked_fill(~mask, -1e9)


def summarize(net, rows: dict, target_name: str, device: str, batch_size: int,
              future_cache=None) -> dict:
    net.eval()
    all_pred, all_scores, ce = [], [], []
    with torch.no_grad():
        for ix in np.array_split(np.arange(len(rows["cls"])),
                                 max(1, int(np.ceil(len(rows["cls"]) / batch_size)))):
            board, cls, mask, target, future = batches(rows, ix, device, target_name,
                                                       future_cache=future_cache)
            logp = torch.log_softmax(logits_for(net, board, cls, mask, future), dim=1)
            all_pred.append(logp.argmax(1).cpu().numpy())
            all_scores.append(logp.cpu().numpy())
            ce.append((-(target * logp).sum(1)).cpu().numpy())
    pred = np.concatenate(all_pred)
    scores = np.concatenate(all_scores)
    loss = np.concatenate(ce)
    if target_name == "quiet":
        rows = dict(rows, q=rows["quiet"])
    oracle_q = rows["q"].max(1)
    got_q = rows["q"][np.arange(len(pred)), pred]
    q_argmax = rows["q"].argmax(1)
    q_max = oracle_q
    q_top_mask = rows["mask"] & (rows["q"] == q_max[:, None])
    # Stable sorting makes ties deterministic; Recall@K only asks whether any
    # exact-float32 teacher-max legal cell appears in the network's top K.
    ranked = np.argsort(-scores, axis=1, kind="stable")
    n_argmax = rows["n"].argmax(1)
    random_q = np.where(rows["mask"], rows["q"], 0).sum(1) / rows["size"]
    selected_q = rows["q"][np.arange(len(pred)), rows["selected"]]

    def group(ix):
        recall = {}
        for k in (8, 24):
            topk = ranked[:, :k]
            recall[f"q_recall@{k}_pct"] = float(
                q_top_mask[np.arange(len(pred))[:, None], topk][ix].any(1).mean() * 100)
        if target_name == "quiet":
            return {"n": int(ix.sum()), "teacher_ce": float(loss[ix].mean()),
                    "quiet_top1_pct": float((got_q[ix] == oracle_q[ix]).mean() * 100),
                    "quiet_regret_mean": float((oracle_q[ix] - got_q[ix]).mean()),
                    **{k.replace("q_", "quiet_"): v for k, v in recall.items()}}
        return {"n": int(ix.sum()), "teacher_ce": float(loss[ix].mean()), **recall,
                "q_top1_pct": float((pred[ix] == q_argmax[ix]).mean() * 100),
                "n_top1_pct": float((pred[ix] == n_argmax[ix]).mean() * 100),
                "q_regret_mean": float((oracle_q[ix] - got_q[ix]).mean()),
                "random_q_regret_mean": float((oracle_q[ix] - random_q[ix]).mean()),
                "search_chosen_q_regret_mean": float((oracle_q[ix] - selected_q[ix]).mean())}
    is_build = rows["cls"] == 0
    is_super = np.isin(rows["cls"], [17, 18, 19, 20])
    groups = {"all": group(np.ones(len(pred), dtype=bool)), "build": group(is_build),
              "super": group(is_super)}
    groups.update({str(c): group(rows["cls"] == c) for c in sorted(set(rows["cls"]))})
    groups["balanced_ce"] = (groups["build"]["teacher_ce"] + groups["super"]["teacher_ce"]) / 2
    return groups


def training_indices(rows: dict, rng: np.random.Generator) -> np.ndarray:
    build = np.flatnonzero(rows["cls"] == 0)
    other = np.flatnonzero(rows["cls"] != 0)
    if not len(build) or not len(other):
        raise RuntimeError("class-balanced training needs build and superweapon samples")
    half = len(rows["cls"]) // 2
    chosen = np.concatenate((rng.choice(build, half, replace=True),
                             rng.choice(other, len(rows["cls"]) - half, replace=True)))
    rng.shuffle(chosen)
    return chosen


def train_arm(name: str, initial: dict | None, train: dict, val: dict, args, out_dir: Path,
              train_future_cache=None, val_future_cache=None) -> dict:
    torch.manual_seed(args.seed)
    if train_future_cache is not None:
        from my_ai.az_intent.ppo_position_future import FuturePositionNet

        net = FuturePositionNet(variant=args.future_variant, train_base=True).to(args.device)
    else:
        net = make_small_posnet(in_ch=28, ch=32, n_conv=6, n_out=24, dropout=0.0).to(args.device)
        net.load_state_dict(initial, strict=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.95))
    rng = np.random.default_rng(args.seed + 119)
    before = summarize(net, val, name, args.device, args.batch_size,
                       future_cache=val_future_cache)
    print(f"[{name}] epoch=0 val={json.dumps(before, ensure_ascii=False)}", flush=True)
    best_ce, best_epoch, best_state, best_report = before["balanced_ce"], 0, copy.deepcopy(net.state_dict()), before
    fixed_epoch_report = None
    for epoch in range(1, args.epochs + 1):
        order = training_indices(train, rng)
        net.train()
        loss_sum = 0.0
        for ix in np.array_split(order, int(np.ceil(len(order) / args.batch_size))):
            board, cls, mask, target, future = batches(
                train, ix, args.device, name, future_cache=train_future_cache)
            logits = logits_for(net, board, cls, mask, future)
            logp = torch.log_softmax(logits, dim=1)
            loss = -(target * logp).sum(1).mean()
            if name == "q" and args.top1_aux_weight > 0:
                q = torch.from_numpy(train["q"][ix].copy()).to(args.device)
                teacher_max = q.max(1, keepdim=True).values
                top_mask = mask & (q == teacher_max)
                # Sum probability over every exact float32 teacher-max legal cell.
                top_mass = (logp.exp() * top_mask).sum(1).clamp_min(1e-12)
                aux_loss = -top_mass.log().mean()
                loss = loss + args.top1_aux_weight * aux_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach()) * len(ix)
        report = summarize(net, val, name, args.device, args.batch_size,
                           future_cache=val_future_cache)
        if epoch == 6:
            fixed_epoch_report = report
        print(f"[{name}] epoch={epoch} train_loss={loss_sum/len(order):.5f} "
              f"val={json.dumps(report, ensure_ascii=False)}", flush=True)
        if report["balanced_ce"] < best_ce:
            best_ce, best_epoch, best_state, best_report = (report["balanced_ce"], epoch,
                                                            copy.deepcopy(net.state_dict()), report)
    path = out_dir / f"position_{name}.pt"
    future_mode = train_future_cache is not None
    checkpoint = {"format": FUTURE_FORMAT if future_mode else FORMAT,
                "target": name, "model_state": best_state,
                "spec": {"in_ch": 28, "ch": 32, "n_conv": 6, "n_out": 24, "dropout": 0.0},
                "best_epoch": best_epoch, "val": best_report,
                "train_iters": list(args.train_iters), "val_iters": list(args.val_iters),
                "q_temperature": args.q_temperature,
                "top1_aux_weight": args.top1_aux_weight if name == "q" else 0.0}
    if future_mode:
        checkpoint["config"] = {"future_variant": args.future_variant, "train_base": True}
        checkpoint["train_config"] = {"epochs": args.epochs, "batch_size": args.batch_size,
                                       "lr": args.lr, "seed": args.seed,
                                       "q_temperature": args.q_temperature,
                                       "top1_aux_weight": args.top1_aux_weight,
                                       "train_iters": list(args.train_iters),
                                       "val_iters": list(args.val_iters)}
    extra = {}
    if args.games_per_iter < 64:
        checkpoint["subset"] = args.subset
    if args.games_per_iter < 64 or name == "quiet":
        net.load_state_dict(best_state)
        extra["train_at_best"] = summarize(net, train, name, args.device, args.batch_size,
                                          future_cache=train_future_cache)
    torch.save(checkpoint, path)
    return {"checkpoint": str(path), "best_epoch": best_epoch, "initial": before,
            "best": best_report, "epoch6": fixed_epoch_report, **extra}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-iters", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--games-per-iter", type=int, default=64,
                    help="Nested training subset per iteration, validation stays complete")
    ap.add_argument("--subset-seed", type=int, default=20261214)
    ap.add_argument("--val-iters", type=int, nargs="+", default=[4])
    ap.add_argument("--q-temperature", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-samples", type=int, default=0, help="smoke only; per split")
    ap.add_argument("--top1-aux-weight", type=float, default=0.0,
                    help="Q arm auxiliary weight on mass assigned to exact teacher-max legal cells")
    ap.add_argument("--future-cache", type=Path, default=None,
                    help="enable quiet-future Q distillation using a prepared cache directory")
    ap.add_argument("--future-variant", choices=("linear", "conv3d"),
                    help="future board encoder (default with --future-cache: conv3d)")
    ap.add_argument("--arms", nargs="+", choices=("q", "n", "quiet"), default=("q", "n"),
                    help="arms to train; default preserves the historical Q/N run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.q_temperature <= 0 or args.epochs < 1 or args.batch_size < 1 or args.top1_aux_weight < 0:
        ap.error("invalid temperature, epochs, or batch size")
    if set(args.val_iters) & set(args.train_iters):
        ap.error("validation iters must be excluded from training")
    if args.future_variant and args.future_cache is None:
        ap.error("--future-variant requires --future-cache")
    if args.future_cache is not None and args.future_variant is None:
        args.future_variant = "conv3d"
    if args.future_cache is not None and args.arms not in (["q"], ["quiet"]):
        ap.error("--future-cache requires --arms q or --arms quiet")
    if "quiet" in args.arms and args.top1_aux_weight:
        ap.error("quiet distillation uses soft targets only")
    args.train_iters = tuple(args.train_iters)
    args.val_iters = tuple(args.val_iters)
    torch.set_num_threads(2)
    os.environ["OMP_NUM_THREADS"] = "2"
    tr_files, va_files = manifest(args.data_dir, args.train_iters, args.val_iters)
    if not 1 <= args.games_per_iter <= 64:
        ap.error("--games-per-iter must be in [1, 64]")
    if args.games_per_iter < 64:
        if args.max_samples:
            ap.error("whole-game subsets cannot use --max-samples")
        selected = []
        for i, it in enumerate(args.train_iters):
            rng = np.random.default_rng([args.subset_seed, it])
            indices = sorted(rng.permutation(64)[:args.games_per_iter])
            selected.extend(tr_files[i * 64 + j] for j in indices)
        tr_files = selected
        args.subset = {"seed": args.subset_seed, "games_per_iter": args.games_per_iter,
                       "files": [p.name for p in tr_files]}
    options = dict(q_temperature=args.q_temperature, max_samples=args.max_samples,
                   include_quiet="quiet" in args.arms)
    train = load_rows(tr_files, **options)
    val = load_rows(va_files, **options)
    train_future_cache = val_future_cache = None
    if args.future_cache is not None:
        from my_ai.az_intent.distill_future_cache import FutureCache

        train_future_cache = FutureCache(args.future_cache, tr_files)
        val_future_cache = FutureCache(args.future_cache, va_files)
        train_mismatch = (len(train_future_cache) < len(train["cls"])
                          or (not args.max_samples and len(train_future_cache) != len(train["cls"])))
        val_mismatch = (len(val_future_cache) < len(val["cls"])
                        or (not args.max_samples and len(val_future_cache) != len(val["cls"])))
        if train_mismatch or val_mismatch:
            ap.error("future cache row counts do not match the filtered distillation split")
    print(f"[data] train_games={len(tr_files)} val_games={len(va_files)} "
          f"train={len(train['cls'])} val={len(val['cls'])} "
          f"train_counts={train['counts']} val_counts={val['counts']}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return 0
    torch.manual_seed(args.seed)
    initial = (None if train_future_cache is not None else
               copy.deepcopy(make_small_posnet(in_ch=28, ch=32, n_conv=6, n_out=24,
                                               dropout=0.0).state_dict()))
    result = {"format": FORMAT, "data_dir": str(args.data_dir),
              "train_iters": list(args.train_iters), "val_iters": list(args.val_iters),
              "train_games": len(tr_files), "val_games": len(va_files),
              "train_counts": train["counts"], "val_counts": val["counts"],
              "q_temperature": args.q_temperature, "seed": args.seed,
              "top1_aux_weight": args.top1_aux_weight, "arms": {}}
    if args.games_per_iter < 64:
        result["subset"] = args.subset
    if train_future_cache is not None:
        result["future_config"] = {"future_variant": args.future_variant, "train_base": True,
                                   "cache_dir": str(args.future_cache)}
    for name in args.arms:
        result["arms"][name] = train_arm(
            name, initial, train, val, args, args.out_dir,
            train_future_cache=train_future_cache, val_future_cache=val_future_cache)
        (args.out_dir / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
