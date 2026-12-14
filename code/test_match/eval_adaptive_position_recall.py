"""Held-out top-K recall and search-Q capture for Q/N position distillation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for item in (ROOT, ROOT / "code", ROOT / "Ant-Game"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from my_ai.az_intent.train_adaptive_position_distill import (  # noqa: E402
    load_rows, logits_for,
)
from my_ai.az_intent.train_pos_rng import make_small_posnet  # noqa: E402


@lru_cache(maxsize=None)
def random_max_weights(m: int, k: int) -> np.ndarray:
    """P(random K-subset's maximum is sorted Q rank j), exact without sampling."""
    if k >= m:
        out = np.zeros(m, dtype=np.float64)
        out[-1] = 1.0
        return out
    out = np.zeros(m, dtype=np.float64)
    out[k - 1] = 1.0 / math.comb(m, k)
    for j in range(k - 1, m - 1):
        out[j + 1] = out[j] * (j + 1) / (j - k + 2)
    if not np.isclose(out.sum(), 1.0, atol=1e-10):
        raise AssertionError(f"random weights do not sum to one: m={m}, k={k}")
    return out


def random_hit_prob(m: int, k: int, n_best: int) -> float:
    if k >= m or m - n_best < k:
        return 1.0
    return 1.0 - math.comb(m - n_best, k) / math.comb(m, k)


def eval_net(ckpt_path: Path, rows: dict, *, device: str, batch_size: int) -> dict:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fmt = blob.get("format")
    if fmt == "adaptive_position_distill/1":
        spec = blob["spec"]
        target, best_epoch = blob["target"], blob["best_epoch"]
    elif fmt == "ppo_independent_position/1":
        spec = {"in_ch": 28, "ch": 32, "n_conv": 6, "n_out": 24, "dropout": 0.0}
        target, best_epoch = "ppo_position", None
    else:
        raise ValueError(f"unexpected checkpoint format: {ckpt_path}")
    net = make_small_posnet(**spec).to(device)
    net.load_state_dict(blob["model_state"], strict=True)
    net.eval()
    n = len(rows["cls"])
    ranked = np.empty((n, 361), dtype=np.int16)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            ix = np.arange(start, stop)
            board = torch.from_numpy(rows["board"][ix].astype(np.float32)).to(device)
            cls = torch.from_numpy(rows["cls"][ix]).to(device)
            mask = torch.from_numpy(rows["mask"][ix]).to(device)
            scores = logits_for(net, board, cls, mask).cpu().numpy()
            ranked[ix] = np.argsort(-scores, axis=1)
    q = rows["q"]
    visits = rows["n"]
    sizes = rows["size"]
    q_best = q.max(axis=1)
    n_best = visits.max(axis=1)
    q_best_rank = np.empty(n, dtype=np.int16)
    q_top3_rank = np.empty(n, dtype=np.int16)
    sample = {k: {"q_hit": [], "q_top3_hit": [], "n_hit": [], "q_regret": [],
                  "random_q_hit": [], "random_q_top3_hit": [],
                  "random_n_hit": [], "random_q_regret": []}
              for k in (1, 8, 24)}
    for i in range(n):
        valid_q = q[i, rows["mask"][i]]
        valid_n = visits[i, rows["mask"][i]]
        m = int(sizes[i])
        qt = int((valid_q == q_best[i]).sum())
        nt = int((valid_n == n_best[i]).sum())
        valid_cells = np.flatnonzero(rows["mask"][i])
        teacher_top3 = valid_cells[np.argsort(-valid_q, kind="stable")[:3]]
        model_rank = np.empty(361, dtype=np.int16)
        model_rank[ranked[i]] = np.arange(1, 362, dtype=np.int16)
        q_best_rank[i] = int(model_rank[valid_cells[valid_q == q_best[i]]].min())
        q_top3_rank[i] = int(model_rank[teacher_top3].min())
        for k, cols in sample.items():
            kk = min(k, m)
            top = ranked[i, :kk]
            if not rows["mask"][i, top].all():
                raise AssertionError("model top-K contains an illegal cell")
            cols["q_hit"].append(bool((q[i, top] == q_best[i]).any()))
            cols["q_top3_hit"].append(bool(np.isin(top, teacher_top3).any()))
            cols["n_hit"].append(bool((visits[i, top] == n_best[i]).any()))
            cols["q_regret"].append(float(q_best[i] - q[i, top].max()))
            cols["random_q_hit"].append(random_hit_prob(m, kk, qt))
            cols["random_q_top3_hit"].append(random_hit_prob(m, kk, len(teacher_top3)))
            cols["random_n_hit"].append(random_hit_prob(m, kk, nt))
            cols["random_q_regret"].append(float(q_best[i] - np.dot(
                random_max_weights(m, kk), np.sort(valid_q).astype(np.float64))))
    groups = {"all": np.ones(n, dtype=bool), "build": rows["cls"] == 0,
              "lightning": rows["cls"] == 17,
              "other_super": np.isin(rows["cls"], [18, 19, 20])}
    result = {"target": target, "best_epoch": best_epoch, "checkpoint": str(ckpt_path),
              "by_group": {}}
    for name, mask in groups.items():
        if not mask.any():
            continue
        group = {"n": int(mask.sum())}
        for k, cols in sample.items():
            group[f"top{k}"] = {metric: float(np.mean(np.asarray(vals)[mask]))
                                 for metric, vals in cols.items()}
        group["q_best_threshold_k"] = {str(t): int(np.quantile(q_best_rank[mask], t, method="higher"))
                                      for t in (0.9, 0.95, 0.99)}
        group["q_top3_threshold_k"] = {str(t): int(np.quantile(q_top3_rank[mask], t, method="higher"))
                                      for t in (0.9, 0.95, 0.99)}
        result["by_group"][name] = group
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt-q", type=Path, required=True)
    ap.add_argument("--ckpt-n", type=Path, required=True)
    ap.add_argument("--ckpt-ppo", type=Path, default=None)
    ap.add_argument("--ckpt-prev-q", type=Path, default=None)
    ap.add_argument("--ckpt-prev-n", type=Path, default=None)
    ap.add_argument("--val-iters", type=int, nargs="+", default=[4])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    torch.set_num_threads(2)
    files = []
    for it in args.val_iters:
        it_files = sorted(args.data_dir.glob(f"iter{it:04d}_game*_seed*.npz"))
        if len(it_files) != 64:
            raise RuntimeError(f"validation iter {it}: expected 64 files, found {len(it_files)}")
        files.extend(it_files)
    rows = load_rows(files, q_temperature=0.25)
    out = {"val_iters": args.val_iters, "games": len(files), "samples": len(rows["cls"]),
           "arms": {}}
    ckpts = [("q", args.ckpt_q), ("n", args.ckpt_n)]
    if args.ckpt_ppo is not None:
        ckpts.append(("ppo", args.ckpt_ppo))
    if args.ckpt_prev_q is not None:
        ckpts.append(("prev_q", args.ckpt_prev_q))
    if args.ckpt_prev_n is not None:
        ckpts.append(("prev_n", args.ckpt_prev_n))
    for name, ckpt in ckpts:
        out["arms"][name] = eval_net(ckpt, rows, device=args.device, batch_size=args.batch_size)
        for group in ("build", "lightning"):
            g = out["arms"][name]["by_group"][group]
            print(f"[{name}] {group} n={g['n']} " + " ".join(
                f"@{k} Q={g[f'top{k}']['q_hit']:.3f} Q3={g[f'top{k}']['q_top3_hit']:.3f} "
                f"N={g[f'top{k}']['n_hit']:.3f} "
                f"Qreg={g[f'top{k}']['q_regret']:.3f} "
                f"randomQ={g[f'top{k}']['random_q_hit']:.3f} "
                f"randomReg={g[f'top{k}']['random_q_regret']:.3f}"
                for k in (1, 8, 24)) +
                  f" QbestK={g['q_best_threshold_k']} Q3K={g['q_top3_threshold_k']}",
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
