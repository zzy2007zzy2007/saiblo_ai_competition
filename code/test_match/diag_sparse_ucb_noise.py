"""**噪声基线**：稀疏 vs 现役的 Δ 差异，是不是比"换随机种子重跑"的差异还小？

为什么必须有这一节：判据量 `Δ = s(闪电) − max(s(建塔), s(降级), s(HOLD))` 是从
**有限次采样**（现役 N=64 条 churn / 稀疏 N 次 PUCT 迭代）估出来的 ⇒ 本身带噪。
若不估噪声就宣布"稀疏更好/更差"，等于拿噪声当信号（`docs/prereg_*` 里反复踩过的坑）。

做法：同一批局面/候选，把**同一个臂**跑 `--reps` 次，每次换一个**新的搜索器**
（`_decision_idx` 归 1 ⇒ 现役的 rollout 种子从 1 重新开始；稀疏的位置种子也重新开始 ⇒
两臂都"换了一次随机流"）。报：
  * 每臂 Δ 的 `std(重复间)`（逐局面配对差的 std）；
  * 两臂之间的配对差 Δ_sparse − Δ_incumbent 的均值与 std ⇒ 给一个"有没有信号"的尺子。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402

import _sparse_ucb_util as U  # noqa: E402

NAMES = ("lightning", "build", "downgrade", "hold")


def _delta(s: dict):
    others = [v for k, v in s.items() if k != "lightning" and v is not None]
    if not others or s["lightning"] is None:
        return None
    return float(s["lightning"] - max(others))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want-pos", type=int, default=20)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[53, 54, 55, 56],
                    help="逐次改 `rollout_seed`（现役的 churn 流与稀疏的位置种子都由它派生）")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="training_history/logs/diag_sparse_ucb_noise.json")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, a.threads))
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_SPARSE_UCB_TOPK"] = "0"

    pos = U.scan_lightning_positions("BASELINE_REP", max_rounds=260, stride=5, max_logs=60,
                                     want=a.want_pos)
    rng = np.random.default_rng(20261107)
    cases = []
    for p in pos:
        named = U.candidate_bundles(p["state"], p["player"], rng)
        if all(k in named for k in NAMES):
            cases.append((f"{p['log']}_r{p['round']}_p{p['player']}", p, named))
    print(f"[scan] {len(cases)} 个局面（闪电可放），N={a.n} 种子上限 {len(a.seeds)} 个")

    per = {"incumbent": [], "sparse": []}
    for rep, seed in enumerate(a.seeds):
        for arm in ("incumbent", "sparse"):
            os.environ["AZAI_FLAT_SPARSE_UCB"] = "0" if arm == "incumbent" else "1"
            s = U.build_searcher(rollouts_per_candidate=int(a.n), rollout_seed=int(seed))
            row = {}
            for (label, p, named) in cases:
                out = U.score_candidates(s, p["state"], p["player"], named)
                row[label] = _delta({k: out["by_name"][k] for k in NAMES})
            per[arm].append(row)
            vals = [v for v in row.values() if v is not None]
            print(f"  seed{seed} {arm:<10} Δ均值 {np.mean(vals):+.4f} 中位 {np.median(vals):+.4f}",
                  flush=True)
    os.environ["AZAI_FLAT_SPARSE_UB"] = "0"

    n_rep = len(a.seeds)
    print(f"\n===== 噪声基线（N={a.n}，{n_rep} 个种子；逐局面）=====")
    labels = [c[0] for c in cases]
    stats = {}
    for arm in ("incumbent", "sparse"):
        mat = np.array([[per[arm][r][l] for r in range(n_rep)] for l in labels], dtype=float)
        within = float(np.nanmean(np.nanstd(mat, axis=1, ddof=1)))
        mean_per_rep = np.nanmean(mat, axis=0)
        across = float(np.nanstd(mean_per_rep, ddof=1))
        stats[arm] = dict(within_std=within, across_rep_std=across,
                          mean=float(np.nanmean(mat)),
                          per_label_std={l: float(np.nanstd(mat[i], ddof=1))
                                         for i, l in enumerate(labels)})
        print(f"  {arm:<10} 逐局面换种子 std 均值 {within:.4f} | 各种子的 Δ 均值 "
              f"{np.round(mean_per_rep, 4).tolist()}（跨种子 std {across:.4f}）")

    inc = np.array([[per["incumbent"][r][l] for r in range(n_rep)] for l in labels])
    spa = np.array([[per["sparse"][r][l] for r in range(n_rep)] for l in labels])
    mi, ms_ = np.nanmean(inc), np.nanmean(spa)
    # 配对差（同 rep、同局面）：均值 ± 标准误
    d = (spa - inc).ravel()
    d = d[np.isfinite(d)]
    se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    print(f"\n  两臂 Δ 均值：现役 {mi:+.4f} / 稀疏 {ms_:+.4f} ⇒ 差 {ms_-mi:+.4f} "
          f"（配对差 n={len(d)}，SE≈{se:.4f}，t≈{(ms_-mi)/max(se,1e-9):.2f}）")
    print(f"  参考：同一臂换随机流的 Δ 均值跳动 ≈ ±{stats['incumbent']['across_rep_std']:.4f}"
          f"（现役）/ ±{stats['sparse']['across_rep_std']:.4f}（稀疏）")

    out = Path(a.out)
    out = out if out.is_absolute() else REPO / out
    out.write_text(json.dumps({"per": per, "stats": stats,
                               "diff": dict(inc_mean=float(mi), sparse_mean=float(ms_),
                                            diff=float(ms_ - mi), se=se, n=int(len(d)))},
                              ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"\n[out] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
