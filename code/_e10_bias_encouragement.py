"""E10（变体 C 子集偏置）的**逐类鼓励设计（encouragement design）**读数。

为什么需要它：变体 C 的 `logit_bonus.csv` **不写**（`ppo_v3_train.py:1801` 的 `if lb_ctrl is not None`），
所以"该类被偏置后选择率有没有上升"没法用逐类采纳率表读。但**每局抽哪个子集是随机化的**
（`--logit-bonus-subset-p/k`，RNG 由 `(seed, game_id)` 派生）⇒ 每 iter 每类各被抽中 `x_ct` 次
是**外生**的 ⇒ 可以对 `share_ct = 该类本 iter 的决策份额` 做固定效应回归：

    share_ct = α_c + β · x_ct + ε_ct

β 的含义 = "**该类在本 iter 被多偏置 1 次（≈ 多 1/4 的局被 +b logits 推）⇒ 该类份额变化多少 pp**"。
α_c 吸收"每类基线份额不同"，β 只用**同一条臂内部**的随机波动来估 ⇒ 不受跨臂混沌分岔污染。

⚠️ 三条口径限制（写报告时必须带）：
  ① `x_ct` 只有 0..~12 的整数、n 小 ⇒ β 的置信区间不窄，宁可报区间不要只报点估计；
  ② share 是**整数计数/决策数**，小类（份额 0.1%）本身噪声大；
  ③ 这是"**在训练中的策略上**"的效应（边训边测），不是"固定策略的干预效应"。

用法：python code/_e10_bias_encouragement.py --dir training_history/ppo_v3_e10_subset_bias_p25
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT                       # noqa: E402


def load_rows(d: Path) -> list[dict]:
    p = Path(d) / "train.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """带截距的一元 OLS ⇒ (beta, se, n)。se 是常规 OLS 标准误（不做聚类）。"""
    n = int(y.size)
    if n < 4:
        return float("nan"), float("nan"), n
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(1, n - 2)
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return float(block_beta(beta)), float("nan"), n
    return float(beta[1]), float(np.sqrt(max(cov[1, 1], 0.0))), n


def block_beta(beta: np.ndarray) -> float:
    return float(beta[1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                                    # noqa: BLE001
        pass

    rows = load_rows(Path(args.dir))
    if not rows:
        print(f"[encourage] {args.dir} 没有 train.jsonl ⇒ 还没跑到")
        return 1
    has = [r for r in rows if r.get("logit_bonus_subset_class_cnt")]
    if not has:
        print("[encourage] 这条臂不是变体 C（无 `logit_bonus_subset_class_cnt`）")
        return 1

    iters = np.array([int(r["iter"]) for r in has], dtype=float)
    dec = np.array([float(r.get("decisions", 1) or 1) for r in has], dtype=float)
    hist = np.array([np.asarray(r.get("class_hist") or np.zeros(24), dtype=float) for r in has])
    cnt = np.array([np.asarray(r["logit_bonus_subset_class_cnt"], dtype=float) for r in has])
    share = 100.0 * hist / dec[:, None]                      # (T, 24) 单位 %

    pool = sorted({int(c) for c in np.nonzero(cnt.sum(axis=0))[0]})
    print(f"\n## E10 逐类鼓励设计读数（`{Path(args.dir).name}`，{len(has)} iter，池子 {pool}）")
    print(f"- 每 iter 偏置局占比 {np.mean([r.get('logit_bonus_subset_bias_pct', float('nan')) for r in has]):.2f}%；"
          f"p_eff {np.mean([r.get('logit_bonus_subset_p_eff', float('nan')) for r in has]):.4f}")
    print(f"- 每类每 iter 平均被抽中 {cnt[:, pool].mean(axis=0).mean():.2f} 次"
          f"（范围 {cnt[:, pool].min():.0f}..{cnt[:, pool].max():.0f}）")

    # ── 合并回归（类固定效应 = 逐类去均值）──────────────────────────────
    xs, ys = [], []
    for c in pool:
        x = cnt[:, c]
        y = share[:, c]
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    xa, ya = np.concatenate(xs), np.concatenate(ys)
    beta, se, n = ols(ya, xa)
    lo, hi = beta - 1.96 * se, beta + 1.96 * se
    if lo > 0:
        verdict = "**正（偏置确实抬高了该类的选择率）**"
    elif hi < 0:
        verdict = "**负（反向）**"
    else:
        verdict = "**不显著**"
    print(f"\n### 合并（类内去均值 = 固定效应）回归")
    print("| 量 | 值 |")
    print("|---|---|")
    print(f"| β（每多被抽中 1 次 ⇒ 份额 pp）| **{beta:+.4f} ± {1.96 * se:.4f}**（95%）|")
    print(f"| n（类 × iter）| {n} |")
    print(f"| 判读 | {verdict} |")

    # ── 逐类 ────────────────────────────────────────────────────────────
    print(f"\n### 逐类（每类 {len(has)} 个 iter 点）")
    print("| cls | 名称 | 平均份额% | 被抽中总次数 | β(pp/次) | ±1.96se | 判读 |")
    print("|---|---|---|---|---|---|---|")
    for c in pool:
        x, y = cnt[:, c], share[:, c]
        b, s, nn = ols(y, x)
        lo, hi = b - 1.96 * s, b + 1.96 * s
        verdict = ("**正**" if lo > 0 else "**负**" if hi < 0 else "不显著")
        if not np.isfinite(b) or x.std() == 0:
            verdict = "无波动（不可估）"
        print(f"| {c} | {CLASS_SHORT[c]} | {y.mean():.3f} | {int(x.sum())} | "
              f"{b:+.4f} | {1.96 * s:.4f} | {verdict} |")
    print("\n⚠️ `x.std()==0` 的类（40 iter 里从没被抽中过）估不出来 ⇒ 标'不可估'，不要读成'没用'。")
    print("⚠️ 这是**边训边测**的效应；每条 iter 的 share 只来自 32 局，小类的噪声本来就大。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
