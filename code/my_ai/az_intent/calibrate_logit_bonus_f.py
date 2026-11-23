"""**λ 标定 + f 口径选型的直接证据**（纯离线：不训练、不占 GPU，只用"计数 + 一份 avail_mask 样本"）。

```
bias_j(row) = λ·[ f_j − mean_{j∈SCOPE} f_j ]
   inv_cum（旧）: f_j = 1/(N_j+ε)
   share（新）  : f_j = −N_j/ΣN
```

输出（每个口径各一张表）：
* 每类在**可用时**的平均偏置（λ=1）× 常用 λ ⇒ 直接读"这一类拿到多少 logits"；
* `max_{可用项}`：**最稀有的可用类**能拿到多少（用户口径的"最稀有类的偏置"）；
* "把某一类抬到 +2.5 logits 需要的 λ"⇒ 一眼看出旧口径对升级类**不可达**。

用法：
  python code/my_ai/az_intent/calibrate_logit_bonus_f.py \
      --counts-from training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl \
      --avail-from training_history/_lb_selftest_after/buf.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import ppo_v3_collect as C                          # noqa: E402
from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT                       # noqa: E402

UPG = tuple(range(1, 16))
#: 报告里固定列出的类（前 4 个 = 真正被选的升级类；18/21/22 = 旧口径唯一抬得动的类；
#: 0/16/23 = 三个"热门类"，它们的负偏置是"把热门压低"的直接读数）
SHOW = (1, 5, 9, 13, 18, 21, 22, 19, 20, 0, 16, 17, 23)


def load_counts_jsonl(path: str) -> np.ndarray:
    tot = np.zeros(24, dtype=np.int64)
    n = 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        h = json.loads(line).get("class_hist")
        if h:
            tot += np.asarray(h, dtype=np.int64)
            n += 1
    print(f"[counts] {path}：{n} 个 iter 的 class_hist 求和，ΣN={int(tot.sum())}")
    return tot


def f_of(counts: np.ndarray, kind: str, eps: float) -> np.ndarray:
    if kind == "share":
        t = float(counts.sum())
        return np.zeros(len(counts)) if t <= 0 else -(np.asarray(counts, float) / t)
    return 1.0 / (np.asarray(counts, float) + float(eps))


def table(counts: np.ndarray, av: np.ndarray, kind: str, eps: float, scope: str,
          one_sided: bool = False) -> dict[str, Any]:
    f = f_of(counts, kind, eps)
    b1 = C.logit_bias_rows(f, av, 1.0, scope, one_sided=one_sided)   # λ=1 的偏置（线性 ⇒ 可外推）
    ab = np.where(av, b1, np.nan)
    per: dict[int, float] = {}
    for c in range(len(f)):
        per[c] = float(np.nanmean(ab[:, c])) if av[:, c].any() else float("nan")
    return {"f": f, "b1": b1, "per": per,
            "avail_max": float(np.nanmax(ab)), "avail_min": float(np.nanmin(ab))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="λ 标定 / f 口径选型")
    ap.add_argument("--counts-from", required=True, help="train.jsonl（取 class_hist 求和当 N）")
    ap.add_argument("--avail-from", required=True, help="含 avail_mask 的 buffer（.pt，`--save-buffer` 产物）")
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--scope", default="available", choices=("all", "available"))
    ap.add_argument("--lams", default="1,5,10,15,20,55,200")
    args = ap.parse_args(argv)

    counts = load_counts_jsonl(args.counts_from)
    buf = C.load_buffer(args.avail_from)
    av = buf.tensors()["avail_mask"].numpy()
    print(f"[avail] {args.avail_from}：{av.shape[0]} 个决策；平均可用宽度 {av.sum(1).mean():.2f}")
    share = counts / max(int(counts.sum()), 1)
    print("\n[份额] 每类的累计选择占比（%）：")
    print("  " + " / ".join(f"{c}:{CLASS_SHORT[c]}={100 * share[c]:.3f}" for c in SHOW))

    for kind, onesided in (("share", False), ("share", True), ("inv_cum", False)):
        t = table(counts, av, kind, float(args.eps), args.scope, one_sided=onesided)
        tag = f"{kind}{' + 单边(max(0,·))' if onesided else ''}"
        print("\n" + "=" * 90)
        print(f"f = {tag}（scope={args.scope}, ε={args.eps}）；"
              f"**λ=1 时可用项偏置：max={t['avail_max']:+.5f} min={t['avail_min']:+.5f}**")
        print(f"{'cls':<4}{'名称':<20}{'λ=1':>12}  " + "  ".join(f"λ={l:>4}" for l in
                                                                 args.lams.split(",")) +
              f"{'抬到+2.5需要的λ':>18}")
        for c in SHOW:
            v = t["per"][c]
            cols = "  ".join(f"{float(l) * v:+7.2f}" for l in args.lams.split(","))
            need = (2.5 / v) if v > 0 else float("inf")
            need_s = f"{need:,.0f}" if np.isfinite(need) else "不可达（负/零偏置）"
            print(f"{c:<4}{CLASS_SHORT[c]:<20}{v:>+12.6f}  {cols}{need_s:>18}")
        up = [t["per"][c] for c in (1, 5, 9, 13) if np.isfinite(t["per"][c])]
        print(f"  4 个升级类（1/5/9/13）在 λ=1 的平均偏置 = {np.mean(up):+.6f} ⇒ "
              f"λ=10 时 ≈ {10 * np.mean(up):+.3f} logits、λ=15 时 ≈ {15 * np.mean(up):+.3f}、"
              f"λ=25 时 ≈ {25 * np.mean(up):+.3f}")
    print("\n" + "=" * 90)
    print("读法：`share` 口径下 4 个升级类与 EMP **同量级**（份额都是 0.003–0.7%），λ=15–25 就能给出 +1.6~+2.7 logits；\n"
          "     **单边**版把热门类的负偏置裁成 0（HOLD 从 −9 变 0），冷门类的正偏置**数值不变** ⇒ λ 不用改；\n"
          "     `inv_cum` 口径下它们被 N（10³–10⁴）压成 ±0.03，其中 3 个还是负的 ⇒ 不可达。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
