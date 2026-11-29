# -*- coding: utf-8 -*-
"""**count 模式退火**的自检（2026-11-27 v3 计划 §7 的 c/d + 结构判据）。

覆盖：
  c1. `Σ P(class) + P(none) = 1`
  c2. `N=0` ⇒ `P(none) = c/(c+|pool|)`
  c3. `N=M` ⇒ `w = 1/e ≈ 0.3679`；`η/η_table = r + (1−r)/e`
  c4. 单调：`N_i` 增大 ⇒ `P(i)` 单调不增、`P(none)` 单调不减
  c5. `η` 端点：`N=0 ⇒ 1`、`N≫M ⇒ r`、`r=0` 时 → 0
  d.  **蒙特卡洛 1e5 次**抽签频率 vs 解析概率（±0.5%）
  e0. **与 T 无关**：同一组 `N` 下，`pick_probs`/`eta_scale` 不含 `t/T`（纯函数签名里就没有）

用法：`P -u code/test_match/_selftest_anneal_count.py`
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_train import (anneal_eta_scale, anneal_pick_probs,  # noqa: E402
                                         anneal_progress_counts, w_soft)

FAIL: list[str] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    print(("  ✅ " if ok else "  ❌ ") + name + (("：" + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def main() -> int:
    print("c1. Σ P + P(none) = 1")
    for N in ({5: 0, 9: 0, 8: 0}, {5: 150, 9: 40, 8: 3}, {5: 5000, 9: 5000, 8: 5000}):
        P, pn = anneal_pick_probs(N, Mp=150.0, c_none=3.0)
        s = sum(P.values()) + pn
        chk("N=%s ⇒ Σ=%.15f" % (N, s), abs(s - 1.0) < 1e-12, "P_none=%.6f" % pn)

    print("\nc2. N=0 ⇒ P(none) = c/(c+|pool|)")
    P0, pn0 = anneal_pick_probs({5: 0, 9: 0, 8: 0}, Mp=150.0, c_none=3.0)
    chk("c=3、|pool|=3 ⇒ P(none)=0.5", abs(pn0 - 0.5) < 1e-12, "%.12f" % pn0)
    for c, k in ((3.0, 3), (1.0, 4), (9.0, 3)):
        P, pn = anneal_pick_probs({i: 0 for i in range(k)}, Mp=150.0, c_none=c)
        chk("c=%g、|pool|=%d ⇒ c/(c+k)=%.6f" % (c, k, c / (c + k)),
            abs(pn - c / (c + k)) < 1e-12, "实测 %.12f" % pn)

    print("\nc3. N=M ⇒ w=1/e、η=r+(1−r)/e")
    chk("w_soft(M,M) = 1/e", abs(w_soft(150.0, 150.0) - 1 / math.e) < 1e-12,
        "%.12f" % w_soft(150.0, 150.0))
    for r in (0.0, 0.2):
        got = anneal_eta_scale(150.0, 150.0, r)
        want = r + (1 - r) / math.e
        chk("η(N=M, r=%g) = r+(1−r)/e" % r, abs(got - want) < 1e-12, "%.12f" % got)

    print("\nc4. 单调性")
    ns = list(range(0, 600, 10))
    Ps = [anneal_pick_probs({5: n, 9: n, 8: n}, Mp=150.0, c_none=3.0) for n in ns]
    p_cls = [p[0][5] for p in Ps]
    p_none = [p[1] for p in Ps]
    chk("P(i) 单调不增", all(p_cls[i] >= p_cls[i + 1] - 1e-15 for i in range(len(p_cls) - 1)))
    chk("P(none) 单调不减", all(p_none[i] <= p_none[i + 1] + 1e-15 for i in range(len(p_none) - 1)))
    chk("P(none) 从 0.5 升到 >0.99", p_none[0] < 0.51 and p_none[-1] > 0.99,
        "%.3f → %.4f" % (p_none[0], p_none[-1]))

    print("\nc5. η 端点")
    chk("η(N=0)=1", anneal_eta_scale(0, 150.0, 0.2) == 1.0)
    chk("η(N≫M)→r（r=0.2）", abs(anneal_eta_scale(10 ** 6, 150.0, 0.2) - 0.2) < 1e-9,
        "%.9f" % anneal_eta_scale(10 ** 6, 150.0, 0.2))
    chk("η(N≫M)→0（r=0）", abs(anneal_eta_scale(10 ** 6, 150.0, 0.0)) < 1e-9)

    print("\nd. 蒙特卡洛 1e5 次 vs 解析概率（±0.5%）")
    N = {5: 60, 9: 300, 8: 20}
    P, pn = anneal_pick_probs(N, Mp=150.0, c_none=3.0)
    keys = list(P)
    denom = sum(P.values()) + pn
    probs = [P[k] / denom for k in keys] + [pn / denom]
    rng = np.random.default_rng(0)
    draw = rng.choice(len(probs), size=100_000, p=probs)
    for j, k in enumerate(keys):
        f = float((draw == j).mean())
        chk("类 %d：解析 %.4f vs MC %.4f" % (k, probs[j], f), abs(f - probs[j]) < 0.005)
    f_none = float((draw == len(keys)).mean())
    chk("none：解析 %.4f vs MC %.4f" % (probs[-1], f_none), abs(f_none - probs[-1]) < 0.005)

    print("\ne0. 与 T 无关（纯函数的签名里没有 t/T）")
    import inspect

    for fn in (anneal_pick_probs, anneal_eta_scale, w_soft, anneal_progress_counts):
        params = list(inspect.signature(fn).parameters)
        bad = [p for p in params if p in ("t", "iters", "T", "t_open")]
        chk("%s 没有 t/T 参数" % fn.__name__, not bad, "params=%s" % params)

    print("\n· progress 口径：hits vs hits_or_draws")
    hit = {5: 10, 9: 0, 8: 0}
    drw = {5: 12, 9: 40, 8: 40}
    h = anneal_progress_counts(hit, drw, mode="hits")
    hd = anneal_progress_counts(hit, drw, mode="hits_or_draws")
    chk("hits：类 9 恒 0（永不退火 ⇒ 需要 hits_or_draws）", h[9] == 0.0, "%s" % h)
    chk("hits_or_draws：类 9 > 0（试过就算）", hd[9] > 0.0, "%s" % {k: round(v, 2) for k, v in hd.items()})

    print()
    if FAIL:
        print("RESULT: FAIL（%d 条）" % len(FAIL))
        return 1
    print("RESULT: PASS（全部 %d 条）" % 18)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
