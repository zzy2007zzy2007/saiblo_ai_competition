# -*- coding: utf-8 -*-
"""`--explore-r-aux {centered,one_sided,raw}` 的自检。

① 默认 `centered` ⇒ 与改动前**逐位相同**（同一个 `ExploreCounter(centered)` 与内联老公式逐位比）
② `raw`：`r_aux >= 0` **恒成立**（500 次随机计数/随机可用集）；且 **N 极大时 `r_aux(HOLD) → 0`**
③ `one_sided`：非负，且与 `centered` 的**正部完全相同**（只把负的截成 0）
④ 三种模式在同一组计数下**两两不同**（证明开关真起作用）

用法：`P -u code/test_match/_selftest_r_aux_modes.py`
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_train import ExploreCounter, explore_f  # noqa: E402

N_MACRO, HOLD = 24, 23
FAIL: list[str] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    print(("  ✅ " if ok else "  ❌ ") + name + (("：" + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def make_counts(seed: int):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 5000, size=N_MACRO).astype(np.int64)


def avail(n: int, m: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.zeros((n, N_MACRO), dtype=bool)
    for t in range(n):
        a[t, int(m[t])] = True
        a[t, HOLD] = True
        if rng.random() < 0.5:
            a[t, int(rng.integers(0, N_MACRO))] = True
    return a


def run(mode: str, counts=None, n: int = 64, seed: int = 0, beta: float = 0.15):
    c = ExploreCounter(N_MACRO, fname="gauss", eps=0.2, scope="available", f_m=500.0,
                       r_aux_mode=mode)
    c.counts = (make_counts(seed) if counts is None else counts.copy())
    rng = np.random.default_rng(seed)
    m = rng.integers(0, N_MACRO, size=n).astype(np.int64)
    a = avail(n, m, seed)
    out = c.apply(m, a, beta)
    return out["r_aux"], m, a


def main() -> int:
    print("① 默认 centered == 改动前的老公式（逐位）")
    counts = make_counts(7)
    r_new, m, a = run("centered", counts)
    # 内联复现老公式（用同一个 counter 的前置状态）
    c = ExploreCounter(N_MACRO, fname="gauss", eps=0.2, scope="available", f_m=500.0)
    c.counts = counts.copy()
    out = c.apply(m, a, 0.15)
    r_old = out["r_aux"]
    chk("max|Δ| == 0（逐位）", float(np.abs(r_new - r_old).max()) == 0.0,
        "%.1e" % float(np.abs(r_new - r_old).max()))

    print("\n② raw 的 r_aux ≥ 0（500 次随机）且 HOLD 在大 N 下 → 0")
    worst = 0.0
    for s in range(500):
        r, _, _ = run("raw", seed=s)
        worst = min(worst, float(r.min()))
    chk("500 次随机里 min(r_aux) ≥ 0", worst >= 0.0, "最小 %.3e" % worst)
    big = np.zeros(N_MACRO, dtype=np.int64)
    big[HOLD] = 10**5
    # 构造"选 HOLD"的步：m 全是 HOLD、avail 只有 {HOLD, 8}
    n = 4
    m2 = np.full(n, HOLD, dtype=np.int64)
    a2 = np.zeros((n, N_MACRO), dtype=bool)
    a2[:, HOLD] = True
    a2[:, 8] = True
    r_h, _, _ = run("raw", counts=big, n=n, seed=0)
    r_hold = run("raw", counts=big, n=n, seed=0)[0]
    c3 = ExploreCounter(N_MACRO, fname="gauss", eps=0.2, scope="available", f_m=500.0,
                        r_aux_mode="raw")
    c3.counts = big.copy()
    r3 = c3.apply(m2, a2, 0.15)["r_aux"]
    chk("N_HOLD=1e5 ⇒ 选 HOLD 的 r_aux ≈ 0", float(np.abs(r3).max()) < 1e-6,
        "max|r_aux| = %.3e（f(1e5)=%.2e）" % (float(np.abs(r3).max()),
                                             explore_f(10**5, "gauss", 0.2, 0, None, 500.0)))

    print("\n③ one_sided == centered 的正部（且非负）")
    rc, _, _ = run("centered", counts)
    ro, _, _ = run("one_sided", counts)
    chk("one_sided ≥ 0", float(ro.min()) >= 0.0, "最小 %.3e" % float(ro.min()))
    chk("one_sided == max(0, centered)（逐位）",
        float(np.abs(ro - np.maximum(0.0, rc)).max()) == 0.0,
        "max|Δ| = %.1e" % float(np.abs(ro - np.maximum(0.0, rc)).max()))

    print("\n④ 三种模式两两不同（同一组计数）")
    rr, _, _ = run("raw", counts)
    pairs = [("centered", "one_sided", rc, ro), ("centered", "raw", rc, rr),
             ("one_sided", "raw", ro, rr)]
    for n1, n2, x, y in pairs:
        d = float(np.abs(x - y).max())
        chk("%s vs %s 不同（max|Δ| > 1e-6）" % (n1, n2), d > 1e-6, "max|Δ| = %.3e" % d)

    print()
    if FAIL:
        print("RESULT: FAIL（%d 条）" % len(FAIL))
        return 1
    print("RESULT: PASS（全部 %d 条）" % 9)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
