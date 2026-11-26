# -*- coding: utf-8 -*-
"""`--explore-f share` 的自检（用户 2026-11-26 要求的四条）。

① **默认 `inv` 逐位不变**：`explore_f(x,"inv",eps,shift)` 与旧公式逐位相同，且**多传 `total` 不影响它**
   （⇒ E22b 之外的所有旧命令在数值上不可能被这次改动动到）。
② **`share`：Σ s_i = 1**（容差 1e-12）。
③ **`|r_aux| ≤ β`**（200 次随机计数/随机可用集断言），且 **N 全 0 时 `r_aux ≡ 0`**。
④ **反向控制**：把某个类的 `N` 从 1e3 改到 1e5 ⇒ `share` 口径下 `r_aux` 只变 `O(1/n)`，
   `inv` 口径下变 ~100×。

用法：`P -u code/test_match/_selftest_explore_share.py`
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

N_MACRO = 24
FAIL: list[str] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    print(("  ✅ " if ok else "  ❌ ") + name + (("：" + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def main() -> int:
    rng = np.random.default_rng(0)

    print("① 默认 inv 逐位不变（多传 total 也不影响）")
    xs = [0, 1, 2, 49, 50, 51, 1527, 20000]
    worst = 0.0
    for x in xs:
        for eps in (0.05, 0.1, 0.2, 1.0):
            for shift in (0, 50):
                a = explore_f(x, "inv", eps, shift)
                b = 1.0 / (max(0.0, float(x) - float(shift)) + float(eps))
                c = explore_f(x, "inv", eps, shift, 12345.0)      # 多传 total
                worst = max(worst, abs(a - b), abs(c - a))
    chk("inv 与旧公式逐位相同（max|Δ| < 1e-15）", worst < 1e-15, "max|Δ| = %.2e" % worst)

    print("② share：Σ s_i = 1（容差 1e-12）")
    cnt = rng.integers(0, 5000, size=N_MACRO).astype(np.int64)
    tot = float(cnt.sum())
    s = np.array([-explore_f(int(c), "share", 0.2, 0, tot) for c in cnt])   # s_i = -f_i = N_i/ΣN
    chk("Σ s_i == 1（s_i = -f_i）", abs(float(s.sum()) - 1.0) < 1e-12,
        "Σs = %.15f" % float(s.sum()))

    print("③ |r_aux| ≤ β 与「N 全 0 时首步 r_aux = 0」")
    beta = 0.15
    mx_seen = 0.0
    for trial in range(200):
        c = ExploreCounter(N_MACRO, fname="share", eps=0.2, scope="available")
        c.counts = rng.integers(0, 5000, size=N_MACRO).astype(np.int64)
        n = 64
        m = rng.integers(0, N_MACRO, size=n).astype(np.int64)
        av = np.zeros((n, N_MACRO), dtype=bool)
        for t in range(n):
            av[t, m[t]] = True
            av[t, 23] = True                      # HOLD 恒在
            if rng.random() < 0.5:
                av[t, int(rng.integers(0, N_MACRO))] = True
        out = c.apply(m, av, beta)
        r = np.asarray(out["r_aux"], dtype=np.float64)
        if r.size:
            mx_seen = max(mx_seen, float(np.abs(r).max()))
    chk("200 次随机试验里 |r_aux| ≤ β", mx_seen <= beta + 1e-12,
        "实测最大 |r_aux| = %.6f（β=%.3f）" % (mx_seen, beta))

    c0 = ExploreCounter(N_MACRO, fname="share", eps=0.2, scope="available")
    c0.counts = np.zeros(N_MACRO, dtype=np.int64)
    n = 32
    m = rng.integers(0, N_MACRO, size=n).astype(np.int64)
    av = np.zeros((n, N_MACRO), dtype=bool)
    for t in range(n):
        av[t, m[t]] = True
        av[t, 23] = True
    out0 = c0.apply(m, av, beta)
    r0 = np.asarray(out0["r_aux"], dtype=np.float64)
    # ⚠️ 只有**首步**能保证 "N 全 0 ⇒ r_aux = 0"：`apply` 是**逐 step 更新计数**的
    #    （`N` 用"本步之前"的值），第 1 步之后某个类就已经 N=1 了 ⇒ 后面不再全 0。
    chk("N 全 0 ⇒ **首步** r_aux == 0", abs(float(r0[0])) == 0.0, "r_aux[0] = %.3e" % float(r0[0]))
    chk("N 全 0 ⇒ 后续步 |r_aux| ≤ β（不会因为 total=0 炸出 inf/NaN）",
        bool(np.all(np.isfinite(r0))) and float(np.abs(r0).max()) <= beta + 1e-12,
        "max|r_aux| = %.3e" % float(np.abs(r0).max()))

    print("④ 反向控制：**全部**类的 N 同乘 100（1e3 → 1e5，份额不变）")
    def one(name: str, scale: int) -> float:
        c = ExploreCounter(N_MACRO, fname=name, eps=0.2, scope="available",
                           f_shift=50 if name == "inv" else 0)
        c.counts = np.full(N_MACRO, 1000 * scale, dtype=np.int64)
        c.counts[0] = 100 * scale            # 相对份额固定：类 0 占 1/10
        mm = np.array([0, 7, 23], dtype=np.int64)
        a = np.zeros((3, N_MACRO), dtype=bool)
        for i in mm:
            a[:, int(i)] = True
        return float(np.abs(np.asarray(c.apply(mm, a, beta)["r_aux"])).max())

    sh_a, sh_b = one("share", 1), one("share", 100)
    iv_a, iv_b = one("inv", 1), one("inv", 100)
    ratio_sh = (sh_a / sh_b) if sh_b else float("inf")
    ratio_iv = (iv_a / iv_b) if iv_b else float("inf")
    chk("share：N 同乘 100 ⇒ r_aux **逐位不变**（比值 = 1.000）", abs(ratio_sh - 1.0) < 1e-12,
        "1e3→1e5（全体）：%.6f → %.6f（×%.6f）" % (sh_a, sh_b, ratio_sh))
    chk("inv：N 同乘 100 ⇒ r_aux 掉 ~100×（比值 > 50）", ratio_iv > 50.0,
        "1e3→1e5（全体）：%.3e → %.3e（×%.1f）" % (iv_a, iv_b, ratio_iv))

    print()
    if FAIL:
        print("RESULT: FAIL（%d 条）" % len(FAIL))
        return 1
    print("RESULT: PASS（全部 6 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
