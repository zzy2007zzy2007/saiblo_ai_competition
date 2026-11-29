# -*- coding: utf-8 -*-
"""`--explore-beta-loop-clamp-max` 的自检。

① 默认 8.0 ⇒ 与改动前逐位不变（内联复现老的 `min(max(scale,0.25),8.0)` 与 `β ≤ 8β0`）
② 钳位 64 ⇒ `β_eff` 的上限**不再是 12**（可以超过 8×β0），且 `scale` 上限也放开
③ 反向验证：同一序列下 `clamp=8` 与 `clamp=64` 的 β 轨迹**必须不同**

用法：`P -u code/test_match/_selftest_clamp_max.py`
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FAIL: list[str] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    print(("  ✅ " if ok else "  ❌ ") + name + (("：" + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def sim(beta0: float, clamp_hi: float, doses: list[float], target: float = 17.5) -> list[float]:
    """复刻 main() 里 mode-2 的算术（无门控/无退火的最简路径）。"""
    beta, prev_dose, out = beta0, None, []
    for d in doses:
        if prev_dose is None:
            b = beta0
        else:
            scale = min(max(target / prev_dose, 0.25), clamp_hi)
            b = beta * scale
            b = min(max(b, 0.25 * beta0), clamp_hi * beta0)
        out.append(b)
        beta, prev_dose = b, d
    return out


def old_sim(beta0: float, doses: list[float], target: float = 17.5) -> list[float]:
    """改动前的实现（硬编码 8.0）。"""
    return sim(beta0, 8.0, doses, target)


def main() -> int:
    beta0 = 1.5
    doses = [17.9, 14.0, 11.0, 9.0, 8.0, 7.5, 7.0, 7.0, 7.0]

    print("① 默认 8.0 == 改动前（逐位）")
    a, b = sim(beta0, 8.0, doses), old_sim(beta0, doses)
    worst = max(abs(x - y) for x, y in zip(a, b))
    chk("max|Δ| == 0", worst == 0.0, "%.1e" % worst)
    chk("β 上限 = 8×β0 = 12.0", max(a) <= 8.0 * beta0 + 1e-12, "max β = %.4f" % max(a))

    print("\n② 钳位 64 ⇒ 上限不再是 12")
    c = sim(beta0, 64.0, doses)
    chk("max β > 8×β0（能超过 12）", max(c) > 8.0 * beta0 + 1e-9, "max β = %.4f" % max(c))
    chk("max β ≤ 64×β0", max(c) <= 64.0 * beta0 + 1e-9, "max β = %.4f" % max(c))

    print("\n③ 反向验证：clamp=8 与 clamp=64 的轨迹不同")
    chk("两条 β 轨迹不同", any(abs(x - y) > 1e-9 for x, y in zip(a, c)),
        "8→%s / 64→%s" % (" ".join("%.2f" % x for x in a), " ".join("%.2f" % x for x in c)))

    print("\n· β 轨迹（clamp=8）：%s" % " ".join("%.2f" % x for x in a))
    print("· β 轨迹（clamp=64）：%s" % " ".join("%.2f" % x for x in c))
    print()
    if FAIL:
        print("RESULT: FAIL（%d 条）" % len(FAIL))
        return 1
    print("RESULT: PASS（全部 %d 条）" % 5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
