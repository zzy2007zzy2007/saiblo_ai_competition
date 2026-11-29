# -*- coding: utf-8 -*-
"""Wilson 区间（小样本比例）——给"none 组出现 L2"这类稀疏计数用。

用法：`P -u code/test_match/_wilson.py 3 319`
"""
from __future__ import annotations

import sys


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float, float]:
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (p, (c - h) / d, (c + h) / d)


def main() -> int:
    k, n = int(sys.argv[1]), int(sys.argv[2])
    p, lo, hi = wilson(k, n)
    print("%d/%d = **%.3f%%**，Wilson 95%% CI = **[%.3f%%, %.3f%%]**" % (k, n, 100 * p, 100 * lo, 100 * hi))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
