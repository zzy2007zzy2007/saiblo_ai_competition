# -*- coding: utf-8 -*-
"""`--explore-beta-eps` 的**逐位不变**自检：A（不设）vs B（设成与 `--explore-eps` 相同的值）。

期望：除了 ① 新增的 `explore_beta_eps` 键、② 计时/RSS 类字段（`wall_*`/`rss_*`/`decisions_per_s`/…）、
③ 不带 goal-bias 时本该为 None 的那些，**其余数值字段逐位相同**。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
IGNORE_PREFIX = ("wall_", "rss_", "cuda_", "mem_", "busy_per_worker", "collect_", "ipc_overhead",
                 "worker_rss", "prealloc", "t_", "profile", "ratio_dev_max")


def load(d: str) -> dict:
    p = REPO / d / "train.jsonl"
    return json.loads(p.read_text(encoding="utf-8").splitlines()[0])


def main() -> int:
    a = load("training_history/_e21_smokeA")
    b = load("training_history/_e21_smokeB")
    keys = sorted(set(a) | set(b))
    only_b = [k for k in keys if k in b and k not in a]
    diff = []
    for k in keys:
        if k.startswith(IGNORE_PREFIX) or k in ("iter", "n", "epochs"):
            continue
        if k not in a or k not in b:
            continue
        if a[k] != b[k]:
            diff.append((k, a[k], b[k]))
    print("B 多出来的键：%s" % only_b)
    print("（允许：`explore_beta_eps` 一个）")
    if diff:
        print("❌ 有 %d 个字段不同：" % len(diff))
        for k, va, vb in diff[:12]:
            print("   %s: A=%r B=%r" % (k, va, vb))
        return 1
    print("✅ 其余 %d 个字段**逐位相同**" % (len(keys) - len(only_b)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
