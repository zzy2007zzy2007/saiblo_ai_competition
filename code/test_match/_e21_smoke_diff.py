# -*- coding: utf-8 -*-
"""`--explore-beta-eps` 的**逐位不变**自检：A（不设）vs B（设成与 `--explore-eps` 相同的值）。

期望：除了 ① 新增的 `explore_beta_eps`（以及分家后新增的 `explore_beta_eps_used` /
`goal_bias_eps` 这两个**语义明确的名字**）、② 计时/RSS/吞吐类字段（`wall_*`/`rss_*`/`*_per_s`/…）、
③ 不带 goal-bias 时本该为 None 的那些，**其余数值字段逐位相同**。

⚠️ 2026-11-26 审计修正（Y12 / R3）：
* `IGNORE_PREFIX` 里原来**没有** `*_per_s` ⇒ `decisions_per_s` / `update_decisions_per_s`
  这两个**纯速度**字段被报成"逐位不变被破坏"（每次跑都 exit 1 的误报）；
* 原来打印的"其余 N 个字段逐位相同"里的 N = `len(keys) - len(only_b)` 是**键数**，
  而真正参与比较的是被跳过之后剩下的那些 ⇒ 数字被高估（审计实测 163 vs 129）；
* `only_b` 只 print 不判定 ⇒ 即使新增 10 个键也 ✅；
* `a[k] != b[k]` 没有 NaN 判等 ⇒ 两侧都 NaN 的字段被报成"不同"。
现在：`*_per_s` 用 `endswith` 排除、NaN==NaN 算相同、`only_b` 走**白名单断言**、
并且**断言真正比较了多少个字段值**（`n_cmp > 0`，否则这个脚本自己就是"空转通过"）。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):          # Windows 控制台是 GBK ⇒ ⇒/✅ 会炸
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:                        # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parents[2]
IGNORE_PREFIX = ("wall_", "rss_", "cuda_", "mem_", "busy_per_worker", "collect_", "ipc_overhead",
                 "worker_rss", "prealloc", "t_", "profile", "ratio_dev_max")
#: 后缀级忽略（`*_per_s` = 吞吐、`*_mb*` = 内存）
IGNORE_SUFFIX = ("_per_s", "_mb", "_mb_min", "_mb_peak", "_mb_end", "_mb_before", "_mb_after",
                 "_mb_total_peak", "_mb_after_alloc", "_mb_after_dump", "_mb_after_rows", "_rss",
                 "_s")
IGNORE_EXACT = ("iter", "n", "epochs")
#: **B 侧允许新增的键**（白名单；多一个就 FAIL）
ALLOW_ONLY_B = ("explore_beta_eps", "explore_beta_eps_used", "goal_bias_eps")
#: **A 侧不允许新增**（A 是改前产物 ⇒ 它多出来的键说明参数配对搞错了）
ALLOW_ONLY_A: tuple[str, ...] = ()


def load(d: str) -> dict:
    p = REPO / d / "train.jsonl"
    return json.loads(p.read_text(encoding="utf-8").splitlines()[0])


def _skip(k: str) -> bool:
    return bool(k in IGNORE_EXACT or k.startswith(IGNORE_PREFIX) or k.endswith(IGNORE_SUFFIX))


def _eq(a, b) -> bool:
    """数值判等：**两个 NaN 算相等**（`critic=none`/`collect-only` 时很多字段是 NaN）。"""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def main() -> int:
    a = load("training_history/_e21_smokeA")
    b = load("training_history/_e21_smokeB")
    keys = sorted(set(a) | set(b))
    only_b = [k for k in keys if k in b and k not in a]
    only_a = [k for k in keys if k in a and k not in b]
    diff = []
    n_cmp = 0
    for k in keys:
        if _skip(k):
            continue
        if k not in a or k not in b:
            continue
        n_cmp += 1
        if not _eq(a[k], b[k]):
            diff.append((k, a[k], b[k]))
    ok = True
    print("B 多出来的键：%s（白名单 %s ⇒ %s）"
          % (only_b, list(ALLOW_ONLY_B), "OK" if set(only_b) <= set(ALLOW_ONLY_B) else "**FAIL**"))
    if not set(only_b) <= set(ALLOW_ONLY_B):
        print("❌ B 侧出现**白名单之外**的新键：%s" % sorted(set(only_b) - set(ALLOW_ONLY_B)))
        ok = False
    if not set(only_a) <= set(ALLOW_ONLY_A):
        print("❌ A 侧出现新键（A 是**改前**产物，不该多键）：%s" % only_a)
        ok = False
    print("真正比较的字段 = **%d 个**（全部键 %d、B 新增 %d、忽略 %d）"
          % (n_cmp, len(keys), len(only_b), len(keys) - n_cmp - len(only_b) - len(only_a)))
    if n_cmp == 0:                       # ← 空转闸门（审计 R3）：比较 0 个也 ✅ 是不允许的
        print("❌ 一个字段都没比较（`n_cmp == 0`）⇒ 这个自检什么都没证明")
        ok = False
    if diff:
        print("❌ 有 %d 个字段不同：" % len(diff))
        for k, va, vb in diff[:12]:
            print("   %s: A=%r B=%r" % (k, va, vb))
        ok = False
    if ok:
        print("✅ 其余 %d 个字段**逐位相同**（含 NaN==NaN）" % n_cmp)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
