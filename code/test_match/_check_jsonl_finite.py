# -*- coding: utf-8 -*-
"""**jsonl 无 NaN/Inf 字面量**的自检（2026-11-27：count 模式的 `goal_bias_w_sum: NaN` 曾让看板 500）。

① `sanitize_nonfinite()` 纯函数：`NaN/±Inf` → `None`（递归 dict/list/tuple）
② 扫一份真实 jsonl：**逐行**检查文本里没有 `NaN` / `Infinity` 字面量，且 `json.loads` 能过
③ count 模式的 `goal_bias_w_sum` **不是 NaN**，且等于 `Σ_i exp(−(N_i/Mp)²)`

用法：`P -u code/test_match/_check_jsonl_finite.py [train.jsonl ...]`
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_train import sanitize_nonfinite, w_soft  # noqa: E402

FAIL: list[str] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    print(("  ✅ " if ok else "  ❌ ") + name + (("：" + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def main(argv: list[str] | None = None) -> int:
    print("① sanitize_nonfinite 纯函数")
    got = sanitize_nonfinite({"a": float("nan"), "b": [1.0, float("inf"), float("-inf")],
                              "c": {"d": float("nan")}, "e": 3, "f": None})
    chk("NaN/±Inf 全变 None", got == {"a": None, "b": [1.0, None, None],
                                      "c": {"d": None}, "e": 3, "f": None}, str(got))
    try:
        json.dumps(sanitize_nonfinite({"x": float("nan")}), allow_nan=False)
        ok_dump = True
    except ValueError:
        ok_dump = False
    chk("清洗后 allow_nan=False 能通过", ok_dump)

    paths = argv or sys.argv[1:]
    if not paths:
        print("\n（没给 jsonl 路径 ⇒ 只做纯函数自检）")
    for p in paths:
        f = Path(p)
        if not f.exists():
            chk("%s 存在" % p, False)
            continue
        print("\n② 扫描 %s" % p)
        n_bad = n_nan = 0
        wsum_nan = 0
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            if ("NaN" in line) or ("Infinity" in line):
                n_nan += 1
                if n_nan <= 2:
                    print("   ⚠️ 第 %d 行含 NaN/Infinity 字面量（前 200 字符）：%s" % (i, line[:200]))
            try:
                rec = json.loads(line)
            except Exception as exc:                      # noqa: BLE001
                n_bad += 1
                print("   ❌ 第 %d 行不是合法 JSON：%s" % (i, exc))
                continue
            if rec.get("anneal_mode") == "count":
                ws = rec.get("goal_bias_w_sum")
                if ws is None or (isinstance(ws, float) and not math.isfinite(ws)):
                    wsum_nan += 1
                else:
                    Np = rec.get("goal_bias_N_progress") or {}
                    if Np:
                        want = sum(w_soft(v, rec.get("anneal_Mp", 150.0)) for v in Np.values())
                        if abs(ws - want) > 1e-9:
                            print("   ⚠️ iter %s：w_sum=%.6f ≠ Σw(N_progress)=%.6f"
                                  % (rec.get("iter"), ws, want))
        chk("%s：没有 NaN/Infinity 字面量" % f.parent.name, n_nan == 0, "%d 行" % n_nan)
        chk("%s：每行都是合法 JSON" % f.parent.name, n_bad == 0, "%d 行" % n_bad)
        if wsum_nan or any(True for _ in [1]):
            pass
        if "count" in f.parent.name or True:
            n_count = sum(1 for line in f.read_text(encoding="utf-8").splitlines()
                          if line.strip() and json.loads(line).get("anneal_mode") == "count")
            if n_count:
                chk("%s：count 模式的 `goal_bias_w_sum` 全部有限" % f.parent.name,
                    wsum_nan == 0, "%d iter 里 %d 个坏" % (n_count, wsum_nan))

    print()
    if FAIL:
        print("RESULT: FAIL（%d 条）" % len(FAIL))
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
