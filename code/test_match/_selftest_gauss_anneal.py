# -*- coding: utf-8 -*-
"""`--goal-bias-anneal-shape gauss` 的自检 + 对照表。

① 默认 `linear` 与**旧公式逐位相同**（`(1−r)(1−u)+r`，u=min(tis,denom)/denom）
② `gauss` 的纯函数性质：
   * `tis=0`（t = t_open）⇒ **恰 1.0**（精确）
   * `tis=M_t` ⇒ `r + 0.3679(1−r)`（1/e 精度 1e-12）
   * 单调不增（tis 增大 ⇒ η 不增）
   * `tis → ∞` ⇒ → r（误差 < 1e-9）
   * `t_open = T−1` ⇒ 不除零（该 iter 直接取 r）
   * 与 `linear` 在 t = T−1 处**都**接近 r（两条曲线末端一致）
③ E25a 的真实参数（`t_open1 = 7`、`T = 40`、`r = 0.2`）下 linear vs gauss(M=8/12/16) 的 η_eff 表

用法：`P -u code/test_match/_selftest_gauss_anneal.py`
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_train import goal_bias_eta_scale_gated  # noqa: E402

FAIL: list[str] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    print(("  ✅ " if ok else "  ❌ ") + name + (("：" + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def old_linear(t: int, iters: int, eta_end: float, t_open: int | None) -> float:
    """改动前的实现（照抄，用来断言 `shape="linear"` 逐位不变）。"""
    if t_open is None:
        return 1.0
    r = float(eta_end)
    denom = int(iters) - 1 - int(t_open)
    if denom <= 0:
        return r if int(t) >= int(t_open) else 1.0
    if int(t) <= int(t_open):
        return 1.0
    u = float(min(int(t) - int(t_open), denom)) / float(denom)
    return float((1.0 - r) * (1.0 - u) + r)


def main() -> int:
    print("① 默认 `linear` 与旧实现逐位相同")
    worst = 0.0
    for T in (1, 2, 5, 40, 160):
        for t_open in (None, 0, 1, T // 2, T - 1):
            for r in (0.2, 0.5, 1.0):
                for t in range(0, T):
                    a = goal_bias_eta_scale_gated(t, T, r, t_open=t_open, shape="linear")
                    b = old_linear(t, T, r, t_open)
                    worst = max(worst, abs(a - b))
    chk("max|Δ| == 0（不是 < 1e-12，是**逐位**）", worst == 0.0, "max|Δ| = %.1e" % worst)

    print("\n② gauss 的纯函数性质（r=0.2、T=40、t_open=7、M=12）")
    r, T, t_open, M = 0.2, 40, 7, 12.0
    e0 = goal_bias_eta_scale_gated(t_open, T, r, t_open=t_open, shape="gauss", m_t=M)
    chk("tis=0 ⇒ **恰 1.0**", e0 == 1.0, "%.17g" % e0)
    eM = goal_bias_eta_scale_gated(t_open + int(M), T, r, t_open=t_open, shape="gauss", m_t=M)
    chk("tis=M ⇒ r + (1−r)/e", abs(eM - (r + (1 - r) / math.e)) < 1e-12,
        "实测 %.12f vs 期望 %.12f" % (eM, r + (1 - r) / math.e))
    vals = [goal_bias_eta_scale_gated(t, T, r, t_open=t_open, shape="gauss", m_t=M)
            for t in range(t_open, T)]
    chk("单调不增", all(vals[i] >= vals[i + 1] - 1e-15 for i in range(len(vals) - 1)),
        "min=%.6f max=%.6f" % (min(vals), max(vals)))
    e_far = goal_bias_eta_scale_gated(t_open + 10_000, T + 10_000, r, t_open=t_open,
                                      shape="gauss", m_t=M)
    chk("tis→∞ ⇒ → r（<1e-9）", abs(e_far - r) < 1e-9, "%.12f" % e_far)
    e_edge = goal_bias_eta_scale_gated(T - 1, T, r, t_open=T - 1, shape="gauss", m_t=M)
    chk("t_open=T−1 ⇒ 不除零、该 iter 取 r", abs(e_edge - r) < 1e-15, "%.12f" % e_edge)
    lin_end = goal_bias_eta_scale_gated(T - 1, T, r, t_open=t_open, shape="linear")
    gau_end = goal_bias_eta_scale_gated(T - 1, T, r, t_open=t_open, shape="gauss", m_t=(T - 1 - t_open) / 4)
    chk("末端两条曲线都落在 (r, r+0.05] 内（不越界）",
        r <= lin_end <= r + 0.05 and r <= gau_end <= r + 0.05,
        "linear 端 %.4f、gauss(默认 M=T/4) 端 %.4f" % (lin_end, gau_end))

    print("\n③ E25a 的真实参数（t_open1=7、T=40、r=0.2）下的 η_eff(t) 对照表")
    print()
    print("| t | tis | linear | gauss M=8 | gauss M=12 | gauss M=16 | **gauss M=20** |")
    print("|---|---|---|---|---|---|---|")
    for t in list(range(7, 40, 2)) + [39]:
        tis = t - t_open
        row = [goal_bias_eta_scale_gated(t, T, r, t_open=t_open, shape="linear")]
        for m in (8.0, 12.0, 16.0, 20.0):
            row.append(goal_bias_eta_scale_gated(t, T, r, t_open=t_open, shape="gauss", m_t=m))
        print("| %d | %d | %.3f | %.3f | **%.3f** | %.3f | **%.3f** |"
              % (t, tis, row[0], row[1], row[2], row[3], row[4]))
    print()
    print("· 读法（对照 linear，取 t=15/19/23/27 四个点）：")
    print("  linear   ：%.3f %.3f %.3f %.3f（匀速下降）"
          % tuple(goal_bias_eta_scale_gated(t, T, r, t_open=t_open, shape="linear")
                  for t in (15, 19, 23, 27)))
    for m in (12.0, 20.0):
        print("  gauss M=%-2g：%.3f %.3f %.3f %.3f %s"
              % (m, *[goal_bias_eta_scale_gated(t, T, r, t_open=t_open, shape="gauss", m_t=m)
                      for t in (15, 19, 23, 27)],
                 "← **中段就撤、比 linear 更早**（M 太小，已被否掉）" if m == 12.0
                 else "← **前 3/4 保持、后 1/4 快速贴底**（E25g 采用）"))

    print()
    if FAIL:
        print("RESULT: FAIL（%d 条）" % len(FAIL))
        return 1
    print("RESULT: PASS（全部 7 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
