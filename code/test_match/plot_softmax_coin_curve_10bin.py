# -*- coding: utf-8 -*-
"""把 rollout 软最大标签 / 值网 V(s) 按 **10 币一组** 分箱，画成折线图。

数据：`training_history/rollout_softmax_s1_20261105/decisions.npz`
（由 `code/test_match/extract_softmax_s1.py` 生成，172,752 个决策点 / 256 局）

口径提醒：这是 **观测分箱**（按真实 coins 分箱、对每箱求标签均值），
**混杂口径，仅作形状参考**——真实折点要看 `surrogate_softmax_s1_coin_sweep.py`
的定局面反事实 sweep（docs/rollout_softmax_s1_20261105.md §2.1）。

产出：
  docs/figures/rollout_softmax_vs_coins_10bin.png  折线图
  docs/figures/rollout_softmax_vs_coins_10bin.json 每箱均值（md 表格由它生成）
  stdout: markdown 表格

用法：
  & "C:\\Users\\...\\python.exe" -u code/test_match/plot_softmax_coin_curve_10bin.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NPZ = ROOT / "training_history" / "rollout_softmax_s1_20261105" / "decisions.npz"
FIGDIR = ROOT / "docs" / "figures"

# 可选：--xmax N 只画 coins < N 的部分（单独截出一张图）
XMAX = None
if "--xmax" in sys.argv:
    XMAX = int(sys.argv[sys.argv.index("--xmax") + 1])

_suffix = f"_x{XMAX}" if XMAX is not None else ""
PNG = FIGDIR / f"rollout_softmax_vs_coins_10bin{_suffix}.png"
JSON = FIGDIR / f"rollout_softmax_vs_coins_10bin{_suffix}.json"

BIN = 10  # 10 币一组
# 每箱要平均的字段（V 单位；HP = V × 20）
COLS = [
    ("V", "V(s)"),
    ("s1sm_0.05", "S1_0.05"),
    ("s2sm_0.05", "S2_0.05"),
    ("s1sm_0.1", "S1_0.1"),
    ("s2sm_0.1", "S2_0.1"),
]
# 空箱阈值：少于这么多条的箱子在图上标成"稀疏尾部"
SPARSE_N = 50


def main(xmax: int | None = None) -> None:
    if not NPZ.exists():
        sys.exit(f"[ERROR] 找不到 {NPZ}，先跑 code/test_match/extract_softmax_s1.py")
    d = np.load(NPZ)
    coins = d["coins"].astype(np.int64)
    n_all = coins.size
    print(f"[data] {NPZ.relative_to(ROOT)}  n={n_all}  coins={coins.min()}..{coins.max()}")

    # ---- 分箱 ----
    lo = (coins // BIN) * BIN
    edges = np.arange(0, lo.max() + BIN, BIN)
    rows = []
    for e in edges:
        m = lo == e
        n = int(m.sum())
        if n == 0:
            continue
        r = {"lo": int(e), "hi": int(e + BIN), "n": n}
        for key, _ in COLS:
            r[key] = float(d[key][m].mean())
        rows.append(r)
    print(f"[bin] 非空箱 {len(rows)} 个：{rows[0]['lo']}-{rows[0]['hi']} .. {rows[-1]['lo']}-{rows[-1]['hi']}")
    assert sum(r["n"] for r in rows) == n_all, "分箱丢样本"
    if xmax is not None:
        rows = [r for r in rows if r["lo"] < xmax]
        print(f"[zoom] 截取 coins < {xmax}：剩 {len(rows)} 个箱（n={sum(r['n'] for r in rows)}）")
    centers = np.array([r["lo"] + BIN / 2 for r in rows])
    ymax = max(r[key] for r in rows for key, _ in COLS)
    ytop = min(1.08, max(0.12, ymax * 1.25 + 0.02))

    # ---- markdown 表 ----
    print("\n[md table]")
    hdr = "| 金币区间 | n | " + " | ".join(lbl for _, lbl in COLS) + " |"
    sep = "|---|---|" + "---|" * len(COLS)
    print(hdr)
    print(sep)
    for r in rows:
        cells = []
        for key, _ in COLS:
            cells.append(f"{r[key]:+.4f}")
        tag = " **" if (r["lo"] <= 90 < r["hi"]) else ""
        name = f"{r['lo']}-{r['hi']}"
        print("| " + name + tag + " | " + f"{r['n']}" + " | " + " | ".join(cells) + " |")
    print("（V 单位；×20 = HP。**粗体**那一行 = 含 90 的箱子）")

    # ---- 逐箱增量 + 观测折点比（只看形状，不作因果结论）----
    print("\n[Δ / bin] 跨边界 x 的增量 = mean(x-(x+10) 箱) − mean((x-10)-x 箱)，单位 HP：")
    for key, lbl in COLS:
        vals = np.array([r[key] for r in rows])
        d_hp = 20 * np.diff(vals)
        out = [
            f"跨{rows[i]['hi']}:{d_hp[i]:+.2f}"
            for i in range(len(d_hp))
            if rows[i]["hi"] in (50, 60, 70, 80, 90, 100, 110, 120)
        ]
        print(f"  {lbl:8s} " + "  ".join(out))

    print("\n[observed kink ratio] slope(前 10 币) / slope(后 10 币)，箱边界正好落在 thr：")
    idx = {r["lo"]: i for i, r in enumerate(rows)}
    for thr in (60, 90):
        i = idx[thr]
        for key, lbl in COLS:
            vals = np.array([r[key] for r in rows])
            before = vals[i] - vals[i - 1]
            after = vals[i + 1] - vals[i]
            ratio = before / after if abs(after) > 1e-9 else float("nan")
            print(
                f"  thr={thr:3d} {lbl:8s} 前={before:+.4f} 后={after:+.4f} "
                f"比={ratio:+8.2f} 跳变={20 * (after - before):+.2f} HP"
            )
    print("  （后段斜率≈0 时比值会爆掉 ⇒ 观测折点比不可用作因果读数；")
    print("    'V 无折点' 只在定局面反事实口径成立，见 docs §2.1）")

    # ---- JSON ----
    FIGDIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": str(NPZ.relative_to(ROOT)).replace("\\", "/"),
        "n_decisions": int(n_all),
        "bin": BIN,
        "unit": "V (HP = 20*V)",
        "note": "观测分箱（按真实 coins 分箱求均值），混杂口径，仅作形状参考",
        "rows": rows,
    }
    JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[out] {JSON.relative_to(ROOT)}")

    # ---- 画图 ----
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 200

    style = {
        "V": dict(color="#222222", lw=2.6, ls="-", marker="o", ms=5),
        "s1sm_0.05": dict(color="#1f77b4", lw=2.2, ls="-", marker="o", ms=5),
        "s2sm_0.05": dict(color="#d62728", lw=2.2, ls="-", marker="s", ms=4.5),
        "s1sm_0.1": dict(color="#1f77b4", lw=1.4, ls="--", marker="", ms=0, alpha=0.65),
        "s2sm_0.1": dict(color="#d62728", lw=1.4, ls="--", marker="", ms=0, alpha=0.65),
    }
    fig, (ax, axn) = plt.subplots(
        2, 1, figsize=(12.5, 8.2), sharex=True, layout="constrained",
        gridspec_kw=dict(height_ratios=[3.6, 1.0]),
    )
    fig.get_layout_engine().set(h_pad=0.02)
    xs = centers
    for key, lbl in COLS:
        ax.plot(xs, [r[key] for r in rows], label=lbl, **style[key])

    # 稀疏尾部
    sparse = [r for r in rows if r["n"] < SPARSE_N]
    if sparse:
        x0 = sparse[0]["lo"] - BIN / 2
        x1 = rows[-1]["hi"]
        ax.axvspan(x0, x1, color="#bbbbbb", alpha=0.18, lw=0, zorder=0)
        axn.axvspan(x0, x1, color="#bbbbbb", alpha=0.18, lw=0, zorder=0)
        ax.text(x0 + 2, 0.03, f"稀疏尾部（每箱 n<{SPARSE_N}）",
                transform=ax.get_xaxis_transform(), color="#666666", fontsize=10,
                ha="left", va="bottom")

    # 闪电价 90
    ax.axvline(90, color="#e08a00", ls="--", lw=1.8, zorder=1)
    ax.annotate(
        "闪电价 90", xy=(90, ytop * 0.82), xytext=(97, ytop * 0.90),
        color="#b87200", fontsize=11.5, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#b87200", lw=1.2,
                        shrinkA=2, shrinkB=2),
    )
    axn.axvline(90, color="#e08a00", ls="--", lw=1.8, zorder=1)

    ax.set_ylabel("值  （V 单位）", fontsize=12.5)
    ax.set_ylim(-0.06, ytop)
    sec = ax.secondary_yaxis("right", functions=(lambda v: v * 20, lambda h: h / 20))
    sec.set_ylabel("值  （HP = V × 20）", fontsize=12.5)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.grid(True, which="major", color="#dddddd", lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.legend(fontsize=11, loc="upper left", framealpha=0.92, ncol=1)
    ax.set_title(
        "值网 V(s) 与 rollout 软最大标签随金币的变化（10 币一组；实线 τ=0.05，虚线 τ=0.1）\n"
        "注：观测分箱、混杂口径，仅作形状参考（因果折点见 docs/rollout_softmax_s1_20261105.md §2–§3）",
        fontsize=12.5, pad=10, loc="left",
    )

    axn.bar(xs, [r["n"] for r in rows], width=BIN * 0.78, color="#8a8a8a", alpha=0.85)
    axn.set_yscale("log")
    axn.set_ylabel("每箱决策数 n（log）", fontsize=11)
    axn.set_xlabel("金币区间（10 币一组，横轴为组中值）", fontsize=12.5)
    axn.grid(True, axis="y", which="major", color="#e5e5e5", lw=0.7)
    axn.set_axisbelow(True)
    axn.xaxis.set_major_locator(MultipleLocator(20))
    if xmax is not None:
        axn.set_xlim(-4, xmax + 2)
    else:
        axn.set_xlim(-4, rows[-1]["hi"] + 2)

    for a in (ax, axn):
        for s in a.spines.values():
            s.set_color("#999999")
    fig.savefig(PNG, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[out] {PNG.relative_to(ROOT)}  ({PNG.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main(XMAX)
