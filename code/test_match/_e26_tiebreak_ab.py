# -*- coding: utf-8 -*-
"""**E26 汇总**（只读盘）：`random` vs `x` 平局键的 5-iter 训练 A/B。

产出三块，全部从落盘的原始文件算（不重跑任何东西）：

1. **训练读数**（`train.jsonl`，逐 iter + 5 iter 合计/均值）：
   `upg_l1`/`upg_l2`、`coins_p50`/`coins_p90`、`entropy`、`hold_pct`、`decisions`、
   稳定性 `ratio_p99`/`clip_frac`；
2. **位置分布**（`AZAI_S1HP_TIE_REC=1` 采出来的 `tie_rec_pid*.jsonl`，逐决策一条）：
   * 建塔/闪电落点的 **x** 与座位归一量 `dx = x − min_x(player)`（`dx=0` = 贴着自家那一列，
     正是旧平局键 `−x` 系统偏向的地方；P0 `min_x=4`、P1 `min_x=9`，见 `_e26_tie_rec_unit.py` ⑤）；
   * **同一分数下的格子多样性**：`n_tied`（最高分被几格共享）分布、选中格在并列里的
     `rank`（0 = 旧平局键会选的那个）、以及"选中格的**有效个数**" `exp(H)`（H = 落点分布的香农熵，
     座位归一后统计）——A 应该显著更大；
3. **一致性检查**：两臂的 `pos_source`/`iter`/`decisions`/`games` 是否可比（护栏）。

判定（预登记）：
* "random 真的改变了采集分布" ⇒ **建塔 `dx=0` 占比下降**、`n_tied≥2` 里 `rank==0` 占比
  从 100% 掉到 ~`1/n_tied`、`exp(H)` 上升；
* "random 不伤训练" ⇒ `upg_l1`/`upg_l2`/`entropy`/`hold_pct`/`coins_*` 与 B 同量级，
  且 `clip_frac`/`ratio_p99` 不恶化。

用法：
  python code/test_match/_e26_tiebreak_ab.py                     # 默认两个目录
  python code/test_match/_e26_tiebreak_ab.py --json out.json     # 另存机器可读结果
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = {
    "A_random": REPO / "training_history/_e26_tiebreak_random",
    "B_x": REPO / "training_history/_e26_tiebreak_x",
}
#: 两臂必须逐项相同、否则不可比的字段
SAME_FIELDS = ("pos_source", "arch", "head_mlp", "gamma", "lambda", "critic", "seed_x")
# iter 级要报的字段
ITER_FIELDS = ("decisions", "games", "upg_l1", "upg_l2", "upg_producer_root",
               "entropy", "hold_pct", "coins_p50", "coins_p90", "coins_p10",
               "ratio_p99", "clip_frac", "approx_kl", "build_per_game",
               "lightning_per_game", "demolish_per_game")


def _read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_iter_rows(arm_dir: Path) -> list[dict]:
    f = arm_dir / "train.jsonl"
    if not f.is_file():
        raise SystemExit(f"缺 {f}（该臂还没跑？）")
    return _read_jsonl(f)


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * q / 100.0
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _entropy_exp(counts: dict) -> float:
    n = sum(counts.values())
    if n <= 0:
        return float("nan")
    h = -sum((c / n) * math.log(c / n) for c in counts.values() if c > 0)
    return float(math.exp(h))


def load_tie_rec(arm_dir: Path) -> list[dict]:
    d = arm_dir / "_tie_rec"
    rows: list[dict] = []
    for p in sorted(glob.glob(str(d / "tie_rec_pid*.jsonl"))):
        rows.extend(_read_jsonl(Path(p)))
    return rows


def pos_stats(rows: list[dict], minx: dict[int, int]) -> dict:
    """逐决策记录 → 位置分布 + 平局多样性。"""
    out: dict = {}
    for cls, name in ((0, "build"), (17, "light")):
        sub = [r for r in rows if int(r.get("cls", -1)) == int(cls)]
        xs = [int(r["x"]) for r in sub]
        dx = [int(r["x"]) - int(minx[int(r["player"])]) for r in sub]
        n_tied = [int(r["n_tied"]) for r in sub]
        cell = {(int(r["player"]), int(r["x"]), int(r["y"])): 0 for r in sub}
        for r in sub:
            cell[(int(r["player"]), int(r["x"]), int(r["y"]))] += 1
        # 座位归一后的"格"（dx 而不是 x）⇒ 两臂可直接比
        celln: dict = {}
        for r in sub:
            k = (int(r["x"]) - int(minx[int(r["player"])]), int(r["y"]))
            celln[k] = celln.get(k, 0) + 1
        tie = [r for r in sub if int(r["n_tied"]) >= 2]
        ranks = [int(r["rank"]) for r in tie if int(r["rank"]) >= 0]
        norm_rank = [int(r["rank"]) / (int(r["n_tied"]) - 1) for r in tie
                     if int(r["rank"]) >= 0 and int(r["n_tied"]) > 1]
        # 座位镜像坐标：P0 用 x、P1 用 `17 − x`（M51 §5.5 的 `R`）。两者都变成"自家基地在左"，
        # 于是 `xmir` 小 = 靠**自家**那一侧。闪电（类 17）合法格横跨整盘 ⇒ 这一列才是有意义的口径。
        xmir = [int(r["x"]) if int(r["player"]) == 0 else 17 - int(r["x"]) for r in sub]
        out[name] = {
            "n": len(sub),
            "x_p10": _pct(xs, 10), "x_p50": _pct(xs, 50), "x_p90": _pct(xs, 90),
            "dx_p10": _pct(dx, 10), "dx_p50": _pct(dx, 50), "dx_p90": _pct(dx, 90),
            "dx_mean": (sum(dx) / len(dx)) if dx else float("nan"),
            "xmir_p10": _pct(xmir, 10), "xmir_p50": _pct(xmir, 50), "xmir_p90": _pct(xmir, 90),
            "xmir_mean": (sum(xmir) / len(xmir)) if xmir else float("nan"),
            "dx_hist": {int(k): sum(1 for v in dx if v == k)
                        for k in sorted(set(dx))} if dx else {},
            "dx0_pct": (100.0 * sum(1 for v in dx if v == 0) / len(dx)) if dx else float("nan"),
            "x_hist_by_seat": {s: {x: sum(1 for r in sub
                                         if int(r["player"]) == s and int(r["x"]) == x)
                                   for x in sorted({int(r["x"]) for r in sub
                                                    if int(r["player"]) == s})}
                               for s in (0, 1)},
            "n_cand_p50": _pct([int(r["n_cand"]) for r in sub], 50),
            "n_tied_p50": _pct(n_tied, 50), "n_tied_mean": (sum(n_tied) / len(n_tied)
                                                            if n_tied else float("nan")),
            "tie_top_pct": (100.0 * len(tie) / len(sub)) if sub else float("nan"),
            "n_tie_decisions": len(tie),
            "rank0_pct_of_tied": (100.0 * sum(1 for r in ranks if r == 0) / len(ranks))
            if ranks else float("nan"),
            "norm_rank_mean": (sum(norm_rank) / len(norm_rank)) if norm_rank else float("nan"),
            "eff_cells": _entropy_exp(cell),          # 有效落点数（原始坐标）
            "eff_cells_norm": _entropy_exp(celln),    # 有效落点数（座位归一）
            "n_distinct_cells": len(cell),
            "top1_cell_pct": (100.0 * max(cell.values()) / len(sub)) if cell else float("nan"),
        }
    return out


def pos_stats_by_iter(rows: list[dict], minx: dict[int, int]) -> dict[int, dict]:
    """按 iter 分组（`game_id = it*10000 + i`，见 `ppo_v3_train.py` 的 `game_id0=it*10000`）。"""
    iters = sorted({int(r["game_id"]) // 10000 for r in rows})
    return {it: pos_stats([r for r in rows if int(r["game_id"]) // 10000 == it], minx)
            for it in iters}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--dir-a", default="", help="覆盖 A（random）目录")
    ap.add_argument("--dir-b", default="", help="覆盖 B（x）目录")
    args = ap.parse_args(argv)
    if args.dir_a:
        ARMS["A_random"] = Path(args.dir_a)
    if args.dir_b:
        ARMS["B_x"] = Path(args.dir_b)

    data: dict = {}
    for arm, d in ARMS.items():
        rows = load_iter_rows(d)
        recs = load_tie_rec(d)
        minx = {0: 4, 1: 9}                     # HIGHLAND_CELLS（`_e26_tie_rec_unit.py` ⑤）
        data[arm] = {
            "dir": str(d), "n_iters": len(rows), "rows": rows,
            "tie_rec": pos_stats(recs, minx) if recs else {},
            "tie_rec_by_iter": pos_stats_by_iter(recs, minx) if recs else {},
            "n_tie_rec": len(recs),
        }

    # ── ① 可比性护栏 ────────────────────────────────────────────────────────
    print("=" * 96)
    print("① 可比性（两臂必须同口径）")
    print("=" * 96)
    r0, r1 = data["A_random"]["rows"], data["B_x"]["rows"]
    for k in ("pos_source", "arch", "head_mlp", "gamma", "lambda", "critic"):
        a = r0[0].get(k) if r0 else None
        b = r1[0].get(k) if r1 else None
        ok = "✅" if a == b else "❌"
        print(f"  {ok} {k}: A={a!r}  B={b!r}")
    print(f"  iter 数: A={len(r0)}  B={len(r1)}")
    print(f"  逐决策平局记录条数: A={data['A_random']['n_tie_rec']} "
          f"B={data['B_x']['n_tie_rec']}")

    # ── ② 逐 iter 训练读数 ─────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("② 逐 iter 训练读数（A = random，B = x）")
    print("=" * 96)
    hdr = f"{'it':>3} | " + " | ".join(f"{k:>13}" for k in
                                        ("decisions", "upg_l1", "upg_l2", "entropy",
                                         "hold_pct", "coins_p50", "coins_p90",
                                         "ratio_p99", "clip_frac"))
    for it in range(max(len(r0), len(r1))):
        print(f"iter {it}")
        print(hdr)
        for arm in ARMS:
            rows = data[arm]["rows"]
            if it >= len(rows):
                continue
            r = rows[it]
            vals = " | ".join(f"{r.get(k, float('nan')):>13.4g}" for k in
                              ("decisions", "upg_l1", "upg_l2", "entropy", "hold_pct",
                               "coins_p50", "coins_p90", "ratio_p99", "clip_frac"))
            print(f"{it:>3} | {vals}   ← {arm}")
        print()

    # ── ③ 5 iter 合计 ──────────────────────────────────────────────────────
    print("=" * 96)
    print("③ 5 iter 合计 / 均值")
    print("=" * 96)
    agg: dict = {}
    for arm in ARMS:
        rows = data[arm]["rows"]
        s = {
            "n_iters": len(rows),
            "decisions_sum": sum(int(r.get("decisions", 0)) for r in rows),
            "upg_l1_sum": sum(int(r.get("upg_l1", 0)) for r in rows),
            "upg_l2_sum": sum(int(r.get("upg_l2", 0)) for r in rows),
            "upg_producer_root_sum": sum(int(r.get("upg_producer_root", 0)) for r in rows),
            "upg_l1_per_1k": (1000.0 * sum(int(r.get("upg_l1", 0)) for r in rows)
                              / max(1, sum(int(r.get("decisions", 0)) for r in rows))),
            "entropy_mean": sum(float(r.get("entropy", float("nan"))) for r in rows) / len(rows),
            "hold_pct_mean": sum(float(r.get("hold_pct", float("nan"))) for r in rows) / len(rows),
            "coins_p50_mean": sum(float(r.get("coins_p50", float("nan"))) for r in rows) / len(rows),
            "coins_p90_mean": sum(float(r.get("coins_p90", float("nan"))) for r in rows) / len(rows),
            "ratio_p99_max": max(float(r.get("ratio_p99", float("nan"))) for r in rows),
            "clip_frac_mean": sum(float(r.get("clip_frac", float("nan"))) for r in rows) / len(rows),
            "clip_frac_max": max(float(r.get("clip_frac", float("nan"))) for r in rows),
            "build_per_game_mean": sum(float(r.get("build_per_game", 0.0)) for r in rows) / len(rows),
            "lightning_per_game_mean": sum(float(r.get("lightning_per_game", 0.0))
                                           for r in rows) / len(rows),
        }
        agg[arm] = s
    keys = list(agg["A_random"].keys())
    print(f"{'指标':<26}{'A(random)':>16}{'B(x)':>16}{'A/B−1':>10}")
    for k in keys:
        a, b = agg["A_random"][k], agg["B_x"][k]
        rel = (a / b - 1.0) * 100.0 if isinstance(b, (int, float)) and b else float("nan")
        print(f"{k:<26}{a:>16.6g}{b:>16.6g}{rel:>+9.1f}%")

    # ── ④ 位置分布 / 平局多样性 ────────────────────────────────────────────
    print()
    print("=" * 96)
    print("④ 采集位置分布 + 同一分数下的格子多样性（`AZAI_S1HP_TIE_REC=1` 逐决策记录）")
    print("=" * 96)
    for cls_name in ("build", "light"):
        print(f"\n── {'建塔（类 0）' if cls_name == 'build' else '闪电（类 17）'} ──")
        print(f"{'指标':<26}{'A(random)':>16}{'B(x)':>16}{'A−B':>12}")
        sa = data["A_random"]["tie_rec"].get(cls_name, {})
        sb = data["B_x"]["tie_rec"].get(cls_name, {})
        for k in ("n", "x_p10", "x_p50", "x_p90", "xmir_p10", "xmir_p50", "xmir_p90",
                  "xmir_mean", "dx_p10", "dx_p50", "dx_p90", "dx_mean",
                  "dx0_pct", "n_cand_p50", "n_tied_p50", "n_tied_mean", "tie_top_pct",
                  "n_tie_decisions", "rank0_pct_of_tied", "norm_rank_mean", "eff_cells",
                  "eff_cells_norm", "n_distinct_cells", "top1_cell_pct"):
            a, b = sa.get(k), sb.get(k)
            if a is None and b is None:
                continue
            d = (a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else ""
            print(f"{k:<26}{_fmt(a):>16}{_fmt(b):>16}{_fmt(d):>12}")
        # dx 直方图（% of 该类决策）
        for arm, s in (("A_random", sa), ("B_x", sb)):
            h = s.get("dx_hist") or {}
            n = max(1, sum(h.values()))
            print(f"  {arm:<11} dx 直方图: " + " ".join(
                f"{k}:{100.0 * v / n:.1f}%" for k, v in sorted(h.items())))
        for arm, s in (("A_random", sa), ("B_x", sb)):
            print(f"  {arm:<11} 分座位原始 x: " + " ".join(
                f"P{seat}[" + " ".join(f"{x}:{100.0 * c / max(1, sum(h.values())):.1f}%"
                                      for x, c in h.items()) + "]"
                for seat, h in (s.get("x_hist_by_seat") or {}).items()))

    # ── ⑤ 逐 iter 稳定性（位置分布）────────────────────────────────────────
    print()
    print("=" * 96)
    print("⑤ 逐 iter：落点分布是否稳定（建塔，`dx=0` = 贴着自家那一列 ⇒ 旧平局键的偏向）")
    print("=" * 96)
    its = sorted({it for a in ARMS for it in (data[a]["tie_rec_by_iter"] or {})})
    hdr = f"{'it':>3} | {'':<10}{'n':>7}{'dx0%':>8}{'dx_p50':>8}{'eff_cells':>11}{'rank0%':>8}"
    print(hdr)
    for it in its:
        for arm in ARMS:
            s = (data[arm]["tie_rec_by_iter"] or {}).get(it, {}).get("build", {})
            if not s:
                continue
            print(f"{it:>3} | {arm:<10}{s['n']:>7}{s['dx0_pct']:>8.1f}"
                  f"{s['dx_p50']:>8.1f}{s['eff_cells_norm']:>11.2f}"
                  f"{s['rank0_pct_of_tied']:>8.1f}")
        print()

    out = {"agg": agg,
           "iters": {a: data[a]["rows"] for a in ARMS},
           "pos": {a: data[a]["tie_rec"] for a in ARMS},
           "pos_by_iter": {a: data[a]["tie_rec_by_iter"] for a in ARMS},
           "n_tie_rec": {a: data[a]["n_tie_rec"] for a in ARMS}}
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1,
                                              default=float), encoding="utf-8")
        print(f"\n[json] → {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
