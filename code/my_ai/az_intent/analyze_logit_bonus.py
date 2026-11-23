"""**变体 B（logit 偏置）A/B 判定脚本** —— 四条判据一起出（计划 §3 / §9.5）。

```
① 采纳率（**主判据**）：升级类"可用时"选它的比例
     · argmax 口径 = `upg_argmax_pct`（**与基线 3.9% 同口径**，`diag_upgrade_availability` 的 B1）
     · 采样口径   = `upg_sampled_pct`（rollout 真的选了升级类；本训练是多项采样）
     · 逐类口径   = `logit_bonus.csv` 的 n_chosen/n_avail（"这一类可用时选这一类"）
② 类份额曲线是否被拉平（各 arm 最后 10 iter 的 class_hist 份额 + 冷门类的份额变化）
③ 前置溢出：build_per_game / lightning_per_game / coins_p90（目标类被抬高的 iter 里有没有动）
④ 稳定性：ratio_p99 / clip_frac / entropy

用法：
  python code/my_ai/az_intent/analyze_logit_bonus.py \
      --a training_history/ppo_v3_e7a_logitbonus_l200 \
      --b training_history/ppo_v3_e7b_logitbonus_l000 \
      [--e6a ...] [--e6b ...] [--tail 10]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT                       # noqa: E402

UPG = tuple(range(1, 16))          # 升级类 = 类 1..15（`ppo_v3_pos.TUPGRADE_CLASSES` 同一口径）


def load_jsonl(d: Path) -> list[dict]:
    p = Path(d) / "train.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_csv(d: Path, name: str) -> list[dict]:
    p = Path(d) / name
    if not p.exists():
        return []
    import csv
    with open(p, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return default


def _nanmean(vals: Sequence[float]) -> float:
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(a.mean()) if a.size else float("nan")


def tail_mean(rows: Sequence[dict], key: str, tail: int) -> float:
    vals = [_f(r.get(key)) for r in rows[-int(tail):]]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def head_mean(rows: Sequence[dict], key: str, head: int) -> float:
    vals = [_f(r.get(key)) for r in rows[:int(head)]]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def class_share(rows: Sequence[dict], tail: int) -> np.ndarray:
    """最后 `tail` 个 iter 的**合并**类份额（%）。"""
    h = np.zeros(24, dtype=np.float64)
    for r in rows[-int(tail):]:
        h += np.asarray(r.get("class_hist") or np.zeros(24), dtype=np.float64)
    s = h.sum()
    return 100.0 * h / (s if s else 1.0)


def flatten_index(share_pct: np.ndarray, cold_below: float = 1.0) -> dict[str, float]:
    """**"类份额有没有被拉平"**的三个标量（判据②）。

    * `eff_classes` = `exp(−Σ p log p)`（p 归一化到 1）⇒ **有效类数**，越平越大（上限 24）；
    * `cold_share_pct` = 份额 < `cold_below`% 的那些类的份额合计（"冷门类的总盘子"）；
    * `cold_n` = 份额 < `cold_below`% 的类个数。
    """
    p = np.asarray(share_pct, dtype=np.float64)
    p = p / max(p.sum(), 1e-12)
    nz = p[p > 0]
    eff = float(np.exp(-(nz * np.log(nz)).sum())) if nz.size else 0.0
    mask = p * 100.0 < float(cold_below)
    return {"eff_classes": eff, "cold_share_pct": float(100.0 * p[mask].sum()),
            "cold_n": float(mask.sum())}


def per_class_adopt(csv_rows: Sequence[dict], tail: int) -> dict[int, dict[str, float]]:
    """从 `logit_bonus.csv` 取最后 `tail` 个 iter：每类的 n_chosen / n_avail / 采纳率 / 偏置。"""
    if not csv_rows:
        return {}
    iters = sorted({int(r["iter"]) for r in csv_rows})
    keep = set(iters[-int(tail):])
    agg: dict[int, dict[str, float]] = {}
    for r in csv_rows:
        if int(r["iter"]) not in keep:
            continue
        c = int(r["cls"])
        a = agg.setdefault(c, {"n_chosen": 0.0, "n_avail": 0.0, "bias": [], "f": []})
        a["n_chosen"] += _f(r["n_chosen"], 0.0)
        a["n_avail"] += _f(r["n_avail"], 0.0)
        a["bias"].append(_f(r["bias_mean_avail"]))
        a["f"].append(_f(r["f"]))
    out: dict[int, dict[str, float]] = {}
    for c, a in agg.items():
        out[c] = {"n_chosen": a["n_chosen"], "n_avail": a["n_avail"],
                  "adopt_pct": (100.0 * a["n_chosen"] / a["n_avail"] if a["n_avail"] else float("nan")),
                  "bias": _nanmean(a["bias"]) if a["bias"] else float("nan"),
                  "f": a["f"][-1] if a["f"] else float("nan")}
    return out


def block(name: str, rows: Sequence[dict], csv: Sequence[dict], tail: int) -> dict[str, Any]:
    if not rows:
        print(f"[{name}] **没有 train.jsonl**（还没跑到）")
        return {}
    pc = per_class_adopt(csv, tail)
    has_lb = any("logit_bonus_lambda" in r for r in rows)
    sh = class_share(rows, tail)
    out = {
        "name": name, "iters": len(rows), "last_iter": int(rows[-1]["iter"]),
        "lb": bool(has_lb),
        "lam": (_f(rows[-1].get("logit_bonus_lambda")) if has_lb else 0.0),
        # ① 采纳率（两个口径）
        "upg_argmax_pct": tail_mean(rows, "upg_argmax_pct", tail),
        "upg_sampled_pct": tail_mean(rows, "upg_sampled_pct", tail),
        "upg_argmax_pct_first5": head_mean(rows, "upg_argmax_pct", 5),
        "upg_sampled_pct_first5": head_mean(rows, "upg_sampled_pct", 5),
        "n_upg_avail": tail_mean(rows, "n_upg_avail", tail),
        # ③ 前置溢出
        "build_per_game": tail_mean(rows, "build_per_game", tail),
        "lightning_per_game": tail_mean(rows, "lightning_per_game", tail),
        "coins_p90": tail_mean(rows, "coins_p90", tail),
        "hold_pct": tail_mean(rows, "hold_pct", tail),
        # ④ 稳定性
        "ratio_p99": tail_mean(rows, "ratio_p99", tail),
        "clip_frac": tail_mean(rows, "clip_frac", tail),
        "entropy": tail_mean(rows, "entropy", tail),
        "ratio_epoch0_max": max(_f(r.get("ratio_epoch0_measured"))
                                if "ratio_epoch0_measured" in r else _f(r.get("approx_kl")) * 0
                                for r in rows) if rows else float("nan"),
        "share": sh,
        "flat": flatten_index(sh),
        "pc": pc,
    }
    if has_lb:
        out.update({
            "bias_avail_max": tail_mean(rows, "logit_bonus_bias_avail_max", tail),
            "bias_min": tail_mean(rows, "logit_bonus_bias_min", tail),
            "f_max": tail_mean(rows, "logit_bonus_f_max", tail),
            "f_mean": tail_mean(rows, "logit_bonus_f_mean", tail),
        })
    return out


def print_block(b: dict[str, Any], tail: int) -> None:
    if not b:
        return
    print(f"\n### {b['name']}（{b['iters']} iter，到 iter {b['last_iter']}；最后 {tail} iter 的均值）")
    if b["lb"]:
        print(f"- λ={b['lam']:.6g}；**偏置（只看可用项）max={b['bias_avail_max']:+.3f} "
              f"min={b['bias_min']:+.3f} logits**；f max={b['f_max']:.4f} mean={b['f_mean']:.4f}")
    print(f"- **① 采纳率**：argmax 口径 **{b['upg_argmax_pct']:.2f}%**（基线 3.9%）"
          f" / 采样口径 {b['upg_sampled_pct']:.2f}%；前 5 iter：{b['upg_argmax_pct_first5']:.2f}%"
          f" / {b['upg_sampled_pct_first5']:.2f}%；分母 n(升级类可用) ≈ {b['n_upg_avail']:.0f}/iter")
    print(f"- ③ 前置溢出：build/局 {b['build_per_game']:.1f}、闪电/局 {b['lightning_per_game']:.2f}、"
          f"coins_p90 {b['coins_p90']:.1f}、HOLD% {b['hold_pct']:.1f}")
    print(f"- ④ 稳定性：ratio_p99 {b['ratio_p99']:.3f}、clip_frac {b['clip_frac']:.4f}、"
          f"entropy {b['entropy']:.4f}")
    fl = b["flat"]
    print(f"- ② 类份额是否拉平：**有效类数 {fl['eff_classes']:.3f}**（上限 24）、"
          f"冷门类（份额<1%）合计 **{fl['cold_share_pct']:.2f}%** / {fl['cold_n']:.0f} 个")
    if b["pc"]:
        rows = [(c, v) for c, v in b["pc"].items() if v["n_avail"] > 0]
        rows.sort(key=lambda t: -t[1]["n_chosen"])
        print("- **①（逐类）采纳率 = 该类可用时选该类**：")
        print("  | cls | 名称 | n_avail | n_chosen | 采纳% | 偏置(logits) |")
        print("  |---|---|---|---|---|---|")
        for c, v in rows:
            mark = "**" if c in UPG else ""
            print(f"  | {c} | {mark}{CLASS_SHORT[c]}{mark} | {v['n_avail']:.0f} | "
                  f"{v['n_chosen']:.0f} | {v['adopt_pct']:.2f} | {v['bias']:+.3f} |")
        ua = sum(v["n_avail"] for c, v in b["pc"].items() if c in UPG)
        uc = sum(v["n_chosen"] for c, v in b["pc"].items() if c in UPG)
        print(f"  **升级类合计：{uc:.0f}/{ua:.0f} = {100.0 * uc / ua:.2f}%**（= 采样口径的逐类版）")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="变体 B（logit 偏置）A/B 判定")
    ap.add_argument("--a", default="training_history/ppo_v3_e7a_logitbonus_l200")
    ap.add_argument("--b", default="training_history/ppo_v3_e7b_logitbonus_l000")
    ap.add_argument("--e6a", default="training_history/ppo_v3_e6a_scratch_noexplore")
    ap.add_argument("--e6b", default="training_history/ppo_v3_e6b_scratch_explore_b010_stopped")
    ap.add_argument("--tail", type=int, default=10)
    args = ap.parse_args(argv)
    tail = int(args.tail)

    blocks = {}
    for nm, d in (("A（λ>0）", args.a), ("B（λ=0，现役）", args.b),
                  ("E6a（参考：从零无探索）", args.e6a), ("E6b（参考：奖励版探索）", args.e6b)):
        dd = Path(d)
        blocks[nm] = block(nm, load_jsonl(dd), load_csv(dd, "logit_bonus.csv"), tail)
    for nm in blocks:
        print_block(blocks[nm], tail)

    a, b = blocks.get("A（λ>0）"), blocks.get("B（λ=0，现役）")
    print("\n### 判据汇总（A − B）")
    if not a or not b:
        print("- 两臂还没都跑完 ⇒ 无法判定（未验证）")
        return 0
    d = lambda k: a[k] - b[k]                                    # noqa: E731
    print(f"| 判据 | 量 | A | B | Δ(A−B) |")
    print(f"|---|---|---|---|---|")
    for label, k in (("①", "upg_argmax_pct"), ("①", "upg_sampled_pct"),
                     ("②", "eff_classes"), ("②", "cold_share_pct"),
                     ("③", "build_per_game"), ("③", "lightning_per_game"),
                     ("③", "coins_p90"), ("④", "ratio_p99"), ("④", "clip_frac"),
                     ("④", "entropy")):
        if k in ("eff_classes", "cold_share_pct"):
            va, vb = a["flat"][k], b["flat"][k]
            print(f"| {label} | {k} | {va:.4f} | {vb:.4f} | {va - vb:+.4f} |")
            continue
        print(f"| {label} | {k} | {a[k]:.4f} | {b[k]:.4f} | {d(k):+.4f} |")
    ua = sum(v["n_avail"] for c, v in a.get("pc", {}).items() if c in UPG)
    uc = sum(v["n_chosen"] for c, v in a.get("pc", {}).items() if c in UPG)
    ub = sum(v["n_avail"] for c, v in b.get("pc", {}).items() if c in UPG)
    ubc = sum(v["n_chosen"] for c, v in b.get("pc", {}).items() if c in UPG)
    if ua and ub:
        print(f"| ① | 升级类逐类采纳（CSV） | {100.0 * uc / ua:.4f} | {100.0 * ubc / ub:.4f} | "
              f"{100.0 * uc / ua - 100.0 * ubc / ub:+.4f} |")
    print(f"\n### ② 类份额（最后 {tail} iter 合并，单位 %）")
    print("| cls | 名称 | A | B | Δpp |")
    print("|---|---|---|---|---|")
    for c in range(24):
        sa, sb = a["share"][c], b["share"][c]
        if max(sa, sb) > 0.02:
            mark = "**" if c in UPG else ""
            print(f"| {c} | {mark}{CLASS_SHORT[c]}{mark} | {sa:.3f} | {sb:.3f} | {sa - sb:+.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
