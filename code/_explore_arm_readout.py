"""一条训练臂的**四条判据读数**（只读 `train.jsonl` / `logit_bonus.csv`；不跑对局、不载 ckpt）。

用途：E8b / E9 / E10 三条在线臂**每跑完一条**就立刻出这个读数（用户要求"别等全部跑完"）。
口径**逐字沿用** `docs/plan_logit_bonus_exploration_20261122.md` §9.5 与
`check_progress_web.py` 的八项恒等式（`UPGRADE1_CLASSES / UPGRADE2_CLASSES / AMBIG / OTHER`）。

用法：
  python code/_explore_arm_readout.py --dir training_history/ppo_v3_e9_scratch_share25 \
      [--vs training_history/ppo_v3_e8b_scratch_control] [--tail 10]

⚠️ 三个口径提醒（写进报告，别混）：
  ① 训练侧 **argmax 基线 ≈ 0%**（`logit_bonus_exploration_result_20261122.md` §6.2 实测 0/2219），
     与**部署侧**的 3.9%（`diag_upgrade_availability` B1：真对手 / 部署路径 / masked argmax）**不是一回事**；
     所以两臂比较**只看同口径的 Δ**，不拿训练侧数字直接对 3.9%。
  ② `upg_sampled_pct` 是 rollout **多项采样**的真实行为（训练侧唯一能代表"真的干了什么"的口径）。
  ③ 逐类采纳率只有**变体 B**（λ>0）才落 `logit_bonus.csv`；**变体 C（subset）不写该表**
     （`ppo_v3_train.py:1801` 的 `if lb_ctrl is not None`）⇒ E10 的逐类读数只能用 `class_hist` 份额。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT                       # noqa: E402

UPG = tuple(range(1, 16))
G_BUILD = (0,)
G_L1 = (1, 5, 9)
G_L2 = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
G_AMB = (13,)                      # 类 13 = 歧义（同一类号可能是 L1 也可能 L2）⇒ 单列
G_LIGHT = (17,)
G_OTH = (18, 19, 20, 21, 22)
G_DOWN = (16,)
G_HOLD = (23,)

#: 判据①的主口径（逐 iter 字段名）
K_ARGMAX = "upg_argmax_pct"
K_SAMPLED = "upg_sampled_pct"
#: 判据③ 前置溢出
K_SPILL = ("build_per_game", "lightning_per_game", "demolish_per_game", "coins_p90",
           "p_light_given_avail")
#: 判据④ 稳定性
K_STAB = ("ratio_p99", "clip_frac", "entropy", "approx_kl")


def load_rows(d: Path) -> list[dict]:
    p = Path(d) / "train.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_csv(d: Path) -> list[dict]:
    p = Path(d) / "logit_bonus.csv"
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def mean_of(rows: list[dict], key: str) -> float:
    v = [float(r[key]) for r in rows
         if r.get(key) is not None and np.isfinite(float(r[key]))]
    return float(np.mean(v)) if v else float("nan")


def max_of(rows: list[dict], key: str) -> float:
    v = [float(r[key]) for r in rows
         if r.get(key) is not None and np.isfinite(float(r[key]))]
    return float(np.max(v)) if v else float("nan")


def shares(rows: list[dict]) -> tuple[dict[str, float], np.ndarray, float]:
    """八项份额（%），`class_hist` 合并 ⇒ 各项之和必须 = 100（面板恒等式）。"""
    h = np.zeros(24, dtype=np.float64)
    for r in rows:
        h += np.asarray(r.get("class_hist") or np.zeros(24), dtype=np.float64)
    tot = float(h.sum())
    p = 100.0 * h / (tot if tot else 1.0)

    def s(idxs) -> float:
        return float(sum(p[i] for i in idxs))

    out = {"HOLD": s(G_HOLD), "建": s(G_BUILD), "拆": s(G_DOWN), "升L1": s(G_L1),
           "升L2": s(G_L2), "类13": s(G_AMB), "闪": s(G_LIGHT), "其他": s(G_OTH)}
    return out, p, tot


def per_class_adopt(csv_rows: list[dict], keep_iters: set[int]) -> dict[int, dict[str, float]]:
    agg: dict[int, dict[str, float]] = {}
    for r in csv_rows:
        try:
            if int(r["iter"]) not in keep_iters:
                continue
            c = int(r["cls"])
        except (TypeError, ValueError):
            continue
        a = agg.setdefault(c, {"n_chosen": 0.0, "n_avail": 0.0, "bias": []})
        a["n_chosen"] += float(r.get("n_chosen") or 0)
        a["n_avail"] += float(r.get("n_avail") or 0)
        try:
            b = float(r.get("bias_mean_avail"))
            if np.isfinite(b):
                a["bias"].append(b)
        except (TypeError, ValueError):
            pass
    return {c: {"n_chosen": v["n_chosen"], "n_avail": v["n_avail"],
                "adopt_pct": (100.0 * v["n_chosen"] / v["n_avail"] if v["n_avail"] else float("nan")),
                "bias": (float(np.mean(v["bias"])) if v["bias"] else float("nan"))}
            for c, v in agg.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="臂的 out-dir")
    ap.add_argument("--vs", default="", help="对照臂 out-dir（可选；给 Δ）")
    ap.add_argument("--tail", type=int, default=10, help="最后 N 个 iter 取均值（默认 10）")
    ap.add_argument("--head", type=int, default=5, help="前 N 个 iter（早期窗口）")
    ap.add_argument("--max-iter", type=int, default=-1,
                    help="只用到 iter ≤ 该值的记录（做**同 iter 窗口**的跨臂对比，例如 E8 只跑到 21）")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                                    # noqa: BLE001
        pass

    d = Path(args.dir)
    rows = load_rows(d)
    if int(args.max_iter) >= 0:
        rows = [r for r in rows if int(r["iter"]) <= int(args.max_iter)]
    if not rows:
        print(f"[readout] {d} 没有 train.jsonl ⇒ 还没跑到")
        return 1
    i0, i1 = int(rows[0]["iter"]), int(rows[-1]["iter"])
    print(f"\n## `{d.name}` — {len(rows)} 条 train.jsonl（iter {i0}..{i1}）")

    tail_rows, head_rows = rows[-int(args.tail):], rows[:int(args.head)]
    per_iter = mean_of(tail_rows, "wall_iter_s")
    print(f"- 每 iter 墙钟（最后 {args.tail}）: {per_iter:.1f} s；"
          f"决策数/iter ≈ {mean_of(tail_rows, 'decisions'):.0f}")

    # ── ① 采纳率（两个口径）──────────────────────────────────────────────
    print(f"\n### ① 采纳率（升级类 1..15 **可用时**被选的比例，%）")
    print(f"| 窗口 | argmax 口径 `{K_ARGMAX}` | sampled 口径 `{K_SAMPLED}` | n_upg_avail/iter |")
    print("|---|---|---|---|")
    for nm, rr in (("前 %d iter" % args.head, head_rows), ("最后 %d iter" % args.tail, tail_rows),
                   ("全部 %d iter" % len(rows), rows)):
        print(f"| {nm} | {mean_of(rr, K_ARGMAX):.3f} | {mean_of(rr, K_SAMPLED):.3f} | "
              f"{mean_of(rr, 'n_upg_avail'):.0f} |")

    # ── ② 类份额（八项恒等式）────────────────────────────────────────────
    sh, p, tot = shares(tail_rows)
    print(f"\n### ② 类份额（最后 {args.tail} iter 合并，单位 %；Σ决策 = {tot:.0f}）")
    print("| HOLD | 建 | 拆 | 升L1 | 升L2 | 类13 | 闪 | 其他 | **合计** |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("| " + " | ".join(f"{v:.2f}" for v in sh.values())
          + f" | **{sum(sh.values()):.2f}** |")
    top = np.argsort(-p)[:8]
    print(f"- 份额前 8 的类：" + "、".join(f"{c}:{CLASS_SHORT[int(c)]} {p[c]:.2f}%" for c in top))
    print(f"- 升级类 1..15 合计份额 = {100.0 * p[list(UPG)].sum() / 100.0:.3f}%")

    # ── ③ 前置溢出 ───────────────────────────────────────────────────────
    print(f"\n### ③ 前置溢出 / 行为（最后 {args.tail} iter 均值）")
    print("| " + " | ".join(K_SPILL) + " |")
    print("|" + "---|" * len(K_SPILL))
    print("| " + " | ".join(f"{mean_of(tail_rows, k):.3f}" for k in K_SPILL) + " |")

    # ── ④ 稳定性 ─────────────────────────────────────────────────────────
    print(f"\n### ④ 稳定性（最后 {args.tail} iter 均值 / 全部 iter 的 max）")
    print("| 量 | 均值(尾) | max(全部) | 阈值 |")
    print("|---|---|---|---|")
    thr = {"ratio_p99": "< 3.0", "clip_frac": "< 0.2", "entropy": "> 0.3", "approx_kl": "< 0.02"}
    for k in K_STAB:
        print(f"| {k} | {mean_of(tail_rows, k):.4f} | {max_of(rows, k):.4f} | {thr[k]} |")
    print(f"- entropy 逐 iter 是否单调塌陷：前 5 均值 "
          f"{mean_of(head_rows, 'entropy'):.4f} → 尾 5 均值 {mean_of(rows[-5:], 'entropy'):.4f}")

    # ── 变体 B 专属：逐类采纳率（logit_bonus.csv）────────────────────────
    csv_rows = load_csv(d)
    if csv_rows:
        keep = {int(r["iter"]) for r in tail_rows}
        pc = per_class_adopt(csv_rows, keep)
        print(f"\n### ① 逐类采纳率（`logit_bonus.csv`，最后 {args.tail} iter 合并）")
        print("| cls | 名称 | n_avail | n_chosen | 采纳% | 平均偏置(logits, 只看可用项) |")
        print("|---|---|---|---|---|---|")
        for c in list(UPG) + [17, 18, 21, 22, 0, 16, 23]:
            v = pc.get(c)
            if not v or not v["n_avail"]:
                continue
            mark = "**" if c in UPG else ""
            print(f"| {c} | {mark}{CLASS_SHORT[c]}{mark} | {v['n_avail']:.0f} | {v['n_chosen']:.0f} | "
                  f"{v['adopt_pct']:.3f} | {v['bias']:+.3f} |")
        ua = sum(v["n_avail"] for c, v in pc.items() if c in UPG)
        uc = sum(v["n_chosen"] for c, v in pc.items() if c in UPG)
        if ua:
            print(f"- **升级类合计采纳（逐类口径）= {uc:.0f}/{ua:.0f} = {100.0 * uc / ua:.3f}%**")
    else:
        lam = rows[-1].get("logit_bonus_lambda")
        why = ("λ=0（对照臂）⇒ 不建控制器、不写该表"
               if not lam or float(lam) == 0.0 else
               "变体 C/subset 模式（`ppo_v3_train.py:1801` 的 `if lb_ctrl is not None`）不写该表")
        print(f"\n### ① 逐类采纳率：**无 `logit_bonus.csv`**（{why}）")
        print("  ⇒ 逐类只能看 `class_hist` 份额（②）；聚合口径看上面的 `upg_argmax_pct / upg_sampled_pct`。"
              "E10 的逐类**因果**读数走 `subset_bias_games.csv`。")

    # ── 变体 C 专属：本 iter 偏置覆盖率 ──────────────────────────────────
    if any("logit_bonus_subset_p_eff" in r for r in rows):
        print(f"\n### 变体 C 覆盖率（最后 {args.tail} iter）")
        print(f"- p_eff {mean_of(tail_rows, 'logit_bonus_subset_p_eff'):.4f}；"
              f"偏置局占比 {mean_of(tail_rows, 'logit_bonus_subset_bias_pct'):.2f}%；"
              f"偏置局 {mean_of(tail_rows, 'logit_bonus_subset_n_biased'):.1f}/"
              f"{mean_of(tail_rows, 'logit_bonus_subset_n_games'):.0f}")
        cnt = np.mean([np.asarray(r.get("logit_bonus_subset_class_cnt") or np.zeros(24), dtype=float)
                       for r in tail_rows], axis=0)
        pool = [(c, float(cnt[c])) for c in range(24) if cnt[c] > 0]
        print("- 每 iter 各类被抽中次数均值：" +
              "、".join(f"{c}:{CLASS_SHORT[c]}×{n:.2f}" for c, n in pool))

    # ── 与对照臂的 Δ ─────────────────────────────────────────────────────
    if args.vs:
        vb = Path(args.vs)
        rb = load_rows(vb)
        if int(args.max_iter) >= 0:          # **同一 iter 窗口**的对比：对照臂也按同一条截断
            rb = [r for r in rb if int(r["iter"]) <= int(args.max_iter)]
        if not rb:
            print(f"\n[vs] `{vb.name}` 没有 train.jsonl ⇒ 不算 Δ")
            return 0
        bt, bh = rb[-int(args.tail):], rb[:int(args.head)]
        shb, _, _ = shares(bt)
        print(f"\n### Σ 与对照 `{vb.name}`（{len(rb)} iter）的 Δ（本臂 − 对照，同窗口）")
        print("| 量 | 本臂(尾) | 对照(尾) | Δ | 本臂(头) | 对照(头) | Δ |")
        print("|---|---|---|---|---|---|---|")
        keys = [K_ARGMAX, K_SAMPLED, "n_upg_avail", *K_SPILL, *K_STAB, "hold_pct"]
        for k in keys:
            print(f"| {k} | {mean_of(tail_rows, k):.4f} | {mean_of(bt, k):.4f} | "
                  f"{mean_of(tail_rows, k) - mean_of(bt, k):+.4f} | "
                  f"{mean_of(head_rows, k):.4f} | {mean_of(bh, k):.4f} | "
                  f"{mean_of(head_rows, k) - mean_of(bh, k):+.4f} |")
        print(f"\n| 类份额 | 本臂 | 对照 | Δpp |")
        print("|---|---|---|---|")
        for k in sh:
            print(f"| {k} | {sh[k]:.2f} | {shb[k]:.2f} | {sh[k] - shb[k]:+.2f} |")
        print(f"| **合计** | {sum(sh.values()):.2f} | {sum(shb.values()):.2f} | — |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
