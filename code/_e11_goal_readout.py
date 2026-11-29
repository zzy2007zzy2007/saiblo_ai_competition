"""**E11 / A1（目标条件探索）的两级判据读数** —— 只读 out-dir 里的三个产物，不跑对局、不载 ckpt。

产物（A1 的 `--goal-bias-p > 0` 才有）：
  train.jsonl                 逐 iter 汇总（`upg_trans_hist` / `upg_l2` / `coins_p50,p90` / 建拆次数 / 闸门）
  goal_bias_classes.csv       逐类 `n_avail/n_chosen`（**判据① 的分母**：`n_avail(L2) > 0` 第一次出现在哪）
  goal_bias_games.csv         逐局：本局目标类 + 实际加上的 5 个关键 logits + 终局 HP（**因果 Δ**）

用法：
  python code/_e11_goal_readout.py --dir training_history/ppo_v3_e11_goal_bias_p25 \
      [--vs training_history/ppo_v3_e8b_scratch_control] [--tail 10]

判据（`docs/plan_goal_conditioned_exploration_20261123.md` §2.3）：
  **第一级（解锁里程碑）**
    ① `n_avail(L2) > 0`（第一次出现）+ `upg_l2 > 0`
    ② `upg_trans_hist` 出现 `0:5` / `0:9`（开始建 QUICK/MORTAR 塔）⇒ 才会出现 `5:8`/`5:6`/`9:10`
    ③ `coins_p50/p90` 是否上升、churn（建/拆次数）是否下降、塔存活时间是否变长
  **第二级（只在第一级成立后才看）**
    ④ L2 的采纳率 + 每类因果 Δ（`seat=0` ⇒ `hp_diff = 偏置座位 − 对手`）
    ⑤ 稳定性（ratio_p99 / entropy / clip_frac）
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

from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT                     # noqa: E402

L2 = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
L1 = (1, 5, 9)
#: 里程碑里点名要看的三个类（第一轮 pool = 5/9/8）
WATCH = (5, 9, 8)

#: ⚠️ **`upg_trans_hist` 的键是 `TowerType` 数值对，不是类号**（`Ant-Game/SDK/utils/constants.py`）：
#: BASIC=0 HEAVY=1 QUICK=2 MORTAR=3 PRODUCER=4 HEAVY_PLUS=11 ICE=12 BEWITCH=13 QUICK_PLUS=21
#: DOUBLE=22 SNIPER=23 MORTAR_PLUS=31 PULSE=32 MISSILE=33 PRODUCER_FAST=41 SIEGE=42 MEDIC=43
#: ⇒ 用户口径里的「`0:5`（BASIC→QUICK）/`0:9`（BASIC→MORTAR）」是**类号**写法，
#:   日志里的等价 token 是 **`0:2`（BASIC→QUICK）/ `0:3`（BASIC→MORTAR）**；
#:   TowerType 里**根本没有 5 和 9** ⇒ 字面 `0:5`/`0:9` 永远不可能出现（见报告 §判据②）。
CLASS2TT = {0: 0, 1: 1, 2: 11, 3: 12, 4: 13, 5: 2, 6: 21, 7: 22, 8: 23, 9: 3,
            10: 31, 11: 32, 12: 33, 14: 42, 15: 43}
TT2CLASS = {v: k for k, v in CLASS2TT.items()}
#: 里程碑②在**两种写法**下的 token
UPG_TOKENS = (("0:5 = BASIC→类5 QUICK（用户写法）", "0:5"),
              ("0:2 = BASIC→QUICK（TowerType 真 token）", "0:2"),
              ("0:9 = BASIC→类9 MORTAR（用户写法）", "0:9"),
              ("0:3 = BASIC→MORTAR（TowerType 真 token）", "0:3"),
              ("0:1 = BASIC→HEAVY", "0:1"),
              ("0:4 = BASIC→PRODUCER（类13 那一路）", "0:4"),
              ("2:23 = QUICK→SNIPER（L2 第二步）", "2:23"),
              ("2:21 = QUICK→QUICK_PLUS", "2:21"),
              ("3:31 = MORTAR→MORTAR_PLUS", "3:31"))


def load_jsonl(d: Path) -> list[dict]:
    p = Path(d) / "train.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_csv(d: Path, name: str) -> list[dict]:
    p = Path(d) / name
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fnum(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def col(rows: list[dict], k: str) -> np.ndarray:
    return np.asarray([fnum(r.get(k)) for r in rows], dtype=np.float64)


def mean(rows: list[dict], k: str) -> float:
    v = col(rows, k)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def per_iter_l2_avail(cls_rows: list[dict]) -> dict[int, dict[int, int]]:
    """`{iter: {cls: n_avail}}`（只留 L2 十一类）。"""
    out: dict[int, dict[int, int]] = {}
    for r in cls_rows:
        try:
            it, c = int(r["iter"]), int(r["cls"])
            nv = int(float(r["n_avail"]))
        except (KeyError, TypeError, ValueError):
            continue
        if c not in L2:
            continue
        out.setdefault(it, {}).setdefault(c, 0)
        out[it][c] += nv
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="A1 臂的 out-dir")
    ap.add_argument("--vs", default="", help="对照臂 out-dir（E8b；给同窗口 Δ）")
    ap.add_argument("--tail", type=int, default=10, help="尾窗口大小的均值（默认 10）")
    ap.add_argument("--head", type=int, default=5, help="头窗口大小（默认 5）")
    ap.add_argument("--max-iter", type=int, default=-1, help="只用到 iter ≤ 该值")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                                  # noqa: BLE001
        pass

    d = Path(args.dir)
    rows = load_jsonl(d)
    if int(args.max_iter) >= 0:
        rows = [r for r in rows if int(r["iter"]) <= int(args.max_iter)]
    if not rows:
        print(f"[e11] {d} 没有 train.jsonl ⇒ 还没跑到")
        return 1
    it0, it1 = int(rows[0]["iter"]), int(rows[-1]["iter"])
    head, tail = rows[:int(args.head)], rows[-int(args.tail):]
    print(f"\n## `{d.name}` —— {len(rows)} 条 train.jsonl（iter {it0}..{it1}）")

    cls_rows = load_csv(d, "goal_bias_classes.csv")
    game_rows = load_csv(d, "goal_bias_games.csv")

    # ── 覆盖率（p_eff / 目标局占比 / 目标分布）────────────────────────────────
    if any("goal_bias_p_eff" in r for r in rows):
        cnt = np.zeros(24, dtype=np.float64)
        for r in rows:
            g = r.get("goal_bias_goal_cnt") or []
            for i, v in enumerate(g[:24]):
                cnt[i] += float(v)
        tot = cnt.sum()
        print(f"\n### 覆盖率（全 {len(rows)} iter）")
        print(f"- p_eff（尾 {args.tail} 均值）= {mean(tail, 'goal_bias_p_eff'):.4f}；"
              f"目标局占比 = {mean(tail, 'goal_bias_bias_pct'):.2f}%")
        print("- 各目标被抽中次数：" + "、".join(
            f"{c}:{CLASS_SHORT[c]} {int(cnt[c])} 局（{100.0 * cnt[c] / max(tot, 1):.1f}%）"
            for c in np.nonzero(cnt)[0]))
        seat_show = (game_rows[-1].get("seat_mode") if game_rows
                     else rows[-1].get("goal_bias_seat", "?"))
        print(f"- seat_mode = {seat_show}"
              "（0/1 ⇒ 同一局内天然 A/B；-1 ⇒ 两座位同目标）")

    # ── ① n_avail(L2) 第一次出现 ────────────────────────────────────────────
    print("\n### ① 第一级：`n_avail(L2) > 0` 第一次出现（分母 = 该 iter 里 L2 类在此决策点可用）")
    pi = per_iter_l2_avail(cls_rows)
    first_any = None
    first_by_cls: dict[int, int] = {}
    for it in sorted(pi):
        s = sum(pi[it].values())
        if s > 0 and first_any is None:
            first_any = it
        for c, nv in pi[it].items():
            if nv > 0 and c not in first_by_cls:
                first_by_cls[c] = it
    if not cls_rows:
        print("  ⚠️ 没有 `goal_bias_classes.csv` ⇒ 只能用 train.jsonl 的 `goal_bias_n_avail_l2`")
        nz = [r for r in rows if float(r.get("goal_bias_n_avail_l2") or 0) > 0]
        print(f"  `goal_bias_n_avail_l2 > 0` 的 iter：{[int(r['iter']) for r in nz] or '无'}")
    else:
        print(f"  **第一次出现：iter {first_any if first_any is not None else '无'}**"
              f"（11 个 L2 类合计 n_avail）")
        print("  逐类首次可用 iter：" + "、".join(
            f"{c}:{CLASS_SHORT[c]}={first_by_cls.get(c, '—')}" for c in L2))
        tot = {it: sum(pi[it].values()) for it in sorted(pi)}
        picks = {it: tot[it] for it in tot if tot[it] > 0}
        if picks:
            print("  `n_avail(L2)` 合计 > 0 的 iter：" + " ".join(
                f"i{it}:{picks[it]}" for it in sorted(picks)))
        else:
            print("  ⇒ **全部 iter 的 `n_avail(L2)` 都是 0**（L2 在状态分布里从未可做）")
        # 逐类采纳率（可用时被选的比例）
        print("\n  逐类采纳率（全 iter 合并：`n_chosen / n_avail`）：")
        agg: dict[int, list[float]] = {}
        for r in cls_rows:
            try:
                c = int(r["cls"])
            except (KeyError, TypeError, ValueError):
                continue
            a = agg.setdefault(c, [0.0, 0.0])
            a[0] += fnum(r.get("n_chosen"))
            a[1] += fnum(r.get("n_avail"))
        print("  | cls | 名称 | n_avail | n_chosen | 采纳% |")
        print("  |---|---|---|---|---|")
        for c in list(WATCH) + [x for x in L2 if x not in WATCH]:
            a = agg.get(c)
            if not a:
                continue
            pct = (100.0 * a[0] / a[1]) if a[1] else float("nan")
            print(f"  | {c} | {CLASS_SHORT[c]} | {a[1]:.0f} | {a[0]:.0f} | {pct:.4f} |")

    # ── ② upg_trans_hist 的里程碑 ───────────────────────────────────────────
    print("\n### ② 第一级：`upg_trans_hist` 的里程碑（⚠️ 键是 **TowerType** 对，不是类号）")
    toks = [t for _lab, t in UPG_TOKENS]
    print("| iter | " + " | ".join(toks) + " | upg_l1 | upg_l2 |")
    print("|---" * (len(toks) + 3) + "|")
    for r in rows:
        h = r.get("upg_trans_hist") or {}
        print(f"| {int(r['iter'])} | " + " | ".join(str(int(h.get(k, 0))) for k in toks)
              + f" | {int(r.get('upg_l1') or 0)} | {int(r.get('upg_l2') or 0)} |")
    tot_hist: dict[str, int] = {}
    for r in rows:
        for k, v in (r.get("upg_trans_hist") or {}).items():
            tot_hist[str(k)] = tot_hist.get(str(k), 0) + int(v)
    print("- 全窗口合计：" + "、".join(
        f"`{k}`({CLASS_SHORT[TT2CLASS[int(k.split(':')[1])]] if int(k.split(':')[1]) in TT2CLASS else '?'})"
        f"={v}" for k, v in sorted(tot_hist.items())))
    n_games = float(len(rows) * max(mean(rows, "games"), 1.0))
    print(f"- 折算到**每局**（共 {n_games:.0f} 局）："
          + "、".join(f"`{t}`={tot_hist.get(t, 0) / max(n_games, 1):.3f}" for t in toks))
    print(f"- **里程碑 ② 判读**：用户写的 `0:5`/`0:9` 在 TowerType 里**不存在**"
          f"（0:5={tot_hist.get('0:5', 0)}、0:9={tot_hist.get('0:9', 0)} 次）；"
          f"类号等价 token `0:2`(QUICK)={tot_hist.get('0:2', 0)} 次 / "
          f"`0:3`(MORTAR)={tot_hist.get('0:3', 0)} 次")

    # ── ③ 金币 / churn ──────────────────────────────────────────────────────
    print("\n### ③ 第一级：金币与 churn（逐 iter 均值；尾窗口 = 最后 "
          f"{args.tail} iter）")
    print("| 窗口 | coins_p50 | coins_p90 | 建/局 | 拆/局 | 建+拆/局 | 闪/局 |")
    print("|---|---|---|---|---|---|---|")
    for nm, rr in (("头 %d" % args.head, head), ("尾 %d" % args.tail, tail),
                   ("全 %d" % len(rows), rows)):
        b = mean(rr, "build_per_game")
        dg = mean(rr, "demolish_per_game")
        print(f"| {nm} | {mean(rr, 'coins_p50'):.2f} | {mean(rr, 'coins_p90'):.2f} | "
              f"{b:.2f} | {dg:.2f} | {b + dg:.2f} | {mean(rr, 'lightning_per_game'):.2f} |")
    # 逐 5 iter 一格的趋势（看 churn 是不是单调降）
    print("\n逐 5-iter 分桶（均值）：")
    print("| iter 段 | coins_p50 | coins_p90 | 建/局 | 拆/局 | 建+拆 | 闪/局 | HOLD% |")
    print("|---|---|---|---|---|---|---|---|")
    for s in range(0, len(rows), 5):
        rr = rows[s:s + 5]
        b, dg = mean(rr, "build_per_game"), mean(rr, "demolish_per_game")
        print(f"| {int(rr[0]['iter'])}–{int(rr[-1]['iter'])} | {mean(rr, 'coins_p50'):.1f} | "
              f"{mean(rr, 'coins_p90'):.1f} | {b:.1f} | {dg:.1f} | {b + dg:.1f} | "
              f"{mean(rr, 'lightning_per_game'):.2f} | {mean(rr, 'hold_pct'):.1f} |")
    if any("tower_life_mean" in r for r in rows):
        print(f"- 塔存活时间（`tower_life_mean`，回合）：头 {mean(head, 'tower_life_mean'):.2f} → "
              f"尾 {mean(tail, 'tower_life_mean'):.2f}")

    # ── 与对照臂（E8b）的 Δ ─────────────────────────────────────────────────
    if args.vs:
        vb = Path(args.vs)
        rb = load_jsonl(vb)
        if int(args.max_iter) >= 0:
            rb = [r for r in rb if int(r["iter"]) <= int(args.max_iter)]
        if rb:
            bt, bh = rb[-int(args.tail):], rb[:int(args.head)]
            print(f"\n### Σ 与对照 `{vb.name}` 的 Δ（本臂 − 对照，同窗口；尾 {args.tail} / 头 {args.head}）")
            print("| 量 | 本臂(尾) | 对照(尾) | Δ | 本臂(头) | 对照(头) | Δ |")
            print("|---|---|---|---|---|---|---|")
            for k in ("coins_p50", "coins_p90", "build_per_game", "demolish_per_game",
                      "lightning_per_game", "hold_pct", "upg_l1", "upg_l2",
                      "upg_argmax_pct", "upg_sampled_pct", "n_upg_avail",
                      "ratio_p99", "entropy", "clip_frac", "approx_kl"):
                print(f"| {k} | {mean(tail, k):.4f} | {mean(bt, k):.4f} | "
                      f"{mean(tail, k) - mean(bt, k):+.4f} | {mean(head, k):.4f} | "
                      f"{mean(bh, k):.4f} | {mean(head, k) - mean(bh, k):+.4f} |")

    # ── ④ 第二级：每类因果 Δ（seat=0 ⇒ hp_diff = 偏置座位 − 对手）──────────────
    if game_rows:
        print("\n### ④ 第二级：每类因果 Δ（`goal_bias_games.csv`；`hp_diff = hp0 − hp1`）")
        seat_mode = game_rows[-1].get("seat_mode", "?")
        biased = [r for r in game_rows if int(fnum(r.get("biased"))) == 1]
        clean = [r for r in game_rows if int(fnum(r.get("biased"))) == 0]
        hb = col(clean, "hp_diff")
        hb = hb[np.isfinite(hb)]
        base = float(hb.mean()) if hb.size else float("nan")
        base_se = (float(hb.std(ddof=1) / np.sqrt(hb.size)) if hb.size > 1 else float("nan"))
        print(f"- seat_mode = {seat_mode}"
              f"{'（0/1 ⇒ 该列的差就是**偏置的因果效应**）' if str(seat_mode) in ('0', '1') else '（-1 ⇒ 对称干预）'}")
        print(f"- 无偏局基线：n={hb.size}、mean HP差 = {base:+.3f}（se {base_se:.3f}）")
        print(f"- 被偏置局：n={len(biased)}、mean = "
              f"{(float(col(biased, 'hp_diff').mean()) if biased else float('nan')):+.3f}")
        by: dict[int, list[float]] = {}
        for r in biased:
            by.setdefault(int(fnum(r.get("goal_cls"))), []).append(fnum(r.get("hp_diff")))
        print("\n| 目标类 | n(被偏置局) | mean HP差 | se | **Δ vs 无偏(±2se)** | 判读 |")
        print("|---|---|---|---|---|---|")
        for c in sorted(by):
            v = np.asarray(by[c], dtype=np.float64)
            v = v[np.isfinite(v)]
            if not v.size:
                continue
            m = float(v.mean())
            se = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")
            d = m - base
            sd = (se ** 2 + base_se ** 2) ** 0.5 if np.isfinite(se) else float("nan")
            verdict = ("样本不足（n<30）" if v.size < 30 else
                       ("**正**" if d > 2 * sd else ("**负**" if d < -2 * sd else "不显著")))
            print(f"| {c} | {v.size} | {m:+.3f} | {se:.3f} | {d:+.3f} ± {2 * sd:.3f} | {verdict} |")

    # ── ⑤ 第二级：稳定性 ────────────────────────────────────────────────────
    print(f"\n### ⑤ 第二级：稳定性（尾 {args.tail} 均值 / 全窗口 max；阈值 见 `_explore_arm_readout.py`）")
    print("| 量 | 均值(尾) | max(全部) | 阈值 |")
    print("|---|---|---|---|")
    thr = {"ratio_p99": "< 3.0", "clip_frac": "< 0.2", "entropy": "> 0.3", "approx_kl": "< 0.02"}
    for k in ("ratio_p99", "clip_frac", "entropy", "approx_kl"):
        v = col(rows, k)
        v = v[np.isfinite(v)]
        print(f"| {k} | {mean(tail, k):.4f} | {(float(v.max()) if v.size else float('nan')):.4f} "
              f"| {thr[k]} |")
    print(f"- `ratio_dev_max_epoch0`（全 iter）max = "
          f"{(float(np.nanmax(col(rows, 'ratio_dev_max_epoch0'))) if rows else float('nan')):.2e}"
          "（on-policy 一致的闸门，阈值 <1e-5）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
