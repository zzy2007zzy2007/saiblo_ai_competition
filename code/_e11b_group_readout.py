"""**E11b（对称偏置 + CTRL 伪目标）的组间可归因读数**。

为什么需要：E11 的 Δ 是"整包干预"（目标 + 父类 + HOLD↑ / DOWN↓ / 闪电↓）的效应，
**无法归因到目标类本身**。E11b 在同一个 run 里加了 **CTRL 伪目标**（权重只有
`HOLD:+0.6 / DOWN:−0.7 / 闪电:−0.7`，**没有目标项/父类项**），于是

```
Δ(真目标) − Δ(CTRL)   ← 这才是"目标类本身"的效应
```

并且 E11b 用 `--goal-bias-seat -1`（**一局只抽一次目标，两座位共用同一个向量**），
`hp_diff = hp0 − hp1` 在对称干预下**没有因果含义** ⇒ 本脚本**不用 hp_diff**，
改用 **双方基地血之和** `hp_sum = hp0 + hp1`（越低 ⇒ 这一局打出的总伤害越多）。

口径（`Ant-Game/SDK/utils/constants.py`）：`BASE_HP = 50` ⇒ 开局 `hp0+hp1 = 100`；
`loss = 2·BASE_HP − hp_sum` = 双方基地血损失之和（天然终局 ≈ 100；截断局更小）。

用法::

    python code/_e11b_group_readout.py --dir training_history/ppo_v3_e11b_goal_both_sides
    python code/_e11b_group_readout.py --dir ... --vs training_history/ppo_v3_e8b_scratch_control \
        --out training_history/_e11b_readout.log
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

#: 开局基地血（`Ant-Game/SDK/utils/constants.py` 的 `BASE_HP`）
BASE_HP: int = 50
#: 组的**显示顺序**（none 是干净对照，CTRL 是"整包减目标"对照）
GROUP_ORDER: tuple[str, ...] = ("none", "5", "9", "8", "CTRL")


# ────────────────────────────────────────────────────────────────────────────
# 载入
# ────────────────────────────────────────────────────────────────────────────
def load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _f(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def load_games(p: Path) -> list[dict[str, Any]]:
    """逐局 CSV ⇒ 每行加 `group`（`none` / `5` / `9` / `8` / `CTRL`）与 `hp_sum`/`loss`。"""
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            g = (r.get("goal_cls") or "").strip()
            nm = (r.get("goal_name") or "").strip()
            if not g:
                grp = "none"
            elif g == "-1" or nm.upper() == "CTRL":
                grp = "CTRL"
            else:
                grp = g
            hp0, hp1 = int(r["hp0"]), int(r["hp1"])
            w = (r.get("winner") or "").strip()
            r = dict(r)
            r.update({"group": grp, "hp0i": hp0, "hp1i": hp1,
                      "hp_sum": hp0 + hp1, "loss": 2 * BASE_HP - (hp0 + hp1),
                      "winner_i": (None if w == "" else int(w)),
                      "rounds_i": int(r.get("rounds") or 0),
                      "decisions_i": int(r.get("decisions") or 0),
                      "upg_l2_i": int(r.get("upg_l2") or 0),
                      "upg_sniper_i": int(r.get("upg_sniper") or 0),
                      "hold_pct_f": _f(r.get("hold_pct"))})
            out.append(r)
    return out


# ────────────────────────────────────────────────────────────────────────────
# 小统计
# ────────────────────────────────────────────────────────────────────────────
def mse(x: Sequence[float]) -> tuple[float, float, int]:
    """(mean, se, n)；n<2 ⇒ se = nan。"""
    a = np.asarray([v for v in x if v == v], dtype=np.float64)
    if a.size == 0:
        return float("nan"), float("nan"), 0
    if a.size == 1:
        return float(a[0]), float("nan"), 1
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(a.size)), int(a.size)


def welch_se(a: Sequence[float], b: Sequence[float]) -> float:
    """两组均值差的标准误（Welch）。"""
    x = np.asarray([v for v in a if v == v], dtype=np.float64)
    y = np.asarray([v for v in b if v == v], dtype=np.float64)
    if x.size < 2 or y.size < 2:
        return float("nan")
    return float(math.sqrt(x.var(ddof=1) / x.size + y.var(ddof=1) / y.size))


def fmt(x: float, nd: int = 2, sign: bool = False) -> str:
    if x != x:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


# ────────────────────────────────────────────────────────────────────────────
# 各节
# ────────────────────────────────────────────────────────────────────────────
def sec_iter_table(out: list[str], rows: list[dict[str, Any]], groups: Sequence[str]) -> None:
    out.append("### 0. 逐 iter（规模 / 每组局数 / 第一级量）\n")
    head = ("| iter | 决策 | 局 | " + " | ".join(f"n[{g}]" for g in groups)
            + " | n_avail(L2) | upg_l2 | 2:23 | coins p50 | p90 | 建/局 | 拆/局 | 闪/局 "
              "| HOLD% | ratio_p99 | entropy | clip |")
    out.append(head)
    out.append("|" + "---|" * (len(head.split("|")) - 2))
    for r in rows:
        gc = r.get("goal_bias_group_cnt") or {}
        cells = [str(int(r.get("iter", -1))), f"{int(r.get('decisions') or 0):,}",
                 str(int(r.get("games") or 0))]
        cells += [str(int(gc.get(g, 0))) for g in groups]
        cells += [str(int(r.get("goal_bias_n_avail_l2") or 0)),
                  fmt(_f(r.get("upg_l2")), 0),
                  str(int((r.get("upg_trans_hist") or {}).get("2:23", 0))),
                  fmt(_f(r.get("coins_p50")), 1), fmt(_f(r.get("coins_p90")), 1),
                  fmt(_f(r.get("build_per_game")), 1), fmt(_f(r.get("demolish_per_game")), 1),
                  fmt(_f(r.get("lightning_per_game")), 1), fmt(_f(r.get("hold_pct")), 1),
                  fmt(_f(r.get("ratio_p99")), 4), fmt(_f(r.get("entropy")), 4),
                  fmt(_f(r.get("clip_frac")), 4)]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")


def sec_level1(out: list[str], rows: list[dict[str, Any]], vs: list[dict[str, Any]],
               vs_name: str) -> None:
    out.append("### 1. 第一级（解锁里程碑）\n")
    if not rows:
        out.append("（没有 train.jsonl）\n")
        return
    nav = [(int(r.get("iter", -1)), int(r.get("goal_bias_n_avail_l2") or 0)) for r in rows]
    pos = [i for i, (_it, v) in enumerate(nav) if v > 0]
    out.append(f"- `n_avail(L2) > 0`：**{len(pos)}/{len(nav)} iter**；"
               f"首次 = iter {nav[pos[0]][0] if pos else '—'}（{nav[pos[0]][1] if pos else 0}）；"
               f"min {min(v for _i, v in nav)} / max {max(v for _i, v in nav)} / "
               f"sum {sum(v for _i, v in nav)}")
    out.append("- 逐 iter `n_avail(L2)`：" + " ".join(f"i{it}:{v}" for it, v in nav))
    u2 = [int(r.get("upg_l2") or 0) for r in rows]
    hist: dict[str, int] = {}
    for r in rows:
        for k, v in (r.get("upg_trans_hist") or {}).items():
            hist[str(k)] = hist.get(str(k), 0) + int(v)
    out.append(f"- `upg_l2`：**{sum(u2)} 次 / {len(u2)} iter = {np.mean(u2):.2f}/iter**；"
               f"逐 iter > 0 的 iter 数 = {sum(1 for v in u2 if v > 0)}；"
               f"逐 iter：{' '.join(str(v) for v in u2)}")
    out.append("- `upg_trans_hist` 合计（TowerType 对）：" +
               " ".join(f"`{k}`={v}" for k, v in sorted(hist.items(), key=lambda kv: -kv[1])))
    snip = hist.get("2:23", 0)
    out.append(f"- **`2:23` QUICK→SNIPER = {snip} 次**（第一级判据①的『真解锁』读数，"
               f"类号 23=SNIPER；`0:5`/`0:9` 在 TowerType 里不存在）")
    tail = rows[-10:]
    for name, key in (("coins_p50", "coins_p50"), ("coins_p90", "coins_p90")):
        m, _se, _n = mse([_f(r.get(key)) for r in tail])
        out.append(f"- `{name}` 尾 {len(tail)} 均值 = **{fmt(m, 2)}**")
    churn = [(_f(r.get("build_per_game")) + _f(r.get("demolish_per_game"))) for r in tail]
    m, _se, _n = mse(churn)
    out.append(f"- churn（建+拆/局）尾 {len(tail)} 均值 = **{fmt(m, 2)}**"
               f"（建 {fmt(mse([_f(r.get('build_per_game')) for r in tail])[0], 2)} / "
               f"拆 {fmt(mse([_f(r.get('demolish_per_game')) for r in tail])[0], 2)}）")
    life = [_f(r.get("tower_life_mean")) for r in rows]
    if any(v == v for v in life):
        m, _se, _n = mse([_f(r.get("tower_life_mean")) for r in tail])
        out.append(f"- 塔存活均长（回合，`tower_life_mean`）尾 {len(tail)} = **{fmt(m, 2)}**；"
                   f"全窗口 min/max = {fmt(np.nanmin(life), 2)} / {fmt(np.nanmax(life), 2)}")
    if vs:
        v2 = [int(r.get("upg_l2") or 0) for r in vs]
        vtail = vs[-10:]
        out.append(f"- **对照臂 `{vs_name}`**：`upg_l2` = {sum(v2)} 次 "
                   f"({np.mean(v2):.2f}/iter)；`coins_p50/p90` 尾 10 = "
                   f"{fmt(mse([_f(r.get('coins_p50')) for r in vtail])[0], 2)} / "
                   f"{fmt(mse([_f(r.get('coins_p90')) for r in vtail])[0], 2)}；"
                   f"churn 尾 10 = "
                   f"{fmt(mse([_f(r.get('build_per_game')) + _f(r.get('demolish_per_game')) for r in vtail])[0], 2)}")
    out.append("")


def sec_level2(out: list[str], games: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """按组报：局数 / 终局 hp / hp_sum（损失）/ 胜率；以及 Δ(组) 与 Δ(组)−Δ(CTRL)。"""
    out.append("### 2. 第二级（可归因）：按组读数\n")
    if not games:
        out.append("（没有 goal_bias_games.csv；`--goal-bias-p 0` 时不写）\n")
        return {}
    present = [g for g in GROUP_ORDER if any(r["group"] == g for r in games)]
    present += sorted({r["group"] for r in games} - set(present))
    out.append("指标 = **`hp_sum = hp0 + hp1`**（对称偏置下 `hp_diff` 无意义，**不用它**）；"
               f"`loss = {2 * BASE_HP} − hp_sum`（越大 ⇒ 这一局打出的总伤害越多）。\n")
    out.append("| 组 | 局数 | hp0 均值 | hp1 均值 | **hp_sum 均值** | se | **loss 均值** "
               "| 中位 hp_sum | 座位0胜% | 座位1胜% | 平/截断% | 回合均值 | 决策/局 | upg_l2/局 | 2:23/局 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    stat: dict[str, dict[str, float]] = {}
    for g in present:
        rs = [r for r in games if r["group"] == g]
        hs = [r["hp_sum"] for r in rs]
        m, se, n = mse(hs)
        ls = [r["loss"] for r in rs]
        ml, _sel, _n = mse(ls)
        w0 = sum(1 for r in rs if r["winner_i"] == 0) / max(n, 1) * 100.0
        w1 = sum(1 for r in rs if r["winner_i"] == 1) / max(n, 1) * 100.0
        stat[g] = {"n": n, "hp_sum": m, "hp_sum_se": se, "loss": ml,
                   "hp0": float(np.mean([r["hp0i"] for r in rs])) if rs else float("nan"),
                   "hp1": float(np.mean([r["hp1i"] for r in rs])) if rs else float("nan"),
                   "w0": w0, "w1": w1}
        out.append(
            f"| **{g}** | {n} | {fmt(stat[g]['hp0'])} | {fmt(stat[g]['hp1'])} | "
            f"**{fmt(m)}** | {fmt(se, 2)} | **{fmt(ml)}** | "
            f"{fmt(float(np.median(hs)) if hs else float('nan'))} | "
            f"{fmt(w0, 1)} | {fmt(w1, 1)} | {fmt(100.0 - w0 - w1, 1)} | "
            f"{fmt(np.mean([r['rounds_i'] for r in rs]))} | "
            f"{fmt(np.mean([r['decisions_i'] for r in rs]))} | "
            f"{fmt(np.mean([r['upg_l2_i'] for r in rs]), 2)} | "
            f"{fmt(np.mean([r['upg_sniper_i'] for r in rs]), 2)} |")
    out.append("")
    if "none" not in stat:
        out.append("⚠️ 没有 `none` 组（p=1？）⇒ 只能用组间直接差。\n")
    out.append("**组间 Δ（ΔX = X − none；`Δ(X) − Δ(CTRL)` = X − CTRL ← 目标类本身的效应）**\n")
    out.append("| 组 | n(全) | Δhp_sum vs none（±2se） | Δloss vs none | "
               "**Δ(组)−Δ(CTRL)** 全窗口（±2se） | 显著 | "
               "尾 20 iter：组−CTRL（±2se） | n(尾20) |")
    out.append("|---|---|---|---|---|---|---|---|")
    none_hs = [r["hp_sum"] for r in games if r["group"] == "none"]
    ctrl_hs = [r["hp_sum"] for r in games if r["group"] == "CTRL"]
    # 尾 20 iter 子窗口（早期策略弱，混窗口会放大方差）+ **逐 iter 分层**（同 iter 内的差）
    _iters = sorted({int(r.get("iter") or 0) for r in games})
    _it0 = _iters[-20] if len(_iters) > 20 else _iters[0]
    late = [r for r in games if int(r.get("iter") or 0) >= _it0]
    late_ctrl = [r["hp_sum"] for r in late if r["group"] == "CTRL"]
    stratified: dict[str, list[float]] = {}
    for _it in _iters:
        _g_it = [r for r in games if int(r.get("iter") or 0) == _it]
        _c = [r["hp_sum"] for r in _g_it if r["group"] == "CTRL"]
        if not _c:
            continue
        for _g in {r["group"] for r in _g_it}:
            _v = [r["hp_sum"] for r in _g_it if r["group"] == _g]
            if _v and _g != "CTRL":
                stratified.setdefault(_g, []).append(float(np.mean(_v) - np.mean(_c)))
    for g in present:
        rs = [r for r in games if r["group"] == g]
        hs = [r["hp_sum"] for r in rs]
        if not hs:
            continue
        if none_hs:
            d = float(np.mean(hs) - np.mean(none_hs))
            se = welch_se(hs, none_hs)
            cell = f"{fmt(d, 2, True)} ± {fmt(2 * se, 2) if se == se else '—'}"
            dl = f"{fmt(-d, 2, True)}"
        else:
            d, se, cell, dl = float("nan"), float("nan"), "—", "—"
        if ctrl_hs and g != "CTRL":
            dc = float(np.mean(hs) - np.mean(ctrl_hs))
            sec = welch_se(hs, ctrl_hs)
            cellc = f"{fmt(dc, 2, True)} ± {fmt(2 * sec, 2) if sec == sec else '—'}"
            sig = ("✅" if abs(dc) > 2 * sec else "❌") if sec == sec else "—"
        else:
            dc, sec, cellc, sig = float("nan"), float("nan"), "—", "—"
        _lh = [r["hp_sum"] for r in late if r["group"] == g]
        if late_ctrl and _lh and g != "CTRL":
            _dl = float(np.mean(_lh) - np.mean(late_ctrl))
            _sl = welch_se(_lh, late_ctrl)
            celll = f"{fmt(_dl, 2, True)} ± {fmt(2 * _sl, 2) if _sl == _sl else '—'}"
            _str = stratified.get(g) or []
            if _str:
                celll += f"（**逐 iter 分层** {fmt(float(np.mean(_str)), 2, True)}，n_iter={len(_str)}）"
        else:
            celll, _lh = "—", ([r["hp_sum"] for r in late if r["group"] == g]
                               if g == "CTRL" else [])
        stat[g].update({"d_vs_none": d, "d_vs_ctrl": dc})
        out.append(f"| **{g}** | {len(hs)} | {cell} | {dl} | **{cellc}** | {sig} | "
                   f"{celll} | {len(_lh)} |")
    out.append("")
    out.append("> 读法：`hp_sum` 越低 ⇒ 这一组局打出的总伤害越多。"
               "`Δ(组) − Δ(CTRL)` < 0 表示**该目标类本身**（去掉 HOLD↑/DOWN↓/闪电↓ 这包共同干预后）"
               "让局面更快见血；它 = `hp_sum(组) − hp_sum(CTRL)`，"
               "与 `Δ(X)−Δ(none)` 的差是恒等的（Δ 都相对 none）。\n")
    return stat


def sec_level2b(out: list[str], games: list[dict[str, Any]]) -> None:
    """**稳健性 2b：局长（`rounds`）的混杂**。

    为什么必须做：`hp_sum` 在 1280 局里有 1141 局是"败方基地归零"⇒ `hp_sum` 就等于
    **胜方剩余基地血**；局长越长，双方互相磨掉的伤害越多 ⇒ `hp_sum` 天然更低。
    而各组的 `rounds` 并不一样（CTRL 明显更长）⇒ 直接把 `hp_sum` 拿去做组间差
    会把"**局长效应**"混进"**目标类效应**"。这里给两个不依赖线性的读数 + 一个线性调整：

    1. **伤害率** `dmg_rate = loss / rounds * 100`（每 100 回合打掉多少基地血）——把局长除回去；
    2. **只取"基地被打爆"局**（`min(hp0,hp1)==0`）的子样本 —— 去掉 512 回合截断局的干扰；
    3. **OLS**：`hp_sum ~ 1 + rounds + 组哑变量`，读**组系数**（控制了局长后的组间差）。
    """
    out.append("### 2b. 稳健性：局长（`rounds`）混杂\n")
    if not games:
        return
    destroyed = [r for r in games if min(r["hp0i"], r["hp1i"]) == 0]
    out.append(f"- 基地被打爆局 = **{len(destroyed)}/{len(games)}**；"
               f"截断局（双方都 >0，`rounds=512`）= {len(games) - len(destroyed)}")
    present = [g for g in GROUP_ORDER if any(r["group"] == g for r in games)]
    out.append("")
    out.append("| 组 | n | rounds 均值 | **dmg_rate**（loss/rounds×100） | "
               "打爆局 n | 打爆局 hp_sum | 打爆局 dmg_rate |")
    out.append("|---|---|---|---|---|---|---|")
    for g in present:
        rs = [r for r in games if r["group"] == g]
        dr = [r["loss"] / r["rounds_i"] * 100.0 for r in rs if r["rounds_i"] > 0]
        ds = [r for r in rs if min(r["hp0i"], r["hp1i"]) == 0]
        ddr = [r["loss"] / r["rounds_i"] * 100.0 for r in ds if r["rounds_i"] > 0]
        out.append(
            f"| **{g}** | {len(rs)} | {fmt(np.mean([r['rounds_i'] for r in rs]))} | "
            f"**{fmt(np.mean(dr), 3)}** | {len(ds)} | "
            f"{fmt(np.mean([r['hp_sum'] for r in ds]))} | {fmt(np.mean(ddr), 3)} |")
    out.append("")

    # ── OLS：hp_sum ~ 1 + rounds + 组哑变量（none 为基准）───────────────────
    gs = [g for g in present if g != "none"]
    if "none" in present and gs and len(games) > len(gs) + 3:
        y = np.asarray([r["hp_sum"] for r in games], dtype=np.float64)
        X = [np.ones(len(games)), np.asarray([r["rounds_i"] for r in games], dtype=np.float64)]
        for g in gs:
            X.append(np.asarray([1.0 if r["group"] == g else 0.0 for r in games]))
        Xm = np.column_stack(X)
        beta, *_ = np.linalg.lstsq(Xm, y, rcond=None)
        resid = y - Xm @ beta
        dof = len(y) - Xm.shape[1]
        s2 = float(resid @ resid) / max(dof, 1)
        try:
            cov = s2 * np.linalg.inv(Xm.T @ Xm)
            se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        except np.linalg.LinAlgError:
            se = np.full(Xm.shape[1], np.nan)
        out.append(f"**OLS 调整**（`hp_sum ~ 1 + rounds + 组哑变量`，基准 = `none`；"
                   f"n={len(y)}，R² = {1 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum()):.4f}）\n")
        out.append(f"- `rounds` 系数 = **{fmt(float(beta[1]), 4, True)}** hp/回合"
                   f"（±{fmt(2 * float(se[1]), 4)}）⇒ 局长每多 100 回合，`hp_sum` 低 "
                   f"{fmt(-100 * float(beta[1]), 2)}")
        out.append("")
        out.append("| 组 | 原始 Δ vs none | **调整后组系数（控 rounds）** | ±2se | 与原始同号？ |")
        out.append("|---|---|---|---|---|")
        for i, g in enumerate(gs, start=2):
            raw = float(np.mean([r["hp_sum"] for r in games if r["group"] == g])
                        - np.mean([r["hp_sum"] for r in games if r["group"] == "none"]))
            b = float(beta[i])
            out.append(f"| **{g}** | {fmt(raw, 2, True)} | **{fmt(b, 2, True)}** | "
                       f"{fmt(2 * float(se[i]), 2)} | "
                       f"{'✅' if (raw < 0) == (b < 0) else '❌ 被局长翻转'} |")
        # 目标类本身（相对 CTRL）的调整后效应：系数之差
        if "CTRL" in gs:
            j = gs.index("CTRL") + 2
            out.append("")
            out.append(f"- **调整后 `Δ(组) − Δ(CTRL)`**（= 组系数 − CTRL 系数）：" + "；".join(
                f"`{g}` = **{fmt(float(beta[i]) - float(beta[j]), 2, True)}**"
                for i, g in enumerate(gs, start=2) if g != "CTRL"))
        out.append("")


def sec_level2c(out: list[str], games: list[dict[str, Any]]) -> None:
    """**2c. 按组的行为读数** —— 只用 `goal_bias_games.csv` 里**真的有**的每局列。

    ⚠️ 口径限制（必须写明，别让读者以为漏了）：`append_goal_bias_games_csv` 的每局列只有
    `upg_l2 / upg_sniper / hold_pct` 三个机制读数 + `rounds / decisions`；
    **建塔 / 拆塔 / 闪电 / 升 L1 / coins 分位数在每局粒度上没有落盘**
    （它们只存在于 `train.jsonl` 的**整个 iter 聚合**里，跨组混在一起）
    ⇒ 这四项只能在 §0 的逐 iter 表里做**全程趋势**读，无法按组归因。
    """
    out.append("### 2c. 按组的行为读数（只用每局真有的列）\n")
    if not games:
        return
    present = [g for g in GROUP_ORDER if any(r["group"] == g for r in games)]
    out.append("| 组 | n | HOLD% | 决策/局 | 回合/局 | **upg_l2/局** | **upg_sniper/局** "
               "| upg_l2 局占比% | 有 sniper 局占比% |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for g in present:
        rs = [r for r in games if r["group"] == g]
        n = len(rs)
        out.append(
            f"| **{g}** | {n} | {fmt(np.mean([r['hold_pct_f'] for r in rs]))} | "
            f"{fmt(np.mean([r['decisions_i'] for r in rs]))} | "
            f"{fmt(np.mean([r['rounds_i'] for r in rs]))} | "
            f"**{fmt(np.mean([r['upg_l2_i'] for r in rs]), 3)}** | "
            f"**{fmt(np.mean([r['upg_sniper_i'] for r in rs]), 3)}** | "
            f"{fmt(100.0 * sum(1 for r in rs if r['upg_l2_i'] > 0) / max(n, 1), 1)} | "
            f"{fmt(100.0 * sum(1 for r in rs if r['upg_sniper_i'] > 0) / max(n, 1), 1)} |")
    out.append("")
    out.append("> `upg_sniper` = `2:23` QUICK→SNIPER（**唯一真实存在的二级升级**：SNIPER=23）。"
               "`upg_l2` 是更宽的\"二级升级\"计数。\n"
               "> 建/拆/闪电/升L1/coins_p50/p90 **没有每局记录** ⇒ 只在 §0 逐 iter 表里读，"
               "不能按组归因（这是日志口径的限制，不是分析漏项）。\n")


def sec_level3(out: list[str], rows: list[dict[str, Any]]) -> None:
    out.append("### 3. 第三级（稳定性）\n")
    if not rows:
        return
    tail = rows[-10:]
    specs = (("ratio_p99", "ratio_p99", "< 3.0", "max"), ("clip_frac", "clip_frac", "< 0.2", "max"),
             ("entropy", "entropy", "> 0.3", "min"), ("approx_kl", "approx_kl", "< 0.02", "max"),
             ("ratio_dev_max_epoch0", "ratio_dev_max_epoch0", "< 1e-5", "max"))
    out.append("| 量 | 尾 10 均值 | 全窗口 min | 全窗口 max | 阈值 |")
    out.append("|---|---|---|---|---|")

    def _g(x: float, sci: bool) -> str:
        return "—" if x != x else (f"{x:.3e}" if sci else f"{x:.4f}")

    for nm, key, thr, _how in specs:
        sci = "dev" in key
        vals = [_f(r.get(key)) for r in rows]
        m, _se, _n = mse([_f(r.get(key)) for r in tail])
        out.append(f"| `{nm}` | {_g(m, sci)} | {_g(float(np.nanmin(vals)), sci)} | "
                   f"{_g(float(np.nanmax(vals)), sci)} | {thr} |")
    gp = [r.get("gates_pass") for r in rows if "gates_pass" in r]
    n_full = sum(1 for v in gp if v == max(gp)) if gp else 0
    out.append(f"\n- `gates_pass` **是『通过条数』（int，满值 {max(gp) if gp else '—'}），不是布尔** ⇒ "
               f"满值 iter = **{n_full}/{len(gp)}**；取值分布 = "
               + " ".join(f"{v}×{gp.count(v)}" for v in sorted(set(gp), reverse=True)))
    for nm, key, thr, how in specs:
        bad = [(int(r.get("iter", -1)), _f(r.get(key))) for r in rows
               if _f(r.get(key)) == _f(r.get(key))
               and ((how == "max" and _f(r.get(key)) >= float(thr.split()[-1]))
                    or (how == "min" and _f(r.get(key)) <= float(thr.split()[-1])))]
        out.append(f"  - `{nm}` 越界 iter = {len(bad)}"
                   + (f"：{', '.join(f'i{i}={v:.4g}' for i, v in bad)}" if bad else "（无）"))
    out.append("")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E11b 组间可归因读数")
    ap.add_argument("--dir", required=True, help="E11b 的 out-dir（含 train.jsonl / goal_bias_games.csv）")
    ap.add_argument("--vs", default="", help="对照臂 out-dir（可选，只用于第一级对比）")
    ap.add_argument("--out", default="", help="把 markdown 也写进这个文件")
    args = ap.parse_args(argv)

    d = Path(args.dir)
    rows = load_jsonl(d / "train.jsonl")
    games = load_games(d / "goal_bias_games.csv")
    vs = load_jsonl(Path(args.vs) / "train.jsonl") if str(args.vs) else []
    out: list[str] = []
    out.append(f"# E11b 组间读数：`{d}`\n")
    out.append(f"- train.jsonl：{len(rows)} iter；goal_bias_games.csv：{len(games)} 局")
    if rows:
        gc_tot: dict[str, int] = {}
        for r in rows:
            for k, v in (r.get("goal_bias_group_cnt") or {}).items():
                gc_tot[str(k)] = gc_tot.get(str(k), 0) + int(v)
        out.append(f"- **每组局数（全 run）**：" + " ".join(f"{k}={v}" for k, v in gc_tot.items())
                   + f"（合计 {sum(gc_tot.values())}）")
        pe = [_f(r.get("goal_bias_p_eff")) for r in rows]
        out.append(f"- `p_eff`：{fmt(min(pe), 4)}–{fmt(max(pe), 4)}；"
                   f"目标局占比 = "
                   f"{fmt(100.0 * sum(int(r.get('goal_bias_n_biased') or 0) for r in rows) / max(sum(int(r.get('goal_bias_n_games') or 0) for r in rows), 1), 2)}%")
        # `seat` 只在 summary.json 里（train.jsonl 的每 iter 行不含它）
        _sum = d / "summary.json"
        _seat = None
        if _sum.exists():
            try:
                _seat = json.loads(_sum.read_text(encoding="utf-8")).get("goal_bias_seat")
            except (OSError, ValueError):
                _seat = None
        out.append(f"- seat_mode = {_seat if _seat is not None else '?'}"
                   f"（-1 ⇒ 两座位同一目标 ⇒ **不用 hp_diff**；0/1 ⇒ 同一局天然 A/B）")
    out.append("")
    groups = ["none", "5", "9", "8", "CTRL"]
    sec_iter_table(out, rows, groups)
    sec_level1(out, rows, vs, str(args.vs))
    stat = sec_level2(out, games)
    sec_level2b(out, games)
    sec_level2c(out, games)
    sec_level3(out, rows)

    txt = "\n".join(out) + "\n"
    print(txt)
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
        print(f"[readout] → {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
