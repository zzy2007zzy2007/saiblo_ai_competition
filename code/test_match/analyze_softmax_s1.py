# -*- coding: utf-8 -*-
"""§2/§0 辅助统计：s1 vs s2 两套软最大值标签的**观测**形状 + **决策内分解** + 闪电动作价值。

⚠️ 本脚本里的"分箱 / RDD"都是**观测**口径（`coins` 内生），只能当形状参考与交叉验证；
主证据在 `surrogate_softmax_s1_coin_sweep.py`（定局面反事实 sweep）。上轮的教训：
观测分箱比能把现役 `V(s)` 自己测出 2.60 的假折点（真值 1.03）。

内容：
  §2a 观测分箱曲线（s1/s2 × τ）+ 90 处的分箱折点比（**只作对照**）
  §2b 观测 RDD（90 处，控 V/hp差/回合/n_cand，按局聚类）分层 by cd
  §2c 可放闪电局面里"有闪电候选 / 没闪电候选 / cd>0"的标签均值（闪电选项的量级锚点）
  §3  决策内分解 d_class(τ) = softmax(含该类) − softmax(删掉该类) —— 无混杂
  §4  闪电的动作价值：s1−V、s1−s1(HOLD)、s1−s1(最好建塔)、s1−s1(最好非闪电)，与 s2 对照

用法：python -u code/test_match/analyze_softmax_s1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "rollout_softmax_s1_20261105"
TAUS = (0.05, 0.1, 0.2, 0.5, 1.0)
DT = (0.05, 0.1, 0.5)
LIGHT = 21


def desc(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(n=0)
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)),
                sd=float(x.std(ddof=1)) if x.size > 1 else 0.0,
                q10=float(np.quantile(x, 0.10)), q90=float(np.quantile(x, 0.90)),
                pos=float((x > 0).mean()), neg=float((x < 0).mean()))


def fmt(d):
    if d.get("n", 0) == 0:
        return "n=0"
    return (f"n={d['n']:5d} mean={d['mean']:+.4f} med={d['median']:+.4f} sd={d['sd']:.4f} "
            f">0={100*d['pos']:.1f}%")


def sign_test(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x) & (x != 0)]
    n = x.size
    if n == 0:
        return 1.0, 0
    k = int((x > 0).sum())
    k = max(k, n - k)
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, 0.5).pvalue), n
    except Exception:
        from math import erfc, sqrt
        z = (k - 0.5 * n) / (0.5 * sqrt(n))
        return float(erfc(abs(z) / sqrt(2))), n


def cluster_ols(y, X, groups):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    meat = np.zeros((k, k))
    for g in np.unique(groups):
        m = groups == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    dof = (G / (G - 1.0)) * ((n - 1.0) / max(n - k, 1))
    V = dof * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 1e-30))
    return beta, se, beta / se


def main() -> int:
    d = np.load(OUT / "decisions.npz")
    dec = {k: d[k] for k in d.files}
    n = len(dec["seed"])
    coins = dec["coins"].astype(float)
    cd = dec["cd"].astype(int)
    V = dec["V"].astype(float)
    castable = dec["castable"].astype(bool)
    has_light = dec["has_light"].astype(bool)
    hp_diff = (dec["hp_us"] - dec["hp_opp"]).astype(float)
    print(f"decisions={n} games={len(np.unique(dec['seed']))} castable={int(castable.sum())} "
          f"has_light={int(has_light.sum())} cd==0={int((cd==0).sum())}")

    # ═══ §2a 观测分箱（只作对照）════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("§2a 观测分箱均值（**混杂**，只作形状参考）+ 分箱折点比 slope(75-90)/slope(90-105)")
    print("=" * 110)
    keys = [f"s1sm_{t}" for t in TAUS] + [f"s2sm_{t}" for t in TAUS] + ["s1_mean", "s2_mean", "V"]
    print(f"{'coins':>9} {'n':>6} " + " ".join(f"{k:>9}" for k in keys) +
          f" {'cast%':>6} {'light%':>7}")
    curve = {k: [] for k in keys + ["castable", "has_light", "n"]}
    for lo in range(0, 151, 15):
        m = (coins >= lo) & (coins < lo + 15)
        if m.sum() < 20:
            continue
        row = [f"{lo:>3}-{lo+15:<3} {int(m.sum()):>6d}"]
        for k in keys:
            curve[k].append((lo, float(dec[k][m].mean())))
            row.append(f"{dec[k][m].mean():>+9.4f}")
        curve["castable"].append((lo, float(castable[m].mean())))
        curve["has_light"].append((lo, float(has_light[m].mean())))
        curve["n"].append((lo, int(m.sum())))
        row.append(f"{100*castable[m].mean():>6.1f}")
        row.append(f"{100*has_light[m].mean():>7.1f}")
        print("  ".join(row))
    print("\n  [分箱折点比（**别拿它下结论**；上轮 V(s) 在这里也能测出 2.60）]")
    for k in keys:
        lo = np.array([p[0] for p in curve[k]])
        ys = np.array([p[1] for p in curve[k]])
        dd = np.diff(ys) / 15.0
        i90 = int(np.argmin(np.abs(lo + 7.5 - 90)))
        if 0 < i90 < len(dd) and abs(dd[i90]) > 1e-12:
            print(f"    {k:<10} left {dd[i90-1]:+.5f}  right {dd[i90]:+.5f}  "
                  f"ratio {dd[i90-1]/dd[i90]:.2f}")

    # ═══ §2b 观测 RDD（交叉验证仪器）═══════════════════════════════════════
    print("\n" + "=" * 110)
    print("§2b 观测 RDD（90±10，控 V/hp差/回合/n_cand，按局聚类）：y = 标签 与 y = 标签 − V(s)")
    print("     上轮 s2 的同口径读数：全部 +0.0197(t=3.1)、cd==0 +0.0136、cd>0 +0.0284（τ=0.05）")
    print("=" * 110)
    for k in ("s1sm_0.05", "s1sm_0.1", "s1sm_1.0", "s2sm_0.05", "s2sm_0.1", "s2sm_1.0"):
        y0 = dec[k].astype(float)
        for nm, extra in (("标签", 0), ("标签−V", 1)):
            y = y0 - V if extra else y0
            for label, m in (("全部", (coins >= 80) & (coins <= 100)),
                             ("cd==0", (coins >= 80) & (coins <= 100) & (cd == 0)),
                             ("cd>0", (coins >= 80) & (coins <= 100) & (cd > 0))):
                if m.sum() < 200:
                    continue
                x = coins[m] - 90.0
                above = (coins[m] >= 90).astype(float)
                X = np.column_stack([np.ones(int(m.sum())), x, x * above, above,
                                     V[m], hp_diff[m], dec["round"][m] / 100.0,
                                     dec["n_cand"][m] / 10.0])
                beta, se, t = cluster_ols(y[m], X, dec["seed"][m])
                print(f"  {k:<10} {nm:<6} {label:<6} n={int(m.sum()):5d} "
                      f"jump={beta[3]:+.4f} (se {se[3]:.4f}, t {t[3]:+.1f}) "
                      f"=> {beta[3]*20:+.2f} HP")

    # ═══ §2c 闪电选项的量级锚点（横截面）═══════════════════════════════════
    print("\n" + "=" * 110)
    print("§2c 金币≥90 的局面里，标签均值按'菜单里有没有闪电'分组（横截面锚点，有位置选择混杂）")
    print("=" * 110)
    m90 = coins >= 90
    groups = (("可放且有闪电", m90 & (cd == 0) & has_light),
              ("可放但菜单无闪电", m90 & (cd == 0) & ~has_light),
              ("cd>0（买得起但冷却）", m90 & (cd > 0)))
    for k in ("s1sm_0.05", "s1sm_0.1", "s2sm_0.05", "s2sm_0.1", "s1_mean", "s2_mean", "V"):
        bits = []
        for nm, m in groups:
            bits.append(f"{nm} n={int(m.sum()):5d} {dec[k][m].mean():+.4f}")
        print(f"  {k:<10} " + " | ".join(bits))

    # ═══ §2d 可放局面内：菜单里"有闪电 vs 没闪电"的标签差（控 n_cand/V/coins）═══
    print("\n" + "=" * 110)
    print("§2d 可放闪电局面内（coins≥90 & cd==0，n=3811）：标签 ~ 1[菜单里有闪电] + 控制"
          "（coins/V/hp差/回合/n_cand，按局聚类）")
    print("     ⇒ 这是'闪电进菜单'在标签上的直接读数（仍有候选生成的混杂，但同一批可放局面）")
    print("=" * 110)
    m = castable
    for k in ("s1sm_0.05", "s1sm_0.1", "s2sm_0.05", "s2sm_0.1"):
        y = dec[k].astype(float)
        for nm, yy in (("标签", y), ("标签−V", y - V)):
            X = np.column_stack([np.ones(int(m.sum())), has_light[m].astype(float),
                                 coins[m] / 100.0, V[m], hp_diff[m],
                                 dec["round"][m] / 100.0, dec["n_cand"][m] / 10.0])
            beta, se, t = cluster_ols(yy[m], X, dec["seed"][m])
            print(f"  {k:<10} {nm:<6} β(有闪电)={beta[1]:+.4f} (se {se[1]:.4f}, t {t[1]:+.1f})"
                  f"  => {beta[1]*20:+.2f} HP")

    # ═══ §3 决策内分解 ═════════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("§3 决策内分解 d_class(τ) = softmax(全菜单) − softmax(删掉该类后重归一化)  [×20 = HP]")
    print("   分母：可放闪电且有闪电候选的 {} 个决策（P(闪电进菜单) = {:.3f}）".format(
        int((castable & has_light).sum()),
        float((castable & has_light).sum()) / max(int(castable.sum()), 1)))
    print("=" * 110)
    sel = castable & has_light
    p_light = float(sel.sum()) / max(int(castable.sum()), 1)
    for tag in ("s1", "s2"):
        print(f"\n  [{tag}]")
        for cls in ("light", "build", "upg", "down", "hold"):
            for t in DT:
                x = dec[f"{tag}_d{cls}_{t}"][sel]
                dd = desc(x)
                p, nn = sign_test(x)
                print(f"    Δ{cls:<6} τ={t:<5} {fmt(dd)}  sign p={p:.2g}"
                      + (f"   ⇒ {dd['mean']*20:+.2f} HP" if dd.get("n") else ""))
        print(f"    ⇒ P(闪电进菜单)×Δlight:  " + "   ".join(
            f"τ={t}: {p_light*desc(dec[f'{tag}_dlight_{t}'][sel])['mean']:+.4f} "
            f"({p_light*desc(dec[f'{tag}_dlight_{t}'][sel])['mean']*20:+.2f} HP)" for t in DT))

    # 归因：各类 Δ 的"每 HP"排序，看闪电是不是最大的一类
    print("\n  [类归因：可放局面里 |Δ| 的排序（τ=0.05），闪电 vs 建塔]")
    for tag in ("s1", "s2"):
        vals = {cls: float(np.nanmean(dec[f"{tag}_d{cls}_0.05"][sel]))
                for cls in ("light", "build", "upg", "down", "hold")}
        print(f"    {tag}: " + "  ".join(f"{c}={v*20:+.2f}HP" for c, v in
                                         sorted(vals.items(), key=lambda kv: -abs(kv[1]))))

    # ═══ §4 闪电的动作价值 ════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("§4 闪电的动作价值（同一决策内的配对量）")
    print("=" * 110)
    lights = json.loads((OUT / "light_rows.json").read_text(encoding="utf-8"))
    L = [r for r in lights if r["has_light"]]
    print(f"  castable={len(lights)}, 其中有闪电候选={len(L)}")
    pairs = {k: [] for k in ("s1_l_minus_v", "s2_l_minus_v", "s1_l_minus_hold",
                             "s1_l_minus_bestbuild", "s1_l_minus_bestnonlight",
                             "s2_l_minus_hold", "s2_l_minus_bestbuild",
                             "s2_l_minus_bestnonlight", "s1_l_minus_s2_l")}
    rank1_s1 = rank1_s2 = 0
    n_both = 0
    light_in_top3 = 0
    for r in L:
        s1 = np.asarray(r["s1"], float)
        s2 = np.asarray(r["s2"], float)
        kinds = r["kinds"]
        is_l = np.array([LIGHT in k for k in kinds])
        is_h = np.array([len(k) == 0 for k in kinds])
        is_b = np.array([11 in k for k in kinds])
        if not is_l.any() or is_l.all():
            continue
        bl1, bl2 = s1[is_l].max(), s2[is_l].max()
        pairs["s1_l_minus_v"].append(bl1 - r["V"])
        pairs["s2_l_minus_v"].append(bl2 - r["V"])
        pairs["s1_l_minus_s2_l"].append(bl1 - bl2)
        if is_h.any():
            pairs["s1_l_minus_hold"].append(bl1 - s1[is_h].max())
            pairs["s2_l_minus_hold"].append(bl2 - s2[is_h].max())
        if (~is_l).any():
            pairs["s1_l_minus_bestnonlight"].append(bl1 - s1[~is_l].max())
            pairs["s2_l_minus_bestnonlight"].append(bl2 - s2[~is_l].max())
        if is_b.any():
            pairs["s1_l_minus_bestbuild"].append(bl1 - s1[is_b].max())
            pairs["s2_l_minus_bestbuild"].append(bl2 - s2[is_b].max())
        n_both += 1
        rank1_s1 += int(int(np.argmax(s1)) in np.where(is_l)[0])
        rank1_s2 += int(int(np.argmax(s2)) in np.where(is_l)[0])
        top3 = np.argsort(-s1)[:3]
        light_in_top3 += int(any(is_l[i] for i in top3))
    for k, v in pairs.items():
        dd = desc(v)
        p, nn = sign_test(v)
        print(f"  {k:<22} {fmt(dd)}  sign p={p:.2g}   ⇒ med {dd['median']*20:+.2f} HP / "
              f"mean {dd['mean']*20:+.2f} HP")
    print(f"\n  argmax 落在闪电上: s1 {100*rank1_s1/n_both:.1f}%  s2 {100*rank1_s2/n_both:.1f}%"
          f"（n={n_both}）；s1 的 top-3 含闪电 {100*light_in_top3/n_both:.1f}%")
    n_pick = sum(1 for r in L if LIGHT in r["kinds"][r["chosen_idx"]])
    print(f"  行为：这 {len(L)} 个决策里 chosen 含闪电 {n_pick} "
          f"({100*n_pick/max(len(L),1):.1f}%)")

    # s1 的 HOLD 基线：idle rollout 对"什么都不做"的惩罚有多大
    print("\n  [s1(HOLD) 与 V(s) 的关系：idle 16 回合对'不动'的惩罚]")
    hold_s1 = dec["s1_hold"]
    hold_s2 = dec["s2_hold"]
    ok = np.isfinite(hold_s1)
    print(f"    s1(HOLD) − V(s)   {fmt(desc(hold_s1[ok] - V[ok]))}  ⇒ "
          f"{desc(hold_s1[ok]-V[ok])['median']*20:+.2f} HP (med)")
    ok2 = np.isfinite(hold_s2)
    print(f"    s2(HOLD) − V(s)   {fmt(desc(hold_s2[ok2] - V[ok2]))}  ⇒ "
          f"{desc(hold_s2[ok2]-V[ok2])['median']*20:+.2f} HP (med)")
    print(f"    s1(HOLD) − s2(HOLD) {fmt(desc(hold_s1[ok] - hold_s2[ok]))}")

    # ═══ §4b 用 `two_hypotheses_quant` 的分类口径复算（纯建塔 vs 闪电；优先类=light）═══
    print("\n" + "=" * 110)
    print("§4b 复算 `two_hypotheses_quant_20261105.md` §3.0 的三个读数"
          "（同口径：类按 light>build>sell>upg>hold 优先；'建塔'= 不含 op21 的建塔；")
    print("     闪电 = 菜单里第一条闪电 = s1 最高的那条；HOLD 对比限定在 build∩light 的决策）")
    print("=" * 110)
    q = {k: [] for k in ("s1_build_minus_light", "s2_build_minus_light",
                         "s1_hold_minus_light", "s1_light_minus_nonlightmean",
                         "s2_light_minus_nonlightmean")}
    n_bl = n_hl = 0
    ties_menu = ties_lnl = 0
    for r in L:
        s1 = np.asarray(r["s1"], float)
        s2 = np.asarray(r["s2"], float)
        kinds = r["kinds"]
        is_l = np.array([LIGHT in k for k in kinds])
        is_h = np.array([len(k) == 0 for k in kinds])
        is_pb = np.array([11 in k and LIGHT not in k for k in kinds])
        if not is_l.any():
            continue
        li = int(np.where(is_l)[0][0])          # 降序 ⇒ 第一条闪电 = s1 最高的那条
        if s1.max() - s1.min() < 1e-9:
            ties_menu += 1
        if is_pb.any():
            bi = max(np.where(is_pb)[0], key=lambda k: s1[k])
            q["s1_build_minus_light"].append(float(s1[bi] - s1[li]))
            bj = max(np.where(is_pb)[0], key=lambda k: s2[k])
            q["s2_build_minus_light"].append(float(s2[bj] - s2[li]))
            if is_h.any():
                q["s1_hold_minus_light"].append(float(s1[is_h][0] - s1[li]))
                n_hl += 1
            n_bl += 1
        if (~is_l).any():
            d = s1[is_l].max() - s1[~is_l].max()
            if abs(d) < 1e-9:
                ties_lnl += 1
        q["s1_light_minus_nonlightmean"].append(float(s1[is_l].mean() - s1[~is_l].mean()))
        q["s2_light_minus_nonlightmean"].append(float(s2[is_l].mean() - s2[~is_l].mean()))
    for k, v in q.items():
        dd = desc(v)
        p, nn = sign_test(v)
        print(f"  {k:<28} {fmt(dd)}  sign p={p:.2g}  ⇒ med {dd['median']*20:+.3f} HP / "
              f"mean {dd['mean']*20:+.3f} HP")
    print(f"  （n: build∩light={n_bl}，其中含 HOLD={n_hl}；菜单 s1 完全并列 {ties_menu}；"
          f"best light 与 best non-light 完全并列 {ties_lnl}）")

    # ═══ §4c 两套标签的差异与"标签≈V"的程度 ══════════════════════════════
    print("\n" + "=" * 110)
    print("§4c 两套标签 vs V(s)（全部决策）")
    print("=" * 110)
    for k in ("s1sm_0.05", "s1sm_0.1", "s2sm_0.05", "s2sm_0.1", "s1_mean", "s2_mean"):
        y = dec[k].astype(float)
        r = float(np.corrcoef(y, V)[0, 1])
        print(f"  {k:<10} corr(V)={r:.4f}  mean|label−V|={np.mean(np.abs(y-V)):.4f} "
              f"sd(label−V)={np.std(y-V):.4f}  mean(label−V)={np.mean(y-V):+.4f}")
    print(f"  s1sm_0.05 − s2sm_0.05 : {fmt(desc(dec['s1sm_0.05'] - dec['s2sm_0.05']))}")
    print(f"  s1_mean − s2_mean      : {fmt(desc(dec['s1_mean'] - dec['s2_mean']))}")


    # 观测分箱的 90 台阶在 s1/s2 上的绝对幅度（用 RDD 数已在 §2b，这里给 85-95 的差）
    print("\n  [金币 85-89 vs 90-94 的标签均值差（raw，无控制；只作量级参考）]")
    for k in ("s1sm_0.05", "s1sm_0.1", "s2sm_0.05", "s2sm_0.1", "s1_mean", "s2_mean", "V"):
        y = dec[k].astype(float)
        a = (coins >= 85) & (coins <= 89)
        b = (coins >= 90) & (coins <= 94)
        for nm, m0, m1 in (("全部", a, b),
                           ("cd==0", a & (cd == 0), b & (cd == 0)),
                           ("cd>0", a & (cd > 0), b & (cd > 0))):
            pass
        print(f"    {k:<10} 全部 {y[b].mean()-y[a].mean():+.4f} "
              f"| cd0 {y[b&(cd==0)].mean()-y[a&(cd==0)].mean():+.4f} "
              f"| cd>0 {y[b&(cd>0)].mean()-y[a&(cd>0)].mean():+.4f}"
              f"  (n {int(a.sum())}/{int(b.sum())})")

    print("\n完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
