"""Stage C: statistics for the rollout-softmax-value test.

Reads the stage-A/B artifacts and answers:
  §2  is lightning's action value (s2 - V(s)) high in "can cast" positions?
  §3  does softmax_value(s) jump at coins>=90?  (binned curve / RDD / within-decision
      decomposition "softmax with lightning candidates - softmax without")
  §3c sampling-noise estimate of s2 from exactly-duplicated bundles in cand.jsonl.
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "rollout_softmax_value_20261105"
COLL = ROOT / "training_history" / "collect_v2_s1"
TAUS = (0.05, 0.1, 0.2, 0.5, 1.0)
SOFT_KEYS = [str(t) for t in TAUS] + ["s2mean", "V"]


# ── helpers ──────────────────────────────────────────────────────────────────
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
            f"q10/q90={d['q10']:+.3f}/{d['q90']:+.3f} >0={100*d['pos']:.1f}% <0={100*d['neg']:.1f}%")


def sign_test(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[x != 0]
    n = x.size
    if n == 0:
        return 1.0, 0
    k = int((x > 0).sum())
    k = max(k, n - k)
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, 0.5).pvalue), n
    except Exception:                                     # normal approximation
        from math import erfc, sqrt
        z = (k - 0.5 * n) / (0.5 * sqrt(n))
        return float(erfc(abs(z) / sqrt(2))), n


def softmax_value(s2, tau):
    s2 = np.asarray(s2, dtype=np.float64)
    z = s2 / float(tau)
    w = np.exp(z - z.max())
    w /= w.sum()
    return float((w * s2).sum())


def cluster_ols(y, X, groups):
    """OLS with cluster-robust (by `groups`) SE.  Returns beta, se, t."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    meat = np.zeros((k, k))
    ug = np.unique(groups)
    for g in ug:
        m = groups == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    G = len(ug)
    dof = (G / (G - 1.0)) * ((n - 1.0) / max(n - k, 1))
    V = dof * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 1e-30))
    return beta, se, beta / se


def main() -> int:
    d = np.load(OUT / "decisions.npz")
    dec = {k: d[k] for k in d.files}
    lights = json.loads((OUT / "light_rows.json").read_text(encoding="utf-8"))
    n = len(dec["seed"])

    def get_y(key):
        return dec["V"].astype(float) if key == "V" else (
            dec["s2_mean"].astype(float) if key == "s2mean"
            else dec[f"softmax_{key}"].astype(float))

    print(f"decisions={n} games={len(np.unique(dec['seed']))}")
    print(f"castable={int(dec['castable'].sum())} has_light={int(dec['has_light'].sum())}")

    coins = dec["coins"].astype(float)
    V = dec["V"].astype(float)
    castable = dec["castable"].astype(bool)
    has_light = dec["has_light"].astype(bool)

    # ═══ §2 ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("§2  lightning action value (adv = s2 - V(s); s2 = stage-2 flat rollout "
          "score = value-net leaf mean)")
    print("=" * 100)
    L = [r for r in lights if r["has_light"]]
    print(f"castable decisions: {len(lights)}; with a lightning candidate: {len(L)} "
          f"({100*len(L)/max(len(lights),1):.1f}%)")

    cols = {k: [] for k in ("light", "nonlight", "hold", "build", "upg", "down", "super")}
    pair_hold, pair_nonlight, rank_all = [], [], []
    pure, mixed = [], []
    cat_max, cat_mean, n_cat = {}, {}, {}
    CAT_NAMES = {(): "HOLD", (11,): "build", (12,): "upgrade", (13,): "downgrade",
                 (11, 13): "build+down", (11, 11): "build+build", (12, 13): "upg+down",
                 (11, 12): "build+upg", (21,): "lightning"}
    for r in L:
        s2 = np.asarray(r["s2"], float)
        kinds = r["kinds"]
        sizes = r["sizes"]
        is_l = np.array([21 in k for k in kinds])
        is_h = np.array([s == 0 for s in sizes])
        is_b = np.array([11 in k for k in kinds])
        is_u = np.array([12 in k for k in kinds])
        is_d = np.array([13 in k for k in kinds])
        is_s = np.array([bool(set(k) & {21, 22, 23, 24}) for k in kinds])
        v = r["V"]
        cols["light"].append(s2[is_l].max() - v)
        if (~is_l).any():
            cols["nonlight"].append(s2[~is_l].max() - v)
            pair_nonlight.append(s2[is_l].max() - s2[~is_l].max())
        if is_h.any():
            cols["hold"].append(s2[is_h].max() - v)
            pair_hold.append(s2[is_l].max() - s2[is_h].max())
        for key, mask in (("build", is_b), ("upg", is_u), ("down", is_d), ("super", is_s)):
            if mask.any():
                cols[key].append(s2[mask].max() - v)
        best_light = s2[is_l].max()
        rank_all.append(int((s2 > best_light).sum()) + 1)
        for i, k in enumerate(kinds):
            if 21 in k:
                (pure if len(k) == 1 else mixed).append(s2[i] - v)
        groups = {}
        for i, k in enumerate(kinds):
            groups.setdefault(tuple(sorted(k)), []).append(i)
        for key, idxs in groups.items():
            a = s2[idxs]
            cat_max.setdefault(key, []).append(float(a.max()) - v)
            cat_mean.setdefault(key, []).append(float(a.mean()) - v)
            n_cat.setdefault(key, []).append(len(idxs))

    print("\n[action value adv = s2(a) - V(s); 0 = neutral vs 'do nothing, roll 16 rounds']")
    print("  max = best bundle of that category in this decision (winner's curse!), "
          "mean = unselected")
    for key in sorted(cat_max, key=lambda k: -len(cat_max[k])):
        nm = CAT_NAMES.get(key, "+".join(f"op{t}" for t in key))
        dm, dn = desc(cat_max[key]), desc(cat_mean[key])
        print(f"  {nm:<12} n_dec={dm['n']:5d} k~{np.mean(n_cat[key]):5.1f}  "
              f"max: mean {dm['mean']:+.4f} med {dm['median']:+.4f} >0 {100*dm['pos']:4.1f}%  |  "
              f"unselected mean: {dn['mean']:+.4f} med {dn['median']:+.4f} >0 {100*dn['pos']:4.1f}%")
    print(f"\n  lightning only  : {fmt(desc(pure))}")
    print(f"  lightning+others: {fmt(desc(mixed))}")
    print("\n[paired within-decision differences]")
    for name, arr in (("light - HOLD", pair_hold), ("light - best non-light", pair_nonlight)):
        dd = desc(arr)
        p, nn = sign_test(arr)
        print(f"  {name:<24} {fmt(dd)}  sign p={p:.2g} (n={nn})")
    ra = np.asarray(rank_all)
    print(f"\nrank of the best lightning candidate: argmax {100*np.mean(ra == 1):.1f}%, "
          f"rank<=3 {100*np.mean(ra <= 3):.1f}%, median rank {np.median(ra):.0f} "
          f"(median n_cand {np.median([r['n_cand'] for r in L]):.0f}; chance level for "
          f"argmax = {100*np.mean([sum(1 for k in r['kinds'] if 21 in k) for r in L]) / np.mean([r['n_cand'] for r in L]):.1f}%)")
    # which category actually wins the menu?
    from collections import Counter
    win_cat = Counter()
    for r in L:
        s2 = np.asarray(r["s2"], float)
        k = tuple(sorted(r["kinds"][int(np.argmax(s2))]))
        win_cat[CAT_NAMES.get(k, "+".join(f"op{t}" for t in k))] += 1
    tot = sum(win_cat.values())
    print("\n[which category wins the argmax in castable menus]  " + ", ".join(
        f"{k}: {100*v/tot:.1f}%" for k, v in win_cat.most_common(8)))
    print(f"\n  pure-lightning bundle (op21 only) adv  {fmt(desc(pure))}")
    print(f"  lightning+other-ops bundle        adv  {fmt(desc(mixed))}")

    not_cast = ~castable
    print(f"\n[control] 'best available action' adv in NON-castable positions "
          f"{fmt(desc(dec['s2_max'][not_cast] - V[not_cast]))}")
    print(f"[control] 'best available action' adv in castable positions      "
          f"{fmt(desc(dec['s2_max'][castable] - V[castable]))}")
    print(f"[control] best lightning adv in castable positions              "
          f"{fmt(desc(cols['light']))}")

    # behavioural: did the search actually pick a lightning bundle?
    n_pick_light = sum(1 for r in L if 21 in r["kinds"][r["chosen_idx"]])
    print(f"\n[behaviour] chosen bundle contains lightning: {n_pick_light}/{len(L)} "
          f"({100*n_pick_light/max(len(L),1):.1f}%) of castable-with-menu decisions")

    print("\n[non-castable split] coins<90: "
          f"{int(np.sum((coins < 90)))}; cd>0: {int(np.sum(dec['cd'] > 0))}; "
          f"both: {int(np.sum((coins < 90) & (dec['cd'] > 0)))}")

    # unselected version (no max over the lightning candidates -> no winner's-curse):
    pair_mean, lmax_minus_mean, nlmax_minus_mean, n_light_per_dec = [], [], [], []
    for r in L:
        s2 = np.asarray(r["s2"], float)
        is_l = np.array([21 in k for k in r["kinds"]])
        n_light_per_dec.append(int(is_l.sum()))
        if is_l.any() and (~is_l).any():
            pair_mean.append(s2[is_l].mean() - s2[~is_l].mean())
            lmax_minus_mean.append(s2[is_l].max() - s2[is_l].mean())
            nlmax_minus_mean.append(s2[~is_l].max() - s2[~is_l].mean())
    print("\n[unselected paired difference: mean(s2 over lightning candidates) - "
          "mean(s2 over the other candidates)]")
    dd = desc(pair_mean)
    p, nn = sign_test(pair_mean)
    print(f"  {fmt(dd)}  sign p={p:.2g}")
    print(f"  lightning candidates per decision: median {np.median(n_light_per_dec):.0f}, "
          f"mean {np.mean(n_light_per_dec):.2f}; "
          f"winner's-curse check (max-mean within group): "
          f"lightning {np.mean(lmax_minus_mean):+.4f} vs others {np.mean(nlmax_minus_mean):+.4f}")

    miss = [r for r in lights if not r["has_light"]]
    print(f"\n[gap] castable but NO lightning in the menu: {len(miss)} "
          f"({100*len(miss)/max(len(lights),1):.1f}%)")
    if miss:
        mc = np.array([r["coins"] for r in miss], float)
        lc = np.array([r["coins"] for r in L], float)
        print(f"      coins mean {mc.mean():.1f} vs {lc.mean():.1f}; "
              f"n_cand median {np.median([r['n_cand'] for r in miss]):.0f} vs "
              f"{np.median([r['n_cand'] for r in L]):.0f}; "
              f"V mean {np.mean([r['V'] for r in miss]):+.4f} vs "
              f"{np.mean([r['V'] for r in L]):+.4f}")
        print(f"      lightning effect already active: "
              f"{int(dec['light_active'][castable & ~has_light].sum())} of "
              f"{int((castable & ~has_light).sum())}")

    # ═══ §3 ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("§3  softmax_value(s) = sum_a softmax(s2_a/tau) * s2_a  vs coins")
    print("=" * 100)
    print("\n[coin-binned means]")
    print(f"{'coins':>10} {'n':>6} " + " ".join(f"{'tau='+str(t):>9}" for t in TAUS)
          + f" {'s2bar':>9} {'V(s)':>9} {'cast%':>6} {'light%':>7}")
    curve = {str(t): [] for t in TAUS}
    curve["s2mean"], curve["V"] = [], []
    for lo in range(0, 151, 15):
        m = (coins >= lo) & (coins < lo + 15)
        if m.sum() < 20:
            continue
        row = [f"{lo:>4}-{lo+15:<4} {int(m.sum()):>6d}"]
        for t in TAUS:
            curve[str(t)].append((lo, float(dec[f"softmax_{t}"][m].mean()), int(m.sum())))
            row.append(f"{dec[f'softmax_{t}'][m].mean():>+9.4f}")
        curve["s2mean"].append((lo, float(dec["s2_mean"][m].mean()), int(m.sum())))
        curve["V"].append((lo, float(V[m].mean()), int(m.sum())))
        row.append(f"{dec['s2_mean'][m].mean():>+9.4f}")
        row.append(f"{V[m].mean():>+9.4f}")
        row.append(f"{100*castable[m].mean():>+6.1f}")
        row.append(f"{100*has_light[m].mean():>+7.1f}")
        print("  ".join(row))

    print("\n[90-coin kink, old metric = slope(75-90 bin) / slope(90-105 bin), "
          "uncontrolled binned means]")
    for key in SOFT_KEYS:
        c = curve[key]
        lo = np.array([p[0] for p in c])
        ys = np.array([p[1] for p in c])
        d = np.diff(ys) / 15.0
        i90 = int(np.argmin(np.abs(lo + 7.5 - 90)))
        if 0 < i90 < len(d) and abs(d[i90]) > 1e-12:
            print(f"  {key:<8} slope_left {d[i90-1]:+.5f}  slope_right {d[i90]:+.5f}  "
                  f"ratio {d[i90-1]/d[i90]:.2f}")

    hp_diff = (dec["hp_us"] - dec["hp_opp"]).astype(float)
    ctrl = np.column_stack([np.ones(n), hp_diff, dec["round"].astype(float),
                            dec["n_cand"].astype(float), dec["n_towers_us"].astype(float)])
    print("\n[local slopes (per-decision OLS, controls: hp_diff/round/n_cand/n_towers), "
          "unit = per 100 coins]")
    for key in SOFT_KEYS:
        y = get_y(key)
        bits = []
        for lo, hi in ((60, 90), (90, 120)):
            m = (coins >= lo) & (coins < hi)
            X = np.column_stack([ctrl[m], coins[m] / 100.0])
            beta, se, t = cluster_ols(y[m], X, dec["seed"][m])
            bits.append(f"[{lo}-{hi}) n={int(m.sum()):5d} b={beta[-1]:+.4f} t={t[-1]:+.1f}")
        print(f"  {key:<8} " + "   ".join(bits))

    print("\n[RDD at 90] y = a + b*(coins-90) + b2*(coins-90)*1[>=90] + c*1[coins>=90] "
          "+ controls; cluster-robust by seed")
    for W in (10, 15, 20, 30):
        m = (coins >= 90 - W) & (coins <= 90 + W)
        print(f"  window +-{W} (n={int(m.sum())}, >=90: {int((coins[m] >= 90).sum())})")
        for key in SOFT_KEYS:
            y = get_y(key)[m]
            x = coins[m] - 90.0
            above = (coins[m] >= 90).astype(float)
            X = np.column_stack([np.ones(m.sum()), x, x * above, above,
                                 hp_diff[m], dec["round"][m] / 100.0,
                                 dec["n_cand"][m] / 10.0, dec["n_towers_us"][m] / 5.0])
            beta, se, t = cluster_ols(y, X, dec["seed"][m])
            print(f"    {key:<8} jump={beta[3]:+.4f} (se {se[3]:.4f}, t {t[3]:+.1f}) "
                  f"=> {beta[3]*20:+.2f} HP   slope_below={beta[1]:+.5f}/coin")

    print("\n" + "=" * 100)
    print("§3b  within-decision decomposition: d_light(tau) = softmax(with lightning) - "
          "softmax(lightning candidates removed, renormalised)")
    print("=" * 100)
    deltas = {t: [] for t in TAUS}
    for r in L:
        s2 = np.asarray(r["s2"], float)
        is_l = np.array([21 in k for k in r["kinds"]])
        if not (~is_l).any():
            continue
        for t in TAUS:
            deltas[t].append(softmax_value(s2, t) - softmax_value(s2[~is_l], t))
    for t in TAUS:
        dd = desc(deltas[t])
        p, nn = sign_test(deltas[t])
        print(f"  tau={t:<5} {fmt(dd)}  sign p={p:.2g}  => {dd['mean']*20:+.2f} HP")

    p_light = len(L) / len(lights)
    print(f"\n  P(lightning in menu | castable) = {len(L)}/{len(lights)} = {p_light:.3f}")
    print("  => expected jump at 90 = P * mean(d_light):  " + "   ".join(
        f"tau={t}: {p_light*desc(deltas[t])['mean']:+.4f} "
        f"({p_light*desc(deltas[t])['mean']*20:+.2f} HP)" for t in TAUS))

    print("\n[total coin sensitivity] 60-140 coins, per-decision OLS w/ controls, per 100 coins")
    m = (coins >= 60) & (coins <= 140)
    for key in SOFT_KEYS:
        y = get_y(key)[m]
        X = np.column_stack([ctrl[m, 1], dec["round"][m] / 100.0, dec["n_cand"][m] / 10.0,
                             dec["n_towers_us"][m] / 5.0, coins[m] / 100.0])
        beta, se, t = cluster_ols(y, X, dec["seed"][m])
        print(f"  {key:<8} b={beta[-1]:+.4f}/100coins ({beta[-1]*20:+.2f} HP) t={t[-1]:+.1f}")

    # ═══ §3d option value eta = softmax_value - V(s) ════════════════════════
    print("\n" + "=" * 100)
    print("§3d  option value eta(s) = softmax_value(s) - V(s)  (how much the menu is worth "
          "over the state itself)")
    print("=" * 100)
    m = (coins >= 60) & (coins <= 140)
    X = np.column_stack([np.ones(int(m.sum())), V[m], hp_diff[m], dec["round"][m] / 100.0,
                         dec["n_cand"][m] / 10.0])
    print("  [eta binned by coins, residualised on V + controls]")
    eta = {k: get_y(k) - V for k in SOFT_KEYS if k != "V"}
    for lo in range(60, 141, 5):
        mm = (coins >= lo) & (coins < lo + 5)
        if mm.sum() < 50:
            continue
        vals = []
        for k in SOFT_KEYS[:-1]:
            if k == "V":
                continue
            # residualise eta on V
            beta, se, t = cluster_ols(eta[k][m], X, dec["seed"][m])
            pred = X @ beta
            resid = eta[k][m] - pred
            vals.append(f"{k}:{resid[(coins[m] >= lo) & (coins[m] < lo + 5)].mean():+.4f}")
        print(f"   {lo:>3}-{lo+5:<3} n={int(mm.sum()):5d}  " + "  ".join(vals))

    print("\n  [RDD on eta at 90, controlling for V(s): coefficients x 20 = HP]")
    for W in (10, 20):
        mm = (coins >= 90 - W) & (coins <= 90 + W)
        xx = coins[mm] - 90.0
        above = (coins[mm] >= 90).astype(float)
        for k in SOFT_KEYS[:-1]:
            if k == "V":
                continue
            y = eta[k][mm]
            Xm = np.column_stack([np.ones(int(mm.sum())), xx, xx * above, above,
                                  V[mm], hp_diff[mm], dec["round"][mm] / 100.0,
                                  dec["n_cand"][mm] / 10.0])
            beta, se, t = cluster_ols(y, Xm, dec["seed"][mm])
            print(f"    +-{W:<3} {k:<8} jump={beta[3]:+.4f} (se {se[3]:.4f}, t {t[3]:+.1f}) "
                  f"=> {beta[3]*20:+.2f} HP")

    print("\n  [how much of softmax_value is just V(s)?]")
    for k in SOFT_KEYS[:-1]:
        if k == "V":
            continue
        y = get_y(k)
        r = float(np.corrcoef(y, V)[0, 1])
        print(f"    {k:<8} corr(softmax, V) = {r:.4f},  "
              f"mean|softmax - V| = {float(np.mean(np.abs(y - V))):.4f},  "
              f"sd = {float(np.std(y - V)):.4f}")

    # ── robustness: is the 90 step just a bigger menu (n_cand) / winner's curse? ──
    print("\n  [robustness] n_cand by 5-coin bins around 90, and its RDD jump")
    for lo in range(75, 106, 5):
        mm = (coins >= lo) & (coins < lo + 5)
        if mm.sum() < 50:
            continue
        print(f"    {lo:>3}-{lo+5:<3} n={int(mm.sum()):5d} mean n_cand="
              f"{dec['n_cand'][mm].mean():5.1f}")
    for W in (10, 20):
        mm = (coins >= 90 - W) & (coins <= 90 + W)
        xx = coins[mm] - 90.0
        above = (coins[mm] >= 90).astype(float)
        Xm = np.column_stack([np.ones(int(mm.sum())), xx, xx * above, above,
                              hp_diff[mm], dec["round"][mm] / 100.0])
        beta, se, t = cluster_ols(dec["n_cand"][mm].astype(float), Xm, dec["seed"][mm])
        print(f"    RDD(+-{W}) jump in n_cand = {beta[3]:+.2f} (t {t[3]:+.1f})")

    print("\n  [placebo threshold at 60 (evasion/deflector cost 60, EMP 135)] "
          "RDD jump of eta at coins=60 vs 90")
    for thr in (60, 90):
        W = 10
        mm = (coins >= thr - W) & (coins <= thr + W)
        xx = coins[mm] - thr
        above = (coins[mm] >= thr).astype(float)
        for k in ("0.05", "0.1", "1.0"):
            y = eta[k][mm]
            Xm = np.column_stack([np.ones(int(mm.sum())), xx, xx * above, above,
                                  V[mm], hp_diff[mm], dec["round"][mm] / 100.0,
                                  dec["n_cand"][mm] / 10.0])
            beta, se, t = cluster_ols(y, Xm, dec["seed"][mm])
            print(f"    thr={thr} +-{W} eta[{k}] jump={beta[3]:+.4f} "
                  f"(t {t[3]:+.1f}) => {beta[3]*20:+.2f} HP")

    print("\n  [threshold scan: RDD jump of eta at every coin level +-10, tau=0.05/0.1]")
    print("   (affordability thresholds in this game: build 15/30/45/67/100.., "
          "evasion+deflector 60, lightning 90, EMP 135, base upgrade 200/250)")
    for thr in (20, 30, 45, 60, 70, 75, 80, 90, 100, 110, 120):
        W = 10
        mm = (coins >= thr - W) & (coins <= thr + W)
        xx = coins[mm] - thr
        above = (coins[mm] >= thr).astype(float)
        out = []
        for k in ("0.05", "0.1"):
            y = eta[k][mm]
            Xm = np.column_stack([np.ones(int(mm.sum())), xx, xx * above, above,
                                  V[mm], hp_diff[mm], dec["round"][mm] / 100.0,
                                  dec["n_cand"][mm] / 10.0])
            beta, se, t = cluster_ols(y, Xm, dec["seed"][mm])
            out.append(f"tau={k}: {beta[3]:+.4f} (t {t[3]:+.1f})")
        print(f"    thr={thr:<4} n={int(mm.sum()):6d}  " + "   ".join(out))

    print("\n  [identification at 90: split by lightning cooldown]")
    print("   cd>0 => the menu can contain NO op21 at all (verified: every decision with a")
    print("   lightning candidate has coins>=90 & cd==0).  If the 90 step were the lightning")
    print("   option, the cd>0 subsample should show no step.")
    for cd_lo, cd_hi, name in ((0, 0, "cd==0"), (1, 10 ** 9, "cd>0")):
        W = 10
        mm = ((coins >= 90 - W) & (coins <= 90 + W) & (dec["cd"] >= cd_lo)
              & (dec["cd"] <= cd_hi))
        if mm.sum() < 200:
            continue
        xx = coins[mm] - 90.0
        above = (coins[mm] >= 90).astype(float)
        for k in ("0.05", "0.1"):
            y = eta[k][mm]
            Xm = np.column_stack([np.ones(int(mm.sum())), xx, xx * above, above,
                                  V[mm], hp_diff[mm], dec["round"][mm] / 100.0,
                                  dec["n_cand"][mm] / 10.0])
            beta, se, t = cluster_ols(y, Xm, dec["seed"][mm])
            print(f"    {name:<6} n={int(mm.sum()):6d} eta[{k}] jump={beta[3]:+.4f} "
                  f"(se {se[3]:.4f}, t {t[3]:+.1f}) => {beta[3]*20:+.2f} HP")
        # n_cand jump inside the same subsample (no n_cand control!)
        Xc = np.column_stack([np.ones(int(mm.sum())), xx, xx * above, above,
                              hp_diff[mm], dec["round"][mm] / 100.0,
                              dec["n_towers_us"][mm] / 5.0])
        beta, se, t = cluster_ols(dec["n_cand"][mm].astype(float), Xc, dec["seed"][mm])
        print(f"    {name:<6} n_cand jump at 90 = {beta[3]:+.2f} (t {t[3]:+.1f})")

    # ═══ §3c duplicate-bundle noise + overall behaviour pass ════════════════
    print("\n" + "=" * 100)
    print("§3c  s2 sampling noise from exactly duplicated bundles in cand.jsonl "
          "+ overall chosen-action mix")
    print("=" * 100)
    diffs = []
    n_dup_rows = 0
    n_all = 0
    n_chosen_light = 0
    for p in sorted(COLL.glob("az_selfplay_seed*.cand.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            g = json.loads(line)
            cands, s2 = g.get("cand"), g.get("s2")
            n_all += 1
            if any(int(t[0]) == 21 for t in (g.get("chosen") or [])):
                n_chosen_light += 1
            if not cands or s2 is None or len(cands) != len(s2):
                continue
            seen, hit = {}, False
            for i, b in enumerate(cands):
                k = tuple(tuple(int(x) for x in t) for t in (b or ()))
                if k in seen:
                    diffs.append(float(s2[i]) - float(s2[seen[k]]))
                    hit = True
                else:
                    seen[k] = i
            n_dup_rows += int(hit)
    print(f"  chosen bundle contains a lightning op: {n_chosen_light}/{n_all} "
          f"({100*n_chosen_light/max(n_all,1):.2f}%) of all decisions")
    if diffs:
        sd = float(np.std(diffs, ddof=1))
        print(f"  {len(diffs)} duplicate pairs in {n_dup_rows} decisions; "
              f"mean diff {np.mean(diffs):+.5f}, sd {sd:.4f} "
              f"=> single-s2 sampling noise sd ~ {sd/np.sqrt(2):.4f} V units "
              f"(~{sd/np.sqrt(2)*20:.2f} HP)")
    else:
        print("  no exact duplicates found")

    (OUT / "curves.json").write_text(json.dumps(curve, ensure_ascii=False), encoding="utf-8")
    print("\nwrote curves.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
