# -*- coding: utf-8 -*-
"""§2/§3 核心：**定局面反事实金币 sweep**（与老探针 `coin_retest.py` 同一把尺子）

标签（`softmax_value = Σ_a softmax(score_a/τ)·score_a`）不是 stats 的函数（它依赖该局面的候选菜单），
所以要和 `V(s)` 一样"定局面扫金币"，只能用 **stats → 标签** 的代理模型（HistGB，和 s2 版同一套超参）。
代理模型学的是 `E[label | stats]`，这正是"一个灵活的值网从这个标签里能学到的金币响应"。

扫法（三编码联动，与 `docs/two_hypotheses_quant_20261105.md` §0.2 的编码审计一致）：
    stats[22] = C/300          (coins/300)
    stats[3]  = max(C-reserve,0)  (safe_coin；reserve = 原 coins − 原 safe_coin)
    stats[2]  = C/max(敌币,1)   (coin_ratio)
`C` 取 0..300 步长 5（61 点）。

两个折点读数（都报，理由见文档）：
  · `kink` = slope(85→90)/slope(90→95) —— **历史 metric**（s2 版 1.89/3.08 就是它），
    但右斜率 ≈0 时会爆掉/变号 ⇒ 不能单独用。
  · `jump` = 在**反事实曲线**上做 RDD（±15 窗口、允许两侧斜率不同）的截距跳变 ——
    稳、单位是 V（×20 = HP），和 `docs/rollout_softmax_value_20261105.md` §3.2c 的 RDD 读数可直接比。

三个层次：
  1. 全样本 + 按**局面自己的 cd** 分层（`cd==0` 能放闪电 / `cd>0` 菜单里绝无闪电）
  2. **cd 打补丁配对干预**（同一批局面，只改 `stats[26]`：cd=0 vs cd=35）——没有位置选择混杂
  3. 阈值扫描（kink 与 jump 都给），看 90 是不是唯一/最大的一级

用法：
    python -u code/test_match/surrogate_softmax_s1_coin_sweep.py [--val-frac 0.2] [--n-pos 800]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "Ant-Game", ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

COLL = ROOT / "training_history" / "collect_v2_s1"
OUT = ROOT / "training_history" / "rollout_softmax_s1_20261105"
COIN_IDX, SAFE_IDX, RATIO_IDX, ENEMY_IDX, CD_IDX = 22, 3, 2, 23, 26
TAUS = (0.05, 0.1, 0.5, 1.0)
XS = np.linspace(0.0, 300.0, 61)
THRS = (15, 30, 45, 60, 75, 90, 105, 120, 135)


# ── 从 decisions.npz 的 (game_idx,row) 精确取回 stats ─────────────────────────
def load_stats(dec):
    seeds = sorted(int(p.stem.split("seed")[1]) for p in COLL.glob("az_selfplay_seed*.npz"))
    gi = dec["game_idx"].astype(int)
    row = dec["row"].astype(int)
    n_games = len(seeds)
    out = np.zeros((len(gi), 42), dtype=np.float32)
    order = np.argsort(gi, kind="stable")
    bounds = np.searchsorted(gi[order], np.arange(n_games + 1))
    for g in range(n_games):
        sl = order[bounds[g]:bounds[g + 1]]
        if sl.size == 0:
            continue
        z = np.load(COLL / f"az_selfplay_seed{seeds[g]:05d}.npz")
        st = np.asarray(z["stats"], dtype=np.float32)
        out[sl] = st[row[sl]]
        del z, st
        if (g + 1) % 64 == 0:
            print(f"  stats {g+1}/{n_games}", flush=True)
    return out


def load_boards(dec, pick):
    """只取需要 sweep 的那几个局面的 board（`pick` = decisions.npz 的行号）。"""
    seeds = sorted(int(p.stem.split("seed")[1]) for p in COLL.glob("az_selfplay_seed*.npz"))
    gi = dec["game_idx"].astype(int)
    row = dec["row"].astype(int)
    out = np.zeros((len(pick), 28, 19, 19), dtype=np.float32)
    for g in np.unique(gi[pick]):
        m = gi[pick] == g
        z = np.load(COLL / f"az_selfplay_seed{seeds[int(g)]:05d}.npz")
        b = np.asarray(z["board"], dtype=np.float32)
        out[m] = b[row[pick[m]]]
        del z, b
    return out


def kink_metric(curve, xs, kink=90.0):
    """老 metric：`d1[i-1]/d1[i]` at the grid point nearest `kink`（1.0 = 无折点）。"""
    d1 = np.diff(curve) / np.diff(xs)
    i = int(np.argmin(np.abs(xs - kink)))
    if not (0 < i < len(d1)) or abs(d1[i]) < 1e-12:
        return float("nan"), float("nan"), float("nan")
    return float(d1[i - 1] / d1[i]), float(d1[i - 1]), float(d1[i])


def rdd_jump(curve, xs, kink=90.0, win=15.0):
    """y = a + b·(C−k) + c·1[C≥k] + d·(C−k)·1[C≥k] 在反事实曲线上拟合，返回截距跳变 c。"""
    m = np.abs(xs - kink) <= win
    x = xs[m] - kink
    above = (xs[m] >= kink).astype(float)
    X = np.column_stack([np.ones(int(m.sum())), x, above, x * above])
    beta = np.linalg.lstsq(X, curve[m], rcond=None)[0]
    return float(beta[2])


def metrics(pred, game_rows, n_boot=0, rng=None):
    rows_all = np.concatenate(game_rows)
    cur = pred[rows_all].mean(axis=0)
    out = dict(curve=cur.tolist(), kink=kink_metric(cur, XS)[0],
               slope_l=kink_metric(cur, XS)[1], slope_r=kink_metric(cur, XS)[2],
               jump=rdd_jump(cur, XS), n=int(rows_all.size))
    if n_boot and game_rows:
        ks, js = [], []
        for _ in range(n_boot):
            sel = rng.integers(0, len(game_rows), size=len(game_rows))
            rows = np.concatenate([game_rows[i] for i in sel])
            c = pred[rows].mean(axis=0)
            ks.append(kink_metric(c, XS)[0])
            js.append(rdd_jump(c, XS))
        ks = np.asarray(ks)
        js = np.asarray(js)
        out["kink_ci"] = [float(np.nanquantile(ks, 0.025)), float(np.nanquantile(ks, 0.975))]
        out["jump_ci"] = [float(np.nanquantile(js, 0.025)), float(np.nanquantile(js, 0.975))]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--n-pos", type=int, default=800, help="每层 sweep 的局面数")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from sklearn.ensemble import HistGradientBoostingRegressor

    from my_ai.az_intent.az_selfplay import load_three_models

    d = np.load(OUT / "decisions.npz")
    dec = {k: d[k] for k in d.files}
    n = len(dec["seed"])
    stats = load_stats(dec)
    print(f"N={n} stats={stats.shape}", flush=True)

    labels = {}
    for t in TAUS:
        labels[f"S1_{t}"] = dec[f"s1sm_{t}"].astype(np.float64)
        labels[f"S2_{t}"] = dec[f"s2sm_{t}"].astype(np.float64)
    V = dec["V"].astype(np.float64)
    targets = dict(labels)
    targets["Vsur"] = V                                   # stats-only 代理 V（仪器对照）
    for t in TAUS:
        targets[f"R1_{t}"] = labels[f"S1_{t}"] - V
        targets[f"R2_{t}"] = labels[f"S2_{t}"] - V

    ug = np.unique(dec["seed"])
    rng = np.random.default_rng(args.seed)
    n_val = max(1, int(round(len(ug) * args.val_frac)))
    val_games = set(rng.choice(ug, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_games for s in dec["seed"]])
    print(f"train {int((~is_val).sum())} / val {int(is_val.sum())} decisions "
          f"({len(ug)-n_val}/{n_val} games)", flush=True)

    models = {}
    for name, y in targets.items():
        tr = (~is_val) & np.isfinite(y)
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                          max_leaf_nodes=63, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)
        m.fit(stats[tr], y[tr])
        pv = m.predict(stats[is_val])
        ok = np.isfinite(y[is_val])
        rmse = float(np.sqrt(np.mean((pv[ok] - y[is_val][ok]) ** 2)))
        sd = float(np.std(y[is_val][ok]))
        print(f"  {name:<8} val RMSE={rmse:.4f} (target sd {sd:.4f}, R2={1-(rmse/sd)**2:+.3f})",
              flush=True)
        models[name] = m

    cd_all = dec["cd"].astype(int)
    print("\n[分层 R²（cd==0 / cd>0）]")
    for name in ("S1_0.05", "S2_0.05", "Vsur"):
        y = targets[name]
        for lo, hi, nm in ((0, 0, "cd==0"), (1, 10 ** 9, "cd>0")):
            m = is_val & (cd_all >= lo) & (cd_all <= hi) & np.isfinite(y)
            pv = models[name].predict(stats[m])
            r = float(np.sqrt(np.mean((pv - y[m]) ** 2)))
            s = float(np.std(y[m]))
            print(f"  {name:<8} {nm:<6} n={int(m.sum()):6d} RMSE={r:.4f} sd={s:.4f} "
                  f"R2={1-(r/s)**2:+.3f}")

    # ── sweep 的 position 集：留出局、按 cd 分层、各抽 n_pos ──
    val_idx = np.where(is_val)[0]
    strata = {"cd==0": cd_all[val_idx] == 0, "cd>0": cd_all[val_idx] > 0}
    pick = {}
    for nm, msk in strata.items():
        cand = val_idx[msk]
        if cand.size > args.n_pos:
            cand = rng.choice(cand, size=args.n_pos, replace=False)
        pick[nm] = np.sort(cand)
        print(f"stratum {nm}: {cand.size} positions")
    all_pick = np.sort(np.concatenate([pick[k] for k in pick]))
    sub = {k: np.searchsorted(all_pick, v) for k, v in pick.items()}
    sub["all"] = np.arange(all_pick.size)
    groups = dec["seed"][all_pick]
    ug2 = np.unique(groups)

    def game_rows_of(rows):
        return [rows[groups[rows] == g] for g in ug2 if np.any(groups[rows] == g)]

    grow = {nm: game_rows_of(m) for nm, m in sub.items()}

    b0 = stats[all_pick].copy()
    reserve = b0[:, COIN_IDX] * 300.0 - b0[:, SAFE_IDX]
    enemy = np.maximum(b0[:, ENEMY_IDX] * 300.0, 1.0)

    def sweep_stats(C, cd_value=None):
        st = b0.copy()
        st[:, COIN_IDX] = C / 300.0
        st[:, SAFE_IDX] = np.maximum(C - reserve, 0.0)
        st[:, RATIO_IDX] = C / enemy
        if cd_value is not None:
            st[:, CD_IDX] = cd_value
        return st

    def sweep_model(name, cd_value=None):
        m = models[name]
        P = np.zeros((all_pick.size, XS.size))
        for j, C in enumerate(XS):
            P[:, j] = m.predict(sweep_stats(C, cd_value))
        return P

    print("\n[predict] sweep grid", flush=True)
    preds = {}
    for name in models:
        preds[name] = sweep_model(name)
        print(f"  {name} done", flush=True)

    # 真值网（board+stats）——仪器自检：必须复现 1.03~1.15 的"无折点"
    board = load_boards(dec, all_pick)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, vm = load_three_models(str(ROOT / "checkpoints/posnet_A_k5_m32.pt"))
    vm.to(dev).eval()

    def sweep_vnet(cd_value=None):
        P = np.zeros((all_pick.size, XS.size))
        for j, C in enumerate(XS):
            st = sweep_stats(C, cd_value)
            out = np.zeros(all_pick.size)
            for i in range(0, all_pick.size, 256):
                jj = slice(i, i + 256)
                with torch.no_grad():
                    b = torch.from_numpy(np.ascontiguousarray(board[jj])).to(dev)
                    s = torch.from_numpy(np.ascontiguousarray(st[jj])).to(dev)
                    out[i:i + 256] = torch.tanh(vm(b, s)["value"].reshape(-1)).cpu().numpy()
            P[:, j] = out
        return P

    preds["V"] = sweep_vnet()
    print("  V (真值网) done", flush=True)

    i60 = int(np.argmin(np.abs(XS - 60)))
    i90 = int(np.argmin(np.abs(XS - 90)))
    i120 = int(np.argmin(np.abs(XS - 120)))
    i85 = int(np.argmin(np.abs(XS - 85)))
    i95 = int(np.argmin(np.abs(XS - 95)))

    # 先把 sweep 预测矩阵落盘（后面的统计/绘图崩了也不用重训模型）
    np.savez_compressed(OUT / "sweep_preds.npz",
                        **{f"pred_{k}": v for k, v in preds.items()},
                        xs=XS, pick=all_pick, mask_cd0=sub["cd==0"], mask_cd1=sub["cd>0"])
    print(f"wrote {OUT/'sweep_preds.npz'} ({len(preds)} matrices)", flush=True)

    def seg3(c):
        """90 附近三段斜率（×20 = HP）。"""
        return ((c[i85] - c[i60]) * 20, (c[i90] - c[i85]) * 20, (c[i95] - c[i90]) * 20)

    print("\n" + "=" * 120)
    print("§2 定局面反事实金币 sweep（留出局 {} 个局面；三编码联动；HP = V×20）".format(
        all_pick.size))
    print("   kink = slope(85→90)/slope(90→95)（历史 metric）；"
          "jump = 反事实曲线上的 RDD 跳变（±15）")
    print("=" * 120)
    res = {}
    order = (["V", "Vsur"] + [f"S1_{t}" for t in TAUS] + [f"S2_{t}" for t in TAUS]
             + [f"R1_{t}" for t in TAUS] + [f"R2_{t}" for t in TAUS])
    print(f"{'model':<9} {'curve@60/90/120':>26} {'slope/100':>10} {'kink@90':>8} "
          f"{'jump@90(HP)':>19} | {'kink cd0':>8} {'kink cd>0':>9} "
          f"{'jump cd0(HP)':>19} {'jump cd>0(HP)':>19}")
    for name in order:
        pr = preds[name]
        a = metrics(pr, grow["all"], args.n_boot, rng)
        c0 = metrics(pr, grow["cd==0"], args.n_boot, rng)
        c1 = metrics(pr, grow["cd>0"], args.n_boot, rng)
        slope = float(np.polyfit(XS, np.asarray(a["curve"]), 1)[0])
        res[name] = dict(all=a, cd0=c0, cd1=c1, slope_per100=slope * 100)
        print(f"{name:<9} {a['curve'][i60]:+.4f}/{a['curve'][i90]:+.4f}/{a['curve'][i120]:+.4f}"
              f"{'':>10} {slope*100:>+10.4f} {a['kink']:>8.2f} "
              f"{a['jump']*20:>+8.3f}[{a['jump_ci'][0]*20:+.2f},{a['jump_ci'][1]*20:+.2f}]"
              f" | {c0['kink']:>8.2f} {c1['kink']:>9.2f} "
              f"{c0['jump']*20:>+8.3f}[{c0['jump_ci'][0]*20:+.2f},{c0['jump_ci'][1]*20:+.2f}] "
              f"{c1['jump']*20:>+8.3f}[{c1['jump_ci'][0]*20:+.2f},{c1['jump_ci'][1]*20:+.2f}]")

    print("\n[90 附近的三段斜率（HP / 25 币）：60→85, 85→90, 90→95]")
    for name in ("V", "S1_0.05", "S1_0.1", "S2_0.05", "S2_0.1"):
        c = np.asarray(res[name]["all"]["curve"])
        a_, b_, d_ = seg3(c)
        print(f"  {name:<8} {a_:+8.3f} {b_:+8.3f} {d_:+8.3f}   "
              f"(kink {res[name]['all']['kink']:.2f}, jump {res[name]['all']['jump']*20:+.3f} HP)")

    # ── 层间差（配对 bootstrap：同一次按局重采样里两条曲线相减）──
    print("\n[层间差 cd==0 − cd>0：同一次按局重采样里两条曲线相减]")
    g0 = {g: sub["cd==0"][groups[sub["cd==0"]] == g] for g in ug2}
    g1 = {g: sub["cd>0"][groups[sub["cd>0"]] == g] for g in ug2}
    for name in ("V", "Vsur", "S1_0.05", "S1_0.1", "S1_0.5", "S2_0.05", "S2_0.1"):
        pr = preds[name]
        dk, dj = [], []
        for _ in range(args.n_boot):
            sel = ug2[rng.integers(0, ug2.size, size=ug2.size)]
            r0 = np.concatenate([g0[g] for g in sel if g0[g].size])
            r1 = np.concatenate([g1[g] for g in sel if g1[g].size])
            c0 = pr[r0].mean(axis=0)
            c1 = pr[r1].mean(axis=0)
            dk.append(kink_metric(c0, XS)[0] - kink_metric(c1, XS)[0])
            dj.append(rdd_jump(c0, XS) - rdd_jump(c1, XS))
        dk = np.asarray(dk); dj = np.asarray(dj)
        res[name]["d_kink_ci"] = [float(np.nanquantile(dk, 0.025)),
                                  float(np.nanquantile(dk, 0.975))]
        res[name]["d_jump_ci"] = [float(np.nanquantile(dj, 0.025)),
                                  float(np.nanquantile(dj, 0.975))]
        print(f"  {name:<8} Δkink = {res[name]['cd0']['kink']-res[name]['cd1']['kink']:+.2f} "
              f"[{res[name]['d_kink_ci'][0]:+.2f}, {res[name]['d_kink_ci'][1]:+.2f}]   "
              f"Δjump(HP) = {(res[name]['cd0']['jump']-res[name]['cd1']['jump'])*20:+.3f} "
              f"[{res[name]['d_jump_ci'][0]*20:+.3f}, {res[name]['d_jump_ci'][1]*20:+.3f}]")

    # ══ cd 打补丁配对干预：同一批局面，只改 stats[26]（cd/35）════════════════
    print("\n" + "=" * 120)
    print("§2c cd 打补丁配对干预：**同一批局面**只改 `stats[26]`（cd 0 vs 35），看 90 台阶怎么变")
    print("     这是无位置选择混杂的因果读数；对代理模型来说，它测的是「代理学到的 cd 交互」。")
    print("=" * 120)
    patch_models = ("V", "Vsur", "S1_0.05", "S1_0.1", "S1_0.5", "S2_0.05", "S2_0.1")
    for name in patch_models:
        if name == "V":
            p_cd0, p_cd35 = sweep_vnet(0.0), sweep_vnet(35.0 / 35.0)
        else:
            p_cd0, p_cd35 = sweep_model(name, 0.0), sweep_model(name, 35.0 / 35.0)
        a0 = metrics(p_cd0, grow["all"], args.n_boot, rng)
        a35 = metrics(p_cd35, grow["all"], args.n_boot, rng)
        res[name]["patch_cd0"] = a0
        res[name]["patch_cd35"] = a35
        print(f"  {name:<8} cd=0 : kink {a0['kink']:>6.2f}  jump {a0['jump']*20:+.3f} HP "
              f"[{a0['jump_ci'][0]*20:+.3f},{a0['jump_ci'][1]*20:+.3f}]  "
              f"curve@90 {a0['curve'][i90]:+.4f}   |  "
              f"cd=35: kink {a35['kink']:>6.2f}  jump {a35['jump']*20:+.3f} HP "
              f"[{a35['jump_ci'][0]*20:+.3f},{a35['jump_ci'][1]*20:+.3f}]  "
              f"curve@90 {a35['curve'][i90]:+.4f}")
        print(f"           ⇒ Δjump(cd0 − cd35) = {(a0['jump']-a35['jump'])*20:+.3f} HP   "
              f"Δcurve@90 = {(a0['curve'][i90]-a35['curve'][i90])*20:+.3f} HP")

    # ══ 阈值扫描（kink + jump，两种读数）════════════════════════════════════
    print("\n" + "=" * 120)
    print("§3 阈值扫描：同一 sweep 曲线在每个价格点上的读数")
    print("   价格点：建塔 15/30/45/67/100、闪避+偏转 60、闪电 90、EMP 135")
    print("=" * 120)
    names = ["S1_0.05", "S1_0.1", "S2_0.05", "S2_0.1", "V"]
    print("[A] kink 比（全样本）")
    print(f"{'thr':>5} " + " ".join(f"{n:>9}" for n in names))
    ths = {}
    for thr in THRS:
        row = []
        for name in names:
            k = kink_metric(np.asarray(res[name]["all"]["curve"]), XS, kink=float(thr))[0]
            ths.setdefault(name, {})[thr] = k
            row.append(f"{k:>9.2f}")
        print(f"{thr:>5} " + " ".join(row))
    print("\n[B] jump（HP，全样本 / cd==0 / cd>0）")
    for name in names:
        row = []
        for thr in THRS:
            j = rdd_jump(np.asarray(res[name]["all"]["curve"]), XS, kink=float(thr)) * 20
            j0 = rdd_jump(np.asarray(res[name]["cd0"]["curve"]), XS, kink=float(thr)) * 20
            j1 = rdd_jump(np.asarray(res[name]["cd1"]["curve"]), XS, kink=float(thr)) * 20
            row.append(f"{thr}:{j:+.2f}/{j0:+.2f}/{j1:+.2f}")
        print(f"  {name:<8} " + "  ".join(row))
    print("\n[C] kink（cd==0 / cd>0）")
    for name in names:
        row = []
        for thr in THRS:
            k0 = kink_metric(np.asarray(res[name]["cd0"]["curve"]), XS, kink=float(thr))[0]
            k1 = kink_metric(np.asarray(res[name]["cd1"]["curve"]), XS, kink=float(thr))[0]
            row.append(f"{thr}:{k0:>5.2f}/{k1:<5.2f}")
        print(f"  {name:<8} " + "  ".join(row))

    # ── 代理模型的 cd 响应自检（它到底有没有学到"闪电可用"这件事）──
    print("\n" + "=" * 120)
    print("§2d 代理的 cd 响应自检：在**实际观测到的高币局面**上，把 cd 打补丁 0→35 看标签掉多少")
    print("     （对照：数据里 cd==0且有闪电 vs cd>0 的标签均值差，见 analyze_softmax_s1.py §2c）")
    print("=" * 120)
    m90 = (dec["coins"] >= 90) & is_val
    for name in ("S1_0.05", "S1_0.1", "S2_0.05", "S2_0.1", "Vsur"):
        sub_idx = np.where(m90)[0]
        st0 = stats[sub_idx].copy()
        st35 = st0.copy()
        st35[:, CD_IDX] = 1.0
        d = models[name].predict(st0) - models[name].predict(st35)
        print(f"  {name:<8} n={sub_idx.size:5d} 标签(cd=0) − 标签(cd=35) = "
              f"mean {d.mean()*20:+.3f} HP, med {np.median(d)*20:+.3f} HP, >0 {100*np.mean(d>0):.1f}%")

    clean = {}
    for k, v in res.items():
        clean[k] = {}
        for kk, vv in v.items():
            if kk.startswith("_"):
                continue
            clean[k][kk] = vv
    (OUT / "coin_sweep_s1.json").write_text(json.dumps(
        {"xs": XS.tolist(), "n_pos": {k: int(v.size) for k, v in sub.items()},
         "models": clean, "threshold_kink": ths},
        ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
        encoding="utf-8")
    np.savez_compressed(OUT / "sweep_preds.npz",
                        **{f"pred_{k}": v for k, v in preds.items()},
                        xs=XS, pick=all_pick, mask_cd0=sub["cd==0"], mask_cd1=sub["cd>0"])
    print(f"\nwrote {OUT/'coin_sweep_s1.json'} and {OUT/'sweep_preds.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
