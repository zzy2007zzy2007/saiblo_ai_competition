# -*- coding: utf-8 -*-
"""Q(s, a_actual) vs V(s) 随金币的变化（10 币一组，coins < 150）。

动机（docs/plan_qnet_actual_vs_coins_20261105.md）：现役值网 V(s) 只吃局面、不吃动作；
Q 网 `QActionNet` 把 24 维动作多重集喂进输入、用**同一套 terminal 标签**回归 ⇒
`Q(s, a_actual)` 应该能读出"这个局面下实际那一手好不好"。本脚本把两条曲线画在同一张图上。

## 单位（关键）
* `label_terminal` ∈ [-1,1] = `clip((hp_self-hp_enemy)/20, ±1)` ⇒ 标签单位 = **V = HP/20**。
* Q 网是对同一批 terminal 标签做 MSE ⇒ Q 输出在 **V 单位**，`HP = 20 × Q`。
* 值网 value head 是裸线性（无 tanh），同样在 **V 单位**，`HP = 20 × V`。
* 脚本显式打印两者的 raw 范围并断言标签 ∈ [-1,1]；图上左轴 HP、右轴 V。

## 一次前向拿两个数
`out = model.encoder(board, stats)` → `V = out["value"]` + `state_emb`，
再 `Q = q_head(cat(state_emb, action_mlp(action)))`。encoder 冻结时这和 `QActionNet.forward`
逐位等价（脚本抽样断言 max|Δ| = 0）。

## 用法
    & $PY -u code/test_match/plot_qnet_actual_vs_coins.py
    # 可选：--xmax 150 --bin 10 --qnet ... --extra-qnet ... --no-plot
产物：
    docs/figures/qnet_actual_vs_coins_10bin.png    折线图
    docs/figures/qnet_actual_vs_coins_10bin.json   每箱均值 + 元信息
    stdout：markdown 表（md 报告的表由它抄过去）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "Ant-Game", ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SPARSE_N = 50          # 每箱少于这么多条 ⇒ 标"稀疏"
LIGHTNING_PRICE = 90   # 闪电价（橙虚线）


def _p(msg: str = "") -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- 前向

def load_models(ckpt: str, qnet: str, dev):
    """返回 (raw value_model, qnet_model)。`qnet` 里的 encoder 就是 `value_model` 的深拷贝。"""
    import torch
    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.az_intent.qnet_action import _load_qnet

    _, _, value_model = load_three_models(str(ckpt))
    value_model.to(dev).eval()
    qmodel = _load_qnet(str(ckpt), str(qnet), dev)
    return value_model, qmodel


def forward_V_Q(model, b, s, a, dev, bs, n, tag: str):
    """一遍扫全量：返回 (V, Q)，都是 V 单位（HP = 20×）。"""
    import torch

    V = np.zeros(n, dtype=np.float32)
    Q = np.zeros(n, dtype=np.float32)
    t0 = time.time()
    for i in range(0, n, bs):
        j = slice(i, min(i + bs, n))
        bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
        ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
        aa = torch.from_numpy(np.asarray(a[j], dtype=np.float32)).to(dev)
        with torch.no_grad():
            out = model.encoder(bb, ss)
            v = out["value"].squeeze(-1)
            q = model.q_head(torch.cat([out["state_emb"], model.action_mlp(aa)], dim=1)).squeeze(-1)
        V[j] = v.detach().cpu().numpy()
        Q[j] = q.detach().cpu().numpy()
        if (i // bs) % 20 == 0:
            _p(f"[fwd:{tag}] {j.stop:>7d}/{n}  ({time.time()-t0:.0f}s)")
    return V, Q


def verify_forward_equivalence(qmodel, b, s, a, dev, k: int = 512) -> float:
    """抽样验证 `encoder+head` 拼的和 `QActionNet.forward` 逐位一致。"""
    import torch

    idx = np.linspace(0, len(b) - 1, k).astype(np.int64)
    bb = torch.from_numpy(np.asarray(b[idx], dtype=np.float32)).to(dev)
    ss = torch.from_numpy(np.asarray(s[idx], dtype=np.float32)).to(dev)
    aa = torch.from_numpy(np.asarray(a[idx], dtype=np.float32)).to(dev)
    with torch.no_grad():
        q_split = qmodel.q_head(torch.cat(
            [qmodel.encoder(bb, ss)["state_emb"], qmodel.action_mlp(aa)], dim=1)).squeeze(-1)
        q_fwd = qmodel(bb, ss, aa)
    return float((q_split - q_fwd).abs().max())


# ----------------------------------------------------------------------------- 分箱

def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or x.std() < 1e-9 or y.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def bin_stats(coins: np.ndarray, V: np.ndarray, Q: np.ndarray, truth: np.ndarray,
              bin_width: int, xmax: int):
    """10 币一组（只保留 lo < xmax）→ 每箱均值 / SEM / 预测质量。"""
    lo = (coins // bin_width) * bin_width
    rows = []
    for e in range(0, int(lo.max()) + bin_width, bin_width):
        if e >= xmax:
            continue
        m = lo == e
        n = int(m.sum())
        if n == 0:
            continue
        v, q, t = V[m].astype(np.float64), Q[m].astype(np.float64), truth[m].astype(np.float64)
        rows.append({
            "lo": int(e), "hi": int(e + bin_width), "n": n,
            "V": float(v.mean()), "Q": float(q.mean()), "truth": float(t.mean()),
            "V_sem": float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            "Q_sem": float(q.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            "corr_V": _corr(v, t), "corr_Q": _corr(q, t),
            "rmse_V": float(np.sqrt(((v - t) ** 2).mean())),
            "rmse_Q": float(np.sqrt(((q - t) ** 2).mean())),
        })
    return rows


def md_table_values(rows, bin_width: int) -> None:
    _p("\n[表1] 10 币一组（值 = 箱内均值；HP = 20×V）；偏差 = 预测 − 真值")
    _p("| 金币区间 | n | V(s) HP | Q(s,a_actual) HP | 真值 HP | Q−V HP | 偏差 V | 偏差 Q |")
    _p("|---|---|---|---|---|---|---|---|")
    for r in rows:
        bold = r["lo"] <= LIGHTNING_PRICE < r["hi"]
        name = f"{r['lo']}-{r['hi']}"
        cells = [20 * r["V"], 20 * r["Q"], 20 * r["truth"],
                 20 * (r["Q"] - r["V"]), 20 * (r["V"] - r["truth"]), 20 * (r["Q"] - r["truth"])]
        cs = " | ".join(f"{c:+.2f}" for c in cells)
        if bold:
            name = f"**{name}**"
            cs = " | ".join(f"**{c:+.2f}**" for c in cells)
        _p(f"| {name} | {r['n']} | {cs} |")


def md_table_quality(rows) -> None:
    _p("\n[表2] 每箱「预测真值」的质量（HP 单位 RMSE，corr 对同箱全部行算）")
    _p("| 金币区间 | n | corr V | corr Q | RMSE V HP | RMSE Q HP | RMSE 改善 |")
    _p("|---|---|---|---|---|---|---|")
    for r in rows:
        name = f"**{r['lo']}-{r['hi']}**" if r["lo"] <= LIGHTNING_PRICE < r["hi"] else f"{r['lo']}-{r['hi']}"
        gain = 20 * (r["rmse_V"] - r["rmse_Q"])
        _p(f"| {name} | {r['n']} | {r['corr_V']:+.3f} | {r['corr_Q']:+.3f} | "
           f"{20*r['rmse_V']:.2f} | {20*r['rmse_Q']:.2f} | {gain:+.2f} |")


def print_summary(rows, V, Q, coins, truth, bin_width: int, xmax: int) -> dict:
    vals = np.array([r["V"] for r in rows])
    qals = np.array([r["Q"] for r in rows])
    trs = np.array([r["truth"] for r in rows])
    out = {}

    _p("\n[汇总] 全程 0-%d 币（按箱均值的首末两点算总斜率）" % xmax)
    for nm, arr in (("V(s)", vals), ("Q(s,a_actual)", qals), ("真值 label", trs)):
        out[f"slope_{nm}"] = float(20 * (arr[-1] - arr[0]) / max(rows[-1]["lo"] + bin_width / 2
                                                               - (rows[0]["lo"] + bin_width / 2), 1e-9) * 100)
        _p(f"  {nm:14s} 0-{bin_width} 均值 {20*arr[0]:+.2f} HP  →  {rows[-1]['lo']}-{rows[-1]['hi']} "
           f"{20*arr[-1]:+.2f} HP   总斜率 {out[f'slope_{nm}']:+.2f} HP/100币")

    idx = {r["lo"]: i for i, r in enumerate(rows)}
    if LIGHTNING_PRICE in idx:
        i = idx[LIGHTNING_PRICE]
        _p(f"\n[跨 {LIGHTNING_PRICE}]（{LIGHTNING_PRICE}-{LIGHTNING_PRICE+bin_width} 箱 − "
           f"{LIGHTNING_PRICE-bin_width}-{LIGHTNING_PRICE} 箱）")
        for nm, arr in (("V(s)", vals), ("Q(s,a_actual)", qals), ("真值 label", trs)):
            d = 20 * (arr[i] - arr[i - 1])
            out[f"jump90_{nm}"] = float(d)
            _p(f"  {nm:14s} {d:+.2f} HP")
        gap = 20 * (qals[i] - vals[i])
        out["gap90"] = float(gap)
        _p(f"  Q−V 在含 90 那一箱 = {gap:+.2f} HP")

    _p("\n[Q−V 差额随金币]（负 = Q 网给「实际这一手 + 局面」的分数低于只看局面的 V）")
    seg = {"0-50": (0, 50), "50-90": (50, 90), "90-150": (90, xmax)}
    v_mean = float(20 * V[coins < xmax].mean())
    q_mean = float(20 * Q[coins < xmax].mean())
    _p(f"  （全量 coins<{xmax} 均值：V={v_mean:+.2f} HP，Q={q_mean:+.2f} HP ⇒ 常数偏移 "
       f"{q_mean - v_mean:+.2f} HP；下面第三列扣掉这个常数偏移，只看**形状差**）")
    for nm, (a, b) in seg.items():
        m = (coins >= a) & (coins < b)
        if m.sum() == 0:
            continue
        vhp, qhp = float(20 * V[m].mean()), float(20 * Q[m].mean())
        dv = qhp - vhp
        out[f"gap_{nm}"] = dv
        out[f"gapc_{nm}"] = dv - (q_mean - v_mean)
        out[f"biasV_{nm}"] = vhp - float(20 * truth[m].mean())
        out[f"biasQ_{nm}"] = qhp - float(20 * truth[m].mean())
        _p(f"  {nm:>8} 币  n={int(m.sum()):>6d}   V={vhp:+6.2f}  Q={qhp:+6.2f}  Q−V={dv:+.2f}  "
           f"去常数后={out[f'gapc_{nm}']:+.2f}  |偏差| V={out[f'biasV_{nm}']:+.2f} Q={out[f'biasQ_{nm}']:+.2f} HP")

    m = coins < xmax
    out["corr_V_all"] = _corr(V[m].astype(np.float64), truth[m].astype(np.float64))
    out["corr_Q_all"] = _corr(Q[m].astype(np.float64), truth[m].astype(np.float64))
    out["rmse_V_all"] = float(20 * np.sqrt(((V[m].astype(np.float64) - truth[m]) ** 2).mean()))
    out["rmse_Q_all"] = float(20 * np.sqrt(((Q[m].astype(np.float64) - truth[m]) ** 2).mean()))
    _p(f"\n[全量 coins<{xmax}] corr(V,真值)={out['corr_V_all']:+.4f}  "
       f"corr(Q,真值)={out['corr_Q_all']:+.4f}   "
       f"RMSE V={out['rmse_V_all']:.2f} HP  Q={out['rmse_Q_all']:.2f} HP  "
       f"(改善 {out['rmse_V_all']-out['rmse_Q_all']:+.2f} HP)")
    return out


# ----------------------------------------------------------------------------- 画图

def plot(rows, out_png: Path, bin_width: int, xmax: int, meta: dict, extra: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 200

    xs = np.array([r["lo"] + bin_width / 2 for r in rows])
    v_hp = np.array([20 * r["V"] for r in rows])
    q_hp = np.array([20 * r["Q"] for r in rows])
    v_sem = np.array([20 * r["V_sem"] for r in rows])
    q_sem = np.array([20 * r["Q_sem"] for r in rows])

    # 纵轴自适应裁剪：按数据（含误差棒）定上下限
    lo_y = min((v_hp - v_sem).min(), (q_hp - q_sem).min())
    hi_y = max((v_hp + v_sem).max(), (q_hp + q_sem).max())
    pad = max(0.06 * (hi_y - lo_y), 0.6)
    ylim = (lo_y - pad, hi_y + pad)

    fig, (ax, axn) = plt.subplots(
        2, 1, figsize=(12.5, 8.0), sharex=True, layout="constrained",
        gridspec_kw=dict(height_ratios=[3.7, 1.0]))
    fig.get_layout_engine().set(h_pad=0.02)

    ax.errorbar(xs, v_hp, yerr=v_sem, color="#222222", lw=2.6, ls="-", marker="o", ms=5.5,
                capsize=3, elinewidth=1.0, label=f"V(s)  值网（只看局面）", zorder=4)
    ax.errorbar(xs, q_hp, yerr=q_sem, color="#1f77b4", lw=2.6, ls="-", marker="s", ms=5.0,
                capsize=3, elinewidth=1.0, label=f"Q(s, a_actual)   Q 网（局面+实际动作）", zorder=4)

    # 稀疏尾部阴影（本图 coins<150 内基本没有，留通用）
    sparse = [r for r in rows if r["n"] < SPARSE_N]
    if sparse:
        x0 = sparse[0]["lo"] - bin_width / 2
        for a_ in (ax, axn):
            a_.axvspan(x0, rows[-1]["hi"], color="#bbbbbb", alpha=0.18, lw=0, zorder=0)

    # 闪电价 90
    ax.axvline(LIGHTNING_PRICE, color="#e08a00", ls="--", lw=1.8, zorder=1)
    ann_y = ylim[1] - 0.10 * (ylim[1] - ylim[0])
    ax.annotate("闪电价 90", xy=(LIGHTNING_PRICE, ann_y), xytext=(LIGHTNING_PRICE + 8, ann_y),
                color="#b87200", fontsize=12, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color="#b87200", lw=1.2, shrinkA=2, shrinkB=2))
    axn.axvline(LIGHTNING_PRICE, color="#e08a00", ls="--", lw=1.8, zorder=1)

    ax.set_ylabel("值（HP）", fontsize=13)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MultipleLocator(2.0))
    sec = ax.secondary_yaxis("right", functions=(lambda h: h / 20.0, lambda v: v * 20.0))
    sec.set_ylabel("值（V 单位；HP = 20 × V）", fontsize=12)
    ax.grid(True, which="major", color="#dddddd", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=12, loc="upper left", framealpha=0.93)

    ttl = (f"Q(s, a_actual) 与 V(s) 随金币的变化（10 币一组，coins < {xmax}；纵轴 HP = 20×V）\n"
           f"Q 网 = qnet_terminal.pt（terminal 标签回归）｜值网 = posnet_A_k5_m32.pt 的 value_state"
           f"｜n={meta['n_decisions']} 决策点 / {meta['n_games']} 局")
    ax.set_title(ttl, fontsize=12.5, pad=10, loc="left")
    ax.text(0.005, 0.02, "观测分箱（混杂口径），只读形状与 Q vs V 的相对关系",
            transform=ax.transAxes, fontsize=10, color="#666666", ha="left", va="bottom")

    axn.bar(xs, [r["n"] for r in rows], width=bin_width * 0.78, color="#8a8a8a", alpha=0.85)
    axn.set_yscale("log")
    axn.set_ylabel("每箱决策数 n（log）", fontsize=11)
    axn.set_xlabel("金币（10 币一组，横轴取组中值）", fontsize=13)
    axn.grid(True, axis="y", which="major", color="#e5e5e5", lw=0.7)
    axn.set_axisbelow(True)
    axn.xaxis.set_major_locator(MultipleLocator(20))
    axn.set_xlim(-4, xmax + 2)
    for a_ in (ax, axn):
        for s_ in a_.spines.values():
            s_.set_color("#999999")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _p(f"\n[out] {out_png.relative_to(ROOT)}  ({out_png.stat().st_size/1024:.0f} KB)")


def plot_truth(rows, out_png: Path, bin_width: int, xmax: int, meta: dict) -> None:
    """补充图：V(s)、Q(s,a_actual) 与**真值**（每箱终局标签均值）三条线放一起。

    主图严格按需求只画两条线；这张补充图用来判"哪条更贴近真值"（§3 的读数）。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 200

    xs = np.array([r["lo"] + bin_width / 2 for r in rows])
    v_hp = np.array([20 * r["V"] for r in rows])
    q_hp = np.array([20 * r["Q"] for r in rows])
    t_hp = np.array([20 * r["truth"] for r in rows])
    lo_y = min(v_hp.min(), q_hp.min(), t_hp.min())
    hi_y = max(v_hp.max(), q_hp.max(), t_hp.max())
    pad = max(0.06 * (hi_y - lo_y), 0.6)

    fig, ax = plt.subplots(figsize=(12.5, 6.4), layout="constrained")
    ax.plot(xs, t_hp, color="#2ca02c", lw=2.2, ls="--", marker="D", ms=4.5,
            label="真值：该箱决策点的终局 HP 差均值", zorder=3)
    ax.plot(xs, v_hp, color="#222222", lw=2.4, marker="o", ms=5,
            label="V(s) 值网（只看局面）", zorder=4)
    ax.plot(xs, q_hp, color="#1f77b4", lw=2.4, marker="s", ms=4.5,
            label="Q(s, a_actual) Q 网（局面 + 实际动作）", zorder=4)
    ax.axvline(LIGHTNING_PRICE, color="#e08a00", ls="--", lw=1.8, zorder=1)
    ax.set_ylim(lo_y - pad, hi_y + pad)
    ax.yaxis.set_major_locator(MultipleLocator(2.0))
    ax.set_ylabel("值（HP = 20 × V）", fontsize=13)
    ax.set_xlabel("金币（10 币一组，横轴取组中值）", fontsize=13)
    ax.grid(True, color="#dddddd", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=11.5, loc="upper left", framealpha=0.93)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.set_xlim(-4, xmax + 2)
    ax.set_title(f"补充：V(s) / Q(s, a_actual) / 真值 三条线对比（10 币一组，coins < {xmax}）\n"
                 f"真值 = `label_terminal`（= clip(终局HP差/20,±1)）在该箱的均值；绿色虚线 = 真值",
                 fontsize=12.5, pad=10, loc="left")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _p(f"[out] {out_png.relative_to(ROOT)}  ({out_png.stat().st_size/1024:.0f} KB)")


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="training_history/qnet_action/cache")
    ap.add_argument("--ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--qnet", default="training_history/qnet_action/qnet_terminal.pt")
    ap.add_argument("--extra-qnet", default="training_history/qnet_action/qnet_terminal_unfreeze.pt",
                    help="稳健性对比用的第二个 Q 网（同 terminal 标签、解冻 encoder）；传 '' 关掉")
    ap.add_argument("--control-qnet", default="training_history/qnet_action/qnet_kgeo50.pt",
                    help="对照：与值网同标签族（kgeo τ50）但吃了动作的 Q 网 ⇒ 分离标签口径与动作通道；传 '' 关掉")
    ap.add_argument("--label", default="terminal")
    ap.add_argument("--bin", type=int, default=10)
    ap.add_argument("--xmax", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-png", default="docs/figures/qnet_actual_vs_coins_10bin.png")
    ap.add_argument("--out-json", default="docs/figures/qnet_actual_vs_coins_10bin.json")
    ap.add_argument("--truth-png", default="docs/figures/qnet_actual_vs_coins_10bin_truth.png",
                    help="补充图（V/Q/真值 三线）；传 '' 关掉")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--v-tanh", type=int, default=1,
                    help="1（默认）= 值网读数取 tanh(裸输出)（= 部署口径 az_selfplay.value_tanh=True，与 decisions.npz 的 V 一致）；"
                         "0 = 取裸输出（仅作对照，会突破 tag 的 ±1 量纲）")
    args = ap.parse_args()

    import torch
    from my_ai.az_intent.qnet_action import load_cache

    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    t_all = time.time()
    b, s, a, player, coins, cd, meta = load_cache(args.cache)
    counts = np.asarray(meta["counts"])
    N = int(counts.sum())
    coins = np.asarray(coins).astype(np.int64)
    truth = np.load(Path(args.cache) / f"label_{args.label}.npy").astype(np.float64)
    assert truth.shape == (N,), truth.shape
    _p(f"[data] cache={args.cache}  N={N}  {len(counts)} 局  board={tuple(b.shape[1:])}  "
       f"coins {coins.min()}..{coins.max()}  device={dev}")

    # ---- 单位检查：terminal 标签必须在 [-1,1]（= clip(HP差/20) ⇒ V 单位） ----
    _p(f"[unit] label_{args.label}: min {truth.min():+.4f} max {truth.max():+.4f} "
       f"std {truth.std():.4f} mean {truth.mean():+.4f}")
    if args.label == "terminal":
        assert truth.min() >= -1.0001 and truth.max() <= 1.0001, \
            "terminal 标签不在 [-1,1] ⇒ 尺度假设（HP = 20×标签）不成立，需重新核对单位"
        _p("[unit] ✓ terminal 标签 ∈ [-1,1] ⇒ 标签单位 = HP/20 = V；Q 网与值网输出均为 V 单位，×20 = HP")

    # ---- 值网 V(s)（独立加载，用来校验 Q 网内嵌 encoder 与它一致） ----
    value_model, qmodel = load_models(args.ckpt, args.qnet, dev)
    _p(f"[model] Q 网 {args.qnet}  state_dim={qmodel.state_dim}  train_encoder={qmodel.train_encoder}")

    idx = np.linspace(0, N - 1, 512).astype(np.int64)
    bb = torch.from_numpy(np.asarray(b[idx], dtype=np.float32)).to(dev)
    ss = torch.from_numpy(np.asarray(s[idx], dtype=np.float32)).to(dev)
    with torch.no_grad():
        V_ref = value_model(bb, ss)["value"].squeeze(-1).cpu().numpy()
        V_enc = qmodel.encoder(bb, ss)["value"].squeeze(-1).cpu().numpy()
    _p(f"[check] 独立值网 vs Q 网内嵌 encoder 的 V：max|Δ|={np.abs(V_ref-V_enc).max():.2e}"
       f"（>0 = encoder 被解冻训练过，V(s) 仍按独立值网读）")
    eq = verify_forward_equivalence(qmodel, b, s, a, dev, k=512)
    _p(f"[check] encoder+head 拼接 vs QActionNet.forward：max|Δ|={eq:.2e}")

    # ---- 主前向 ----
    V_raw, Q = forward_V_Q(qmodel, b, s, a, dev, args.batch_size, N, "primary")
    # ⚠ 单位对齐的关键一步：**部署里值网读数是 `value = tanh(裸输出)`**
    #   （`az_selfplay.make_three_net_fn` 的 `value_tanh=True` 默认；`extract_softmax_s1.py` 也是这么存 V 的）。
    #   值网 value head 是裸线性（无 tanh），但 terminal 标签被 clip 到 ±1 ⇒ 只有 tanh 后的读数和"HP/20"同尺度。
    #   Q 网部署不过 tanh（`QNetScorer.score_actions` 直接返回 q_head 输出）⇒ Q 用裸值。
    V = np.tanh(V_raw) if args.v_tanh else V_raw
    _p(f"[unit] 值网取数口径：{'值 = tanh(裸输出)（部署口径 az_selfplay.value_tanh=True）' if args.v_tanh else '值 = 裸输出（--v-tanh 0，仅对照）'}")
    _p(f"[range] V_raw  raw {V_raw.min():+.3f}..{V_raw.max():+.3f} std {V_raw.std():.3f}"
       f" → tanh 后 {np.tanh(V_raw).min():+.3f}..{np.tanh(V_raw).max():+.3f} std {np.tanh(V_raw).std():.3f}"
       f"（= decisions.npz 里的 V）")
    _p(f"[range] V(s) （出图用）{V.min():+.3f}..{V.max():+.3f} std {V.std():.3f}"
       f"  （HP {20*V.min():+.1f}..{20*V.max():+.1f}）")
    _p(f"[range] Q      raw {Q.min():+.3f}..{Q.max():+.3f} std {Q.std():.3f}"
       f"  （HP {20*Q.min():+.1f}..{20*Q.max():+.1f}；Q 不过 tanh，本身就是对 clip(±1) 标签的回归）")
    _p(f"[range] 真值 label raw {truth.min():+.3f}..{truth.max():+.3f} std {truth.std():.3f}")

    # ---- 交叉校验：和项目里已有的 V 读数（decisions.npz 的 V = tanh(裸输出)，行序与 cache 一致） ----
    _dec = ROOT / "training_history" / "rollout_softmax_s1_20261105" / "decisions.npz"
    if _dec.exists() and args.label == "terminal":
        _Vref = np.load(_dec)["V"]
        if _Vref.shape == (N,):
            _p(f"[check] V vs decisions.npz['V']：max|Δ|={np.abs(V-_Vref).max():.2e}  "
               f"corr={_corr(V.astype(np.float64), _Vref):+.6f}（行序一致 ⇒ 0 差才是完全一致）")

    # ---- 值网 V 更像哪一族标签（行为证据：给 md §5-3 的读数，不断言训练命令） ----
    _p("\n[label-fit] 同一批状态上 V(s) 与各标签臂的相关（判值网属于哪个「标签族」）")
    for nm in ("terminal", "kgeo50", "abs50", "relk50"):
        f = Path(args.cache) / f"label_{nm}.npy"
        if not f.exists():
            continue
        y = np.load(f).astype(np.float64)
        A = np.stack([y, np.ones_like(y)], axis=1)
        coef, *_ = np.linalg.lstsq(A, V.astype(np.float64), rcond=None)
        _p(f"  {nm:<9s} label std {y.std():.4f} | corr(V,label) {_corr(V.astype(np.float64), y):+.4f} "
           f"| V ≈ {coef[0]:.3f}×label {coef[1]:+.4f}")

    # ---- 稳健性 / 对照：另外两个 Q 网 ----
    # ① qnet_terminal_unfreeze：同标签、解冻 encoder（看结论对训练细节是否敏感）
    # ② qnet_kgeo50：与值网**同标签族**（kgeo τ50）、但吃了动作 ⇒ 分离"标签口径"与"动作通道"两个因素
    extra = {"models": []}
    for role, ck in (("unfreeze", args.extra_qnet), ("kgeo50", args.control_qnet)):
        if not ck:
            continue
        if not Path(ck).exists():
            _p(f"[extra:{role}] 跳过（找不到 {ck}）")
            continue
        try:
            _, qx = load_models(args.ckpt, ck, dev)
            _, Qx = forward_V_Q(qx, b, s, a, dev, args.batch_size, N, f"extra:{role}")
            m = coins < args.xmax
            rec = {
                "role": role, "ckpt": Path(ck).name,
                "corr_terminal": _corr(Qx[m].astype(np.float64), truth[m]),
                "rmse_terminal": float(20 * np.sqrt(((Qx[m] - truth[m]) ** 2).mean())),
                "corr_vs_primary": _corr(Qx.astype(np.float64), Q.astype(np.float64)),
                "seg_low": float(20 * Qx[coins < 50].mean()),
                "seg_high": float(20 * Qx[(coins >= 90) & (coins < args.xmax)].mean()),
            }
            extra["models"].append(rec)
            _p(f"[extra:{role}] {rec['ckpt']}: corr(·,terminal真值)={rec['corr_terminal']:+.4f}  "
               f"RMSE={rec['rmse_terminal']:.2f} HP  corr(·,Q_primary)={rec['corr_vs_primary']:+.4f}")
            del qx, Qx
        except Exception as e:  # noqa: BLE001
            _p(f"[extra:{role}] 失败 {ck}: {e}")

    # ---- 分箱 + 表 ----
    rows = bin_stats(coins, V, Q, truth, args.bin, args.xmax)
    _p(f"[bin] 非空箱 {len(rows)} 个：{rows[0]['lo']}-{rows[0]['hi']} .. {rows[-1]['lo']}-{rows[-1]['hi']}"
       f"（只保留 lo < {args.xmax}）")
    md_table_values(rows, args.bin)
    md_table_quality(rows)
    summ = print_summary(rows, V, Q, coins, truth, args.bin, args.xmax)

    # ---- 模型对照表（同一个 terminal 真值，coins<150 全量） ----
    _p("\n[模型对照] 同一批决策点、同一个 terminal 真值（coins<%d 全量 %d 行）"
       % (args.xmax, int((coins < args.xmax).sum())))
    _p("| 模型 | 训练标签 | corr(·, 终局真值) | RMSE (HP) | 0-50 币均值 HP | 90-150 币均值 HP |")
    _p("|---|---|---|---|---|---|")
    low = float(20 * V[coins < 50].mean())
    high = float(20 * V[(coins >= 90) & (coins < args.xmax)].mean())
    _p(f"| V(s) 值网 value_state | 非 terminal（行为贴 abs50/kgeo50，见 md §5-3） | "
       f"{summ['corr_V_all']:+.4f} | {summ['rmse_V_all']:.2f} | {low:+.2f} | {high:+.2f} |")
    _p(f"| Q(s,a_actual) {Path(args.qnet).name} | terminal | "
       f"{summ['corr_Q_all']:+.4f} | {summ['rmse_Q_all']:.2f} | "
       f"{float(20*Q[coins<50].mean()):+.2f} | "
       f"{float(20*Q[(coins>=90)&(coins<args.xmax)].mean()):+.2f} |")
    for rec in extra["models"]:
        _p(f"| Q(s,a_actual) {rec['ckpt']} | "
           f"{'terminal（解冻 encoder）' if rec['role'] == 'unfreeze' else 'kgeo τ50'} | "
           f"{rec['corr_terminal']:+.4f} | {rec['rmse_terminal']:.2f} | "
           f"{rec['seg_low']:+.2f} | {rec['seg_high']:+.2f} |")
    tl = float(20 * truth[coins < 50].mean())
    th = float(20 * truth[(coins >= 90) & (coins < args.xmax)].mean())
    _p(f"| *真值（终局 HP 差）* | — | 1.0000 | 0.00 | {tl:+.2f} | {th:+.2f} |")

    # ---- JSON ----
    FIG = ROOT
    out_json = FIG / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": {"cache": args.cache, "qnet": args.qnet, "ckpt": args.ckpt,
                   "label": args.label, "n_decisions": N, "n_games": int(len(counts))},
        "unit": "V（HP = 20 × V）；V(s) 与 Q(s,a_actual) 都已换算成 HP 出表出图",
        "bin": args.bin, "xmax": args.xmax, "sparse_n": SPARSE_N,
        "note": "观测分箱（按真实 coins 分箱求均值），混杂口径，只读形状与 Q vs V 的相对关系",
        "summary": summ, "extra": extra, "rows": rows,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    _p(f"[out] {out_json.relative_to(ROOT)}")

    # ---- 画图 ----
    if not args.no_plot:
        plot(rows, ROOT / args.out_png, args.bin, args.xmax,
             {"n_decisions": N, "n_games": int(len(counts))}, extra)
        if args.truth_png:
            plot_truth(rows, ROOT / args.truth_png, args.bin, args.xmax,
                       {"n_decisions": N, "n_games": int(len(counts))})

    _p(f"\n[done] {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
