"""小 MLP Q 网（**stats42 + action24 → Q**，不含 board CNN）：训练 + 读数（2026-11-15）。

## 动机
`docs/search_q_distill_20261114.md`（62efa188）证明「搜索 Q 能蒸馏」：`Q(s,a)` 在留出 20 局上
val R² = 0.952，但 **99.2% 方差在决策之间（局面）**，动作层只占 0.8%，Q 网学到其中的
**R²_内 = +0.198**；闪电候选 Q ≈ **+0.29**（真值 +0.30）。

现役能用的 `QActionNet` 的 encoder 是 **board CNN**（`posnet_A_k5_m32`）⇒ 在搜索里给每个动作打分
太慢。本脚本训一个**只吃 stats42 + action24** 的小 MLP（`66 → 128 → 128 → 1`，≈25k 参数），
标签用**搜索 Q**（`label_search` = dump `leaf_mean`），供给搜索的
「叶子值 `+= λ × Σ 路径动作 Q`」接入（`sparse_ucb.AZAI_QMLP_LEAF_K`）。

## 数据（复用 62efa188 的 cache，一个字节都不重建）
* `training_history/search_q_distill/cache/`：`action`(1.72M×24 u8) / `label_search` / `cand_dec` /
  `dec_game` / `dec_row` / `dec_can_light` / `dec_cd` …（布局见 62efa188 文末的表）；
* ⚠️ cache 里**没有 stats42**（只有冻结 encoder 的 `state_emb`）⇒ 用 `dec_game`/`dec_row` 回
  `training_history/collect_v3_full/az_selfplay_seed<seed>.npz` 的 `stats` 行**回填**，
  第一次落一份 `training_history/qmlp_leaf/stats42.npy`（(131248,42) f32），之后秒开。

## 口径（与 62efa188 逐项对齐，数字可以直接并排比）
* 切分：**按局**留出 20 局（`_split_games(d, 20, seed=0)`，与那一格的 `--val-games 20 --seed 0` 一致）；
* 指标：`metrics` / `decomp_metrics`（决策内 R²_内）/ `within_decision_stats`（决策内 ρ / top-1）/
  `_per_game_r2` 全部**import 那一格的实现**（`build_search_q_cache.py`），保证同口径；
* 按动作分组的 Q、闪电专读（含反事实 `Q(s, onehot(类))`）照它的 §4/§5；
* **并排对照大 CNN 臂**（`model_q_search.pt` + `state_emb`）：同口径读数 + 24 类反事实 Q 的相关性
  ⇒ 回答「小 MLP 和大 CNN 学到的动作层是不是接近」。

## 用法
    PY=D:/anaconda3/envs/pytorch-gpu/python.exe
    $PY -u code/my_ai/az_intent/train_qmlp_leaf.py --train --probe            # 主臂（search）
    $PY -u code/my_ai/az_intent/train_qmlp_leaf.py --train --probe --also-center   # + 决策内离差诊断臂

产物：`training_history/qmlp_leaf/`（ckpt / results.json / stats42.npy / probe.json，不入库）；
部署用 ckpt 拷进 `checkpoints/qmlp_leaf_stats42_search.pt`（登记 `docs/checkpoints.md`）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from my_ai.az_intent import build_search_q_cache as B          # noqa: E402  口径来源
from my_ai.az_intent.qmlp_leaf import (                        # noqa: E402
    DEFAULT_HIDDEN, HOLD, N_CLASS, STATS_DIM, QMlpLeafNet, action_vec,
)

OUT = _REPO / "training_history" / "qmlp_leaf"
STATS_NPY = OUT / "stats42.npy"
DATA = B.DATA
GROUPS = B.GROUPS
CLASS_NAME = B.CLASS_NAME
LIGHTNING = B.LIGHTNING
BUILD = B.BUILD


def log(msg: str) -> None:
    print(msg, flush=True)


# ═══════════════════════════════════════════════════════════════ 数据
def load_stats42(d, meta) -> np.ndarray:
    """决策级 (n_dec,42) f32 stats（player 视角）—— 从 collect_v3_full 的 npz 回填，落一份缓存。"""
    if STATS_NPY.exists():
        S = np.load(STATS_NPY)
        if S.shape == (len(d["dec_game"]), STATS_DIM):
            return np.asarray(S, dtype=np.float32)
        log(f"[stats] ⚠️ 缓存形状 {S.shape} 不符，重建")
    gd = np.asarray(d["dec_game"])
    row = np.asarray(d["dec_row"])
    seeds = [str(s) for s in np.asarray(meta["seeds"])]
    S = np.zeros((len(gd), STATS_DIM), dtype=np.float32)
    t0 = time.time()
    for gi in sorted({int(x) for x in gd}):
        sel = np.nonzero(gd == gi)[0]
        z = np.load(DATA / f"az_selfplay_seed{seeds[gi]}.npz")
        st = np.asarray(z["stats"], dtype=np.float32)
        S[sel] = st[row[sel]]
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(STATS_NPY, S)
    log(f"[stats] 回填 {S.shape} 来自 {len(set(int(x) for x in gd))} 局 "
        f"({time.time() - t0:.0f}s) → {STATS_NPY}")
    return S


def center_label(y: np.ndarray, cand_dec: np.ndarray) -> np.ndarray:
    """`q − mean_d(q)`（决策内离差 = 纯动作项；62efa188 §8.3 建议的标签，本脚本当**诊断臂**）。"""
    D = int(cand_dec.max()) + 2
    cnt = np.bincount(cand_dec, minlength=D).astype(np.float64)
    s = np.bincount(cand_dec, weights=np.asarray(y, np.float64), minlength=D)
    return (np.asarray(y, np.float64) - (s / np.maximum(cnt, 1))[cand_dec]).astype(np.float32)


def _batch(d, S, j, dev):
    import torch
    a = np.asarray(d["action"][j], dtype=np.float32)
    st = np.asarray(S[np.asarray(d["cand_dec"])[j]], dtype=np.float32)
    return (torch.from_numpy(st).to(dev, non_blocking=True),
            torch.from_numpy(a).to(dev, non_blocking=True))


def predict(d, S, model, idx, dev, bs: int = 8192) -> np.ndarray:
    import torch
    model.eval()
    out = np.empty(len(idx), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            st, a = _batch(d, S, j, dev)
            out[i:i + len(j)] = model(st, a).cpu().numpy()
    return out


# ═══════════════════════════════════════════════════════════════ 训练
def train(args, d, S, y_all, tr_idx, va_idx, tag: str):
    import torch
    import torch.nn as nn

    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    model = QMlpLeafNet(STATS_DIM, N_CLASS, args.hidden).to(dev)
    # z-score：**只在 train 局**上算（避免留出局泄漏），写进 buffer ⇒ 部署逐位一致
    dec_tr = np.unique(np.asarray(d["cand_dec"])[tr_idx])
    mean = np.asarray(S[dec_tr], np.float64).mean(0).astype(np.float32)
    std = np.asarray(S[dec_tr], np.float64).std(0).astype(np.float32)
    n_zero = int((std < 1e-6).sum())
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    model.set_norm(mean, std)
    log(f"[train:{tag}] device={dev} 参数 {model.n_params:,}  结构="
        f"{STATS_DIM + N_CLASS}→{args.hidden}→{args.hidden}→1  "
        f"stats 常数列 {n_zero} 个（std 置 1）")
    log(f"[train:{tag}] 标签 mean={np.nanmean(y_all):+.5f} std={np.nanstd(y_all):.5f}  "
        f"train 候选 {len(tr_idx):,} / val 候选 {len(va_idx):,}")

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    base = B.metrics(predict(d, S, model, va_idx, dev), y_all[va_idx])
    log(f"[train:{tag}] **训练前** val MSE={base['mse']:.5f} R²={base['r2']:+.4f}")

    best = (base["mse"], -1, "init")
    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(tr_idx))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            j = tr_idx[order[i:i + args.batch_size]]
            st, a = _batch(d, S, j, dev)
            v = torch.from_numpy(np.asarray(y_all[j], dtype=np.float32)).to(dev)
            loss = nn.functional.mse_loss(model(st, a), v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        pv = predict(d, S, model, va_idx, dev)
        rv = B.metrics(pv, y_all[va_idx])
        flag = ""
        if rv["mse"] < best[0]:
            best = (rv["mse"], ep, "val")
            flag = "  <- 保存"
        hist.append({"epoch": ep, "train_mse": tot / max(nb, 1), **rv})
        log(f"[train:{tag}] epoch {ep:2d}/{args.epochs} train MSE={tot / max(nb, 1):.5f} | "
            f"val MSE={rv['mse']:.5f} R²={rv['r2']:+.4f} r={rv['corr']:+.3f} "
            f"pred_std={rv['pred_std']:.4f} ({time.time() - t0:.1f}s){flag}")
    pred = predict(d, S, model, va_idx, dev)
    return model, pred, best, hist


# ═══════════════════════════════════════════════════════════════ 读数
def _counterfactual(model, S, dec_idx, dev, classes=None):
    """对每个决策的 stats 算 `Q(s, onehot(类))`（(n_dec, k)）；部署侧用的是同一份 stats42。"""
    import torch
    classes = list(range(N_CLASS)) if classes is None else list(classes)
    A = np.zeros((len(classes), N_CLASS), dtype=np.float32)
    for i, c in enumerate(classes):
        A[i, c] = 1.0
    at = torch.from_numpy(A).to(dev)
    out = np.empty((len(dec_idx), len(classes)), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(dec_idx), 4096):
            sl = dec_idx[i:i + 4096]
            st = torch.from_numpy(np.asarray(S[sl], dtype=np.float32)).to(dev)
            st = st.repeat_interleave(len(classes), 0)
            q = model(st, at.repeat(len(sl), 1)).cpu().numpy().reshape(len(sl), len(classes))
            out[i:i + len(sl)] = q
    return out, classes


def _group_table(A_idx, y, pred) -> dict:
    out = {}
    for name, chans in GROUPS.items():
        m = np.zeros(len(y), dtype=bool)
        for c in chans:
            m |= (A_idx[:, c] > 0)
        if not m.any():
            out[name] = {"n": 0}
            continue
        out[name] = {"n": int(m.sum()), "label": float(np.mean(y[m])),
                     "pred": float(np.mean(pred[m])),
                     "delta": float(np.mean(pred[m]) - np.mean(y[m]))}
    return out


def probe(args, d, S, model, pred_va, va_idx, y_all, tag: str) -> dict:
    import torch
    meta = d["meta"]
    A = np.asarray(d["action"])
    cand_dec = np.asarray(d["cand_dec"])
    gd = np.asarray(d["dec_game"])
    cd_light = np.asarray(d["dec_cd"])
    can_light = np.asarray(d["dec_can_light"]) > 0
    val_set = B._split_games(d, args.val_games, args.seed)
    vdec_mask = np.isin(gd, list(val_set))
    vdec_idx = np.nonzero(vdec_mask)[0]
    y = np.asarray(y_all, dtype=np.float64)[va_idx]
    A_va = A[va_idx]
    groups = gd[cand_dec[va_idx]]

    log("\n" + "=" * 92)
    log(f"§1 小 MLP（stats42+action24）在留出 {len(val_set)} 局上的解释力  [tag={tag}]")
    log("=" * 92)
    m = B.metrics(pred_va, y)
    pg = B._per_game_r2(pred_va, y, groups)
    se = float(pg.std(ddof=1) / np.sqrt(max(len(pg), 1))) if len(pg) > 1 else float("nan")
    dec = B.decomp_metrics(pred_va, y, cand_dec[va_idx])
    log(f"  val MSE={m['mse']:.5f}  R²={m['r2']:+.4f}  r={m['corr']:+.3f}  "
        f"pred_std={m['pred_std']:.4f} / tgt_std={m['tgt_std']:.4f}  "
        f"逐局 R²={pg.mean():+.3f}±{se:.3f}（正 {int((pg > 0).sum())}/{len(pg)}）")
    log(f"  决策内 R²_内={dec['r2_within']:+.4f}  MSE_间={dec['mse_between']:.5f} "
        f"MSE_内={dec['mse_within']:.5f}  决策内方差占比={dec['within_share'] * 100:.1f}%")
    wd = B.within_decision_stats(y_all, pred_va, va_idx, cand_dec, vdec_mask, action=A)
    log(f"  决策内 ρ={wd['rho_mean']:+.3f}（ρ>0 {wd['rho_pos_frac'] * 100:.0f}%）  "
        f"top-1 命中={wd['top1_hit'] * 100:.1f}%（随机 {wd['rand_top1'] * 100:.1f}%）  "
        f"有闪电决策 {wd['top1_hit_light_dec'] * 100:.1f}% / 无闪电决策 "
        f"{wd['top1_hit_nolight_dec'] * 100:.1f}%")
    log(f"  决策内 std：标签 {wd['std_label']:.4f} → 预测 {wd['std_pred']:.4f}")

    log("\n" + "=" * 92)
    log("§2 按动作分组的 Q（留出局；动作组 = 候选 bundle 含该类）")
    log("=" * 92)
    gt = _group_table(A_va, y, pred_va)
    log(f"  {'动作组':<16} {'n':>7} {'E[标签]':>9} {'E[预测]':>9} {'Δ(预测−真值)':>13}")
    for name, r in gt.items():
        if not r.get("n"):
            log(f"  {name:<16} {0:>7} {'—':>9} {'—':>9} {'—':>13}")
            continue
        log(f"  {name:<16} {r['n']:>7} {r['label']:>+9.4f} {r['pred']:>+9.4f} "
            f"{r['delta']:>+13.4f}")

    # ── 闪电专读（62efa188 §5 口径）─────────────────────────────────────────
    log("\n" + "=" * 92)
    log("§3 闪电专读（留出局）：真值 vs 预测 vs 反事实")
    log("=" * 92)
    is_l = A_va[:, LIGHTNING] > 0
    lit = {"n": int(is_l.sum())}
    if is_l.any():
        lit["label"] = float(y[is_l].mean())
        lit["pred"] = float(pred_va[is_l].mean())
        lit["median_label"] = float(np.median(y[is_l]))
    cf, cls = _counterfactual(model, S, vdec_idx, args.device if args.device != "auto"
                              else ("cuda" if torch.cuda.is_available() else "cpu"))
    i_l, i_h, i_b = cls.index(LIGHTNING), cls.index(HOLD), cls.index(BUILD)
    d_can = can_light[vdec_idx]
    log(f"  全部闪电候选 n={lit['n']}：E[标签]={lit.get('label', float('nan')):+.4f}  "
        f"E[预测]={lit.get('pred', float('nan')):+.4f}  median(标签)="
        f"{lit.get('median_label', float('nan')):+.4f}")
    log(f"  反事实 Q(s, onehot(类)) 在 {len(vdec_idx):,} 个留出决策上的均值：")
    for nm, i in (("闪电", i_l), ("HOLD", i_h), ("建塔", i_b), ("降级", cls.index(16)),
                  ("升级(1/5/9/13)", None)):
        if i is None:
            cols = [cls.index(c) for c in (1, 5, 9, 13) if c in cls]
            v = float(cf[:, cols].mean()) if cols else float("nan")
        else:
            v = float(cf[:, i].mean())
        log(f"    {nm:<14} {v:+.4f}")
    log(f"  决策内「闪电 > HOLD」= {float((cf[:, i_l] > cf[:, i_h]).mean()) * 100:.1f}%  "
        f"「闪电 > 建塔」= {float((cf[:, i_l] > cf[:, i_b]).mean()) * 100:.1f}%  "
        f"（可放闪电的 {int(d_can.sum()):,} 个决策上分别是 "
        f"{float((cf[d_can, i_l] > cf[d_can, i_h]).mean()) * 100:.1f}% / "
        f"{float((cf[d_can, i_l] > cf[d_can, i_b]).mean()) * 100:.1f}%）")
    # 「闪电 − 同批非闪电」真值 vs 「闪电 − HOLD」反事实（62efa188 §5 的幅度对比）
    if is_l.any() and (~is_l).any():
        log(f"  真值「闪电候选 − 同批非闪电候选」= {float(y[is_l].mean() - y[~is_l].mean()):+.4f}；"
            f"反事实「闪电 − HOLD」= {float((cf[:, i_l] - cf[:, i_h]).mean()):+.4f}")

    log("\n" + "=" * 92)
    log("§4 24 类反事实 Q（留出决策均值）—— 动作层的直接读数")
    log("=" * 92)
    cf_tbl = {CLASS_NAME.get(c, f"类{c}"): float(cf[:, i].mean()) for i, c in enumerate(cls)}
    for nm, v in sorted(cf_tbl.items(), key=lambda kv: -kv[1]):
        log(f"  {nm:<16} {v:+.4f}")

    # ── 路径和的量级（A/B 的 λ 该取多大）────────────────────────────────────
    log("\n" + "=" * 92)
    log("§5 路径和量级（`leaf_v += λ × Σ Q` 的 λ 标定）")
    log("=" * 92)
    q_mean_act = float(pred_va.mean())
    per_dec_std = float(pd_std(pred_va, cand_dec[va_idx]))
    log(f"  实际候选上的 E[Q]={q_mean_act:+.4f} ⇒ 3 个 root_player 动作的路径和均值 ≈ "
        f"{3 * q_mean_act:+.4f}（**同一决策下所有候选共享的常数偏置**）")
    log(f"  决策内 Q 的 std（= 真正改变候选排序的部分）≈ {per_dec_std:.4f} ⇒ λ×它 = "
        f"λ={0.1}: {0.1 * per_dec_std:+.4f} / λ={0.2}: {0.2 * per_dec_std:+.4f}（值网单位，"
        f"×20 = HP 量级见下）")
    log(f"  λ=0.1 时叶子值平均上移 {0.1 * 3 * q_mean_act:+.4f}（≈"
        f"{0.1 * 3 * q_mean_act * 20:+.2f} HP 的等价）")

    out = {"tag": tag, "m": m, "decomp": dec, "within": wd, "groups": gt,
           "lightning": lit, "counterfactual": cf_tbl, "per_game_r2": {
               "mean": float(pg.mean()), "se": se, "pos": int((pg > 0).sum()), "n": len(pg)},
           "path_scale": {"q_mean": q_mean_act, "within_std": per_dec_std,
                          "path_sum_mean": 3 * q_mean_act}}
    return out


def pd_std(pred: np.ndarray, cd: np.ndarray) -> float:
    """决策内 std 的均值（只算候选 ≥2 的决策）。"""
    order = np.argsort(cd, kind="stable")
    cuts = np.nonzero(np.diff(cd[order]) != 0)[0] + 1
    vals = [float(pred[b].std()) for b in np.split(order, cuts) if len(b) >= 2]
    return float(np.mean(vals)) if vals else float("nan")


def cnn_reference(args, d, va_idx, y_all) -> dict:
    """把**大 CNN 臂**（`model_q_search.pt`：state_emb ⊕ action_mlp）的同口径读数再算一遍。"""
    import torch
    p = B.OUT / "results.json"
    if not p.exists():
        log("[cnn] 没有 results.json（62efa188 的臂没跑过？）⇒ 跳过对照")
        return {}
    res = json.loads(p.read_text(encoding="utf-8"))
    if "q_search" not in res:
        return {}
    pn = B.OUT / "pred_q_search.npz"
    if not pn.exists():
        return {}
    z = np.load(pn)
    idx, pred = z["idx"], z["pred"]
    if len(idx) != len(va_idx) or not np.array_equal(np.sort(idx), np.sort(va_idx)):
        log("[cnn] ⚠️ pred_q_search.npz 的留出下标与本脚本不一致 ⇒ 对照不可比，跳过")
        return {}
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    cand_dec = np.asarray(d["cand_dec"])
    gd = np.asarray(d["dec_game"])
    val_set = B._split_games(d, args.val_games, args.seed)
    vdec_mask = np.isin(gd, list(val_set))
    vdec_idx = np.nonzero(vdec_mask)[0]
    SD = int(d["meta"]["state_dim"])
    model = B.make_model("q", SD, dev)
    sd = torch.load(B.OUT / "model_q_search.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd["state_dict"])
    model.to(dev).eval()
    A = np.asarray(d["action"])
    y = np.asarray(y_all, np.float64)[va_idx]
    wd = B.within_decision_stats(y_all, np.asarray(pred, np.float64), va_idx, cand_dec,
                                 vdec_mask, action=A)
    dec = B.decomp_metrics(np.asarray(pred, np.float64), y, cand_dec[va_idx])
    m = B.metrics(np.asarray(pred, np.float64), y)
    # 24 类反事实：state_emb 每决策一份
    emb = np.asarray(d["state_emb"][vdec_idx], np.float32)
    onehot = np.eye(N_CLASS, dtype=np.float32)
    cf_out = np.empty((len(vdec_idx), N_CLASS), np.float64)
    with torch.no_grad():
        at = torch.from_numpy(onehot).to(dev)
        for i in range(0, len(vdec_idx), 2048):
            sl = slice(i, i + 2048)
            e = torch.from_numpy(emb[sl]).to(dev)
            e = e.repeat_interleave(N_CLASS, 0)
            q = model(e, at.repeat(e.shape[0] // N_CLASS, 1)).cpu().numpy()
            cf_out[sl] = q.reshape(-1, N_CLASS)
    return {"m": m, "decomp": dec, "within": wd,
            "counterfactual": {CLASS_NAME.get(c, f"类{c}"): float(cf_out[:, c].mean())
                               for c in range(N_CLASS)},
            "r2_within": dec["r2_within"], "n_par": int(sd.get("n_par", 0))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--also-center", action="store_true",
                    help="额外训一条「决策内离差」诊断臂（q − mean_d(q)），只报 R²_内，不部署")
    ap.add_argument("--label", default="search", choices=["search", "s1", "score"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    ap.add_argument("--val-games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if not (a.train or a.probe):
        a.train = a.probe = True

    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    d = B.load_cache()
    meta = d["meta"]
    S = load_stats42(d, meta)
    y_all = B.expand_label(d, a.label)
    val_set = B._split_games(d, a.val_games, a.seed)
    vm = B._cand_mask(d, val_set)
    ok = ~np.isnan(y_all)
    all_idx = np.arange(len(y_all))
    tr_idx = all_idx[~vm & ok]
    va_idx = all_idx[vm & ok]
    log(f"[qmlp] cache 候选 {len(y_all):,}  留出 {len(val_set)} 局 / {len(va_idx):,} 候选  "
        f"train {len(tr_idx):,}")

    res_path = OUT / "results.json"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    tag = f"qmlp_{STATS_DIM}+{N_CLASS}_{a.label}"
    out = {}
    if a.train:
        model, pred, best, hist = train(a, d, S, y_all, tr_idx, va_idx, tag)
        torch.save({"state_dict": model.state_dict(), "stats_dim": STATS_DIM,
                    "action_dim": N_CLASS, "hidden": a.hidden, "label": a.label,
                    "stats_mean": model.stats_mean.cpu().numpy(),
                    "stats_std": model.stats_std.cpu().numpy(),
                    "epoch": int(best[1]), "val_mse": float(best[0]),
                    "val_r2": float(B.metrics(pred, y_all[va_idx])["r2"]),
                    "n_params": model.n_params,
                    "cache": "training_history/search_q_distill/cache",
                    "note": "stats42+action24 → 128 → 128 → 1；标签=搜索 Q(leaf_mean)"},
                   OUT / f"model_{tag}.pt")
        np.savez_compressed(OUT / f"pred_{tag}.npz", idx=va_idx, pred=pred,
                            tgt=y_all[va_idx])
        res[tag] = {"n_params": model.n_params, "best_epoch": int(best[1]),
                    "val_mse": float(best[0]),
                    "r2": B.metrics(pred, y_all[va_idx])["r2"], "hist": hist}
        res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"[qmlp] → {OUT / f'model_{tag}.pt'}（best epoch {best[1]}）")
        out["val"] = res[tag]
    else:
        model = None
        pred = None
    if a.probe:
        ck = OUT / f"model_{tag}.pt"
        if model is None:
            if not ck.exists():
                log(f"[qmlp] !! {ck} 不存在，先 --train")
                return 2
            model = QMlpLeafNet(STATS_DIM, N_CLASS, a.hidden)
            sd = torch.load(ck, map_location="cpu", weights_only=False)
            model.load_state_dict(sd["state_dict"])
            model.eval()
            pred = predict(d, S, model, va_idx, a.device if a.device != "auto"
                           else ("cuda" if torch.cuda.is_available() else "cpu"))
        pj = probe(a, d, S, model, pred, va_idx, y_all, tag)
        cnn = cnn_reference(a, d, va_idx, y_all)
        if cnn:
            log("\n" + "=" * 92)
            log("§6 与大 CNN 臂（state_emb ⊕ action_mlp，62efa188 的 `q_search`）并排")
            log("=" * 92)
            log(f"  {'读数':<24} {'小 MLP':>12} {'大 CNN':>12}")
            rows = [("val R²", pj["m"]["r2"], cnn["m"]["r2"]),
                    ("决策内 R²_内", pj["decomp"]["r2_within"], cnn["decomp"]["r2_within"]),
                    ("决策内 ρ", pj["within"]["rho_mean"], cnn["within"]["rho_mean"]),
                    ("top-1 命中", pj["within"]["top1_hit"], cnn["within"]["top1_hit"]),
                    ("无闪电决策 top-1", pj["within"]["top1_hit_nolight_dec"],
                     cnn["within"]["top1_hit_nolight_dec"]),
                    ("pred_std", pj["m"]["pred_std"], cnn["m"]["pred_std"])]
            for nm, x, yv in rows:
                log(f"  {nm:<24} {x:>12.4f} {yv:>12.4f}")
            names = list(pj["counterfactual"])
            a1 = np.asarray([pj["counterfactual"][n] for n in names])
            a2 = np.asarray([cnn["counterfactual"][n] for n in names])
            log(f"  24 类反事实 Q 的形状相关：r={float(np.corrcoef(a1, a2)[0, 1]):+.3f}  "
                f"mean|Δ|={float(np.mean(np.abs(a1 - a2))):.4f}")
            log(f"  {'动作类':<16} {'小 MLP':>10} {'大 CNN':>10} {'Δ':>9}")
            for i, n in sorted(enumerate(names), key=lambda kv: -a1[kv[0]]):
                log(f"  {n:<16} {a1[i]:>+10.4f} {a2[i]:>+10.4f} {a1[i] - a2[i]:>+9.4f}")
            pj["cnn"] = cnn
        (OUT / "probe.json").write_text(json.dumps(pj, ensure_ascii=False, indent=1,
                                                   default=float), encoding="utf-8")
        log(f"\n[qmlp] probe → {OUT / 'probe.json'}")

    if a.train and a.also_center:
        log("\n" + "#" * 92)
        log("# 诊断臂：决策内离差标签（q − mean_d(q)）—— 62efa188 §8.3 建议的「纯动作项」")
        log("#" * 92)
        yc = center_label(y_all, np.asarray(d["cand_dec"]))
        m2, p2, best2, _ = train(a, d, S, yc, tr_idx, va_idx, tag + "_center")
        dec2 = B.decomp_metrics(p2, yc[va_idx], np.asarray(d["cand_dec"])[va_idx])
        r2w_main = B.decomp_metrics(pred, y_all[va_idx],
                                    np.asarray(d["cand_dec"])[va_idx])["r2_within"]
        log(f"[center] val MSE={best2[0]:.6f} @ep{best2[1]}  R²_内={dec2['r2_within']:+.4f}  "
            f"（对照：主臂在原始标签上 R²_内={r2w_main:+.4f}）")
        res[f"{tag}_center"] = {"best_epoch": int(best2[1]), "val_mse": float(best2[0]),
                                "r2_within": float(dec2["r2_within"]),
                                "note": "诊断臂（决策内离差标签），不部署"}
        res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        torch.save({"state_dict": m2.state_dict(), "stats_dim": STATS_DIM,
                    "action_dim": N_CLASS, "hidden": a.hidden, "label": a.label + "_center"},
                   OUT / f"model_{tag}_center.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
