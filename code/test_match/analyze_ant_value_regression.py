"""用 dump 回归出"值网对各特征的实际权重"，再算"蚂蚁价值要放大多少"（2026-11-08）。

目的：用户想**手调蚂蚁价值**（像 `AZAI_LEAF_COIN_ALPHA` 手调金币那样），但先别拍脑袋 ——
用 dump 里"每个叶子处的局面摘要 + leaf_v"回归出当前值网的实际斜率，再算目标 α。

数据：`training_history/logs/_salvage_dump`（1 整局、needy 过滤、每个节点/叶子都带
`ants/ahp/tow/hp/coins/cd/r`，416 个决策、约 17 万个叶子）。

两件事：
1. **组内（决策内）固定效应回归**：对每个决策做去均值，再 OLS 拟合
   `leaf_v ≈ w_d_ants·敌方蚁数 + w_d_ahp·敌方蚁血 + w_o_ants·我方蚁数 + w_hp·我方基地血
            + w_ehp·敌方基地血 + w_coins·我方金币 + w_ecoins·敌方金币 + w_tow·我方塔 + w_etow·敌方塔`
   （决策内去均值 ⇒ 等价于"同一决策里，某特征多 1 单位，leaf_v 高多少"，
     这正是配对比较用的那个尺度，避免跨局面混杂）。
2. **α 扫描**：给定 A−B / A−C 的叶子特征差（配对均值），预测
   `Δleaf_v(α) = w·Δ + (α−1)·(w_d_ants·Δ敌蚁数 + w_d_ahp·Δ敌蚁总血)`，
   找出让 A−B ≥ +0.05（能压过拆塔 −0.035）的最小 α；并给出"α 太大会刷杀蚁"的上界。

用法：
    python code/test_match/analyze_ant_value_regression.py \
        --dump training_history/logs/_salvage_dump --json training_history/logs/_ant_value.json
"""
from __future__ import annotations

import argparse
import json
import statistics as STATS
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402

LIGHT_OP, DOWN_OP = 21, 13

FEATS = ["d_ants", "d_ahp", "o_ants", "o_ahp", "hp", "ehp", "coins", "ecoins", "tow", "etow"]
FEAT_CN = {
    "d_ants": "敌方蚂蚁数", "d_ahp": "敌方蚂蚁总血", "o_ants": "我方蚂蚁数", "o_ahp": "我方蚂蚁总血",
    "hp": "我方基地血", "ehp": "敌方基地血", "coins": "我方金币", "ecoins": "敌方金币",
    "tow": "我方塔数", "etow": "敌方塔数",
}


def _norm(inf):
    if not inf:
        return None

    def pick(*ks):
        for k in ks:
            if k in inf:
                return inf[k]
        return None

    ants, ahp = pick("ants"), pick("ahp", "ant_hp")
    tow, hp = pick("tow", "towers"), pick("hp", "base_hp")
    coins = pick("coins")
    if None in (ants, ahp, tow, hp, coins):
        return None
    return {"ants": ants, "ahp": ahp, "tow": tow, "hp": hp, "coins": coins}


def load(dump: Path):
    """→ [(did, player, group, feats_dict, leaf_v)]"""
    files = sorted(dump.glob("*.jsonl")) if dump.is_dir() else [dump]
    rows = []
    did = 0
    for f in files:
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") != "decision":
                continue
            tree = None
            for c in (d.get("cands") or []):
                if c.get("tree"):
                    tree = c["tree"]
                    break
            if not tree:
                continue
            p = int(d.get("player", -1))
            if p not in (0, 1):
                continue
            in_edge = {}
            for e in (tree.get("edges") or []):
                if e.get("child") is not None:
                    in_edge[int(e["child"])] = e
            did += 1
            for lf in (tree.get("leaves") or []):
                info = _norm(lf.get("info") or {})
                lv = lf.get("leaf_v")
                if info is None or lv is None:
                    continue
                nid, path, cur, guard = int(lf.get("node", -1)), [], int(lf.get("node", -1)), 0
                while cur in in_edge and guard < 64:
                    e = in_edge[cur]
                    path.append(e)
                    cur = int(e["parent"])
                    guard += 1
                if cur != 0 or not path:
                    continue
                cand_ops = [int(x[0]) for x in (path[-1].get("op") or [])]
                sub_ops = [int(x[0]) for e in path[:-1] for x in (e.get("op") or [])]
                is_down = DOWN_OP in cand_ops
                g = ("A" if LIGHT_OP in sub_ops else "B") if is_down else "C"
                q = 1 - p
                rows.append((did, p, g, {
                    "d_ants": info["ants"][q], "d_ahp": info["ahp"][q],
                    "o_ants": info["ants"][p], "o_ahp": info["ahp"][p],
                    "hp": info["hp"][p], "ehp": info["hp"][q],
                    "coins": info["coins"][p], "ecoins": info["coins"][q],
                    "tow": info["tow"][p], "etow": info["tow"][q],
                }, float(lv)))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="training_history/logs/_salvage_dump")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    p = Path(a.dump)
    p = p if p.is_absolute() else (REPO / p)
    rows = load(p)
    print(f"[dump] {p} → {len(rows)} 个叶子、{len({r[0] for r in rows})} 个决策")
    if not rows:
        return 1

    X = np.asarray([[r[3][k] for k in FEATS] for r in rows], dtype=np.float64)
    y = np.asarray([r[4] for r in rows], dtype=np.float64)
    did = np.asarray([r[0] for r in rows])

    # ── 决策内去均值（固定效应）────────────────────────────────────────────
    uniq, inv = np.unique(did, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    Xm = np.zeros_like(X)
    ym = np.zeros_like(y)
    for j in range(X.shape[1]):
        s = np.bincount(inv, weights=X[:, j])
        Xm[:, j] = X[:, j] - (s / cnt)[inv]
    s_y = np.bincount(inv, weights=y)
    ym = y - (s_y / cnt)[inv]

    # 去掉全零列（某些特征在某批里没变化）
    keep = [j for j in range(X.shape[1]) if float(np.abs(Xm[:, j]).sum()) > 1e-9]
    Xk = np.column_stack([Xm[:, j] for j in keep])
    coef, *_ = np.linalg.lstsq(Xk, ym, rcond=None)
    resid = ym - Xk @ coef
    dof = max(1, len(ym) - Xk.shape[1] - len(uniq))
    sigma2 = float(resid @ resid) / dof
    XtX_inv = np.linalg.pinv(Xk.T @ Xk)
    se = np.sqrt(np.maximum(0.0, np.diag(XtX_inv) * sigma2))
    ss_tot = float(ym @ ym)
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")

    W = {FEATS[j]: 0.0 for j in range(X.shape[1])}
    print(f"\n===== 决策内固定效应回归（n={len(ym)}，R²={r2:.3f}）=====")
    print(f"  {'特征':<14}{'系数 w':>12}{'se':>10}{'t':>8}   含义（同一决策里该特征 +1 ⇒ leaf_v 变化）")
    for k, j in enumerate(keep):
        nm = FEATS[j]
        W[nm] = float(coef[k])
        t = coef[k] / se[k] if se[k] > 1e-12 else float("nan")
        print(f"  {FEAT_CN[nm]:<14}{coef[k]:>+12.5f}{se[k]:>10.5f}{t:>+8.1f}")

    # ── 组间配对的特征差 & 预测 ────────────────────────────────────────────
    def group_deltas(g1, g2):
        """决策内配对：mean(feat @g1) − mean(feat @g2)，返回 {feat: (mean, se, n)}"""
        by_dec = {}
        for (d_, pl, g, f, lv) in rows:
            by_dec.setdefault(d_, {"A": [], "B": [], "C": []})[g].append(f)
        out = {}
        for k in FEATS:
            ds = [STATS.mean([x[k] for x in v[g1]]) - STATS.mean([x[k] for x in v[g2]])
                  for v in by_dec.values() if v[g1] and v[g2]]
            if ds:
                out[k] = (STATS.mean(ds),
                          STATS.pstdev(ds) / len(ds) ** 0.5 if len(ds) > 1 else float("nan"),
                          len(ds))
        return out

    pairs = {"A-B": group_deltas("A", "B"), "B-C": group_deltas("B", "C"),
             "A-C": group_deltas("A", "C")}
    print("\n===== 组间叶子特征差（决策内配对均值）与回归预测 =====")
    for name, dl in pairs.items():
        pred = sum(W.get(k, 0.0) * v[0] for k, v in dl.items())
        print(f"\n  [{name}]  回归预测 Δleaf_v = {pred:+.5f}")
        for k in FEATS:
            if k in dl:
                m, s, n = dl[k]
                print(f"    {FEAT_CN[k]:<14} Δ={m:+8.3f}  ⇒ 贡献 {W.get(k,0.0)*m:+.5f}")

    # ── α 扫描：只放大"敌方蚂蚁数/敌方蚂蚁总血"两项 ────────────────────────
    def pred_alpha(dl, alpha):
        base = sum(W.get(k, 0.0) * v[0] for k, v in dl.items())
        ant = (W.get("d_ants", 0.0) * dl["d_ants"][0]
               + W.get("d_ahp", 0.0) * dl["d_ahp"][0]) if ("d_ants" in dl and "d_ahp" in dl) else 0.0
        return base + (alpha - 1.0) * ant, ant

    print("\n===== α 扫描（只放大'敌方蚂蚁数 + 敌方蚂蚁总血'两项）=====")
    print(f"  {'α':>5}{'A−B':>12}{'A−C':>12}{'B−C':>12}")
    targets = {}
    for alpha in (1.0, 1.5, 2, 3, 4, 5, 6, 8, 10, 20):
        vals = {}
        for name, dl in pairs.items():
            v, _ = pred_alpha(dl, alpha)
            vals[name] = v
        print(f"  {alpha:>5.1f}{vals['A-B']:>+12.4f}{vals['A-C']:>+12.4f}{vals['B-C']:>+12.4f}")
        targets[alpha] = vals

    # 需要多大 α 才能让 A−B ≥ +0.05
    base, ant = pred_alpha(pairs["A-B"], 1.0)
    need = 0.05
    if ant > 1e-9:
        alpha_need = 1.0 + (need - base) / ant
    else:
        alpha_need = float("inf")
    print(f"\n  A−B 当前预测 {base:+.5f}；'放大蚂蚁'这一项每多 1 倍贡献 {ant:+.5f}")
    print(f"  ⇒ 要让 A−B ≥ +{need:.2f}，需要 α ≈ **{alpha_need:.1f}×**")

    # ── "α 太大 ⇒ 刷杀蚁"的量化：蚂蚁项在决策内的波动 vs leaf_v 的波动 ──────
    antx = X[:, FEATS.index("d_ants")] * W.get("d_ants", 0.0)
    s_ant = float(np.sqrt(np.bincount(inv, weights=antx ** 2) / cnt).mean()) if len(uniq) else 0.0
    sd_resid = float(np.sqrt(sigma2))
    print(f"\n===== 'α 太大会不会刷杀蚁' 的量化 =====")
    print(f"  决策内 leaf_v 残差 sd = {sd_resid:.4f}；当前'敌蚁项'决策内 sd = {s_ant:.4f}")
    for alpha in (3, 5, 8, 10, 20):
        print(f"    α={alpha:>4}× ⇒ 敌蚁项 sd = {alpha*s_ant:.4f} "
              f"= 残差 sd 的 {alpha*s_ant/max(1e-9, sd_resid):.2f} 倍")

    # ── 直观换算：1 只敌蚁 ≈ 多少点我方基地血 ─────────────────────────────
    w_ant, w_hp = W.get("d_ants", float("nan")), W.get("hp", float("nan"))
    if abs(w_hp) > 1e-12:
        print(f"\n  直观换算：当前值网认为 **1 只敌蚁 ≈ {abs(w_ant)/abs(w_hp):.2f} 点我方基地血**")
        for alpha in (1.5, 2, 2.5, 3.7):
            print(f"    α={alpha:>4}× ⇒ 1 只敌蚁 ≈ {alpha*abs(w_ant)/abs(w_hp):.2f} 点基地血")

    # ── 二维扫描：α(蚂蚁) × β(基地血) ─────────────────────────────────────
    def pred_ab(dl, alpha, beta):
        base = sum(W.get(k, 0.0) * v[0] for k, v in dl.items())
        ant = (W.get("d_ants", 0.0) * dl["d_ants"][0]
               + W.get("d_ahp", 0.0) * dl["d_ahp"][0]) if ("d_ants" in dl) else 0.0
        hp = W.get("hp", 0.0) * dl["hp"][0] if ("hp" in dl) else 0.0
        return base + (alpha - 1.0) * ant + (beta - 1.0) * hp

    print("\n===== 二维扫描：A−B / A−C 随 α(蚂蚁) × β(基地血) 变化 =====")
    hdr = "alpha/beta"
    print(f"  {hdr:>10}" + "".join(f"{b:>10}" for b in (1.0, 1.5, 2.0, 2.5, 3.0)))
    for alpha in (1.0, 1.5, 2.0, 2.5, 3.0, 3.7):
        cells = []
        for beta in (1.0, 1.5, 2.0, 2.5, 3.0):
            ab = pred_ab(pairs["A-B"], alpha, beta)
            ac = pred_ab(pairs["A-C"], alpha, beta)
            cells.append(f"{ab:+.3f}/{ac:+.3f}")
        print(f"  {alpha:>6.1f}" + "".join(f"{c:>10}" for c in cells))
    print("  （格子里是 A−B / A−C；目标：A−B ≥ +0.035 且 A−C ≥ 0）")

    # A−C 转正所需的最小 α（β=1）
    base_ac = pred_ab(pairs["A-C"], 1.0, 1.0)
    ant_ac = pred_ab(pairs["A-C"], 2.0, 1.0) - base_ac
    if ant_ac > 1e-9:
        print(f"\n  A−C 由 {base_ac:+.4f} 转正需要 α ≈ **{1.0 + (-base_ac)/ant_ac:.1f}×**"
              f"（β=1）；"
              f"要到 +0.05 需要 α ≈ {1.0 + (0.05 - base_ac)/ant_ac:.1f}×")

    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({
            "n_leaves": len(rows), "n_decisions": int(len(uniq)), "r2": r2,
            "weights": W, "se": {FEATS[j]: float(se[k]) for k, j in enumerate(keep)},
            "feat_deltas": {nm: {k: v[0] for k, v in dl.items()} for nm, dl in pairs.items()},
            "alpha_need": alpha_need, "ant_term": ant, "base_AB": base,
            "alpha_sweep": targets, "resid_sd": sd_resid, "ant_term_sd": s_ant,
        }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"\n[json] -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
