"""用**小 MLP** 预测 TD 偏差（Q − V(s₊₁₆)），并与"按动作的 2 参数常数表"比 R²（2026-11-08）。

**这是"补偿残差网络"的具体实现尝试**：便宜、离线、不跑对局。

* 输入：**42 维 stats**（决策局面，我方视角）+ **24 维动作类多重集**（该候选 bundle 的类分布）
* 输出：TD 偏差（标量）
* 标签：`q_c − V(s₊₁₆ 真实)`（对**每个候选**都算，不只被选中的）

同时给三个基线：
  (a) 全局均值；(b) **按"动作类型"的常数**（等价于 §7.8 的 2 参数表）；(c) 按"动作类"的常数。
比较 **验证集 R²**：若 MLP ≈ 常数表 ⇒ **TD 偏差没有状态依赖**，退化成 2 参数表。

最后做**离线 re-score**：`Q' = Q − pred(c)`，对比"常数表补偿" vs "MLP 补偿"对 argmax 的影响。

用法：
    python code/test_match/train_td_residual_mlp.py \
        --dumps match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform/dump_a \
                match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform/dump_b \
        --out-dir match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform \
        --progress-dir training_history/progress/g1_uniform_20261110_191344
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

torch.set_num_threads(4)
import analyze_q_vs_real16 as base  # noqa: E402
from my_ai.fireable_features import FeatureExtractor  # noqa: E402

N_CLASS = 24
OP2CLS = {11: 0, 12: 1, 13: 16, 21: 17, 22: 18, 23: 19, 24: 20, 31: 21, 32: 22}
KINDS = ["建塔", "拆塔/降级", "HOLD", "闪电", "升级", "拆塔+建塔", "其它"]


def act24(ops) -> np.ndarray:
    v = np.zeros(N_CLASS, dtype=np.float32)
    if not ops:
        v[23] = 1.0
        return v
    for t in ops:
        v[OP2CLS.get(int(t), 23)] += 1.0
    s = float(v.sum())
    return v / s


def load_candidates(dp: Path):
    """→ list of decisions: dict(player, round, cd, coins, cands=[(kind, q, n, ops)])"""
    files = sorted(dp.glob("*.jsonl")) if dp.is_dir() else [dp]
    out = []
    for f in files:
        recs = []
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") != "decision":
                continue
            rs = d.get("root_state") or {}
            p = int(d.get("player", -1))
            if p not in (0, 1):
                continue
            ch = next((c for c in (d.get("cands") or []) if c.get("tree")), None)
            if not ch:
                continue
            kids = [e for e in (ch["tree"].get("edges") or []) if int(e.get("parent", -1)) == 0]
            cands = []
            for e in kids:
                ops = [int(x[0]) for x in (e.get("op") or [])]
                n = int(e.get("n") or 0)
                if n <= 0:
                    continue
                w = float(e.get("w") or 0.0)
                cands.append((base.act_kind(ops), w / n, n, ops))
            if cands:
                recs.append(dict(round=int(d.get("round", -1)), player=p, cands=cands,
                                 hp=int((rs.get("base_hp") or [0, 0])[p]),
                                 tow=int((rs.get("n_towers") or [0, 0])[p]),
                                 ant=int((rs.get("n_ants") or [0, 0])[p]),
                                 coins=int((rs.get("coins") or [0, 0])[p]),
                                 cd=int((rs.get("cd_light") or [0, 0])[p])))
        if recs:
            out.append((f.name, recs))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--progress-dir", required=True)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=128)
    a = ap.parse_args()

    od = Path(a.out_dir)
    od = od if od.is_absolute() else (REPO / od)
    pd = Path(a.progress_dir)
    pd = pd if pd.is_absolute() else (REPO / pd)

    # ---- 逐局 replay（复用 analyze_q_vs_real16）----
    games = {}
    for f in sorted(pd.glob("az_progress_seed*.txt")):
        import re as _re
        m = _re.search(r"seed(\d+)_", f.name)
        s = _re.search(r"_p(\d)\.txt$", f.name)
        if not (m and s):
            continue
        seed, seat = int(m.group(1)), int(s.group(1))
        log = od / f"seed{seed}_p{seat}.log"
        if not log.exists():
            continue
        ops = base.read_ops(log)
        if not ops:
            continue
        states, fp = base.replay(ops, seed, max(ops.keys()) + 2)
        games[(seed, seat)] = dict(states=states, fp=fp)
    print(f"[replay] {len(games)} 局")

    import os
    os.environ.setdefault("AZAI_SPARSE_UCB_HORIZON", str(a.horizon))
    import _sparse_ucb_util as U
    searcher = U.build_searcher()
    feat = FeatureExtractor(max_actions=96)

    X, Y, META = [], [], []
    for dp in a.dumps:
        d = Path(dp)
        d = d if d.is_absolute() else (REPO / d)
        decls = load_candidates(d)
        used = 0
        for name, recs in decls:
            sample = recs[:30]
            best, best_ok = None, 0
            for key, g in games.items():
                ok = 0
                for r in sample:
                    f = g["fp"].get(r["round"])
                    if f is None:
                        continue
                    p = r["player"]
                    if (f[p], f[2 + p], f[4 + p], f[6 + p]) == (r["hp"], r["tow"], r["ant"], r["coins"]):
                        ok += 1
                if ok > best_ok:
                    best, best_ok = key, ok
            if best is None or best_ok / max(1, len(sample)) < 0.8:
                continue
            g = games[best]
            # 按 (round, player) 批量算 stats 与 V
            todo = [(i, r) for i, r in enumerate(recs) if (r["round"] + a.horizon) in g["states"]]
            if not todo:
                continue
            stats = {}
            for i, r in todo:
                st = g["states"][r["round"]]
                stats[i] = np.asarray(feat.encode_stats(st, r["player"]),
                                      dtype=np.float32)[:42]
            vals = {}
            for pl in (0, 1):
                idx = [i for i, r in todo if r["player"] == pl]
                if not idx:
                    continue
                sts = [g["states"][recs[i]["round"] + a.horizon] for i in idx]
                vv = searcher._leaf_values_with(
                    searcher.value_model, searcher.feature_extractor, sts, pl)
                for i, v in zip(idx, vv):
                    vals[i] = float(v)
            for i, r in todo:
                if i not in vals:
                    continue
                for (kind, q, _n, ops) in r["cands"]:
                    X.append(np.concatenate([stats[i], act24(ops)]))
                    Y.append(q - vals[i])
                    META.append((best[0], best[1], i, kind, d.name, r["cd"], r["coins"]))
            used += 1
        print(f"[data] {d.name}: 用上 {used}/{len(decls)} 个文件")

    X = np.stack(X).astype(np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    print(f"[data] {X.shape[0]} 个 (候选, 局面) 样本，{X.shape[1]} 维特征；"
          f"TD 标签 均值 {Y.mean():+.4f} sd {Y.std():.4f}")
    kinds = np.array([m[3] for m in META])
    games_id = np.array([f"{m[0]}_{m[1]}_{m[4]}" for m in META])

    # ---- 按"游戏"切分（避免同局泄漏）----
    uniq = sorted(set(games_id.tolist()))
    rng = np.random.default_rng(0)
    rng.shuffle(uniq)
    n_tr = int(0.7 * len(uniq))
    tr_g = set(uniq[:n_tr])
    tr = np.array([g in tr_g for g in games_id])
    va = ~tr
    print(f"[split] 训练 {tr.sum()} / 验证 {va.sum()}（按局切分：{n_tr}/{len(uniq)} 局）")

    ytr, yva = Y[tr], Y[va]

    def r2(y, p):
        ss_res = float(((y - p) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    base_pred = {}
    base_pred["全局均值"] = np.full_like(yva, ytr.mean())
    km = {k: ytr[kinds[tr] == k].mean() for k in set(kinds.tolist())}
    base_pred["按动作类型的常数(=2参数表)"] = np.array([km.get(k, ytr.mean()) for k in kinds[va]],
                                              dtype=np.float32)
    print(f"\n{'基线':<28}{'验证 R²':>10}")
    for nm, p in base_pred.items():
        print(f"{nm:<28}{r2(yva, p):>+10.4f}")

    # ---- MLP ----
    class Net(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                     nn.Linear(h, 1))

        def forward(self, x):
            return self.net(x).squeeze(-1)

    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xtr = torch.tensor((X[tr] - mu) / sd)
    Xva = torch.tensor((X[va] - mu) / sd)
    ttr = torch.tensor(ytr)
    tva = torch.tensor(yva)
    net = Net(X.shape[1], a.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    best_val, best_state, curve = 1e9, None, []
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for b in range(0, len(perm), 256):
            idx = perm[b:b + 256]
            opt.zero_grad()
            loss = lossf(net(Xtr[idx]), ttr[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xva)
            v = float(lossf(pv, tva))
        curve.append((ep, float(lossf(net(Xtr), ttr)), v))
        if v < best_val:
            best_val, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pv = net(Xva).numpy()
    print(f"{'MLP(42+24->128->128->1)':<28}{r2(yva, pv):>+10.4f}  (best val MSE {best_val:.6f})")
    print(f"  训练曲线（每 50 轮）：" + "  ".join(
        f"ep{e}: tr{tr_:.5f}/va{v:.5f}" for (e, tr_, v) in curve[::50]))

    # ---- 离线 re-score：常数表 vs MLP ----
    # 用全部样本（含验证），对每个决策取 Q − pred 的 argmax
    with torch.no_grad():
        pred_all = net(torch.tensor((X - mu) / sd)).numpy()
    pred_const = np.array([km.get(k, Y.mean()) for k in kinds], dtype=np.float32)

    dec2rows = defaultdict(list)
    for i, m in enumerate(META):
        dec2rows[(m[5], m[6], m[0], m[1], m[2], m[4])].append(i)

    def dist(adj):
        c = Counter()
        for key, idxs in dec2rows.items():
            best, bk = -1e9, None
            for i in idxs:
                q = Y[i] + (0.0 if adj is None else 0.0)   # placeholder
                # Q = Y + V；但我们只需要相对比较 ⇒ 直接用 Q ≈ 记录里的 q，
                # 这里用 Y + 同一决策内的 V（常数）⇒ argmax 与 Q−pred 等价
                qq = Y[i] - (0.0 if adj is None else float(adj[i]))
                if qq > best:
                    best, bk = qq, kinds[i]
            if bk is not None:
                c[bk] += 1
        return c

    pre = dist(None)
    pc = dist(pred_const)
    pm = dist(pred_all)
    n = sum(pre.values()) or 1
    print(f"\n===== 离线 re-score（{n} 个决策，候选 n>0 的都在内）=====")
    print(f"{'动作':<12}{'补偿前':>9}{'常数表':>9}{'MLP':>9}{'Δ常数':>9}{'ΔMLP':>9}")
    for k in KINDS:
        if pre.get(k, 0) == 0 and pc.get(k, 0) == 0 and pm.get(k, 0) == 0:
            continue
        print(f"{k:<12}{100*pre.get(k,0)/n:>8.1f}%{100*pc.get(k,0)/n:>8.1f}%"
              f"{100*pm.get(k,0)/n:>8.1f}%{100*(pc.get(k,0)-pre.get(k,0))/n:>+8.2f}"
              f"{100*(pm.get(k,0)-pre.get(k,0))/n:>+8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
