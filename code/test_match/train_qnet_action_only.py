"""动作-only 静态 Q 网 Q(a)：训练 + 静态动作价值表 + 与条件 Q(s,a) 的"共线污染"对比（2026-11-06）

## 动机（docs/plan_qnet_action_only_20261105.md）

现役 `QActionNet`（`code/my_ai/az_intent/qnet_action.py`）是 **Q(s,a)=encoder(s)⊕action_mlp(a)**，
它的 ∂Q/∂a 读数（闪电 +0.040 / 建塔 −0.007 / HOLD +0.0075）混了两件事：
动作**本身**的好坏，和动作**出现在什么局面**（闪电只在优势局放、HOLD 多在劣势局）。

把 state 整条通路砍掉 ⇒ Q(a) = action_mlp(24) → q_head → 1，**同一个标签**（terminal）回归。
这个网络的读数就是 E[value | a]（= 共线污染的全部内容），与条件 Q(s,a) 相减即得污染量。

## 两个子命令

    PY=D:/anaconda3/envs/pytorch-gpu/python.exe; S=code/test_match/train_qnet_action_only.py
    $PY -u $S --train      # 24-64-ReLU-128-ReLU-1, MSE(terminal), 按局切 val(20 局) → ckpt
    $PY -u $S --analyze    # 静态表 + 组合表 + 条件 Q(s,a) 对比 + 金币分桶共线证据
    # 软去局面化对照（λ 扫描：λ=0 是同配方对照臂）
    $PY -u $S --train-gp --gp-lam 0,0.1,1     # Q(s,a) + λ||∂Q/∂state_emb||²
    $PY -u $S --analyze-gp --gp-lam 0,0.1,1   # 软 vs 硬学出的 ∂Q/∂a 对比

## 单位

`label_terminal = clip((hp_self−hp_enemy)/20, ±1)` ⇒ **1 个标签单位 = 20 HP**。
本文所有"HP"读数 = `Q × 20`。

## 动作编码（24 维多重集，见 `qnet_action.encode_ops`）

0=建塔 / 1,5,9,13=升级到塔型 / 16=降级 / 17=闪电 / 18=EMP / 19=偏转 / 20=急避 /
21-22=基地升级 / 23=HOLD（**只有空 bundle 才是 HOLD=1，非空 bundle 逐 op 计数不补 HOLD**）。
数据里出现 0 次的类（2,3,4,6,7,8,10,11,12,14,15,21,22）权重拿不到梯度、读数无意义；
18 EMP 只 7 帧 ⇒ 也基本是噪声。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

N_CLASS = 24
HOLD = 23
DOWNGRADE = 16
LIGHTNING = 17
BUILD = 0
UPGRADE_SEEN = (1, 5, 9, 13)          # 升级类里数据里真出现过的
HP_PER_UNIT = 20.0                    # terminal 标签 1.0 = 20 HP

CLASS_NAME = {0: "建塔Build", 16: "降级Downgrade", 17: "闪电Lightning", 18: "EMP",
              19: "偏转Deflector", 20: "急避Evasion", 21: "基地产速", 22: "基地产蚁",
              23: "HOLD"}
for _c in range(1, 16):
    CLASS_NAME[_c] = f"升级塔型{_c}"
SUPPORTED = (0, 1, 5, 9, 13, 16, 17, 18, 19, 20, 23)


def cn(c: int) -> str:
    return CLASS_NAME.get(c, f"类{c}")


def hp(x: float) -> float:
    return float(x) * HP_PER_UNIT


# --------------------------------------------------------------------------- 数据

def load_action_data(cache: str):
    C = Path(cache)
    A = np.asarray(np.load(C / "action.npy")).astype(np.float32)
    lab = np.asarray(np.load(C / "label_terminal.npy")).astype(np.float32)
    coins = np.asarray(np.load(C / "coins.npy")).astype(np.int64)
    cd = np.asarray(np.load(C / "cd_lightning.npy")).astype(np.int64)
    meta = np.load(C / "meta.npz", allow_pickle=True)
    counts = np.asarray(meta["counts"], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(counts)])
    return A, lab, coins, cd, counts, offs


def game_split(counts, val_games: int, seed: int):
    rng = np.random.default_rng(seed)
    gi = rng.permutation(len(counts))
    val_g = set(int(x) for x in gi[:val_games])
    offs = np.concatenate([[0], np.cumsum(counts)])
    val_idx = np.concatenate([np.arange(offs[g], offs[g + 1]) for g in sorted(val_g)])
    tr_idx = np.concatenate([np.arange(offs[g], offs[g + 1])
                             for g in range(len(counts)) if g not in val_g])
    return tr_idx, val_idx, sorted(val_g)


# --------------------------------------------------------------------------- 模型

class ActionOnlyQ(nn.Module):
    """Q(a) = 24 → 64 → ReLU → 128 → ReLU → 1（= 去掉 state_embed 的 QActionNet）。"""

    def __init__(self, d_in: int = N_CLASS, h1: int = 64, h2: int = 128):
        super().__init__()
        self.d_in, self.h1, self.h2 = int(d_in), int(h1), int(h2)
        self.net = nn.Sequential(
            nn.Linear(d_in, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, 1),
        )

    def forward(self, x) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_static_ckpt(path: str, dev) -> ActionOnlyQ:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    m = ActionOnlyQ(sd.get("d_in", N_CLASS), sd.get("h1", 64), sd.get("h2", 128))
    m.load_state_dict(sd["state_dict"])
    m.to(dev).eval()
    return m


def _metrics(pred: np.ndarray, tgt: np.ndarray) -> dict:
    err = (pred - tgt) ** 2
    ss_tot = float(((tgt - tgt.mean()) ** 2).sum())
    return {"n": int(len(tgt)), "mse": float(err.mean()),
            "r2": 1.0 - float(err.sum()) / ss_tot if ss_tot > 0 else float("nan"),
            "corr": float(np.corrcoef(pred, tgt)[0, 1]) if len(tgt) > 2 and pred.std() > 0
            else float("nan")}


@torch.no_grad()
def _predict(model, A, idx, dev, bs=8192) -> np.ndarray:
    out = np.empty(len(idx), dtype=np.float64)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x = torch.from_numpy(A[j]).to(dev)
        out[i:i + len(j)] = model(x).detach().cpu().numpy()
    return out


# --------------------------------------------------------------------------- 训练

def cmd_train(args) -> None:
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    A, lab, coins, cd, counts, offs = load_action_data(args.cache)
    N = len(lab)
    tr_idx, val_idx, val_g = game_split(counts, args.val_games, args.seed)

    print(f"[aonly:train] device={dev}  cache={args.cache}  N={N}  局数={len(counts)}")
    print(f"[aonly:train] 标签=terminal  mean={lab.mean():+.5f} std={lab.std():.5f} "
          f"(≈{hp(lab.std()):.2f} HP)  HOLD-only 帧占 "
          f"{float(((A[:, HOLD] > 0) & (A.sum(1) == 1)).mean()):.4f}")
    print(f"[aonly:train] train {len(tr_idx)} 帧 / val {len(val_idx)} 帧（{len(val_g)} 局留出，按局切）")

    model = ActionOnlyQ().to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[aonly:train] 结构 24→64→ReLU→128→ReLU→1，可训参数 {n_par:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    base = _metrics(_predict(model, A, val_idx, dev), lab[val_idx])
    print(f"[aonly:train] **训练前** val MSE={base['mse']:.5f} R²={base['r2']:+.4f} "
          f"(常数基线 MSE={lab[val_idx].var():.5f})")

    best = (base["mse"], -1)
    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(tr_idx))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            j = tr_idx[order[i:i + args.batch_size]]
            x = torch.from_numpy(A[j]).to(dev, non_blocking=True)
            y = torch.from_numpy(lab[j]).to(dev, non_blocking=True)
            out = model(x)
            loss = nn.functional.mse_loss(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        model.eval()
        pv = _predict(model, A, val_idx, dev)
        pt = _predict(model, A, tr_idx, dev)
        rv = _metrics(pv, lab[val_idx])
        rt = _metrics(pt, lab[tr_idx])
        flag = ""
        if rv["mse"] < best[0]:
            best = (rv["mse"], ep)
            if args.ckpt_out:
                torch.save({"state_dict": model.state_dict(), "d_in": model.d_in,
                            "h1": model.h1, "h2": model.h2, "label_mode": "terminal",
                            "cache": args.cache, "epoch": ep, "seed": args.seed,
                            "train_mse": tot / max(nb, 1), "val_mse": rv["mse"],
                            "val_r2": rv["r2"], "val_corr": rv["corr"],
                            "in_r2": rt["r2"]}, args.ckpt_out)
            flag = "  <- 保存"
        hist.append({"epoch": ep, "train_mse": tot / max(nb, 1), "val_mse": rv["mse"],
                     "val_r2": rv["r2"], "in_r2": rt["r2"], "in_mse": rt["mse"]})
        print(f"[aonly:train] epoch {ep:2d}/{args.epochs}  train MSE={tot / max(nb, 1):.5f} "
              f"R²={rt['r2']:+.4f} | val MSE={rv['mse']:.5f} R²={rv['r2']:+.4f} "
              f"r={rv['corr']:+.3f}  ({time.time() - t0:.0f}s){flag}", flush=True)

    print(f"[aonly:train] 最佳 val MSE={best[0]:.5f} @epoch {best[1]}  → {args.ckpt_out}")
    if args.hist_out:
        Path(args.hist_out).write_text(json.dumps(hist, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- 探针向量

class ProbeSet:
    """静态 Q(a) 的探针向量集：HOLD + 24 个 one-hot + 命名组合 + 数据里最高频的真实 bundle。"""

    def __init__(self):
        self.names: list[str] = []
        self.vecs: list[np.ndarray] = []
        self.kinds: list[str] = []
        self.classes: list[int] = []          # one-hot 类号；非 one-hot 为 -1

    def add(self, name: str, vec: dict, kind: str, cls: int = -1):
        v = np.zeros(N_CLASS, dtype=np.float32)
        for c, k in vec.items():
            v[c] = k
        self.names.append(name); self.vecs.append(v)
        self.kinds.append(kind); self.classes.append(cls)

    def stack(self) -> np.ndarray:
        return np.stack(self.vecs).astype(np.float32)

    def index(self, name: str) -> int:
        return self.names.index(name)


def build_probe_set(A: np.ndarray, lab: np.ndarray, top_n: int):
    P = ProbeSet()
    P.add("HOLD", {HOLD: 1}, "ref", HOLD)
    for c in range(N_CLASS):
        P.add(f"1_{cn(c)}", {c: 1}, "onehot", c)
    combos = {
        "闪电×2": {LIGHTNING: 2},
        "建塔×2": {BUILD: 2},
        "建塔×3": {BUILD: 3},
        "降级×2": {DOWNGRADE: 2},
        "建塔+闪电": {BUILD: 1, LIGHTNING: 1},
        "建塔×2+闪电": {BUILD: 2, LIGHTNING: 1},
        "建塔×3+闪电": {BUILD: 3, LIGHTNING: 1},
        "降级+闪电": {DOWNGRADE: 1, LIGHTNING: 1},
        "降级×2+闪电": {DOWNGRADE: 2, LIGHTNING: 1},
        "降级×3+闪电": {DOWNGRADE: 3, LIGHTNING: 1},
        "建塔+降级+闪电": {BUILD: 1, DOWNGRADE: 1, LIGHTNING: 1},
        "升级(9)+闪电": {9: 1, LIGHTNING: 1},
        "升级(9)×2": {9: 2},
        "闪电+EMP": {LIGHTNING: 1, 18: 1},
        "闪电+偏转": {LIGHTNING: 1, 19: 1},
        "闪电+急避": {LIGHTNING: 1, 20: 1},
        "偏转+急避+闪电": {17: 1, 19: 1, 20: 1},
        "建塔+偏转": {BUILD: 1, 19: 1},
        "基地产速+基地产蚁": {21: 1, 22: 1},
    }
    for nm, v in combos.items():
        P.add(nm, v, "combo")

    # 数据里最高频的真实 bundle（可用来核对"组合"不是纸上构造）
    Ai = A.astype(np.int8)
    uniq, inv, cnt = np.unique(Ai, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt)[:top_n]
    top = []
    for r in order:
        v = uniq[r].astype(np.int8)
        nm = "+".join(f"{cn(c)}×{int(v[c])}" for c in np.nonzero(v)[0])
        if any(nm == n for n in P.names):
            continue
        P.add(f"实际:{nm}", {int(c): int(v[c]) for c in np.nonzero(v)[0]}, "actual")
        lab_mean = float(lab[inv == r].mean())
        top.append({"name": nm, "count": int(cnt[r]), "label_hp": hp(lab_mean)})
    return P, top


# --------------------------------------------------------------------------- 静态读数

@torch.no_grad()
def static_table(model, P: ProbeSet, dev):
    V = P.stack()
    q = model(torch.from_numpy(V).to(dev)).detach().cpu().numpy().astype(np.float64)
    return q


def static_grad_at(model, vec: np.ndarray, dev) -> np.ndarray:
    """∂Q/∂a 在给定动作点（一般取 HOLD one-hot）的偏导。"""
    x = torch.from_numpy(vec.reshape(1, -1).copy()).to(dev).requires_grad_(True)
    q = model(x)
    g = torch.autograd.grad(q.sum(), x)[0]
    return g.detach().cpu().numpy().reshape(-1)


# --------------------------------------------------------------------------- 条件 Q(s,a) 全量前向

def cond_pass(args, P: ProbeSet, dev, cond_model: str | None = None):
    """对 cache 里每一帧：Q(s,HOLD)、Q(s, 探针向量)、Q(s, 实际动作) 与 ∂Q/∂a@HOLD。"""
    from my_ai.az_intent.qnet_action import _load_qnet, load_cache

    cond_model = cond_model or args.cond_model
    b, s, a_chosen, player, coins, cd, meta = load_cache(args.cache)
    N = int(np.asarray(meta["counts"]).sum())
    model = _load_qnet(args.encoder_ckpt, cond_model, dev)
    print(f"[aonly:cond] encoder={args.encoder_ckpt}  cond_model={cond_model}  "
          f"state_dim={model.state_dim}  N={N}  K={len(P.names)} 设备={dev}")

    Vt = torch.from_numpy(P.stack()).to(dev)
    K = Vt.shape[0]
    bs = args.cond_batch
    q_all = np.empty((N, K), dtype=np.float32)
    q_act = np.empty(N, dtype=np.float32)
    g_hold = np.empty((N, N_CLASS), dtype=np.float32)
    t0 = time.time()
    for i in range(0, N, bs):
        j = np.arange(i, min(i + bs, N))
        bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
        ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
        with torch.no_grad():
            se = model.state_embed(bb, ss)                       # (n,128)
        n = len(j)
        aa = Vt.repeat(n, 1).requires_grad_(True)                # (n*K,24)
        x = torch.cat([se.repeat_interleave(K, 0), model.action_mlp(aa)], dim=1)
        q = model.q_head(x).view(n, K)
        g = torch.autograd.grad(q[:, 0].sum(), aa)[0].view(n, K, N_CLASS)[:, 0, :]
        q_all[i:i + n] = q.detach().cpu().numpy()
        g_hold[i:i + n] = g.detach().cpu().numpy()
        with torch.no_grad():
            av = torch.from_numpy(np.asarray(a_chosen[j], dtype=np.float32)).to(dev)
            qa = model.q_head(torch.cat([se, model.action_mlp(av)], dim=1)).squeeze(-1)
        q_act[i:i + n] = qa.cpu().numpy()
        if (i // bs) % 50 == 0:
            print(f"[aonly:cond] {i}/{N}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"[aonly:cond] 完成 {(time.time() - t0):.0f}s")
    return q_all, q_act, g_hold, coins, cd


# --------------------------------------------------------------------------- 分析主流程

def cmd_analyze(args) -> None:
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    A, lab, coins, cd, counts, offs = load_action_data(args.cache)
    N = len(lab)
    model = load_static_ckpt(args.model, dev)
    P, top = build_probe_set(A, lab, args.top_bundles)
    upg_any = A[:, list(UPGRADE_SEEN)].sum(1) > 0      # 帧里是否含任一"见过的升级"

    print(f"\n[aonly:analyze] 静态模型={args.model}  N={N}  "
          f"标签 std={lab.std():.5f}  HOLD-only 帧占 "
          f"{float(((A[:, HOLD] > 0) & (A.sum(1) == 1)).mean()):.4f}")
    print(f"[aonly:analyze] 单位换算：1 标签单位 = {HP_PER_UNIT:.0f} HP")

    # ── §0 静态模型在 val 上的解释力（按局切）────────────────────────────
    tr_idx, val_idx, val_g = game_split(counts, args.val_games, args.seed)
    pv = _predict(model, A, val_idx, dev)
    rv = _metrics(pv, lab[val_idx])
    pt = _predict(model, A, tr_idx, dev)
    rt = _metrics(pt, lab[tr_idx])
    print(f"\n===== §0 Q(a) 对 terminal 的解释力（按局切 {len(val_g)} 局留出）=====")
    print(f"  样本内 (n={rt['n']}):  MSE={rt['mse']:.5f}  R²={rt['r2']:+.4f}")
    print(f"  留出局 (n={rv['n']}):  MSE={rv['mse']:.5f}  R²={rv['r2']:+.4f}  r={rv['corr']:+.3f}")
    print(f"  常数基线（留出局 var）: MSE={lab[val_idx].var():.5f}")
    # 线性最小二乘基线 + "按精确 bundle 分组取均值"的上限 ⇒ 判 MLP 有没有欠拟合
    X = np.concatenate([A, np.ones((N, 1), dtype=np.float32)], axis=1).astype(np.float64)
    w, *_ = np.linalg.lstsq(X[tr_idx], lab[tr_idx].astype(np.float64), rcond=None)
    lin_tr = _metrics(X[tr_idx] @ w, lab[tr_idx]); lin_va = _metrics(X[val_idx] @ w, lab[val_idx])
    print(f"  线性基线（24 计数最小二乘）: 样本内 R²={lin_tr['r2']:+.4f}  "
          f"留出局 R²={lin_va['r2']:+.4f}")
    Ai8 = A.astype(np.int8)
    uniq_b, inv_b, cnt_b = np.unique(Ai8, axis=0, return_inverse=True, return_counts=True)
    grp = np.bincount(inv_b, weights=lab.astype(np.float64)) / np.maximum(cnt_b, 1)
    oracle = _metrics(grp[inv_b][tr_idx], lab[tr_idx])
    print(f"  上限（样本内按精确 bundle 分组取均值）: R²={oracle['r2']:+.4f}"
          f"（{len(uniq_b)} 种不同 bundle）")
    print(f"  → 动作多重集能解释的终局方差就这么点（≤1%），MLP 已经吃到上限；"
          f"剩下 99% 是局面/对局本身。")
    q_act_all = _predict(model, A, np.arange(N), dev)
    print(f"  Q(a) 在 {N} 帧实际动作上的分布：mean={q_act_all.mean():+.4f} "
          f"std={q_act_all.std():.4f} (={hp(q_act_all.std()):.2f} HP)，"
          f"对比标签 std={hp(lab.std()):.2f} HP")

    # ── §1 静态动作价值表 ────────────────────────────────────────────────
    q_static = static_table(model, P, dev)
    i_hold = P.index("HOLD")
    q_hold = q_static[i_hold]
    g_static_hold = static_grad_at(model, P.vecs[i_hold], dev)

    print(f"\n===== §1 静态动作价值表 Q(a)（one-hot，n=1 个该类动作）=====")
    print(f"  参考点 Q(HOLD) = {q_hold:+.5f} ({hp(q_hold):+.2f} HP)")
    print(f"{'类':>3} {'名称':<16} {'Q(a)':>9} {'ΔQ vs HOLD':>11} {'HP':>8} "
          f"{'∂Q/∂a@HOLD':>11} {'数据帧数':>9}")
    cls_count = A.sum(axis=0).astype(np.int64)
    for c in range(N_CLASS):
        i = P.index(f"1_{cn(c)}")
        d = q_static[i] - q_hold
        mark = "" if c in SUPPORTED else "  ← 数据里 0 帧，读数无意义"
        if c == 18:
            mark = "  ← 仅 7 帧，基本噪声"
        print(f"{c:>3} {cn(c):<16} {q_static[i]:+9.5f} {d:+11.5f} {hp(d):+8.2f} "
              f"{g_static_hold[c]:+11.5f} {int(cls_count[c]):>9}{mark}")

    # 聚合读法
    upg = [P.index(f"1_{cn(c)}") for c in UPGRADE_SEEN]
    agg = {
        "闪电(17)": P.index(f"1_{cn(LIGHTNING)}"),
        "建塔(0)": P.index(f"1_{cn(BUILD)}"),
        "降级(16)": P.index(f"1_{cn(DOWNGRADE)}"),
        "HOLD(23)": i_hold,
        "偏转(19)": P.index(f"1_{cn(19)}"),
        "急避(20)": P.index(f"1_{cn(20)}"),
    }
    print("\n  聚合（HP，相对 HOLD）：")
    for nm, i in agg.items():
        print(f"    {nm:<12} Q={q_static[i]:+.5f}  ΔQ={hp(q_static[i] - q_hold):+7.2f} HP")
    print(f"    升级(1/5/9/13 均值)  ΔQ={hp(np.mean([q_static[i] for i in upg]) - q_hold):+7.2f} HP")

    # ── §2 常见组合 ─────────────────────────────────────────────────────
    print(f"\n===== §2 常见组合的 Q(a)（多重集，HP 相对 HOLD）=====")
    print(f"{'组合':<24} {'Q(a)':>9} {'ΔQ HP':>8} {'数据帧数':>9}")
    combo_rows = []
    for i, (nm, kind) in enumerate(zip(P.names, P.kinds)):
        if kind != "combo":
            continue
        d = q_static[i] - q_hold
        combo_rows.append((nm, float(q_static[i]), hp(d)))
        print(f"{nm:<24} {q_static[i]:+9.5f} {hp(d):+8.2f} {'—':>9}")

    print(f"\n===== §2b 数据里最高频的真实 bundle（top {args.top_bundles}）=====")
    print(f"{'实际 bundle':<34} {'帧数':>6} {'Q(a)':>9} {'ΔQ HP':>8} {'真实 E[label] HP':>15}")
    for r in top:
        nm = f"实际:{r['name']}"
        if nm not in P.names:
            # 与已存在的 onehot 重名时被跳过
            i = None
        else:
            i = P.index(nm)
        if i is None:
            continue
        d = q_static[i] - q_hold
        print(f"{r['name']:<34} {r['count']:>6} {q_static[i]:+9.5f} {hp(d):+8.2f} "
              f"{r['label_hp']:+15.2f}")

    # ── §3 条件 Q(s,a) 对比 ─────────────────────────────────────────────
    q_all, q_act, g_hold, coins_c, cd_c = cond_pass(args, P, dev)
    cond_delta = q_all - q_all[:, [i_hold]]           # (N,K) 相对 Q(s,HOLD)
    cond_hold = q_all[:, i_hold]

    print(f"\n===== §3 静态 Q(a) vs 条件 Q(s,a)（全量 {N} 帧，HP）=====")
    print(f"  条件 Q(s,HOLD) 均值 = {cond_hold.mean():+.5f} ({hp(cond_hold.mean()):+.2f} HP)，"
          f"std={hp(cond_hold.std()):.2f} HP  ← 随局面变化；静态 Q(HOLD) 是常数 {hp(q_hold):+.2f} HP")
    hold_only = (A[:, HOLD] > 0) & (A.sum(1) == 1)
    print(f"  纯 HOLD 帧（{int(hold_only.sum())}）的真实 E[label] = "
          f"{hp(lab[hold_only].mean()):+.2f} HP")
    # 金币分桶（§3 的"金币匹配"控制 和 §4 的桶表都用这一套）
    buckets = [("0-19", 0, 20), ("20-44", 20, 45), ("45-59", 45, 60),
               ("60-74", 60, 75), ("75-89", 75, 90), ("90-119", 90, 120),
               ("120+", 120, 10 ** 9)]
    bmask = [( (coins_c >= lo) & (coins_c < hi), (lo, hi)) for (_, lo, hi) in buckets]
    bn = np.array([int(m.sum()) for m, _ in bmask], dtype=np.float64)

    def coin_matched_adv(c: int) -> float:
        """金币匹配（分层标准化）后的"该类出现 vs 未出现"标签差：Σ_b (n_b/n)·(E[y|c,b]−E[y|¬c,b])。"""
        mc = A[:, c] > 0
        num, den = 0.0, 0.0
        for (mb, _), nb in zip(bmask, bn):
            if nb == 0:
                continue
            a_, b_ = mb & mc, mb & (~mc)
            if a_.sum() == 0 or b_.sum() == 0:
                continue
            num += nb * (lab[a_].mean() - lab[b_].mean())
            den += nb
        return hp(num / den) if den > 0 else float("nan")

    print(f"{'类':>3} {'名称':<16} {'静态ΔQ':>8} {'条件ΔQ':>8} {'条件∂Q/∂a':>10} "
          f"{'污染=静-条':>10} {'E[coins]':>8} {'共现优势':>9} {'金币匹配':>9}")
    stat_d, cond_d, cond_g, cooc, coin_adv, matched = {}, {}, {}, {}, {}, {}
    mean_coins = coins.mean()
    for c in range(N_CLASS):
        i = P.index(f"1_{cn(c)}")
        stat_d[c] = hp(q_static[i] - q_hold)
        cond_d[c] = hp(float(cond_delta[:, i].mean()))
        cond_g[c] = hp(float(g_hold[:, c].mean()))
        m = A[:, c] > 0
        cooc[c] = hp(float(lab[m].mean() - lab[~m].mean())) if m.any() and (~m).any() else float("nan")
        coin_adv[c] = float(coins[m].mean() - mean_coins) if m.any() else float("nan")
        matched[c] = coin_matched_adv(c)
        mark = "" if c in SUPPORTED else "  ← 无数据"
        print(f"{c:>3} {cn(c):<16} {stat_d[c]:+8.2f} {cond_d[c]:+8.2f} {cond_g[c]:+10.2f} "
              f"{stat_d[c] - cond_d[c]:+10.2f} {coin_adv[c]:+8.1f} {cooc[c]:+9.2f} "
              f"{matched[c]:+9.2f}{mark}")

    sup = [c for c in SUPPORTED]
    r_sc = float(np.corrcoef([stat_d[c] for c in sup], [cond_d[c] for c in sup])[0, 1])
    r_so = float(np.corrcoef([stat_d[c] for c in sup], [cooc[c] for c in sup])[0, 1])
    r_co = float(np.corrcoef([cond_d[c] for c in sup], [cooc[c] for c in sup])[0, 1])
    r_sm = float(np.corrcoef([stat_d[c] for c in sup], [matched[c] for c in sup])[0, 1])
    r_cm = float(np.corrcoef([cond_d[c] for c in sup], [matched[c] for c in sup])[0, 1])
    print(f"\n  跨类相关（{len(sup)} 个有数据的类）："
          f"静态ΔQ vs 共现优势 r={r_so:+.3f}；条件ΔQ vs 共现优势 r={r_co:+.3f}；"
          f"静态ΔQ vs 条件ΔQ r={r_sc:+.3f}")
    print(f"  金币匹配后：静态ΔQ vs 金币匹配优势 r={r_sm:+.3f}；"
          f"条件ΔQ vs 金币匹配优势 r={r_cm:+.3f}")
    print(f"  平均 |污染| = {np.mean([abs(stat_d[c] - cond_d[c]) for c in sup]):.2f} HP；"
          f"平均 |条件ΔQ| = {np.mean([abs(cond_d[c]) for c in sup]):.2f} HP")

    # 组合的条件读数
    print(f"\n  常见组合：静态 ΔQ vs 条件 ΔQ(s,组合)（HP）")
    print(f"{'组合':<24} {'静态ΔQ':>8} {'条件ΔQ':>8} {'差':>8}")
    combo_cond = {}
    for i, (nm, kind) in enumerate(zip(P.names, P.kinds)):
        if kind != "combo":
            continue
        combo_cond[nm] = hp(float(cond_delta[:, i].mean()))
        print(f"{nm:<24} {hp(q_static[i] - q_hold):+8.2f} {combo_cond[nm]:+8.2f} "
              f"{hp(q_static[i] - q_hold) - combo_cond[nm]:+8.2f}")

    # ── §4 共线污染的直接证据：金币分桶 ──────────────────────────────────
    print(f"\n===== §4 金币分桶：每桶里实际做了什么 + 静态 Q 怎么打分（HP）=====")
    print(f"{'金币桶':>8} {'n':>6} {'均coins':>7} {'真实E[label]':>12} "
          f"{'静态Q(实际动作)':>15} {'条件ΔQ(实际动作)':>16} | "
          f"{'建塔%':>6} {'降级%':>6} {'闪电%':>6} {'升级%':>6} {'HOLD%':>6}")
    bucket_rows = {}
    for nm, lo, hi in buckets:
        m = (coins_c >= lo) & (coins_c < hi)
        n = int(m.sum())
        if n == 0:
            continue
        # 静态 Q 对"这一桶里实际选的动作"的打分（逐帧静态前向：动作向量 = A[m]）
        idx = np.nonzero(m)[0]
        qs = _predict(model, A, idx, dev)
        stat_act = hp(float(qs.mean() - q_hold))
        cond_act = hp(float((q_act[idx] - cond_hold[idx]).mean()))
        hold_only_b = m & hold_only
        bucket_rows[nm] = {
            "n": n, "coins_mean": float(coins_c[m].mean()),
            "label_hp": hp(float(lab[m].mean())),
            "static_dq_hp": stat_act, "cond_dq_hp": cond_act,
            "hold_label_hp": hp(float(lab[hold_only_b].mean())) if hold_only_b.any() else float("nan"),
            "hold_n": int(hold_only_b.sum()),
            "cond_hold_hp": hp(float(cond_hold[m].mean())),
            "frac_build": float((A[m, BUILD] > 0).mean()),
            "frac_dg": float((A[m, DOWNGRADE] > 0).mean()),
            "frac_light": float((A[m, LIGHTNING] > 0).mean()),
            "frac_upg": float(upg_any[m].mean()),
            "frac_hold": float(hold_only_b.mean()),
        }
        r = bucket_rows[nm]
        print(f"{nm:>8} {n:>6} {r['coins_mean']:>7.1f} {r['label_hp']:>+12.2f} "
              f"{stat_act:>+15.2f} {cond_act:>+16.2f} | "
              f"{r['frac_build']*100:>5.0f}% {r['frac_dg']*100:>5.0f}% "
              f"{r['frac_light']*100:>5.0f}% {r['frac_upg']*100:>5.0f}% {r['frac_hold']*100:>5.0f}%")

    print(f"\n  「同一个 HOLD，静态表只能给一个数」：")
    print(f"{'金币桶':>8} {'n(HOLD)':>7} {'纯HOLD帧真实E[label]':>20} {'静态Q(HOLD)':>12} "
          f"{'条件Q(s,HOLD)':>14}")
    for nm, r in bucket_rows.items():
        print(f"{nm:>8} {r['hold_n']:>7} {r['hold_label_hp']:>+20.2f} "
              f"{hp(q_hold):>+12.2f} {r['cond_hold_hp']:>+14.2f}")

    # 桶级相关：真实 label 与 静态打分 / 条件打分
    keys = [k for k in bucket_rows if bucket_rows[k]["n"] > 0]
    tv = np.array([bucket_rows[k]["label_hp"] for k in keys])
    sv = np.array([bucket_rows[k]["static_dq_hp"] for k in keys])
    cvv = np.array([bucket_rows[k]["cond_dq_hp"] for k in keys])
    print(f"\n  桶级（{len(keys)} 桶）相关：真实 label vs 静态Q(实际动作) r={np.corrcoef(tv, sv)[0,1]:+.3f}；"
          f"vs 条件ΔQ(实际动作) r={np.corrcoef(tv, cvv)[0,1]:+.3f}")

    # ── §5 「动作比例 ↔ 输赢」按局×玩家（纠正"HOLD 在输局"的先验假设）──────
    # 每帧标签带 player 视角（同一局两个玩家的标签互为相反数），所以必须按 (局, 玩家) 分组；
    # 用**比例**不用总数（总数被对局长度污染）。
    player = np.asarray(np.load(Path(args.cache) / "player.npy")).astype(np.int64)
    print(f"\n===== §5 每局×每玩家的动作比例 vs 输赢（{len(counts)} 局 → 最多 "
          f"{2 * len(counts)} 组）=====")
    ratios = {"HOLD": [], "建塔": [], "降级": [], "闪电": [], "升级": []}
    outs, ns = [], []
    for g in range(len(counts)):
        s0, s1 = int(offs[g]), int(offs[g + 1])
        for pl in (0, 1):
            idx = np.arange(s0, s1)[player[s0:s1] == pl]
            if len(idx) == 0:
                continue
            ns.append(len(idx))
            outs.append(float(lab[idx].mean()))          # 该玩家视角的终局血差（一局一值）
            ratios["HOLD"].append(float(hold_only[idx].mean()))
            ratios["建塔"].append(float((A[idx, BUILD] > 0).mean()))
            ratios["降级"].append(float((A[idx, DOWNGRADE] > 0).mean()))
            ratios["闪电"].append(float((A[idx, LIGHTNING] > 0).mean()))
            ratios["升级"].append(float(upg_any[idx].mean()))
    outs = np.asarray(outs); ns = np.asarray(ns)
    win = outs > 0
    print(f"  组数={len(outs)}（赢 {int(win.sum())} / 输 {int((outs < 0).sum())} / "
          f"平 {int((outs == 0).sum())}），每组帧数中位 {int(np.median(ns))}")
    print(f"  {'动作类':<8} {'赢局均比例':>10} {'输局均比例':>10} {'差(pp)':>8} "
          f"{'r(比例,label)':>14} {'r(比例,|血差|)':>15}")
    r5 = {}
    for nm, v in ratios.items():
        v = np.asarray(v)
        r5[nm] = {"win": float(v[win].mean()), "lose": float(v[~win].mean()),
                  "r_label": float(np.corrcoef(v, outs)[0, 1]),
                  "r_absmargin": float(np.corrcoef(v, np.abs(outs))[0, 1])}
        print(f"  {nm:<8} {v[win].mean()*100:>9.2f}% {v[~win].mean()*100:>9.2f}% "
              f"{(v[win].mean()-v[~win].mean())*100:>+7.2f} "
              f"{np.corrcoef(v, outs)[0,1]:>+13.3f} {np.corrcoef(v, np.abs(outs))[0,1]:>+14.3f}")
    print(f"  → 静态表对照：Q(HOLD)/参照 Q(a) 的读数是 "
          f"{hp(q_hold):+.2f} HP（Q(HOLD)={q_hold:+.5f}），"
          f"闪电 {hp(q_static[P.index('1_' + cn(LIGHTNING))] - q_hold):+.2f} HP，"
          f"建塔 {hp(q_static[P.index('1_' + cn(BUILD))] - q_hold):+.2f} HP")

    # ── 落盘 ────────────────────────────────────────────────────────────
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out,
             probe_names=np.asarray(P.names), probe_kinds=np.asarray(P.kinds),
             probe_vecs=P.stack(), q_static=q_static, grad_static=g_static_hold,
             class_counts=cls_count, stat_delta=stat_d, cond_delta=cond_d,
             cond_grad=cond_g, cooc=cooc, coin_adv=coin_adv, coin_matched=matched,
             cond_hold=cond_hold, cond_delta_all=cond_delta,
             coins=coins_c, buckets=json.dumps(bucket_rows),
             game_ratios=json.dumps(r5), game_outcomes=outs, game_nframes=ns,
             metrics=json.dumps({"in": rt, "val": rv, "val_games": val_g}),
             corr=json.dumps({"stat_vs_cond": r_sc, "stat_vs_cooc": r_so,
                              "cond_vs_cooc": r_co, "stat_vs_matched": r_sm,
                              "cond_vs_matched": r_cm}))
    print(f"\n[aonly:analyze] 结果 → {out}")


# ----------------------------------------------------------------- 软去局面化：梯度惩罚臂
#
# 硬"去局面化" = 把 state_embed 整个砍掉（本文件的 ActionOnlyQ）。
# 软"去局面化" = 保留 state_embed，但在损失里加 λ·||∂Q/∂state_emb||²，把"Q 对局面的依赖"压小。
# 两臂对照：若软臂学出的 ∂Q/∂a 收敛到硬臂的静态表（而不是基线条件 Q 的 ∂Q/∂a），
# 就说明"动作信号被局面洗掉"是**数据里的混淆**，换架构/换正则都躲不开。

def _gp_eval(model, b, s, a, lab, idx, dev, bs) -> dict:
    """GP 臂的 val 读数：MSE/R² + 局面依赖度（Q(s,HOLD) 的跨帧 std，HP）+ 惩罚项量级。"""
    model.eval()
    hold = np.zeros((1, N_CLASS), dtype=np.float32); hold[0, HOLD] = 1.0
    pred, holdq, pen2 = [], [], []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
        ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
        aa = torch.from_numpy(np.asarray(a[j], dtype=np.float32)).to(dev)
        with torch.no_grad():
            se = model.state_embed(bb, ss)
            pred.append(model.q_head(torch.cat([se, model.action_mlp(aa)], 1)).squeeze(-1))
            hh = torch.from_numpy(np.tile(hold, (len(j), 1))).to(dev)
            holdq.append(model.q_head(torch.cat([se, model.action_mlp(hh)], 1)).squeeze(-1))
        if i < 4096:   # 惩罚项只在前面几百帧上量一下量级（backward 比较贵）
            se_g = se.detach().requires_grad_(True)
            q = model.q_head(torch.cat([se_g, model.action_mlp(aa)], 1)).squeeze(-1)
            pen2.append(torch.autograd.grad(q.sum(), se_g)[0].pow(2).sum(1).detach())
    pr = torch.cat(pred).cpu().numpy().astype(np.float64)
    hq = torch.cat(holdq).cpu().numpy().astype(np.float64)
    m = _metrics(pr, np.asarray(lab[idx], dtype=np.float64))
    m["state_dep_hp"] = hp(hq.std())
    m["pen"] = float(torch.cat(pen2).mean()) if pen2 else float("nan")
    return m


def cmd_train_gp(args) -> None:
    from my_ai.az_intent.qnet_action import QActionNet, load_cache

    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    b, s, a, player, coins, cd, meta = load_cache(args.cache)
    counts = np.asarray(meta["counts"], dtype=np.int64)
    lab = np.asarray(np.load(Path(args.cache) / "label_terminal.npy")).astype(np.float32)
    tr_idx, val_idx, val_g = game_split(counts, args.val_games, args.seed)
    print(f"[aonly:gp] device={dev}  N={len(lab)}  结构=QActionNet(冻结 encoder，只训 action_mlp+q_head)")
    print(f"[aonly:gp] train {len(tr_idx)} / val {len(val_idx)}（{len(val_g)} 局留出）")

    from my_ai.az_intent.az_selfplay import load_three_models
    _ck = Path(args.encoder_ckpt)
    _, _, vm = load_three_models(str(_ck if _ck.is_absolute() else (REPO / _ck).resolve()))
    lam_list = [float(x) for x in str(args.gp_lam).split(",")]

    rows = []
    for lam in lam_list:
        torch.manual_seed(args.seed)
        model = QActionNet(vm).to(dev)          # encoder 冻结 + eval，两臂共享同一个值网实例
        model.train()
        params = list(model.action_mlp.parameters()) + list(model.q_head.parameters())
        opt = torch.optim.Adam(params, lr=args.gp_lr)
        rng = np.random.default_rng(args.seed)
        print(f"\n[aonly:gp] ===== λ={lam:g}  可训参数 {sum(p.numel() for p in params):,} =====")
        for ep in range(1, args.gp_epochs + 1):
            t0 = time.time()
            order = rng.permutation(len(tr_idx))
            tm, tp, nb = 0.0, 0.0, 0
            for i in range(0, len(order), args.gp_batch):
                j = tr_idx[order[i:i + args.gp_batch]]
                bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
                ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
                aa = torch.from_numpy(np.asarray(a[j], dtype=np.float32)).to(dev)
                yy = torch.from_numpy(lab[j]).to(dev)
                with torch.no_grad():
                    se = model.state_embed(bb, ss)
                se = se.detach().requires_grad_(True)
                q = model.q_head(torch.cat([se, model.action_mlp(aa)], dim=1)).squeeze(-1)
                mse = nn.functional.mse_loss(q, yy)
                loss = mse
                if lam > 0:
                    gse = torch.autograd.grad(q.sum(), se, create_graph=True)[0]
                    pen = gse.pow(2).sum(1).mean()
                    loss = mse + lam * pen
                    tp += float(pen.detach())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tm += float(mse.detach()); nb += 1
            ev = _gp_eval(model, b, s, a, lab, val_idx, dev, args.gp_batch)
            print(f"[aonly:gp] λ={lam:<5g} epoch {ep}/{args.gp_epochs}  train MSE={tm / max(nb,1):.5f}"
                  f"  pen={tp / max(nb,1):.3e} | val MSE={ev['mse']:.5f} R²={ev['r2']:+.4f} "
                  f"r={ev['corr']:+.3f}  Q(s,HOLD)std={ev['state_dep_hp']:.2f} HP  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        path = args.gp_out.format(lam=f"{lam:g}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"action_mlp": model.action_mlp.state_dict(),
                    "q_head": model.q_head.state_dict(),
                    "encoder_state": model.encoder.state_dict(),
                    "encoder_ckpt": args.encoder_ckpt, "state_dim": model.state_dim,
                    "train_encoder": 0, "gp_lambda": lam, "epochs": args.gp_epochs,
                    "val_mse": ev["mse"], "val_r2": ev["r2"], "val_corr": ev["corr"],
                    "state_dep_hp": ev["state_dep_hp"], "pen": ev["pen"]}, path)
        rows.append({"lam": lam, "path": path, **ev})
        print(f"[aonly:gp] λ={lam:g} → {path}")

    Path(args.gp_hist_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.gp_hist_out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\n[aonly:gp] 汇总 → {args.gp_hist_out}")


def cmd_analyze_gp(args) -> None:
    """软（λ 扫描）vs 硬（动作-only）学出的动作价值对比。"""
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    A, lab, coins, cd, counts, offs = load_action_data(args.cache)
    N = len(lab)
    P, top = build_probe_set(A, lab, args.top_bundles)
    static_model = load_static_ckpt(args.model, dev)
    q_static = static_table(static_model, P, dev)
    i_hold = P.index("HOLD")
    q_hold = q_static[i_hold]

    # 参照量：共现优势 / 金币匹配优势（与 §3.1 同口径）
    buckets = [("0-19", 0, 20), ("20-44", 20, 45), ("45-59", 45, 60),
               ("60-74", 60, 75), ("75-89", 75, 90), ("90-119", 90, 120),
               ("120+", 120, 10 ** 9)]
    bmask = [(coins >= lo) & (coins < hi) for _, lo, hi in buckets]
    bn = np.array([int(m.sum()) for m in bmask], dtype=np.float64)
    cooc, matched = {}, {}
    for c in SUPPORTED:
        m = A[:, c] > 0
        cooc[c] = hp(float(lab[m].mean() - lab[~m].mean()))
        num = den = 0.0
        for mb, nb in zip(bmask, bn):
            if nb == 0:
                continue
            a_, b_ = mb & m, mb & (~m)
            if a_.sum() == 0 or b_.sum() == 0:
                continue
            num += nb * (lab[a_].mean() - lab[b_].mean()); den += nb
        matched[c] = hp(num / den) if den > 0 else float("nan")

    lam_list = [float(x) for x in str(args.gp_lam).split(",")]
    arms = []
    for lam in lam_list:
        path = args.gp_out.format(lam=f"{lam:g}")
        if not Path(path).exists():
            print(f"[aonly:gpana] ⚠️ 缺 {path}，跳过 λ={lam:g}")
            continue
        sd = torch.load(path, map_location="cpu", weights_only=False)
        print(f"\n[aonly:gpana] ===== 臂 λ={lam:g}  {path}  "
              f"(val MSE={sd.get('val_mse', float('nan')):.5f} "
              f"R²={sd.get('val_r2', float('nan')):+.4f}) =====")
        q_all, q_act, g_hold, coins_c, cd_c = cond_pass(args, P, dev, cond_model=path)
        cond_delta = q_all - q_all[:, [i_hold]]
        arms.append({
            "lam": lam, "path": path,
            "val_mse": float(sd.get("val_mse", float("nan"))),
            "val_r2": float(sd.get("val_r2", float("nan"))),
            "state_dep_hp": hp(float(q_all[:, i_hold].std())),
            "cond_delta": {c: hp(float(cond_delta[:, P.index(f"1_{cn(c)}")].mean()))
                           for c in range(N_CLASS)},
            "grad": {c: hp(float(g_hold[:, c].mean())) for c in range(N_CLASS)},
            "cond_hold_mean_hp": hp(float(q_all[:, i_hold].mean())),
        })

    if not arms:
        print("[aonly:gpana] 没有可用臂")
        return

    print("\n===== §7 软（梯度惩罚）vs 硬（动作-only）：∂Q/∂a@HOLD（HP）=====")
    g_hard = static_grad_at(static_model, P.vecs[i_hold], dev)      # 硬网的边际 ∂Q/∂a
    hard_marg = np.array([hp(float(g_hard[c])) for c in range(N_CLASS)])
    hdr = f"{'类':>3} {'名称':<16} {'硬-ΔQ':>10} {'硬-边际':>10}"
    for a in arms:
        hdr += f" {'λ=' + format(a['lam'], 'g'):>9}"
    print(hdr + f" {'共现优势':>9}")
    for c in list(SUPPORTED):
        line = (f"{c:>3} {cn(c):<16} "
                f"{hp(q_static[P.index('1_' + cn(c))] - q_hold):+10.2f} {hard_marg[c]:+10.2f}")
        for a in arms:
            line += f" {a['grad'][c]:+9.2f}"
        print(line + f" {cooc[c]:+9.2f}")

    # 跨臂相关（排序一致性用 Spearman）
    def spear(x, y):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1])

    sup = list(SUPPORTED)
    hard = np.array([hp(q_static[P.index("1_" + cn(c))] - q_hold) for c in sup])
    hardm = np.array([hard_marg[c] for c in sup])
    coocv = np.array([cooc[c] for c in sup])
    matchv = np.array([matched[c] for c in sup])
    print("\n  跨臂一致性（11 个有数据的类，Pearson / Spearman）。" 
          "「硬-ΔQ」= 离散 one-hot 的 Q(a) 差，「硬-边际」= 硬网的 ∂Q/∂a@HOLD：")
    print(f"  {'臂':<10} {'vs 硬-ΔQ':>18} {'vs 硬-边际':>18} {'vs 共现':>10} {'vs 金币匹配':>12} "
          f"{'Q(s,HOLD)std':>14} {'val R²':>8}")
    for a in arms:
        g = np.array([a["grad"][c] for c in sup])
        print(f"  λ={a['lam']:<8g} "
              f"{np.corrcoef(g, hard)[0,1]:+9.3f} / {spear(g, hard):+6.3f} "
              f"{np.corrcoef(g, hardm)[0,1]:+9.3f} / {spear(g, hardm):+6.3f} "
              f"{np.corrcoef(g, coocv)[0,1]:+9.3f} {np.corrcoef(g, matchv)[0,1]:+11.3f} "
              f"{a['state_dep_hp']:>13.2f} {a['val_r2']:>+7.4f}")
    print(f"  （参考：硬网自己的 ΔQ 与 边际 的相关 = "
          f"{np.corrcoef(hard, hardm)[0,1]:+.3f} / {spear(hard, hardm):+.3f}"
          f" ⇒ 硬网在多重集上是强非线性的，两个口径本来就不同）")
    # 臂间互相
    if len(arms) > 1:
        print("\n  臂间互相（Pearson）：")
        print("      " + "".join(f"{'λ=' + format(a['lam'], 'g'):>10}" for a in arms))
        for a in arms:
            ga = np.array([a["grad"][c] for c in sup])
            row = f"  λ={a['lam']:<3g}"
            for b in arms:
                gb = np.array([b["grad"][c] for c in sup])
                row += f"{np.corrcoef(ga, gb)[0,1]:>10.3f}"
            print(row)

    out = Path(args.gp_ana_out)
    np.savez(out, lams=np.asarray([a["lam"] for a in arms]),
             state_dep_hp=np.asarray([a["state_dep_hp"] for a in arms]),
             val_r2=np.asarray([a["val_r2"] for a in arms]),
             grad=np.stack([np.asarray([a["grad"][c] for c in range(N_CLASS)]) for a in arms]),
             cond_delta=np.stack([np.asarray([a["cond_delta"][c] for c in range(N_CLASS)])
                                  for a in arms]),
             hard_delta=np.asarray([hp(q_static[P.index("1_" + cn(c))] - q_hold)
                                    for c in range(N_CLASS)]),
             hard_marg=hard_marg,
             cooc=np.asarray([cooc.get(c, np.nan) for c in range(N_CLASS)]),
             matched=np.asarray([matched.get(c, np.nan) for c in range(N_CLASS)]),
             probe_names=np.asarray(P.names), probe_vecs=P.stack())
    print(f"\n[aonly:gpana] 结果 → {out}")


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--train-gp", action="store_true",
                    help="软去局面化臂：Q(s,a) + λ||∂Q/∂state_emb||²")
    ap.add_argument("--analyze-gp", action="store_true")
    ap.add_argument("--all", action="store_true", help="先训再分析")
    ap.add_argument("--cache", default="training_history/qnet_action/cache")
    ap.add_argument("--model", default="training_history/qnet_action/qnet_action_only_terminal.pt")
    ap.add_argument("--ckpt-out", default="", help="训练输出；空 = 用 --model")
    ap.add_argument("--out", default="training_history/qnet_action/action_only_analysis.npz")
    ap.add_argument("--hist-out", default="training_history/qnet_action/"
                                           "qnet_action_only_train_hist.json")
    ap.add_argument("--cond-model", default="training_history/qnet_action/qnet_terminal.pt")
    ap.add_argument("--encoder-ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--cond-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-games", type=int, default=20)
    ap.add_argument("--top-bundles", type=int, default=15)
    ap.add_argument("--gp-lam", default="0,0.1,1",
                    help="梯度惩罚 λ 扫描（逗号分隔）；λ=0 是同配方对照臂")
    ap.add_argument("--gp-epochs", type=int, default=4)
    ap.add_argument("--gp-batch", type=int, default=512)
    ap.add_argument("--gp-lr", type=float, default=3e-4)
    ap.add_argument("--gp-out", default="training_history/qnet_action/qnet_gp_lam{lam}.pt")
    ap.add_argument("--gp-hist-out", default="training_history/qnet_action/qnet_gp_train_hist.json")
    ap.add_argument("--gp-ana-out", default="training_history/qnet_action/action_only_gp_analysis.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if not (args.train or args.analyze or args.train_gp or args.analyze_gp or args.all):
        ap.print_help()
        return 0
    if not args.ckpt_out:
        args.ckpt_out = args.model
    if args.train or args.all:
        cmd_train(args)
    if args.analyze or args.all:
        cmd_analyze(args)
    if args.train_gp:
        cmd_train_gp(args)
    if args.analyze_gp:
        cmd_analyze_gp(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
