"""用 rollout 分（s1 idle / s2 flat）当标签重训 Q 网，与 terminal 标签版对比（2026-11-06）

## 动机（`docs/plan_qnet_rollout_label_20261105.md`）

`qnet_terminal.pt`（`QActionNet`）用 terminal 标签 `clip((hp_us−hp_opp)/20,±1)` 训，该标签**一局一值**：
同一个局面的所有候选共用一个标签 ⇒ 网络在"同局面换动作"这一维上**没有任何梯度**，
∂Q/∂a 只能由"动作在哪些局面出现"（= 共现）＋函数平滑外推出来。
`docs/qnet_action_only_20261105.md` 已量化：静态 Q(a) 与共现优势 r=+0.953、与条件 ΔQ r=+0.035。

`training_history/collect_v2_s1/*.cand.jsonl` 每个决策点存了**每条候选各自的 s1/s2 rollout 分**
⇒ 这是"同局面换动作"的 counterfactual 信号。本脚本用它当标签重训同一个 Q 网，
看动作价值能不能从局面价值里分离出来。

## 子命令

    PY=D:/anaconda3/envs/pytorch-gpu/python.exe
    S=code/test_match/train_qnet_rollout_label.py
    $PY -u $S --build                  # state_emb(172752,128) 预计算 + 逐候选样本缓存（214 万条）
    $PY -u $S --train --arm rr_s1      # MSE 训练（臂见 ARM_LABELS）
    $PY -u $S --train-rank --rank-mode listwise --tau 1.0   # ranking loss 训练（2026-11-07 新增）
    $PY -u $S --train-rank --rank-mode pairwise --margin 0.1
    $PY -u $S --analyze                # 决策内指标 + ∂Q/∂a 表 + 共线检验 + §2e 尺度诊断 + §2f regret 配对检验

## 两个训练模式的差别（`--train` 是 MSE 版，**逐字未改**）

| | `--train`（MSE） | `--train-rank`（ranking，新增） |
|---|---|---|
| 标签 | `s1`/`s2`/`terminal`（见 `ARM_LABELS`） | **`s1 − 决策内均值`**（只留反事实部分） |
| 损失 | `mse_loss` | **listwise**：`CE(softmax(y/τ), softmax(Q/τ))` ／ **pairwise**：`max(0, margin−ΔQ)` |
| batch | 512 **样本**（样本级打散） | 128 **决策点**（决策点级打散，同组候选一起算） |
| 选 epoch | val MSE 最小 | **val 成对排序准确率最大**（尺度无关） |

> ranking 损失对"Q 整体缩放"不敏感到一阶 ⇒ **它给不出标定好的 HP 值**，`σQ/σy`/`R²c_agg` 也跨臂不可比。
> 分析里为此加了 `R²c*`（=corr_pool²，允许一次全局重标定）、`成对acc`、`CE(k*)−H` 与 `k*`（尺度诊断）。
> 结论见 `docs/qnet_rollout_ranking_loss_20261105.md`：**幅度是目标的自由规范，ranking loss 买不到它。**

## 关键设计

* **局面侧预计算**：`QActionNet.train_encoder=False` 时 `state_emb` 与动作无关、encoder 恒 eval
  ⇒ 对 172,752 帧**预计算一次** `state_emb`（128 维 f32，88 MB），训练/分析按帧号 gather。
  与逐 batch 跑 encoder 等价（`--build` 里有重算自检）。
* **臂**（`ARM_LABELS`）：
  - `rr_s1` / `rr_s2`：标签 = 每条候选自己的 rollout 分（主臂）
  - `term_multi`：**控制臂** —— 同一批样本（每候选一条），标签 = 该决策点的 terminal 值
    （同局面所有候选同标签）⇒ 隔离"换标签"与"换数据量/epoch"
  - `rr_s1_chosen` / `rr_s2_chosen`：**消融臂** —— 有 rollout 标签、但只有 chosen 一条/局面
    ⇒ 隔离"同局面多候选（反事实变化）"这件事本身
  - `term_ref`：现成 `qnet_terminal.pt`（1 条/局面、4 epoch），在同一批留出样本上评测
* **单位**：terminal 与 rollout 标签同尺度（值网 tanh 输出）；**1 标签单位 = 20 HP**，下文 HP = Q×20。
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

from my_ai.az_intent.qnet_action import (  # noqa: E402
    N_CLASS, HOLD, DOWNGRADE, LIGHTNING, UPGRADE_SEEN_CLASSES, encode_ops)

HP = 20.0          # 1 标签单位 = 20 HP
BUILD = 0
UPG_TAG = 100      # 配对分类里"升级"的统一标志（具体塔型不细分）

CLASS_NAME = {0: "建塔Build", 16: "降级Downgrade", 17: "闪电Lightning", 18: "EMP",
              19: "偏转Deflector", 20: "急避Evasion", 21: "基地产速", 22: "基地产蚁",
              23: "HOLD"}
for _c in range(1, 16):
    CLASS_NAME[_c] = f"升级塔型{_c}"
SUPPORTED = (0, 1, 5, 9, 13, 16, 17, 18, 19, 20, 23)     # 数据里有训练信号的类
TABLE_ORDER = (0, 16, 17, 18, 19, 20, 13, 9, 5, 1, 23)   # 表格打印顺序（同前文）

ARM_LABELS = {
    "rr_s1":        ("s1", "all"),
    "rr_s2":        ("s2", "all"),
    "rr_s1_center": ("s1c", "all"),     # 标签 = s1 − 决策内均值（只留反事实部分）
    "rr_s2_center": ("s2c", "all"),
    "term_multi":   ("terminal", "all"),
    "rr_s1_chosen": ("s1", "chosen"),
    "rr_s2_chosen": ("s2", "chosen"),
}
COIN_BUCKETS = [("0-19", 0, 20), ("20-44", 20, 45), ("45-59", 45, 60),
                ("60-74", 60, 75), ("75-89", 75, 90), ("90-119", 90, 120), ("120+", 120, 10 ** 9)]
CD_BUCKETS = [("cd=0(已好)", 0, 0), ("cd1-15(刚放)", 1, 15), ("cd16-35(冷却中)", 16, 35)]
KIND_NAME = {BUILD: "建塔", LIGHTNING: "闪电", DOWNGRADE: "降级", HOLD: "HOLD",
             UPG_TAG: "升级", -1: "其它"}


def cn(c: int) -> str:
    return CLASS_NAME.get(c, f"类{c}")


def hp(x) -> float:
    return float(x) * HP


# ============================================================ 数据构造（--build）

def _iter_games(data_dir: Path):
    for f in sorted(data_dir.glob("az_selfplay_seed9*.cand.jsonl")):
        yield f.name.replace(".cand.jsonl", ""), f


def cmd_build(args) -> None:
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    data, cache, out = Path(args.data), Path(args.cache), Path(args.out_cache)
    out.mkdir(parents=True, exist_ok=True)

    meta = np.load(cache / "meta.npz", allow_pickle=True)
    counts = np.asarray(meta["counts"], dtype=np.int64)
    names = [str(x) for x in meta["names"]]
    games = list(_iter_games(data))
    assert len(games) == len(counts), (len(games), len(counts))
    for (stem, _), nm in zip(games, names):
        assert stem == nm, (stem, nm)
    N = int(counts.sum())
    gstart = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    print(f"[rr:build] {len(games)} 局 / {N} 个决策点  device={dev}", flush=True)

    # ---------- 1) state_emb（冻结 encoder） ----------
    from my_ai.az_intent.az_selfplay import load_three_models
    _, _, vm = load_three_models(args.encoder_ckpt)
    vm.eval().to(dev)
    board = np.load(cache / "board.npy", mmap_mode="r")
    stats = np.load(cache / "stats.npy", mmap_mode="r")
    assert board.shape[0] == N, (board.shape, N)

    emb = np.empty((N, 128), dtype=np.float32)
    v_pred = np.empty(N, dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, N, args.build_batch):
            j = np.arange(i, min(i + args.build_batch, N))
            bb = torch.from_numpy(np.asarray(board[j], dtype=np.float32)).to(dev)
            ss = torch.from_numpy(np.asarray(stats[j], dtype=np.float32)).to(dev)
            d = vm(bb, ss)
            emb[j] = d["state_emb"].float().cpu().numpy()
            v_pred[j] = d["value"].float().cpu().numpy().reshape(-1)
            if (i // args.build_batch) % 40 == 0:
                print(f"[rr:build] emb {i}/{N}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"[rr:build] state_emb 完成 {N} 帧 ({(time.time() - t0):.0f}s)  "
          f"V(s) mean={v_pred.mean():+.4f} std={v_pred.std():.4f}", flush=True)
    np.save(out / "state_emb.npy", emb)
    np.save(out / "dec_v_pred.npy", v_pred)

    # 自检：预计算 emb 与逐帧 encoder 前向一致
    chk = np.random.default_rng(0).choice(N, 16, replace=False)
    with torch.no_grad():
        bb = torch.from_numpy(np.asarray(board[chk], dtype=np.float32)).to(dev)
        ss = torch.from_numpy(np.asarray(stats[chk], dtype=np.float32)).to(dev)
        ref = vm(bb, ss)["state_emb"].float().cpu().numpy()
    dmax = float(np.abs(emb[chk] - ref).max())
    rel = dmax / float(emb.std())
    print(f"[rr:build] 自检 state_emb 重算 max|Δ|={dmax:.3e}（相对 state_emb std = {rel:.2e}）"
          f" {'✅ batch 归约顺序噪声' if rel < 1e-3 else '⚠️ 疑似逻辑不一致'}；"
          f"state_emb std={emb.std():.4f}", flush=True)

    # ---------- 2) 解析全部候选 ----------
    n_cand = np.zeros(N, dtype=np.int16)
    chosen_idx = np.zeros(N, dtype=np.int16)
    per_game = []
    tot = 0
    t0 = time.time()
    for gi, (stem, cf) in enumerate(games):
        cl = [json.loads(l) for l in open(cf, encoding="utf-8") if l.strip()]
        assert len(cl) == counts[gi], (stem, len(cl), counts[gi])
        acts, s1s, s2s, frs = [], [], [], []
        for i, d in enumerate(cl):
            cands = d.get("cand") or []
            a1 = d.get("s1") or []
            a2 = d.get("s2") or []
            n = len(cands)
            assert n == len(a1) == len(a2), (stem, i, n, len(a1), len(a2))
            g = int(gstart[gi]) + i
            n_cand[g] = n
            ci = int(d.get("chosen_idx", -1))
            chosen_idx[g] = ci if 0 <= ci < n else -1
            for b_, v1, v2 in zip(cands, a1, a2):
                acts.append(encode_ops(b_))
                s1s.append(float(v1))
                s2s.append(float(v2))
                frs.append(g)
        per_game.append((
            np.stack(acts).astype(np.float16) if acts else np.zeros((0, N_CLASS), np.float16),
            np.asarray(s1s, dtype=np.float32),
            np.asarray(s2s, dtype=np.float32),
            np.asarray(frs, dtype=np.int32),
        ))
        tot += len(acts)
        if gi % 40 == 0:
            print(f"[rr:build] 解析 {gi}/{len(games)} 局, 累计 {tot} 条  ({time.time() - t0:.0f}s)",
                  flush=True)
    print(f"[rr:build] 样本合计 {tot:,} 条（{tot / N:.2f} 条/决策点）", flush=True)

    # ---------- 3) 写 memmap ----------
    def _write(name, dtype, shape, getter):
        mm = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
        o = 0
        for blk in per_game:
            arr = getter(blk)
            mm[o:o + len(arr)] = arr
            o += len(arr)
        mm.flush()
        del mm
        print(f"[rr:build] 写完 {name} {shape}", flush=True)

    _write("samp_action", np.float16, (tot, N_CLASS), lambda b: b[0])
    _write("samp_s1", np.float32, (tot,), lambda b: b[1])
    _write("samp_s2", np.float32, (tot,), lambda b: b[2])
    _write("samp_frame", np.int32, (tot,), lambda b: b[3])

    off = np.zeros(N + 1, dtype=np.int64)
    pos = 0
    for g in range(N):
        off[g] = pos
        pos += int(n_cand[g])
    off[N] = pos
    assert pos == tot, (pos, tot)
    np.save(out / "samp_off.npy", off)
    np.save(out / "dec_n_cand.npy", n_cand)
    np.save(out / "dec_chosen_idx.npy", chosen_idx)

    for nm in ("coins", "cd_lightning", "label_terminal", "player"):
        a = np.load(cache / f"{nm}.npy")
        np.save(out / f"dec_{nm}.npy", a)
    print(f"[rr:build] 拷贝 coins/cd/label_terminal/player", flush=True)

    # ---------- 4) 对齐自检：cache 的 chosen 向量 vs jsonl 推的 ----------
    chosen_vec = np.load(cache / "action.npy", mmap_mode="r")
    A_all = np.load(out / "samp_action.npy", mmap_mode="r")
    bad = checked = 0
    for g in range(N):
        ci = int(chosen_idx[g])
        if ci < 0:
            continue
        v = np.asarray(A_all[off[g] + ci], dtype=np.float32)
        ref = np.asarray(chosen_vec[g], dtype=np.float32)
        checked += 1
        if not np.array_equal(v, ref):
            bad += 1
            if bad <= 3:
                print(f"[rr:build] ⚠️ 不对齐 frame={g}: {v} vs {ref}", flush=True)
    print(f"[rr:build] 对齐自检：{checked:,} 帧里 chosen 动作向量不一致 {bad} 帧 "
          f"{'✅' if bad == 0 else '❌'}", flush=True)

    np.savez(out / "meta.npz", counts=counts, names=np.asarray(names),
             n_frame=N, n_sample=tot)
    print(f"[rr:build] 完成 → {out}", flush=True)


def load_rr_cache(out_cache: str):
    C = Path(out_cache)
    meta = np.load(C / "meta.npz", allow_pickle=True)
    counts = np.asarray(meta["counts"], dtype=np.int64)
    return {
        "emb": np.load(C / "state_emb.npy"),
        "action": np.load(C / "samp_action.npy"),
        "s1": np.load(C / "samp_s1.npy"),
        "s2": np.load(C / "samp_s2.npy"),
        "frame": np.load(C / "samp_frame.npy"),
        "off": np.load(C / "samp_off.npy"),
        "n_cand": np.load(C / "dec_n_cand.npy"),
        "chosen_idx": np.load(C / "dec_chosen_idx.npy"),
        "coins": np.load(C / "dec_coins.npy"),
        "cd": np.load(C / "dec_cd_lightning.npy"),
        "term": np.load(C / "dec_label_terminal.npy"),
        "player": np.load(C / "dec_player.npy"),
        "v_pred": np.load(C / "dec_v_pred.npy"),
        "counts": counts,
        "n_frame": int(counts.sum()),
        "n_sample": int(np.asarray(meta["n_sample"])),
        "names": [str(x) for x in meta["names"]],
    }


# ============================================================ 模型

class QNetEmb(nn.Module):
    """= `QActionNet` 的 action_mlp + q_head（输入侧改成预计算的 state_emb(128)）。

    层与 `QActionNet` 逐层同构、`state_dict` 的 key 也一致（`action_mlp.*` / `q_head.*`），
    存出的 ckpt 与 `qnet_action.load_qnet_scorer` 兼容。
    """

    def __init__(self, state_dim: int = 128, action_dim: int = N_CLASS,
                 action_emb: int = 64, head_dim: int = 128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_mlp = nn.Sequential(nn.Linear(action_dim, action_emb), nn.ReLU())
        self.q_head = nn.Sequential(
            nn.Linear(self.state_dim + action_emb, head_dim), nn.ReLU(),
            nn.Linear(head_dim, 1),
        )

    def forward(self, se, a):
        return self.q_head(torch.cat([se, self.action_mlp(a)], dim=1)).squeeze(-1)


def load_emb_ckpt(path: str, dev, state_dim: int = 128) -> QNetEmb:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    # 从 state_dict 形状反推维度（容量对照臂的 action_emb / head_dim 与默认不同）
    a_emb = int(sd["action_mlp"]["0.weight"].shape[0])
    h_dim = int(sd["q_head"]["0.weight"].shape[0])
    state_dim = int(sd["q_head"]["0.weight"].shape[1]) - a_emb
    m = QNetEmb(state_dim, N_CLASS, action_emb=a_emb, head_dim=h_dim).to(dev)
    m.action_mlp.load_state_dict(sd["action_mlp"])
    m.q_head.load_state_dict(sd["q_head"])
    m.eval()
    return m


# ============================================================ 训练

def cmd_train(args) -> None:
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    D = load_rr_cache(args.out_cache)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    arm = args.arm
    lab_kind, samp_kind = ARM_LABELS[arm]
    frame = D["frame"]
    off, chosen_idx = D["off"], D["chosen_idx"]
    if samp_kind == "all":
        sel = np.arange(D["n_sample"])
    else:
        g = np.arange(D["n_frame"])
        ok = chosen_idx >= 0
        sel = np.sort(off[g[ok]] + chosen_idx[ok])
    frame_sel = frame[sel]
    if lab_kind in ("s1", "s2"):
        lab = D[lab_kind][sel].astype(np.float32)
    elif lab_kind in ("s1c", "s2c"):
        # 只留反事实部分：s1 − 该决策点的候选均值（决策内均值）
        base = np.asarray(D[lab_kind[:2]], dtype=np.float64)
        cnt_seg = np.diff(off).astype(np.float64)
        sums = np.add.reduceat(base, off[:-1])
        decm = (sums / cnt_seg).astype(np.float32)
        lab = (base[sel] - decm[frame_sel]).astype(np.float32)
    else:
        lab = D["term"][frame_sel].astype(np.float32)
    print(f"[rr:{arm}] label={lab_kind} 样本={samp_kind}  n={len(sel):,}  "
          f"mean={lab.mean():+.5f} std={lab.std():.5f} ({lab.std()*HP:.2f} HP)", flush=True)

    counts = D["counts"]
    offs_g = np.concatenate([[0], np.cumsum(counts)])
    rng = np.random.default_rng(0)                       # 与 qnet_action 同口径（seed=0）
    gi = rng.permutation(len(counts))
    val_g = set(int(x) for x in gi[:args.val_games])
    game_of = np.searchsorted(offs_g, frame_sel, side="right") - 1
    is_val = np.isin(game_of, np.fromiter(val_g, dtype=np.int64))
    tr = np.nonzero(~is_val)[0]
    va = np.nonzero(is_val)[0]
    print(f"[rr:{arm}] train {len(tr):,} / val {len(va):,}（{len(val_g)} 局留出）", flush=True)

    emb = D["emb"]                       # (N,128) f32，整块进内存
    act = D["action"]                    # (nS,24) f16
    model = QNetEmb().to(dev)
    print(f"[rr:{arm}] 可训参数 {sum(p.numel() for p in model.parameters()):,}"
          f"（encoder 冻结、state_emb 预计算）", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    def predict(idx, bs=16384) -> np.ndarray:
        model.eval()
        o = np.empty(len(idx), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]
                se = torch.from_numpy(emb[frame_sel[j]]).to(dev)
                aa = torch.from_numpy(np.asarray(act[sel[j]], dtype=np.float32)).to(dev)
                o[i:i + len(j)] = model(se, aa).cpu().numpy()
        return o

    def evalset(idx):
        p, t = predict(idx), lab[idx]
        mse = float(((p - t) ** 2).mean())
        var = float(((t - t.mean()) ** 2).mean())
        r = {"n": int(len(idx)), "mse": mse,
             "r2": 1.0 - mse / var if var > 0 else float("nan"),
             "corr": float(np.corrcoef(p, t)[0, 1]) if len(idx) > 2 and p.std() > 0
             else float("nan")}
        if idx is va:
            # 决策内（同局面换动作）指标：val 样本按决策点连续 ⇒ 直接分段
            w = _within_metrics(p.astype(np.float64), t.astype(np.float64), v_bounds)
            r.update({"r2c": w.get("r2c", float("nan")),
                      "spearman": w.get("spearman", float("nan")),
                      "top1": w.get("top1", float("nan")),
                      "regret_hp": w.get("regret_hp", float("nan"))})
        return r

    v_bounds = _seg_bounds(frame_sel[va])

    base = evalset(va)
    print("[rr:%s] **训练前** val MSE=%.5f R²=%+.4f r=%+.3f"
          % (arm, base["mse"], base["r2"], base["corr"]), flush=True)

    hist, best = [], (1e9, -1)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.default_rng(args.seed * 1000 + ep).permutation(len(tr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            j = tr[perm[i:i + args.batch_size]]
            se = torch.from_numpy(emb[frame_sel[j]]).to(dev, non_blocking=True)
            aa = torch.from_numpy(np.asarray(act[sel[j]], dtype=np.float32)).to(dev, non_blocking=True)
            vv = torch.from_numpy(lab[j]).to(dev, non_blocking=True)
            loss = nn.functional.mse_loss(model(se, aa), vv)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        r = evalset(va)
        hist.append({"epoch": ep, "train_mse": tot / max(nb, 1), **r})
        flag = ""
        if r["mse"] < best[0]:
            best = (r["mse"], ep)
            if args.model:
                torch.save({"action_mlp": model.action_mlp.state_dict(),
                            "q_head": model.q_head.state_dict(),
                            "encoder_ckpt": args.encoder_ckpt,
                            "state_dim": model.state_dim,
                            "label_mode": "terminal" if lab_kind == "terminal"
                            else f"rollout_{lab_kind}",                            "arm": arm, "sample_kind": samp_kind,
                            "epoch": ep, "train_mse": tot / max(nb, 1),
                            "val_mse": r["mse"], "val_r2": r["r2"], "val_corr": r["corr"]},
                           args.model)
            flag = "  <- 保存"
        print("[rr:%s] epoch %2d/%d train MSE=%.5f | val MSE=%.5f R²=%+.4f r=%+.3f | "
              "决策内 R²c=%+.4f Spearman=%+.3f top1=%.1f%% regret=%+.2fHP (%.0fs)%s"
              % (arm, ep, args.epochs, tot / max(nb, 1), r["mse"], r["r2"], r["corr"],
                 r.get("r2c", float("nan")), r.get("spearman", float("nan")),
                 100 * r.get("top1", float("nan")), r.get("regret_hp", float("nan")),
                 time.time() - t0, flag), flush=True)
    print("[rr:%s] 最佳 val MSE=%.5f @epoch %d -> %s" % (arm, best[0], best[1], args.model),
          flush=True)
    json.dump({"arm": arm, "label": lab_kind, "sample": samp_kind, "n": int(len(sel)),
               "hist": hist, "best": {"mse": best[0], "epoch": best[1]},
               "val_games": sorted(val_g)},
              open(args.hist_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ============================================================ ranking loss 训练（2026-11-06 新增）

_PAIR_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _pair_local(n: int):
    """决策内所有 `i<j` 的位置对（按 n 缓存）。"""
    if n not in _PAIR_CACHE:
        _PAIR_CACHE[int(n)] = np.triu_indices(int(n), 1)
    return _PAIR_CACHE[int(n)]


def _batch_rows(decs: np.ndarray, off: np.ndarray, n_cand: np.ndarray):
    """把一批决策点展开成 (flat 样本下标 / 段号 / 段长 / 段在 flat 里的起点)。"""
    decs = np.asarray(decs, dtype=np.int64)
    lens = n_cand[decs]
    tot = int(lens.sum())
    cut = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    if tot == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, lens, cut[:-1]
    rows = np.arange(tot, dtype=np.int64) + np.repeat(off[decs] - cut[:-1], lens)
    seg = np.repeat(np.arange(len(decs), dtype=np.int64), lens)
    return rows, seg, lens, cut[:-1]


def _pairs_flat(lens: np.ndarray, base: np.ndarray):
    """批内所有 `(i<j)` 的位置对（相对 flat 坐标）。vectorised：一次 nonzero 搞定 (B,L,L) 上三角。"""
    L = int(lens.max()) if len(lens) else 0
    if L < 2:
        return None
    ii = np.arange(L, dtype=np.int64)
    m = (ii[:, None] < ii[None, :])[None, :, :] \
        & (ii[None, :, None] < lens[:, None, None]) \
        & (ii[None, None, :] < lens[:, None, None])
    bi, i, j = np.nonzero(m)
    bl = base[bi]
    return bl + i, bl + j


def _seg_softmax(x: torch.Tensor, seg: torch.Tensor, B: int) -> tuple[torch.Tensor, torch.Tensor]:
    """按段做 softmax → (概率, log 概率)。段内至少 1 个元素。"""
    m = torch.full((B,), float("-inf"), device=x.device, dtype=x.dtype)
    m = m.scatter_reduce(0, seg, x, reduce="amax", include_self=True)
    e = torch.exp(x - m[seg])
    s = torch.zeros(B, device=x.device, dtype=x.dtype).index_add(0, seg, e)
    logp = (x - m[seg]) - torch.log(s)[seg]
    return torch.exp(logp), logp


def cmd_train_rank(args) -> None:
    """ranking loss 版：标签 = `s1 − 决策内均值`，损失 = listwise softmax CE 或 pairwise hinge。"""
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    D = load_rr_cache(args.out_cache)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arm = args.rank_arm
    frame, off = D["frame"], D["off"]
    N = D["n_frame"]
    n_cand = np.diff(off).astype(np.int64)
    assert len(n_cand) == N, (len(n_cand), N)
    assert int(n_cand.min()) >= 1, int(n_cand.min())

    # ---------- 标签：s1 减决策内均值（只剩反事实部分） ----------
    s1 = D["s1"].astype(np.float64)
    dec_n = np.bincount(frame, minlength=N).astype(np.float64)
    dec_sum = np.bincount(frame, weights=s1, minlength=N)
    assert np.array_equal(dec_n.astype(np.int64), n_cand), "缓存不一致：决策点样本数"
    dec_mean = dec_sum / dec_n
    lab = (s1 - dec_mean[frame]).astype(np.float32)
    chk = np.abs(np.bincount(frame, weights=lab.astype(np.float64), minlength=N)
                 / dec_n).max()
    print(f"[rk:{arm}] label=s1−决策内均值  样本={D['n_sample']:,}  决策点={N:,}  "
          f"std={lab.std():.5f} ({hp(lab.std()):.2f} HP)  决策内均值自检 max|mean|={chk:.1e}",
          flush=True)
    print(f"[rk:{arm}] loss={args.rank_mode}  "
          + (f"tau={args.tau}  目标=softmax(s1c/tau) vs softmax(Q/tau) 的 CE" if args.rank_mode == "listwise"
             else f"margin={args.margin}  loss=mean(max(0, m−(Q_i−Q_j))) on s1_i>s1_j"),
          flush=True)

    # ---------- 按局留出（与 MSE 版同一排列） ----------
    counts = D["counts"]
    offs_g = np.concatenate([[0], np.cumsum(counts)])
    rng = np.random.default_rng(0)
    gi = rng.permutation(len(counts))
    val_g = set(int(x) for x in gi[:args.val_games])
    game_of = np.searchsorted(offs_g, np.arange(N), side="right") - 1
    is_val = np.isin(game_of, np.fromiter(val_g, dtype=np.int64))
    tr_dec = np.nonzero(~is_val)[0]
    va_dec = np.nonzero(is_val)[0]
    print(f"[rk:{arm}] train {len(tr_dec):,} 决策点 / val {len(va_dec):,} 决策点"
          f"（{len(val_g)} 局留出，同 MSE 版 seed0 排列）", flush=True)

    emb = D["emb"]
    act = D["action"]
    model = QNetEmb(action_emb=args.action_emb, head_dim=args.head_dim).to(dev)
    print(f"[rk:{arm}] 可训参数 {sum(p.numel() for p in model.parameters()):,}"
          f"（action_emb={args.action_emb} head_dim={args.head_dim}；encoder 冻结、state_emb 预计算）",
          flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    # ---------- val 集预展开（决策点级，供成对准确率用） ----------
    va_rows, va_seg, va_lens, va_cut = _batch_rows(va_dec, off, n_cand)
    va_frame = frame[va_rows]
    v_bounds = _seg_bounds(va_frame)
    va_y = s1[va_rows]          # 原始 s1（决策内中心化不影响段内指标）

    def _acc_chunks(qv: np.ndarray, chunk: int = 512) -> tuple[float, int]:
        cor = tot = 0
        for i in range(0, len(va_dec), chunk):
            lens = va_lens[i:i + chunk]
            base = va_cut[i:i + chunk] - va_cut[i]
            pr = _pairs_flat(lens, base)
            if pr is None:
                continue
            pi, pj = pr
            yb = va_y[va_cut[i] + np.arange(int(lens.sum()))]
            d = yb[pi] - yb[pj]
            keep = d != 0
            if not keep.any():
                continue
            pi, pj, d = pi[keep], pj[keep], d[keep]
            off0 = va_cut[i]
            diff = qv[off0 + pi] - qv[off0 + pj]
            cor += int((np.sign(diff) == np.sign(d)).sum())
            tot += int(len(d))
        return (cor / tot if tot else float("nan")), tot

    def predict_rows(rows: np.ndarray, bs: int = 16384) -> np.ndarray:
        model.eval()
        o = np.empty(len(rows), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                j = rows[i:i + bs]
                se = torch.from_numpy(np.asarray(emb[frame[j]], dtype=np.float32)).to(dev)
                aa = torch.from_numpy(np.asarray(act[j], dtype=np.float32)).to(dev)
                o[i:i + len(j)] = model(se, aa).detach().cpu().numpy()
        return o

    def val_report() -> dict:
        p = predict_rows(va_rows).astype(np.float64)
        w = _within_metrics(p, va_y.astype(np.float64), v_bounds)
        acc, n_pair = _acc_chunks(p)
        return {"pair_acc": acc, "n_pair": n_pair,
                "corr_pool": w.get("corr_pool", float("nan")),
                "r2c_agg": w.get("r2c_agg", float("nan")),
                "amp_pool": w.get("amp_pool", float("nan")),
                "spearman": w.get("spearman", float("nan")),
                "top1": w.get("top1", float("nan")),
                "top1_nonhold": w.get("top1_nonhold", float("nan")),
                "regret_hp": w.get("regret_hp", float("nan")),
                "regret_hold_hp": w.get("regret_hold_hp", float("nan"))}

    def val_loss() -> float:
        """val 上同口径损失（listwise CE / pairwise hinge），仅作参考读数。"""
        model.eval()
        tot, nb = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va_dec), args.batch_dec):
                decs = va_dec[i:i + args.batch_dec]
                rows, seg, lens, base = _batch_rows(decs, off, n_cand)
                se = torch.from_numpy(np.asarray(emb[frame[rows]], dtype=np.float32)).to(dev)
                aa = torch.from_numpy(np.asarray(act[rows], dtype=np.float32)).to(dev)
                q = model(se, aa)
                if args.rank_mode == "listwise":
                    t_ = len(decs)
                    lp = _seg_softmax(q / args.tau, torch.from_numpy(seg).to(dev), t_)[1]
                    tt = _seg_softmax(torch.from_numpy(lab[rows] / np.float32(args.tau)).to(dev),
                                      torch.from_numpy(seg).to(dev), t_)[0]
                    tot += float(-(tt * lp).sum() / t_)
                else:
                    pr = _pairs_flat(lens, base)
                    if pr is None:
                        continue
                    pi, pj = pr
                    d = lab[rows][pi] - lab[rows][pj]
                    keep = d != 0
                    if not keep.any():
                        continue
                    pi, pj, d = pi[keep], pj[keep], d[keep]
                    sw = d < 0
                    pi, pj = np.where(sw, pj, pi), np.where(sw, pi, pj)
                    dq = q[torch.from_numpy(pi).to(dev)] - q[torch.from_numpy(pj).to(dev)]
                    tot += float(torch.clamp(args.margin - dq, min=0).mean())
                nb += 1
        return tot / max(nb, 1)

    r0 = val_report()
    print("[rk:%s] **训练前** val 成对准确率=%.4f  corr_pool=%+.4f  R²c=%+.3f  幅度=%.2f"
          % (arm, r0["pair_acc"], r0["corr_pool"], r0["r2c_agg"], r0["amp_pool"]), flush=True)

    hist, best = [], (-1.0, -1)
    t_all = time.time()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.default_rng(args.seed * 1000 + ep).permutation(len(tr_dec))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch_dec):
            decs = tr_dec[perm[i:i + args.batch_dec]]
            rows, seg, lens, base = _batch_rows(decs, off, n_cand)
            se = torch.from_numpy(np.asarray(emb[frame[rows]], dtype=np.float32)).to(dev)
            aa = torch.from_numpy(np.asarray(act[rows], dtype=np.float32)).to(dev)
            q = model(se, aa)
            if args.rank_mode == "listwise":
                B = len(decs)
                segt = torch.from_numpy(seg).to(dev)
                yq = torch.from_numpy(lab[rows] / np.float32(args.tau)).to(dev)
                tgt, _ = _seg_softmax(yq, segt, B)
                _, lp = _seg_softmax(q / args.tau, segt, B)
                loss = -(tgt * lp).sum() / B
            else:
                pr = _pairs_flat(lens, base)
                if pr is None:
                    continue
                pi, pj = pr
                d = lab[rows][pi] - lab[rows][pj]
                keep = d != 0
                if not keep.any():
                    continue
                pi, pj, d = pi[keep], pj[keep], d[keep]
                sw = d < 0
                pi, pj = np.where(sw, pj, pi), np.where(sw, pi, pj)
                qi = q[torch.from_numpy(pi).to(dev)]
                qj = q[torch.from_numpy(pj).to(dev)]
                loss = torch.clamp(args.margin - (qi - qj), min=0).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        r = val_report()
        vl = val_loss()
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_loss": vl, **r})
        flag = ""
        if r["pair_acc"] > best[0]:
            best = (r["pair_acc"], ep)
            if args.model:
                torch.save({"action_mlp": model.action_mlp.state_dict(),
                            "q_head": model.q_head.state_dict(),
                            "encoder_ckpt": args.encoder_ckpt,
                            "state_dim": model.state_dim,
                            "label_mode": "rollout_s1_center",
                            "arm": arm, "loss_mode": args.rank_mode,
                            "tau": float(args.tau), "margin": float(args.margin),
                            "epoch": ep, "train_loss": tot / max(nb, 1),
                            "val_pair_acc": r["pair_acc"], "val_corr_pool": r["corr_pool"],
                            "val_r2c": r["r2c_agg"], "val_amp": r["amp_pool"]},
                           args.model)
            flag = "  <- 保存"
        print("[rk:%s] epoch %2d/%d train loss=%.5f val loss=%.5f | 成对acc=%.4f "
              "corr_pool=%+.4f R²c=%+.4f 幅度=%.2f Spearman=%+.3f top1=%.1f%% regret=%+.2fHP (%.0fs)%s"
              % (arm, ep, args.epochs, tot / max(nb, 1), vl, r["pair_acc"],
                 r["corr_pool"], r["r2c_agg"], r["amp_pool"], r["spearman"],
                 100 * r["top1"], r["regret_hp"], time.time() - t0, flag), flush=True)
    print("[rk:%s] 最佳 val 成对准确率=%.4f @epoch %d -> %s（总 %.0fs）"
          % (arm, best[0], best[1], args.model, time.time() - t_all), flush=True)
    json.dump({"arm": arm, "label": "s1_center", "loss_mode": args.rank_mode,
               "tau": float(args.tau), "margin": float(args.margin),
               "n_dec_train": int(len(tr_dec)), "n_dec_val": int(len(va_dec)),
               "hist": hist, "best": {"pair_acc": best[0], "epoch": best[1]},
               "val_games": sorted(val_g)},
              open(args.hist_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ============================================================ 指标工具

def _metrics(pred, tgt) -> dict:
    err = (pred - tgt) ** 2
    var = float(tgt.var())
    return {"n": int(len(tgt)), "mse": float(err.mean()),
            "r2": 1.0 - float(err.mean()) / var if var > 0 else float("nan"),
            "corr": float(np.corrcoef(pred, tgt)[0, 1]) if len(tgt) > 2 and pred.std() > 0
            else float("nan")}


def _seg_bounds(dec_of_sample: np.ndarray) -> np.ndarray:
    """样本已按决策点连续排序 ⇒ 返回段边界（长度 n_seg+1）。"""
    if len(dec_of_sample) == 0:
        return np.zeros(1, dtype=np.int64)
    change = np.nonzero(np.diff(dec_of_sample) != 0)[0] + 1
    return np.concatenate([[0], change, [len(dec_of_sample)]]).astype(np.int64)


def _pair_acc(pred, tgt, bounds: np.ndarray, chunk: int = 2048) -> tuple[float, int]:
    """决策内**成对排序准确率**（尺度无关）：`sign(Q_i−Q_j)` 与 `sign(y_i−y_j)` 一致的比例。

    只统计 `y_i ≠ y_j` 的对（`y_i == y_j` 没有排序信息）。因为尺度无关，可以直接比较
    "幅度自由"的 ranking loss 臂与 MSE 臂。
    """
    pred = np.asarray(pred, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    lens = np.diff(bounds).astype(np.int64)
    cor = tot = 0
    for i in range(0, len(lens), chunk):
        pr = _pairs_flat(lens[i:i + chunk], bounds[i:i + chunk])
        if pr is None:
            continue
        pi, pj = pr
        d = tgt[pi] - tgt[pj]
        keep = d != 0
        if not keep.any():
            continue
        pi, pj, d = pi[keep], pj[keep], d[keep]
        cor += int((np.sign(pred[pi] - pred[pj]) == np.sign(d)).sum())
        tot += int(len(d))
    return (cor / tot if tot else float("nan")), tot


def _ce_grid(q, y, bounds: np.ndarray, tau: float, ks: np.ndarray):
    """把 Q 乘 k 后，在 listwise CE（`target = softmax(y/τ)`）下的逐决策点平均 CE。

    返回 `(ks, CE(k), H)`；`H` = target 的平均熵 = **完美模型的 CE 下限**。
    `CE(k*) − H` 是"尺度最优时还剩多少 CE"，`k*` 是 CE 最优的缩放系数
    （`k* ≈ 1` ⇒ 该网给出的幅度已经是这个目标的尺度最优）。
    段必须连续且非空（`bounds` 严格递增）。
    """
    q = np.asarray(q, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    b0 = bounds[:-1].astype(np.int64)
    dec = np.repeat(np.arange(len(b0), dtype=np.int64), np.diff(bounds))
    z = y / tau
    mz = np.maximum.reduceat(z, b0)
    e = np.exp(z - mz[dec])
    t = e / np.add.reduceat(e, b0)[dec]                    # target 概率
    tl = np.where(t > 0, t * np.log(np.maximum(t, 1e-300)), 0.0)
    H = float(-np.add.reduceat(tl, b0).mean())
    inv = q / tau
    out = np.empty(len(ks), dtype=np.float64)
    for i, k in enumerate(np.asarray(ks, dtype=np.float64)):
        li = k * inv
        ml = np.maximum.reduceat(li, b0)
        el = np.exp(li - ml[dec])
        lse = ml + np.log(np.add.reduceat(el, b0))
        out[i] = float((lse - np.add.reduceat(t * li, b0)).mean())
    return np.asarray(ks, dtype=np.float64), out, H


def _dec_regret(pred, tgt, bounds: np.ndarray, min_cand: int = 3,
                min_spread: float = 1e-3):
    """逐决策点 regret（HP 之前的标签单位），过滤口径与 `_within_metrics` 完全一致。

    过滤只依赖 `tgt`/候选数（与 `pred` 无关）⇒ 不同臂的 regret 向量是**同一批决策点、同序**
    ⇒ 可以直接做配对比较。
    """
    lens = np.diff(bounds).astype(np.int64)
    pred = np.asarray(pred, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    idx = np.arange(len(tgt))
    pred, tgt, nb, idx, _ = _compact(pred, tgt, bounds, lens >= min_cand, idx, None)
    _, _, var = _seg_quantities(tgt, nb)
    pred, tgt, nb, idx, _ = _compact(pred, tgt, nb, var > float(min_spread) ** 2, idx, None)
    b0, b1 = nb[:-1], nb[1:]
    seg_id = np.repeat(np.arange(len(b0)), b1 - b0)

    def amax(v):
        o = np.lexsort((-v, seg_id))
        return o[np.searchsorted(seg_id[o], np.arange(len(b0)))]

    return tgt[amax(tgt)] - tgt[amax(pred)]


def _compact(pred, tgt, bounds, keep, idx=None, kind=None):
    """丢掉 keep=False 的段，并把数组重映射到压缩坐标。"""
    lens = (bounds[1:] - bounds[:-1]).astype(np.int64)
    if not keep.all():
        mask = np.repeat(keep, lens)
        pred, tgt = pred[mask], tgt[mask]
        if idx is not None:
            idx = idx[mask]
        if kind is not None:
            kind = kind[mask]
    nb = np.concatenate([[0], np.cumsum(lens[keep])]).astype(np.int64)
    return pred, tgt, nb, idx, kind


def _take_segments(pred, tgt, bounds, seg_keep, kind=None):
    """按"决策点"筛选样本（seg_keep 是长度 n_seg 的 bool）。"""
    pred, tgt, nb, _, k2 = _compact(np.asarray(pred, dtype=np.float64),
                                    np.asarray(tgt, dtype=np.float64),
                                    bounds, np.asarray(seg_keep, dtype=bool), None, kind)
    return pred, tgt, nb, k2


def _seg_quantities(tgt, bounds):
    """每段的 n / Σ / Σ² → (n, mean, var)。"""
    lens = (bounds[1:] - bounds[:-1]).astype(np.int64)
    n = lens.astype(np.float64)
    c = np.concatenate([[0.0], np.cumsum(tgt, dtype=np.float64)])
    s1 = c[bounds[1:]] - c[bounds[:-1]]
    cc = np.concatenate([[0.0], np.cumsum(tgt * tgt, dtype=np.float64)])
    s2 = cc[bounds[1:]] - cc[bounds[:-1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.maximum(s2 - s1 * s1 / n, 0.0) / n
    return n, s1 / n, var


def _within_metrics(pred, tgt, bounds: np.ndarray, min_cand: int = 3,
                    min_spread: float = 1e-3, kind=None) -> dict:
    """决策内（同局面换动作）指标。

    * `min_cand`：只统计候选数 ≥ 3 的决策点（2 条时 Spearman 恒 ±1、无信息）。
    * `min_spread`：只统计 label 在决策内 std ≥ min_spread 的决策点
      （不同 bundle 走出**完全相同**的状态时 label 会严格相等，这类决策点没有反事实信号）。
    * `kind`：候选类型数组（可选）⇒ 额外给"无脑选 HOLD / 选均值"两个基线。
    """
    tgt = np.asarray(tgt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    lens_f = (bounds[1:] - bounds[:-1]).astype(np.int64)
    n_dec_all = len(lens_f)
    keep = lens_f >= min_cand
    if not keep.any():
        return {"n_dec": 0, "n_dec_all": int(n_dec_all), "n_dec_zero": 0}
    idx = np.arange(len(tgt))
    pred, tgt, bounds, idx, kind = _compact(pred, tgt, bounds, keep, idx, kind)
    _, _, var = _seg_quantities(tgt, bounds)
    keep2 = var > float(min_spread) ** 2
    n_zero = int((~keep2).sum())
    if not keep2.any():
        return {"n_dec": 0, "n_dec_all": int(n_dec_all), "n_dec_zero": n_zero}
    pred, tgt, bounds, idx, kind = _compact(pred, tgt, bounds, keep2, idx, kind)
    b0, b1 = bounds[:-1], bounds[1:]
    n = (b1 - b0).astype(np.float64)
    seg_len = (b1 - b0).astype(np.int64)
    seg_id = np.repeat(np.arange(len(b0)), seg_len)

    def segsum(x):
        c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
        return c[b1] - c[b0]

    sx, sy = segsum(pred), segsum(tgt)
    sxx, syy, sxy = segsum(pred * pred), segsum(tgt * tgt), segsum(pred * tgt)
    with np.errstate(invalid="ignore", divide="ignore"):
        vx, vy = n * sxx - sx * sx, n * syy - sy * sy
        r = np.where((vx > 1e-18) & (vy > 1e-18), (n * sxy - sx * sy) / np.sqrt(vx * vy), np.nan)
        ss_tot = syy - sy * sy / n
        ss_res = (syy - 2 * sxy + sxx) - (sy * sy - 2 * sx * sy + sx * sx) / n
        r2c = np.where(ss_tot > 1e-18, 1.0 - ss_res / ss_tot, np.nan)

    # 段内秩 → 段内 Spearman（lexsort: 主键 seg、次键值）
    def rank_in_seg(v):
        order = np.lexsort((v, seg_id))
        rk = np.empty(len(v), dtype=np.float64)
        rk[order] = np.arange(len(v), dtype=np.float64) - np.repeat(b0, seg_len)
        return rk
    rx, ry = rank_in_seg(pred), rank_in_seg(tgt)
    sr_x, sr_y = segsum(rx), segsum(ry)
    sxx2, syy2, sxy2 = segsum(rx * rx), segsum(ry * ry), segsum(rx * ry)
    with np.errstate(invalid="ignore", divide="ignore"):
        vx2, vy2 = n * sxx2 - sr_x * sr_x, n * syy2 - sr_y * sr_y
        rho = np.where((vx2 > 1e-18) & (vy2 > 1e-18),
                       (n * sxy2 - sr_x * sr_y) / np.sqrt(vx2 * vy2), np.nan)

    # 段内 argmax（lexsort: 主键 seg、次键 −值 ⇒ 每段第一个即 argmax）
    def argmax_in_seg(v):
        order = np.lexsort((-v, seg_id))
        return order[np.searchsorted(seg_id[order], np.arange(len(b0)))]

    def argmin_in_seg(v):
        order = np.lexsort((v, seg_id))
        return order[np.searchsorted(seg_id[order], np.arange(len(b0)))]

    ay, ax = argmax_in_seg(tgt), argmax_in_seg(pred)
    regret = tgt[ay] - tgt[ax]
    # 池化（先按段去均值再拼起来）：corr_pool 是"决策内排序"的单一读数；beta_pool 是尺度
    pc = pred - np.repeat(sx / n, seg_len)
    tc = tgt - np.repeat(sy / n, seg_len)
    vp, vt = float(pc.var()), float(tc.var())
    corr_pool = float(np.corrcoef(pc, tc)[0, 1]) if vp > 0 and vt > 0 else float("nan")
    beta_pool = float((pc * tc).mean() / vt) if vt > 0 else float("nan")
    amp_pool = float(np.sqrt(vp / vt)) if vt > 0 else float("nan")   # 幅度比 σ_Q / σ_label
    out = {
        "n_dec": int(len(n)), "n_dec_all": int(n_dec_all), "n_dec_zero": n_zero,
        "n_samp": int(n.sum()),
        "r2c": float(np.nanmean(r2c)), "r_c": float(np.nanmean(r)),
        "spearman": float(np.nanmean(rho)),
        "r2c_agg": float(1.0 - ss_res.sum() / ss_tot.sum()) if ss_tot.sum() > 0 else float("nan"),
        "corr_pool": corr_pool, "beta_pool": beta_pool, "amp_pool": amp_pool,
        "top1": float((ay == ax).mean()),
        "top1_base": float(np.mean(1.0 / n)),          # 随机基线（1/候选数）
        "regret_hp": hp(regret.mean()),
        "spread_hp": hp(float(np.mean(tgt[ay] - tgt[argmin_in_seg(tgt)]))),
    }
    if kind is not None:
        k = np.asarray(kind)
        out["top1_num_hold"] = float(np.mean(k[ay] == HOLD))
        is_hold = k == HOLD
        # "无脑选 HOLD"基线：段内有 HOLD 候选就选最好的 HOLD，否则退回段均值
        has_hold = np.bincount(seg_id, weights=is_hold.astype(np.float64),
                               minlength=len(n)) > 0
        y_hold = np.where(is_hold, tgt, -np.inf)
        order = np.lexsort((-y_hold, seg_id))
        bh = order[np.searchsorted(seg_id[order], np.arange(len(n)))]
        regret_hold = np.where(has_hold, tgt[ay] - tgt[bh],
                               tgt[ay] - (sy / n))
        out["regret_hold_hp"] = hp(float(regret_hold.mean()))
        out["regret_mean_hp"] = hp(float((tgt[ay] - sy / n).mean()))
        # 只在"label 的 argmax 不是 HOLD"的决策点上看 top-1（HOLD 先验不算本事）
        m = ~is_hold[ay]
        if m.sum() > 0:
            out["n_dec_nonhold"] = int(m.sum())
            out["top1_nonhold"] = float((ay[m] == ax[m]).mean())
            out["top1_base_nonhold"] = float(np.mean(1.0 / n[m]))
            out["regret_nonhold_hp"] = hp(float(regret[m].mean()))
    return out


def _dec_type_means(vals, dec, kind, types) -> np.ndarray:
    """每个决策点按候选类型取均值 → (N_dec, len(types))，缺失为 nan。"""
    N = int(dec.max()) + 1
    out = np.full((N, len(types)), np.nan, dtype=np.float64)
    for i, t in enumerate(types):
        m = kind == t
        if not m.any():
            continue
        s = np.bincount(dec[m], weights=np.asarray(vals, dtype=np.float64)[m], minlength=N)
        c = np.bincount(dec[m], minlength=N).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, i] = np.where(c > 0, s / c, np.nan)
    return out


def _classify_bundles(A: np.ndarray) -> np.ndarray:
    """按优先级给每个候选打单一类型：闪电 > 建塔 > 降级 > 升级 > HOLD（其余 -1）。"""
    out = np.full(len(A), -1, dtype=np.int16)
    has_l = A[:, LIGHTNING] > 0
    has_b = A[:, BUILD] > 0
    has_d = A[:, DOWNGRADE] > 0
    up = A[:, list(UPGRADE_SEEN_CLASSES)].sum(axis=1) > 0
    hold = A[:, HOLD] > 0
    out[hold & ~has_l & ~has_b & ~has_d & ~up] = HOLD
    out[up & (out < 0)] = UPG_TAG
    out[has_d & (out < 0)] = DOWNGRADE
    out[has_b & (out < 0)] = BUILD
    out[has_l & (out < 0)] = LIGHTNING
    return out


def _spearman(a, b) -> float:
    ra = np.argsort(np.argsort(np.asarray(a, dtype=np.float64))).astype(np.float64)
    rb = np.argsort(np.argsort(np.asarray(b, dtype=np.float64))).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


# ============================================================ 探针

@torch.no_grad()
def _q_probe(model, emb, frames, probes, dev, bs=4096) -> np.ndarray:
    """Q(s, probe_k) → (n_frame, K)。"""
    K = len(probes)
    P = torch.from_numpy(np.asarray(probes, dtype=np.float32)).to(dev)
    outp = np.empty((len(frames), K), dtype=np.float32)
    for i in range(0, len(frames), bs):
        j = frames[i:i + bs]
        se = torch.from_numpy(np.asarray(emb[j], dtype=np.float32)).to(dev)
        q = model.q_head(torch.cat([se.repeat_interleave(K, 0),
                                    model.action_mlp(P.repeat(len(j), 1))], dim=1)).view(len(j), K)
        outp[i:i + len(j)] = q.cpu().numpy()
    return outp


def _grad_at(model, emb, frames, vec, dev, bs=4096) -> tuple[np.ndarray, np.ndarray]:
    """∂Q/∂a 在给定动作点 vec（一般 = HOLD one-hot）→ (n,24) 与 Q(s,vec) → (n,)。"""
    g_out = np.empty((len(frames), N_CLASS), dtype=np.float32)
    q_out = np.empty(len(frames), dtype=np.float32)
    for i in range(0, len(frames), bs):
        j = frames[i:i + bs]
        se = torch.from_numpy(np.asarray(emb[j], dtype=np.float32)).to(dev)
        a = torch.from_numpy(np.tile(vec, (len(j), 1))).to(dev).requires_grad_(True)
        q = model.q_head(torch.cat([se, model.action_mlp(a)], dim=1)).squeeze(-1)
        g = torch.autograd.grad(q.sum(), a)[0]
        g_out[i:i + len(j)] = g.detach().cpu().numpy()
        q_out[i:i + len(j)] = q.detach().cpu().numpy()
    return g_out, q_out


# ============================================================ 分析

def cmd_analyze(args) -> None:
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    D = load_rr_cache(args.out_cache)
    counts = D["counts"]
    N = D["n_frame"]
    emb = D["emb"]
    coins = D["coins"].astype(np.int64)
    cd = D["cd"].astype(np.int64)
    term = D["term"].astype(np.float32)
    s1s, s2s = D["s1"], D["s2"]
    frame, off, act = D["frame"], D["off"], D["action"]

    offs_g = np.concatenate([[0], np.cumsum(counts)])
    gi = np.random.default_rng(0).permutation(len(counts))
    val_g = set(int(x) for x in gi[:args.val_games])
    dec_val = np.zeros(N, dtype=bool)
    for g in sorted(val_g):
        dec_val[offs_g[g]:offs_g[g + 1]] = True
    print(f"[rr:analyze] N_frame={N:,}  N_sample={D['n_sample']:,}  留出 {len(val_g)} 局 "
          f"({int(dec_val.sum()):,} 帧)", flush=True)

    # ---------- §1 标签方差分解 ----------
    print("\n===== §1 标签方差分解（决策内 vs 决策间）=====", flush=True)
    seg_len_all = np.diff(off)
    dec_mean = {k: np.asarray([v[off[g]:off[g + 1]].mean() for g in range(N)], dtype=np.float32)
                for k, v in (("s1", s1s), ("s2", s2s))}
    lab_decomp = {}
    for nm in ("s1", "s2"):
        arr = np.asarray((s1s if nm == "s1" else s2s))
        within = arr - np.repeat(dec_mean[nm], seg_len_all)
        lab_decomp[nm] = {"std_total": float(arr.std()), "std_within": float(within.std()),
                          "std_between": float(dec_mean[nm].std()),
                          "frac_within_var": float(within.var() / arr.var())}
        print(f"  {nm:>8}: std={arr.std():.4f} ({hp(arr.std()):5.2f} HP)  "
              f"决策内 {within.std():.4f} ({hp(within.std()):5.2f} HP)  "
              f"决策间 {dec_mean[nm].std():.4f} ({hp(dec_mean[nm].std()):5.2f} HP)  "
              f"within 方差占比 {within.var()/arr.var()*100:5.1f}%", flush=True)
    lab_decomp["terminal"] = {"std_total": float(term.std()), "std_within": 0.0,
                              "std_between": float(term.std()), "frac_within_var": 0.0}
    print(f"  {'terminal':>8}: std={term.std():.4f} ({hp(term.std()):5.2f} HP)  "
          f"决策内 0（**同一局面所有候选共用一个标签**）", flush=True)
    res = {"lab_decomp": lab_decomp, "arms": {}}

    # ---------- §1b 编码天花板：给定 (局面, 24 维多重集) 最多能解释多少决策内方差 ----------
    # 同一决策点里，两个候选可能有**完全相同的 24 维多重集**（例如都在不同格子建同一类塔）
    # ⇒ 任何 Q(s, multiset) 都不可能区分它们；这部分方差是编码的硬上限。
    print("\n===== §1b 编码天花板（(局面, 24 维动作多重集) 能解释多少决策内方差）=====", flush=True)
    A16 = np.asarray(act, dtype=np.float16)
    _, aid = np.unique(A16, axis=0, return_inverse=True)
    n_uniq_a = int(aid.max()) + 1
    key = frame.astype(np.int64) * n_uniq_a + aid.astype(np.int64)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    cnts = np.diff(np.r_[starts, len(ks)]).astype(np.float64)
    ceiling = {"n_uniq_action": n_uniq_a,
               "frac_singleton_samp": float(cnts[cnts == 1].sum() / cnts.sum())}
    for nm, arr in (("s1", s1s), ("s2", s2s)):
        y = np.asarray(arr, dtype=np.float64)[order]
        s_grp = np.add.reduceat(y, starts)
        ss_grp = np.add.reduceat(y * y, starts) - s_grp * s_grp / cnts
        within = y - np.repeat(dec_mean[nm], seg_len_all)[order]
        ss_tot_within = float((within ** 2).sum())
        ceiling[nm] = {"ss_within_group": float(ss_grp.sum()), "ss_total_within": ss_tot_within,
                       "r2_ceiling": 1.0 - float(ss_grp.sum()) / ss_tot_within
                       if ss_tot_within > 0 else float("nan")}
        print(f"  {nm}: 决策内总方差 SS={ss_tot_within:,.1f}  同多重集组内 SS={ss_grp.sum():,.1f}  "
              f"⇒ **任何 Q(s,多重集) 的决策内 R² 上限 = {ceiling[nm]['r2_ceiling']*100:.1f}%**",
              flush=True)
    print(f"  唯一动作多重集 {n_uniq_a:,} 种；候选样本里 {ceiling['frac_singleton_samp']*100:.1f}% "
          f"属于「该决策点内独一份的多重集」（组内无重复 ⇒ 这部分方差理论上可学）", flush=True)
    res["ceiling"] = ceiling
    del A16, aid, key, order, ks, starts, cnts

    # ---------- 载入各臂 ----------
    arms = {}
    for arm in args.arms:
        p = Path(args.out_dir) / f"qnet_{arm}.pt"
        if p.exists():
            arms[arm] = load_emb_ckpt(str(p), dev)
    if args.term_ref and Path(args.term_ref).exists():
        arms["term_ref"] = load_emb_ckpt(args.term_ref, dev)
    print(f"[rr:analyze] 载入 {len(arms)} 个臂: {list(arms)}", flush=True)

    # 自检：term_ref（现成 qnet_terminal.pt）走"预计算 emb"路径 vs 走"真 encoder"路径
    if "term_ref" in arms:
        from my_ai.az_intent.qnet_action import _load_qnet
        cd_dir = Path(args.cache)
        bbranch = np.load(cd_dir / "board.npy", mmap_mode="r")
        sstats = np.load(cd_dir / "stats.npy", mmap_mode="r")
        achosen = np.load(cd_dir / "action.npy", mmap_mode="r")
        m_full = _load_qnet(args.encoder_ckpt, args.term_ref, dev)
        fq = np.random.default_rng(7).choice(N, 64, replace=False)
        qf, qe = [], []
        with torch.no_grad():
            for i in range(0, len(fq), 32):
                j = fq[i:i + 32]
                b = torch.from_numpy(np.asarray(bbranch[j], dtype=np.float32)).to(dev)
                s = torch.from_numpy(np.asarray(sstats[j], dtype=np.float32)).to(dev)
                a = torch.from_numpy(np.asarray(achosen[j], dtype=np.float32)).to(dev)
                qf.append(m_full(b, s, a).cpu().numpy())
                se = torch.from_numpy(np.asarray(emb[j], dtype=np.float32)).to(dev)
                qe.append(arms["term_ref"](se, a).cpu().numpy())
        dq_chk = np.abs(np.concatenate(qf) - np.concatenate(qe)).max()
        print(f"[rr:analyze] 自检 term_ref：emb 路径 vs 真 encoder 路径 max|ΔQ|={dq_chk:.2e} "
              f"({hp(dq_chk):.2e} HP) {'✅' if hp(dq_chk) < 0.05 else '⚠️'}", flush=True)
        del m_full, bbranch, sstats, achosen

    # ---------- 留出样本 ----------
    blocks = [(int(off[offs_g[g]]), int(off[offs_g[g + 1]])) for g in sorted(val_g)]
    merged = [list(blocks[0])]
    for a, b in blocks[1:]:
        if a == merged[-1][1]:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    vsel = np.concatenate([np.arange(a, b) for a, b in merged]) if len(merged) > 1 \
        else np.arange(merged[0][0], merged[0][1])
    vframe = frame[vsel]
    bounds = _seg_bounds(vframe)
    vt1 = s1s[vsel].astype(np.float64)
    vt2 = s2s[vsel].astype(np.float64)
    vterm = term[vframe].astype(np.float64)
    print(f"[rr:analyze] 留出样本 {len(vsel):,} 条 / {len(bounds)-1:,} 个决策点", flush=True)

    def arm_pred(model):
        o = np.empty(len(vsel), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(vsel), 16384):
                j = vsel[i:i + 16384]
                se = torch.from_numpy(emb[frame[j]]).to(dev)
                aa = torch.from_numpy(np.asarray(act[j], dtype=np.float32)).to(dev)
                o[i:i + len(j)] = model(se, aa).cpu().numpy()
        return o.astype(np.float64)

    # ---------- §2 预测精度 ----------
    kind_all = _classify_bundles(np.asarray(act, dtype=np.float32))
    kind = kind_all[vsel]
    ktypes = [LIGHTNING, BUILD, DOWNGRADE, UPG_TAG, HOLD]
    print("\n===== §2 预测精度（留出局 20 局 / 13,096 决策点 / 163,747 候选）=====", flush=True)
    print(f"{'臂':>14} {'整体R²s1':>9} {'整体R²s2':>9} | {'决策内corr_pool':>15} "
          f"{'R²c_agg':>8} {'R²c*':>6} {'幅度比':>7} {'成对acc':>8} {'Spearman':>8} "
          f"{'top1':>6} {'非HOLD top1':>11} {'regret':>7} {'HOLD基线':>8}", flush=True)
    print(f"{'':>14} {'':>9} {'':>9} | {'(s1 去决策均值后)':>15} {'':>8} {'(重标定)':>6} "
          f"{'σQ/σy':>7} {'(尺度无关)':>8} {'':>8} "
          f"{'(基线)':>6} {'':>11} {'(HP)':>7} {'(HP)':>8}", flush=True)
    preds = {}
    for arm, model in arms.items():
        p = arm_pred(model)
        preds[arm] = p
        m1, m2, mt = _metrics(p, vt1), _metrics(p, vt2), _metrics(p, vterm)
        w1 = _within_metrics(p, vt1, bounds, kind=kind)
        w2 = _within_metrics(p, vt2, bounds, kind=kind)
        pa1, _npa = _pair_acc(p, vt1, bounds)
        seg_mean = np.asarray([p[a:b].mean() for a, b in zip(bounds[:-1], bounds[1:])])
        q_within = p - np.repeat(seg_mean, np.diff(bounds))
        between_std = float(np.sqrt(np.average((seg_mean - p.mean()) ** 2, weights=np.diff(bounds))))
        res["arms"][arm] = {
            "r2_s1": m1["r2"], "mse_s1": m1["mse"], "corr_s1": m1["corr"],
            "r2_s2": m2["r2"], "corr_s2": m2["corr"], "r2_term": mt["r2"], "corr_term": mt["corr"],
            "within_s1": w1, "within_s2": w2,
            "pair_acc_s1": pa1, "r2c_scaled": w1["corr_pool"] ** 2,
            "q_within_std": float(q_within.std()), "q_between_std": between_std,
            "q_within_frac": float(q_within.var() / p.var()) if p.var() > 0 else 0.0,
        }
        print(f"{arm:>14} {m1['r2']:+9.4f} {m2['r2']:+9.4f} | {w1['corr_pool']:+15.4f} "
              f"{w1['r2c_agg']:+8.3f} {w1['corr_pool']**2:+6.3f} {w1['amp_pool']:+7.2f} "
              f"{pa1*100:7.2f}% {w1['spearman']:+8.3f} "
              f"{w1['top1']*100:5.1f}% {w1.get('top1_nonhold', float('nan'))*100:10.1f}% "
              f"{w1['regret_hp']:+7.3f} {w1.get('regret_hold_hp', float('nan')):+8.3f}", flush=True)
    wref = _within_metrics(vt1, vt1, bounds, kind=kind)
    # 基线：只看"动作类型"（5 类，完全不看局面）能解释多少决策内排序
    seg_mean1 = np.asarray([vt1[a:b].mean() for a, b in zip(bounds[:-1], bounds[1:])])
    yc_all = vt1 - np.repeat(seg_mean1, np.diff(bounds))
    km = {t: (float(yc_all[kind == t].mean()) if (kind == t).any() else 0.0) for t in ktypes}
    km[-1] = 0.0
    p_kind = np.fromiter((km[int(t)] for t in kind), dtype=np.float64, count=len(kind))
    wk = _within_metrics(p_kind, vt1, bounds, kind=kind)
    pa_kind, _ = _pair_acc(p_kind, vt1, bounds)
    print(f"{'kind-only基线':>14} {'—':>9} {'—':>9} | {wk['corr_pool']:+15.4f} "
          f"{wk['r2c_agg']:+8.3f} {wk['corr_pool']**2:+6.3f} {wk['amp_pool']:+7.2f} "
          f"{pa_kind*100:7.2f}% {wk['spearman']:+8.3f} "
          f"{wk['top1']*100:5.1f}% {wk.get('top1_nonhold', float('nan'))*100:10.1f}% "
          f"{wk['regret_hp']:+7.3f} {wk.get('regret_hold_hp', float('nan')):+8.3f}", flush=True)
    print(f"  （kind-only 基线：只按 5 类动作类型（闪电/建塔/降级/升级/HOLD）给常数，不看局面 ⇒ "
          f"corr_pool={wk['corr_pool']:+.3f} 就是「不动脑子的类型平均」能达到的决策内排序）", flush=True)
    res["kind_baseline"] = wk
    res["kind_means_hp"] = {KIND_NAME[t]: hp(km[t]) for t in ktypes}
    print(f"  （kind 内均值：{ {KIND_NAME[t]: round(hp(km[t]), 2) for t in ktypes} }）", flush=True)
    print(f"  （top1 随机基线 {wref['top1_base']*100:.1f}%；"
          f"label 的 argmax 就是 HOLD 的决策点占 {wref['top1_num_hold']*100:.1f}%；"
          f"无脑选 HOLD 的 regret = {wref['regret_hold_hp']:.3f} HP、regret 上限 = 决策内极差 {wref['spread_hp']:.2f} HP）",
          flush=True)
    print(f"  （决策内 label 极差均值 {wref['spread_hp']:+.2f} HP；"
          f"corr_pool>0 = 同局面换动作的排序学到了；β=Q 的决策内幅度 / label 的决策内幅度）", flush=True)
    res["label_spread_hp"] = wref["spread_hp"]
    res["baselines"] = {k: wref[k] for k in ("top1_base", "top1_num_hold", "regret_hold_hp",
                                            "regret_mean_hp", "top1_base_nonhold")}

    # ---------- §2e 尺度诊断：Q×k 在同一个 listwise CE 下的最优缩放 k* ----------
    # 为什么需要：ranking loss 的 Q 尺度是**自由**的（softmax/hinge 对 Q 整体缩放不敏感到一阶），
    # 所以"幅度比 σQ/σy"和"R²c_agg"跨臂不可比。这里对**每个**臂（含 MSE 臂）都问同一个问题：
    # 把 Q 乘 k 后，同一条 listwise CE（τ=0.1）在哪个 k 最小？k*≈1 ⇒ 该网的幅度已经是尺度最优。
    print("\n===== §2e 尺度诊断：Q×k 在同一个 listwise CE（τ=0.1, target=softmax(s1c/0.1)）下 =====",
          flush=True)
    KGRID = np.round(np.concatenate([np.arange(0.10, 1.001, 0.05),
                                     np.arange(1.10, 5.01, 0.10)]), 4)
    tau_ce = 0.1
    print(f"  网格 k∈[{KGRID[0]:.2f},{KGRID[-1]:.2f}]（{len(KGRID)} 点）；"
          f"**CE−H** = CE 超出目标熵（0 = 完美排序，越大越差；尺度最优时取最小值）；"
          f"**k\\*** = CE 最优缩放；**幅度×k\\*** = 重标定后的 σQ/σy（跨臂可比的幅度）", flush=True)
    print(f"{'臂':>14} {'k*':>6} {'CE(k*)-H':>9} {'CE(1)-H':>9} {'幅度×k*':>9} {'ΔCE(1→k*)':>10}",
          flush=True)
    res["ce_scale"] = {"tau": tau_ce, "ks": KGRID.tolist(), "arms": {}}
    ce_rows = {}
    for arm in arms:
        ks_, ce_, H_ = _ce_grid(preds[arm], vt1, bounds, tau_ce, KGRID)
        i1 = int(np.argmin(np.abs(ks_ - 1.0)))
        kst = float(ks_[int(np.argmin(ce_))])
        amp = float(res["arms"][arm]["within_s1"]["amp_pool"])
        ce_rows[arm] = (kst, float(ce_.min() - H_), float(ce_[i1] - H_), amp * kst)
        res["ce_scale"]["arms"][arm] = {"k_star": kst, "ce_best_minus_H": float(ce_.min() - H_),
                                        "ce_at_1_minus_H": float(ce_[i1] - H_),
                                        "H": H_, "ce_curve": ce_.tolist()}
        print(f"{arm:>14} {kst:6.2f} {ce_.min()-H_:9.4f} {ce_[i1]-H_:9.4f} {amp*kst:9.2f} "
              f"{ce_[i1]-ce_.min():+10.5f}", flush=True)
    ks_, ce_, H_lab = _ce_grid(vt1, vt1, bounds, tau_ce, KGRID)
    i1 = int(np.argmin(np.abs(ks_ - 1.0)))
    print(f"{'label s1(完美)':>14} {1.0:6.2f} {ce_[i1]-H_lab:9.4f} {ce_[i1]-H_lab:9.4f} {1.0:9.2f} "
          f"{0.0:+10.5f}", flush=True)
    ks_, ce_, H_ = _ce_grid(p_kind, vt1, bounds, tau_ce, KGRID)
    i1 = int(np.argmin(np.abs(ks_ - 1.0)))
    print(f"{'kind-only':>14} {ks_[int(np.argmin(ce_))]:6.2f} {ce_.min()-H_:9.4f} "
          f"{ce_[i1]-H_:9.4f} {wk['amp_pool']*ks_[int(np.argmin(ce_))]:9.2f} "
          f"{ce_[i1]-ce_.min():+10.5f}", flush=True)
    print(f"  （目标熵 H={H_lab:.4f} nats/决策点；均匀分布的熵约 ln(n̄)≈{np.log(np.diff(bounds).mean()):.3f}"
          f" ⇒ CE−H 的可压缩范围 ≈ {np.log(np.diff(bounds).mean())-H_lab:.3f} nats）", flush=True)
    res["ce_scale"]["H_label"] = H_lab

    # 多 τ 复核：CE(k*)-H 对 τ 敏感吗？（τ 越小 target 越锐、越看重 argmax）
    taus_ce = [float(x) for x in str(args.ce_taus).split(",") if x.strip()]
    if len(taus_ce) > 1:
        print("\n  ---- 各 τ 下的 CE(k*)-H（尺度最优后的排序质量；nats/决策点，越小越好）----",
              flush=True)
        print(f"{'臂':>16}" + "".join(f"{'τ=' + format(t, 'g'):>12}" for t in taus_ce)
              + f"{'τ=' + format(taus_ce[0], 'g') + ' 的 k*':>12}", flush=True)
        res["ce_scale"]["multi_tau"] = {}
        for arm in list(arms) + ["kind-only"]:
            qq = p_kind if arm == "kind-only" else preds[arm]
            vals, k1 = [], None
            for t_ in taus_ce:
                ks_, ce_, H_ = _ce_grid(qq, vt1, bounds, t_, KGRID)
                vals.append(float(ce_.min() - H_))
                if k1 is None:
                    k1 = float(ks_[int(np.argmin(ce_))])
            res["ce_scale"]["multi_tau"][arm] = dict(zip([str(t) for t in taus_ce], vals))
            print(f"{arm:>16}" + "".join(f"{v:12.4f}" for v in vals) + f"{k1:12.2f}", flush=True)

    # ---------- §2f regret 的配对检验（同一批决策点，配对差的正态近似 CI） ----------
    print("\n===== §2f regret 配对检验（参考臂 %s；同一批决策点做配对差）=====" % args.ref_arm,
          flush=True)
    reg = {a: _dec_regret(preds[a], vt1, bounds) for a in arms}
    n_d = len(reg[next(iter(reg))])
    if args.ref_arm in reg:
        r0 = reg[args.ref_arm]
        print(f"  n_dec={n_d:,}；参考臂 {args.ref_arm} 平均 regret={hp(r0.mean()):.4f} HP；"
              f"列 = 本臂−参考臂 的配对差（负 = 本臂更好）", flush=True)
        print(f"{'臂':>16} {'Δregret(HP)':>12} {'±95%CI':>8} {'胜/平/负':>14} {'配对t':>8}", flush=True)
        res["regret_paired"] = {"ref": args.ref_arm, "n_dec": int(n_d), "arms": {}}
        for arm in arms:
            d = reg[arm] - r0
            se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
            w = int((d < -1e-12).sum())
            l = int((d > 1e-12).sum())
            t = float(d.mean() / se) if se > 0 else float("nan")
            res["regret_paired"]["arms"][arm] = {
                "delta_hp": hp(float(d.mean())), "ci95_hp": hp(1.96 * se),
                "win": w, "tie": int(len(d) - w - l), "loss": l, "t": t}
            print(f"{arm:>16} {hp(float(d.mean())):+12.4f} {hp(1.96*se):8.4f} "
                  f"{w:>6,}/{int(len(d)-w-l):>5,}/{l:>5,} {t:+8.2f}", flush=True)
    else:
        print(f"  （参考臂 {args.ref_arm} 不在本批 arms 里，跳过）", flush=True)

    # ---------- §3a Q 的 within/between ----------
    print("\n===== §3a Q 的「动作价值 / 局面价值」方差分解（留出样本）=====", flush=True)
    print(f"{'臂':>14} {'std(Q)':>9} {'决策内std(HP)':>14} {'决策间std(HP)':>14} {'within占比':>10}",
          flush=True)
    for arm, r in res["arms"].items():
        tot = float(np.sqrt(r["q_within_std"] ** 2 + r["q_between_std"] ** 2))
        print(f"{arm:>14} {tot:9.4f} {hp(r['q_within_std']):14.2f} "
              f"{hp(r['q_between_std']):14.2f} {r['q_within_frac']*100:9.1f}%", flush=True)
    for nm in ("s1", "s2"):
        d = lab_decomp[nm]
        print(f"{'label ' + nm:>14} {d['std_total']:9.4f} {hp(d['std_within']):14.2f} "
              f"{hp(d['std_between']):14.2f} {d['frac_within_var']*100:9.1f}%", flush=True)

    # ---------- §2d 决策内 argmax 的类型分布 ----------
    print("\n===== §2d 决策内 argmax 落在哪类动作上（留出局）=====", flush=True)
    b0, b1 = bounds[:-1], bounds[1:]
    seg_id = np.repeat(np.arange(len(b0)), (b1 - b0))
    def argmax_dec(v):
        order = np.lexsort((-np.asarray(v, dtype=np.float64), seg_id))
        return order[np.searchsorted(seg_id[order], np.arange(len(b0)))]
    def dist(am):
        idx = am
        cnt = {t: int((kind[idx] == t).sum()) for t in ktypes}
        other = int(len(idx) - sum(cnt.values()))
        return cnt, other
    cnt_lab, other_lab = dist(argmax_dec(vt1))
    n_dec = len(b0)
    hdr = f"{'臂':>14}" + "".join(f"{KIND_NAME[t]:>10}" for t in ktypes)
    print(hdr, flush=True)
    def prow(name, cnt, other):
        print(f"{name:>14}" + "".join(f"{cnt[t]/n_dec*100:9.1f}%" for t in ktypes), flush=True)
    prow("label s1", cnt_lab, other_lab)
    cnt_lab2, _ = dist(argmax_dec(vt2))
    prow("label s2", cnt_lab2, 0)
    for arm in arms:
        prow(arm, *dist(argmax_dec(preds[arm])))
    res["argmax_dist"] = {"n_dec": int(n_dec),
                          "label_s1": {KIND_NAME[t]: cnt_lab[t] / n_dec for t in ktypes},
                          **{arm: {KIND_NAME[t]: int((kind[argmax_dec(preds[arm])] == t).sum()) / n_dec
                                   for t in ktypes} for arm in arms}}

    # ---------- §2b ∂Q/∂a 表 ----------
    probes = np.zeros((N_CLASS + 1, N_CLASS), dtype=np.float32)
    probes[0, HOLD] = 1.0
    for c in range(N_CLASS):
        probes[1 + c, c] = 1.0
    hold_vec = probes[0]
    all_frames = np.arange(N)
    tabs = {}
    print("\n===== §2b ∂Q/∂a@HOLD 与 ΔQ（HP，全部 %d 帧）=====" % N, flush=True)
    for arm, model in arms.items():
        q = _q_probe(model, emb, all_frames, probes, dev)
        dq = (q[:, 1:] - q[:, :1]).astype(np.float32)
        g, q_hold = _grad_at(model, emb, all_frames, hold_vec, dev)
        tabs[arm] = {"q_hold": q_hold, "dq": dq, "grad": g}
        res["arms"][arm]["dq_mean"] = dq.mean(axis=0).tolist()
        res["arms"][arm]["grad_mean"] = g.mean(axis=0).tolist()
        res["arms"][arm]["q_hold_mean"] = float(q_hold.mean())
        del q

    print(f"{'类':>4} {'名称':>14}" + "".join(f"{a:>22}" for a in arms), flush=True)
    print(f"{'':>4} {'':>14}" + "".join(f"{'∂Q/∂a':>11}{'ΔQ(s,c)':>11}" for _ in arms), flush=True)
    for c in TABLE_ORDER:
        line = f"{c:>4} {cn(c):>14}"
        for arm in arms:
            line += f"{hp(tabs[arm]['grad'].mean(axis=0)[c]):+11.2f}" \
                    f"{hp(tabs[arm]['dq'].mean(axis=0)[c]):+11.2f}"
        print(line, flush=True)
    print("\n（HP。∂Q/∂a = a=HOLD 处的动作边际；ΔQ(s,c) = Q(s,1_c) − Q(s,HOLD) 的帧平均）", flush=True)

    sup = list(SUPPORTED)
    print("\n===== 各臂 ∂Q/∂a 逐类相关（%d 个有信号的类）=====" % len(sup), flush=True)
    names = list(arms)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = tabs[names[i]]["grad"].mean(axis=0)[sup]
            b = tabs[names[j]]["grad"].mean(axis=0)[sup]
            print(f"  {names[i]:>14} vs {names[j]:>14}: Pearson {np.corrcoef(a, b)[0,1]:+.3f}  "
                  f"Spearman {_spearman(a, b):+.3f}", flush=True)

    # ---------- §3b state-conditional 结构 ----------
    print("\n===== §3b 动作价值的局面敏感度 =====", flush=True)
    affordable = (coins >= 90) & (cd == 0)
    sen = {}
    for arm in arms:
        dq = tabs[arm]["dq"]
        d = {"std": {}, "corr_coins": {}, "cd": {}, "afford": {}}
        for c in (BUILD, DOWNGRADE, LIGHTNING):
            v = dq[:, c].astype(np.float64)
            d["std"][c] = float(v.std())
            d["corr_coins"][c] = float(np.corrcoef(v, coins)[0, 1])
        d["cd"] = {"cd0_light": float(dq[cd == 0, LIGHTNING].mean()),
                   "cdpos_light": float(dq[cd > 0, LIGHTNING].mean()),
                   "cd0_build": float(dq[cd == 0, BUILD].mean()),
                   "cdpos_build": float(dq[cd > 0, BUILD].mean())}
        d["afford"] = {"aff_light": float(dq[affordable, LIGHTNING].mean()),
                       "naff_light": float(dq[~affordable, LIGHTNING].mean()),
                       "aff_build": float(dq[affordable, BUILD].mean()),
                       "naff_build": float(dq[~affordable, BUILD].mean()),
                       "n_aff": int(affordable.sum())}
        sen[arm] = d
    print(f"（可放 = coins≥90 & cd==0，n={int(affordable.sum()):,} 帧）")
    print(f"{'臂':>14} | {'std(ΔQ闪)':>10} {'std(ΔQ建)':>10} {'r(ΔQ闪,coins)':>14} "
          f"{'r(ΔQ建,coins)':>14} | {'闪cd0':>7} {'闪cd>0':>7} {'建cd0':>7} {'建cd>0':>7} | "
          f"{'闪可放':>7} {'闪不可':>7} {'建可放':>7} {'建不可':>7}", flush=True)
    for arm in arms:
        d = sen[arm]
        print(f"{arm:>14} | {hp(d['std'][LIGHTNING]):10.2f} {hp(d['std'][BUILD]):10.2f} "
              f"{d['corr_coins'][LIGHTNING]:+14.3f} {d['corr_coins'][BUILD]:+14.3f} | "
              f"{hp(d['cd']['cd0_light']):+7.2f} {hp(d['cd']['cdpos_light']):+7.2f} "
              f"{hp(d['cd']['cd0_build']):+7.2f} {hp(d['cd']['cdpos_build']):+7.2f} | "
              f"{hp(d['afford']['aff_light']):+7.2f} {hp(d['afford']['naff_light']):+7.2f} "
              f"{hp(d['afford']['aff_build']):+7.2f} {hp(d['afford']['naff_build']):+7.2f}",
              flush=True)

    print("\n  ---- ΔQ 随金币分桶（HP；闪=闪电 / 建=建塔）----", flush=True)
    print(f"{'桶':>8}" + "".join(f"{a+' 闪':>13}{a+' 建':>13}" for a in arms), flush=True)
    for nm, lo, hi in COIN_BUCKETS:
        m = (coins >= lo) & (coins < hi)
        line = f"{nm:>8}"
        for arm in arms:
            dq = tabs[arm]["dq"]
            line += f"{hp(dq[m, LIGHTNING].mean()):+13.2f}{hp(dq[m, BUILD].mean()):+13.2f}"
        print(line, flush=True)

    print("\n  ---- ΔQ 随闪电冷却分桶（HP）----", flush=True)
    print(f"{'桶':>14}" + "".join(f"{a+' 闪':>13}{a+' 建':>13}" for a in arms), flush=True)
    for nm, lo, hi in CD_BUCKETS:
        m = (cd >= lo) & (cd <= hi)
        line = f"{nm:>14}"
        for arm in arms:
            dq = tabs[arm]["dq"]
            line += f"{hp(dq[m, LIGHTNING].mean()):+13.2f}{hp(dq[m, BUILD].mean()):+13.2f}"
        print(line, flush=True)

    # ---------- §3c 共现 vs 决策内配对 ----------
    print("\n===== §3c 学到的 ΔQ 贴「共现统计」还是贴「决策内反事实」=====", flush=True)
    A_act = np.asarray(act, dtype=np.float32)
    cooc = {}
    for c in sup:
        has = A_act[:, c] > 0
        if has.sum() == 0:
            continue
        cooc[c] = {"s1": float(s1s[has].astype(np.float64).mean()
                               - s1s[~has].astype(np.float64).mean()),
                   "s2": float(s2s[has].astype(np.float64).mean()
                               - s2s[~has].astype(np.float64).mean()),
                   "n": int(has.sum())}
    dec_of_samp = frame.astype(np.int64)
    ti = {t: i for i, t in enumerate(ktypes)}
    mt1 = _dec_type_means(s1s, dec_of_samp, kind_all, ktypes)     # (N_dec, 5) 决策内按类型均值
    mt2 = _dec_type_means(s2s, dec_of_samp, kind_all, ktypes)
    pairdiff = {}
    for t in (LIGHTNING, BUILD, DOWNGRADE, UPG_TAG):
        a1, h1 = mt1[:, ti[t]], mt1[:, ti[HOLD]]
        a2, h2 = mt2[:, ti[t]], mt2[:, ti[HOLD]]
        m = ~np.isnan(a1) & ~np.isnan(h1)
        if m.sum() == 0:
            continue
        pairdiff[KIND_NAME[t]] = {"n_dec": int(m.sum()),
                                  "s1": float((a1[m] - h1[m]).mean()),
                                  "s2": float((a2[m] - h2[m]).mean())}
    print(f"{'决策内配对':>14} {'n_dec':>8} {'s1 差':>8} {'s2 差':>8} | "
          + "".join(f"{a+' ΔQ':>15}" for a in arms) + "   （HP；只在菜单里同时有该类与 HOLD 的决策点上配对求均值）",
          flush=True)
    for t in (LIGHTNING, BUILD, DOWNGRADE, UPG_TAG):
        nm = KIND_NAME[t]
        pd_ = pairdiff.get(nm)
        if not pd_:
            continue
        line = f"{nm:>14} {pd_['n_dec']:>8,} {hp(pd_['s1']):+8.2f} {hp(pd_['s2']):+8.2f} |"
        for arm in arms:
            if t == UPG_TAG:
                v = float(np.mean([tabs[arm]["dq"].mean(axis=0)[c] for c in UPGRADE_SEEN_CLASSES]))
            else:
                v = float(tabs[arm]["dq"].mean(axis=0)[t])
            line += f"{hp(v):+15.2f}"
        print(line, flush=True)

    # 4 类动作价值表 vs 决策内配对真值：r 与 RMSE（HP）
    t4 = (LIGHTNING, BUILD, DOWNGRADE, UPG_TAG)
    truth4 = np.asarray([hp(pairdiff[KIND_NAME[t]]["s1"]) for t in t4])
    print(f"\n  ---- 4 类（闪电/建塔/降级/升级）ΔQ vs 决策内配对真值 s1：r / RMSE(HP) ----", flush=True)
    d4 = {}
    for arm in arms:
        v4 = []
        for t in t4:
            if t == UPG_TAG:
                v4.append(hp(float(np.mean([tabs[arm]["dq"].mean(axis=0)[c]
                                            for c in UPGRADE_SEEN_CLASSES]))))
            else:
                v4.append(hp(float(tabs[arm]["dq"].mean(axis=0)[t])))
        v4 = np.asarray(v4)
        d4[arm] = {"dq4": v4.tolist(), "r": float(np.corrcoef(truth4, v4)[0, 1]),
                   "rmse": float(np.sqrt(((truth4 - v4) ** 2).mean()))}
        print(f"  {arm:>16}: r={d4[arm]['r']:+.3f}  RMSE={d4[arm]['rmse']:.2f} HP  "
              f"[{v4[0]:+.2f} {v4[1]:+.2f} {v4[2]:+.2f} {v4[3]:+.2f}]", flush=True)
    print(f"  {'数据真值':>16}: [{truth4[0]:+.2f} {truth4[1]:+.2f} {truth4[2]:+.2f} {truth4[3]:+.2f}]",
          flush=True)
    res["dq4_vs_truth"] = d4
    res["dq4_truth"] = truth4.tolist()

    print("\n  ---- 决策内配对差随金币分桶（数据侧真值，s1 / s2，HP）----", flush=True)
    print(f"{'配对':>14}" + "".join(f"{nm:>12}" for nm, _l, _h in COIN_BUCKETS), flush=True)
    for t in (LIGHTNING, BUILD, DOWNGRADE, UPG_TAG):
        nm = KIND_NAME[t]
        a1, h1 = mt1[:, ti[t]], mt1[:, ti[HOLD]]
        a2, h2 = mt2[:, ti[t]], mt2[:, ti[HOLD]]
        m0 = ~np.isnan(a1) & ~np.isnan(h1)
        line = f"{nm:>14}"
        for bn, lo, hi in COIN_BUCKETS:
            m = m0 & (coins >= lo) & (coins < hi)
            line += f"{hp(float((a1[m] - h1[m]).mean())):+12.2f}" if m.sum() > 30 else f"{'—':>12}"
        print(line, flush=True)

    print("\n  ---- 决策内配对差按「可放」(coins≥90 & cd==0) 分层：数据侧真值 vs 各臂 ΔQ ----",
          flush=True)
    print(f"{'配对':>10} {'n可放':>7} {'s1可放':>8} {'s1不可放':>9} {'s2可放':>8} {'s2不可放':>9} | "
          + "".join(f"{a:>20}" for a in arms), flush=True)
    print(f"{'':>10} {'':>7} {'数据':>8} {'数据':>9} {'数据':>8} {'数据':>9} | "
          + "".join(f"{'可放/不可放':>20}" for _ in arms), flush=True)
    aff_dec = (coins >= 90) & (cd == 0)
    for t in (LIGHTNING, BUILD, DOWNGRADE, UPG_TAG):
        nm = KIND_NAME[t]
        a1, h1 = mt1[:, ti[t]], mt1[:, ti[HOLD]]
        a2, h2 = mt2[:, ti[t]], mt2[:, ti[HOLD]]
        m0 = ~np.isnan(a1) & ~np.isnan(h1) & ~np.isnan(a2) & ~np.isnan(h2)
        ma, mn = m0 & aff_dec, m0 & ~aff_dec
        line = (f"{nm:>10} {int(ma.sum()):>7,} {hp(float((a1[ma]-h1[ma]).mean())):+8.2f} "
                f"{hp(float((a1[mn]-h1[mn]).mean())):+9.2f} "
                f"{hp(float((a2[ma]-h2[ma]).mean())):+8.2f} "
                f"{hp(float((a2[mn]-h2[mn]).mean())):+9.2f} |")
        for arm in arms:
            dq = tabs[arm]["dq"]
            if t == UPG_TAG:
                va = float(np.mean([dq[aff_dec, c].mean() for c in UPGRADE_SEEN_CLASSES]))
                vn = float(np.mean([dq[~aff_dec, c].mean() for c in UPGRADE_SEEN_CLASSES]))
            else:
                va, vn = float(dq[aff_dec, t].mean()), float(dq[~aff_dec, t].mean())
            line += f"{hp(va):+10.2f}/{hp(vn):+9.2f}"
        print(line, flush=True)

    print("\n  ---- 逐类相关（%d 个有信号的类）：ΔQ ↔ 共现优势 / ↔ 决策内配对差 ----"
          % len([c for c in sup if c in cooc]), flush=True)
    sup_cooc = [c for c in sup if c in cooc]
    for arm in arms:
        v = tabs[arm]["dq"].mean(axis=0)
        r_cooc = float(np.corrcoef([hp(cooc[c]["s1"]) for c in sup_cooc],
                                   [hp(v[c]) for c in sup_cooc])[0, 1])
        res["arms"][arm]["corr_cooc_s1"] = r_cooc
        print(f"  {arm:>14}: r(ΔQ, 共现优势) = {r_cooc:+.3f}", flush=True)

    # ---------- §3d 「形状」：ΔQ 随金币的走向 vs 数据侧配对差的走向 ----------
    print("\n===== §3d ΔQ 随金币的「形状」是否跟着数据侧配对差走（7 个金币桶的相关）=====",
          flush=True)
    shape = {}
    for t in (BUILD, DOWNGRADE):
        a1, h1 = mt1[:, ti[t]], mt1[:, ti[HOLD]]
        m0 = ~np.isnan(a1) & ~np.isnan(h1)
        dcurve = []
        for bn, lo, hi in COIN_BUCKETS:
            m = m0 & (coins >= lo) & (coins < hi)
            dcurve.append(hp(float((a1[m] - h1[m]).mean())) if m.sum() > 30 else np.nan)
        dcurve = np.asarray(dcurve)
        shape[KIND_NAME[t]] = {"data_s1": dcurve.tolist()}
        line = f"  {KIND_NAME[t]:>6} 数据侧 s1: " + " ".join(f"{v:+6.2f}" for v in dcurve)
        print(line, flush=True)
        for arm in arms:
            dq = tabs[arm]["dq"]
            mcurve = np.asarray([hp(dq[(coins >= lo) & (coins < hi), t].mean())
                                 for bn, lo, hi in COIN_BUCKETS])
            ok = ~np.isnan(dcurve)
            r = float(np.corrcoef(dcurve[ok], mcurve[ok])[0, 1]) if ok.sum() > 2 else float("nan")
            shape[KIND_NAME[t]][arm] = {"curve": mcurve.tolist(), "corr_shape": r}
            print(f"  {'':>6} {arm:>14}: " + " ".join(f"{v:+6.2f}" for v in mcurve)
                  + f"   r(形状)={r:+.3f}", flush=True)
    res["shape"] = shape

    # ---------- §2c 决策内排序能力：按"选择有多重要"分层 ----------
    def argmin_dec(v):
        order = np.lexsort((np.asarray(v, dtype=np.float64), seg_id))
        return order[np.searchsorted(seg_id[order], np.arange(len(b0)))]
    spread_all = vt1[argmax_dec(vt1)] - vt1[argmin_dec(vt1)]
    has_light_dec = np.bincount(seg_id, weights=(kind == LIGHTNING).astype(np.float64),
                                minlength=len(b0)) > 0
    qs = np.quantile(spread_all, [0.25, 0.5, 0.75])
    groups = {
        "极差Q1(最小25%)": spread_all <= qs[0],
        "Q2": (spread_all > qs[0]) & (spread_all <= qs[1]),
        "Q3": (spread_all > qs[1]) & (spread_all <= qs[2]),
        "Q4(最大25%)": spread_all > qs[2],
        "菜单含闪电": has_light_dec,
    }
    print("\n===== §2c 决策内排序能力分层（对 s1：corr_pool / top1 / regret HP）=====", flush=True)
    print(f"{'臂':>14}" + "".join(f"{g:>20}" for g in groups), flush=True)
    for arm in arms:
        line = f"{arm:>14}"
        for g, gm in groups.items():
            p2, t2, nb2, k2 = _take_segments(preds[arm], vt1, bounds, gm, kind)
            w = _within_metrics(p2, t2, nb2, kind=k2)
            line += f"{w['corr_pool']:+7.3f}/{w['top1']*100:4.1f}%/{w['regret_hp']:+5.2f}"
        print(line, flush=True)
    w_ref_g = {}
    for g, gm in groups.items():
        p2, t2, nb2, k2 = _take_segments(vt1, vt1, bounds, gm, kind)
        w = _within_metrics(p2, t2, nb2, kind=k2)
        w_ref_g[g] = {"n_dec": w["n_dec"], "top1_num_hold": w["top1_num_hold"],
                      "regret_hold_hp": w["regret_hold_hp"], "spread_hp": w["spread_hp"]}
        print(f"  [{g}] n_dec={w['n_dec']:,}  label argmax 是 HOLD {w['top1_num_hold']*100:.0f}%  "
              f"极差均值 {w['spread_hp']:.2f} HP  无脑选 HOLD 的 regret {w['regret_hold_hp']:.2f} HP",
              flush=True)
    res["groups"] = w_ref_g

    res["cooc"] = cooc
    res["pairdiff"] = pairdiff
    res["grad_mean"] = {a: tabs[a]["grad"].mean(axis=0).tolist() for a in arms}
    res["dq_mean"] = {a: tabs[a]["dq"].mean(axis=0).tolist() for a in arms}
    res["arms_order"] = list(arms)
    jout = str(args.out).replace(".npz", ".json")
    json.dump(res, open(jout, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez(args.out, coins=coins, cd=cd,
             arms=np.asarray(list(arms)),
             grad_mean={a: tabs[a]["grad"].mean(axis=0) for a in arms},
             dq_mean={a: tabs[a]["dq"].mean(axis=0) for a in arms})
    print(f"\n[rr:analyze] 结果 → {args.out}  +  {jout}", flush=True)
    # 逐帧 ΔQ 单独存（172752×24×4 B ≈ 16 MB / 臂）
    dq_path = str(args.out).replace(".npz", "_dq.npz")
    np.savez(dq_path, coins=coins, cd=cd, **{f"dq_{a}": tabs[a]["dq"] for a in arms})
    print(f"[rr:analyze] 逐帧 ΔQ → {dq_path}", flush=True)


# ============================================================ main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--train-rank", action="store_true",
                    help="ranking loss 训练（标签 = s1−决策内均值；见 --rank-mode/--tau/--margin）")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--rank-mode", default="listwise", choices=["listwise", "pairwise"])
    ap.add_argument("--tau", type=float, default=0.1, help="listwise softmax 温度")
    ap.add_argument("--margin", type=float, default=0.1, help="pairwise hinge 的 margin")
    ap.add_argument("--batch-dec", type=int, default=128, help="每个 batch 的决策点数")
    ap.add_argument("--rank-arm", default="", help="ranking 臂名（空 = 按 mode/超参自动命名）")
    ap.add_argument("--action-emb", type=int, default=64, help="QNetEmb 的 action_emb 宽度（容量对照用）")
    ap.add_argument("--head-dim", type=int, default=128, help="QNetEmb 的 q_head 隐层宽度（容量对照用）")
    ap.add_argument("--data", default="training_history/collect_v2_s1")
    ap.add_argument("--cache", default="training_history/qnet_action/cache")
    ap.add_argument("--out-cache", default="training_history/qnet_rollout_label/cache")
    ap.add_argument("--out-dir", default="training_history/qnet_rollout_label")
    ap.add_argument("--encoder-ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--term-ref", default="training_history/qnet_action/qnet_terminal.pt")
    ap.add_argument("--arm", default="rr_s1", choices=list(ARM_LABELS))
    ap.add_argument("--arms", default="rr_s1,rr_s2,rr_s1_center,rr_s2_center,term_multi,"
                                    "rr_s1_chosen,rr_s2_chosen")
    ap.add_argument("--model", default="", help="--train 输出；空 = <out-dir>/qnet_<arm>.pt")
    ap.add_argument("--hist-out", default="")
    ap.add_argument("--out", default="training_history/qnet_rollout_label/analysis.npz")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--build-batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--val-games", type=int, default=20)
    ap.add_argument("--ref-arm", default="rr_s1", help="§2f regret 配对检验的参考臂")
    ap.add_argument("--ce-taus", default="0.1,1.0", help="§2e 尺度诊断用的 listwise CE 温度列表")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.train_rank:
        if not args.rank_arm:
            tag = f"{args.tau:g}".replace(".", "p")
            mtag = f"{args.margin:g}".replace(".", "p")
            args.rank_arm = (f"rk_list_t{tag}" if args.rank_mode == "listwise"
                             else f"rk_pair_m{mtag}")
        if not args.model:
            args.model = str(Path(args.out_dir) / f"qnet_{args.rank_arm}.pt")
        if not args.hist_out:
            args.hist_out = str(Path(args.out_dir) / f"hist_{args.rank_arm}_seed{args.seed}.json")
    if not args.model:
        args.model = str(Path(args.out_dir) / f"qnet_{args.arm}.pt")
    if not args.hist_out:
        args.hist_out = str(Path(args.out_dir) / f"hist_{args.arm}_seed{args.seed}.json")
    args.arms = [x.strip() for x in str(args.arms).split(",") if x.strip()]

    if args.build:
        cmd_build(args)
    elif args.train:
        cmd_train(args)
    elif args.train_rank:
        cmd_train_rank(args)
    elif args.analyze:
        cmd_analyze(args)
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
