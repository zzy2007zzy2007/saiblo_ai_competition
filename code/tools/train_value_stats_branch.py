"""只训值网的 **stats 支路**（冻结 board 主干）—— fireable 能不能让值网学会经济平衡的最干净检验。

## 为什么需要这个脚本

`train_value_fireable.py`（全参数重训）实测**第 1 个 epoch 就开始过拟合**：
val_mae 0.3859（热启动） → 0.3581（ep1，最好） → 0.3861（ep7）→ 还在涨，
而 train_mse 一路从 0.164 掉到 0.09。53 万参数的网啃 15 万帧（224 局）就是这样。
"最好的一版"= 只训了 1 个 epoch ⇒ 干预太弱，说不清 fireable 有没有用。

本脚本换一个更**严格也更省**的设定：
  · 冻结 `initial_conv` + `resblocks`（board 主干，热启动自现役网，逐位不动）；
  · 只训 `stats_mlp` + `value_head`（≈ 66×64 + 128×64 ≈ 1.2 万参数）。
  · 于是 `board_emb (64 维)` 对每帧是常数 ⇒ **先算一次缓存**（172752×64 f32 = 44 MB），
    之后每个 step 只是一次小矩阵乘 ⇒ 几十个 epoch 在几十秒内跑完，
    而且不存在"主干漂移"这个混杂因素：**唯一能变的只有"怎么读 stats"**。

这把问题变成：给定同一个固定的 board 表征，`stats_mlp` 能不能把
"42/66 维 stats → 终局价值"这层关系学出来，特别是 `fireable[17]` 这 24 列有没有被用上。

用法：
    python code/tools/train_value_stats_branch.py --mode 2 --epochs 40 \
        --out training_history/fireable_v1/ckpt/S66m2.pt
    python code/tools/train_value_stats_branch.py --mode 0 --epochs 40 \
        --out training_history/fireable_v1/ckpt/S42.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code", _REPO / "code" / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from expand_stats_dim import STATE_KEYS, _expand_state_dict  # noqa: E402
from my_ai.network import AntWarNetwork, model_kwargs_from_ckpt  # noqa: E402
from train_value_fireable import load_games  # noqa: E402

HP_SCALE = 20.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=int, default=2, choices=[0, 1, 2],
                    help="fireable 模式（0 = 42 维对照）")
    ap.add_argument("--data", default="training_history/collect_v2_s1")
    ap.add_argument("--fire-dir", default="training_history/fireable_v1")
    ap.add_argument("--base", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-games", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-games", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda":
        torch.set_num_threads(1)

    # ── 热启动 ckpt ───────────────────────────────────────────────────────
    base = torch.load(_REPO / a.base, map_location="cpu", weights_only=False)
    if a.mode > 0:
        total = 0
        for key in STATE_KEYS:
            if key in base and isinstance(base[key], dict):
                base[key], n = _expand_state_dict(base[key], 42, 66)
                total += n
        base["stats_dim"] = 66
        print(f"[base] 扩宽 {total} 个 stats_mlp.0.weight → 66（新列零初始化）", flush=True)
    kw = model_kwargs_from_ckpt(base)
    kw.pop("stats_dim", None)
    kw["stats_dim"] = 42 + (24 if a.mode > 0 else 0)
    model = AntWarNetwork(**kw).to(dev)
    model.load_state_dict(base["value_state"], strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.stats_mlp, model.value_head):
        for p in mod.parameters():
            p.requires_grad_(True)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[net] stats_dim={model.STATS_DIM} value_pool={model.value_pool}；"
          f"冻结主干（{sum(p.numel() for p in model.parameters() if not p.requires_grad):,}），"
          f"可训 {n_tr:,} 参数（stats_mlp + value_head）", flush=True)
    if model.value_pool != "gap":
        raise SystemExit("本脚本假定 value_pool='gap'（value_spatial = [board_emb]）")

    # ── 数据 ─────────────────────────────────────────────────────────────
    games = load_games(_REPO / a.data, _REPO / a.fire_dir if a.mode else None, a.mode,
                       a.limit_games)
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(games))
    n_val = max(1, min(a.val_games, len(games) // 5))
    val_idx, tr_idx = list(order[:n_val]), list(order[n_val:])
    print(f"[data] {len(games)} 局 / {sum(g[0].shape[0] for g in games)} 帧；"
          f"训练 {len(tr_idx)} 局、验证 {len(val_idx)} 局（按局切分）；"
          f"fireable={'off' if a.mode == 0 else f'mode{a.mode}'}", flush=True)

    def stack_stats(sel):
        outs = []
        for gi in sel:
            _b, s, fire, _t, _stem = games[gi]
            outs.append(s.astype(np.float32) if fire is None
                        else np.concatenate([s.astype(np.float32), fire], axis=1))
        return torch.from_numpy(np.concatenate(outs))

    def stack_target(sel):
        return torch.from_numpy(np.concatenate([games[gi][3] for gi in sel]))

    def board_embeddings(sel, tag: str):
        """冻结主干 → 每帧 64 维 board_emb（value_pool='gap' 就是 spatial 的 GAP）。"""
        outs = []
        t0 = time.time()
        with torch.no_grad():
            for gi in sel:
                b = games[gi][0]
                for k in range(0, b.shape[0], 1024):
                    xb = torch.from_numpy(b[k:k + 1024].astype(np.float32)).to(dev)
                    x = model.initial_conv(xb)
                    for blk in model.resblocks:
                        x = blk(x)
                    outs.append(x.mean(dim=[2, 3]).cpu())
        e = torch.cat(outs)
        print(f"  [emb] {tag}: {tuple(e.shape)} ({time.time() - t0:.1f}s)", flush=True)
        return e

    Xtr, Xva = stack_stats(tr_idx), stack_stats(val_idx)
    Ytr, Yva = stack_target(tr_idx), stack_target(val_idx)
    Etr, Eva = board_embeddings(tr_idx, "train"), board_embeddings(val_idx, "val")

    def predict(emb, stats):
        return torch.tanh(model.value_head(torch.cat([emb, model.stats_mlp(stats)], dim=1)).squeeze(-1))

    def evaluate():
        preds, tgts = [], []
        with torch.no_grad():
            for k in range(0, Xva.shape[0], 2048):
                preds.append(predict(Eva[k:k + 2048].to(dev), Xva[k:k + 2048].to(dev)).cpu())
                tgts.append(Yva[k:k + 2048])
        p, t = torch.cat(preds), torch.cat(tgts)
        return float((p - t).abs().mean()), float(F.mse_loss(p, t))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=a.weight_decay)
    mae0, mse0 = evaluate()
    print(f"[init] 热启动（未训）val MAE={mae0:.5f} MSE={mse0:.6f} "
          f"（常数 0 基线 MAE={float(Yva.abs().mean()):.5f}）", flush=True)
    best = (mae0, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0)
    hist = [{"epoch": 0, "val_mae": mae0, "val_mse": mse0}]
    n = Xtr.shape[0]
    t_all = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(n))
        tot, nb = 0.0, 0
        for k in range(0, n, a.batch_size):
            j = perm[k:k + a.batch_size]
            pred = predict(Etr[j].to(dev), Xtr[j].to(dev))
            loss = F.mse_loss(pred, Ytr[j].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        mae, mse = evaluate()
        hist.append({"epoch": ep, "train_mse": tot / max(nb, 1), "val_mae": mae, "val_mse": mse})
        flag = ""
        if mae < best[0]:
            best = (mae, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            flag = "  ← best"
        if ep <= 5 or ep % 5 == 0 or flag:
            print(f"  epoch {ep:3d}/{a.epochs} train_mse={tot / max(nb, 1):.6f} "
                  f"val_mae={mae:.5f} val_mse={mse:.6f} ({time.time() - t_all:.0f}s){flag}",
                  flush=True)

    # ── 列范数：fireable 24 列被没被用上 ─────────────────────────────────
    W = best[1]["stats_mlp.0.weight"].cpu().numpy()
    col = np.linalg.norm(W, axis=0)
    print(f"\n[stats_mlp 列范数] 前 42 列 均值 {col[:42].mean():.4f} 中位 {np.median(col[:42]):.4f}")
    if a.mode > 0:
        names = ["build", "uHEAVY", "uHEAVY+", "uICE", "uBEWITCH", "uQUICK", "uQUICK+", "uDOUBLE",
                 "uSNIPER", "uMORTAR", "uMORTAR+", "uPULSE", "uMISSILE", "uPFAST", "uPSIEGE",
                 "uPMEDIC", "down", "LIGHT", "EMP", "DEFL", "EVADE", "basespd", "baseant", "HOLD"]
        for i, nm in enumerate(names):
            print(f"    {nm:<9} {col[42 + i]:.4f}", end="\n" if (i + 1) % 4 == 0 else "  ")
        print(f"  ⇒ fireable 24 列均值 {col[42:].mean():.4f} vs 前 42 列 {col[:42].mean():.4f}"
              f" = {col[42:].mean() / max(col[:42].mean(), 1e-9):.3f}×", flush=True)

    out = dict(base)
    out["value_state"] = {k: v.detach().cpu().clone() for k, v in best[1].items()}
    out["stats_dim"] = model.STATS_DIM
    out["fireable_mode"] = a.mode
    out["value_retrain"] = {"arm": f"S{a.mode}", "kind": "stats_branch_only",
                            "epochs": a.epochs, "lr": a.lr, "batch_size": a.batch_size,
                            "best_epoch": best[2], "val_mae": best[0], "mae_untrained": mae0,
                            "const0_mae": float(Yva.abs().mean()),
                            "base": a.base, "data": a.data, "n_games": len(games)}
    out_path = _REPO / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    out_path.with_suffix(".hist.json").write_text(
        json.dumps({"mode": a.mode, "hist": hist, "col_norm": col.tolist()},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    same_bk = all(torch.equal(out["value_state"][k], base["value_state"][k])
                  for k in base["value_state"] if not (k.startswith("stats_mlp")
                                                       or k.startswith("value_head")))
    print(f"\n[done] {out_path}  最佳 epoch {best[2]} val_mae={best[0]:.5f}"
          f"（热启动 {mae0:.5f}，常数 0 基线 {float(Yva.abs().mean()):.5f}）；"
          f"主干逐位保留={same_bk}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
