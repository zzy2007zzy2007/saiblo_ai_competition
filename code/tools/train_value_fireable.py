"""从现役 `posnet_A_k5_m32` 热启动，用 **66 维（42 + 24 fireable）** 输入重训值网。

三个臂（同一份终局标签、同一超参、同一按局切分）：

    A42      42 维（fireable 关）        ← **对照**：扣掉"换数据重训"本身的效应
    B66m1    66 维，fireable 模式 1（0/1）
    C66m2    66 维，fireable 模式 2（带裕度 [0,2]）

热启动：B/C 先用 `code/tools/expand_stats_dim.py` 的 `_expand_state_dict` 把
`stats_mlp.0.weight` 从 `(64,42)` 无损扩宽到 `(64,66)`（新列零初始化）⇒ **step 0 时三臂
逐位等价**（≤1e-6），差异只能来自"训练时看不看得到 fireable"。

数据：`collect_v2_s1/*.npz`（board 28×19×19 f16 / stats 42 f16 / value_target f32）
+ `training_history/fireable_v1/*.npz`（fire1 / fire2 sidecar，见 build_fireable_value_data.py）。
**board 不复制**，按需拼接。

用法：
    python code/tools/train_value_fireable.py --arm C66m2 \
        --out training_history/fireable_v1/ckpt/C66m2.pt --epochs 15
    python code/tools/train_value_fireable.py --arm A42 \
        --out training_history/fireable_v1/ckpt/A42.pt --epochs 15
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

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

ARMS = {
    # arm → (fireable 模式 0=不用, 1, 2)
    "A42": 0,
    "B66m1": 1,
    "C66m2": 2,
}
FIRE_KEY = {1: "fire1", 2: "fire2"}


def load_games(data_dir: Path, fire_dir: Path | None, mode: int, limit: int = 0):
    """返回 [(board f16, stats42 f16, fire f32|None, target f32, stem)]，按局。"""
    games = []
    files = sorted(data_dir.glob("*.npz"))
    files = [f for f in files if not f.name.startswith("_")]
    if limit:
        files = files[:limit]
    for f in files:
        z = np.load(f)
        stats = np.asarray(z["stats"], dtype=np.float16)
        tgt = np.asarray(z["value_target"], dtype=np.float32)
        board = np.asarray(z["board"], dtype=np.float16)
        fire = None
        if mode > 0:
            fp = fire_dir / f.name
            if not fp.exists():
                raise SystemExit(f"缺 fireable sidecar: {fp}（先跑 build_fireable_value_data.py）")
            fz = np.load(fp)
            fire = np.asarray(fz[FIRE_KEY[mode]], dtype=np.float32)
            if fire.shape[0] != stats.shape[0]:
                raise SystemExit(f"{f.name}: fireable 行数 {fire.shape[0]} != stats {stats.shape[0]}")
        games.append((board, stats, fire, tgt, f.stem))
    return games


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--data", default="training_history/collect_v2_s1")
    ap.add_argument("--fire-dir", default="training_history/fireable_v1")
    ap.add_argument("--base", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-games", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-games", type=int, default=0, help="只用前 N 局（冒烟）")
    ap.add_argument("--frames-per-epoch", type=int, default=0,
                    help="每个 epoch 随机抽多少帧（0 = 全部 17 万帧）")
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="冻结 initial_conv + resblocks（只训 stats_mlp + 头）")
    ap.add_argument("--stats-only", action="store_true",
                    help="只训 stats_mlp（+ value_head 第一层），其余全冻 —— 最干净的"
                         "'stats 支路能不能学出经济平衡'的检验")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=100)
    a = ap.parse_args()

    mode = ARMS[a.arm]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda":
        torch.set_num_threads(1)

    # ── 热启动 ckpt：A42 原样；B/C 扩宽到 66 ──────────────────────────────
    base = torch.load(_REPO / a.base, map_location="cpu", weights_only=False)
    if mode > 0:
        new_dim = 42 + 24
        total = 0
        for key in STATE_KEYS:
            if key in base and isinstance(base[key], dict):
                base[key], n = _expand_state_dict(base[key], 42, new_dim)
                total += n
        base["stats_dim"] = new_dim
        print(f"[base] 扩宽 {total} 个 stats_mlp.0.weight → {new_dim}（新列零初始化）", flush=True)
    kw = model_kwargs_from_ckpt(base)
    kw.pop("stats_dim", None)
    kw["stats_dim"] = 42 + (24 if mode > 0 else 0)
    model = AntWarNetwork(**kw).to(dev)
    miss, unexp = model.load_state_dict(base["value_state"], strict=False)
    if miss or unexp:
        raise SystemExit(f"载入 value_state 失败：missing={miss[:4]} unexpected={unexp[:4]}")
    print(f"[net] stats_dim={model.STATS_DIM} value_pool={model.value_pool} "
          f"latent={model.LATENT_DIM} resblocks={model.num_resblocks} 参数量={model.count_parameters():,}",
          flush=True)

    # ── 冻结策略 ─────────────────────────────────────────────────────────
    frozen = 0
    if a.stats_only:
        for name, p in model.named_parameters():
            keep = name.startswith("stats_mlp") or name in (
                "value_head.0.weight", "value_head.0.bias")
            if not keep:
                p.requires_grad_(False)
                frozen += p.numel()
    elif a.freeze_backbone:
        for name, p in model.named_parameters():
            if name.startswith("initial_conv") or name.startswith("resblocks"):
                p.requires_grad_(False)
                frozen += p.numel()
    if frozen:
        print(f"[freeze] 冻结 {frozen:,} 参数，可训 {sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
              flush=True)

    # ── 数据 ─────────────────────────────────────────────────────────────
    games = load_games(_REPO / a.data, _REPO / a.fire_dir if mode else None, mode, a.limit_games)
    n_rows = sum(g[0].shape[0] for g in games)
    print(f"[data] {len(games)} 局 / {n_rows} 帧；fireable={'off' if mode == 0 else f'mode{mode}'}",
          flush=True)
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(games))
    n_val = max(1, min(a.val_games, len(games) // 5))
    val_g = [games[i] for i in order[:n_val]]
    tr_g = [games[i] for i in order[n_val:]]
    print(f"[data] 按局切分：训练 {len(tr_g)} 局 / {sum(g[0].shape[0] for g in tr_g)} 帧，"
          f"验证 {len(val_g)} 局 / {sum(g[0].shape[0] for g in val_g)} 帧 "
          f"(val seeds: {', '.join(g[4] for g in val_g[:4])} …)", flush=True)

    # 全局帧索引（只索引训练局）
    tr_index = [(gi, i) for gi, g in enumerate(tr_g) for i in range(g[0].shape[0])]
    print(f"[data] 训练帧索引 {len(tr_index)}；每 epoch "
          f"{a.frames_per_epoch or len(tr_index)} 帧", flush=True)

    def make_batch(idx_list):
        boards, stats = [], []
        for gi, i in idx_list:
            b, s, fire, _t, _stem = tr_g[gi]
            boards.append(b[i])
            stats.append(s[i] if fire is None else np.concatenate([s[i], fire[i]]))
        xb = torch.from_numpy(np.stack(boards).astype(np.float32)).to(dev, non_blocking=True)
        xs = torch.from_numpy(np.stack(stats).astype(np.float32)).to(dev, non_blocking=True)
        yt = torch.from_numpy(np.asarray([tr_g[gi][3][i] for gi, i in idx_list],
                                        dtype=np.float32)).to(dev, non_blocking=True)
        return xb, xs, yt

    def eval_val():
        model.eval()
        errs, preds, tgts = [], [], []
        with torch.no_grad():
            # 逐局前向（每局最多 ~750 帧）
            for b, s, fire, t, _stem in val_g:
                for k in range(0, b.shape[0], 512):
                    sl = slice(k, k + 512)
                    ss = s[sl] if fire is None else np.concatenate([s[sl], fire[sl]], axis=1)
                    xb = torch.from_numpy(b[sl].astype(np.float32)).to(dev)
                    xs = torch.from_numpy(np.asarray(ss, dtype=np.float32)).to(dev)
                    v = torch.tanh(model(xb, xs)["value"].squeeze(-1)).cpu().numpy()
                    preds.append(v)
                    tgts.append(t[sl])
        pred = np.concatenate(preds)
        tgt = np.concatenate(tgts)
        return float(np.abs(pred - tgt).mean()), float(((pred - tgt) ** 2).mean()), pred, tgt

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=a.weight_decay)
    lossf = torch.nn.MSELoss()
    best = (1e9, None, -1)
    mae0, mse0, _, _ = eval_val()
    print(f"[init] 热启动（未训练）验证 MAE={mae0:.5f} MSE={mse0:.6f}", flush=True)
    hist = [{"epoch": 0, "val_mae": mae0, "val_mse": mse0}]
    t_all = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        n_take = a.frames_per_epoch or len(tr_index)
        pick = rng.choice(len(tr_index), size=min(n_take, len(tr_index)), replace=False)
        nb = 0
        tot = 0.0
        for k in range(0, len(pick), a.batch_size):
            chunk = pick[k:k + a.batch_size]
            xb, xs, yt = make_batch([tr_index[j] for j in chunk])
            v = torch.tanh(model(xb, xs)["value"].squeeze(-1))
            loss = lossf(v, yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
            if a.log_every and nb % a.log_every == 0:
                print(f"    ep{ep} step {nb}/{(len(pick) + a.batch_size - 1) // a.batch_size} "
                      f"mse={tot / nb:.6f} ({time.time() - t0:.0f}s)", flush=True)
        mae, mse, pred, tgt = eval_val()
        flag = ""
        if mae < best[0]:
            best = (mae, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
            flag = "  ← best"
        hist.append({"epoch": ep, "train_mse": tot / max(nb, 1), "val_mae": mae, "val_mse": mse,
                     "sec": round(time.time() - t0, 1)})
        print(f"  [{time.strftime('%H:%M:%S')}] epoch {ep:2d}/{a.epochs} "
              f"train_mse={tot / max(nb, 1):.6f} val_mae={mae:.5f} val_mse={mse:.6f} "
              f"({time.time() - t0:.0f}s, 累计 {(time.time() - t_all) / 60:.1f}min){flag}", flush=True)

    assert best[1] is not None
    # ── stats_mlp 的列范数：fireable 那 24 列到底被没被用上 ────────────────
    W = best[1]["stats_mlp.0.weight"].numpy()          # (64, stats_dim)
    col = np.linalg.norm(W, axis=0)
    print(f"\n[stats_mlp 列范数] 前 42 列：均值 {col[:42].mean():.4f} 中位 {np.median(col[:42]):.4f} "
          f"最大 {col[:42].max():.4f}")
    if mode > 0:
        names = ["build", "uHEAVY", "uHEAVY+", "uICE", "uBEWITCH", "uQUICK", "uQUICK+", "uDOUBLE",
                 "uSNIPER", "uMORTAR", "uMORTAR+", "uPULSE", "uMISSILE", "uPFAST", "uPSIEGE",
                 "uPMEDIC", "down", "LIGHT", "EMP", "DEFL", "EVADE", "basespd", "baseant", "HOLD"]
        print("[stats_mlp 列范数] fireable 24 列：")
        for i, nm in enumerate(names):
            print(f"    {nm:<9} {col[42 + i]:.4f}", end="\n" if (i + 1) % 4 == 0 else "  ")
        print(f"  ⇒ fireable 24 列范数 均值 {col[42:].mean():.4f} / 前 42 列均值 {col[:42].mean():.4f}"
              f"  比值 {col[42:].mean() / max(col[:42].mean(), 1e-9):.3f}×", flush=True)

    # ── 落盘：三网 ckpt（只换 value_state）────────────────────────────────
    out = dict(base)
    out["value_state"] = best[1]
    out["stats_dim"] = model.STATS_DIM
    out["fireable_mode"] = mode
    out["value_retrain"] = {"arm": a.arm, "epochs": a.epochs, "lr": a.lr,
                            "batch_size": a.batch_size, "val_games": n_val,
                            "best_epoch": best[2], "val_mae": best[0],
                            "mae_untrained": mae0, "base": a.base,
                            "data": a.data, "n_games": len(games),
                            "freeze": ("stats-only" if a.stats_only else
                                       ("backbone" if a.freeze_backbone else "none"))}
    out_path = _REPO / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    (_REPO / a.out).with_suffix(".hist.json").write_text(
        json.dumps({"arm": a.arm, "hist": hist, "col_norm": col.tolist()}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    same_cs = all(torch.equal(out["class_state"][k], base["class_state"][k]) for k in base["class_state"])
    same_ps = all(torch.equal(out["pos_state"][k], base["pos_state"][k]) for k in base["pos_state"])
    print(f"\n[done] {out_path}  最佳 epoch {best[2]} val_mae={best[0]:.5f} "
          f"(热启动 {mae0:.5f})；class_state 逐位保留={same_cs} pos_state 逐位保留={same_ps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
