#!/usr/bin/env python
"""TD bootstrap 标签构造（v2 第一格）：`label = (1-λ)·terminal + λ·V₁(s_{t+τ})`。

对应 `docs/plan_value_retrain_v2_td_bootstrap_20261108.md` §2/§3。
一次前向把 V₁ 在**每帧**的输出算出来，再按局内偏移 τ 取 `V₁(s_{t+τ})` 当 bootstrap 项：

    label[t] = (1-λ)·value_target[t] + λ·V₁(s[t+τ])       （t+τ 仍在同一局内）
    label[t] =         value_target[t]                     （t+τ 越界 ⇒ 无 bootstrap，退回 terminal）

三个必须讲清楚的口径：

1. **视角对齐**。cache 里 `board/stats` 是「**该帧 player** 视角」编码的，`value_target` 也是按
   该帧 player 签名（`az_selfplay.py:675`：`v_p0 if player==0 else -v_p0`），值网输出同样是对
   「该帧 player 的自己」的估计。τ 为偶数 + 帧序列 P0,P1,P0,P1… 交替 ⇒ `player[t+τ] == player[t]`，
   符号天然一致；本脚本**不假设**这一点，而是逐帧比较 `player[t]` 与 `player[t+τ]`，
   不一致时**取负**（并统计不一致的比例打印出来）。
2. **不套 tanh**。`train_value_net.py` 是直接用裸 `value` 头输出拟合标签（`out = model(...)["value"]`，
   无 tanh），部署侧才 `tanh(raw)`（`az_selfplay.make_three_net_fn:219`）。标签与 V₁ 都要在
   **同一个裸输出空间**里才可混；`--apply-tanh` 只用于诊断打印。
3. **训练怎么吃新标签**：`train_value_net.py` 只从 `--cache <dir>/value_target.npy` 读标签，
   所以除 npy 外还生成 `<cache>_boot_l<λ>/` 变体目录：board/stats/player/meta 用**硬链接**
   （不占额外磁盘），`value_target.npy` 是新标签。训练直接 `--cache <cache>_boot_l0.3`。

输出（默认都写到 `--out-dir`，缺省 = `--cache`）：
    value_target_boot_l0.3.npy / l0.5 / l0.7   float32 (N,)
    bootstrap_summary.json                     标签统计（mean/std/min/max/corr/覆盖率）
    <cache>_boot_l<λ>/                         训练可直接吃的 cache 变体（硬链接）

用法：
    PY=D:/anaconda3/envs/pytorch-gpu/python.exe
    $PY -u code/test_match/make_bootstrap_targets.py \
        --cache training_history/value_retrain_v2/cache_all \
        --ckpt  training_history/value_retrain_v2/v1_terminal.pt \
        --tau 16 --lambdas 0.3,0.5,0.7
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "Ant-Game", REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass


def load_cache(cache: Path):
    b = np.load(cache / "board.npy", mmap_mode="r")
    s = np.load(cache / "stats.npy", mmap_mode="r")
    p = np.load(cache / "player.npy", mmap_mode="r")
    v = np.load(cache / "value_target.npy", mmap_mode="r")
    meta = np.load(cache / "meta.npz", allow_pickle=True)
    return b, s, p, v, meta


@torch.no_grad()
def forward_value(value_model, b, s, idx: np.ndarray, dev, batch: int,
                  apply_tanh: bool = False) -> np.ndarray:
    """对 idx 指定的帧逐批前向，返回**裸 value 头输出**（apply_tanh 只用于诊断）。"""
    out = np.zeros(len(idx), dtype=np.float32)
    for i in range(0, len(idx), batch):
        j = idx[i:i + batch]
        bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
        ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
        v = value_model(bb, ss)
        v = (v["value"] if isinstance(v, dict) else v).reshape(-1).float()
        if apply_tanh:
            v = torch.tanh(v)
        out[i:i + len(j)] = v.detach().cpu().numpy()
    return out


def player_selfcheck(p, counts, tau: int, n_games_show: int = 3) -> dict:
    """帧序列是不是 P0,P1,P0,P1 交替？τ 平移后 player 还一致吗？不一致就得翻符号。"""
    offs = np.concatenate([[0], np.cumsum(counts)])
    n = int(counts.sum())
    n_alt_bad = 0
    alt_bad_examples = []
    for g in range(len(counts)):
        a, b = int(offs[g]), int(offs[g + 1])
        seq = np.asarray(p[a:b])
        if len(seq) < 3:
            continue
        if not bool(np.all(seq[1:] != seq[:-1])):
            n_alt_bad += 1
            if len(alt_bad_examples) < 5:
                alt_bad_examples.append((g, seq[:12].tolist()))
    # τ 平移后 player 一致的比例（只在"有 bootstrap"的帧上算）
    same = np.ones(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    for g in range(len(counts)):
        a, b = int(offs[g]), int(offs[g + 1])
        n_g = b - a
        if n_g <= tau:
            continue
        valid[a:b - tau] = True
        same[a:b - tau] = (np.asarray(p[a:b - tau]) == np.asarray(p[a + tau:b]))
    n_valid = int(valid.sum())
    print("[自检·player] 帧序列 = 决策点序列（每回合 2 帧，P0/P1 交替）：")
    for g in range(min(n_games_show, len(counts))):
        a = int(offs[g])
        print(f"    局#{g:<3d} 前 16 帧 player = {np.asarray(p[a:a + 16]).tolist()}")
    print(f"    共 {len(counts)} 局：**非交替** {n_alt_bad} 局"
          + (f"（例 {alt_bad_examples}）" if alt_bad_examples else "（全部严格交替）"))
    print(f"    τ={tau} 时 player[t]==player[t+τ] 的比例 = {int(same[valid].sum())}/{n_valid}"
          f" = {same[valid].mean() * 100:.3f}%"
          + ("  ⇒ 无需翻符号" if same[valid].all() else "  ⇒ **需要按帧翻符号**"))
    return {"n_games": int(len(counts)), "n_nonalternating_games": n_alt_bad,
            "n_alt_bad_examples": alt_bad_examples,
            "tau": int(tau), "n_boot_frames": n_valid,
            "frac_boot": float(n_valid / max(n, 1)),
            "frac_same_player": float(same[valid].mean()) if n_valid else float("nan")}


def make_labels(vt: np.ndarray, v_next: np.ndarray, valid: np.ndarray,
                lam: float) -> np.ndarray:
    lab = vt.astype(np.float32).copy()
    lab[valid] = (1.0 - lam) * vt[valid] + lam * v_next[valid]
    return lab


def summary_row(name: str, lab: np.ndarray, vt: np.ndarray, v_next: np.ndarray,
                valid: np.ndarray) -> dict:
    ok = np.isfinite(lab)
    r = {"name": name, "n": int(len(lab)), "n_nan": int((~ok).sum()),
         "mean": float(lab[ok].mean()), "std": float(lab[ok].std()),
         "min": float(lab[ok].min()), "max": float(lab[ok].max()),
         "corr_vs_terminal": float(np.corrcoef(lab[ok], vt[ok])[0, 1])}
    if valid.any():
        r["corr_vs_terminal_bootonly"] = float(
            np.corrcoef(lab[valid], vt[valid])[0, 1])
    return r


def build_cache_variant(cache: Path, dst: Path, labels: np.ndarray) -> None:
    """造一个只换 `value_target.npy` 的 cache 变体（其余 4 个文件硬链接，不占磁盘）。"""
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("board.npy", "stats.npy", "player.npy", "meta.npz", "source.json"):
        src, out = cache / name, dst / name
        if out.exists():
            out.unlink()
        if src.exists():
            try:
                os.link(src, out)                 # NTFS 硬链接，0 额外空间
            except OSError:
                print(f"    ⚠️ 硬链接失败（{name}），退回复制")
                out.write_bytes(src.read_bytes())
    np.save(dst / "value_target.npy", labels.astype(np.float32))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="全量 cache 目录（build_value_cache_from_npz.py 产出）")
    ap.add_argument("--ckpt", required=True, help="V₁ 三网 ckpt（用它的 value_model 当 bootstrap 估计器）")
    ap.add_argument("--tau", type=int, default=16, help="决策点偏移（每回合 2 决策点 ⇒ 16 ≈ 8 回合）")
    ap.add_argument("--lambdas", default="0.3,0.5,0.7")
    ap.add_argument("--out-dir", default=None, help="标签/汇总输出目录（缺省 = --cache）")
    ap.add_argument("--out-prefix", default="",
                    help="文件名/目录名前缀，用来**不覆盖**上一轮的产物。例：V₃ 跑 "
                         "`--out-prefix v3_` ⇒ 写 `value_target_v3_boot_l0.5.npy`、"
                         "cache 变体 `cache_all_v3_boot_l0.5/`、汇总 `bootstrap_summary_v3.json`"
                         "（默认空前缀 = V₂ 那轮的命名，逐位不变）")
    ap.add_argument("--no-variants", action="store_true", help="不生成 cache 变体目录（只写 npy）")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--apply-tanh", action="store_true",
                    help="诊断用：对 V₁ 输出套 tanh 再当 bootstrap（默认**不套**，与训练/探针同空间）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cache = Path(args.cache) if Path(args.cache).is_absolute() else REPO / args.cache
    outd = Path(args.out_dir) if args.out_dir else cache
    if not outd.is_absolute():
        outd = REPO / outd
    outd.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    pfx = args.out_prefix or ""
    src_name = Path(args.ckpt).stem
    print(f"[boot] cache={cache}  源网={args.ckpt}（{src_name}）  tau={args.tau}  λ={lambdas}"
          f"  out_prefix={pfx!r}  device={dev}")

    b, s, p, v, meta = load_cache(cache)
    counts = np.asarray(meta["counts"], dtype=np.int64)
    N = int(counts.sum())
    print(f"[boot] {len(counts)} 局 / {N} 帧；board={b.shape} stats={s.shape}")

    from my_ai.az_intent.az_selfplay import load_three_models
    _cls, _pos, value_model = load_three_models(args.ckpt)
    value_model.to(dev).eval()

    # ---- 1) 视角自检 ------------------------------------------------------------
    chk = player_selfcheck(p, counts, args.tau)

    # ---- 2) 源网对每帧前向（裸输出） ---------------------------------------------
    all_idx = np.arange(N, dtype=np.int64)
    v_all = forward_value(value_model, b, s, all_idx, dev, args.batch_size,
                          apply_tanh=args.apply_tanh)
    print(f"[boot] {src_name} 全帧前向：mean={v_all.mean():+.4f} std={v_all.std():.4f} "
          f"range=[{v_all.min():+.4f},{v_all.max():+.4f}]"
          f"{'  (套了 tanh)' if args.apply_tanh else '  (裸输出，与标签同空间)'}")

    # ---- 3) 按局内偏移对齐 t ↔ t+τ ----------------------------------------------
    offs = np.concatenate([[0], np.cumsum(counts)])
    valid = np.zeros(N, dtype=bool)
    v_next = np.zeros(N, dtype=np.float32)
    sign_flip = 0
    for g in range(len(counts)):
        a, e = int(offs[g]), int(offs[g + 1])
        n_g = e - a
        if n_g <= args.tau:
            continue
        t = np.arange(a, e - args.tau)                 # 全部落在同一局内
        src = t + args.tau
        same = (np.asarray(p[t]) == np.asarray(p[src]))
        sign_flip += int((~same).sum())
        v_next[t] = np.where(same, v_all[src], -v_all[src])
        valid[t] = True
    vt = np.asarray(v, dtype=np.float32)
    print(f"[boot] 有 bootstrap 的帧 {int(valid.sum())}/{N} = {valid.mean() * 100:.2f}%"
          f"（其余退 terminal）；符号翻转 {sign_flip} 帧")
    print(f"[boot] {src_name}(s_{{t+τ}}) 已对齐视角后：mean={v_next[valid].mean():+.4f} "
          f"std={v_next[valid].std():.4f} range=[{v_next[valid].min():+.4f},{v_next[valid].max():+.4f}]")
    # bootstrap 项与 terminal 的一致性（"源网有没有把终局血差的大方向学到"）
    d = v_next[valid] - vt[valid]
    print(f"[boot] {src_name}(s_{{t+τ}}) − terminal：mean={d.mean():+.4f} MAE={np.abs(d).mean():.4f} "
          f"corr={np.corrcoef(v_next[valid], vt[valid])[0, 1]:+.4f}")

    # ---- 4) 三个 λ 的标签 -------------------------------------------------------
    rows = [{"name": "terminal", "n": N, "mean": float(vt.mean()), "std": float(vt.std()),
             "min": float(vt.min()), "max": float(vt.max()), "corr_vs_terminal": 1.0}]
    paths, label_arrs = {}, {}
    for lam in lambdas:
        lab = make_labels(vt, v_next, valid, lam)
        if not np.isfinite(lab).all():
            raise SystemExit(f"[boot] !! λ={lam} 的标签里有 NaN/Inf")
        r = summary_row(f"boot_l{lam}", lab, vt, v_next, valid)
        r["lambda"] = lam
        rows.append(r)
        fn = outd / f"value_target_{pfx}boot_l{lam:g}.npy"
        np.save(fn, lab)
        paths[lam], label_arrs[lam] = fn, lab
        print(f"[boot] λ={lam:<4g} mean={r['mean']:+.4f} std={r['std']:.4f} "
              f"range=[{r['min']:+.3f},{r['max']:+.3f}] "
              f"corr(terminal)={r['corr_vs_terminal']:+.4f} "
              f"（bootstrap 帧上 {r['corr_vs_terminal_bootonly']:+.4f}） -> {fn.name}")

    # ---- 5) 训练用 cache 变体（硬链接） -----------------------------------------
    variants = {}
    if not args.no_variants:
        for lam in lambdas:
            dst = Path(str(cache) + f"_{pfx}boot_l{lam:g}")
            build_cache_variant(cache, dst, label_arrs[lam])
            variants[f"l{lam:g}"] = str(dst)
            print(f"[boot] cache 变体 -> {dst}（board/stats/player/meta 硬链接）")

    sum_stem = f"bootstrap_summary{('_' + pfx.strip('_')) if pfx else ''}"
    sum_path = outd / f"{sum_stem}.json"
    sum_path.write_text(json.dumps({
        "cache": str(cache), "ckpt": str(args.ckpt), "src_name": src_name, "tau": args.tau,
        "lambdas": lambdas, "apply_tanh": bool(args.apply_tanh), "out_prefix": pfx,
        "n_games": int(len(counts)), "n_frames": N,
        "player_check": chk,
        "v1_pred": {"mean": float(v_all.mean()), "std": float(v_all.std()),
                    "min": float(v_all.min()), "max": float(v_all.max())},
        "bootstrap_item": {"mean": float(v_next[valid].mean()),
                           "std": float(v_next[valid].std()),
                           "mae_vs_terminal": float(np.abs(d).mean()),
                           "corr_vs_terminal": float(np.corrcoef(v_next[valid], vt[valid])[0, 1])},
        "labels": rows, "npy": {f"l{k:g}": str(v) for k, v in paths.items()},
        "cache_variants": variants,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[boot] 汇总 -> {sum_path}")
    print("[boot] 判据：terminal std≈0.53；bootstrap 标签 std 应接近或略小、"
          "corr(terminal) 应高（λ 越大越低，但不该掉到 0.5 以下）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
