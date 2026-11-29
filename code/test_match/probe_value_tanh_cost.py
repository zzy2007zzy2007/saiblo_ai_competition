"""量化「值网 tanh 口径」到底损失了多少信息（只读探针，不改任何东西）。

回应 `docs/value_net_clip_tanh_audit_20261105.md` §2/§3 的三个问题：

1. 现役值网 `posnet_A_k5_m32.pt` 的 **裸输出**分布 vs **tanh 后**分布（现在到底饱和不饱和）；
2. tanh 对**排序**有没有影响（理论上单调变换 ⇒ Spearman 不变，这里实测确认）；
3. tanh 对**度量**（search 会平均的量）压掉多少：R²、Pearson、|Δ|/标签误差、以及
   `1-tanh²`（= dtanh/draw）在"大胜"区的量级 ⇒ 尾部差异被放大/压缩多少倍。

另外给一张"按标签分桶的预测均值"表：标签 = 1.0（20 HP 以上大胜）的帧，值网读成多少？
这就是"读不出大胜 vs 险胜"的直接读数。

数据：`training_history/collect_v2_s1`（256 局自对弈，172,752 决策点，terminal 标签）。
用法：
    python code/test_match/probe_value_tanh_cost.py            # 默认前 64 局（≈43k 帧，GPU 数秒）
    python code/test_match/probe_value_tanh_cost.py --games 256
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass


def _r2(pred: np.ndarray, tgt: np.ndarray) -> float:
    ss_res = float(((pred - tgt) ** 2).sum())
    ss_tot = float(((tgt - tgt.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--data", default="training_history/collect_v2_s1")
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from my_ai.az_intent.az_selfplay import load_three_models

    _, _, vmodel = load_three_models(str(REPO / a.ckpt))
    vmodel.to(dev).eval()

    fs = sorted(Path(REPO / a.data).glob("*.npz"))[: a.games]
    raws, tgts, games = [], [], []
    for f in fs:
        z = np.load(f)
        b = np.asarray(z["board"], dtype=np.float32)
        s = np.asarray(z["stats"], dtype=np.float32)
        t = np.asarray(z["value_target"], dtype=np.float32)
        out = np.empty(len(t), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(t), a.batch_size):
                xb = torch.from_numpy(b[i:i + a.batch_size]).to(dev)
                xs = torch.from_numpy(s[i:i + a.batch_size]).to(dev)
                out[i:i + a.batch_size] = vmodel(xb, xs)["value"].squeeze(-1).cpu().numpy()
        raws.append(out)
        tgts.append(t)
        games.append(np.full(len(t), f.stem, dtype=object))
    raw = np.concatenate(raws)
    tgt = np.concatenate(tgts)
    v = np.tanh(raw)

    print(f"[probe] ckpt={a.ckpt}  games={len(fs)}  frames={len(raw)}  device={dev}")
    print(f"[probe] 标签：min {tgt.min():+.3f} max {tgt.max():+.3f} std {tgt.std():.4f} "
          f"| |label|==1 的帧 {(np.abs(tgt) >= 0.999).mean() * 100:.1f}%")

    print("\n=== 1. 裸输出 vs tanh 后 ===")
    print(f"  raw : min {raw.min():+.4f} p1 {np.percentile(raw, 1):+.4f} "
          f"p50 {np.percentile(raw, 50):+.4f} p99 {np.percentile(raw, 99):+.4f} max {raw.max():+.4f} "
          f"std {raw.std():.4f}")
    print(f"  tanh: min {v.min():+.4f} p1 {np.percentile(v, 1):+.4f} "
          f"p50 {np.percentile(v, 50):+.4f} p99 {np.percentile(v, 99):+.4f} max {v.max():+.4f} "
          f"std {v.std():.4f}")
    for thr in (0.8, 0.9, 0.95, 0.99):
        print(f"  |tanh| > {thr:.2f} 的帧: {(np.abs(v) > thr).mean() * 100:5.2f}%   "
              f"(这些帧 dtanh/draw = 1-v² ≤ {(1 - thr ** 2):.3f})")

    print("\n=== 2. 排序是否受 tanh 影响（单调变换应不变）===")
    print(f"  Spearman(raw, label)  = {_spearman(raw, tgt):+.4f}")
    print(f"  Spearman(tanh, label) = {_spearman(v, tgt):+.4f}")
    print(f"  Spearman(raw, tanh)   = {_spearman(raw, v):+.4f}  ← 恒等于 1.0 就是'排序没变'")

    print("\n=== 3. 度量（search 会平均的量）受 tanh 影响 ===")
    print(f"  R²(raw, label)   = {_r2(raw, tgt):+.4f}    Pearson = {np.corrcoef(raw, tgt)[0, 1]:+.4f}")
    print(f"  R²(tanh, label)  = {_r2(v, tgt):+.4f}    Pearson = {np.corrcoef(v, tgt)[0, 1]:+.4f}")
    print(f"  MAE(raw) = {np.abs(raw - tgt).mean():.4f}   MAE(tanh) = {np.abs(v - tgt).mean():.4f}  (标签单位)")

    print("\n=== 4. 按标签分桶：大胜被读成多少（HP = 20 × 值）===")
    edges = [(-1.01, -0.999), (-0.999, -0.8), (-0.8, -0.5), (-0.5, -0.2), (-0.2, 0.2),
             (0.2, 0.5), (0.5, 0.8), (0.8, 0.999), (0.999, 1.01)]
    rows = []
    for lo, hi in edges:
        m = (tgt >= lo) & (tgt < hi) if lo < 0 else (tgt >= lo) & (tgt <= hi + 1e-6)
        if m.sum() == 0:
            continue
        rows.append(dict(lo=lo, hi=hi, n=int(m.sum()),
                         tgt=float(tgt[m].mean()), raw=float(raw[m].mean()),
                         tanh=float(v[m].mean()), err_hp=float((v[m].mean() - tgt[m].mean()) * 20)))
        print(f"  标签[{lo:+.2f},{hi:+.2f})  n={int(m.sum()):6d}  真值 {tgt[m].mean():+.3f} "
              f"| raw {raw[m].mean():+.3f} | tanh {v[m].mean():+.3f} "
              f"| 读成 {(v[m].mean()) * 20:+6.2f} HP（真值 {tgt[m].mean() * 20:+6.2f} HP，"
              f"偏差 {(v[m].mean() - tgt[m].mean()) * 20:+5.2f} HP）")

    print("\n=== 5. 分区 MAE（同一个网、同一批帧，只换输出口径）===")
    for lo, hi, name in ((0.8, 1.01, "|label| ≥ 0.8（大胜/大败）"), (0.5, 0.8, "0.5 ≤ |label| < 0.8"),
                         (0.0, 0.5, "|label| < 0.5（胶着）")):
        m = (np.abs(tgt) >= lo) & (np.abs(tgt) < hi)
        if not m.any():
            continue
        print(f"  {name:26s} n={int(m.sum()):6d}  MAE raw {np.abs(raw[m] - tgt[m]).mean():.4f} "
              f"({np.abs(raw[m] - tgt[m]).mean() * 20:5.2f} HP) | "
              f"tanh {np.abs(v[m] - tgt[m]).mean():.4f} ({np.abs(v[m] - tgt[m]).mean() * 20:5.2f} HP)")

    # 尾部"能否区分"：同一侧 |label|=1 的帧 vs 0.8~0.999 的帧，tanh 读数差多少
    win1 = np.abs(tgt) >= 0.999
    win8 = (np.abs(tgt) >= 0.8) & (np.abs(tgt) < 0.999)
    if win1.any() and win8.any():
        d_raw = raw[win1].mean() - raw[win8].mean()
        d_v = v[win1].mean() - v[win8].mean()
        print(f"\n  尾部区分度：|label|=1.0 的帧（n={int(win1.sum())}）vs 0.8~0.999（n={int(win8.sum())}）")
        print(f"    raw 差 {d_raw:+.4f}（= {d_raw * 20:+.2f} HP）   tanh 差 {d_v:+.4f}（= {d_v * 20:+.2f} HP）")

    if a.out_json:
        p = Path(a.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(
            ckpt=a.ckpt, games=len(fs), frames=int(len(raw)),
            raw=dict(min=float(raw.min()), max=float(raw.max()), std=float(raw.std()),
                     p1=float(np.percentile(raw, 1)), p99=float(np.percentile(raw, 99))),
            tanh=dict(min=float(v.min()), max=float(v.max()), std=float(v.std()),
                      p1=float(np.percentile(v, 1)), p99=float(np.percentile(v, 99))),
            spearman=dict(raw_label=_spearman(raw, tgt), tanh_label=_spearman(v, tgt),
                          raw_tanh=_spearman(raw, v)),
            r2=dict(raw__label=_r2(raw, tgt), tanh__label=_r2(v, tgt)),
            mae=dict(raw=float(np.abs(raw - tgt).mean()), tanh=float(np.abs(v - tgt).mean())),
            bins=rows,
        ), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[probe] 已写出 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
