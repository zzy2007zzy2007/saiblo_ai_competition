"""位置网（动作图）ckpt 的"输出有没有动"读数：recall@k + 与教师/初始 ckpt 的排序相关性。

为什么需要：β2=0.999 塌缩时 loss 会照常小幅下降（甚至单调下降），但**输出的排序几乎不变**
（= 输出停在先验/初始网）。只看 loss 分不出"学到东西"和"参数在动、输出没动"。
本脚本给出三个读数：
  * `@1/@4/@24`：教师 argmax 在模型排序里的名次（越大越好，训练器自带同一个口径）；
  * `ρ(model, teacher)`：逐 (局面, 操作类) 的 Spearman（模型分数 vs 教师分数）；
  * `ρ(model, init)`：**与初始 ckpt 的 Spearman** —— ≈1.0 说明输出几乎没离开起点。

口径与 `code/my_ai/train_prior_v2.py` 的 `recall_stats` 逐位一致（同一 `g93*.npz` 切分、
同一 `chan_pred` 通道映射、同一 `min-cells>=2` 过滤）。⚠️ 但本脚本 min-cells 默认 2，
而 `train_prior_z.py` 默认 3 ⇒ 读数会略高于 z 版训练器的打印值，横比要看同一脚本的数字。

用法：
  python -u code/test_match/beta2_audit/analyze_prior_pred.py \
      --init checkpoints/posnet_A_k5_m32.pt \
      --ckpt training_history/beta2_audit/ckpt/B_prior_v2_b0999.pt \
      --ckpt training_history/beta2_audit/ckpt/B_prior_v2_b09.pt
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 与 train_prior_v2.py 逐位相同
OP2CH = {11: list(range(16)), 13: [16], 21: [17], 22: [18], 23: [19], 24: [20], 31: [21], 32: [22]}
NAME = {11: "build", 13: "downgrade", 21: "lightning", 22: "emp", 23: "deflector", 24: "evasion"}


def chan_pred(amap: torch.Tensor, op: int) -> torch.Tensor:
    if op == 11:
        return amap[0:16].mean(0)
    return amap[OP2CH[op][0]]


def load_games(files):
    out = []
    for f in files:
        d = np.load(f)
        feats, stt = d["feat"], d["stats"]
        cls, xs, ys = d["cand_cls"], d["cand_x"], d["cand_y"]
        vals, off = d["cand_val"], d["cand_off"]
        for i in range(len(off) - 1):
            a, b = int(off[i]), int(off[i + 1])
            per = {}
            for t, x, y, v in zip(cls[a:b], xs[a:b], ys[a:b], vals[a:b]):
                t = int(t)
                if t not in OP2CH:
                    continue
                m = per.setdefault(t, {})
                m[(int(x), int(y))] = max(m.get((int(x), int(y)), -1e9), float(v))
            if per:
                out.append((feats[i].astype(np.float32), stt[i].astype(np.float32), per))
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def readouts(model, games, ref=None, dev="cuda", min_cells=2):
    ks = (1, 4, 24)
    agg = {k: [0, 0] for k in ks}
    rho_t, rho_r = [], []
    per_op = {}
    for feat, stt, targets in games:
        amap = model(torch.from_numpy(feat).unsqueeze(0).to(dev),
                     torch.from_numpy(stt).unsqueeze(0).to(dev))["action_map"][0]
        amap_r = None
        if ref is not None:
            amap_r = ref(torch.from_numpy(feat).unsqueeze(0).to(dev),
                         torch.from_numpy(stt).unsqueeze(0).to(dev))["action_map"][0]
        for op, cells in targets.items():
            keys = list(cells.keys())
            if len(keys) < min_cells:
                continue
            v = np.array([cells[c] for c in keys], dtype=np.float64)
            sc = chan_pred(amap, op).detach().cpu().numpy()
            s = np.array([sc[x, y] for (x, y) in keys], dtype=np.float64)
            pos = int(np.where(np.argsort(-s) == int(np.argmax(v)))[0][0]) + 1
            d = per_op.setdefault(NAME.get(op, str(op)), {k: [0, 0] for k in ks})
            for k in ks:
                agg[k][0] += int(pos <= k); agg[k][1] += 1
                d[k][0] += int(pos <= k); d[k][1] += 1
            r = spearman(s, v)
            if not np.isnan(r):
                rho_t.append(r)
            if ref is not None:
                sr = chan_pred(amap_r, op).cpu().numpy()
                s2 = np.array([sr[x, y] for (x, y) in keys], dtype=np.float64)
                r2 = spearman(s, s2)
                if not np.isnan(r2):
                    rho_r.append(r2)
    return agg, rho_t, rho_r, per_op


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--pattern", default="g93*.npz")
    ap.add_argument("--holdout", type=int, default=4)
    ap.add_argument("--min-cells", type=int, default=2)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    from my_ai.az_intent.az_selfplay import load_three_models

    dev = "cuda" if (a.device == "auto" and torch.cuda.is_available()) else "cpu"
    files = sorted(glob.glob(str(_REPO / "training_history/prior_labels" / a.pattern)))
    hold = load_games(files[-a.holdout:])
    print(f"[prior] 留出 {len(hold)} 局面（{a.pattern} 最后 {a.holdout} 局）  min_cells={a.min_cells}")

    _, ref, _ = load_three_models(str(_REPO / a.init))
    ref.to(dev).eval()

    agg0, rt0, _, _ = readouts(ref, hold, None, dev, a.min_cells)
    print("\n%-44s %7s %7s %7s %9s %9s"
          % ("ckpt", "@1", "@4", "@24", "ρ(teacher)", "ρ(init)"))
    print("%-44s %6.1f%% %6.1f%% %6.1f%% %9.4f %9s"
          % ("(init) " + Path(a.init).name,
             100 * agg0[1][0] / max(1, agg0[1][1]), 100 * agg0[4][0] / max(1, agg0[4][1]),
             100 * agg0[24][0] / max(1, agg0[24][1]), float(np.nanmean(rt0)), "1.0000"))

    for ck in a.ckpt:
        _, m, _ = load_three_models(str(ck))
        m.to(dev).eval()
        agg, rt, rr, per = readouts(m, hold, ref, dev, a.min_cells)
        print("%-44s %6.1f%% %6.1f%% %6.1f%% %9.4f %9.4f"
              % (Path(ck).name,
                 100 * agg[1][0] / max(1, agg[1][1]), 100 * agg[4][0] / max(1, agg[4][1]),
                 100 * agg[24][0] / max(1, agg[24][1]),
                 float(np.nanmean(rt)), float(np.nanmean(rr))))
        for g, d in sorted(per.items()):
            n = d[1][1]
            if n:
                print("    %-12s n=%-5d @1=%5.1f%% @4=%5.1f%% @24=%5.1f%%"
                      % (g, n, 100 * d[1][0] / n, 100 * d[4][0] / n, 100 * d[24][0] / n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
