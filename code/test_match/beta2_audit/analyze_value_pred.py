"""值网 ckpt 的"输出分布"读数：判断**输出是不是停在了先验（≈ 标签均值）**。

为什么需要：`train_value_net.py` 只打印 MSE / r。β2=0.999 塌缩时 MSE 会卡在一个比"常数基线"
只低一点点的位置，r 也照旧"看着还行"，肉眼分不出"学到一点"和"学到了但被步长压死"。
本脚本额外给：`mean(pred)`、`std(pred)/std(target)`（≈1 才叫"真的离开了先验"）、
以及**与初始 ckpt 的预测相关系数**（≈1.0 说明输出几乎没动）。

用法：
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/beta2_audit/analyze_value_pred.py \
      --cache training_history/value_retrain_v1/cache_snap1 --val-games 20 \
      --ckpt checkpoints/posnet_A_k5_m32.pt \
      --ckpt training_history/beta2_audit/ckpt/A_valnet_terminal_b0999.pt \
      --ckpt training_history/beta2_audit/ckpt/A_valnet_terminal_b09.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CH_OWN = 4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--val-games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    from my_ai.az_intent.az_selfplay import load_three_models

    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else "cpu")
    c = Path(a.cache)
    board = np.load(c / "board.npy", mmap_mode="r")
    stats = np.load(c / "stats.npy", mmap_mode="r")
    vt = np.asarray(np.load(c / "value_target.npy", mmap_mode="r"), dtype=np.float32)
    meta = np.load(c / "meta.npz", allow_pickle=True)
    counts = meta["counts"]

    # 复刻 train_value_net.py 的**按局**切分（同 seed、同 val-games ⇒ 逐位相同）
    rng = np.random.default_rng(a.seed)
    gi = rng.permutation(len(counts))
    val_g = set(int(x) for x in gi[:a.val_games])
    offs = np.concatenate([[0], np.cumsum(counts)])
    val_idx = np.concatenate([np.arange(offs[g], offs[g + 1]) for g in sorted(val_g)])

    tg = vt[val_idx]
    own = np.asarray(board[val_idx, CH_OWN] != 0).any(axis=(1, 2))
    print(f"[pred] cache={a.cache}  val {len(val_idx)} 决策点 / {a.val_games} 局   "
          f"标签 mean={tg.mean():+.4f} std={tg.std():.4f} var={tg.var():.4f}")
    print(f"[pred] 分组：有塔 n={int(own.sum())}  无塔 n={int((~own).sum())}")

    preds = {}
    for ck in a.ckpt:
        _, _, vm = load_three_models(str(ck))
        vm.to(dev).eval()
        out = np.zeros(len(val_idx), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(val_idx), a.batch_size):
                j = val_idx[i:i + a.batch_size]
                bb = torch.from_numpy(np.asarray(board[j], dtype=np.float32)).to(dev)
                ss = torch.from_numpy(np.asarray(stats[j], dtype=np.float32)).to(dev)
                out[i:i + len(j)] = vm(bb, ss)["value"].squeeze(-1).float().cpu().numpy()
        preds[ck] = out

    ref = preds[a.ckpt[0]]
    print("\n%-58s %8s %8s %8s %8s %8s %8s %8s"
          % ("ckpt", "MSE", "R2", "r", "mean", "std", "std/σ", "corr(init)"))
    for ck, p in preds.items():
        mse = float(((p - tg) ** 2).mean())
        r2 = 1.0 - mse / float(tg.var())
        r = float(np.corrcoef(p, tg)[0, 1])
        cc = float(np.corrcoef(p, ref)[0, 1])
        print("%-58s %8.5f %8.4f %+8.3f %+8.4f %8.4f %8.2f %8.4f"
              % (Path(ck).name, mse, r2, r, p.mean(), p.std(), p.std() / tg.std(), cc))

    # 分组（有塔 / 无塔）—— 值网"会不会判有塔局面"是历史判据
    print("\n分组 MSE / r（有塔 | 无塔）：")
    for ck, p in preds.items():
        line = []
        for name, m in (("有塔", own), ("无塔", ~own)):
            if m.sum() > 2:
                pm, tm = p[m], tg[m]
                line.append("%s MSE=%.5f r=%+.3f" % (name, float(((pm - tm) ** 2).mean()),
                                                    float(np.corrcoef(pm, tm)[0, 1])))
        print("  %-56s %s" % (Path(ck).name, " | ".join(line)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
