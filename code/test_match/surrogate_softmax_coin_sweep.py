"""§3e: counterfactual coin sweep on a *surrogate* trained to imitate the softmax label.

Same instrument as the old "value net has no 90 kink" probe
(`code/my_ai/az_intent/coin_retest.py`): keep the position fixed, set the three coin
features consistently to "coins = C", read the model, and compute the old kink metric
slope(80->90)/slope(90->100).

Two models are swept:
  * `V`        = the deployed value net (posnet_A_k5_m32 / valnet_A2), board+stats
                 -> should reproduce the previously reported "no fold" (ratio ~1.0)
  * `S_tau`    = HistGradientBoosting on the 42 stats features, target = softmax_value
                 of that decision (i.e. "what a flexible value net would learn about
                 coins if trained on the softmax label")
  * `Sres_tau` = same but target = softmax_value − V(s) (the menu option value only)

Feature layout (`Ant-Game/SDK/utils/features.py`): stats[22]=coins/300, stats[3]=safe_coin,
stats[2]=coin_ratio, stats[23]=enemy coins/300.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "Ant-Game", ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

COLL = ROOT / "training_history" / "collect_v2_s1"
OUT = ROOT / "training_history" / "rollout_softmax_value_20261105"
COIN_IDX, SAFE_IDX, RATIO_IDX, ENEMY_IDX = 22, 3, 2, 23
TAUS = (0.05, 0.1, 0.5, 1.0)
XS = np.linspace(0.0, 300.0, 61)


def load_stats():
    """(stats float32 [N,42], board-free) in the same row order as decisions.npz."""
    seeds = sorted(int(p.stem.split("seed")[1]) for p in COLL.glob("az_selfplay_seed*.npz"))
    out = []
    for s in seeds:
        z = np.load(COLL / f"az_selfplay_seed{s:05d}.npz")
        out.append(np.asarray(z["stats"], dtype=np.float32))
    return np.concatenate(out, axis=0)


def kink_metric(curve, xs, kink=90.0):
    """old metric: d1[i-1]/d1[i] at the grid point nearest `kink` (1.0 = no fold)."""
    d1 = np.diff(curve) / np.diff(xs)
    i = int(np.argmin(np.abs(xs - kink)))
    if not (0 < i < len(d1)) or abs(d1[i]) < 1e-12:
        return float("nan"), float("nan"), float("nan")
    return float(d1[i - 1] / d1[i]), float(d1[i - 1]), float(d1[i])


def main() -> int:
    import torch
    from sklearn.ensemble import HistGradientBoostingRegressor

    from my_ai.az_intent.az_selfplay import load_three_models

    d = np.load(OUT / "decisions.npz")
    dec = {k: d[k] for k in d.files}
    seeds = dec["seed"]
    y = {t: dec[f"softmax_{t}"].astype(np.float32) for t in TAUS}
    V = dec["V"].astype(np.float32)
    stats = load_stats()
    assert len(stats) == len(seeds), (len(stats), len(seeds))
    print(f"N={len(stats)} stats={stats.shape}")

    # ── train/val split by game (honest fit check; the target is a mean over positions,
    #    so what matters is that the model does not overfit the per-decision noise) ──
    ug = np.unique(seeds)
    rng = np.random.default_rng(0)
    val_games = set(rng.choice(ug, size=len(ug) // 5, replace=False).tolist())
    is_val = np.array([s in val_games for s in seeds])
    print(f"train {int((~is_val).sum())} / val {int(is_val.sum())} decisions "
          f"({len(ug)-len(val_games)} / {len(val_games)} games)")

    models = {}
    for name, target in [("V", None)] + \
                        [(f"S{t}", y[t]) for t in TAUS] + \
                        [(f"Sres{t}", y[t] - V) for t in TAUS]:
        if target is None:
            continue
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                          max_leaf_nodes=63, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)
        m.fit(stats[~is_val], target[~is_val])
        rmse = float(np.sqrt(np.mean((m.predict(stats[is_val]) - target[is_val]) ** 2)))
        sd = float(np.std(target[is_val]))
        print(f"  {name:<8} val RMSE={rmse:.4f} (target sd {sd:.4f}, "
              f"R2={1 - (rmse/sd) ** 2:+.3f})")
        models[name] = m

    # ── counterfactual sweep on 300 real positions (same protocol as coin_retest.py) ──
    n = len(stats)
    pick = rng.choice(n, size=300, replace=False)
    b0 = stats[pick].copy()
    reserve = b0[:, COIN_IDX] * 300.0 - b0[:, SAFE_IDX]
    enemy = np.maximum(b0[:, ENEMY_IDX] * 300.0, 1.0)

    def sweep_stats(C):
        st = b0.copy()
        st[:, COIN_IDX] = C / 300.0
        st[:, SAFE_IDX] = np.maximum(C - reserve, 0.0)
        st[:, RATIO_IDX] = C / enemy
        return st

    # deployed value net on the same 300 positions (board fixed, stats swept)
    seeds_sorted = sorted(int(p.stem.split("seed")[1]) for p in COLL.glob("az_selfplay_seed*.npz"))
    boards = []
    for s in seeds_sorted:
        z = np.load(COLL / f"az_selfplay_seed{s:05d}.npz")
        boards.append(np.asarray(z["board"], dtype=np.float32))
    board = np.concatenate(boards, axis=0)[pick]
    del boards

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, vm = load_three_models(str(ROOT / "checkpoints/posnet_A_k5_m32.pt"))
    vm.to(dev).eval()

    def vnet(st):
        out = np.zeros(len(st), dtype=np.float64)
        for i in range(0, len(st), 256):
            j = slice(i, i + 256)
            with torch.no_grad():
                b = torch.from_numpy(np.ascontiguousarray(board[j])).to(dev)
                s = torch.from_numpy(np.ascontiguousarray(st[j])).to(dev)
                out[i:i + 256] = torch.tanh(vm(b, s)["value"].reshape(-1)).cpu().numpy()
        return out

    print("\n=== counterfactual coin sweep (300 positions, three coin features linked) ===")
    print(f"{'model':<10} {'mean curve @60/90/120':>34} {'d/dcoins /100':>14} "
          f"{'kink90 (l/r)':>16}")
    curves = {}
    for name in ["V"] + list(models):
        vals = []
        for C in XS:
            st = sweep_stats(C)
            vals.append(float(vnet(st).mean()) if name == "V"
                        else float(models[name].predict(st).mean()))
        vals = np.asarray(vals)
        curves[name] = vals.tolist()
        slope = float(np.polyfit(XS, vals, 1)[0])
        k, dl, dr = kink_metric(vals, XS)
        i60 = int(np.argmin(np.abs(XS - 60)))
        i90 = int(np.argmin(np.abs(XS - 90)))
        i120 = int(np.argmin(np.abs(XS - 120)))
        print(f"{name:<10} {vals[i60]:+.4f} / {vals[i90]:+.4f} / {vals[i120]:+.4f}"
              f"{'':>8} {slope*100:>+14.4f} {k:>10.2f} ({dl*100:+.4f}/{dr*100:+.4f})")

    (OUT / "coin_sweep.json").write_text(json.dumps(
        {"xs": XS.tolist(), "curves": curves}, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {OUT/'coin_sweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
