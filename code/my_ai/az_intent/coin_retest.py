"""金币实验正确口径重测：三特征（coins/300、safe_coin、coin_ratio）+ 总金币（三特征联动），
每个都测 ∂/∂、cd=0 vs cd≥0.6 条件比、90 币折点。覆盖 V(s)/V_HOLD_terminal/V_HOLD_kgeo50/V_chain。

修正之前只扫 coins/300 的偏导数口径。总金币 sweep 不改游戏状态，而是按每个局面的
reserve=coins−safe_coin、enemy_coins 把三个金币特征一致地设成"coins=C"的值。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.az_selfplay import load_three_models
from my_ai.az_intent.qnet_action import _load_qnet, load_cache, N_CLASS, HOLD, CD_IDX
from my_ai.az_intent.pmulti_net import PMultiNet

COIN_IDX = 22
SAFE_IDX = 3
RATIO_IDX = 2
ENEMY_COIN_IDX = 23

dev = torch.device("cuda")


def main() -> int:
    b, s, a, player, coins, cd, meta = load_cache("training_history/qnet_action/cache")
    N = int(meta["counts"].sum())
    rng = np.random.default_rng(0)
    idx = rng.choice(N, 300, replace=False)
    board0 = np.asarray(b[idx], np.float32)
    stats0 = np.asarray(s[idx], np.float32)
    n = len(idx)

    reserve = stats0[:, COIN_IDX] * 300.0 - stats0[:, SAFE_IDX]     # EMP 储备
    enemy_coins = np.maximum(stats0[:, ENEMY_COIN_IDX] * 300.0, 1.0)

    _, _, vm = load_three_models("checkpoints/posnet_A_k5_m32.pt")
    vm.to(dev).eval()
    HOLD_VEC = np.zeros(N_CLASS, dtype=np.float32); HOLD_VEC[HOLD] = 1.0

    def q_hold(path):
        q = _load_qnet("checkpoints/posnet_A_k5_m32.pt", path, dev); q.eval()
        return q
    q_term = q_hold("training_history/qnet_action/qnet_terminal.pt")
    q_kgeo = q_hold("training_history/qnet_action/qnet_kgeo50.pt")

    psd = torch.load("training_history/qnet_action/pmulti.pt", map_location="cpu", weights_only=False)
    pm = PMultiNet(vm, train_encoder=False).to(dev)
    pm.p_head.load_state_dict(psd["p_head"]); pm.eval()

    def make_q_parts(path):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        qam = nn.Sequential(nn.Linear(N_CLASS, 64), nn.ReLU()).to(dev)
        qam.load_state_dict(sd["action_mlp"])
        qh = nn.Sequential(nn.Linear(pm.state_dim + 64, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)
        qh.load_state_dict(sd["q_head"])
        return qam, qh

    qam_t, qh_t = make_q_parts("training_history/qnet_action/qnet_terminal.pt")
    qam_k, qh_k = make_q_parts("training_history/qnet_action/qnet_kgeo50.pt")

    def f_v(bd, st):
        with torch.no_grad():
            return vm(torch.from_numpy(bd).to(dev), torch.from_numpy(st).to(dev))["value"].reshape(-1).cpu().numpy()

    def f_hold(q):
        def f(bd, st):
            with torch.no_grad():
                return q(torch.from_numpy(bd).to(dev), torch.from_numpy(st).to(dev),
                         torch.from_numpy(np.tile(HOLD_VEC, (st.shape[0], 1)).astype(np.float32)).to(dev)).cpu().numpy()
        return f

    def f_chain(qam, qh):
        def f(bd, st):
            with torch.no_grad():
                se = pm.encoder(torch.from_numpy(bd).to(dev), torch.from_numpy(st).to(dev))["state_emb"]
                p = pm.p_head(se)
                a = qam(p)
                return qh(torch.cat([se, a], dim=1)).squeeze(-1).cpu().numpy()
        return f

    models = {"V(s)": f_v, "V_HOLD_terminal": f_hold(q_term), "V_HOLD_kgeo50": f_hold(q_kgeo),
              "V_chain_terminal": f_chain(qam_t, qh_t), "V_chain_kgeo50": f_chain(qam_k, qh_k)}

    def run(fn, st, bd):
        total = st.shape[0]
        out = np.zeros(total, dtype=np.float32)
        for i in range(0, total, 100):
            j = np.arange(i, min(i + 100, total))
            out[i:i + len(j)] = fn(np.ascontiguousarray(bd[j]), np.ascontiguousarray(st[j]))
        return out

    def make_stats(feat, xs):
        """feat: 'coins/300'|'safe_coin'|'coin_ratio'|'total'。返回 (n*m, 42)（sweep-major）。"""
        m = len(xs)
        st = np.tile(stats0, (m, 1))          # 顺序 [s0..s299, s0..s299, ...]（sweep-major）
        for k, x in enumerate(xs):
            seg = slice(k * n, (k + 1) * n)
            if feat == "coins/300":
                st[seg, COIN_IDX] = x
            elif feat == "safe_coin":
                st[seg, SAFE_IDX] = x
            elif feat == "coin_ratio":
                st[seg, RATIO_IDX] = x
            elif feat == "总金币(联动)":
                st[seg, COIN_IDX] = x / 300.0
                st[seg, SAFE_IDX] = np.maximum(x - reserve, 0.0)
                st[seg, RATIO_IDX] = x / enemy_coins
        return st

    feats = [("coins/300", np.linspace(0, 1.0, 41), 0.30),
             ("safe_coin", np.linspace(0, 180, 41), 90.0),
             ("coin_ratio", np.linspace(0, 5, 41), None),
             ("总金币(联动)", np.linspace(0, 300, 41), 90.0)]

    print("=" * 100)
    for mname, fn in models.items():
        print(f"\n===== {mname} =====", flush=True)
        print(f"{'特征':<16} {'∂/∂(cd=0)':>11} {'∂/∂(cd≥0.6)':>11} {'条件比':>8} {'90左/右':>9}", flush=True)
        for fname, xs, kink_pt in feats:
            slopes = {}
            curves = {}
            for cdv in (0.0, 0.6):
                st = make_stats(fname, xs)
                st[:, CD_IDX] = cdv
                bd = np.tile(board0, (len(xs), 1, 1, 1))
                curves[cdv] = run(fn, st, bd).reshape(len(xs), n).mean(axis=1)   # 每 sweep 点对 300 局面取均值
                slopes[cdv] = float(np.polyfit(xs, curves[cdv], 1)[0])
            ratio = slopes[0.0] / slopes[0.6] if abs(slopes[0.6]) > 1e-9 else float("nan")
            kink = ""
            if kink_pt is not None:
                d1 = np.diff(curves[0.0]) / np.diff(xs)
                i90 = int(np.argmin(np.abs(xs - kink_pt)))
                if 0 < i90 < len(d1) and abs(d1[i90]) > 1e-9:
                    kink = f"{d1[i90 - 1] / d1[i90]:.2f}"
            print(f"{fname:<16} {slopes[0.0]:+10.5f} {slopes[0.6]:+10.5f} {ratio:>7.2f}× {kink:>9}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
