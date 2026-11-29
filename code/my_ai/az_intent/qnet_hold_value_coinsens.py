"""V_HOLD(s) = Q(s, HOLD) 当成"价值网"，照 docs/value_net_coin_probe_20261030.md 的
P0-1/P0-2/P0-3 三个判据逐条跑，和现役值网 V(s) 对照。

方法（与 reference 完全一致）：
  - 纯输入空间扫：stats[22]=coins/300（0→1.0）、stats[26]=闪电cd/35（0→1.0），
    其余 40 维 stats + 整个 board 逐位不动。
  - P0-1：autograd ∂V/∂(stats[22]) 在各自真实金币处。
  - P0-2：V(coins) 曲线斜率。
  - P0-3：V(coins×cd) 曲面 → 判据1(条件斜率比 cd=0 vs cd≥0.6) / 判据2(90币折点) / 判据3(∂V/∂cd)。
样本 = training_history/qnet_action/cache 的真实局面（collect_v2_s1 统一自对局），按"有无己方塔"分组。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.az_selfplay import load_three_models
from my_ai.az_intent.qnet_action import QActionNet, _load_qnet, load_cache, N_CLASS, HOLD

HP_SCALE = 20.0
COIN_SCALE = 300.0
COIN_IDX = 22
CD_IDX = 26


def _onehot(c):
    v = np.zeros(N_CLASS, dtype=np.float32)
    v[c] = 1.0
    return v


def main() -> int:
    model_path = sys.argv[1] if len(sys.argv) > 1 else "training_history/qnet_action/qnet_terminal.pt"
    tag = sys.argv[2] if len(sys.argv) > 2 else "terminal"
    dev = torch.device("cuda")
    b, s, a, player, coins, cd, meta = load_cache("training_history/qnet_action/cache")
    N = int(meta["counts"].sum())
    _, _, value_model = load_three_models("checkpoints/posnet_A_k5_m32.pt")
    value_model.to(dev).eval()
    qnet = _load_qnet("checkpoints/posnet_A_k5_m32.pt", model_path, dev)
    qnet.eval()
    print(f"[hold] 加载 Q 网 {model_path}（tag={tag}，train_encoder={getattr(qnet, 'train_encoder', 0)}）",
          flush=True)
    HOLD_VEC = _onehot(HOLD)

    rng = np.random.default_rng(0)
    idx = rng.choice(N, 400, replace=False)
    board0 = np.asarray(b[idx], dtype=np.float32)
    stats0 = np.asarray(s[idx], dtype=np.float32)
    my_tower = (np.asarray(b[idx, 4] != 0).any(axis=(1, 2)))
    print(f"[hold] 采样 {len(idx)} 局面：有己方塔 {int(my_tower.sum())}、无塔 {int((~my_tower).sum())}",
          flush=True)

    xs = np.linspace(0.0, 1.0, 41)   # coins/300
    cds = np.linspace(0.0, 1.0, 11)  # cd/35

    def v_hold(stats_mat, board_mat):
        bb = torch.from_numpy(np.ascontiguousarray(board_mat)).to(dev)
        ss = torch.from_numpy(np.ascontiguousarray(stats_mat)).to(dev)
        with torch.no_grad():
            vs = value_model(bb, ss)["value"].reshape(-1)
            qh = qnet(bb, ss, torch.from_numpy(
                np.tile(HOLD_VEC, (board_mat.shape[0], 1)).astype(np.float32)).to(dev))
        return vs.cpu().numpy(), qh.cpu().numpy()

    def slope(curve, x):
        mean = curve.mean(axis=0)
        coef = np.polyfit(x, mean, 1)[0]
        per = np.polyfit(x, curve.T, 1)[0]
        return float(coef), float(np.median(per)), float(per.mean())

    groups = [("tower", my_tower), ("no_tower", ~my_tower)]

    print("\n" + "=" * 84)
    print("P0-2 + P0-1：∂/∂coins（扫 stats[22]=coins/300）与 autograd @真实金币")
    print("=" * 84, flush=True)
    results = {}
    for gname, mask in groups:
        if not mask.any():
            continue
        bd = board0[mask]; st = stats0[mask]
        n = bd.shape[0]
        # P0-2 曲线
        st_rep = np.repeat(st, len(xs), axis=0)
        st_rep[:, COIN_IDX] = np.tile(xs, n)
        bd_rep = np.repeat(bd, len(xs), axis=0)
        vs, qh = v_hold(st_rep, bd_rep)
        vs = vs.reshape(n, len(xs)); qh = qh.reshape(n, len(xs))
        s_v = slope(vs, xs); s_h = slope(qh, xs)
        # P0-1 autograd @真实金币
        with torch.enable_grad():
            st_t = torch.from_numpy(np.ascontiguousarray(st.copy())).to(dev).requires_grad_(True)
            bd_t = torch.from_numpy(np.ascontiguousarray(bd.copy())).to(dev)
            gv = torch.autograd.grad(value_model(bd_t, st_t)["value"].sum(), st_t)[0][:, COIN_IDX].cpu().numpy()
            # V_HOLD 的梯度要流过 encoder（不经 no_grad）
            se = qnet.encoder(bd_t, st_t)["state_emb"]
            qq = qnet.q_head(torch.cat([se, qnet.action_mlp(
                torch.from_numpy(np.tile(HOLD_VEC, (n, 1)).astype(np.float32)).to(dev))], dim=1)).sum()
            gh = torch.autograd.grad(qq, st_t)[0][:, COIN_IDX].cpu().numpy()
        results[gname] = dict(s_v=s_v, s_h=s_h, gv=gv, gh=gh, n=n)
        print(f"\n[{gname}] n={n}")
        for nm, sl, g in (("V(s)", s_v, gv), ("V_HOLD", s_h, gh)):
            print(f"  {nm:>8}: P0-2 曲线斜率 {sl[0]:+.6f}/x (=每100币 {(sl[0]/3)*HP_SCALE:+.4f} HP) | "
                  f"逐局面斜率 中位 {sl[1]:+.6f} 均值 {sl[2]:+.6f} | "
                  f"P0-1 autograd 中位 {np.median(g):+.6f} 均值 {g.mean():+.6f} 正占比 {(g>0).mean():.0%}",
                  flush=True)

    # P0-3：用全样本（tower+no_tower 混合）扫曲面
    print("\n" + "=" * 84)
    print("P0-3：V(coins×cd) 二维曲面（全样本 400 局面）")
    print("=" * 84, flush=True)
    n = board0.shape[0]
    surf = {}
    for nm, fn in (("V(s)", lambda st, bd: value_model(torch.from_numpy(bd).to(dev),
                                                       torch.from_numpy(st).to(dev))["value"].reshape(-1)),
                   ("V_HOLD", lambda st, bd: qnet(torch.from_numpy(bd).to(dev),
                                                  torch.from_numpy(st).to(dev),
                                                  torch.from_numpy(np.tile(HOLD_VEC, (bd.shape[0], 1)).astype(np.float32)).to(dev)))):
        with torch.no_grad():
            S = np.zeros((len(cds), len(xs)), dtype=np.float64)
            for i, cdv in enumerate(cds):
                st = np.repeat(stats0, len(xs), axis=0)
                st[:, COIN_IDX] = np.tile(xs, n)
                st[:, CD_IDX] = cdv
                bd = np.repeat(board0, len(xs), axis=0)
                out = fn(np.ascontiguousarray(st, dtype=np.float32),
                         np.ascontiguousarray(bd, dtype=np.float32))
                S[i] = out.cpu().numpy().reshape(n, len(xs)).mean(axis=0)
            surf[nm] = S
    i90 = int(np.argmin(np.abs(xs - 0.30)))
    for nm in ("V(s)", "V_HOLD"):
        S = surf[nm]
        s_cd0 = np.polyfit(xs, S[0], 1)[0]
        late = [i for i, c in enumerate(cds) if c >= 0.6 - 1e-9]
        s_late = float(np.mean([np.polyfit(xs, S[i], 1)[0] for i in late]))
        # 判据2：90 币左/右斜率比
        d1 = np.diff(S, axis=1) / np.diff(xs)
        below = d1[0, i90 - 1]; above = d1[0, i90]
        rat90 = abs(below) / max(abs(above), 1e-12)
        # 判据3：∂V/∂cd 沿金币
        dcd = []
        for j in (0, int(np.argmin(np.abs(xs - 0.15))), i90, len(xs) - 1):
            dcd.append(np.polyfit(cds, S[:, j], 1)[0])
        print(f"\n[{nm}]")
        print(f"  判据1 条件斜率比：∂/∂coins | cd=0 = {s_cd0:+.6f}  | cd≥0.6 均值 = {s_late:+.6f}  "
              f"⇒ 比值 {s_cd0/max(abs(s_late),1e-12):.2f}× "
              f"({'cd=0 更值钱' if s_cd0 > s_late else '不分层/方向反'})", flush=True)
        print(f"  判据2 90 币折点：左斜率 {below:+.6f} / 右斜率 {above:+.6f} "
              f"⇒ 比 {rat90:.2f}（1.0=无折点）", flush=True)
        print(f"  判据3 ∂V/∂cd（coins=0/45/90/300）：" + " ".join(f"{d:+.6f}" for d in dcd), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
