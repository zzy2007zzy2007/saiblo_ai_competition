"""值网金币敏感性标准测试（可复用）。

给定一个可微的 value_fn(board, stats) -> value，自动跑：
  1. 按 cd 分层（cd=0 能放 / cd>0 不能放）的金币联动 sweep（coins 0→300，三特征一致联动）；
  2. 局部梯度 ∂value/∂coins（autograd，链式法则：coins/300→1/300、safe_coin→coins>reserve、
     coin_ratio→1/敌币）；
  3. 输出标准报告（sweep 表 + 梯度表 + cd 条件比）。

用法：只改 value_fn 就行（鸭子类型：任何 (board, stats)->value 的可微 callable）。
"""
from __future__ import annotations
import numpy as np
import torch

COIN_IDX, SAFE_IDX, RATIO_IDX, ENEMY_IDX = 22, 3, 2, 23


def _sample_cd_groups(cd_all, n_per_group=150, seed=0):
    rng = np.random.default_rng(seed)
    cd0 = np.nonzero(cd_all == 0)[0]
    cdp = np.nonzero(cd_all > 0)[0]
    return (cd0[rng.choice(len(cd0), n_per_group, replace=False)],
            cdp[rng.choice(len(cdp), n_per_group, replace=False)])


def _sweep_stats(stats0, xs):
    """stats0: (n,42)；返回 (m*n,42) 的联动 sweep（coins=x 时三特征一致设定）。"""
    n = stats0.shape[0]
    m = len(xs)
    reserve = stats0[:, COIN_IDX] * 300.0 - stats0[:, SAFE_IDX]
    enemy_coins = np.maximum(stats0[:, ENEMY_IDX] * 300.0, 1.0)
    st = np.tile(stats0, (m, 1))
    for k, x in enumerate(xs):
        seg = slice(k * n, (k + 1) * n)
        st[seg, COIN_IDX] = x / 300.0
        st[seg, SAFE_IDX] = np.maximum(x - reserve, 0.0)
        st[seg, RATIO_IDX] = x / enemy_coins
    return st, reserve, enemy_coins


def _local_grad(value_fn, board0, stats0, dev):
    """局部 ∂value/∂coins（autograd，链式法则），stats0: (n,42)。返回标量均值。"""
    n = stats0.shape[0]
    reserve = stats0[:, COIN_IDX] * 300.0 - stats0[:, SAFE_IDX]
    enemy_coins = np.maximum(stats0[:, ENEMY_IDX] * 300.0, 1.0)
    gs = np.zeros(n, np.float32)
    for i in range(0, n, 50):
        j = np.arange(i, min(i + 50, n))
        st = torch.from_numpy(np.ascontiguousarray(stats0[j].copy())).to(dev).requires_grad_(True)
        bd = torch.from_numpy(np.ascontiguousarray(board0[j].astype(np.float32))).to(dev)
        out = value_fn(bd, st).reshape(-1)
        g = torch.autograd.grad(out.sum(), st)[0]
        c3 = torch.from_numpy((stats0[j, SAFE_IDX] > 0).astype(np.float32)).to(dev)
        c2 = torch.from_numpy((1.0 / enemy_coins[j]).astype(np.float32)).to(dev)
        gs[j] = (g[:, COIN_IDX] / 300.0 + g[:, SAFE_IDX] * c3 + g[:, RATIO_IDX] * c2).cpu().numpy()
    return gs.mean()


def coin_sens_report(value_fn, name, cache_dir="training_history/qnet_action/cache",
                     dev="cuda", n_per_group=150, xs=None):
    """跑一次标准测试并打印报告。value_fn: (board, stats) -> value，可微。"""
    from my_ai.az_intent.qnet_action import load_cache
    b, s, a, player, coins, cd, meta = load_cache(cache_dir)
    stats_all = np.asarray(s, np.float32)
    cd_all = np.asarray(cd)
    board_all = np.asarray(b)
    if xs is None:
        xs = np.arange(0, 301, 10)
    idx0, idxp = _sample_cd_groups(cd_all, n_per_group)

    print(f"\n{'='*80}\n===== {name} =====\n{'='*80}", flush=True)
    print(f"\n--- 金币联动 sweep（coins 0→300，每 {int(xs[1]-xs[0])} 币）---", flush=True)
    print(f"{'coins':>5} | {'cd=0':>10} | {'cd>0':>10}", flush=True)
    means = {}
    slopes = {}
    for gname, gidx in [("cd=0", idx0), ("cd>0", idxp)]:
        stats0 = stats_all[gidx]
        board0 = board_all[gidx].astype(np.float32)
        n = len(gidx)
        st, _, _ = _sweep_stats(stats0, xs)
        bd = torch.from_numpy(np.tile(board0, (len(xs), 1, 1, 1))).to(dev)
        stt = torch.from_numpy(np.ascontiguousarray(st)).to(dev)
        with torch.no_grad():
            out = value_fn(bd, stt).cpu().numpy().reshape(len(xs), n).mean(axis=1)
        means[gname] = out
        slopes[gname] = np.diff(out).mean() / (xs[1] - xs[0])
    for k, x in enumerate(xs):
        if x % 20 == 0 or x in (90, 110):
            print(f"{int(x):>5} | {means['cd=0'][k]:+10.5f} | {means['cd>0'][k]:+10.5f}", flush=True)

    print(f"\n--- 局部梯度 ∂/∂coins + cd 条件比 ---", flush=True)
    print(f"{'组':>6} | {'∂/∂coins':>12} | {'HP/100币':>9}", flush=True)
    g0 = _local_grad(value_fn, board_all[idx0], stats_all[idx0], dev)
    gp = _local_grad(value_fn, board_all[idxp], stats_all[idxp], dev)
    print(f"{'cd=0':>6} | {g0:+12.6f} | {g0*2000:>9.2f}", flush=True)
    print(f"{'cd>0':>6} | {gp:+12.6f} | {gp*2000:>9.2f}", flush=True)
    print(f"{'条件比':>6} | {g0/max(gp,1e-9):>12.2f}×", flush=True)
    print(f"{'全程斜率':>6} | cd=0 {slopes['cd=0']:+.6f} / cd>0 {slopes['cd>0']:+.6f} "
          f"(比值 {slopes['cd=0']/max(slopes['cd>0'],1e-9):.2f}×)", flush=True)
    return {"g0": g0, "gp": gp, "slope0": slopes["cd=0"], "slopep": slopes["cd>0"]}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "code"); sys.path.insert(0, "Ant-Game")
    from my_ai.az_intent.az_selfplay import load_three_models
    dev = torch.device("cuda")
    _, _, vm = load_three_models("checkpoints/posnet_A_k5_m32.pt")
    vm.to(dev).eval()
    coin_sens_report(lambda bd, st: vm(bd, st)["value"].reshape(-1), "V(s)", dev=dev)
