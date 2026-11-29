"""探针：重训后的值网有没有长出 **90 台阶** 和 **cd==0 条件**（fireable 值不值得的直接判据）。

现役锚点（42 维 `posnet_A_k5_m32`，裸 output）：
    · 90 币处折点比（左/右局部斜率）  **1.03–1.14×**（≈ 没有台阶）
    · cd==0 vs cd>0 的金币条件比       **0.93–1.22×**（≈ 金币定价与闪电冷却无关）
本脚本用**同一台仪器**把现役 / A42 / B66m1 / C66m2 都量一遍，才可比。

两种 sweep 口径（`docs/fireable_retrain_plan_20261107.md` §4.1）：
  raw         只改 `stats[22]`（coins/300），fireable 冻结在记录值 ⇒ 与现役锚点同口径，也是 66 维网的下界
  consistent  `stats[22]`/`stats[3]`(safe_coin)/`stats[2]`(coin_ratio) 联动，并按 sidecar 的 `cost` 表
              用新金币**重算 fireable** ⇒ 部署时金币变了、整份输入真实会怎么变（66 维网的主口径）

## 为什么不能只用"局部斜率比"（踩过的坑）

值网对 `stats[22]` 的响应是**分段线性**的（MLP+ReLU，输入只经 `stats_mlp` 一层），
`95 币 vs 85 币` 之间通常没有任何 ReLU 翻面 ⇒ autograd 的局部斜率**逐位相同**，
比值恒 1.00（实测 p25=p75=1.00）。而 `fireable[17]`（模式 1）在 90 币处是**跳变**：
跳变落在两个格点之间，autograd 完全看不见它（导数对跳变是盲的）。
所以"90 台阶"必须用**跨 90 的差分**量：

    jump@90 = ΔV(88→90) − ΔV(90→92)        # 抠掉线性增长后的"折"
    step_ratio = |jump@90| / median|ΔV(相邻两格)|    # 台阶是普通一格变化的几倍

`step_ratio ≈ 1` = 没有台阶（与现役锚点同义）；`> 1.5` 才算长出折点。
另外报 `97%` 分位与 HP 换算，避免只看中位。

## 三个读数

  1. **90 台阶** `step_ratio` + `jump@90`（HP）—— 分别对 cd==0 / cd>0 两组算（天然的对照）
  2. **cd 条件比**：`∂V/∂coins | cd==0 ÷ cd>0`（各自真实金币处）+ 钉住 cd 的 `step_ratio` 剖面
  3. **ΔV(能不能放闪电)**：金币与其余输入逐位不动，只把 `fireable[17]` 翻成 0（×20 = HP）

用法：
    python code/test_match/probe_fireable_coin_curve.py --ckpt checkpoints/posnet_A_k5_m32.pt --mode 0
    python code/test_match/probe_fireable_coin_curve.py \\
        --ckpt training_history/fireable_v1/ckpt/C66m2.pt --mode 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from my_ai.network import AntWarNetwork, model_kwargs_from_ckpt  # noqa: E402

COIN_IDX = 22      # coins/300
SAFE_IDX = 3       # safe_coin（原始币数）
RATIO_IDX = 2      # coin_ratio = coins / enemy_coins
CD_IDX = 26        # 我方闪电剩余冷却 / 35
ENEMY_COIN_IDX = 23
LIGHTNING_CLASS = 17
LIGHTNING_COST = 90
HP_SCALE = 20.0

FIRE_NAMES = ["build", "uHEAVY", "uHEAVY+", "uICE", "uBEWITCH", "uQUICK", "uQUICK+", "uDOUBLE",
              "uSNIPER", "uMORTAR", "uMORTAR+", "uPULSE", "uMISSILE", "uPFAST", "uPSIEGE",
              "uPMEDIC", "down", "LIGHT", "EMP", "DEFL", "EVADE", "basespd", "baseant", "HOLD"]


# --------------------------------------------------------------------------- #
# fireable 重算（与 my_ai.fireable_features.fireable_from_cost_vector 同口径，向量化）
# --------------------------------------------------------------------------- #
def fire_block(cost: np.ndarray, coins: np.ndarray, mode: int) -> np.ndarray:
    """cost (n,24)（-1=结构不可用）；coins (n,) 原始币数 ⇒ (n,24) fireable。"""
    n, k = cost.shape
    out = np.zeros((n, k), dtype=np.float32)
    if mode <= 0:
        return out
    coins = np.asarray(coins, dtype=np.float32).reshape(-1)
    usable = cost >= 0
    if mode == 1:
        out[usable] = (coins[:, None] >= cost)[usable].astype(np.float32)
        return out
    free = usable & (cost <= 0)
    paid = usable & (cost > 0)
    out[free] = 1.0
    c = np.where(paid, cost, 1.0)
    margin = (coins[:, None] - c) / c
    out[paid] = (1.0 + np.clip(margin, -1.0, 1.0))[paid]
    return out


# --------------------------------------------------------------------------- #
# 取样
# --------------------------------------------------------------------------- #
def pick_lightning_positions(data_dir: Path, fire_dir: Path, n: int, seed: int) -> dict:
    """专门抽"**现在真能放闪电**"的局面（cd==0 ∧ coins≥90 ∧ 闪电结构可用）。

    主样本里这种局面只占 ~3%（全 172752 帧里 3811 个），200 个局面的样本只能抽到个位数，
    ΔV(fireable[17]) 的统计量太弱。这里单独抽，用 sidecar 先筛行，再只读这些局的 board。
    """
    cand = []
    meta = {}
    for f in sorted(data_dir.glob("*.npz")):
        if f.name.startswith("_"):
            continue
        fp = fire_dir / f.name
        if not fp.exists():
            continue
        z = np.load(fp)
        ok = np.nonzero((z["cd_light"] == 0) & (z["coins"] >= 90)
                        & (z["cost"][:, LIGHTNING_CLASS] >= 0))[0]
        if ok.size == 0:
            continue
        meta[f.stem] = dict(coins=z["coins"], cd=z["cd_light"], cost=z["cost"],
                            fire1=z["fire1"], fire2=z["fire2"])
        cand.extend((f.stem, int(i)) for i in ok)
    if not cand:
        return None
    rng = np.random.default_rng(seed)
    sel = [cand[i] for i in rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
    by_stem: dict[str, list[int]] = {}
    for stem, i in sel:
        by_stem.setdefault(stem, []).append(i)
    boards, stats, cost, coins, cd, f1, f2 = [], [], [], [], [], [], []
    for stem, rows in by_stem.items():
        z = np.load(data_dir / f"{stem}.npz")
        b, s = z["board"], z["stats"].astype(np.float32)
        m = meta[stem]
        for i in rows:
            boards.append(np.asarray(b[i], dtype=np.float32))
            stats.append(s[i])
            cost.append(m["cost"][i])
            coins.append(int(m["coins"][i]))
            cd.append(int(m["cd"][i]))
            f1.append(m["fire1"][i])
            f2.append(m["fire2"][i])
    print(f"[sample·lightning] {len(coins)} 个『能放闪电』的局面（候选 {len(cand)}，来自 "
          f"{len(by_stem)} 局）；金币中位 {int(np.median(coins))}", flush=True)
    return {"board": np.stack(boards), "stats": np.stack(stats), "cost": np.stack(cost),
            "coins": np.asarray(coins), "cd": np.asarray(cd), "fire1": np.stack(f1),
            "fire2": np.stack(f2), "group": np.zeros(len(coins), dtype=np.int64)}


def pick_positions(data_dir: Path, fire_dir: Path, n_per_group: int, seed: int) -> dict:
    """分层抽局面：cd==0 组 / cd>0 组各 n_per_group 个（要求场上≥1 己方塔）。

    先只用 sidecar（16 MB）建候选池，再只为被选中的行读 board（原 npz）——
    不把 3.3 GB 的 board 全读进来。
    """
    cand0, cand1 = [], []
    meta = {}
    for f in sorted(data_dir.glob("*.npz")):
        if f.name.startswith("_"):
            continue
        fp = fire_dir / f.name
        if not fp.exists():
            continue
        z = np.load(fp)
        ok = np.nonzero(z["n_tower"] >= 1)[0]
        if ok.size == 0:
            continue
        meta[f.stem] = dict(coins=z["coins"], cd=z["cd_light"], cost=z["cost"],
                            fire1=z["fire1"], fire2=z["fire2"])
        cd = z["cd_light"]
        cand0.extend((f.stem, int(i)) for i in ok[cd[ok] == 0])
        cand1.extend((f.stem, int(i)) for i in ok[cd[ok] > 0])
    rng = np.random.default_rng(seed)
    sel0 = [cand0[i] for i in rng.choice(len(cand0), size=min(n_per_group, len(cand0)), replace=False)]
    sel1 = [cand1[i] for i in rng.choice(len(cand1), size=min(n_per_group, len(cand1)), replace=False)]
    by_stem: dict[str, list[int]] = {}
    for stem, i in sel0 + sel1:
        by_stem.setdefault(stem, []).append(i)

    boards, stats, cost, coins, cd, f1, f2, group = [], [], [], [], [], [], [], []
    for stem, rows in by_stem.items():
        z = np.load(data_dir / f"{stem}.npz")
        b, s = z["board"], z["stats"].astype(np.float32)
        m = meta[stem]
        for i in rows:
            boards.append(np.asarray(b[i], dtype=np.float32))
            stats.append(s[i])
            cost.append(m["cost"][i])
            coins.append(int(m["coins"][i]))
            cd.append(int(m["cd"][i]))
            f1.append(m["fire1"][i])
            f2.append(m["fire2"][i])
            group.append(0 if m["cd"][i] == 0 else 1)
    print(f"[sample] {len(sel0) + len(sel1)} 个真实局面（cd==0 组 {len(sel0)}、cd>0 组 {len(sel1)}；"
          f"来自 {len(by_stem)} 局）；金币中位 {int(np.median(coins))}、"
          f"cd 中位 {int(np.median(cd))}", flush=True)
    return {"board": np.stack(boards), "stats": np.stack(stats), "cost": np.stack(cost),
            "coins": np.asarray(coins), "cd": np.asarray(cd), "fire1": np.stack(f1),
            "fire2": np.stack(f2), "group": np.asarray(group)}


# --------------------------------------------------------------------------- #
# 前向 / sweep
# --------------------------------------------------------------------------- #
def build_stats(pos: dict, mode: int, coins_vec: np.ndarray, fire_mode: str,
                cd_layer: float | None = None) -> np.ndarray:
    """按口径拼一份 stats（42 或 66）。

    fire_mode: "raw"（fireable 冻结在记录值）| "consistent"（按新金币重算）
    cd_layer: None = 不动 stats[26] / fireable[17]；否则**钉住**该层（cd/35）并同步重算 fireable[17]。
    """
    n = pos["stats"].shape[0]
    s42 = pos["stats"].copy()
    orig_coins = pos["coins"].astype(np.float64)
    orig_safe = pos["stats"][:, SAFE_IDX].astype(np.float64)
    threshold = orig_coins - orig_safe               # safe_coin = max(coins - threshold, 0)
    enemy_coins = np.maximum(pos["stats"][:, ENEMY_COIN_IDX].astype(np.float64) * 300.0, 1.0)

    s42[:, COIN_IDX] = (coins_vec / 300.0).astype(np.float32)
    if fire_mode == "consistent":
        s42[:, SAFE_IDX] = np.maximum(coins_vec - threshold, 0.0).astype(np.float32)
        s42[:, RATIO_IDX] = (coins_vec / enemy_coins).astype(np.float32)
    if cd_layer is not None:
        s42[:, CD_IDX] = np.float32(cd_layer)

    if mode <= 0:
        return s42

    if fire_mode == "raw":
        fire = (pos["fire1"] if mode == 1 else pos["fire2"]).copy()
        if cd_layer is not None and cd_layer > 1e-9:
            fire[:, LIGHTNING_CLASS] = 0.0
    else:
        cost = pos["cost"].copy()
        if cd_layer is not None:
            # 钉住闪电冷却：cd>0 ⇒ 结构不可用；cd==0 ⇒ 恒可用（费用恒 90）
            cost[:, LIGHTNING_CLASS] = -1.0 if cd_layer > 1e-9 else float(LIGHTNING_COST)
        fire = fire_block(cost, coins_vec, mode)
    return np.concatenate([s42, fire], axis=1)


def sweep(model, pos: dict, xs_coins: np.ndarray, mode: int, fire_mode: str,
          cd_layer: float | None, dev, want_grad: bool = True):
    """返回 `(V, dV/dcoins, dV/dcoins_chained)`，形状都是 (n_positions, n_xs)。

    · `dV/dcoins`：只走 `stats[22]`（coins/300）这一个槽的斜率（raw 口径的梯度）
    · `dV/dcoins_chained`：**链式**算的"金币真导数" —— 与 `coin_sens_test._local_grad`
      同口径（`stats[22]/300 + stats[3]·1[safe_coin>0] + stats[2]/敌币`），
      consistent 口径下的总导数就是这三项之和。

    用 **autograd** 而不是相邻格点差分：金币斜率量级只有 1e-5～1e-4，float32 输出的
    绝对分辨率 ~1e-7，2 币步长的差分会被舍入噪声吃掉。board 只搬一次 GPU。
    """
    board_t = torch.from_numpy(pos["board"]).to(dev)
    n = pos["board"].shape[0]
    v_out = np.zeros((n, len(xs_coins)), dtype=np.float64)
    g_out = np.zeros((n, len(xs_coins)), dtype=np.float64)
    gc_out = np.zeros((n, len(xs_coins)), dtype=np.float64)
    enemy_coins = np.maximum(pos["stats"][:, ENEMY_COIN_IDX].astype(np.float64) * 300.0, 1.0)
    for k, c in enumerate(xs_coins):
        st_np = build_stats(pos, mode, np.full(n, float(c)), fire_mode, cd_layer=cd_layer)
        st = torch.from_numpy(st_np).to(dev)
        if not want_grad:
            with torch.no_grad():
                v_out[:, k] = model(board_t, st)["value"].reshape(-1).cpu().numpy()
            continue
        st.requires_grad_(True)
        out = model(board_t, st)["value"].reshape(-1)
        gr = torch.autograd.grad(out.sum(), st)[0].detach().cpu().numpy()
        v_out[:, k] = out.detach().cpu().numpy()
        g_out[:, k] = gr[:, COIN_IDX] / 300.0
        # 链式：金币同时进 stats[22] / stats[3](safe_coin) / stats[2](coin_ratio)
        safe = st_np[:, SAFE_IDX].astype(np.float64)
        gc_out[:, k] = (gr[:, COIN_IDX] / 300.0
                        + gr[:, SAFE_IDX] * (safe > 0)
                        + gr[:, RATIO_IDX] / enemy_coins)
    return v_out, g_out, gc_out


# --------------------------------------------------------------------------- #
# 读数
# --------------------------------------------------------------------------- #
def metrics90(v: np.ndarray, g: np.ndarray, xs: np.ndarray) -> dict:
    """90 币处的"台阶"与局部斜率比。v/g: (n, m)。"""
    i90 = int(np.argmin(np.abs(xs - 90)))
    d = np.diff(v, axis=1)                   # d[:,k] = V(xs[k]) - V(xs[k-1])
    left, right = d[:, i90 - 1], d[:, i90]   # (88→90) 与 (90→92)
    jump = left - right                      # >0 = 左斜率更大（凸折/台阶）
    block = np.ones(d.shape[1], dtype=bool)
    block[max(i90 - 2, 0):i90 + 2] = False
    typical = np.median(np.abs(d[:, block]), axis=1) if block.any() else np.abs(d).mean(axis=1)
    step_ratio = np.abs(jump) / np.maximum(typical, 1e-15)
    gl = np.abs(g[:, max(i90 - 1, 0)])
    gr = np.abs(g[:, min(i90 + 1, len(xs) - 1)])
    g_ratio = gl / np.maximum(gr, 1e-15)
    return {"n": int(v.shape[0]),
            "jump_med": float(np.median(jump)), "jump_mean": float(jump.mean()),
            "jump_hp_med": float(np.median(jump) * HP_SCALE),
            "jump_hp_mean": float(jump.mean() * HP_SCALE),
            "frac_jump_pos": float((jump > 0).mean()),
            "step_ratio_med": float(np.median(step_ratio)),
            "step_ratio_p75": float(np.quantile(step_ratio, 0.75)),
            "step_ratio_p90": float(np.quantile(step_ratio, 0.90)),
            "frac_step_gt15": float((step_ratio > 1.5).mean()),
            "slope_ratio_med": float(np.median(g_ratio)),
            "typical_2coin_med": float(np.median(typical))}


def slope_at_own_coins(g: np.ndarray, xs: np.ndarray, own: np.ndarray) -> np.ndarray:
    j = np.argmin(np.abs(xs[None, :] - np.asarray(own, float)[:, None]), axis=1)
    return g[np.arange(g.shape[0]), j]


def report(name: str, v: np.ndarray, g: np.ndarray, gc: np.ndarray, xs: np.ndarray,
           group: np.ndarray, own: np.ndarray) -> dict:
    m = metrics90(v, g, xs)
    loc = slope_at_own_coins(g, xs, own)
    locc = slope_at_own_coins(gc, xs, own)
    g0, g1 = group == 0, group == 1
    loc0 = float(np.median(loc[g0])) if g0.any() else float("nan")
    loc1 = float(np.median(loc[g1])) if g1.any() else float("nan")
    cond = loc0 / loc1 if abs(loc1) > 1e-15 else float("nan")
    lc0 = float(np.median(locc[g0])) if g0.any() else float("nan")
    lc1 = float(np.median(locc[g1])) if g1.any() else float("nan")
    condc = lc0 / lc1 if abs(lc1) > 1e-15 else float("nan")
    m0 = metrics90(v[g0], g[g0], xs) if g0.any() else None
    m1 = metrics90(v[g1], g[g1], xs) if g1.any() else None
    print(f"  [{name}] {v.shape[0]} 局面 × {len(xs)} 个金币点")
    print(f"     均值曲线 V 跨度 {(v.mean(0).max() - v.mean(0).min()) * HP_SCALE:+.3f} HP；"
          f"相邻两格典型变化 {m['typical_2coin_med'] * HP_SCALE:+.4f} HP")
    print(f"     **90 台阶** jump@90 中位 {m['jump_hp_med']:+.4f} HP"
          f"（为正 {m['frac_jump_pos'] * 100:.0f}% 的局面）；"
          f"step_ratio 中位 **{m['step_ratio_med']:.2f}×** p75 {m['step_ratio_p75']:.2f} "
          f"p90 {m['step_ratio_p90']:.2f}；>1.5× 的局面 {m['frac_step_gt15'] * 100:.0f}%")
    if m0 and m1:
        print(f"       └ 分组：cd==0 step_ratio {m0['step_ratio_med']:.2f}×"
              f"（jump {m0['jump_hp_med']:+.4f} HP） vs cd>0 {m1['step_ratio_med']:.2f}×"
              f"（jump {m1['jump_hp_med']:+.4f} HP）")
    print(f"     **cd 条件比** 各自真实金币处 ∂V/∂coins —— 纯 coins 槽 "
          f"{loc0:+.3e} / {loc1:+.3e} = {cond:.2f}×；"
          f"链式(三槽) {lc0:+.3e} / {lc1:+.3e} = **{condc:.2f}×**")
    return {"overall": m, "cd0": m0, "cdpos": m1,
            "slope_local_cd0_med": loc0, "slope_local_cdpos_med": loc1,
            "cd_cond_ratio": cond,
            "slope_chain_cd0_med": lc0, "slope_chain_cdpos_med": lc1,
            "cd_cond_ratio_chain": condc, "mean_curve": v.mean(axis=0).tolist()}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", type=int, default=-1,
                    help="fireable 模式 0/1/2；-1 = 读 ckpt['fireable_mode']（老 ckpt 无此字段 ⇒ 0）")
    ap.add_argument("--data", default="training_history/collect_v2_s1")
    ap.add_argument("--fire-dir", default="training_history/fireable_v1")
    ap.add_argument("--n-per-group", type=int, default=100)
    ap.add_argument("--n-lightning", type=int, default=300,
                    help="『能放闪电』局面的专项抽样量（ΔV(fireable[17]) 用）")
    ap.add_argument("--step", type=float, default=2.0, help="金币网格步长（2 ⇒ 88/90/92 都是格点）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    ckpt = torch.load(REPO / args.ckpt, map_location="cpu", weights_only=False)
    mode = args.mode if args.mode >= 0 else int(ckpt.get("fireable_mode", 0) or 0)
    kw = model_kwargs_from_ckpt(ckpt)
    kw.pop("stats_dim", None)
    kw["stats_dim"] = 42 + (24 if mode > 0 else 0)
    model = AntWarNetwork(**kw)
    sd = ckpt.get("value_state") or ckpt.get("model_state")
    if sd is None:
        raise SystemExit(f"{args.ckpt}: 既没有 value_state 也没有 model_state")
    model.load_state_dict(sd, strict=False)
    model.to(dev).eval()
    tag = args.tag or Path(args.ckpt).stem
    print(f"\n{'=' * 88}\n== {tag}   ckpt={args.ckpt}   fireable mode={mode}   "
          f"stats_dim={model.STATS_DIM}   dev={dev}\n{'=' * 88}", flush=True)

    pos = pick_positions(REPO / args.data, REPO / args.fire_dir, args.n_per_group, args.seed)
    xs = np.arange(0.0, 300.0 + 1e-9, args.step)
    print(f"[grid] {len(xs)} 个金币点：{xs[0]:.0f}..{xs[-1]:.0f} 步 {args.step:.0f}", flush=True)

    res = {"tag": tag, "ckpt": args.ckpt, "fireable_mode": mode,
           "stats_dim": model.STATS_DIM, "grid": xs.tolist(),
           "n_positions": int(pos["board"].shape[0]),
           "n_cd0": int((pos["group"] == 0).sum()),
           "n_cdpos": int((pos["group"] == 1).sum())}

    # ── 1) 两种口径的全域 sweep ───────────────────────────────────────────
    for fm in ("raw", "consistent"):
        v, g, gc = sweep(model, pos, xs, mode, fm, None, dev)
        res[fm] = report(f"{fm} sweep", v, g, gc, xs, pos["group"], pos["coins"])

    # ── 2) 钉住 cd 的阶梯剖面（同一批局面、只改 cd + fireable[17]）────────
    print(f"\n  [cd 剖面] 把 stats[{CD_IDX}] 钉成 (0, 0.3, 0.6, 1.0)"
          f"（= 冷却 0 / 10.5 / 21 / 35 轮）并同步重算 fireable[17]")
    prof = {}
    for cd in (0.0, 0.3, 0.6, 1.0):
        v, g, gc = sweep(model, pos, xs, mode, "consistent", cd, dev)
        m = metrics90(v, g, xs)
        s_all = float(np.median(gc.mean(axis=1)))
        prof[f"{cd:.1f}"] = {"slope_all_med": s_all, "step_ratio_med": m["step_ratio_med"],
                             "jump_hp_med": m["jump_hp_med"],
                             "mean_curve": v.mean(axis=0).tolist()}
        print(f"    cd={cd:4.1f}: 整段斜率中位 {s_all:+.3e}/币"
              f"（每 100 币 {s_all * 100 * HP_SCALE:+.4f} HP）"
              f"｜90 台阶 step_ratio {m['step_ratio_med']:.2f}×"
              f"（jump {m['jump_hp_med']:+.4f} HP）")
    s0 = prof["0.0"]["slope_all_med"]
    late = float(np.mean([prof[k]["slope_all_med"] for k in ("0.6", "1.0")]))
    rr = (s0 / late) if abs(late) > 1e-15 else float("nan")
    print(f"    ⇒ **钉住 cd 的条件比** cd=0 {s0:+.3e} / cd≥0.6 均值 {late:+.3e} = {rr:.2f}×"
          f"（方向：cd=0 {'更值钱 ✓' if s0 > late else '不更值钱 ✗'}）")
    st0 = prof["0.0"]["step_ratio_med"]
    stl = float(np.mean([prof[k]["step_ratio_med"] for k in ("0.6", "1.0")]))
    print(f"    ⇒ **钉住 cd 的台阶比** step_ratio(cd=0) {st0:.2f}× / step_ratio(cd≥0.6) "
          f"{stl:.2f}× = {st0 / max(stl, 1e-9):.2f}×")
    res["cd_profile"] = prof
    res["cd_pinned_ratio"] = float(rr)
    res["cd_pinned_step_ratio"] = float(st0 / max(stl, 1e-9))

    # ── 3) ΔV(能不能放闪电)：只翻 fireable[17] ────────────────────────────
    if mode > 0:
        print(f"\n  [fireable[17] 翻位] 金币与其余输入逐位不动，只把 fireable[17] 从自然值 → 0")
        lp = pick_lightning_positions(REPO / args.data, REPO / args.fire_dir,
                                     args.n_lightning, args.seed + 1)
        if lp is not None:
            board_t = torch.from_numpy(lp["board"]).to(dev)
            st = build_stats(lp, mode, lp["coins"].astype(np.float64), "consistent")
            v_on = forward_plain(model, board_t, st, dev)
            st_off = st.copy()
            st_off[:, 42 + LIGHTNING_CLASS] = 0.0
            v_off = forward_plain(model, board_t, st_off, dev)
            d = v_on - v_off
            extra = {}
            if mode == 2:      # 模式 1 的输入只有 0/1，喂 2.0 是分布外，不报
                st_two = st.copy()
                st_two[:, 42 + LIGHTNING_CLASS] = 2.0
                d2 = forward_plain(model, board_t, st_two, dev) - v_off
                extra["median_hp_2_minus_0"] = float(np.median(d2) * HP_SCALE)
            print(f"     n={len(lp['coins'])}；ΔV(fireable[17]=自然值 − 0) 中位 "
                  f"{np.median(d) * HP_SCALE:+.4f} HP（均值 {d.mean() * HP_SCALE:+.4f}，"
                  f"为正 {int((d > 0).sum())}/{len(d)}）"
                  + (f"；ΔV(=2 − 0) 中位 {extra['median_hp_2_minus_0']:+.4f} HP" if extra else ""))
            res["dv_lightning_option"] = {
                "n": int(len(lp["coins"])),
                "median_hp": float(np.median(d) * HP_SCALE),
                "mean_hp": float(d.mean() * HP_SCALE),
                "frac_pos": float((d > 0).mean()), **extra}

    out_path = Path(args.out_json) if args.out_json else (
        REPO / "match_results" / "fireable_retrain_20261107" / f"probe_{tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  [saved] {out_path}")
    return 0


def forward_plain(model, board_t, stats_np: np.ndarray, dev) -> np.ndarray:
    with torch.no_grad():
        xs = torch.from_numpy(np.ascontiguousarray(stats_np, dtype=np.float32)).to(dev)
        return model(board_t, xs)["value"].reshape(-1).cpu().numpy().astype(np.float64)


if __name__ == "__main__":
    raise SystemExit(main())
