"""M11 · **折扣回报 γ<1 是否偏离胜负**（只读诊断：不训练、不改任何现有代码）。

## 问题

PPO v3 的奖励是逐回合 `Δ(hp_us − hp_opp)`（`ppo_v3_collect.py:227-238` 的 `settle()`），
逐座位的**望远镜恒等式**保证 `Σ_t r_env(t) = diff_final`：

* `γ = 1` ⇒ `G_t = 终局血量差` ⇒ **与胜负完全一致**（`G>0 ⇔ 赢`）；
* `γ = 0.98`（现役，`γ = e^{-1/50}`）⇒ 只有未来 ~50 个决策被加权 ⇒ 长局（~450-880 决策/局）
  里**早期状态的 G 可能与终局脱钩**。

本探针就是量这个脱钩有多严重：自对弈采逐决策 `r_env`，从 4 个起点算 `G_γ`，
看它还能不能预测胜负。

## 口径（与训练严格同源）

| 项 | 口径 |
|---|---|
| 采集 | **自对弈**，两个座位同一策略 ⇒ 与训练分布同源（`collect_game_policy`，不重写引擎循环） |
| 策略 | `training_history/ppo_v3_m5_long/iter0200.pt`（对 rv4 84.4% 那个） |
| 位置层 | `--pos-source catalog`（= m5_long 训练口径；`AZAI_PPO_V3_POS_SOURCE=catalog`） |
| 奖励 | 行里的 `r_env`（= buffer 的 `reward` 列，不含 aux）。**不自己算奖励** |
| 局数 | 12 局，seed 7000000..7000011 |
| 起点 | t0 = 该座位轨迹自身长度的 0% / 25% / 50% / 75%（`t0 = round(f·(n-1))`） |

## 指标（每个 γ × 每个起点一套）

1. Pearson r、Spearman ρ、`R² = 1 − Var(G_1−G_γ)/Var(G_1)`（相对 `G_1` 的一致性）；
2. **符号一致率** `mean(sign(G_γ) == sign(G_1))` —— "折扣回报的正负是否还等于胜负"；
3. **AUC**（`G_γ` 预测 `outcome = hp_us > hp_opp`）；`γ=1` 应为 1.0（基准闸门，脚本会断言）；
4. AUC 的 bootstrap 95%CI：**按轨迹（cluster）重采 24 条**为主，另给 96 点的朴素版。

## 用法

```bash
# 1) 采集 + 分析（<=4 workers）
python code/test_match/probe_gamma_alignment.py --stage all --workers 4
# 2) 只重算分析（读已存的 npz，秒级）
python code/test_match/probe_gamma_alignment.py --stage analyze
```
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code",
           _REPO_ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_DIR = _REPO_ROOT / "training_history" / "ppo_v3_m11_gamma"
CKPT = _REPO_ROOT / "training_history" / "ppo_v3_m5_long" / "iter0200.pt"
SEED0, N_GAMES = 7000000, 12
FRACS = (0.0, 0.25, 0.5, 0.75)
#: 主表用的 γ（任务指定）
GAMMAS_MAIN = (1.0, 0.98, 0.995, 0.999)
#: 找"最小够用 γ"的扫描网格（任务给的 5 个 + 两侧补测）
GAMMAS_SWEEP = (0.95, 0.98, 0.985, 0.99, 0.9925, 0.995, 0.997, 0.998,
                0.999, 0.9995, 0.9999, 1.0)
MAX_ROUNDS = 640          # 实测 ~432 回合/局；留余量，别让 max_rounds 截断污染 G_1
BOOT_N = 2000
BOOT_SEED = 20261118


# ─── 1. 采集：自对弈 12 局，抽成紧凑轨迹 ──────────────────────────────────
def collect(workers: int = 4, *, seeds: list[int] | None = None,
            ckpt: str | Path = CKPT, raw_dir: str | Path | None = None,
            verbose: bool = True) -> dict[str, np.ndarray]:
    """`collect_game_policy`（经 `ResidentPool`）跑自对弈 ⇒ 紧凑轨迹 npz。

    返回的 dict 里每条轨迹（game_id × seat）一段：`r_env`、`round` 序列 + 终局读数和胜负。
    **board/stats 用完即丢**（12 局约 400 MB，只有 r_env 要留）。
    """
    import torch

    from my_ai.az_intent.ppo_v3_collect import ResidentPool, load_payload
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    seeds = [int(s) for s in (seeds or [SEED0 + i for i in range(N_GAMES)])]
    raw_dir = Path(raw_dir or (_REPO_ROOT / "_tmp" / "m11_gamma_rows"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    for f in raw_dir.glob("rows_chunk*.pt"):        # 清旧 chunk（防止上一次的残留混进来）
        f.unlink()

    torch.set_num_threads(1)
    pol, meta = load_ckpt(ckpt)
    print(f"[M11] 策略 {ckpt}：arch={meta.get('arch')} head_mlp={meta.get('head_mlp')} "
          f"n_params={meta.get('n_params')} train_scope={meta.get('train_scope')}", flush=True)
    spec, state = load_payload(pol)
    t0 = time.perf_counter()
    pool = ResidentPool(spec, state, workers=int(workers), aux_lam=0.0,   # aux 不需要 ⇒ 省 Q 前向
                        device="cpu", out_dir=str(raw_dir), verbose=verbose)
    try:
        rows, stats, timing = pool.collect(state, seeds, max_rounds=MAX_ROUNDS)
    finally:
        pool.close()
    print(f"[M11] 采集 {len(seeds)} 局 / {len(rows)} 决策 / {time.perf_counter() - t0:.1f}s"
          f"（workers={timing['workers']}，pool {timing['pool_s']:.1f}s）", flush=True)

    # ── 抽紧凑轨迹：只留 r_env/round/seat/game_id + 终局 ─────────────────────
    by_key: dict[tuple[int, int], list[dict]] = {}
    for r in rows:
        by_key.setdefault((int(r["game_id"]), int(r["seat"])), []).append(r)
    stats_by_gid = {int(s["game_id"]): s for s in stats}

    packs: dict[str, list[Any]] = {k: [] for k in (
        "game_id", "seed", "seat", "r_env", "round", "diff_final", "hp_us", "hp_opp",
        "won", "truncated", "n_dec")}
    for gid in sorted(stats_by_gid):
        st = stats_by_gid[gid]
        hp = st["hp_final"]
        for seat in (0, 1):
            seq = by_key.get((gid, seat), [])
            if not seq:
                raise RuntimeError(f"game {gid} seat {seat} 没有决策行")
            r = np.asarray([float(x["r_env"]) for x in seq], dtype=np.float64)
            rd = np.asarray([int(x["round"]) for x in seq], dtype=np.int32)
            d_fin = int(hp[seat]) - int(hp[1 - seat])
            # 望远镜恒等式自检：Σ r_env 必须等于终局血量差（初始 diff = 0）
            if abs(float(r.sum()) - d_fin) > 1e-9:
                raise AssertionError(
                    f"望远镜恒等式破裂 game {gid} seat {seat}：Σr_env={r.sum()} ≠ "
                    f"diff_final={d_fin}（truncated={st['truncated']}）")
            packs["game_id"].append(gid)
            packs["seed"].append(int(st["seed"]))
            packs["seat"].append(seat)
            packs["r_env"].append(r)
            packs["round"].append(rd)
            packs["diff_final"].append(d_fin)
            packs["hp_us"].append(int(hp[seat]))
            packs["hp_opp"].append(int(hp[1 - seat]))
            packs["won"].append(bool(int(hp[seat]) > int(hp[1 - seat])))
            packs["truncated"].append(bool(st["truncated"]))
            packs["n_dec"].append(int(len(seq)))

    n_trunc = int(sum(packs["truncated"]))
    print(f"[M11] 轨迹 {len(packs['game_id'])} 条；决策/轨迹 "
          f"{min(packs['n_dec'])}-{max(packs['n_dec'])}（中位 {int(np.median(packs['n_dec']))}）；"
          f"回合数 {min(int(x.max()) for x in packs['round'])}-"
          f"{max(int(x.max()) for x in packs['round'])}；截断 {n_trunc} 条", flush=True)
    if n_trunc:
        print(f"[M11] ⚠️ 有 {n_trunc} 条被 max_rounds={MAX_ROUNDS} 截断 ⇒ G_1 ≠ 终局血量差，"
              f"分析里要标注", flush=True)

    # ── 落盘（object 数组存不等长序列）──────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, np.ndarray] = {}
    for k, v in packs.items():
        if k in ("r_env", "round"):                  # 长度不一 ⇒ 必须走 object 数组
            arr = np.empty(len(v), dtype=object)
            arr[:] = v
            out[k] = arr
        else:
            out[k] = np.asarray(v)
    np.savez_compressed(str(OUT_DIR / "trajectories.npz"), **out)
    meta_d = {"ckpt": str(ckpt), "seeds": seeds, "workers": int(workers),
              "pos_source": _pos_source_str(), "max_rounds": MAX_ROUNDS,
              "n_trajectories": int(len(packs["game_id"])), "n_truncated": n_trunc,
              "decisions_per_traj": packs["n_dec"],
              "hp_final": {int(s["game_id"]): s["hp_final"] for s in stats},
              "winner": {int(s["game_id"]): s["winner"] for s in stats},
              "per_game": [{k: s[k] for k in ("game_id", "seed", "decisions", "rounds",
                                              "terminal", "truncated", "hp_final", "winner",
                                              "hold_pct", "engine")} for s in stats],
              "timing": timing, "wall_s": time.perf_counter() - t0}
    (OUT_DIR / "collect_meta.json").write_text(
        json.dumps(meta_d, ensure_ascii=False, indent=1), encoding="utf-8")
    for f in raw_dir.glob("rows_chunk*.pt"):        # 400 MB 的 board/stats 用完删掉
        f.unlink()
    print(f"[M11] 轨迹 → {OUT_DIR / 'trajectories.npz'}", flush=True)
    return out


def _pos_source_str() -> str:
    try:
        from my_ai.az_intent.ppo_v3_pos import pos_source

        return pos_source()
    except Exception:                                # noqa: BLE001
        return "unknown"


# ─── 2. 分析：G_γ 与 G_1 / 胜负 的一致性 ─────────────────────────────────
def load_trajectories() -> dict[str, np.ndarray]:
    z = np.load(str(OUT_DIR / "trajectories.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}


def discounted_returns(r: np.ndarray, gamma: float, t0: int) -> float:
    """`G_γ(t0) = Σ_{t≥t0} γ^{t-t0} r_t`。"""
    seg = r[int(t0):]
    if seg.size == 0:
        return 0.0
    if gamma == 1.0:
        return float(seg.sum())
    w = gamma ** np.arange(seg.size, dtype=np.float64)
    return float((w * seg).sum())


def start_index(n: int, frac: float) -> int:
    """起点 = 轨迹自身长度的 `frac` 处（四舍五入，夹到 [0, n-1]）。"""
    return int(min(n - 1, max(0, round(float(frac) * (n - 1)))))


def sgn(x: np.ndarray | float) -> np.ndarray:
    """三值符号（`0` 保留为 0：平局/恰好抵消的样本单独计数，不硬塞成正或负）。"""
    return np.sign(np.asarray(x, dtype=np.float64))


def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC = P(score_正 > score_负) + 0.5·P(平)，用平均秩算（含 ties 处理）。"""
    from scipy.stats import rankdata

    y = np.asarray(y, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rk = rankdata(np.asarray(s, dtype=np.float64))
    return float((rk[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import pearsonr

    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pearsonr(a, b)[0])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def r2_against_g1(g1: np.ndarray, g: np.ndarray) -> float:
    """`R² = 1 − Var(G_1 − G_γ)/Var(G_1)`（`G_γ = G_1` 时正好 1；误差方差≥总方差时为负）。"""
    v = float(np.var(g1))
    if v == 0:
        return float("nan")
    return float(1.0 - float(np.var(g1 - g)) / v)


def _median_abs_ratio(g1: np.ndarray, g: np.ndarray, floor: float = 1.0) -> float:
    """`median(|G_γ| / |G_1|)`，只在 `|G_1| > floor`（1 HP）的点上算（比值型指标的稳健版）。"""
    m = np.abs(g1) > float(floor)
    if not m.any():
        return float("nan")
    return float(np.median(np.abs(g[m]) / np.abs(g1[m])))


def build_points(trajs: dict[str, np.ndarray], gammas, fracs=FRACS) -> list[dict[str, Any]]:
    """把轨迹 × 起点展开成样本点：`G_1`、各 `G_γ`、`outcome`、`traj_id`、`n`。

    ⚠️ **`G_1(t0)` 在 `t0>0` 时不等于终局血量差**：奖励是 Δdiff ⇒ 窗口回报是**水平差**
    `G_1(t0) = diff_final − diff(t0)`。只有 `t0=0` 时（初始 diff ≡ 0）才有
    `G_1 = diff_final`，此时 `sign(G_1) ≡ 胜负`。所以 `t0>0` 的 `AUC(G_1)` 会略低于 1，
    这是口径本身的性质、不是 bug ⇒ 表里每个起点都单列 `AUC(G_1)` 当基准。
    """
    traj_id = trajs["game_id"].astype(np.int64) * 2 + trajs["seat"].astype(np.int64)
    rows: list[dict[str, Any]] = []
    for i in range(len(traj_id)):
        r = np.asarray(trajs["r_env"][i], dtype=np.float64)
        n = int(r.size)
        for frac in fracs:
            t0 = start_index(n, frac)
            row = {"traj": int(traj_id[i]), "game_id": int(trajs["game_id"][i]),
                   "seat": int(trajs["seat"][i]), "frac": float(frac), "t0": int(t0),
                   "n": n, "t_left": int(n - t0),
                   "diff_at_t0": float(r[:t0].sum()),
                   "G1": discounted_returns(r, 1.0, t0),
                   "won": bool(trajs["won"][i]), "diff_final": int(trajs["diff_final"][i]),
                   "truncated": bool(trajs["truncated"][i])}
            for g in gammas:
                row[f"G_{g:g}"] = discounted_returns(r, float(g), t0)
            rows.append(row)
    return rows


def _boot_ci_auc(y: np.ndarray, s: np.ndarray, traj: np.ndarray, *, n_boot: int,
                 cluster: bool, seed: int = BOOT_SEED) -> tuple[float, float]:
    rng = np.random.default_rng(int(seed))
    uniq = np.unique(traj)
    idx_of = {t: np.flatnonzero(traj == t) for t in uniq}
    vals = []
    for _ in range(int(n_boot)):
        if cluster:
            pick = rng.choice(uniq, size=uniq.size, replace=True)
            idx = np.concatenate([idx_of[t] for t in pick])
        else:
            idx = rng.integers(0, y.size, size=y.size)
        a = auc_score(y[idx], s[idx])
        if np.isfinite(a):
            vals.append(a)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def analyze(trajs: dict[str, np.ndarray], *, gammas, fracs=FRACS,
            boot_n: int = BOOT_N) -> dict[str, Any]:
    pts = build_points(trajs, gammas, fracs)
    res: dict[str, Any] = {"gammas": [float(g) for g in gammas],
                           "fracs": [float(f) for f in fracs],
                           "n_points": len(pts), "per_start": {}}
    for frac in fracs:
        sub = [p for p in pts if p["frac"] == frac]
        g1 = np.asarray([p["G1"] for p in sub], dtype=np.float64)
        y = np.asarray([p["won"] for p in sub], dtype=bool)
        ysign = np.where(y, 1.0, -1.0)
        traj = np.asarray([p["traj"] for p in sub], dtype=np.int64)
        block: dict[str, Any] = {
            "n_points": len(sub), "n_won": int(y.sum()), "n_lost": int((~y).sum()),
            "n_g1_zero": int((g1 == 0).sum()),
            "n_g1_pos": int((g1 > 0).sum()), "n_g1_neg": int((g1 < 0).sum()),
            "auc_G1": auc_score(y, g1),
            # `t0=0` 时这必然是 1.0（G_1 = diff_final）；`t0>0` 时 <1（见 build_points 的注释）
            "sign_agree_G1_outcome": float(np.mean(sgn(g1) == ysign)),
            "t_left_median": float(np.median([p["t_left"] for p in sub])),
            "by_gamma": {},
        }
        for g in gammas:
            gs = np.asarray([p[f"G_{g:g}"] for p in sub], dtype=np.float64)
            agree = sgn(gs) == sgn(g1)                       # 任务口径：与 G_1 同号
            agree_y = sgn(gs) == ysign                       # 与"真胜负"同号
            lo, hi = _boot_ci_auc(y, gs, traj, n_boot=boot_n, cluster=True)
            lo_n, hi_n = _boot_ci_auc(y, gs, traj, n_boot=boot_n, cluster=False)
            block["by_gamma"][f"{g:g}"] = {
                "pearson": _pearson(g1, gs), "spearman": _spearman(g1, gs),
                "r2": r2_against_g1(g1, gs),
                "sign_agree": float(agree.mean()),
                "n_sign_flip": int((~agree).sum()),
                "sign_agree_outcome": float(agree_y.mean()),
                "n_g_zero": int((gs == 0).sum()),
                "auc": auc_score(y, gs),
                "auc_ci_lo": lo, "auc_ci_hi": hi,
                "auc_ci_lo_naive": lo_n, "auc_ci_hi_naive": hi_n,
                # 尺度比用**中位数**（t0 靠后时个别 |G_1| ≈ 0 会把 mean 拉到天文数字：
                # 第一版跑出过 8.8e7，这就是"逐点比值"不该用 mean 的教训）
                "median_abs_ratio": _median_abs_ratio(g1, gs),
                "n_ratio_used": int((np.abs(g1) > 1.0).sum()),
                "std_ratio": (float(np.std(gs) / np.std(g1)) if np.std(g1) > 0 else float("nan")),
                "G_std": float(np.std(gs)),
                "eff_horizon": (float("inf") if g == 1.0 else float(1.0 / (1.0 - g))),
                "pass_both": bool(agree.mean() >= 0.95 and auc_score(y, gs) >= 0.95),
            }
        res["per_start"][f"{frac:g}"] = block
    return res


def minimal_gamma(res: dict[str, Any], *, agree_min: float = 0.95,
                  auc_min: float = 0.95) -> dict[str, Any]:
    """最小 γ（符号一致率 ≥ `agree_min` 且 AUC ≥ `auc_min`）。

    **必须分"起点集合"看**：`t0>0` 时 `G_1(t0) = diff_final − diff(t0)` 只是**窗口回报**，
    它本身就不是"终局血量差"⇒ `AUC(G_1) < 1`（实测 t0=75% 只有 0.892）。
    所以"要求在**所有**起点都 AUC≥0.95"这条连 `γ=1` 都过不了 —— 那是口径的下限，不是 γ 的锅。
    ⇒ 这里同时给三个口径：
    * `all_starts`：4 个起点全达标（严格，`γ=1` 也可能不过）；
    * `starts_0_25_50`：丢掉 75%（剩余决策只剩 ~109，窗口回报信息量本来就少）；
    * `t0_only`：只看 t0=0（**唯一**满足 `G_1 = 终局血量差` 的起点）。
    """
    gammas = res["gammas"]
    subsets = {"all_starts": list(res["fracs"]),
               "starts_0_25_50": [f for f in res["fracs"] if f < 0.75] or list(res["fracs"]),
               "t0_only": [0.0]}
    out: dict[str, Any] = {"per_gamma": {}, "agree_min": agree_min, "auc_min": auc_min,
                           "pick": {}}
    for g in gammas:
        key = f"{g:g}"
        agr = [res["per_start"][f"{f:g}"]["by_gamma"][key]["sign_agree"] for f in res["fracs"]]
        aucs = [res["per_start"][f"{f:g}"]["by_gamma"][key]["auc"] for f in res["fracs"]]
        out["per_gamma"][key] = {
            "sign_agree": {f"{f:g}": float(res["per_start"][f"{f:g}"]["by_gamma"][key]["sign_agree"])
                           for f in res["fracs"]},
            "auc": {f"{f:g}": float(res["per_start"][f"{f:g}"]["by_gamma"][key]["auc"])
                    for f in res["fracs"]},
            "sign_agree_min": float(min(agr)), "sign_agree_mean": float(np.mean(agr)),
            "auc_min": float(min(aucs)), "auc_mean": float(np.mean(aucs)),
            "eff_horizon": (float("inf") if g == 1.0 else float(1.0 / (1.0 - g))),
        }
    for name, fracs in subsets.items():
        pick = None
        for g in gammas:
            d = out["per_gamma"][f"{g:g}"]
            ok = all(d["sign_agree"][f"{f:g}"] >= agree_min and d["auc"][f"{f:g}"] >= auc_min
                     for f in fracs)
            d.setdefault("pass", {})[name] = bool(ok)
            if ok and pick is None:
                pick = float(g)
        out["pick"][name] = pick
    return out


# ─── 3. 打印 / 主流程 ────────────────────────────────────────────────────
def fmt_tables(res: dict[str, Any], gammas_main) -> str:
    L = []
    for frac in res["fracs"]:
        b = res["per_start"][f"{frac:g}"]
        L.append(f"\n### 起点 t0 = {frac * 100:.0f}%  "
                 f"（n={b['n_points']}，赢 {b['n_g1_pos']} / 输 {b['n_g1_neg']} / "
                 f"G_1=0 的 {b['n_g1_zero']}；剩余决策中位 {b['t_left_median']:.0f}；"
                 f"AUC(G_1)={b['auc_G1']:.4f}；sign(G_1)=胜负 {b['sign_agree_G1_outcome']:.4f}）")
        L.append("| γ | 1/(1−γ) | Pearson r | Spearman ρ | R² vs G_1 | 符号一致率(vs G_1) "
                 "| 翻转数 | 符号一致率(vs 胜负) | AUC | AUC 95%CI(轨迹bootstrap) "
                 "| AUC 95%CI(朴素) | median\\|G_γ/G_1\\| | std(G_γ) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for g in gammas_main:
            d = b["by_gamma"][f"{g:g}"]
            eh = "∞" if np.isinf(d["eff_horizon"]) else f"{d['eff_horizon']:.0f}"
            L.append(f"| {g:g} | {eh} | {d['pearson']:+.4f} | {d['spearman']:+.4f} | "
                     f"{d['r2']:+.4f} | {d['sign_agree']:.4f} | {d['n_sign_flip']} | "
                     f"{d['sign_agree_outcome']:.4f} | "
                     f"{d['auc']:.4f} | [{d['auc_ci_lo']:.3f}, {d['auc_ci_hi']:.3f}] | "
                     f"[{d['auc_ci_lo_naive']:.3f}, {d['auc_ci_hi_naive']:.3f}] | "
                     f"{d['median_abs_ratio']:.3f} | {d['G_std']:.3f} |")
    return "\n".join(L)


def fmt_sweep(res: dict[str, Any]) -> str:
    """γ 扫描表：**逐起点**的符号一致率与 AUC（原始数字全给，不在打印时合并）。"""
    mg = res["minimal_gamma"]
    L = [f"### γ 扫描（判据：符号一致率 ≥ {mg['agree_min']} 且 AUC ≥ {mg['auc_min']}）",
         "",
         "| γ | 1/(1−γ) | 符号一致率 @0% | @25% | @50% | @75% "
         "| AUC @0% | @25% | @50% | @75% | 全起点达标 | 起点≤50% 达标 | 只看 t0=0 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fracs = res["fracs"]
    for g in res["gammas"]:
        d = mg["per_gamma"][f"{g:g}"]
        eh = "∞" if np.isinf(d["eff_horizon"]) else f"{d['eff_horizon']:.0f}"
        ag = " | ".join(f"{d['sign_agree'][f'{f:g}']:.4f}" for f in fracs)
        au = " | ".join(f"{d['auc'][f'{f:g}']:.4f}" for f in fracs)
        ok = d["pass"]
        mark = {"all_starts": "✅" if ok["all_starts"] else "❌",
                "starts_0_25_50": "✅" if ok["starts_0_25_50"] else "❌",
                "t0_only": "✅" if ok["t0_only"] else "❌"}
        L.append(f"| {g:g} | {eh} | {ag} | {au} | {mark['all_starts']} | "
                 f"{mark['starts_0_25_50']} | {mark['t0_only']} |")
    L.append("")
    L.append("最小达标 γ（判据 = 符号一致率≥0.95 且 AUC≥0.95）：")
    for name, g in mg["pick"].items():
        eh = ("∞" if g in (None, 1.0) else f"{1.0 / (1.0 - float(g)):.0f}")
        L.append(f"* `{name}`：**γ = {g}**（1/(1−γ) = {eh}）")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M11 · γ<1 折扣回报与胜负的一致性探针（只读）")
    ap.add_argument("--stage", default="all", choices=("collect", "analyze", "all"))
    ap.add_argument("--workers", type=int, default=4, help="≤4（另有长跑在跑，总进程 ≤14）")
    ap.add_argument("--games", type=int, default=N_GAMES)
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--pos-source", default="catalog", choices=("catalog", "s1hp"))
    ap.add_argument("--boot", type=int, default=BOOT_N)
    ap.add_argument("--out-json", default=str(OUT_DIR / "analysis.json"))
    args, _rest = ap.parse_known_args(argv)
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                            # noqa: BLE001
            pass
    import os

    os.environ["AZAI_PPO_V3_POS_SOURCE"] = str(args.pos_source)   # 与训练同口径（catalog）
    os.environ.setdefault("AZAI_PPO_V3_COLLECT_ACC", "0")         # 不记计时列（省内存）
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    if args.stage in ("collect", "all"):
        seeds = [int(args.seed0) + i for i in range(int(args.games))]
        collect(int(args.workers), seeds=seeds, ckpt=args.ckpt)
    trajs = load_trajectories()
    gammas = sorted(set(GAMMAS_SWEEP))
    print(f"\n[M11] 分析：{len(trajs['game_id'])} 条轨迹 × {len(FRACS)} 起点 × "
          f"{len(gammas)} 个 γ", flush=True)
    res = analyze(trajs, gammas=gammas, boot_n=int(args.boot))
    res["minimal_gamma"] = minimal_gamma(res)
    res["gammas_main"] = list(GAMMAS_MAIN)
    seat0_wins = sum(1 for w, s in zip(trajs["won"], trajs["seat"]) if bool(w) and int(s) == 0)
    res["trajectories"] = {
        "n": int(len(trajs["game_id"])),
        "decisions": [int(x) for x in trajs["n_dec"]],
        "diff_final": [int(x) for x in trajs["diff_final"]],
        "won": [bool(x) for x in trajs["won"]],
        "game_id": [int(x) for x in trajs["game_id"]],
        "seat": [int(x) for x in trajs["seat"]],
        "seat0_wins": int(seat0_wins),
        "n_games": int(len(trajs["game_id"]) // 2),
    }
    print(f"\n[M11] 胜负分布：座位 0 赢 {seat0_wins} / {len(trajs['game_id']) // 2} 局"
          f"（座位 1 赢 {len(trajs['game_id']) // 2 - seat0_wins}）"
          f"⇒ 每局恰好一个赢家；终局 |Δhp| 中位 "
          f"{np.median(np.abs(trajs['diff_final'])):.1f}", flush=True)
    print(fmt_tables(res, GAMMAS_MAIN), flush=True)
    print("\n" + fmt_sweep(res), flush=True)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(f"[M11] 结果 → {args.out_json}；总耗时 {time.perf_counter() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
