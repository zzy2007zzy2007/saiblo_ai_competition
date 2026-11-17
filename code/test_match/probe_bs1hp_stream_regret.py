# -*- coding: utf-8 -*-
"""探针：**跨流平均到底亏多少** —— B1（中心化 cosine）+ B2（留一法 regret）。

## 为什么不是"逐流 argmax 一致率"

argmax 在几个格差不多好时会随机跳：一致率低**不代表**排序不可复现。所以本文改用
两个不依赖 argmax 稳定性的量：

* **B1（描述性）**：同一 dp 下，两条独立流各自的 Δ 向量（**先减该流的格均值**，因为
  Δ 里含"落塔本身"的公共正偏移，不中心化会让任意两流 cosine 虚高）之间的
  **Pearson/cosine 相似度** + **Spearman**（平均秩处理并列，`probe_rng_reseed.spearman`）。
  另给**随机置换格标签**的 null（应 ≈ 0）。
* **B2（决定性）**：**留一法 regret**。对每条流 j：
  `a_avg = argmax(mean_{k≠j} Δ_k)`（≈ **训练标签**的用法：用别的流的平均当估计）、
  `a_live = argmax(Δ_j)`（≈ **决策时现算**的用法）；两者都用**流 j 自己**的 Δ 打分
  ⇒ `regret_j = Δ_j[a_live] − Δ_j[a_avg] ≥ 0`。
  报 `mean(regret) ± CI`（HP），以及 `Δ_j[a_avg]` 相对"随机格 / 8 个随机格里最好的那个"的
  增益（capture 口径），并给 **K 曲线**（K = 1/4/8/16/32/128）看"平均到多少开始把信号摊平"。

判读：regret ≈ +2 HP 量级 ⇒ 跨流平均在原理上就亏 ⇒ 训练路线作废；
regret ≈ 0 ⇒ 平均没问题，42pt 应记在格采样/训练头上。

## 口径

与 `bs1hp` 一字不差：`derive_rng_state(seed, serial, k, None)`（`serial = round*2+player`）、
`rollout_hp`（= `light_s1hp.rollout_hp_us_after` 的 rng 分支）、并列规则 = (x,y) 字典序。
另外算一条**真实流**（不调 `set_rng_state`，= 部署的 K=1）作参照列，**不参与** B1/B2。

每行都存下完整的 `D`（cell × K 的 Δ 矩阵）⇒ K 曲线可以在 `--analyze` 里离线重算。

用法：
    python code/test_match/probe_bs1hp_stream_regret.py --dps 40 --k 32 --h 32
    python code/test_match/probe_bs1hp_stream_regret.py --dps 12 --k 128 --h 32
    python code/test_match/probe_bs1hp_stream_regret.py --analyze <dir1> [<dir2>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lb_build_common as C                                        # noqa: E402
import lb_build_s1hp as S                                          # noqa: E402
from probe_rng_reseed import spearman as _spearman                 # noqa: E402

K_CURVE = (1, 4, 8, 16, 32, 128)
N_SUB = 24            # 每个 (dp, K) 抽多少个随机子集
N_NULL = 12           # 每对流的 null（置换格标签）重复次数
N_RAND8 = 24          # "8 个随机格"采样的重复次数


# ══════════════════════════════════════════════════════════════════════════
# 基本工具
# ══════════════════════════════════════════════════════════════════════════
def _argmax_cell(cells_xy, vals) -> int:
    """返回**下标**（`cells_xy` 已按 (x,y) 字典序 ⇒ argmax 取第一个极大 = `pick_best_cell`）。"""
    return int(np.argmax(np.asarray(vals, dtype=np.float64)))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def b1_pairwise(D: np.ndarray, rng) -> dict:
    """中心化后两两 cosine / Spearman，以及"置换格标签"的 null。"""
    K = D.shape[1]
    Cc = D - D.mean(axis=0, keepdims=True)         # **逐流中心化**（减该流的格均值）
    coss, sps, nulls = [], [], []
    n_degen = 0
    for i in range(K):
        for j in range(i + 1, K):
            c = _cos(Cc[:, i], Cc[:, j])
            if not np.isfinite(c):
                n_degen += 1
                continue
            coss.append(c)
            sps.append(_spearman(D[:, i], D[:, j]))
            if N_NULL > 0:
                vals = []
                for _ in range(N_NULL):
                    perm = rng.permutation(D.shape[0])
                    cc = _cos(Cc[:, i], Cc[perm, j])
                    if np.isfinite(cc):
                        vals.append(cc)
                if vals:
                    nulls.append(float(np.mean(vals)))
    coss = np.asarray(coss, dtype=np.float64)
    sps = np.asarray([s for s in sps if np.isfinite(s)], dtype=np.float64)
    return dict(cos_mean=float(coss.mean()) if coss.size else float("nan"),
                cos_med=float(np.median(coss)) if coss.size else float("nan"),
                cos_p05=float(np.percentile(coss, 5)) if coss.size else float("nan"),
                cos_p95=float(np.percentile(coss, 95)) if coss.size else float("nan"),
                cos_neg_frac=float(np.mean(coss < 0)) if coss.size else float("nan"),
                cos_n=int(coss.size), cos_degenerate=int(n_degen),
                null_cos_mean=float(np.mean(nulls)) if nulls else float("nan"),
                spearman_mean=float(sps.mean()) if sps.size else float("nan"),
                spearman_med=float(np.median(sps)) if sps.size else float("nan"),
                spearman_neg_frac=float(np.mean(sps < 0)) if sps.size else float("nan"))


def b2_loo(D: np.ndarray, cells_xy=None, rand8_rng=None, gain_cells=None) -> dict:
    """留一法：`a_avg = argmax(mean_{k≠j})` vs `a_live = argmax(D[:,j])`，都用 j 自己的 Δ 打分。

    `gain_cells` = 计算 capture 时"随机抽多少个格"的预算（默认 8，与标签扫描同口径）。
    """
    n, K = D.shape
    cell_mean = D.mean(axis=0)                     # 每条流的"随机一格"期望
    regrets, g_avg, g_live, g_rand, cap = [], [], [], [], []
    d_live_best, d_avg_val = [], []
    if rand8_rng is None:
        rand8_rng = np.random.default_rng(0xBEEF)
    m = int(gain_cells or 8)
    for j in range(K):
        if K < 2:
            regrets.append(0.0)                    # K=1 ⇒ 没有"平均"这回事（构造上 0）
            continue
        others = [k for k in range(K) if k != j]
        d_live = D[:, j]
        d_avg = D[:, others].mean(axis=1)
        i_live = _argmax_cell(cells_xy, d_live)
        i_avg = _argmax_cell(cells_xy, d_avg)
        regrets.append(float(d_live[i_live] - d_live[i_avg]))
        d_live_best.append(float(d_live[i_live]))
        d_avg_val.append(float(d_live[i_avg]))
        g_avg.append(float(d_live[i_avg] - cell_mean[j]))
        g_live.append(float(d_live[i_live] - cell_mean[j]))
        # "m 个随机格里最好的那个"的期望（同样预算的随机基线）
        bs = [float(np.max(d_live[rand8_rng.permutation(n)[:m]])) - cell_mean[j]
              for _ in range(N_RAND8)]
        g_rand.append(float(np.mean(bs)))
        if g_live[-1] > 1e-9:
            cap.append(g_avg[-1] / g_live[-1])
    regrets = np.asarray(regrets, dtype=np.float64)
    return dict(k=int(K), regret_mean=float(regrets.mean()),
                regret_med=float(np.median(regrets)),
                regret_pos_frac=float(np.mean(regrets > 1e-9)),
                regret_max=float(regrets.max()),
                gain_avg_mean=float(np.mean(g_avg)) if g_avg else 0.0,
                gain_live_mean=float(np.mean(g_live)) if g_live else 0.0,
                gain_rand_m_mean=float(np.mean(g_rand)) if g_rand else 0.0,
                gain_rand_m=m,
                capture_ratio_mean=float(np.mean(cap)) if cap else float("nan"),
                d_live_best_mean=float(np.mean(d_live_best)) if d_live_best else 0.0,
                d_avg_val_mean=float(np.mean(d_avg_val)) if d_avg_val else 0.0)


def b2_curve(D: np.ndarray, cells_xy, ks=K_CURVE, n_sub: int = N_SUB, seed: int = 0x5EED,
             gain_cells=None) -> dict:
    """K 曲线：在每个 K 上抽 `n_sub` 个随机子集，做留一法 regret / capture。"""
    n, Kmax = D.shape
    rng = np.random.default_rng(seed)
    out = {}
    for K in ks:
        if K > Kmax:
            continue
        if K == 1:
            out[str(K)] = dict(k=1, regret_mean=0.0, regret_med=0.0, regret_pos_frac=0.0,
                               gain_avg_mean=0.0, gain_live_mean=0.0, gain_rand_m_mean=0.0,
                               capture_ratio_mean=float("nan"), regret_ci_half=0.0)
            continue
        per = []
        for _ in range(n_sub):
            idx = rng.permutation(Kmax)[:K]
            per.append(b2_loo(D[:, idx], cells_xy, gain_cells=gain_cells))
        out[str(K)] = dict(
            k=int(K),
            regret_mean=float(np.mean([p["regret_mean"] for p in per])),
            regret_med=float(np.median([p["regret_med"] for p in per])),
            regret_pos_frac=float(np.mean([p["regret_pos_frac"] for p in per])),
            regret_ci_half=float(1.959963985 * np.std([p["regret_mean"] for p in per], ddof=1)
                                 / max(1.0, np.sqrt(len(per)))),
            gain_avg_mean=float(np.mean([p["gain_avg_mean"] for p in per])),
            gain_live_mean=float(np.mean([p["gain_live_mean"] for p in per])),
            gain_rand_m_mean=float(np.mean([p["gain_rand_m_mean"] for p in per])),
            capture_ratio_mean=_nanmean([p["capture_ratio_mean"] for p in per]))
    return out


# ══════════════════════════════════════════════════════════════════════════
# 一个决策点
# ══════════════════════════════════════════════════════════════════════════
def measure_dp(state, player: int, seed: int, kmax: int, h: int, cells_xy) -> dict:
    player = int(player)
    serial = int(state.round_index) * 2 + player
    n = len(cells_xy)
    ops = [S.make_build_op(x, y) for (x, y) in cells_xy]
    D = np.zeros((n, kmax), dtype=np.float64)
    for j in range(kmax):
        rs = S.derive_rng_state(seed, serial, j, None)
        hold = S.rollout_hp(state, player, h, (), rs)
        for i, op in enumerate(ops):
            D[i, j] = float(S.rollout_hp(state, player, h, [op], rs) - hold)
    # 真实流（不重掷）作参照列：这是部署 K=1 的用法，只报不参与 B1/B2
    hold_real = S.rollout_hp(state, player, h, (), None)
    d_real = np.asarray([float(S.rollout_hp(state, player, h, [op], None) - hold_real)
                         for op in ops], dtype=np.float64)
    rng = np.random.default_rng(0x1234 + serial)
    b1 = b1_pairwise(D, rng)
    b2 = b2_loo(D, cells_xy)
    b2["regret_ci_half"] = 0.0
    real_i = _argmax_cell(cells_xy, d_real)
    avg_all_i = _argmax_cell(cells_xy, D.mean(axis=1))
    return dict(seed=int(seed), round=int(state.round_index), player=player, serial=serial,
                n_legal=int(n), k=int(kmax), h=int(h), hold_hp=float(hold_real),
                cells=[list(c) for c in cells_xy], D=D.tolist(),
                D_real=[float(x) for x in d_real],
                real_best_cell=list(cells_xy[real_i]),
                real_best_delta=float(d_real[real_i]),
                mean_all_best_cell=list(cells_xy[avg_all_i]),
                mean_all_eq_real=bool(avg_all_i == real_i),
                real_delta_of_mean_choice=float(d_real[avg_all_i]),
                sigma_within=float(np.mean(D.std(axis=1, ddof=1))) if kmax > 1 else 0.0,
                sigma_between=float(np.std(D.mean(axis=1), ddof=1)) if n > 1 else 0.0,
                **{f"b1_{k}": v for k, v in b1.items()},
                **{f"b2_{k}": v for k, v in b2.items()})


# ══════════════════════════════════════════════════════════════════════════
# 汇总
# ══════════════════════════════════════════════════════════════════════════
def _nanmean(xs) -> float:
    xs = [float(x) for x in xs if np.isfinite(float(x))]
    return float(np.mean(xs)) if xs else float("nan")


def _pct(v) -> str:
    return "—" if not np.isfinite(float(v)) else f"{float(v)*100:.1f}%"


def aggregate(rows: list[dict], k_cap: int | None = None) -> dict:
    if not rows:
        return {}
    kmax = min(int(r["k"]) for r in rows) if k_cap is None else min(int(k_cap),
                                                                  min(int(r["k"]) for r in rows))
    out = dict(n_dp=len(rows), k=int(kmax),
               n_legal_mean=float(np.mean([r["n_legal"] for r in rows])),
               h=int(rows[0]["h"]),
               sigma_within_mean=float(np.mean([r["sigma_within"] for r in rows])),
               sigma_between_mean=float(np.mean([r["sigma_between"] for r in rows])))
    # ── B1
    def m(key):
        xs = [float(r[key]) for r in rows if np.isfinite(float(r.get(key, "nan")))]
        return float(np.mean(xs)) if xs else float("nan")

    def med(key):
        xs = [float(r[key]) for r in rows if np.isfinite(float(r.get(key, "nan")))]
        return float(np.median(xs)) if xs else float("nan")

    out["b1"] = dict(cos_mean=m("b1_cos_mean"), cos_med=med("b1_cos_med"),
                     cos_p05=m("b1_cos_p05"), cos_p95=m("b1_cos_p95"),
                     cos_neg_frac=m("b1_cos_neg_frac"),
                     null_cos_mean=m("b1_null_cos_mean"),
                     spearman_mean=m("b1_spearman_mean"), spearman_med=med("b1_spearman_med"),
                     spearman_neg_frac=m("b1_spearman_neg_frac"))
    # ── B2（每个 dp 一个均值 ⇒ 跨 dp 求 mean ± t-CI）
    reg = [r["b2_regret_mean"] for r in rows]
    rmean, rhalf, rse = C.mean_ci(reg)
    out["b2"] = dict(regret_mean=rmean, regret_ci_half=rhalf, regret_se=rse,
                     regret_med=float(np.median(reg)),
                     regret_pos_frac=m("b2_regret_pos_frac"),
                     regret_max=float(np.max(reg)),
                     gain_avg_mean=m("b2_gain_avg_mean"),
                     gain_live_mean=m("b2_gain_live_mean"),
                     gain_rand_m_mean=m("b2_gain_rand_m_mean"),
                     gain_rand_m=int(rows[0]["b2_gain_rand_m"]),
                     capture_ratio_mean=m("b2_capture_ratio_mean"),
                     d_live_best_mean=m("b2_d_live_best_mean"),
                     d_avg_val_mean=m("b2_d_avg_val_mean"),
                     real_vs_mean_eq=m("mean_all_eq_real"))
    # ── K 曲线（从 D 离线重算；每 dp 内部再用 n_sub 个子集平均）
    curve = {}
    for K in K_CURVE:
        if K > kmax:
            continue
        per = []
        for r in rows:
            D = np.asarray(r["D"], dtype=np.float64)[:, :kmax]
            cells = [tuple(c) for c in r["cells"]]
            cv = b2_curve(D, cells, ks=(K,))[str(K)]
            per.append(cv)
        curve[str(K)] = dict(
            k=int(K),
            regret_mean=float(np.mean([p["regret_mean"] for p in per])),
            regret_ci_half=float(1.959963985 * np.std([p["regret_mean"] for p in per], ddof=1)
                                 / np.sqrt(len(per))) if len(per) > 1 else 0.0,
            gain_avg_mean=float(np.mean([p["gain_avg_mean"] for p in per])),
            gain_live_mean=float(np.mean([p["gain_live_mean"] for p in per])),
            gain_rand_m_mean=float(np.mean([p["gain_rand_m_mean"] for p in per])),
            capture_ratio_mean=float(np.nanmean([p["capture_ratio_mean"] for p in per])))
    out["curve"] = curve
    return out


def report(agg: dict) -> str:
    b1, b2 = agg["b1"], agg["b2"]
    L = [f"决策点 **{agg['n_dp']} 个**，每 dp **K={agg['k']}** 条独立重掷流，"
         f"H={agg['h']}，合法格均值 {agg['n_legal_mean']:.1f}"]
    L.append("")
    L.append("── B1（描述性）：中心化后的两两相似度（逐 dp 内先两两平均，再跨 dp 平均）──")
    L.append(f"  **cosine（Pearson）**：mean **{b1['cos_mean']:+.3f}**、中位 "
             f"{b1['cos_med']:+.3f}、p05 {b1['cos_p05']:+.3f} / p95 {b1['cos_p95']:+.3f}"
             f"｜负值占比 {b1['cos_neg_frac']*100:.1f}%")
    L.append(f"  null（**随机置换格标签**）：mean {b1['null_cos_mean']:+.3f}"
             f"（应 ≈ 0；理论 ±1/√(n−1) ≈ ±{1/np.sqrt(max(2.0, agg['n_legal_mean']-1)):.3f}）")
    L.append(f"  **Spearman**（平均秩处理并列）：mean {b1['spearman_mean']:+.3f}、"
             f"中位 {b1['spearman_med']:+.3f}｜负值占比 {b1['spearman_neg_frac']*100:.1f}%")
    L.append(f"  σ_within（逐格跨流 sd 的均值）{agg['sigma_within_mean']:.2f} HP、"
             f"σ_between（跨格的流均值 sd）{agg['sigma_between_mean']:.2f} HP"
             f"（对照 `docs/posnet_rng_train_20261115.md` 的 1.40 / 0.29）")
    L.append("")
    L.append("── B2（决定性）：留一法 regret（a_avg 用别的流平均、a_live 用本流；都用本流打分）──")
    L.append(f"  **regret = {b2['regret_mean']:+.3f} ± {b2['regret_ci_half']:.3f} HP**"
             f"（95%CI，n={agg['n_dp']} 个 dp；中位 {b2['regret_med']:+.3f}，"
             f"max {b2['regret_max']:+.3f}，>0 的流占比 {b2['regret_pos_frac']*100:.1f}%）")
    L.append(f"  capture：Δ_j[a_avg] 比「随机一格」高 **{b2['gain_avg_mean']:+.3f} HP**，"
             f"而 Δ_j[a_live] 高 {b2['gain_live_mean']:+.3f}；"
             f"同样预算的随机基线（{b2['gain_rand_m']} 个随机格里最好的）"
             f"{b2['gain_rand_m_mean']:+.3f}")
    L.append(f"  捕获率 gain(a_avg)/gain(a_live) = **{_pct(b2['capture_ratio_mean'])}**"
             f"（100% ⇒ 平均不亏；越低 ⇒ 平均越把信号摊平）")
    L.append(f"  绝对值：Δ_j[a_live] = **{b2['d_live_best_mean']:+.3f} HP**、"
             f"Δ_j[a_avg] = {b2['d_avg_val_mean']:+.3f} HP"
             f"（= 与 `bs1hp32` 的「被选中格 Δ 均值」同口径；两者之差就是上面的 regret）")
    L.append(f"  参照：真实流（不重掷）的 argmax 与「全部 K 条流平均的 argmax」同格率 "
             f"{b2['real_vs_mean_eq']*100:.1f}%")
    L.append("")
    L.append("── K 曲线：平均 K 条流后，在本流上的 regret / 捕获率 ──")
    L.append("  | K | regret (HP) | 捕获率 | gain(a_avg) | gain(a_live) | 随机基线 |")
    L.append("  |---|---|---|---|---|---|")
    for K, v in agg["curve"].items():
        L.append(f"  | {K} | {v['regret_mean']:+.3f} ± {v['regret_ci_half']:.3f} | "
                 f"{_pct(v['capture_ratio_mean'])} | {v['gain_avg_mean']:+.3f} | "
                 f"{v['gain_live_mean']:+.3f} | {v['gain_rand_m_mean']:+.3f} |")
    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dps", type=int, default=40)
    ap.add_argument("--k", type=int, default=32, help="每 dp 的独立重掷流数（K=128 更贵）")
    ap.add_argument("--h", type=int, default=32)
    ap.add_argument("--seeds", default="42000,42001,42002,42003,42004,42005,42006,42007")
    ap.add_argument("--from-round", type=int, default=60)
    ap.add_argument("--to-round", type=int, default=280)
    ap.add_argument("--min-legal", type=int, default=20)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", default="training_history/runs/bs1hp_stream_regret")
    ap.add_argument("--analyze", nargs="+", default=None,
                    help="只重算已有的 rows.jsonl（可给多个目录）")
    ap.add_argument("--k-cap", type=int, default=0, help="analyze 时把 D 截到前 k_cap 条流")
    a = ap.parse_args()

    if a.analyze:
        rows = []
        for d in a.analyze:
            p = Path(d) / "rows.jsonl"
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
        print(f"[analyze] {len(rows)} 个 dp，来自：{', '.join(a.analyze)}", flush=True)
        agg = aggregate(rows, k_cap=(a.k_cap or None))
        txt = report(agg)
        print(txt, flush=True)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary_combined.json").write_text(
            json.dumps(agg, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "report_combined.txt").write_text(txt + "\n", encoding="utf-8")
        print(f"\n[analyze] 已写 {out}/summary_combined.json + report_combined.txt", flush=True)
        return 0

    from my_ai.az_intent import rng_engine
    if not rng_engine.enable(verbose=True):
        raise SystemExit("[probe] 需要 rng-variant 引擎（set_rng_state）")
    import native_game                                     # noqa: F401
    if not hasattr(native_game.NativeGame, "set_rng_state"):
        raise SystemExit("[probe] 加载到的 native_game 不支持 set_rng_state")

    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    rows: list[dict] = []
    t0 = time.time()
    for seed in seeds:
        if len(rows) >= a.dps:
            break
        st = C.new_state(seed)
        gi = 0
        for rnd in range(1, C.MAX_ROUNDS + 1):
            if st.terminal or len(rows) >= a.dps:
                break
            for pl in (0, 1):
                if st.terminal or len(rows) >= a.dps:
                    break
                ops, info = C.decide(st, pl, S._rule_arm().choose_cell)
                if (info["gate"] and info["n_legal"] >= a.min_legal
                        and a.from_round <= int(info["round"]) <= a.to_round):
                    gi += 1
                    if gi % max(1, a.stride) == 0:
                        cells_xy = C.legal_cells_list(st, pl)
                        r = measure_dp(st, pl, seed, a.k, a.h, cells_xy)
                        rows.append(r)
                        print(f"[probe] {len(rows)}/{a.dps} seed={seed} r{r['round']}p{pl} "
                              f"n_legal={r['n_legal']} cos {r['b1_cos_mean']:+.3f}"
                              f"（null {r['b1_null_cos_mean']:+.3f}）"
                              f" regret {r['b2_regret_mean']:+.2f} HP"
                              f" capture {r['b2_capture_ratio_mean']*100:.0f}% "
                              f"{time.time()-t0:.0f}s", flush=True)
                C.apply_ops(st, pl, ops)
            if st.terminal:
                break
            st.advance_round()

    agg = aggregate(rows)
    agg["argv"] = " ".join(sys.argv)
    agg["elapsed_s"] = time.time() - t0
    txt = report(agg)
    print("\n" + txt, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(agg, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"\n[probe] 已写 {out}/rows.jsonl + summary.json + report.txt", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
