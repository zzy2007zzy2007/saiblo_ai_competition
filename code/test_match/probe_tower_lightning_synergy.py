# -*- coding: utf-8 -*-
"""**建塔位置的「阻止 vs 延迟」分解 + 「塔 x 闪电」协同检验**（纯只读探针）。

规格来源：本次任务书 + `docs/plan_posnet_retrain_20261115.md` §3.2/§3.4 +
`docs/tower_placement_signal_20261115.md`（D1：塔几乎杀不到蚂蚁，价值是 tempo）+
`docs/pos_label_channel_sweep_20261115.md`（`Δhp_us@32` 是最好的标签，终局口径 ρ 只有 0.12）。

一句话
------
同一决策点上用**同一条 RNG 流**（CRN 配对）跑多个臂，每回合记一次 `hp_us`（=> 完整到达时间线）
与场上敌方蚂蚁数，然后算

    协同 interaction = [V(A3/A3') - V(A1)] - [V(A2) - V(A0)]

臂
--
    A0  HOLD（不出手）                     -- 基线
    A1  该格建 Basic                       -- 只用塔
    A2  不建塔，t=0 直接放闪电             -- 只用闪电
    A2B 不建塔，但在 A3 的同一回合放闪电    -- 时点配对对照（把「闪电晚了 t3 回合」剥掉）
    A3  先建塔 -> 隔 >=2 回合放闪电         -- 规格主臂（塔有时间拖住蚂蚁）
    A3P 同一回合 bundle：建塔 + 放闪电      -- **最干净的 2x2**（引擎接受多 op bundle）

闪电落点 = 该臂的格 (x, y)。实测建塔合法格 100% 也是闪电合法格（`legal_cells(CLASS_LIGHT)`
的 271 格包含全部己方高地空格），所以 A1/A2/A3/A3P 的「格」完全同一。

四个读数
--------
1. **瞬态 vs 持久**：A1 的跨格 `ρ(Δhp_us@32, Δhp_us@终局)`（逐 dp + 中位）、终局均值的
   按流/按 dp CI、**终局口径的 split-half ρ**（保证终局标签本身够稳，别拿噪声当证据）；
2. **阻止 vs 延迟**：`prevented = N_arr(HOLD) − N_arr(格)`（蚂蚁次）vs
   `delayed_area = Σ_t [N_arr_HOLD(t) − N_arr_格(t)]`（蚂蚁·回合）=> 分布、比值、随视界收敛曲线；
3. **协同（核心）**：`Δhp_us@终局` 上的 interaction（按流 CI + dp 级聚类 p）、**击杀口径的同款交互**、
   「每次闪电的击杀数」有塔/无塔对比、以及**必要条件**：场上敌方蚂蚁密度 `n_ants_opp` 的时间曲线；
4. **剂量/位置依赖**：interaction 在 posnet-top 格 vs 均匀格、外样本「塔好格 vs 塔坏格」、
   以及 A3 放闪电回合 t3 上的剂量响应。

复用（**不重写**）
----------------
`probe_rng_reseed.py`：引擎引导 / `Replayer` / `legal_cells` / `derive_rng_state` / `spearman` /
`load_models` / `_op`；`collect_pos_rng_labels.py`：`sample_cells` / `_pos_forward` / `_seed_of`；
`az_selfplay.py`：`_ant_kill_snapshot`（只读调用，击杀口径的唯一来源）。

硬边界
------
1. 重掷只用于采集/标定，**绝不进搜索 rollout**（`docs/engine_rng_survey.md:441`）；
2. **不改** `code/my_ai/` 的搜索/对局代码、不改引擎、不新建 pyd；
3. `--workers` 默认 8（1 父 + 8 worker = 9 <= 16）；别人占机器就降到 4；
4. **SE 必须按流算**：CRN 下同一 dp 的 8 个格共用同一条流，按格算 SE 会低估 3~4.6x（旧坑）。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"; $env:AZAI_TORCH_THREADS = "1"

# 0) 联合可行性扫描（不跑 rollout）：报告表
& $py -u code/test_match/probe_tower_lightning_synergy.py --mode feas `
    --out match_results/tower_lightning_synergy_20261115/feas

# 1) 冒烟（2 dp x 3 格 x K=4，串行）
& $py -u code/test_match/probe_tower_lightning_synergy.py --mode all --smoke --workers 1 `
    --dps 2 --cells 3 --k 4 --out match_results/tower_lightning_synergy_smoke

# 2) 串并行逐位对拍
& $py -u code/test_match/probe_tower_lightning_synergy.py --mode verify --workers 8

# 3) 全量（20 dp = 10 代表性 + 10 闪电可行；8 格；K=32；8 workers）
& $py -u code/test_match/probe_tower_lightning_synergy.py --mode all --workers 8 `
    --out match_results/tower_lightning_synergy_20261115

# 4) 只重跑分析（复用 npz，秒级）
& $py -u code/test_match/probe_tower_lightning_synergy.py --mode analyze `
    --out match_results/tower_lightning_synergy_20261115
```
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_HERE), str(_REPO / "code"), str(_REPO / "Ant-Game"),
           str(_REPO / "Ant-Game" / "SDK")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from probe_rng_reseed import (  # noqa: E402
    CLASS_BUILD, CLASS_LIGHT, DATA_DIR, DEFAULT_CKPT, LIGHT_COST, MAX_ROUNDS,
    OP_BUILD, OP_LIGHT, REPO, Replayer, _op, _rec_ops, bootstrap_rng,
    derive_rng_state, legal_cells, load_models, spearman,
)

DEFAULT_OUT = REPO / "match_results" / "tower_lightning_synergy_20261115"

# ── 口径常量 ────────────────────────────────────────────────────────────────
ARMS = ("A0", "A1", "A2", "A3", "A2B", "A3P")
LIGHT_ARMS = ("A2", "A3", "A2B", "A3P")
TM = 256          # 时间线长度上限（rollout 80~160 回合；超了只截时间线，标量仍按真终局）
KC = 48           # 逐回合击杀/密度曲线长度（A3 最晚 cast=20 => 风暴窗口 ⊆ [20,35]）
HZ = ("16", "32", "64", "T")
GAP, WAIT_MAX = 2, 20
ARM_LABEL = {
    "A0": "A0 HOLD（不出手）",
    "A1": "A1 该格建 Basic",
    "A2": "A2 不建塔，t=0 放闪电",
    "A2B": "A2B 不建塔，在 A3 的同一回合放闪电",
    "A3": "A3 先建塔 -> 隔>=2 回合放闪电（规格主臂）",
    "A3P": "A3' 同一回合 bundle：建塔 + 放闪电（最干净的 2x2）",
}


# ══════════════════════════════════════════════════════════════════════════
# 0. 小工具
# ══════════════════════════════════════════════════════════════════════════
class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8", buffering=1)
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def _t975(df: int) -> float:
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, int(df)))
    except Exception:                                     # noqa: BLE001
        tab = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
               8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
               14: 2.145, 15: 2.131, 16: 2.120, 18: 2.101, 19: 2.093, 20: 2.086,
               25: 2.060, 30: 2.042}
        return tab.get(int(df), 1.96)


def _tp(t: float, df: int) -> float:
    if not np.isfinite(t):
        return float("nan")
    try:
        from scipy import stats
        return float(2.0 * stats.t.sf(abs(float(t)), int(df)))
    except Exception:                                     # noqa: BLE001
        return float(math.erfc(abs(float(t)) / math.sqrt(2.0)))


def _ci95(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return dict(n=n, mean=float(x.mean()) if n else float("nan"), sd=float("nan"),
                    se=float("nan"), lo=float("nan"), hi=float("nan"),
                    t=float("nan"), p=float("nan"))
    m, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    tc, t = _t975(n - 1), (m / se if se > 0 else float("inf"))
    return dict(n=n, mean=m, sd=sd, se=se, lo=m - tc * se, hi=m + tc * se, t=t,
                p=_tp(t, n - 1))


def _contrast(mats: dict) -> dict:
    """把**逐流配对**的对比汇总成两种口径的 95%CI。

    `mats[dp] = ndarray(K,)` = 该 dp 每条流的对比值（已对格取均值）。
    * **按流**（pooled）：每 dp 的 SE = std_k/sqrt(K)，汇总 SE = sqrt(sum SE_dp^2)/n_dp
      —— 这就是「SE 必须按流算」的口径（CRN 下格不独立）；
    * **按 dp 聚类**（保守）：每 dp 的均值当 n_dp 个独立观测做 t 检验。
    """
    per = {}
    for d, v in mats.items():
        v = np.asarray(v, np.float64)
        v = v[np.isfinite(v)]
        if v.size:
            per[int(d)] = v
    dps = sorted(per)
    if not dps:
        return dict(n_dp=0, mean=float("nan"), lo_stream=float("nan"),
                    hi_stream=float("nan"), lo_dp=float("nan"), hi_dp=float("nan"),
                    p_dp=float("nan"), p_stream=float("nan"), frac_pos=float("nan"),
                    n_stream_total=0)
    means = np.asarray([per[d].mean() for d in dps], np.float64)
    ses = np.asarray([per[d].std(ddof=1) / math.sqrt(per[d].size) if per[d].size > 1
                      else float("nan") for d in dps], np.float64)
    n_dp = len(dps)
    mean = float(means.mean())
    ok = np.isfinite(ses)
    se_stream = (float(math.sqrt(float((ses[ok] ** 2).sum())) / n_dp) if ok.any()
                 else float("nan"))
    tc = _t975(max(1, n_dp - 1))
    c = _ci95(means)
    return dict(n_dp=n_dp, mean=mean, n_stream_total=int(sum(per[d].size for d in dps)),
                dp_means=[float(x) for x in means],
                frac_pos=float(np.mean(means > 0)),
                se_stream=se_stream,
                lo_stream=mean - tc * se_stream if np.isfinite(se_stream) else float("nan"),
                hi_stream=mean + tc * se_stream if np.isfinite(se_stream) else float("nan"),
                p_stream=(_tp(mean / se_stream, max(1, n_dp - 1))
                          if np.isfinite(se_stream) and se_stream > 0 else float("nan")),
                se_dp=c["se"], lo_dp=c["lo"], hi_dp=c["hi"], t_dp=c["t"], p_dp=c["p"],
                sd_dp=c["sd"])


def _f(x, nd=2) -> str:
    if x is None:
        return "nan"
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def _sgn(x, nd=2) -> str:
    if x is None:
        return "nan"
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf"
    return f"{x:+.{nd}f}"


def _ci_s(c: dict, key: str = "stream", nd: int = 2) -> str:
    if not c.get("n_dp"):
        return "nan"
    lo, hi = c.get(f"lo_{key}"), c.get(f"hi_{key}")
    return f"{_sgn(c['mean'], nd)} [{_sgn(lo, nd)}, {_sgn(hi, nd)}]"


def _mark(p) -> str:
    if p is None or not np.isfinite(float(p)):
        return " "
    p = float(p)
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " "


def _med(x) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.median(v)) if v else float("nan")


def _mean(x) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.mean(v)) if v else float("nan")


def _q(x, p) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.percentile(v, p)) if v else float("nan")


def _split_rho(D: np.ndarray, n_rand: int = 50, seed: int = 0) -> dict:
    """split-half rho：`D` = (n_cell, K) 的 Δ；A 半流格均值 vs B 半流格均值 -> Spearman。

    格数只有 8，固定前后半的抽样噪声太大 => 50 次随机划分取中位。
    """
    C, K = D.shape
    if C < 3 or K < 4:
        return dict(rho_fixed=float("nan"), rho_mean=float("nan"))
    h = K // 2
    rng = np.random.default_rng(int(seed))
    rs = [spearman(D[:, p[:h]].mean(axis=1), D[:, p[h:]].mean(axis=1))
          for p in (rng.permutation(K) for _ in range(int(n_rand)))]
    return dict(rho_fixed=float(spearman(D[:, :h].mean(axis=1), D[:, h:].mean(axis=1))),
                rho_mean=_mean(rs))


# ══════════════════════════════════════════════════════════════════════════
# 1. 击杀口径：分三量累计（官方 `_kills_from_snapshot` 的逐回合 clamp 会吃掉击杀）
# ══════════════════════════════════════════════════════════════════════════
def _kill_snapshot(s):
    """惰性 import（模块级 import 会在 `bootstrap_rng` 之前碰引擎）。"""
    from my_ai.az_intent.az_selfplay import _ant_kill_snapshot
    return _ant_kill_snapshot(s)


def _kill_parts(snap, after, victim: int, want_dens: bool = False):
    """`(vanished, old, arrivals[, dens])`：`victim` 方在「快照 -> after」这一回合的分量。

    口径与 `az_selfplay._kills_from_snapshot` **逐字一致**：
    `击杀 = max(0, 消失 − 老死(工蚁 age>=65) − 到达)`，其中「到达」用的是
    **`victim` 自己基地的血量下降**（= 攻方蚂蚁抵达 victim 基地的次数，这是仓库既有口径）。

    ⚠️ 这条会计恒等式里「到达」那一项**概念上混了攻守两侧**（要减的应该是「victim 的蚂蚁抵达
    **对方**基地」的次数，即攻方基地的掉血），所以这个击杀数的**绝对水平**只能当"量级参考"；
    真正可用的只有**臂与臂之间的 CRN 配对差**（同一条流、同一回合窗口 ⇒ 口径偏差大体抵消）。
    本脚本把三量分开落盘，事后可以同时给
      * 官方口径 `Σ max(0, v−o−a)`（逐回合 clamp，**主口径**）；
      * 只 clamp 一次 `max(0, Σv − Σo − Σa)`（敏感性对照）。

    `want_dens=True` 时多回一个 **快照时刻 `victim` 方存活蚂蚁数** = 场上密度（协同链的必要条件：
    塔拖住蚂蚁 => 场上更密 => AoE 杀更多）。
    """
    ants0, ants1, hp0, hp1 = snap
    before = ants0 if int(victim) == 0 else ants1
    dens = len(before)
    if not before:
        return (0, 0, 0, dens) if want_dens else (0, 0, 0)
    after_ids = {int(a.ant_id) for a in after.ants_of(int(victim))}
    vanished = [(k, ag) for aid, (k, ag) in before.items() if aid not in after_ids]
    old = sum(1 for (k, ag) in vanished if int(k) == 0 and int(ag) >= 65)
    hp_b = int(hp0 if int(victim) == 0 else hp1)
    arr = max(0, hp_b - int(after.bases[int(victim)].hp))
    if want_dens:
        return len(vanished), int(old), int(arr), int(dens)
    return len(vanished), int(old), int(arr)


# ══════════════════════════════════════════════════════════════════════════
# 2. 第 0 步：联合可行性扫描（`--mode feas`，不跑 rollout）
# ══════════════════════════════════════════════════════════════════════════
def scan_rows(from_round: int, to_round: int, stop_after: int = 0) -> list:
    """扫全库的 `(回合, 玩家)` 决策点，只记**便宜量**（不做 `legal_cells` 的引擎 dry-run）。

    `建塔合法格 = 己方高地格 − 己方塔数`：塔只能建在己方高地上 => 这个代理是**精确**的。
    """
    from my_ai.decoder import HIGHLAND_CELLS
    nh = {0: len(HIGHLAND_CELLS[0]), 1: len(HIGHLAND_CELLS[1])}
    rows: list = []
    for seed in sorted(int(p.name.split("seed")[1].split(".")[0])
                       for p in DATA_DIR.glob("*.replay.json")):
        if stop_after and len(rows) >= int(stop_after):
            break
        rp = Replayer(seed)
        st = rp.st
        for r in range(0, int(to_round) + 1):
            rec = rp.by_round.get(r)
            if rec is None or st.terminal:
                break
            if int(from_round) <= r <= int(to_round):
                hps = [int(st.bases[0].hp), int(st.bases[1].hp)]
                for pl in (0, 1):
                    tw = int(st.tower_count(pl))
                    rows.append(dict(seed=int(seed), round=int(r), player=int(pl),
                                     coins=int(st.coins[pl]),
                                     cd=int(st.weapon_cooldowns[pl, 1]),
                                     free=int(nh[pl] - tw), towers=int(tw),
                                     cost=int(st.build_tower_cost(tw)),
                                     ants=int(len(st.ants)), hp=list(hps),
                                     hpmin=int(min(hps)),
                                     remain=int(MAX_ROUNDS - r)))
            for pl in (0, 1):
                ops = _rec_ops(rec, pl)
                if ops:
                    st.apply_operation_list(pl, ops)
            if not st.terminal:
                st.advance_round()
    return rows


def run_feas(args) -> int:
    """报告「能不能真的跑出『先建塔 -> 再放闪电』」的联合可行率（金币 x 冷却）。"""
    t0 = time.time()
    bootstrap_rng(verbose=False)
    rows = scan_rows(int(args.from_round), int(args.to_round))
    if not rows:
        print("[feas] 没扫到决策点", flush=True)
        return 2
    coins = np.asarray([r["coins"] for r in rows], np.int64)
    cd = np.asarray([r["cd"] for r in rows], np.int64)
    free = np.asarray([r["free"] for r in rows], np.int64)
    cost = np.asarray([r["cost"] for r in rows], np.int64)
    hpmin = np.asarray([r["hpmin"] for r in rows], np.int64)
    seed = np.asarray([r["seed"] for r in rows], np.int64)
    n = len(rows)
    L: list = []
    W = L.append
    W(f"# 联合可行性扫描（回合 {args.from_round}-{args.to_round} x 双方）")
    W(f"# 决策点总数 = **{n}**（{len(set(seed.tolist()))} 局），扫用时 {time.time() - t0:.1f}s")
    W("# 建塔合法格 = 己方高地格 − 己方塔数（塔只能建在己方高地上，这个代理是精确的）")
    W("")
    W("## A 边际占比")
    W(f"{'条件':<34}{'点数':>8}{'占比':>9}")
    for nm, m in (("建塔合法（空格 >= 6）", free >= 6),
                  ("建塔合法且买得起（coins >= 成本）", (free >= 6) & (coins >= cost)),
                  ("闪电 cd == 0", cd == 0),
                  ("闪电 cd <= 2", cd <= 2), ("闪电 cd <= 6", cd <= 6),
                  ("闪电 cd <= 10", cd <= 10), ("coins >= 90（一发闪电）", coins >= 90),
                  ("coins >= 105（塔 15 + 闪电 90）", coins >= 105),
                  ("coins >= 120", coins >= 120), ("双方基地血 >= 15", hpmin >= 15)):
        W(f"{nm:<34}{int(m.sum()):>8}{m.mean() * 100:>8.2f}%")
    W("")
    W("## B 联合可行率：建塔合法 ∧ coins >= X ∧ cd <= C（A3 的准入条件）")
    cs = [0, 2, 6, 10, 10 ** 6]
    hdr = "".join(f"{('cd<=' + str(c)) if c < 10 ** 6 else 'cd 不限':>18}" for c in cs)
    W(f"{'coins >= 0':<12}{hdr}")
    for xt in (90, 105, 120, 150):
        line = f"{xt:<12}"
        for c in cs:
            m = (free >= 6) & (coins >= xt) & (cd <= c)
            line += f"{int(m.sum()):>8} ({m.mean() * 100:>5.2f}%)"
        W(line)
    W("")
    W("## C 再加「局面还能打」（双方基地血 >= 15）")
    W(f"{'coins >= 0':<12}{hdr}")
    for xt in (105, 120):
        line = f"{xt:<12}"
        for c in cs:
            m = (free >= 6) & (coins >= xt) & (cd <= c) & (hpmin >= 15)
            line += f"{int(m.sum()):>8} ({m.mean() * 100:>5.2f}%)"
        W(line)
    W("")
    m_strict = (free >= 6) & (cd == 0) & (hpmin >= 15) & (coins - cost >= 90)
    m_loose = (free >= 6) & (cd == 0) & (hpmin >= 15) & (coins >= 90)
    W("## D A3 两种口径能覆盖多少点")
    W(f"  * 严格（建塔后立刻还 >=90 => 闪电在 t=2 放出）：**{int(m_strict.sum())}** 点"
      f"（{m_strict.mean() * 100:.3f}%），{len(set(seed[m_strict].tolist()))} 局")
    W(f"  * 宽松（允许等 <=20 回合凑钱 = 本脚本口径）：**{int(m_loose.sum())}** 点"
      f"（{m_loose.mean() * 100:.2f}%），{len(set(seed[m_loose].tolist()))} 局")
    if m_loose.sum():
        pct = 100.0 * float(np.mean(coins[None, :] < coins[m_loose][:, None]))
        W(f"  * 被选中的点在**金币**上的分位：p50 = {np.percentile(coins[m_loose], 50):.0f}"
          f"（全体 p50 = {np.percentile(coins, 50):.0f}）=> 约第 **{pct:.0f} 分位**")
        W(f"  * 被选中点里「双方基地血 >= 15」占比 {hpmin[m_loose].__ge__(15).mean() * 100:.0f}%"
          f"（全体 {(hpmin >= 15).mean() * 100:.0f}%）")
        W(f"  * 建塔成本分布 {dict(zip(*np.unique(cost[m_loose], return_counts=True)))}")
    W("")
    W("## E 结论")
    W(f"  宽松可行率 = {m_loose.mean() * 100:.2f}%"
      f"{'  >= 10%' if m_loose.mean() >= 0.10 else '  < 10%（A3 只能覆盖一个有偏子集）'}")
    rep = "\n".join(L)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".feas.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep, flush=True)
    return 0


# ══════════════════════════════════════════════════════════════════════════
# 3. dp 选择：**双池**（代表性 + 闪电可行）
# ══════════════════════════════════════════════════════════════════════════
def _pick(pool: list, want: int, bands: int, used_seed: set, used_key: set) -> list:
    """按回合分带、每局最多 1 个 dp、玩家交替地抽 `want` 个（排序键不含任何 rollout 结果）。"""
    if want <= 0 or not pool:
        return []
    rr = np.asarray([c["round"] for c in pool], np.float64)
    edges = np.linspace(rr.min(), rr.max() + 1e-9, int(bands) + 1)
    picked: list = []
    per_band = max(1, int(want) // int(bands))
    for b in range(int(bands)):
        lo, hi = edges[b], edges[b + 1]
        bucket = [c for c in pool if (lo <= c["round"] < hi)
                  or (b == bands - 1 and c["round"] <= hi)]
        want_pl = (len(picked) + len(used_key)) % 2
        bucket.sort(key=lambda c: (abs(c["player"] - want_pl), -c["ants"],
                                   c["seed"], c["round"]))
        got = 0
        for c in bucket:
            if got >= per_band or len(picked) >= int(want):
                break
            if c["seed"] in used_seed or (c["seed"], c["round"], c["player"]) in used_key:
                continue
            used_seed.add(c["seed"])
            used_key.add((c["seed"], c["round"], c["player"]))
            picked.append(c)
            got += 1
    if len(picked) < int(want):        # 不够就按蚂蚁数从多到少补（仍每局 1 个）
        for c in sorted(pool, key=lambda c: (-c["ants"], c["seed"], c["round"])):
            if len(picked) >= int(want):
                break
            if c["seed"] in used_seed or (c["seed"], c["round"], c["player"]) in used_key:
                continue
            used_seed.add(c["seed"])
            used_key.add((c["seed"], c["round"], c["player"]))
            picked.append(c)
    return picked


def select_dps(rows: list, n_dp: int, n_light: int, bands: int) -> tuple:
    """两个池子：

    * **light 池**（`n_light` 个）：`coins >= 90 ∧ cd==0 ∧ 建塔合法 ∧ 双方血 >= 15`
      —— 闪电放得出来的点（真实准入还要「建塔后 <=20 回合凑到 90」，见 `quick_check`）；
    * **plain 池**（`n_dp - n_light` 个）：只有 `建塔合法 ∧ 双方血 >= 15`，**不加任何金币条件**
      => 读数 1/2 与密度必要条件都在这个无偏池上量。
    """
    # 「建塔合法」必须**含买得起**：`make_position_masks` 只对 `coins >= 建塔成本` 的高地空格置 True
    base = [c for c in rows if c["free"] >= 6 and c["hpmin"] >= 15
            and c["coins"] >= c["cost"]]
    # light 池分两档（**A3' bundle 是主口径，所以优先 strict**）：
    #   strict：`coins >= 90 + 建塔成本` => 建塔后仍 >=90 => A2/A3/A2B/A3' 全都能放（t3 恒=2）
    #   loose ：`coins >= 90` 但建塔后要等 <=20 回合才凑够 => A3' 放不出来（has3p 会把它掩掉）
    light_strict = [c for c in base if c["cd"] == 0 and c["coins"] >= 90 + c["cost"]]
    light_loose = [c for c in base if c["cd"] == 0 and c["coins"] >= 90]
    used_seed: set = set()
    used_key: set = set()
    light = _pick(light_strict, int(n_light), int(bands), used_seed, used_key)
    if len(light) < int(n_light):        # strict 不够才用 loose 补（并如实记录）
        light += _pick([c for c in light_loose if c not in light], int(n_light) - len(light),
                       int(bands), used_seed, used_key)
    plain = _pick(base, int(n_dp) - len(light), int(bands), used_seed, used_key)
    for c in light:
        c["pool"] = "light"
    for c in plain:
        c["pool"] = "plain"
    out = plain + light
    out.sort(key=lambda c: (c["round"], c["player"]))

    def _pc(v):
        return [float(np.percentile([x["coins"] for x in v], p)) for p in (10, 50, 90)] \
            if v else [float("nan")] * 3

    return out, dict(n_rows=len(rows), n_base=len(base),
                     n_light_pool=len(light_strict), n_light_pool_loose=len(light_loose),
                     n_light_strict_picked=sum(1 for c in light
                                               if c["coins"] >= 90 + c["cost"]),
                     coins_all=_pc(rows), coins_base=_pc(base), coins_plain=_pc(plain),
                     coins_light=_pc(light))


# ══════════════════════════════════════════════════════════════════════════
# 4. 每个 dp 的 plan（父进程：replay + posnet 选格 + 可行性预检）
# ══════════════════════════════════════════════════════════════════════════
def build_plant(dp: dict, models, args) -> dict | None:
    from my_ai.az_intent.collect_pos_rng_labels import _pos_forward, _seed_of, sample_cells
    seed, rnd, pl = int(dp["seed"]), int(dp["round"]), int(dp["player"])
    dp_id = f"s{seed}r{rnd}p{pl}"
    rp = Replayer(seed, verbose=False)
    st = rp.state_at_decision(rnd, pl)
    zeros = np.zeros(96)
    if models is not None:
        am = _pos_forward(models, st, pl, zeros)
        cells, cmeta = sample_cells(st, pl, am, int(args.cells), int(args.top),
                                    np.random.default_rng(_seed_of(dp_id)))
    else:
        legal = legal_cells(st, pl, CLASS_BUILD)
        rng = np.random.default_rng(_seed_of(dp_id))
        sel = [int(i) for i in rng.permutation(len(legal))[:int(args.cells)]]
        cells = [dict(x=int(legal[i][0]), y=int(legal[i][1]), pos=float("nan"),
                      is_top=False) for i in sel]
        cmeta = dict(n_legal=len(legal))
    if not cells:
        return None
    lcells = set(legal_cells(st, pl, CLASS_LIGHT))
    for c in cells:
        s2 = st.clone()
        before = (len(s2.towers), int(s2.coins[pl]))
        s2.apply_operation_list(pl, [_op(OP_BUILD, int(c["x"]), int(c["y"]))])
        c["build_ok"] = (len(s2.towers), int(s2.coins[pl])) != before
        c["light_ok"] = bool((int(c["x"]), int(c["y"])) in lcells)
    return dict(dp_id=dp_id, seed=int(seed), round=int(rnd), player=int(pl),
                pool=str(dp.get("pool", "?")),
                coins=int(st.coins[pl]),
                build_cost=int(st.build_tower_cost(st.tower_count(pl))),
                cd_light=int(st.weapon_cooldowns[pl, 1]),
                towers=int(st.tower_count(pl)), ants=int(len(st.ants)),
                hp_start=int(st.bases[pl].hp), n_legal=int(cmeta["n_legal"]),
                base_rng=int(st._g.get_rng_state()), cell=[dict(c) for c in cells],
                n_cell_bad=int(sum(1 for c in cells
                                   if not c["build_ok"] or not c["light_ok"])))


def quick_check(plan: dict, args) -> dict:
    """决策点级预检（确定性：用局面自带 rng_state）。

    ① HOLD 安静 rollout 能活够 `min_len` 回合（太短就没有空间量效果）；
    ② 每格 A3 能不能在 `[GAP, WAIT_MAX]` 内放出闪电；
    ③ `coins >= 90 + 建塔成本` => A3' 同回合 bundle 可跑。
    """
    pl = int(plan["player"])
    rp = Replayer(int(plan["seed"]), verbose=False)
    st = rp.state_at_decision(int(plan["round"]), pl)
    rs = int(plan["base_rng"])
    s = st.clone()
    s._g.set_rng_state(rs)
    s._cache.clear()
    n = 0
    while not (s.terminal or n >= MAX_ROUNDS):
        s.advance_round()
        n += 1
    wait_at = []
    for c in plan["cell"]:
        s = st.clone()
        s._g.set_rng_state(rs)
        s._cache.clear()
        s.apply_operation_list(pl, [_op(OP_BUILD, int(c["x"]), int(c["y"]))])
        got = -1
        for t in range(0, WAIT_MAX + 1):
            if t >= GAP and int(s.coins[pl]) >= LIGHT_COST and \
                    int(s.weapon_cooldowns[pl, 1]) == 0 and \
                    s.can_apply_operation(pl, _op(OP_LIGHT, int(c["x"]), int(c["y"]))):
                got = t
                break
            if s.terminal:
                break
            s.advance_round()
        wait_at.append(int(got))
    can_light = bool(int(plan["coins"]) >= LIGHT_COST and int(plan["cd_light"]) == 0)
    can_bundle = bool(int(plan["coins"]) >= LIGHT_COST + int(plan["build_cost"]))
    n_ok = sum(1 for t in wait_at if t >= 0)
    # `light` 只要求「A2 + A3 能放」；A3'（bundle）需要 coins >= 90+建塔成本，由 rollout 里
    # 的 `cast` 实测决定（放不出来就是 cast=-1，分析时按 has3p 掩掉），不在准入处卡死
    light = bool(can_light and n_ok >= max(1, int(round(0.75 * len(wait_at))))
                 and len(wait_at) > 0)
    return dict(n_hold=int(n), wait_at=wait_at, can_light=can_light,
                can_bundle=can_bundle, light=int(light), n_wait_ok=int(n_ok))


# ══════════════════════════════════════════════════════════════════════════
# 5. rollout（**唯一**碰 set_rng_state 的地方）
# ══════════════════════════════════════════════════════════════════════════
def rollout_arm(st, player: int, cell, arm: str, rng_state: int, t_cast: int = -1,
                tmax: int = TM) -> dict:
    """克隆 -> `set_rng_state` -> （按臂）落子 -> 逐回合推进到终局。

    每回合记：`us[t]`（我方基地血，t=0 = 决策回合落子后）=> `arr_en(t) = max(0, us[t-1]-us[t])`；
    `op` 只留视界值；击杀三量 `v/o/a` + 场上敌方蚂蚁数 `dens` 各记前 `KC` 回合；
    `nr` = 实际推进回合数；`applied` = 建塔是否生效；`cast` = 闪电**真的放出来**的回合（否则 −1）。

    控制流与 `probe_rng_reseed.rollout` / `probe_tower_placement.rollout_ops` 逐行同构，
    差别只在记录量 + 支持「指定回合补一个闪电 op」+ A3' 的「同回合 bundle」。
    """
    s = st.clone()
    g = s._g
    g.set_rng_state(int(rng_state))
    s._cache.clear()
    applied = None
    cast = -1
    t_light = 0 if arm in ("A2", "A3P") else (int(t_cast) if arm in ("A3", "A2B") else -1)
    if cell is not None and arm in ("A1", "A3"):
        before = (len(s.towers), int(s.coins[player]))
        s.apply_operation_list(player, [_op(OP_BUILD, int(cell[0]), int(cell[1]))])
        applied = (len(s.towers), int(s.coins[player])) != before
    us_l, op_l = [], []
    v_l, o_l, a_l, d_l = [], [], [], []
    n = 0
    hpu, hpo = {}, {}
    marks = [int(h) for h in HZ if h != "T"]
    while True:
        u, o = int(s.bases[player].hp), int(s.bases[1 - player].hp)
        us_l.append(u)
        op_l.append(o)
        for h in list(marks):
            if n == h:
                hpu[str(h)], hpo[str(h)] = u, o
                marks.remove(h)
        if s.terminal or n >= MAX_ROUNDS:
            break
        if n == t_light and t_light >= 0 and cell is not None:
            cd_before = int(s.weapon_cooldowns[player, 1])
            ops = [_op(OP_LIGHT, int(cell[0]), int(cell[1]))]
            b_before = (len(s.towers), int(s.coins[player]))
            if arm == "A3P":
                # bundle：建塔 + 闪电在同一个 apply_operation_list 里（引擎按顺序应用）
                ops = [_op(OP_BUILD, int(cell[0]), int(cell[1]))] + ops
            s.apply_operation_list(player, ops)
            if arm == "A3P":
                applied = (len(s.towers), int(s.coins[player])) != b_before
            # 只有真的放出来（cd 0 -> 35）才算 cast；钱不够/非法时引擎静默丢弃
            if int(s.weapon_cooldowns[player, 1]) > cd_before:
                cast = n
        if n < KC:
            snap = _kill_snapshot(s)
            s.advance_round()
            n += 1
            v, oo, aa, dd = _kill_parts(snap, s, 1 - player, want_dens=True)
            v_l.append(int(v))
            o_l.append(int(oo))
            a_l.append(int(aa))
            d_l.append(int(dd))
        else:
            s.advance_round()
            n += 1
    nr = n
    us_l.append(int(s.bases[player].hp))
    op_l.append(int(s.bases[1 - player].hp))
    for h in marks:
        hpu[str(h)], hpo[str(h)] = int(s.bases[player].hp), int(s.bases[1 - player].hp)
    hpu["T"], hpo["T"] = int(s.bases[player].hp), int(s.bases[1 - player].hp)
    # 时间线「末值保持」补齐到 tmax（固定视界的求和/差分不会越界，语义 = 终局后不再变化）
    us = np.full(int(tmax), int(us_l[-1]), np.int16)
    m = min(int(tmax), len(us_l))
    us[:m] = np.asarray(us_l[:m], np.int16)
    out = dict(us=us, nr=int(nr), applied=applied, cast=int(cast),
               us_h={h: int(hpu[h]) for h in HZ}, op_h={h: int(hpo[h]) for h in HZ})
    for nm, lst in (("v", v_l), ("o", o_l), ("a", a_l), ("dens", d_l)):
        arr = np.zeros(KC, np.int16)
        arr[:len(lst)] = np.asarray(lst, np.int16)
        out[nm] = arr
    return out


# ══════════════════════════════════════════════════════════════════════════
# 6. worker
# ══════════════════════════════════════════════════════════════════════════
_W: dict = {"plans": {}, "st": {}}


def cast_round_probe(st, player: int, cell, rng_state: int, gap: int = GAP,
                     wait_max: int = WAIT_MAX) -> int:
    """A3 的「什么时候能放闪电」探针（<= 20 回合的短模拟，不是完整 rollout）。

    前 `t` 回合与 A3 的 rollout **逐位相同**（同 rng_state、同一个建塔 op、此后双方 HOLD）
    => 返回的 `t` 就是 A3 里闪电真正生效的回合；拿不到 => −1（该 (dp,格,流) 跳过 A3/A2B）。
    """
    s = st.clone()
    s._g.set_rng_state(int(rng_state))
    s._cache.clear()
    before = (len(s.towers), int(s.coins[player]))
    s.apply_operation_list(player, [_op(OP_BUILD, int(cell[0]), int(cell[1]))])
    if (len(s.towers), int(s.coins[player])) == before:
        return -1
    for t in range(0, int(wait_max) + 1):
        if t >= int(gap) and int(s.coins[player]) >= LIGHT_COST and \
                int(s.weapon_cooldowns[player, 1]) == 0 and \
                s.can_apply_operation(player, _op(OP_LIGHT, int(cell[0]), int(cell[1]))):
            return int(t)
        if s.terminal:
            break
        s.advance_round()
    return -1


def _w_init(plans_light: list) -> None:
    """子进程初始化：先 `rng_engine.enable()`（必须早于第一次建局），再在真局面上断言一次。"""
    bootstrap_rng(verbose=False)
    from my_ai.az_intent import rng_engine
    if not rng_engine.available():
        raise RuntimeError("[worker] rng_engine 不可用（native_game 不是 rng_build 变体）")
    _W["plans"] = {p["dp_id"]: p for p in plans_light}
    _W["st"] = {}
    if plans_light:
        st0 = _w_state(plans_light[0]["dp_id"])
        if not rng_engine.available(st0):
            raise RuntimeError("[worker] 局面上拿不到 consume_rng")


def _w_state(dp_id: str):
    got = _W["st"].get(dp_id)
    if got is None:
        seed, rest = dp_id[1:].split("r")
        rnd, pl = rest.split("p")
        got = Replayer(int(seed), verbose=False).state_at_decision(int(rnd), int(pl))
        _W["st"][dp_id] = got
    return got


def _w_task(task: tuple) -> dict:
    """一个任务：`ci < 0` => 只跑 A0（按 dp x 流，全格共用）；否则跑该格的 2 或 6 个臂。"""
    dp_id, ci, k = task
    ci, k = int(ci), int(k)
    p = _W["plans"][dp_id]
    st = _w_state(dp_id)
    player = int(p["player"])
    rs = derive_rng_state(dp_id, k)      # CRN：同 dp 的所有格/所有臂共用同一条流
    out = dict(dp_id=dp_id, ci=ci, k=k, t3=-1)
    if ci < 0:
        out["A0"] = rollout_arm(st, player, None, "A0", rs)
        return out
    cell = (int(p["cell"][ci][0]), int(p["cell"][ci][1]))
    out["A1"] = rollout_arm(st, player, cell, "A1", rs)
    if not int(p.get("light", 0)):
        return out
    out["A2"] = rollout_arm(st, player, cell, "A2", rs, t_cast=0)
    out["A3P"] = rollout_arm(st, player, cell, "A3P", rs, t_cast=0)
    t3 = cast_round_probe(st, player, cell, rs)
    out["t3"] = int(t3)
    if t3 >= 0:
        out["A3"] = rollout_arm(st, player, cell, "A3", rs, t_cast=t3)
        out["A2B"] = rollout_arm(st, player, cell, "A2B", rs, t_cast=t3)
    return out


def _dispatch(tasks: list, pool, workers: int) -> dict:
    res: dict = {}
    if pool is None:
        for t in tasks:
            r = _w_task(t)
            res[(r["dp_id"], r["ci"], r["k"])] = r
        return res
    chunk = max(1, len(tasks) // (workers * 8))
    for r in pool.imap_unordered(_w_task, tasks, chunksize=chunk):
        res[(r["dp_id"], r["ci"], r["k"])] = r
    return res


# ══════════════════════════════════════════════════════════════════════════
# 7. 装配 + 落盘
# ══════════════════════════════════════════════════════════════════════════
def assemble(plans: list, results: dict, K: int) -> dict:
    N, C = len(plans), max(len(p["cell"]) for p in plans)
    Z: dict = {"usA0": np.zeros((N, K, TM), np.int16)}
    for arm in ARMS[1:]:
        Z[f"us{arm}"] = np.zeros((N, C, K, TM), np.int16)
    for a in ("v", "o", "a", "dens"):
        Z[f"{a}A0"] = np.zeros((N, K, KC), np.int16)
        for arm in ARMS[1:]:
            Z[f"{a}{arm}"] = np.zeros((N, C, K, KC), np.int16)
    for a in ("nr", "appl", "cast"):
        Z[f"{a}A0"] = np.full((N, K), -1, np.int16)
        for arm in ARMS[1:]:
            Z[f"{a}{arm}"] = np.full((N, C, K), -1, np.int16)
    for zz in ("us", "op"):
        for arm in ARMS:
            for h in HZ:
                shp = (N, K) if arm == "A0" else (N, C, K)
                Z[f"{zz}{h}_{arm}"] = np.zeros(shp, np.int16)
    for i, p in enumerate(plans):
        dp_id = p["dp_id"]
        for k in range(K):
            a0 = results[(dp_id, -1, k)]["A0"]
            Z["usA0"][i, k] = a0["us"]
            Z["nrA0"][i, k] = a0["nr"]
            for nm in ("v", "o", "a", "dens"):
                Z[f"{nm}A0"][i, k] = a0[nm]
            for zz in ("us", "op"):
                for h in HZ:
                    Z[f"{zz}{h}_A0"][i, k] = a0[f"{zz}_h"][h]
            for ci in range(len(p["cell"])):
                r = results[(dp_id, ci, k)]
                for arm in ARMS[1:]:
                    if arm not in r:
                        continue
                    v = r[arm]
                    Z[f"us{arm}"][i, ci, k] = v["us"]
                    Z[f"nr{arm}"][i, ci, k] = v["nr"]
                    Z[f"appl{arm}"][i, ci, k] = -1 if v["applied"] is None \
                        else int(bool(v["applied"]))
                    Z[f"cast{arm}"][i, ci, k] = v["cast"]
                    for nm in ("v", "o", "a", "dens"):
                        Z[f"{nm}{arm}"][i, ci, k] = v[nm]
                    for zz in ("us", "op"):
                        for h in HZ:
                            Z[f"{zz}{h}_{arm}"][i, ci, k] = v[f"{zz}_h"][h]
    Z["dp_id"] = np.asarray([p["dp_id"] for p in plans], dtype="<U28")
    Z["seed"] = np.asarray([p["seed"] for p in plans], np.int64)
    Z["round"] = np.asarray([p["round"] for p in plans], np.int16)
    Z["player"] = np.asarray([p["player"] for p in plans], np.int8)
    Z["pool"] = np.asarray([p["pool"] for p in plans], dtype="<U8")
    Z["coins"] = np.asarray([p["coins"] for p in plans], np.int16)
    Z["build_cost"] = np.asarray([p["build_cost"] for p in plans], np.int16)
    Z["cd_light"] = np.asarray([p["cd_light"] for p in plans], np.int16)
    Z["towers"] = np.asarray([p["towers"] for p in plans], np.int8)
    Z["ants"] = np.asarray([p["ants"] for p in plans], np.int8)
    Z["hp_start"] = np.asarray([p["hp_start"] for p in plans], np.int16)
    Z["n_legal"] = np.asarray([p["n_legal"] for p in plans], np.int16)
    Z["n_cell_bad"] = np.asarray([int(p.get("n_cell_bad", 0)) for p in plans], np.int16)
    Z["light"] = np.asarray([int(p.get("light", 0)) for p in plans], np.int8)
    Z["n_hold"] = np.asarray([int(p.get("n_hold", 0)) for p in plans], np.int16)
    Z["cnt"] = np.asarray([len(p["cell"]) for p in plans], np.int16)
    cell = np.full((N, C, 2), -1, np.int16)
    pos = np.full((N, C), np.nan, np.float32)
    is_top = np.zeros((N, C), bool)
    light_ok = np.ones((N, C), bool)
    for i, p in enumerate(plans):
        for j, c in enumerate(p["cell"]):
            cell[i, j] = (int(c["x"]), int(c["y"]))
            pos[i, j] = float(c["pos"])
            is_top[i, j] = bool(c["is_top"])
            light_ok[i, j] = bool(c["light_ok"])
    Z["cell"], Z["pos"], Z["is_top"], Z["light_ok"] = cell, pos, is_top, light_ok
    return Z


# ══════════════════════════════════════════════════════════════════════════
# 8. 分析：四个读数
# ══════════════════════════════════════════════════════════════════════════
def _kills_parts(v, o, a, upto: int, official: bool = False) -> np.ndarray:
    """`(..., KC)` 三分量 -> 击杀数；`official=True` 复现官方逐回合 clamp 口径。"""
    v = v[..., :upto].astype(np.int64)
    o = o[..., :upto].astype(np.int64)
    a = a[..., :upto].astype(np.int64)
    if official:
        return np.maximum(0, v - o - a).sum(axis=-1)
    return np.maximum(0, v.sum(axis=-1) - o.sum(axis=-1) - a.sum(axis=-1))


def analyze(args) -> int:
    out = Path(args.out)
    npz = Path(args.npz) if getattr(args, "npz", None) else Path(str(out) + ".npz")
    z = np.load(npz, allow_pickle=False)
    Z = {k: z[k] for k in z.files}
    N, C, K, T = Z["usA1"].shape
    cnt = Z["cnt"].astype(int)
    valid = np.arange(C)[None, :] < cnt[:, None]
    NV3 = ~np.broadcast_to(valid[:, :, None], (N, C, K))   # 无效格掩码（3 维，可直接索引）
    dp_ids = [str(s) for s in Z["dp_id"]]
    pool = [str(s) for s in Z["pool"]]
    is_light = Z["light"].astype(bool)
    L: list = []
    W = L.append
    J: dict = {}

    def hr(t, ch="="):
        W("")
        W(ch * 122)
        W(f"=== {t} ===")
        W(ch * 122)

    nr = {a: (Z[f"nr{a}"].astype(int) if a != "A0" else Z["nrA0"].astype(int)[:, None, :])
          for a in ARMS}
    us_h = {a: {h: Z[f"us{h}_{a}"].astype(np.int32) for h in HZ} for a in ARMS}
    op_h = {a: {h: Z[f"op{h}_{a}"].astype(np.int32) for h in HZ} for a in ARMS}
    cast3 = Z["castA3"].astype(int)
    has3 = (cast3 >= 0) & valid[:, :, None]
    has3p = (Z["castA3P"].astype(int) >= 0) & valid[:, :, None]
    hasA2 = (Z["castA2"].astype(int) >= 0) & valid[:, :, None]

    W("#" * 122)
    W("# 建塔位置的「阻止 vs 延迟」分解 + 「塔 x 闪电」协同 —— 自动生成，勿手改")
    W("# 结论见 docs/tower_lightning_synergy_20261115.md")
    W("#" * 122)
    W(f"# npz={npz}  dp={N}  格/决策<={C}  K={K}  臂={len(ARMS)}  时间线={T} 回合  曲线={KC}")
    W("# 臂：" + "；".join(ARM_LABEL[a] for a in ARMS))
    W("# 配对：同 dp 的**所有格与所有臂共用同一条 RNG 流**（CRN）；Δ 一律是同一条流上的差。")

    # ══════════════════════════════════════════════════════════════════════
    hr("0 规模 / 可行性 / 选择偏差 / 关键口径事实（先看这一节，它决定后面怎么读）")
    # ══════════════════════════════════════════════════════════════════════
    sp = Path(str(out) + ".summary.json")
    if sp.exists():
        s = json.loads(sp.read_text(encoding="utf-8"))
        W(f"  墙钟 {s.get('secs')}s（plan {s.get('plan_secs')}s + dispatch "
          f"{s.get('dispatch_secs')}s，{s.get('workers')} workers）  "
          f"rollout≈{s.get('n_rollouts')}  每条 {s.get('ms_per_roll')} ms")
        sel = s.get("selection") or {}
        if sel:
            W(f"  选择：全库决策点 {sel.get('n_rows')} -> 可用 {sel.get('n_base')}"
              f"（建塔合法 ∧ 双方血>=15）-> light 池 {sel.get('n_light_pool')}")
            W("  **代表性池无偏性自检**（coins p10/p50/p90）：plain "
              f"{['%.0f' % x for x in sel.get('coins_plain', [])]}  vs 全部建塔合法点 "
              f"{['%.0f' % x for x in sel.get('coins_base', [])]}  vs 全库 "
              f"{['%.0f' % x for x in sel.get('coins_all', [])]}  vs light "
              f"{['%.0f' % x for x in sel.get('coins_light', [])]}")
    W(f"  dp {N} 个（{len(set(int(x) for x in Z['seed']))} 局）：plain "
      f"{sum(1 for x in pool if x == 'plain')} 个 + light "
      f"{sum(1 for x in pool if x == 'light')} 个；格 {int(valid.sum())} 个")
    W(f"  回合区间 [{Z['round'].min()}, {Z['round'].max()}]  金币 "
      f"[{Z['coins'].min()}, {Z['coins'].max()}]  己方塔数 "
      f"{dict(zip(*np.unique(Z['towers'], return_counts=True)))}  建塔成本 "
      f"{dict(zip(*np.unique(Z['build_cost'], return_counts=True)))}")
    W("")
    W("  **各臂有效率（synergy_skipped 的诚实交代）**：")
    denom = int(valid.sum() * K)
    for nm, m in (("A2  闪电@t=0", hasA2), ("A3' bundle 建塔+闪电", has3p),
                  ("A3  建塔->等<=20 回合放", has3)):
        W(f"    {nm:<24} 有效 {int(m.sum()):>6} / {denom} = {m.sum() / max(1, denom) * 100:>5.1f}%"
          f"   **跳过率 {100 - m.sum() / max(1, denom) * 100:.1f}%**")
    if is_light.any():
        W(f"    只看 light dp（{int(is_light.sum())} 个）：A2 {hasA2[is_light].mean() * 100:.0f}%"
          f" / A3' {has3p[is_light].mean() * 100:.0f}% / A3 {has3[is_light].mean() * 100:.0f}%")
    if has3.any():
        cc = cast3[has3]
        W(f"    A3 实际放闪电的回合：中位 {int(np.median(cc))}  p90 {int(np.percentile(cc, 90))}"
          f"  max {int(cc.max())}（=2 的占 {float(np.mean(cc == 2)) * 100:.0f}%）")
    W(f"  落子/落点自检：建塔未生效或闪电落点非法的 (dp,格) = {int(Z['n_cell_bad'].sum())}"
      f"/{int(valid.sum())}")
    hp_us0_T = us_h["A0"]["T"]
    W("")
    W("  **口径事实 1**：本游戏「终局」= 某一方基地血到 0（`game.cpp:1780`；或到 512 回合）=>")
    W("     `hp_us@终局 == 0` **当且仅当「我死了」**。本批 A0 里我死的比例 "
      f"**{float(np.mean(hp_us0_T == 0)) * 100:.1f}%**，敌死 "
      f"{float(np.mean(op_h['A0']['T'] == 0)) * 100:.1f}%。")
    W("     => 终局口径真正的价值载体是 `hp_diff@终局 = hp_us − hp_opp`（我死时敌方还剩多少血，")
    W("        取负）与 `n_rounds`（活了多少回合）；单看 `hp_us@终局` 是 0/正 的稀疏变量。")
    W("  **口径事实 2**：基地血只由到达改变（`ant_arrive` 无条件 `set_hp(-1)`），另外「金币破产」")
    W("     也会直接扣血 => `N_arr(t) = hp_start − hp_us(t)` 就是到达时间线（含极少量破产扣血，各臂同偏）。")
    J["meta"] = dict(n_dp=N, n_cell=int(valid.sum()), K=K,
                     frac_i_die=float(np.mean(hp_us0_T == 0)),
                     frac_they_die=float(np.mean(op_h["A0"]["T"] == 0)),
                     eff=dict(A2=float(hasA2.mean()), A3p=float(has3p.mean()),
                              A3=float(has3.mean())),
                     dp=[dict(dp_id=dp_ids[i], pool=pool[i], seed=int(Z["seed"][i]),
                              round=int(Z["round"][i]), player=int(Z["player"][i]),
                              coins=int(Z["coins"][i]), cost=int(Z["build_cost"][i]),
                              towers=int(Z["towers"][i]), light=bool(is_light[i]),
                              n_hold=int(Z["n_hold"][i])) for i in range(N)])

    def _d(arm: str, h: str) -> np.ndarray:
        d = (us_h[arm][h] - us_h["A0"][h][:, None, :]).astype(np.float64)
        d[NV3] = np.nan
        return d

    def _ddiff(arm: str, h: str) -> np.ndarray:
        u = us_h[arm][h] - us_h["A0"][h][:, None, :]
        o = op_h[arm][h] - op_h["A0"][h][:, None, :]
        d = (u - o).astype(np.float64)
        d[NV3] = np.nan
        return d

    def _dnr(arm: str) -> np.ndarray:
        d = (nr[arm] - nr["A0"]).astype(np.float64)
        d[NV3] = np.nan
        return d

    def _per_dp(M: np.ndarray) -> dict:
        o = {}
        for i in range(N):
            v = np.nanmean(M[i, :int(cnt[i])], axis=0)
            if np.isfinite(v).any():
                o[i] = v
        return o

    # ══════════════════════════════════════════════════════════════════════
    hr("1【读数 1】瞬态 vs 持久：A1 的跨格 rho(d@32, d@终局) + 终局口径稳定性")
    # ══════════════════════════════════════════════════════════════════════
    d16, d32, d64 = _d("A1", "16"), _d("A1", "32"), _d("A1", "64")
    dT, dTd, dnr = _d("A1", "T"), _ddiff("A1", "T"), _dnr("A1")
    W("  `Δ@H = hp_us(A1)@H − hp_us(HOLD)@H`（同一条流；正 = 塔让我方少挨到达）")
    W("  `Δhp_diff@T = Δ(hp_us − hp_opp)@终局`；`Δn_rounds` = 塔让我多活几回合")

    def _xrho(A: np.ndarray, B: np.ndarray) -> list:
        o = []
        for i in range(N):
            c = int(cnt[i])
            a = np.nanmean(A[i, :c], axis=1)
            b = np.nanmean(B[i, :c], axis=1)
            o.append(spearman(a, b) if np.isfinite(a).all() and np.isfinite(b).all()
                     else float("nan"))
        return o

    rho_T, rho_Td, rho_nr, rho_64 = (_xrho(d32, dT), _xrho(d32, dTd),
                                     _xrho(d32, dnr), _xrho(d32, d64))
    W("")
    W(f"{'dp_id':<20}{'池':>6}{'格':>3}{'E[d@16]':>9}{'E[d@32]':>9}{'E[d@64]':>9}"
      f"{'E[d@T]':>9}{'E[ddiffT]':>10}{'E[dnr]':>8}{'rho(32,T)':>10}{'rho(32,dT)':>11}")
    for i in range(N):
        c = int(cnt[i])
        W(f"{dp_ids[i]:<20}{pool[i]:>6}{c:>3}"
          f"{_sgn(_med(np.nanmean(d16[i, :c], axis=1))):>9}"
          f"{_sgn(_med(np.nanmean(d32[i, :c], axis=1))):>9}"
          f"{_sgn(_med(np.nanmean(d64[i, :c], axis=1))):>9}"
          f"{_sgn(_med(np.nanmean(dT[i, :c], axis=1))):>9}"
          f"{_sgn(_med(np.nanmean(dTd[i, :c], axis=1))):>10}"
          f"{_sgn(_med(np.nanmean(dnr[i, :c], axis=1))):>8}"
          f"{_sgn(rho_T[i], 3):>10}{_sgn(rho_Td[i], 3):>11}")
    W("")
    W(f"  **rho(d@32, d@终局) 中位 = {_med(rho_T):+.3f}**（均值 {_mean(rho_T):+.3f}，"
      f"n={len([x for x in rho_T if x == x])}，>0 占 "
      f"{np.mean([x > 0 for x in rho_T if x == x]) * 100:.0f}%）")
    W(f"  参考：rho(d@32, d@64) {_med(rho_64):+.3f} ｜ rho(d@32, dhp_diff@T) {_med(rho_Td):+.3f}"
      f" ｜ rho(d@32, dn_rounds) {_med(rho_nr):+.3f}")
    if is_light.any() and (~is_light).any():
        ip = [x for x, l in zip(rho_T, is_light) if not l and x == x]
        il = [x for x, l in zip(rho_T, is_light) if l and x == x]
        W(f"  分池：plain {_med(ip):+.3f}（n={len(ip)}） vs light {_med(il):+.3f}（n={len(il)}）"
          " => 若两者差很多，说明「ρ 小」部分来自 dp 选择")
    sh = {}
    for nm, M in (("us@32", d32), ("us@T", dT), ("diff@T", dTd), ("n_rounds", dnr)):
        sh[nm] = [_split_rho(np.nan_to_num(M[i, :int(cnt[i])], nan=0.0), seed=i)["rho_mean"]
                  for i in range(N)]
    W("")
    W("  **标签稳定性**（split-half rho：50 次随机 16/16 流划分，跨 8 格排序）——")
    W("  这一栏保证「终局不稳」不是分析噪声：")
    W(f"{'口径':<16}{'split-half rho 中位':>20}{'均值':>9}{'>=0.4 的 dp 占比':>18}")
    for nm in ("us@32", "us@T", "diff@T", "n_rounds"):
        W(f"{nm:<16}{_med(sh[nm]):>+20.3f}{_mean(sh[nm]):>+9.3f}"
          f"{np.mean([x >= 0.4 for x in sh[nm] if x == x]) * 100:>17.0f}%")
    W("")
    W("  **Δ 的均值与 CI**（按流 = 每 dp 逐流 SE 汇总；按 dp = 各 dp 均值做 t 检验）：")
    cont = {}
    for nm, M in (("Δhp_us@32", d32), ("Δhp_us@终局", dT), ("Δhp_diff@终局", dTd),
                  ("Δn_rounds", dnr)):
        c = _contrast(_per_dp(M))
        cont[nm] = c
        W(f"    {nm:<16}{_ci_s(c, 'stream')}（按流）{_ci_s(c, 'dp'):>26}（按 dp）"
          f"  p_dp={_f(c['p_dp'], 4)}{_mark(c['p_dp'])}")
    W("  （`Δhp_us@终局` 在我死的那些流上恒 = 0 => 它主要量「赢得更宽的频率」，不是血量多少）")
    J["r1"] = dict(rho_32_T=_med(rho_T), rho_32_T_per_dp=[float(x) for x in rho_T],
                   rho_32_Td=_med(rho_Td), rho_32_nr=_med(rho_nr), rho_32_64=_med(rho_64),
                   split_half={k: _med(v) for k, v in sh.items()},
                   split_half_per_dp={k: [float(x) for x in v] for k, v in sh.items()},
                   contrasts={k: v for k, v in cont.items()})

    # ══════════════════════════════════════════════════════════════════════
    hr("2【读数 2】阻止 vs 延迟：prevented（蚂蚁次） vs delayed_area（蚂蚁·回合）")
    # ══════════════════════════════════════════════════════════════════════
    W("  到达曲线 `N_arr(t) = hp_start − hp_us(t)`（精确，见 §0 事实 2）：")
    W("    * `prevented  = N_arr_HOLD(H*) − N_arr_A1(H*)`  <- 到 H* 为止一共少到几次")
    W("    * `delayed_area = Σ_{t<=H*} [N_arr_HOLD(t) − N_arr_A1(t)]`  <- 蚂蚁·回合")
    W("    * `H* = min(n_rounds_HOLD, n_rounds_A1)`（两条流都还活着的最长公共窗口）")
    W("  读法：**纯延迟** => area >> 0 但 prevented ≈ 0（曲线是鼓包，最后追平）；")
    W("        **真阻止** => prevented > 0 且随 H* 不衰减。")
    usA0 = Z["usA0"].astype(np.int32)
    usA1 = Z["usA1"].astype(np.int32)
    nrA0, nrA1 = Z["nrA0"].astype(int), Z["nrA1"].astype(int)

    def _curve_rows(cap: int) -> dict:
        prev, area, hlen = [], [], []
        for i in range(N):
            for j in range(int(cnt[i])):
                for k in range(K):
                    h_ = min(int(nrA0[i, k]), int(nrA1[i, j, k]))
                    if cap:
                        h_ = min(h_, int(cap))
                    if h_ <= 0:
                        continue
                    a0 = usA0[i, k, 0] - usA0[i, k, :h_ + 1]
                    a1 = usA1[i, j, k, 0] - usA1[i, j, k, :h_ + 1]
                    prev.append(float(a0[-1] - a1[-1]))
                    area.append(float((a0 - a1).sum()))
                    hlen.append(float(h_))
        p, ar, hl = np.asarray(prev), np.asarray(area), np.asarray(hlen)
        if not p.size:
            return dict(n=0)
        return dict(n=int(p.size), prevented_mean=float(p.mean()),
                    prevented_med=float(np.median(p)), prevented_pos=float(np.mean(p > 0)),
                    area_mean=float(ar.mean()), area_med=float(np.median(ar)),
                    area_rate=float((ar / hl).mean()),
                    ratio=float(p.mean() / ar.mean()) if ar.mean() else float("nan"),
                    h_mean=float(hl.mean()))

    W("")
    W(f"{'窗口':<14}{'prevented 均值':>15}{'中位':>8}{'>0 占比':>9}{'area 均值':>12}"
      f"{'中位':>8}{'area/H*':>9}{'prevented/area':>16}")
    rows2 = {}
    for nm, cap in (("H* (公共)", 0), ("H <= 32", 32), ("H <= 64", 64)):
        r = _curve_rows(cap)
        rows2[nm] = r
        if not r.get("n"):
            continue
        W(f"{nm:<14}{r['prevented_mean']:>+15.3f}{r['prevented_med']:>+8.2f}"
          f"{r['prevented_pos'] * 100:>8.0f}%{r['area_mean']:>+12.2f}{r['area_med']:>+8.2f}"
          f"{r['area_rate']:>+9.3f}{r['ratio']:>+16.4f}")
    W("")
    W("  **收敛曲线**（prevented 随 H 会不会衰减 => 「只是晚了」还是「真的不来了」）：")
    W(f"{'H':>5}{'prevented 均值':>15}{'中位':>8}{'area 均值':>11}{'area/H':>8}{'vs H=64':>9}")
    curve, base_p = {}, None
    for hcap in (8, 16, 32, 48, 64, 96, 128, 192):
        r = _curve_rows(hcap)
        if not r.get("n"):
            continue
        if hcap == 64:
            base_p = r["prevented_mean"]
        curve[str(hcap)] = r
        W(f"{hcap:>5}{r['prevented_mean']:>+15.3f}{r['prevented_med']:>+8.2f}"
          f"{r['area_mean']:>+11.2f}{r['area_rate']:>+8.3f}"
          f"{(r['prevented_mean'] / base_p * 100 if base_p else float('nan')):>8.0f}%")
    J["r2"] = dict(rows=rows2, curve=curve)

    # ══════════════════════════════════════════════════════════════════════
    hr("2b【协同的必要条件】塔让场上敌方蚂蚁更密吗（`n_ants_opp`）")
    # ══════════════════════════════════════════════════════════════════════
    W("  用户的机制链：「塔拖住蚂蚁 => 场上敌方蚂蚁变多 => 一发 AoE 杀更多」。")
    W("  这里直接量密度曲线 `n_ants_opp(t)`（逐回合，前 48 回合）在 A1 与 A0 之间的差。")
    W("  `density_gain = mean_t [n_ants(A1) − n_ants(A0)]`（同流配对；正 = 塔让场上更密）")
    dens = {a: Z[f"dens{a}"].astype(np.float64) for a in ARMS}
    gain = {}
    W("")
    W(f"{'窗口':<12}{'density_gain':>14}{'按流 95%CI':>26}{'按 dp 95%CI':>26}{'p_dp':>9}")
    for nm, sl in (("[0,8)", slice(0, 8)), ("[8,16)", slice(8, 16)),
                   ("[16,32)", slice(16, 32)), ("[0,48)", slice(0, 48))):
        M = dens["A1"][..., sl].mean(axis=-1) - dens["A0"][:, None, ..., sl].mean(axis=-1)
        M = np.asarray(M, np.float64)
        M[NV3] = np.nan
        c = _contrast(_per_dp(M))
        gain[nm] = c
        W(f"{nm:<12}{_sgn(c['mean'], 3):>14}{_ci_s(c, 'stream', 3):>26}"
          f"{_ci_s(c, 'dp', 3):>26}{_f(c['p_dp'], 4) + _mark(c['p_dp']):>9}")
    W("")
    W("  **各臂的密度轨迹**（前 48 回合分 6 段；只在 light dp 上有闪电臂）：")
    segs6 = [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48)]
    W(f"{'臂':<26}" + "".join(f"{('[%d,%d)' % s):>9}" for s in segs6))
    dens_arm = {}
    for a in ARMS:
        arr = dens[a]
        if a == "A0":
            base = arr[is_light] if is_light.any() else arr
            prof = [float(np.nanmean(base[..., s:e])) for s, e in segs6]
        else:
            tmp = np.where(np.broadcast_to(valid[:, :, None, None], arr.shape), arr,
                           np.nan)
            prof = [float(np.nanmean(tmp[is_light][..., s:e])) if is_light.any()
                    else float("nan") for s, e in segs6]
        dens_arm[a] = prof
        W(f"{ARM_LABEL[a]:<26}" + "".join(f"{x:>9.2f}" for x in prof))
    J["density"] = dict(gain=gain, by_arm=dens_arm)
    J["r_density"] = gain["[0,48)"]

    # ══════════════════════════════════════════════════════════════════════
    hr("3【读数 3·核心】协同：interaction = [V(A)-V(A1)] − [V(A2)-V(A0)]")
    # ══════════════════════════════════════════════════════════════════════
    W("  同一 dp、同一格、同一条流上配对 => 交互项里的共用噪声（含 HOLD 基线）全部抵消。")
    W("    * `A3'`（同回合 bundle）= **主口径**：闪电时点与 A2 完全相同 => 唯一差别是「有没有塔」；")
    W("    * `A3`（建塔 -> 等 t3 回合放）= 规格主臂：塔有 t3 回合拖住蚂蚁（但闪电时点不同）；")
    W("    * `A2B`（不建塔，但在 t3 放）= 把时点剥掉：`[V(A3)-V(A2B)]` 是纯塔效应。")
    W("  `interaction > 0` => 有塔时闪电更值钱 => **「塔拖住蚂蚁 -> 闪电杀更多」成立**。")
    METRICS = (("Δhp_us@终局", {a: us_h[a]["T"] for a in ARMS}),
               ("Δhp_diff@终局", {a: us_h[a]["T"] - op_h[a]["T"] for a in ARMS}),
               ("Δn_rounds", {a: nr[a] for a in ARMS}))
    J["r3"] = {}

    def _bc0(a):
        """把 A0 的 `(N,K)` 广播成 `(N,1,K)`（`(N,1,K)` 原样返回）。"""
        return a[:, None, :] if np.ndim(a) == 2 else a

    # 三个 estimand（都用 4 项差，配对后共用噪声抵消）
    EST = (
        ("A3'", lambda x: (x["A3P"] - x["A1"]) - (x["A2"] - _bc0(x["A0"])), has3p),
        ("A3", lambda x: (x["A3"] - x["A1"]) - (x["A2"] - _bc0(x["A0"])), has3),
        ("matched", lambda x: (x["A3"] - x["A2B"]) - (x["A1"] - _bc0(x["A0"])), has3),
    )
    W("")
    W(f"{'价值口径':<16}{'交互臂':<9}{'均值':>9}{'按流 95%CI':>26}{'按 dp 95%CI':>26}"
      f"{'p_dp':>9}{'同号':>6}{'ndp':>5}")
    for nm, x in METRICS:
        for tag, fn, mk in EST:
            out_ = np.asarray(fn(x), np.float64)
            out_[NV3] = np.nan
            out_[~mk] = np.nan
            c = _contrast(_per_dp(out_))
            J["r3"][f"{nm}|{tag}"] = c
            W(f"{nm:<16}{tag:<7}{_sgn(c['mean']):>9}{_ci_s(c, 'stream'):>26}"
              f"{_ci_s(c, 'dp'):>26}{_f(c['p_dp'], 4) + _mark(c['p_dp']):>9}"
              f"{c['frac_pos'] * 100:>5.0f}%{c['n_dp']:>5}")
    W("")
    W("  ── 3b 击杀口径（`击杀 = 消失 − 老死 − 到达`；三量分开累计 => 不受逐回合 clamp 影响）──")
    kraw = {a: _kills_parts(Z[f"v{a}"], Z[f"o{a}"], Z[f"a{a}"], KC) for a in ARMS}
    koff = {a: _kills_parts(Z[f"v{a}"], Z[f"o{a}"], Z[f"a{a}"], KC, official=True) for a in ARMS}
    kk = {}
    for a in ARMS:
        arr = np.asarray(kraw[a], np.float64)
        if arr.ndim == 2:
            arr = arr[:, None, :]
        arr = np.broadcast_to(arr, (N, C, K)).copy()
        arr[NV3] = np.nan
        kk[a] = arr
    W(f"  规模自检：前 {KC} 回合击杀（A0）= {float(np.nanmean(kk['A0'])):.2f} 只/流；官方 clamp 口径 = "
      f"{float(np.nanmean(koff['A0'])):.2f}（clamp 少算 "
      f"{float(np.nanmean(kk['A0'])) - float(np.nanmean(koff['A0'])):.2f} 只/流）")
    for tag, fn, mk in EST:
        M = np.asarray(fn(kk), np.float64)
        M[NV3] = np.nan
        M[~mk] = np.nan
        c = _contrast(_per_dp(M))
        J["r3"][f"kills|{tag}"] = c
        W(f"  **击杀交互（{tag}）= {_sgn(c['mean'], 3)} 只**：按流 {_ci_s(c, 'stream', 3)}；"
          f"按 dp {_ci_s(c, 'dp', 3)}，p_dp={_f(c['p_dp'], 4)}{_mark(c['p_dp'])}，"
          f"同号 {c['frac_pos'] * 100:.0f}%")
    W("")
    W("  ── 3c **每次闪电的击杀数**：有塔 vs 无塔（都取「闪电生效后 15 回合」窗口）──")
    W("  窗口内击杀 = 该臂在 `[cast, cast+15)` 的击杀 − 同一流上**无闪电臂在同一窗口**的击杀。")

    def _cs(arm: str) -> np.ndarray:
        arr = (Z[f"v{arm}"].astype(np.int64) - Z[f"o{arm}"].astype(np.int64)
               - Z[f"a{arm}"].astype(np.int64))
        return np.cumsum(arr, axis=-1)

    def _winsum(cs_arr, t0, t1) -> np.ndarray:
        hi = np.take_along_axis(cs_arr, np.minimum(np.asarray(t1), KC - 1)[..., None], -1)[..., 0]
        lo = np.take_along_axis(cs_arr, np.maximum(np.asarray(t0) - 1, 0)[..., None], -1)[..., 0]
        return hi - np.where(np.asarray(t0) >= 1, lo, 0)

    csA0 = np.broadcast_to(_cs("A0")[:, None], (N, C, K, KC))
    zero = np.zeros((N, C, K), int)
    w15 = np.full((N, C, K), 15, int)
    pl_k = {}
    for tag, arm, mask, off, base in (("A2", "A2", hasA2, zero, "A0"),
                                      ("A3'", "A3P", has3p, zero, "A1"),
                                      ("A3", "A3", has3, np.where(has3, cast3, 0), "A1")):
        t0, t1 = off, off + 15
        b = csA0 if base == "A0" else _cs(base)
        kk_ = np.maximum(0, _winsum(_cs(arm), t0, t1) - _winsum(b, t0, t1)).astype(np.float64)
        kk_[~mask] = np.nan
        kk_[NV3] = np.nan
        pl_k[tag] = kk_
        c = _contrast({i: kk_[i][np.isfinite(kk_[i])] for i in range(N)
                       if np.isfinite(kk_[i]).any()})
        J["r3"][f"kills_per_light|{tag}"] = c
        W(f"    {tag:<4} 每次闪电多杀 **{float(np.nanmean(kk_)):+.3f} 只**"
          f"（按 dp {_ci_s(c, 'dp', 3)}，p_dp={_f(c['p_dp'], 4)}{_mark(c['p_dp'])}）")
    for a_, b_ in (("A3'", "A2"), ("A3", "A3'")):
        dk = pl_k[a_] - pl_k[b_]
        c = _contrast({i: dk[i][np.isfinite(dk[i])] for i in range(N)
                       if np.isfinite(dk[i]).any()})
        J["r3"][f"kills_per_light|{a_}-{b_}"] = c
        W(f"    **差（{a_} − {b_}）= {float(np.nanmean(dk)):+.3f} 只/闪电**"
          f"（按 dp {_ci_s(c, 'dp', 3)}，p_dp={_f(c['p_dp'], 4)}{_mark(c['p_dp'])}）")
    W("")
    W("  ── 3d 机制自检：闪电风暴真的在起作用吗（逐回合击杀差 A2 − A0，与 3c 同一口径）──")
    diff2 = (_cs("A2") - np.broadcast_to(_cs("A0")[:, None], (N, C, K, KC))).astype(np.float64)
    kd = diff2[:, :, :, :36]
    kd[np.broadcast_to(valid[:, :, None, None], kd.shape) == 0] = np.nan
    sgs = [(0, 6), (6, 12), (12, 18), (18, 24), (24, 30), (30, 36)]
    W("    **累计击杀差的逐回合增量**的分段均值: "
      + "  ".join(f"[{a},{b})={_sgn(float(np.nanmean(kd[:, :, :, a:b])))}" for a, b in sgs))
    W("    （`duration=15` => 前 2~3 段应 > 0、之后回到 ≈0；若一开始就 ≈0，说明落点附近没敌方蚂蚁）")
    J["r3"]["kill_by_round"] = [float(x) for x in np.nanmean(kd, axis=(0, 1, 2))]

    # ══════════════════════════════════════════════════════════════════════
    hr("4【读数 4】剂量 / 位置依赖：协同是不是依赖格子")
    # ══════════════════════════════════════════════════════════════════════
    Im = np.asarray((us_h["A3P"]["T"] - us_h["A1"]["T"])
                    - (us_h["A2"]["T"] - us_h["A0"]["T"][:, None, :]), np.float64)
    Im[NV3] = np.nan
    Im[~has3p] = np.nan
    is_top, pos = Z["is_top"], Z["pos"].astype(np.float64)
    J["r4"] = {}
    W("  a) 按**格来源**（posnet top-4 vs 均匀抽的 4 格），主口径 A3'：")
    W(f"{'分组':<14}{'n(dp,格)':>10}{'interaction':>14}{'按 dp 95%CI':>26}{'p_dp':>9}{'同号':>6}")
    grp = {}
    for nm, m in (("posnet-top", is_top & valid), ("均匀抽", (~is_top) & valid)):
        mats = {}
        for i in range(N):
            v = Im[i][m[i]]
            v = v[np.isfinite(v)]
            if v.size:
                mats[i] = v
        c = _contrast(mats)
        grp[nm] = mats
        J["r4"][nm] = c
        W(f"{nm:<14}{int(m.sum()):>10}{_sgn(c['mean']):>14}{_ci_s(c, 'dp'):>26}"
          f"{_f(c['p_dp'], 4) + _mark(c['p_dp']):>9}{c['frac_pos'] * 100:>5.0f}%")
    if grp.get("posnet-top") and grp.get("均匀抽"):
        dm = {i: np.asarray([grp["posnet-top"][i].mean() - grp["均匀抽"][i].mean()])
              for i in grp["posnet-top"] if i in grp["均匀抽"]}
        c = _contrast(dm)
        J["r4"]["top_minus_rand"] = c
        W(f"{'top - 均匀':<14}{'':>10}{_sgn(c['mean']):>14}{_ci_s(c, 'dp'):>26}"
          f"{_f(c['p_dp'], 4) + _mark(c['p_dp']):>9}{c['frac_pos'] * 100:>5.0f}%")
    rh = []
    for i in range(N):
        c_ = int(cnt[i])
        y = np.nanmean(Im[i, :c_], axis=1)
        if np.isfinite(y).sum() >= 4:
            rh.append(spearman(np.nan_to_num(pos[i, :c_], nan=0.0), np.nan_to_num(y, nan=0.0)))
    W(f"  b) 逐 dp 跨格 rho(posnet 分数, interaction) 中位 {_med(rh):+.3f}"
      f"（>0 占 {np.mean([x > 0 for x in rh if x == x]) * 100:.0f}%）")
    J["r4"]["rho_pos_interaction"] = _med(rh)
    W("  c) **外样本**：A 半流按 `Δhp_us@终局`（塔的价值）挑 top-2 / bot-2 格，B 半流上量 interaction")
    rng = np.random.default_rng(0x51E5)
    tops, bots, ds = [], [], []
    for i in range(N):
        c_ = int(cnt[i])
        if c_ < 4:
            continue
        h = K // 2
        for _ in range(20):
            p = rng.permutation(K)
            ia, ib = p[:h], p[h:]
            sel = np.nanmean(dT[i, :c_][:, ia], axis=1)
            ev = np.nanmean(Im[i, :c_][:, ib], axis=1)
            ok = np.isfinite(sel) & np.isfinite(ev)
            if ok.sum() < 4:
                continue
            order = np.argsort(-np.where(ok, sel, -np.inf))
            top = [j for j in order[:2] if ok[j]]
            bot = [j for j in order[::-1][:2] if ok[j]]
            if len(top) < 2 or len(bot) < 2:
                continue
            t_ = float(np.mean([ev[j] for j in top]))
            b_ = float(np.mean([ev[j] for j in bot]))
            tops.append(t_)
            bots.append(b_)
            ds.append(t_ - b_)
    if ds:
        W(f"    top-2（塔最值钱）{_mean(tops):+.3f} ｜ bot-2 {_mean(bots):+.3f} ｜ "
          f"**差 {_mean(ds):+.3f}**（bootstrap 95%CI [{_q(ds, 2.5):+.3f}, {_q(ds, 97.5):+.3f}]，"
          f"n={len(ds)}，>0 占 {np.mean([x > 0 for x in ds]) * 100:.0f}%）")
        J["r4"]["top2_minus_bot2"] = dict(mean=float(_mean(ds)), lo=_q(ds, 2.5),
                                          hi=_q(ds, 97.5),
                                          frac_pos=float(np.mean([x > 0 for x in ds])),
                                          n=len(ds))
    t3l = cast3[has3]
    if t3l.size and t3l.min() != t3l.max():
        W("  d) 剂量：A3 的放闪电回合 t3 与 interaction 的关系（t3 大 = 塔有更多时间拖住蚂蚁）")
        I3 = np.asarray((us_h["A3"]["T"] - us_h["A1"]["T"])
                        - (us_h["A2"]["T"] - us_h["A0"]["T"][:, None, :]), np.float64)
        I3[NV3] = np.nan
        I3[~has3] = np.nan
        W(f"{'t3':<10}{'n':>7}{'interaction(A3)':>18}")
        J["r4"]["by_t3"] = {}
        for lo, hi in ((2, 2), (3, 5), (6, 9), (10, 99)):
            m = (t3l >= lo) & (t3l <= hi)
            if not m.any():
                continue
            v = I3[has3][m]
            v = v[np.isfinite(v)]
            J["r4"]["by_t3"][f"{lo}-{hi}"] = float(np.mean(v)) if v.size else float("nan")
            W(f"[{lo},{hi}]{'':<6}{int(m.sum()):>7}{_mean(v):>+18.3f}")
    else:
        W(f"  d) t3 无变化（全部 = {int(t3l.min()) if t3l.size else -1}）=> 剂量轴不可评")

    # ══════════════════════════════════════════════════════════════════════
    hr("5 判据小结（预注册）+ 功效底线")
    # ══════════════════════════════════════════════════════════════════════
    rho_T = J["r1"]["rho_32_T"]
    sh_T, sh_dT = J["r1"]["split_half"]["us@T"], J["r1"]["split_half"]["diff@T"]
    cond1 = bool(rho_T == rho_T and abs(rho_T) < 0.2 and max(sh_T, sh_dT) >= 0.4)
    W(f"  (1) rho(d@32, d@终局) = {rho_T:+.3f}（中位）；终局 split-half rho = "
      f"hp_us@T {sh_T:+.3f} / hp_diff@T {sh_dT:+.3f}")
    W(f"      => 「32 回合标签是瞬态代理」判据（|rho|<0.2 且 终局 split-half>=0.4）："
      f"{'**成立**' if cond1 else '**不成立**'}")
    if not cond1 and sh_T < 0.4 and sh_dT < 0.4:
        W("         （终局口径本身不稳 => 不能用「rho 小」证明 32 回合只是瞬态）")

    def _verdict(key: str, nd: int = 2) -> str:
        c = J["r3"].get(key) or {}
        if not c.get("n_dp"):
            return "无数据（该臂全部被跳过）"
        if c["n_dp"] < 3:
            return f"**样本不足（只有 {c['n_dp']} 个 dp）=> 无法判定**"
        lo, hi = c.get("lo_dp"), c.get("hi_dp")
        width = (hi - lo) if (np.isfinite(lo) and np.isfinite(hi)) else float("nan")
        if np.isfinite(lo) and lo > 0:
            return f"**显著 > 0**（{_sgn(c['mean'], nd)}，p={_f(c['p_dp'], 3)}）"
        if np.isfinite(hi) and hi < 0:
            return f"**显著 < 0**（{_sgn(c['mean'], nd)}，p={_f(c['p_dp'], 3)}）"
        if np.isfinite(hi) and hi < 0.5:
            return f"CI 上界 < 0.5 => 即使有也很小（{_sgn(c['mean'], nd)}，CI 宽 {width:.2f}）"
        if np.isfinite(width) and width > 1.5:
            return (f"**功效不足、无法判定**（CI [{_sgn(lo, nd)}, {_sgn(hi, nd)}] 跨 0，"
                    f"宽 {width:.2f} > 1.5）")
        return f"CI 跨 0 但很窄（宽 {width:.2f}）=> 可判定为「效应很小」"

    W("  (2) 协同 interaction：")
    for key, nm in (("Δhp_us@终局|A3'", "A3' 同回合 bundle [主口径]"),
                    ("Δhp_us@终局|A3", "A3 等 t3 回合"),
                    ("Δhp_us@终局|matched", "matched: (A3-A2B)-(A1-A0)"),
                    ("Δhp_diff@终局|A3'", "A3' / hp_diff 口径"),
                    ("Δn_rounds|A3'", "A3' / 存活回合口径"),
                    ("kills|A3'", "击杀口径 A3'"), ("kills|A3", "击杀口径 A3"),
                    ("kills|matched", "击杀口径 matched")):
        c = J["r3"].get(key) or {}
        if not c.get("n_dp"):
            continue
        nd = 3 if key.startswith("kills") else 2
        W(f"      {nm:<30}{_sgn(c['mean'], nd):>9}  CI(dp) {_ci_s(c, 'dp', nd):>24}"
          f"  => {_verdict(key, nd)}")
    c3p = J["r3"].get("Δhp_us@终局|A3'") or {}
    W("      => 「塔 -> 拖住蚂蚁 -> 闪电杀更多」判据："
      + ("**成立**" if c3p.get("lo_dp", -1) > 0
         else "**反方向（显著 < 0）**" if c3p.get("hi_dp", 1) < 0
         else "**未成立（功效不足或效应很小，见上面的判定）**"))
    W("  (3) 阻止 vs 延迟：")
    r0 = J["r2"]["rows"].get("H* (公共)", {}) or {}
    W(f"      prevented = {_sgn(r0.get('prevented_mean'))} 次 ｜ delayed_area = "
      f"{_sgn(r0.get('area_mean'))} 蚂蚁·回合 ｜ 比值 {_sgn(r0.get('ratio'), 4)}")
    W("      （比值 ≈0 => 塔的价值几乎全是延迟；>=0.1 => 有相当一部分是真阻止）")
    dg = J.get("r_density") or {}
    if dg:
        W(f"  (4) 协同的必要条件（密度）：density_gain = {_sgn(dg.get('mean'), 3)} 只 "
          f"（按 dp {_ci_s(dg, 'dp', 3)}，p_dp={_f(dg.get('p_dp'), 4)}{_mark(dg.get('p_dp'))}）")
        W("      => 若 ≈0 或为负，「塔拖住蚂蚁 -> 场上更密 -> AoE 杀更多」这条链第一环就断了。")
    W("")
    W("  诚实交代：闪电臂只能在「决策点金币>=90 且 cd==0」的少数点上跑（见 §0 有效率），")
    W("  且这个子集在金币上处于全库第 ~98 分位 => 协同结论只能覆盖这个子集，不能直接外推。")
    rep = "\n".join(L)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".report.txt").write_text(rep + "\n", encoding="utf-8")
    Path(str(out) + ".analysis.json").write_text(
        json.dumps(J, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(rep, flush=True)
    return 0


# ══════════════════════════════════════════════════════════════════════════
# 9. 主流程
# ══════════════════════════════════════════════════════════════════════════
def light_plans(plans: list) -> list:
    return [dict(dp_id=p["dp_id"], player=int(p["player"]), light=int(p.get("light", 0)),
                 cell=[[int(c["x"]), int(c["y"])] for c in p["cell"]]) for p in plans]


def _prepare(args, models, target: int, n_light: int) -> tuple:
    """扫候选 -> 双池选 dp -> 逐个 replay/选格/预检（预检不过就换下一个）。"""
    rows = scan_rows(int(args.from_round), int(args.to_round))
    if not rows:
        raise SystemExit("[run] 没有候选决策点")
    sel, info = select_dps(rows, target, n_light, 4)
    print(f"[select] 全库 {info['n_rows']} 个决策点 -> 可用 {info['n_base']}"
          f"（建塔合法 ∧ 双方血>=15）-> light 池 {info['n_light_pool']}", flush=True)
    print(f"[select] 选 {len(sel)} 个 dp：plain "
          f"{sum(1 for c in sel if c['pool'] == 'plain')} + light "
          f"{sum(1 for c in sel if c['pool'] == 'light')}", flush=True)
    print(f"[select] coins p10/p50/p90：plain {['%.0f' % x for x in info['coins_plain']]}"
          f" vs 全库 {['%.0f' % x for x in info['coins_all']]}"
          f" vs light {['%.0f' % x for x in info['coins_light']]}", flush=True)
    plans: list = []
    used: set = set()
    # 候选顺序：① 选中的 sel（已带 pool）② 备用 light 点（闪电可行）③ 其余（plain）
    light_all = [c for c in rows if c["free"] >= 6 and c["hpmin"] >= 15
                 and c["coins"] >= 90 + c["cost"] and c["cd"] == 0]
    light_all += [c for c in rows if c["free"] >= 6 and c["hpmin"] >= 15
                  and c["coins"] >= 90 and c["cd"] == 0 and c not in light_all]
    for c in light_all:
        c.setdefault("pool", "light")
    for c in rows:
        c.setdefault("pool", "plain")
    picked_keys = {(c["seed"], c["round"], c["player"]) for c in sel}
    cand = list(sel)
    # 补齐顺序：sel -> light 补充（配额满了就**便宜地**跳过）-> plain（池子大，多数会被 HOLD 太短筛掉）
    cand += [c for c in light_all
             if (c["seed"], c["round"], c["player"]) not in picked_keys]
    cand += [c for c in rows if (c["seed"], c["round"], c["player"]) not in picked_keys
             and c["free"] >= 6 and c["hpmin"] >= 15 and c["coins"] >= c["cost"]]
    n_light_have = 0
    tried = 0
    n_skip_light = 0
    for c in cand:
        if len(plans) >= target or tried >= max(200, target * 40):
            break
        key = (c["seed"], c["round"], c["player"])
        if key in used:
            continue
        if c["pool"] == "light" and n_light_have >= n_light:
            n_skip_light += 1          # 配额已满 => 不进 build_plant / quick_check，省时间
            continue
        used.add(key)
        tried += 1
        p = build_plant(c, models, args)
        if p is None:
            print(f"[plan] x s{c['seed']}r{c['round']}p{c['player']} 选格失败（合法格=0）",
                  flush=True)
            continue
        q = quick_check(p, args)
        p.update(n_hold=q["n_hold"], light=q["light"], wait_at=q["wait_at"])
        if q["n_hold"] < int(args.min_len):
            print(f"[plan] x {p['dp_id']} HOLD 只活 {q['n_hold']} 回合（<{args.min_len}）",
                  flush=True)
            continue
        if c["pool"] == "light" and n_light_have >= n_light:
            n_skip_light += 1
            continue
        if c["pool"] == "light" and not p["light"]:
            print(f"[plan] x {p['dp_id']} light 池但闪电放不出（coins={p['coins']} "
                  f"cost={p['build_cost']} t3={q['wait_at']}）", flush=True)
            continue
        plans.append(p)
        n_light_have += int(p["light"])
        print(f"[plan] v {p['dp_id']} [{p['pool']}] r={p['round']} p{p['player']} "
              f"coins={p['coins']} cost={p['build_cost']} towers={p['towers']} "
              f"n_build={p['n_legal']} HOLD={q['n_hold']} light={p['light']} "
              f"t3={q['wait_at']}", flush=True)
    if not plans:
        raise SystemExit("[run] 一个 dp 都没过预检")
    print(f"[plan] 试了 {tried} 个候选 -> {len(plans)} 个 dp"
          f"（light {sum(1 for p in plans if p['light'])} 个；"
          f"因 light 配额满而跳过 {n_skip_light} 个 light 候选）", flush=True)
    plans.sort(key=lambda p: (p["round"], p["player"]))
    return plans, info


def run_all(args) -> int:
    t_all = time.time()
    K = int(args.k)
    rng_info = bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    print(f"[model] ckpt={args.ckpt}", flush=True)
    target = int(args.dps)
    n_light = max(0, min(int(args.n_light), target))
    t0 = time.time()
    plans, sel_info = _prepare(args, models, target, n_light)
    plan_secs = time.time() - t0
    workers = max(1, int(args.workers))
    lp = light_plans(plans)
    pool = None
    if workers > 1:
        pool = mp.get_context("spawn").Pool(workers, initializer=_w_init, initargs=(lp,))
        print(f"[par] spawn Pool x {workers}（每个 worker 自己 enable rng_engine + 断言 + "
              f"每 dp replay 一次）", flush=True)
    else:
        _w_init(lp)
    t0 = time.time()
    results: dict = {}
    try:
        for i, p in enumerate(plans):
            td = time.time()
            tasks = [(p["dp_id"], -1, k) for k in range(K)]
            tasks += [(p["dp_id"], ci, k) for ci in range(len(p["cell"])) for k in range(K)]
            res = _dispatch(tasks, pool, workers)
            results.update(res)
            n3 = sum(1 for r in res.values() if r.get("t3", -1) >= 0)
            n3p = sum(1 for r in res.values() if "A3P" in r and r["A3P"]["cast"] >= 0)
            print(f"  [dp {i + 1}/{len(plans)}] {p['dp_id']} 任务={len(tasks)} "
                  f"A3可放={n3} A3'可放={n3p}  {time.time() - td:.1f}s "
                  f"累计 {time.time() - t0:.1f}s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    disp_secs = time.time() - t0
    Z = assemble(plans, results, K)
    n_roll = int(sum(1 + (4 if int(Z["light"][i]) else 0) for i in range(len(plans))) * K
                 + (Z["castA3"] >= 0).sum() + (Z["castA2B"] >= 0).sum())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    npz = Path(str(out) + ".npz")
    np.savez_compressed(npz, **Z)
    meta = dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), mode="tower_lightning_synergy",
                k=K, cells=int(args.cells), top=int(args.top), dps=len(plans),
                workers=workers, ckpt=str(args.ckpt),
                cfg=dict(from_round=int(args.from_round), to_round=int(args.to_round),
                         min_len=int(args.min_len), gap=GAP, wait_max=WAIT_MAX,
                         light_cost=LIGHT_COST, tm=TM, kc=KC, arms=list(ARMS)),
                engine={kk: v for kk, v in rng_info.items() if kk != "replay"},
                selection=sel_info, plan_secs=round(plan_secs, 1),
                dispatch_secs=round(disp_secs, 1),
                secs=round(time.time() - t_all, 1), n_rollouts=int(n_roll),
                ms_per_roll=round(disp_secs * 1000.0 / max(1, n_roll) * workers, 2),
                npz=dict(path=str(npz), mb=round(npz.stat().st_size / 1e6, 2)),
                dp_meta=[dict(dp_id=p["dp_id"], pool=p["pool"], seed=p["seed"],
                              round=p["round"], player=p["player"], coins=p["coins"],
                              build_cost=p["build_cost"], cd_light=p["cd_light"],
                              towers=p["towers"], n_legal=p["n_legal"],
                              n_hold=p["n_hold"], light=p["light"],
                              wait_at=p["wait_at"]) for p in plans])
    Path(str(out) + ".summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(f"\n[out] npz={npz} ({meta['npz']['mb']} MB)  dp={len(plans)} 格={int(Z['cnt'].sum())} "
          f"K={K}  rollout≈{n_roll}  plan={plan_secs:.0f}s dispatch={disp_secs:.0f}s "
          f"总={meta['secs']}s", flush=True)
    return 0


def run_verify(args) -> int:
    """串行 vs 并行**逐位对拍**（1 个 light dp x 3 格 x K=2 x 6 臂）。"""
    bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    rows = scan_rows(150, 300)
    sel, _ = select_dps(rows, 8, 4, 3)
    plans: list = []
    used: set = set()
    args.cells = 3
    for c in sel:
        if c["seed"] in used:
            continue
        used.add(c["seed"])
        p = build_plant(c, models, args)
        if p is None:
            continue
        q = quick_check(p, args)
        p.update(n_hold=q["n_hold"], light=q["light"], wait_at=q["wait_at"])
        if q["n_hold"] < 40 or not p["light"]:
            continue
        plans.append(p)
        break
    if not plans:
        print("[verify] 找不到可用 light dp", flush=True)
        return 2
    p = plans[0]
    K = 2
    tasks = [(p["dp_id"], -1, k) for k in range(K)]
    tasks += [(p["dp_id"], ci, k) for ci in range(len(p["cell"])) for k in range(K)]
    lp = light_plans(plans)
    _w_init(lp)
    t0 = time.time()
    res_s = _dispatch(tasks, None, 1)
    t_ser = time.time() - t0
    pool = mp.get_context("spawn").Pool(max(1, int(args.workers)), initializer=_w_init,
                                        initargs=(lp,))
    try:
        t0 = time.time()
        res_p = _dispatch(tasks, pool, max(1, int(args.workers)))
        t_par = time.time() - t0
    finally:
        pool.close()
        pool.join()
    n_cmp = n_eq = 0
    diffs: list = []
    for key, a in res_s.items():
        b = res_p[key]
        n_cmp += 1
        n_eq += int(int(a.get("t3", -1)) == int(b.get("t3", -1)))
        for arm in ARMS:
            if arm not in a or arm not in b:
                n_cmp += 1
                n_eq += int((arm in a) == (arm in b))
                continue
            x, y = a[arm], b[arm]
            for f in ("us", "v", "o", "a", "dens"):
                n_cmp += 1
                eq = np.array_equal(x[f], y[f])
                n_eq += int(eq)
                if not eq and len(diffs) < 5:
                    diffs.append(f"{arm}.{f}")
            for h in HZ:
                for zz in ("us_h", "op_h"):
                    n_cmp += 1
                    n_eq += int(int(x[zz][h]) == int(y[zz][h]))
            n_cmp += 2
            n_eq += int(int(x["nr"]) == int(y["nr"])) + int(x["cast"] == y["cast"])
    ok = bool(n_cmp and n_cmp == n_eq)
    print(f"\n[verify] dp={p['dp_id']} 任务={len(tasks)} 串行 {t_ser:.2f}s / "
          f"并行({args.workers}) {t_par:.2f}s = {t_ser / max(t_par, 1e-9):.2f}x\n"
          f"         逐位比较 {n_cmp} 项（时间线 + 击杀三量 + 密度 + 4 视界 x us/op + nr + cast"
          f" + t3）=> {n_eq}/{n_cmp} 相同  "
          f"{'完全一致' if ok else '有差异: ' + ','.join(diffs)}", flush=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="建塔位置的阻止/延迟分解 + 塔x闪电协同（纯只读探针）")
    ap.add_argument("--mode", choices=["all", "analyze", "verify", "feas"], default="all")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--npz", default=None)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--workers", type=int, default=8,
                    help="默认 8（1 父 + 8 worker = 9 <= 16）；别人占机器就降到 4")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--cells", type=int, default=8)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--dps", type=int, default=20)
    ap.add_argument("--n-light", type=int, default=10, help="其中闪电可行 dp 的个数")
    ap.add_argument("--from-round", type=int, default=150)
    ap.add_argument("--to-round", type=int, default=300)
    ap.add_argument("--min-len", type=int, default=45)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if args.mode == "analyze":
        return analyze(args)
    if args.mode == "verify":
        return run_verify(args)
    if args.mode == "feas":
        return run_feas(args)
    return run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
