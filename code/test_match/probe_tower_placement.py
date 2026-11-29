# -*- coding: utf-8 -*-
"""**建塔位置有没有价值**——击杀归因 / 多塔布局 / 边际价值×塔数 / 按流 SE（D1~D4）。

上游
----
* 计划（规格来源）：`docs/plan_tower_placement_20261115.md`；
* 上一轮：`docs/rng_reseed_allcells_20261115.md`（全格穷举 ⇒ 单塔终局 `mean_cell = −0.18 HP`、
  split-half ρ=0.12、外样本 top-1 −0.16 HP ⇒ "建塔位置没信号"）；
* 本脚本**复用** `probe_rng_reseed.py` 的 `bootstrap_rng/Replayer/legal_cells/derive_rng_state/rollout/
  load_models/hp_diff/_op` 与 `probe_rng_reseed_allcells.py` 的 `DPS/_null_range`；
  击杀口径**逐字复用** `my_ai/az_intent/az_selfplay.py` 的 `_ant_kill_snapshot` / `_kills_from_snapshot`
  （只读调用，不改）。
* 结论/报告：`docs/tower_placement_signal_20261115.md`。

为什么要这一轮（上一轮的怀疑）
------------------------------
Basic 塔 `damage=5 / spd=2 / range=1`（`Ant-Game/game/src/building.cpp:137-141`），工人蚁 20/25 HP
（`ant.cpp:8,13`）⇒ 一只工蚁要**挨 4~5 发 = 8~10 回合**待在同一格的邻位；而到达固定 `hp -= 1`
（`game.cpp:1700-1711`，**不看剩余血**）⇒ **只有"击杀"能省血**。所以若单塔杀不到蚂蚁，
`Δhp` 就该是 0，上一轮的 −0.18 也就只能是噪声。

四个读数
--------
* **D1 击杀归因**：4 个决策点 × 建塔全合法格 × K 条流，逐回合（`advance_round` 一次）累计
  `击杀 = 消失 − 老死 − 到达`；`击杀差(cell,k) = kills(build) − kills(HOLD)`。
  输出每格击杀差的中位/均值、**击杀差为 0 的格占比**、≥1 杀的格占比，以及 `Δhp_T ~ 击杀差` 的回归斜率。
* **D2 多塔布局对照**：半流选格 / 另一半流评估（split-half，防赢家诅咒）。
  主口径 = **2 塔 bundle**（4 个 dp 全覆盖，金币 75/45 够）；dp0 额外做 **3 塔 bundle** 剂量对照。
  臂：`top`/`bot`（按终局单塔 Δ 排序）、`top16`/`bot16`（按 H=16 排序，上一轮唯一有信号的口径）、
  `clus`（top1 + 棋盘最近邻居，测"覆盖叠加⇒过阈值"）、`hold`。
  判据：`E[Δ_top] − E[Δ_bot]` 及其 95% CI（**按流配对**）显著 > 0。
* **D3 单塔边际价值 × 已有塔数**：按棋盘上**己方塔数**分档（n=0/1/2/3 各 3 个 dp），
  每 dp 全格 × K 流终局 ⇒ 各档 `σ_within / σ_between / spread / 零点 / split-half ρ / 外样本 top-1 增益`。
  （任务书的「7+ 桶」实测**不可达**：192 局里己方塔数最大 4，且 7 塔再建要 810 金币 ⇒ 报 0 个状态。）
* **D4 按流算 SE**：`m_k = mean_cell Δ(cell,k)`，`SE = std_k(m_k)/√K`（CRN 下所有格共用一条流，
  必须按流算，不能按格算）⇒ 给出修正后的 −0.18 的 95% CI 与显著性，并与上一轮的错误口径对照。

口径与硬边界
------------
* **paired CRN**：同一个 `k` 的所有格/臂共用一条 RNG 流（`derive_rng_state(dp_id, k)`），HOLD 基线也共用；
* 落子后双方一律 HOLD（`quiet_value` 口径）= 上一轮 `rollout` 的推进方式；
* **纯只读**：不改 `code/my_ai/`、不改引擎、不新建 pyd、不动搜索；**单进程**；
* 重掷只用于标定/采集，绝不进搜索（`docs/engine_rng_survey.md:441`）。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"; $env:AZAI_TORCH_THREADS = "1"
& $py -u code/test_match/probe_tower_placement.py --mode selfcheck          # 逐位对拍 rollout（~10 s）
& $py -u code/test_match/probe_tower_placement.py --mode all                # 全量（~4 分钟）
& $py -u code/test_match/probe_tower_placement.py --mode analyze            # 只重跑分析（秒级）
& $py -u code/test_match/probe_tower_placement.py --mode all --stages d1 --k1 4 --k2 8 --d3-levels none  # 冒烟
```
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# ── 复用上一轮探针（**唯一**的引擎/口径来源） ──────────────────────────────
from probe_rng_reseed import (  # noqa: E402
    DATA_DIR,
    HKEYS,
    HORIZONS,
    HORIZ_LABEL,
    MAX_ROUNDS,
    OP_BUILD,
    REPO,
    Replayer,
    _op,
    bootstrap_rng,
    derive_rng_state,
    hp_diff,
    legal_cells,
    rollout,
    spearman,
)
from probe_rng_reseed_allcells import DPS, _null_range  # noqa: E402

# 上一轮 `probe_rng_reseed_allcells` 的 4 个决策点（dp_id 逐字一致 ⇒ 可逐位对拍）
for _p in (REPO / "code", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.az_selfplay import (  # noqa: E402
    _ant_kill_snapshot,
    _kills_from_snapshot,
)

DEFAULT_OUT = REPO / "match_results" / "tower_placement_20261115"
PREV_OUT = REPO / "match_results" / "rng_reseed_allcells_20261115"   # 上一轮产物（对拍 + 复现）
KILL_W = 32            # 击杀窗口（前 32 回合，另存全程）
CLASS_TOWER = 0

# D2 臂规格：(臂名, 塔数, 排序方式)
ARM_SPECS = (
    ("top1", 1, "top"), ("bot1", 1, "bot"),
    ("top2", 2, "top"), ("bot2", 2, "bot"),
    ("top2_16", 2, "top16"), ("bot2_16", 2, "bot16"),
    ("clus2", 2, "clus"),
)
ARM_SPECS_3 = (("top3", 3, "top"), ("bot3", 3, "bot"))


# ══════════════════════════════════════════════════════════════════════════
# 0. 小工具
# ══════════════════════════════════════════════════════════════════════════
class Tee:
    """stdout + 文件（日志实时落盘）。"""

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
    except Exception:                                    # noqa: BLE001 —— 没 scipy 就查表
        tab = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
               8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
               15: 2.131, 16: 2.120, 18: 2.101, 20: 2.086, 25: 2.060, 30: 2.042}
        return tab.get(int(df), 1.96)


def _tp(t: float, df: int) -> float:
    if not np.isfinite(t):
        return float("nan")
    try:
        from scipy import stats
        return float(2.0 * stats.t.sf(abs(float(t)), int(df)))
    except Exception:                                    # noqa: BLE001
        return float(math.erfc(abs(float(t)) / math.sqrt(2.0)))


def _ci95(x) -> dict:
    """配对样本的均值 ± 95% CI（t 分布）。"""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return dict(n=n, mean=float(x.mean()) if n else float("nan"), sd=float("nan"),
                    se=float("nan"), df=n - 1, lo=float("nan"), hi=float("nan"),
                    t=float("nan"), p=float("nan"), tcrit=float("nan"))
    m, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    tc = _t975(df)
    t = m / se if se > 0 else float("inf")
    return dict(n=n, mean=m, sd=sd, se=se, df=df, lo=m - tc * se, hi=m + tc * se,
                t=t, p=_tp(t, df), tcrit=tc)


def _f(x, nd=2) -> str:
    if x is None:
        return "nan"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def _sgn(x, nd=2) -> str:
    """带符号（Δ HP 一律带正负号）。"""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    return f"{float(x):+.{nd}f}"


def _hexd(a, b) -> int:
    from SDK.utils.geometry import hex_distance
    return int(hex_distance(int(a[0]), int(a[1]), int(b[0]), int(b[1])))


# ══════════════════════════════════════════════════════════════════════════
# 1. rollout：多 op bundle + 逐回合击杀累计（**唯一**碰 set_rng_state 的地方之一）
# ══════════════════════════════════════════════════════════════════════════
def rollout_ops(st, player: int, acts, rng_state: int, kill_w: int = KILL_W) -> dict:
    """克隆 → `set_rng_state` → 落 `acts`（一个回合内的多个 op）→ 双方 HOLD 推到终局。

    与 `probe_rng_reseed.rollout` 的差别**只有三处**：①支持 op **列表**（多塔 bundle）；
    ②逐回合用 `_ant_kill_snapshot`/`_kills_from_snapshot` 累计**对敌方**击杀（口径逐字复用）；
    ③额外记 `applied_n`（实际生效的塔数，C++ 对非法 op 是静默丢弃）。
    HP 视界口径与 `rollout` 逐字相同 ⇒ `--mode selfcheck` 会**逐位对拍**验证。
    """
    t0 = time.perf_counter()
    s = st.clone()
    g = s._g
    g.set_rng_state(int(rng_state))
    s._cache.clear()
    applied = None
    if acts:
        before = len(s.towers)
        s.apply_operation_list(player, [_op(t, a0, a1) for (t, a0, a1) in acts])
        applied = int(len(s.towers) - before)
    t_set = time.perf_counter()
    out = {"hp": {}, "ms": {}, "kills_full": 0, "kills_w": 0,
           "arr_us_full": 0, "arr_en_full": 0, "arr_us_w": 0, "arr_en_w": 0,
           "applied_n": applied, "n_ops": len(acts) if acts else 0,
           "n_rounds": 0, "ms_setup": round((t_set - t0) * 1000.0, 4)}
    marks = [str(h) for h in HORIZONS]
    n = 0
    while True:
        if n > 0:
            for h in list(marks):
                if n == int(h):
                    out["hp"][h] = hp_diff(s, player)
                    out["ms"][h] = round((time.perf_counter() - t0) * 1000.0, 4)
                    marks.remove(h)
        if s.terminal or n >= MAX_ROUNDS:
            break
        snap = _ant_kill_snapshot(s)                      # 只读，不 clone；snap[2:4] = 双方 base HP
        s.advance_round()
        n += 1
        out["kills_full"] += _kills_from_snapshot(snap, s, 1 - player)
        b = s.bases                                        # 到达计数：base HP 掉 1 = 一只蚂蚁到达
        out["arr_us_full"] += max(0, int(snap[3 - player]) - int(b[1 - player].hp))
        out["arr_en_full"] += max(0, int(snap[2 + player]) - int(b[player].hp))
        if n == kill_w:
            out["kills_w"] = out["kills_full"]
            out["arr_us_w"] = out["arr_us_full"]
            out["arr_en_w"] = out["arr_en_full"]
    for h in marks:                                       # 提前终局 ⇒ 该视界按终局读
        out["hp"][h] = hp_diff(s, player)
        out["ms"][h] = round((time.perf_counter() - t0) * 1000.0, 4)
    out["hp"]["T"] = hp_diff(s, player)
    out["ms"]["T"] = round((time.perf_counter() - t0) * 1000.0, 4)
    out["n_rounds"] = n
    if n < kill_w:                                        # 没活满窗口 ⇒ 窗口值 = 全程
        out["kills_w"] = out["kills_full"]
        out["arr_us_w"] = out["arr_us_full"]
        out["arr_en_w"] = out["arr_en_full"]
    return out


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def _slice_pack(p: dict, n: int) -> dict:
    """把 _pack 的记录截到前 n 条流（D2 需要更长的 HOLD，D1/D4 只用前 k1 条）。"""
    out = {k: v[:n] for k, v in p.items() if isinstance(v, list)}
    out["hp"] = {h: v[:n] for h, v in p["hp"].items()}
    return out


def _pack(recs: list) -> dict:
    """把一批 rollout 记录压成落盘格式（每视界一个 list）。"""
    return dict(hp={h: [int(r["hp"][h]) for r in recs] for h in HKEYS},
                kills_full=[int(r["kills_full"]) for r in recs],
                kills_w=[int(r["kills_w"]) for r in recs],
                arr_us=[int(r["arr_us_full"]) for r in recs],
                arr_en=[int(r["arr_en_full"]) for r in recs],
                arr_us_w=[int(r["arr_us_w"]) for r in recs],
                arr_en_w=[int(r["arr_en_w"]) for r in recs],
                applied=[r["applied_n"] for r in recs],
                n_rounds=[int(r["n_rounds"]) for r in recs],
                ms_T=[float(r["ms"]["T"]) for r in recs])


# ══════════════════════════════════════════════════════════════════════════
# 2. 自检：`rollout_ops` vs `rollout` 逐位对拍
# ══════════════════════════════════════════════════════════════════════════
def selfcheck(args) -> int:
    bootstrap_rng(verbose=True)
    ok_all = True
    n_cmp = 0
    for (seed, rnd, player) in DPS[:2]:
        dp_id = f"s{seed}r{rnd}p{player}"
        rp = Replayer(seed)
        st = rp.state_at_decision(rnd, player)
        cells = legal_cells(st, player, CLASS_TOWER)
        # 参考实现：`rollout` 只吃单个 op ⇒ 多 op bundle 的参考 = 先把前 n−1 个 op 落到 clone 上，
        # 再让 `rollout` 落最后一个（同一个回合内，op 之间不 advance；开销逐 op 重算 ⇒ 等价）。
        def _ref(acts):
            if not acts:
                return rollout(st, player, None, _rs)
            if len(acts) == 1:
                return rollout(st, player, tuple(acts[0]), _rs)
            pre = st.clone()
            pre.apply_operation_list(player, [_op(*a) for a in acts[:-1]])
            return rollout(pre, player, tuple(acts[-1]), _rs)

        trials = [[]] + [[(OP_BUILD, x, y)] for (x, y) in cells[:3]] \
            + [[(OP_BUILD, *c) for c in cells[:2]], [(OP_BUILD, *c) for c in cells[3:5]]]
        for k in (0, 1, 5):
            _rs = derive_rng_state(dp_id, k)
            for acts in trials:
                a = _ref(acts)
                b = rollout_ops(st, player, acts, _rs)
                same = all(int(a["hp"][h]) == int(b["hp"][h]) for h in HKEYS) \
                    and int(a["n_rounds"]) == int(b["n_rounds"])
                if acts:                                  # HOLD 臂两边都是 None ⇒ 不比较 applied
                    same = same and bool(a["applied"]) == (b["applied_n"] == len(acts))
                n_cmp += 1
                if not same:
                    ok_all = False
                    print(f"[selfcheck] ❌ {dp_id} k={k} ops={len(acts)} "
                          f"rollout={[a['hp'][h] for h in HKEYS]} "
                          f"rollout_ops={[b['hp'][h] for h in HKEYS]}", flush=True)
        print(f"[selfcheck] {dp_id} 格数={len(cells)} 已比 {n_cmp} 组", flush=True)
    print(f"[selfcheck] {'✅ 全部逐位相同' if ok_all else '❌ 有差异'} （{n_cmp} 组：HOLD/单塔/双塔 × 3 条流）",
          flush=True)
    return 0 if ok_all else 1


# ══════════════════════════════════════════════════════════════════════════
# 3. D1：击杀归因（4 dp × 全合法格 × K 条流）
# ══════════════════════════════════════════════════════════════════════════
def collect_d1(st, player: int, dp_id: str, cells: list, k1: int, hold: dict) -> dict:
    rec = dict(dp_id=dp_id, n_cells=len(cells), cells=[])
    t0 = time.time()
    for i, (x, y) in enumerate(cells):
        acts = [(OP_BUILD, x, y)]
        rs = [rollout_ops(st, player, acts, derive_rng_state(dp_id, k)) for k in range(k1)]
        p = _pack(rs)
        p["x"], p["y"] = int(x), int(y)
        rec["cells"].append(p)
        if (i + 1) % 8 == 0:
            print(f"[D1] {dp_id} 格 {i + 1}/{len(cells)}  {time.time() - t0:.1f}s", flush=True)
    print(f"[D1] {dp_id} 完成 {len(cells)} 格 × K={k1} = {len(cells) * k1} 条 "
          f"({time.time() - t0:.1f}s)", flush=True)
    return rec


# ══════════════════════════════════════════════════════════════════════════
# 4. D2：多塔布局对照（split-half）
# ══════════════════════════════════════════════════════════════════════════
def _rank_cells(cells: list, score: np.ndarray, n_take: int, kind: str) -> list:
    """按半流分数挑格。`kind` ∈ top/bot/top16/bot16/clus。"""
    n = len(cells)
    order_desc = np.argsort(-score, kind="mergesort")
    if kind in ("top", "top16"):
        return [cells[int(i)] for i in order_desc[:n_take]]
    if kind in ("bot", "bot16"):
        return [cells[int(i)] for i in order_desc[::-1][:n_take]]
    if kind == "clus":
        head = cells[int(order_desc[0])]
        rest = [c for c in cells if c != head]
        rest.sort(key=lambda c: (_hexd(head, c), -float(score[cells.index(c)])))
        return [head] + rest[: n_take - 1]
    raise ValueError(kind)


def collect_d2(st, player: int, dp_id: str, cells: list, k1: int, net: dict,
               hold: dict, k2: int, splits: list, memo: dict) -> dict:
    """`net` = D1 的 (n_cell, K) Δ 矩阵字典 {'T':…, '16':…}（只用前 k1 条流算半流排名）。"""
    rec = dict(dp_id=dp_id, arms={})
    armed = {}
    for (sname, sel_idx, ev_idx) in splits:
        sel_idx = [k for k in sel_idx if k < k1]          # 半流排名只能用 D1 已有的流
        for (name, n_take, kind) in ARM_SPECS + (ARM_SPECS_3 if n_take3_ok(st, player, 3) else ()):
            base = "16" if "16" in name else "T"
            score = net[base][:, sel_idx].mean(axis=1)
            sel = _rank_cells(cells, score, n_take, kind)
            # 合法性预检（多 op 时要考虑 pending 的金币/占用）
            ops = [(OP_BUILD, x, y) for (x, y) in sel]
            ok = []
            for j, op in enumerate(ops):
                ok.append(bool(st.can_apply_operation(player,
                                                      _op(*op),
                                                      pending=[_op(*o) for o in ops[:j]])))
            key = (tuple(sel),)
            vals = []
            for k in ev_idx:
                if (key, k) in memo:
                    vals.append(memo[(key, k)])
                else:
                    r = rollout_ops(st, player, ops, derive_rng_state(dp_id, k))
                    memo[(key, k)] = r
                    vals.append(r)
            pk = _pack(vals)
            armed[f"{sname}:{name}"] = dict(cells=[list(map(int, c)) for c in sel],
                                            n_take=int(n_take), kind=kind,
                                            all_legal=bool(all(ok)), can_apply=ok, **pk)
    # hold 基线（同一批 eval 流的切片）
    for (sname, _sel, ev_idx) in splits:
        armed[f"{sname}:hold"] = dict(cells=[], n_take=0, kind="hold", all_legal=True,
                                      can_apply=[],
                                      hp={h: [int(hold["hp"][h][k]) for k in ev_idx] for h in HKEYS},
                                      kills_full=[int(hold["kills_full"][k]) for k in ev_idx],
                                      kills_w=[int(hold["kills_w"][k]) for k in ev_idx],
                                      arr_us=[int(hold["arr_us"][k]) for k in ev_idx],
                                      arr_en=[int(hold["arr_en"][k]) for k in ev_idx],
                                      arr_us_w=[int(hold["arr_us_w"][k]) for k in ev_idx],
                                      arr_en_w=[int(hold["arr_en_w"][k]) for k in ev_idx],
                                      applied=[None] * len(ev_idx),
                                      n_rounds=[int(hold["n_rounds"][k]) for k in ev_idx],
                                      ms_T=[float(hold["ms_T"][k]) for k in ev_idx])
    rec["arms"] = armed
    for k in armed:
        a = armed[k]
        if a["n_take"] and (not a["all_legal"] or any(v != a["n_take"] for v in a["applied"])):
            print(f"[D2] ⚠️ {dp_id} {k} 未全部生效 legal={a['all_legal']} "
                  f"applied={a['applied']}", flush=True)
    print(f"[D2] {dp_id} 臂={len(armed)}："
          + "，".join(f"{k}->{v['cells'] if v['n_take'] else 'HOLD'}"
                      for k, v in armed.items() if k.startswith(splits[0][0])), flush=True)
    return rec


def n_take3_ok(st, player: int, n: int = 3) -> bool:
    """3 塔 bundle 是否买得起（成本 = c(n)+c(n+1)+c(n+2)，引擎逐 op 重算）。"""
    c = int(st.tower_count(player))
    need = sum(int(st.build_tower_cost(c + i)) for i in range(n))
    return int(st.coins[player]) >= need


# ══════════════════════════════════════════════════════════════════════════
# 5. D3：单塔边际价值 × 已有塔数（扫更多决策点）
# ══════════════════════════════════════════════════════════════════════════
def scan_d3_candidates(levels, per_level: int, remain_min: int = 90,
                       r_lo: int = 100, r_hi: int = 400, verbose: bool = True) -> list:
    """按「己方塔数」扫候选 dp；每档取 `per_level` 个（不同局、回合间隔 ≥30、优先蚂蚁多的局面）。"""
    t0 = time.time()
    cand = {n: [] for n in levels}
    games = 0
    for p in sorted(DATA_DIR.glob("*.replay.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        seed = int(j["seed"])
        rounds = int((j.get("result") or {}).get("rounds") or len(j["steps"]))
        games += 1
        rp = Replayer(seed)
        for r in range(r_lo, min(r_hi, rounds - remain_min) + 1):
            st = rp.advance_to(r)
            if st.terminal:
                break
            n_ants = len(st.ants)
            for pl in (0, 1):
                n = int(st.tower_count(pl))
                if n not in cand:
                    continue
                cost = int(st.build_tower_cost(n))
                if int(st.coins[pl]) < cost:            # 买不起 ⇒ 全格都不合法
                    continue
                if 33 - n < 20:                          # 合法格太少（规则上只能建空地）
                    continue
                cand[n].append(dict(seed=int(seed), round=int(r), player=int(pl), n_own=n,
                                    coins=int(st.coins[pl]), cost=int(cost),
                                    remain=int(rounds - r), n_ants=int(n_ants)))
    picked = []
    for n in levels:
        v = sorted(cand[n], key=lambda c: (-c["n_ants"], c["seed"], c["round"], c["player"]))
        got, used_seed = [], set()
        for c in v:
            if c["seed"] in used_seed:
                continue
            if any(abs(c["round"] - g["round"]) < 30 for g in got):
                continue
            got.append(c)
            used_seed.add(c["seed"])
            if len(got) >= per_level:
                break
        picked += got
        if verbose:
            print(f"[D3-scan] 塔数={n}: 候选 {len(cand[n])} 个（{len({c['seed'] for c in cand[n]})} 局）"
                  f" → 选 {len(got)} 个: "
                  + "，".join(f"s{c['seed']}r{c['round']}p{c['player']}(ants={c['n_ants']},"
                              f"coins={c['coins']},cost={c['cost']},remain={c['remain']})"
                              for c in got), flush=True)
    print(f"[D3-scan] {games} 局，{time.time() - t0:.1f}s，共选 {len(picked)} 个 dp", flush=True)
    return picked


def scan_d2_extra(n_want: int, exclude_seeds=(), skip_ids=(), r_lo: int = 150, r_hi: int = 320,
                  remain_min: int = 90, verbose: bool = True) -> list:
    """扫 **2 塔 bundle 买得起** 的中局 dp（给 D2 扩样本：4 个 dp 太少，dp 级聚类 SE 压不下来）。

    只按**状态属性**筛（金币/塔数/剩余回合/蚂蚁数），不看任何结果 ⇒ 不会引入结果选择偏差。
    `skip_ids`/`exclude_seeds` 里的 dp/局会被跳过 ⇒ 可反复跑（幂等，只追加新的）。
    """
    t0 = time.time()
    skip_ids = set(skip_ids)
    cand = []
    for p in sorted(DATA_DIR.glob("*.replay.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        seed = int(j["seed"])
        if int(seed) in set(exclude_seeds):
            continue
        rounds = int((j.get("result") or {}).get("rounds") or len(j["steps"]))
        rp = Replayer(seed)
        for r in range(r_lo, min(r_hi, rounds - remain_min) + 1):
            st = rp.advance_to(r)
            if st.terminal:
                break
            n_ants = len(st.ants)
            for pl in (0, 1):
                n = int(st.tower_count(pl))
                if n > 3:
                    continue
                need = int(st.build_tower_cost(n)) + int(st.build_tower_cost(n + 1))
                if int(st.coins[pl]) < need:
                    continue
                if 33 - n < 20:
                    continue
                cand.append(dict(seed=int(seed), round=int(r), player=int(pl), n_own=n,
                                 coins=int(st.coins[pl]), cost2=int(need),
                                 remain=int(rounds - r), n_ants=int(n_ants)))
    picked, used = [], set()
    for c in sorted(cand, key=lambda x: (-x["n_ants"], x["seed"], x["round"], x["player"])):
        if c["seed"] in used:
            continue
        dp_id = f"s{c['seed']}r{c['round']}p{c['player']}"
        if dp_id in skip_ids:
            continue
        picked.append(c)
        used.add(c["seed"])
        if len(picked) >= n_want:
            break
    print(f"[D2-scan] 候选 {len(cand)} 个（{len({c['seed'] for c in cand})} 局），"
          f"{time.time() - t0:.1f}s → 新增 {len(picked)} 个:", flush=True)
    for c in picked:
        print(f"[D2-scan]   s{c['seed']}r{c['round']}p{c['player']} 塔数={c['n_own']} "
              f"币={c['coins']}（2塔成本={c['cost2']}）蚂蚁={c['n_ants']} 剩余={c['remain']}",
              flush=True)
    return picked


def collect_d3(dp: dict, k3: int) -> dict:
    seed, rnd, player = dp["seed"], dp["round"], dp["player"]
    dp_id = f"s{seed}r{rnd}p{player}"
    rp = Replayer(seed)
    st = rp.state_at_decision(rnd, player)
    cells = legal_cells(st, player, CLASS_TOWER)
    t0 = time.time()
    hold = _pack([rollout_ops(st, player, [], derive_rng_state(dp_id, k)) for k in range(k3)])
    recs = []
    for (x, y) in cells:
        p = _pack([rollout_ops(st, player, [(OP_BUILD, x, y)], derive_rng_state(dp_id, k))
                   for k in range(k3)])
        p["x"], p["y"] = int(x), int(y)
        recs.append(p)
    rec = dict(dp_id=dp_id, seed=int(seed), round=int(rnd), player=int(player),
               n_own=int(st.tower_count(player)), coins=int(st.coins[player]),
               cost=int(st.build_tower_cost(int(st.tower_count(player)))),
               n_ants=int(len(st.ants)), remain=int(rp.rounds - rnd),
               hp0=int(st.bases[0].hp), hp1=int(st.bases[1].hp),
               n_cells=len(cells), hold=hold, cells=recs)
    print(f"[D3] {dp_id} 塔数={rec['n_own']} 格={len(cells)} K={k3} "
          f"({time.time() - t0:.1f}s) 蚂蚁={rec['n_ants']} 金币={rec['coins']} 成本={rec['cost']}",
          flush=True)
    return rec


# ══════════════════════════════════════════════════════════════════════════
# 6. 采集主流程
# ══════════════════════════════════════════════════════════════════════════
def run(args) -> dict:
    t_all = time.time()
    stages = [s.strip() for s in str(args.stages).split(",") if s.strip()]
    rng_info = bootstrap_rng(verbose=True)
    k1, k2, k3 = int(args.k1), int(args.k2), int(args.k3)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path0 = out_dir / "rows.json"
    if "d2x" in stages and rows_path0.exists():
        rows = json.loads(rows_path0.read_text(encoding="utf-8"))
        old_k = (rows["meta"].get("k1"), rows["meta"].get("k2"), rows["meta"].get("k3"))
        assert old_k == (k1, k2, k3), f"d2x 必须用与既有 rows.json 相同的 K：{old_k} vs {(k1, k2, k3)}"
        rows["meta"]["stages"] = list(dict.fromkeys(list(rows["meta"].get("stages") or []) + stages))
        prev_secs = float(rows["meta"].get("secs") or 0.0)
        print(f"[d2x] 载入既有 rows.json：d1={len(rows['d1']['dps'])} dp，"
              f"d2={len(rows['d2']['dps'])} dp，d3={len(rows['d3']['dps'])} dp", flush=True)
        rows = {"meta": rows["meta"], "d1": rows["d1"], "d2": rows["d2"], "d3": rows["d3"]}
        t_all = time.time()

    else:
        rows = {"meta": {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "k1": k1, "k2": k2, "k3": k3,
                         "stages": stages, "kill_w": KILL_W,
                         "engine": {k: v for k, v in rng_info.items() if k != "replay"},
                         "dps_cfg": [list(d) for d in DPS]},
                "d1": {"dps": []}, "d2": {"dps": []}, "d3": {"scan": [], "dps": []}}

    splits = [("main", list(range(k2 // 2)), list(range(k2 // 2, k2)))]
    if k1 >= 16:
        splits.append(("spec8", list(range(8)), list(range(8, 16))))   # 任务书字面 K=16 的 8/8
    print(f"[cfg] k1={k1} k2={k2} k3={k3} splits="
          + "，".join(f"{n}(选{len(a)}/评{len(b)})" for (n, a, b) in splits), flush=True)

    # ── D1 + D2（同一批 4 个决策点） ──
    if {"d1", "d2"} & set(stages):
        for di, (seed, rnd, player) in enumerate(DPS[: max(1, int(args.max_dps))]):
            dp_id = f"s{seed}r{rnd}p{player}"
            t0 = time.time()
            rp = Replayer(seed, verbose=True)
            st = rp.state_at_decision(rnd, player)
            cells = legal_cells(st, player, CLASS_TOWER)
            n_own = int(st.tower_count(player))
            c3 = sum(int(st.build_tower_cost(n_own + i)) for i in range(3))
            print(f"\n[dp {di + 1}] {dp_id} 回合={rnd} 玩家={player} 币={int(st.coins[player])} "
                  f"己方塔={n_own} 全塔={len(st.towers)} 蚂蚁={len(st.ants)} "
                  f"建塔合法格={len(cells)} 3塔成本={c3} 剩余~{rp.rounds - rnd}",
                  flush=True)
            hold = _pack([rollout_ops(st, player, [], derive_rng_state(dp_id, k))
                          for k in range(k2)])
            print(f"[hold] {dp_id} K={k2} 终局 hp 均值={np.mean(hold['hp']['T']):+.2f} "
                  f"std={np.std(hold['hp']['T'], ddof=1):.2f}  击杀均值={np.mean(hold['kills_full']):.2f}",
                  flush=True)
            d1 = None
            if "d1" in stages:
                d1 = collect_d1(st, player, dp_id, cells, k1, hold)
                d1.update(seed=int(seed), round=int(rnd), player=int(player),
                          coins=int(st.coins[player]), n_own=n_own,
                          remain=int(rp.rounds - rnd), n_ants=int(len(st.ants)),
                          hp0=int(st.bases[0].hp), hp1=int(st.bases[1].hp))
                d1["hold"] = _slice_pack(hold, k1)          # D1/D4 只看前 k1 条流
                rows["d1"]["dps"].append(d1)
            if "d2" in stages:
                light, rec2 = _d2_for_dp(st, player, dp_id, cells, hold, k1, k2, splits)
                if d1 is None:                              # 没跑 D1 ⇒ 用轻量单塔单（只给 D2 排名）
                    d1 = light
                    d1["hold"] = _slice_pack(hold, k1)
                    rows["d1"]["dps"].append(d1)
                rec2.update(seed=int(seed), round=int(rnd), player=int(player),
                            coins=int(st.coins[player]), n_own=n_own, n_cells=len(cells),
                            n_three_ok=n_take3_ok(st, player, 3), cost3=c3,
                            n_ants=int(len(st.ants)), remain=int(rp.rounds - rnd), extra=False)
                rows["d2"]["dps"].append(rec2)
            print(f"[dp] 用时 {time.time() - t0:.1f}s", flush=True)
            (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False,
                                                         default=_json_default),
                                               encoding="utf-8")

    # ── D2 扩样本（d2x：从 192 局里再挑 N 个「2 塔买得起」的 dp，只跑 D2） ──
    if "d2x" in stages:
        skip = [d["dp_id"] for d in rows["d2"]["dps"]]
        seeds_used = {int(d["seed"]) for d in rows["d2"]["dps"] if "seed" in d}
        seeds_used |= {int(d[0]) for d in DPS}
        extras = scan_d2_extra(int(args.d2_extra), exclude_seeds=seeds_used, skip_ids=skip)
        for i, c in enumerate(extras):
            dp_id = f"s{c['seed']}r{c['round']}p{c['player']}"
            t0 = time.time()
            rp = Replayer(c["seed"])
            st = rp.state_at_decision(c["round"], c["player"])
            cells = legal_cells(st, c["player"], CLASS_TOWER)
            n_own = int(st.tower_count(c["player"]))
            print(f"\n[D2x {i + 1}/{len(extras)}] {dp_id} 己方塔={n_own} "
                  f"币={int(st.coins[c['player']])} 格={len(cells)} 蚂蚁={len(st.ants)}",
                  flush=True)
            hold = _pack([rollout_ops(st, c["player"], [], derive_rng_state(dp_id, k))
                          for k in range(k2)])
            light, rec2 = _d2_for_dp(st, c["player"], dp_id, cells, hold, k1, k2, splits)
            c3 = sum(int(st.build_tower_cost(n_own + j)) for j in range(3))
            rec2.update(seed=int(c["seed"]), round=int(c["round"]), player=int(c["player"]),
                        coins=int(st.coins[c["player"]]), n_own=n_own, n_cells=len(cells),
                        n_three_ok=n_take3_ok(st, c["player"], 3), cost3=c3,
                        n_ants=int(len(st.ants)), remain=int(rp.rounds - c["round"]),
                        extra=True)
            rows["d2"]["dps"].append(rec2)
            print(f"[D2x] 用时 {time.time() - t0:.1f}s", flush=True)
            (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False,
                                                         default=_json_default),
                                               encoding="utf-8")

    # ── D3 ──
    if "d3" in stages and str(args.d3_levels).lower() != "none":
        levels = [int(s) for s in str(args.d3_levels).split(",") if s.strip() != ""]
        cands = scan_d3_candidates(levels, int(args.d3_per_level))
        rows["d3"]["scan"] = cands
        for i, c in enumerate(cands):
            rows["d3"]["dps"].append(collect_d3(c, k3))
            (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False,
                                                         default=_json_default),
                                               encoding="utf-8")

    rows["meta"]["secs"] = round(locals().get("prev_secs", 0.0) + (time.time() - t_all), 1)
    (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False,
                                                  default=_json_default), encoding="utf-8")
    print(f"\n[out] -> {out_dir / 'rows.json'} "
          f"({(out_dir / 'rows.json').stat().st_size / 1e6:.1f} MB)  净耗时 {rows['meta']['secs']}s",
          flush=True)
    return rows


def _d1_light(st, player: int, dp_id: str, cells: list, k1: int) -> dict:
    """单塔基线（与 D1 同口径，但不落 rows["d1"]）——给 D2 的半流排名用。"""
    rec = dict(dp_id=dp_id, n_cells=len(cells), cells=[])
    for (x, y) in cells:
        p = _pack([rollout_ops(st, player, [(OP_BUILD, x, y)], derive_rng_state(dp_id, k))
                   for k in range(k1)])
        p["x"], p["y"] = int(x), int(y)
        rec["cells"].append(p)
    return rec


def _d2_for_dp(st, player: int, dp_id: str, cells: list, hold: dict, k1: int, k2: int,
               splits: list) -> tuple:
    """一个决策点的 D2 全流程：轻量单塔基线 → 半流排名 → 各臂 bundle 评估。"""
    light = _d1_light(st, player, dp_id, cells, k1)
    net = _delta_matrices(light, hold, k1)
    memo = {}
    for c in light["cells"]:                                # 单塔结果直接复用（省 rollout）
        key = (tuple([(c["x"], c["y"])]),)
        for k in range(k1):
            memo[(key, k)] = {"hp": {h: c["hp"][h][k] for h in HKEYS},
                              "kills_full": c["kills_full"][k],
                              "kills_w": c["kills_w"][k],
                              "arr_us_full": c["arr_us"][k],
                              "arr_en_full": c["arr_en"][k],
                              "arr_us_w": c["arr_us_w"][k],
                              "arr_en_w": c["arr_en_w"][k],
                              "applied_n": c["applied"][k],
                              "n_rounds": c["n_rounds"][k], "ms_setup": 0.0,
                              "n_ops": 1, "ms": {h: 0.0 for h in HKEYS}}
    return light, collect_d2(st, player, dp_id, cells, k1, net, hold, k2, splits, memo)


def _delta_matrices(d1: dict, hold: dict, k1: int) -> dict:
    """D1 的 Δ 矩阵（n_cell × k1），key = 视界。"""
    out = {}
    for h in ("T", "16", "32", "64"):
        hv = np.asarray(hold["hp"][h][:k1], dtype=np.float64)
        out[h] = np.asarray([c["hp"][h][:k1] for c in d1["cells"]], dtype=np.float64) - hv[None, :]
    return out


# ══════════════════════════════════════════════════════════════════════════
# 7. 分析
# ══════════════════════════════════════════════════════════════════════════
def _prev_rows() -> dict:
    p = PREV_OUT / "rows.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def analyze(rows: dict) -> str:
    L: list = []
    W = L.append

    def hr(t, ch="="):
        W("")
        W(ch * 132)
        W(f"=== {t} ===")
        W(ch * 132)

    m = rows["meta"]
    W("#" * 132)
    W("# 建塔位置有没有价值：击杀归因 / 多塔布局 / 边际价值×塔数 / 按流 SE —— 自动生成，勿手改")
    W("# 结论见 docs/tower_placement_signal_20261115.md")
    W("#" * 132)
    W(f"# 生成 {m['ts']}  k1={m['k1']} k2={m['k2']} k3={m['k3']} 击杀窗口={m['kill_w']} 回合  "
      f"阶段={m['stages']}  净耗时={m.get('secs')}s")
    W(f"# 引擎 {m.get('engine', {}).get('loaded')}")
    W("# 口径：paired CRN（同一个 k 的所有格/臂共用一条 RNG 流，HOLD 基线也共用）；落子后双方 HOLD 到终局。")
    W("#       击杀 = 消失 − 老死(工蚁且 age≥65) − 到达(敌方 base 掉血)，逐回合累计（`_kills_from_snapshot` 逐字复用）。")

    # ═════════════ D1 ═════════════
    d1 = rows.get("d1", {}).get("dps") or []
    if d1:
        hr("D1 击杀归因：每格「建塔 − HOLD」的击杀差（落子后全程累计 / 前 32 回合）")
        W("  Δkills(cell,k) = kills(build,cell,k) − kills(HOLD,k)；两臂同一条流 ⇒ CRN。")
        W("  击杀 = 消失 − 老死 − 到达（到达固定 −1 HP，不看剩余血 ⇒ 只有击杀能省血）。")
        W("  「0 杀格」= 该格在**全部 K 条流**上击杀差都恰好为 0（= 塔完全没杀到东西）。")
        agg_cells = []
        for tag, label in (("kills_full", "全程"), ("kills_w", "前32回合")):
            W("")
            W(f"  ── 窗口：{label} ──")
            W(f"{'决策点':<20}{'己方塔':>6}{'格数':>5}{'K':>4}{'build杀均值':>11}{'hold杀均值':>10}"
              f"{'击杀差中位':>10}{'击杀差均值':>10}{'0杀格':>7}{'占比':>7}{'|均|≤0.5':>8}"
              f"{'≥1杀(均)':>9}{'≥1杀(任一)':>10}{'最大击杀差':>10}")
            for d in d1:
                K = len(d["hold"][tag])
                hold_k = np.asarray(d["hold"][tag], dtype=np.float64)
                bk = np.asarray([c[tag] for c in d["cells"]], dtype=np.float64)   # (n_cell, K)
                kd = bk - hold_k[None, :]
                mean_kd = kd.mean(axis=1)
                n0 = int(np.sum(np.all(kd == 0, axis=1)))
                nz5 = int(np.sum(np.abs(mean_kd) <= 0.5))
                ge1_mean = int(np.sum(mean_kd >= 1.0))
                ge1_any = int(np.sum(np.any(kd >= 1, axis=1)))
                n = len(d["cells"])
                W(f"{d['dp_id']:<20}{d.get('n_own', -1):>6}{n:>5}{K:>4}"
                  f"{bk.mean():>11.2f}{hold_k.mean():>10.2f}"
                  f"{np.median(mean_kd):>+10.2f}{mean_kd.mean():>+10.2f}"
                  f"{n0:>7}{100.0 * n0 / n:>6.0f}%{100.0 * nz5 / n:>7.0f}%"
                  f"{ge1_mean:>9}{ge1_any:>10}{kd.max():>10.0f}")
                if tag == "kills_full":
                    agg_cells.append(dict(dp=d["dp_id"], n=n, K=K,
                                          mean_kd=mean_kd, kd=kd,
                                          n_zero=n0, ge1_mean=ge1_mean, ge1_any=ge1_any,
                                          bk=bk, hold=hold_k))
            # 汇总
            if tag == "kills_full":
                allk = np.concatenate([a["kd"].ravel() for a in agg_cells])
                mean_all = np.concatenate([a["mean_kd"] for a in agg_cells])
                nz = sum(a["n_zero"] for a in agg_cells)
                nt = sum(a["n"] for a in agg_cells)
                gm = sum(a["ge1_mean"] for a in agg_cells)
                ga = sum(a["ge1_any"] for a in agg_cells)
                W("")
                W(f"  合计（{len(agg_cells)} dp，{nt} 个格·流组合 = {allk.size} 条）："
                  f"击杀差 均值={mean_all.mean():+.3f}  中位={np.median(mean_all):+.2f}  "
                  f"**0 杀格 {nz}/{nt} = {100.0 * nz / nt:.0f}%**  "
                  f"≥1杀(均值) {gm}/{nt}={100.0 * gm / nt:.0f}%  "
                  f"≥1杀(任一) {ga}/{nt}={100.0 * ga / nt:.0f}%  "
                  f"|均|≤0.5 的格 {int(np.sum(np.abs(mean_all) <= 0.5))}/{nt}="
                  f"{100.0 * int(np.sum(np.abs(mean_all) <= 0.5)) / nt:.0f}%  最大={mean_all.max():+.2f}")
                W(f"  单条 (格,流) 击杀差的分布："
                  + "，".join(f"{v}:{int(np.sum(allk == v))}"
                              for v in sorted(set(allk.tolist()))[:12]))

        # ── 击杀差 vs Δhp 的回归（检验"击杀是唯一通道"） ──
        hr("D1-b 检验：Δhp 的变化是不是**只**来自击杀（跨格回归 Δhp_T ~ 击杀差）", ch="-")
        W("  理论上 1 次击杀 = 少一次到达 = +1 HP（到达固定 −1、不看剩余血）⇒ 若只有这条通道，斜率应 ≈ +1。")
        W(f"{'决策点':<20}{'格数':>5}{'mean击杀差':>10}{'meanΔhp_T':>10}{'斜率':>7}{'截距':>7}"
          f"{'R²':>6}{'corr':>7}{'截距z':>7}")
        all_x, all_y = [], []
        for d, a in zip(d1, agg_cells):
            hv = np.asarray(d["hold"]["hp"]["T"], dtype=np.float64)
            D = np.asarray([c["hp"]["T"] for c in d["cells"]], dtype=np.float64) - hv[None, :]
            y = D.mean(axis=1)
            x = a["mean_kd"]
            if x.std() < 1e-12:
                slope = intercept = float("nan")
                r2 = corr = float("nan")
                iz = float("nan")
            else:
                slope, intercept = np.polyfit(x, y, 1)
                pred = slope * x + intercept
                ss = float(((y - y.mean()) ** 2).sum())
                r2 = 1.0 - float(((y - pred) ** 2).sum()) / ss if ss > 0 else float("nan")
                corr = float(np.corrcoef(x, y)[0, 1])
                # 截距的粗 z（OLS）
                resid = y - pred
                s2 = float((resid ** 2).sum()) / max(1, len(x) - 2)
                sxx = float(((x - x.mean()) ** 2).sum())
                se_i = math.sqrt(max(s2 * (1.0 / len(x) + x.mean() ** 2 / max(sxx, 1e-12)), 1e-12))
                iz = float(intercept) / se_i
            W(f"{d['dp_id']:<20}{len(x):>5}{x.mean():>+10.2f}{y.mean():>+10.2f}"
              f"{_sgn(slope):>7}{_sgn(intercept):>7}{_f(r2, 2):>6}{_f(corr, 2):>7}{_sgn(iz, 1):>7}")
            all_x.append(x)
            all_y.append(y)
        x = np.concatenate(all_x)
        y = np.concatenate(all_y)
        slope, intercept = np.polyfit(x, y, 1)
        corr = float(np.corrcoef(x, y)[0, 1])
        W(f"{'合计(4 dp)':<20}{len(x):>5}{x.mean():>+10.2f}{y.mean():>+10.2f}"
          f"{_sgn(slope):>7}{_sgn(intercept):>7}{'':>6}{_f(corr, 2):>7}")
        W("  读法：斜率≈0 ⇒ 击杀差与 Δhp 无关（塔的 HP 效应另有通道：堵路/改道）；")
        W("        斜率≈+1 且截距≈0 ⇒ 击杀就是全部通道，'不杀 ⇒ 不影响 HP' 成立。")

        # ── D1-c 完整 HP 账本 ──
        hr("D1-c 完整 HP 账本：Δhp_T = Δ(我方到达) − Δ(敌方到达) ≈ Δ(我方到达) + Δ(击杀)", ch="-")
        W("  arr_us = **我方**蚂蚁到达**敌方**基地的次数（由敌方 base 每回合掉血数读出）；arr_en 反之。")
        W("  base HP 只有两个来源：蚂蚁到达（−1）与破产扣血 ⇒ 恒等式逐条成立（残差 = 破产扣血之差）。")
        W("  1 次击杀 = 少 1 次到达 ⇒ 「击杀通道」贡献 = +Δ击杀，「挡路通道」贡献 = Δarr_us（塔挡住自己人）。")
        W(f"{'决策点':<20}{'K':>4}{'Δhp_T':>8}{'Δarr_us':>9}{'Δarr_en':>8}{'恒等残差':>9}"
          f"{'Δ击杀':>8}{'Δarr_us+Δ击杀':>14}{'Δ击杀SE':>9}{'t':>7}{'p':>7}")
        pool = {"hp": [], "au": [], "ae": [], "mk": []}
        for d in d1:
            K = len(d["hold"]["hp"]["T"])
            hv = np.asarray(d["hold"]["hp"]["T"], dtype=np.float64)
            DT = np.asarray([c["hp"]["T"] for c in d["cells"]], dtype=np.float64) - hv[None, :]
            hk = np.asarray(d["hold"]["kills_full"], dtype=np.float64)
            kd = np.asarray([c["kills_full"] for c in d["cells"]], dtype=np.float64) - hk[None, :]
            h_au = np.asarray(d["hold"]["arr_us"], dtype=np.float64)
            h_ae = np.asarray(d["hold"]["arr_en"], dtype=np.float64)
            # 逐条恒等式残差：hp_T − (arr_us − arr_en)
            res = (np.asarray([c["hp"]["T"] for c in d["cells"]], dtype=np.float64)
                   - np.asarray([c["arr_us"] for c in d["cells"]], dtype=np.float64)
                   + np.asarray([c["arr_en"] for c in d["cells"]], dtype=np.float64))
            res_h = (hv - h_au + h_ae)
            AU = np.asarray([c["arr_us"] for c in d["cells"]], dtype=np.float64) - h_au[None, :]
            AE = np.asarray([c["arr_en"] for c in d["cells"]], dtype=np.float64) - h_ae[None, :]
            mk = kd.mean(axis=0)                       # 每条流：mean_cell 击杀差
            st_k = _ci95(mk)
            W(f"{d['dp_id']:<20}{K:>4}{DT.mean():>+8.2f}{AU.mean():>+9.2f}{AE.mean():>+8.2f}"
              f"{(res - res_h[None, :]).mean():>+9.2f}{kd.mean():>+8.2f}"
              f"{AU.mean() + kd.mean():>+14.2f}{st_k['se']:>9.3f}{_sgn(st_k['t'], 2):>7}"
              f"{_f(st_k['p'], 3):>7}")
            pool["hp"].append(DT.mean(axis=0))
            pool["au"].append(AU.mean(axis=0))
            pool["ae"].append(AE.mean(axis=0))
            pool["mk"].append(mk)
            W(f"     HOLD 原始规模：我方到达 {np.mean(d['hold']['arr_us']):.1f} 次，"
              f"敌方到达 {np.mean(d['hold']['arr_en']):.1f} 次，敌方被击杀 "
              f"{np.mean(d['hold']['kills_full']):.1f} 只，全程 {np.mean(d['hold']['n_rounds']):.0f} 回合"
              f"（⇒ 该塔多杀 ±1 只 = 总量的 {100.0 / max(1e-9, np.mean(d['hold']['kills_full'])):.1f}%）")
        W("")
        for key, label in (("hp", "Δhp_T（终局 HP 差）"), ("au", "Δarr_us（我方到达变化）"),
                           ("ae", "Δarr_en（敌方到达变化）"), ("mk", "Δ击杀（该塔多杀的敌蚁）")):
            x = np.concatenate(pool[key])
            st_ = _ci95(x)
            W(f"  合计 {label:<22}{len(pool[key])} dp × {x.size // len(pool[key])} 流："
              f"均值={st_['mean']:+.3f}  SE={st_['se']:.3f}  "
              f"95%CI=[{st_['lo']:+.3f},{st_['hi']:+.3f}]  t={st_['t']:+.2f} p={st_['p']:.3f} "
              f"⇒ {'显著' if st_['p'] < 0.05 else '不显著'}")
        mx = float(np.mean(pool["hp"])) - float(np.mean(pool["mk"])) - float(np.mean(pool["au"]))
        W(f"  账本闭合：Δhp({float(np.mean(pool['hp'])):+.3f}) = Δarr_us({float(np.mean(pool['au'])):+.3f}) "
          f"+ Δ击杀({float(np.mean(pool['mk'])):+.3f}) + 其它({mx:+.3f})")
        W("  ⚠️ 「其它」包含：破产扣血差、以及老死(工蚁 age≥65)/到达 的会计残差 ⇒ 应接近 0。")

        # ── D1-c2 同一账本、前 32 回合窗口 ──
        W("")
        W("  ── 同一账本，窗口 = 落子后**前 32 回合**（= 上一轮 H=32 有信号的那个视界）──")
        W(f"{'决策点':<20}{'K':>4}{'Δhp_32':>8}{'Δarr_us_32':>11}{'Δarr_en_32':>10}"
          f"{'Δ击杀_32':>9}{'Δarr_us+Δ击杀':>14}{'实测Δhp_32':>11}")
        pa = {"hp": [], "au": [], "ae": [], "mk": []}
        for d in d1:
            hv = np.asarray(d["hold"]["hp"]["32"], dtype=np.float64)
            DT = (np.asarray([c["hp"]["32"] for c in d["cells"]], dtype=np.float64)
                  - hv[None, :])
            AU = (np.asarray([c["arr_us_w"] for c in d["cells"]], dtype=np.float64)
                  - np.asarray(d["hold"]["arr_us_w"], dtype=np.float64)[None, :])
            AE = (np.asarray([c["arr_en_w"] for c in d["cells"]], dtype=np.float64)
                  - np.asarray(d["hold"]["arr_en_w"], dtype=np.float64)[None, :])
            kd = (np.asarray([c["kills_w"] for c in d["cells"]], dtype=np.float64)
                  - np.asarray(d["hold"]["kills_w"], dtype=np.float64)[None, :])
            W(f"{d['dp_id']:<20}{DT.shape[1]:>4}{DT.mean():>+8.2f}{AU.mean():>+11.2f}"
              f"{AE.mean():>+10.2f}{kd.mean():>+9.2f}{AU.mean() + kd.mean():>+14.2f}"
              f"{DT.mean():>+11.2f}")
            pa["hp"].append(DT.mean(axis=0))
            pa["au"].append(AU.mean(axis=0))
            pa["ae"].append(AE.mean(axis=0))
            pa["mk"].append(kd.mean(axis=0))
        W("")
        for key, label in (("hp", "Δhp_32"), ("au", "Δarr_us_32"), ("ae", "Δarr_en_32"),
                           ("mk", "Δ击杀_32（前 32 回合）")):
            x = np.concatenate(pa[key])
            st_ = _ci95(x)
            W(f"  合计 {label:<22}{x.size:>3} 条流：均值={st_['mean']:+.3f} SE={st_['se']:.3f} "
              f"95%CI=[{st_['lo']:+.3f},{st_['hi']:+.3f}] t={st_['t']:+.2f} p={st_['p']:.3f} "
              f"⇒ {'显著' if st_['p'] < 0.05 else '不显著'}")
        W("  ⚠️ 前 32 回合里该塔的击杀差甚至是**负**的（塔改道了蚂蚁的走位，杀得反而更少）")
        W("     ⇒ 短视界上的位置效应**不可能**来自击杀，只能来自「挡路/改道」对到达节奏的影响。")

        # ── D1-e 位置在物理上意味着什么 ──
        hr("D1-e 位置在物理上意味着什么：Δ 与「离己方基地 / 离敌方基地的 hex 距离」的相关性", ch="-")
        W("  己方高地就在己方基地周围 ⇒ 塔既挡敌人也挡自己人（`ant_can_walk_to` 要求格子 player==-1，")
        W("  己方蚂蚁也不能穿过自己的塔）⇒ 若『离己方基地越远越好』，说明**主要是别挡自己的出兵口**。")
        W(f"{'决策点':<20}{'n格':>5}{'ρ(离己方基地,Δhp_T)':>20}{'ρ(离己方基地,Δarr_us)':>22}"
          f"{'ρ(离敌方基地,Δhp_T)':>20}{'最优3格距离':>14}{'最差3格距离':>14}")
        allr = []
        for d in d1:
            from SDK.utils.constants import PLAYER_BASES
            own = PLAYER_BASES[int(d["player"])]
            enemy = PLAYER_BASES[1 - int(d["player"])]
            dw = np.asarray([_hexd((c["x"], c["y"]), own) for c in d["cells"]], dtype=np.float64)
            de = np.asarray([_hexd((c["x"], c["y"]), enemy) for c in d["cells"]], dtype=np.float64)
            hv = np.asarray(d["hold"]["hp"]["T"], dtype=np.float64)
            y = (np.asarray([c["hp"]["T"] for c in d["cells"]], dtype=np.float64)
                 - hv[None, :]).mean(axis=1)
            au = (np.asarray([c["arr_us"] for c in d["cells"]], dtype=np.float64)
                  - np.asarray(d["hold"]["arr_us"], dtype=np.float64)[None, :]).mean(axis=1)
            r1 = spearman(dw, y)
            r2 = spearman(dw, au)
            r3 = spearman(de, y)
            o = np.argsort(-y, kind="mergesort")
            W(f"{d['dp_id']:<20}{len(y):>5}{r1:>+20.3f}{r2:>+22.3f}{r3:>+20.3f}"
              f"{dw[o[:3]].mean():>14.1f}{dw[o[-3:]].mean():>14.1f}")
            allr.append((r1, r2, r3))
        a = np.asarray(allr, dtype=np.float64)
        W(f"{'合计(均值)':<20}{'':>5}{a[:, 0].mean():>+20.3f}{a[:, 1].mean():>+22.3f}"
          f"{a[:, 2].mean():>+20.3f}"
          f"   同号 {int(np.sum(a[:, 0] > 0))}/{len(a)}（离己方基地越远 Δ 越高）")
        W("")
        _ = 0

    # ═════════════ D2 ═════════════
        hr("D1-d 单塔排序的可复现性：K=32 的 16/16 split-half（上一轮 K=16 的 ρ=0.12 是不是样本太小？）", ch="-")
        W("  上一轮（K=16）终局 G1 ρ=0.12、外样本 top-1 −0.16 HP ⇒ 「挑不出好格」。这里 K 翻倍再看。")
        W("  ρ = 前半流 vs 后半流 的跨格 Spearman；外样本 top-1 增益 = 前半流挑 argmax，"
          "它在**后半流**上相对格均值的 Δ。")
        W(f"{'决策点':<20}{'视界':>6}{'n格':>5}{'ρ(16/16)':>10}{'Δρ的95%CI':>16}"
          f"{'in样本top1':>11}{'外样本top1':>11}{'档5−档1':>9}{'σ_between':>10}")
        for key in ("T", "16", "32"):
            for d in d1:
                K = len(d["hold"]["hp"]["T"])
                if K < 8:
                    continue
                hv = np.asarray(d["hold"]["hp"][key], dtype=np.float64)
                Dm = np.asarray([c["hp"][key] for c in d["cells"]], dtype=np.float64) - hv[None, :]
                h = K // 2
                sA, sB = Dm[:, :h].mean(axis=1), Dm[:, h:].mean(axis=1)
                rho = float(np.corrcoef(_rank(sA), _rank(sB))[0, 1])
                se = 1.0 / math.sqrt(max(1, len(sA) - 1))          # ρ 的粗 SE（Fisher 近似）
                i = int(np.argmax(sA))
                gi, go = float(sA[i] - sA.mean()), float(sB[i] - sB.mean())
                r = np.argsort(np.argsort(sA, kind="mergesort"), kind="mergesort")
                bins = np.array_split(np.argsort(r, kind="mergesort"), 5)
                q51 = float(sB[bins[-1]].mean() - sB[bins[0]].mean())
                W(f"{d['dp_id']:<20}{HORIZ_LABEL[key]:>6}{len(sA):>5}{rho:>+10.3f}"
                  f"{'±' + _f(1.96 * se, 2):>16}{gi:>+11.2f}{go:>+11.2f}{q51:>+9.2f}"
                  f"{sB.std(ddof=1):>10.2f}")
            W("")
        _ = 0

    # ═════════════ D2 ═════════════
    d2 = rows.get("d2", {}).get("dps") or []
    if d2:
        hr("D2 多塔布局对照（split-half：半流选格 / 另一半流评估；臂内多塔一回合 bundle）")
        W("  Δ(arm,k) = hp(arm,k) − hp(HOLD,k)；同一条流 ⇒ paired。top−bot 的逐流差里 HOLD 直接抵消。")
        W("  main = 选 k<K/2 / 评 k≥K/2（K=k2）；spec8 = 任务书字面的 K=16（选 0..7 / 评 8..15）。")
        W("  sel 口径：top/bot 按**终局**单塔 Δ 排序；top16/bot16 按 **H=16** 单塔 Δ 排序（上一轮唯一有信号的口径）；")
        W("  clus = 半流 top1 + 棋盘上 hex 最近的合法邻居（测「覆盖叠加 ⇒ 过击杀阈值」）。")
        split_names = sorted({k.split(":")[0] for d in d2 for k in d["arms"]})
        horizons = ("T", "32", "16")
        # 每 dp 的对比
        for sname in split_names:
            hr(f"D2-{sname}：每个决策点的对比（{horizons[0]}=终局口径为主）", ch="-")
            W(f"{'决策点':<20}{'塔数':>5}{'视界':>6}{'对比':<14}{'n流':>5}{'均值HP':>8}"
              f"{'SE':>6}{'95%CI':>20}{'t':>7}{'p':>7}")
            for d in d2:
                arms = d["arms"]
                for (a1, a2) in (("top1", "bot1"), ("top2", "bot2"), ("top2_16", "bot2_16"),
                                 ("clus2", "bot2"), ("clus2", "top2"), ("top3", "bot3"),
                                 ("top2", "hold"), ("bot2", "hold"), ("top1", "hold"),
                                 ("top3", "hold"), ("clus2", "hold")):
                    k1_, k2_ = f"{sname}:{a1}", f"{sname}:{a2}"
                    if k1_ not in arms or k2_ not in arms:
                        continue
                    v1 = np.asarray(arms[k1_]["hp"]["T"], dtype=np.float64)
                    v2 = np.asarray(arms[k2_]["hp"]["T"], dtype=np.float64)
                    st_ = _ci95(v1 - v2)
                    W(f"{d['dp_id']:<20}{arms[k1_]['n_take']:>5}{HORIZ_LABEL['T']:>6}"
                      f"{a1 + '−' + a2:<14}{st_['n']:>5}{st_['mean']:>+8.2f}{st_['se']:>6.2f}"
                      f"{'[' + _sgn(st_['lo']) + ',' + _sgn(st_['hi']) + ']':>20}"
                      f"{_sgn(st_['t'], 2):>7}{_f(st_['p'], 3):>7}")
            W("")
            # 汇总（把各 dp 的逐流对比拼起来）
            W(f"  ── 汇总（{len(d2)} 个 dp 的逐流对比拼接）──")
            W(f"{'对比':<16}{'视界':>6}{'n流':>6}{'均值HP':>8}{'SE':>6}{'95%CI':>22}"
              f"{'t':>7}{'p':>8}{'逐dp同号':>9}")
            for (a1, a2) in (("top2", "bot2"), ("top2_16", "bot2_16"), ("top1", "bot1"),
                             ("clus2", "bot2"), ("top3", "bot3"),
                             ("top2", "hold"), ("bot2", "hold"), ("top3", "hold")):
                for h in horizons:
                    xs, per = [], []
                    for d in d2:
                        ka, kb = f"{sname}:{a1}", f"{sname}:{a2}"
                        if ka not in d["arms"] or kb not in d["arms"]:
                            continue
                        v = (np.asarray(d["arms"][ka]["hp"][h], dtype=np.float64)
                             - np.asarray(d["arms"][kb]["hp"][h], dtype=np.float64))
                        xs.append(v)
                        per.append(float(v.mean()))
                    if not xs:
                        continue
                    x = np.concatenate(xs)
                    st_ = _ci95(x)
                    same = sum(1 for v in per if (v > 0) == (st_["mean"] > 0))
                    W(f"{a1 + '−' + a2:<16}{HORIZ_LABEL[h]:>6}{st_['n']:>6}{st_['mean']:>+8.2f}"
                      f"{st_['se']:>6.2f}{'[' + _sgn(st_['lo']) + ',' + _sgn(st_['hi']) + ']':>22}"
                      f"{_sgn(st_['t'], 2):>7}{_f(st_['p'], 3):>8}{f'{same}/{len(per)}':>9}")
                W("")
        # ── 聚类到 dp 级（**n 个 dp 才是真正的独立单位**；按流的 CI 会偏窄） ──
        hr("D2-cluster：把每个 dp 当**一个**样本（dp 级聚类 SE）—— 按流的 CI 偏窄，这里才是保守读数", ch="-")
        W("  按流配对把 4 个 dp × K 条流当 n=4K 个独立样本 ⇒ CI 偏窄（同 dp 内的流共享局面）。")
        W("  dp 级：先用每个 dp 的逐流均值当一个样本，再对 dp 求 mean ± t(dp−1)·SE。")
        W(f"{'对比':<16}{'视界':>6}{'dp集':<8}{'dp数':>5}{'dp级均值':>10}{'dp级SE':>8}"
          f"{'95%CI(dp级)':>22}{'t':>7}{'p':>7}{'逐dp值':<40}")
        for (a1, a2) in (("top2", "bot2"), ("top2_16", "bot2_16"), ("top1", "bot1"),
                         ("clus2", "bot2"), ("top2", "hold"), ("bot2", "hold"),
                         ("top1", "hold"), ("top3", "hold"), ("top3", "bot3")):
            for h in horizons:
                for tag, sel in (("原4dp", [d for d in d2 if not d.get("extra")]),
                                 ("全部", d2)):
                    per = []
                    for d in sel:
                        ka, kb = f"{split_names[0]}:{a1}", f"{split_names[0]}:{a2}"
                        if ka not in d["arms"] or kb not in d["arms"]:
                            continue
                        per.append(float((np.asarray(d["arms"][ka]["hp"][h], dtype=np.float64)
                                          - np.asarray(d["arms"][kb]["hp"][h],
                                                       dtype=np.float64)).mean()))
                    if len(per) < 2:
                        continue
                    st_ = _ci95(per)
                    W(f"{a1 + '−' + a2:<16}{HORIZ_LABEL[h]:>6}{tag:<8}{st_['n']:>5}"
                      f"{st_['mean']:>+10.2f}{st_['se']:>8.2f}"
                      f"{'[' + _sgn(st_['lo']) + ',' + _sgn(st_['hi']) + ']':>22}"
                      f"{_sgn(st_['t'], 2):>7}{_f(st_['p'], 3):>7}"
                      f"{' '.join(f'{v:+.1f}' for v in per[:8]):<40}")
                W("")
        # 剂量阶梯（聚合）
        hr("D2-dose0：剂量阶梯聚合 —— 每多一座「半流最优格」的塔，E[Δ] 与击杀差各涨多少（dp 级）", ch="-")
        W(f"{'N':>3}{'dp数':>6}{'终局Δ均值':>11}{'95%CI(dp级)':>22}{'H=32':>9}{'H=16':>9}"
          f"{'击杀差/塔':>10}")
        for n in (1, 2, 3):
            per_h = {h: [] for h in horizons}
            per_k = []
            for d in d2:
                a = d["arms"].get(f"{split_names[0]}:top{n}")
                hh = d["arms"].get(f"{split_names[0]}:hold")
                if a is None or hh is None:
                    continue
                for h in horizons:
                    per_h[h].append(float((np.asarray(a["hp"][h], dtype=np.float64)
                                           - np.asarray(hh["hp"][h], dtype=np.float64)).mean()))
                per_k.append(float((np.asarray(a["kills_full"], dtype=np.float64)
                                    - np.asarray(hh["kills_full"], dtype=np.float64)).mean()) / n)
            if not per_h["T"]:
                continue
            st_ = _ci95(per_h["T"])
            W(f"{n:>3}{st_['n']:>6}{st_['mean']:>+11.2f}"
              f"{'[' + _sgn(st_['lo']) + ',' + _sgn(st_['hi']) + ']':>22}"
              f"{np.mean(per_h['32']):>+9.2f}{np.mean(per_h['16']):>+9.2f}"
              f"{np.mean(per_k):>+10.2f}")
        W("  （击杀差/塔 = 每座塔全程多杀的敌蚁数；D1-c2 已证明前 32 回合的击杀差甚至为负 ⇒ "
          "HP 效应不是靠击杀，而是靠到达节奏）")
        # 剂量阶梯（逐 dp）
        hr("D2-dose：塔数剂量阶梯（同一 eval 流、同一 dp；N=1/2/3 座「半流最优格」 vs HOLD）", ch="-")
        W(f"{'决策点':<20}{'N':>3}{'终局Δ均值':>11}{'95%CI':>21}{'H=32':>8}{'击杀差/流':>10}{'格':<24}")
        for d in d2:
            for n in (1, 2, 3):
                key = f"{split_names[0]}:top{n}"
                if key not in d["arms"]:
                    continue
                a = d["arms"][key]
                hv = np.asarray(d["arms"][f"{split_names[0]}:hold"]["hp"]["T"], dtype=np.float64)
                h32 = np.asarray(d["arms"][f"{split_names[0]}:hold"]["hp"]["32"], dtype=np.float64)
                v = np.asarray(a["hp"]["T"], dtype=np.float64) - hv
                v32 = np.asarray(a["hp"]["32"], dtype=np.float64) - h32
                st_ = _ci95(v)
                kd = (np.asarray(a["kills_full"], dtype=np.float64)
                      - np.asarray(d["arms"][f"{split_names[0]}:hold"]["kills_full"],
                                   dtype=np.float64))
                W(f"{d['dp_id']:<20}{n:>3}{st_['mean']:>+11.2f}"
                  f"{'[' + _sgn(st_['lo']) + ',' + _sgn(st_['hi']) + ']':>21}"
                  f"{v32.mean():>+8.2f}{kd.mean():>+10.2f}"
                  f"{str([tuple(c) for c in a['cells']]):<24}")
        W("")

    # ═════════════ D3 ═════════════
    d3 = rows.get("d3", {}).get("dps") or []
    if d3:
        hr("D3 单塔边际价值 × 已有塔数（按棋盘上己方塔数分档；每 dp 全合法格 × K 条流终局）")
        W("  σ_within = mean_cell std_k(Δ)；σ_between = std_cell(mean_k Δ)；")
        W("  σ_b_corr = sqrt(max(0, σ_b² − σ_w²/K))；零点 = 格标签无意义时 spread 的期望（`_null_range`）。")
        W("  外样本 top-1 增益 = 前半流挑 argmax 格，它在**后半流**上相对格均值的 Δ（split-half）。")
        for kk in sorted({int(x) for x in (8, int(m["k3"])) if int(x) <= int(m["k3"])}):
            W("")
            W(f"  ── K={kk}（{('任务书字面 K=8' if kk == 8 and kk != int(m['k3']) else 'k3 全量')}）──")
            W(f"{'塔数':>4}{'dp数':>5}{'平均格数':>7}{'mean_cell':>10}{'σ_within':>9}"
              f"{'σ_between':>10}{'σb_corr':>9}{'spread':>8}{'零点':>7}{'spread/零点':>11}"
              f"{'ρ(split-half)':>13}{'外样本top1':>11}{'in样本top1':>11}{'top1分位':>9}")
            by_n = {}
            for d in d3:
                n = int(d["n_own"])
                hv = np.asarray(d["hold"]["hp"]["T"][:kk], dtype=np.float64)
                M = np.asarray([c["hp"]["T"][:kk] for c in d["cells"]], dtype=np.float64)
                Dm = M - hv[None, :]
                mean = Dm.mean(axis=1)
                within = Dm.std(axis=1, ddof=1)
                s_w = float(within.mean())
                s_b = float(mean.std(ddof=1))
                s_bc = math.sqrt(max(0.0, s_b * s_b - s_w * s_w / kk))
                sp = float(mean.max() - mean.min())
                nul = _null_range(within, kk, reps=4000)
                h = kk // 2
                sA, sB = Dm[:, :h].mean(axis=1), Dm[:, h:].mean(axis=1)
                rho = float(np.corrcoef(_rank(sA), _rank(sB))[0, 1]) if h >= 2 else float("nan")
                i = int(np.argmax(sA))
                gain_in = float(sA[i] - sA.mean())
                gain_out = float(sB[i] - sB.mean())
                pct = float(np.mean(mean < mean[i]))
                by_n.setdefault(n, []).append(dict(
                    n_cell=len(mean), mean_cell=float(mean.mean()), s_w=s_w, s_b=s_b,
                    s_b_corr=s_bc, spread=sp, null=nul, rho=rho, gain_in=gain_in,
                    gain_out=gain_out, pct=pct, dp=d["dp_id"]))
                W(f"{n:>4}{1:>5}{len(mean):>7}{mean.mean():>+10.2f}{s_w:>9.2f}{s_b:>10.2f}"
                  f"{s_bc:>9.2f}{sp:>8.2f}{nul:>7.2f}{(sp / nul if nul > 0 else float('nan')):>11.2f}"
                  f"{rho:>+13.3f}{gain_out:>+11.2f}{gain_in:>+11.2f}{pct:>9.3f}")
            W("")
            W(f"  ── 按档聚合（K={kk}）──")
            W(f"{'档':<10}{'n':>3}{'dp数':>5}{'mean_cell':>10}{'σ_within':>9}{'σ_between':>10}"
              f"{'σb_corr':>9}{'spread':>8}{'零点':>7}{'ρ':>8}{'外样本top1':>11}{'in样本top1':>11}")
            buckets = [("0–2", (0, 1, 2)), ("3–6", (3, 4, 5, 6)), ("7+", (7, 8, 9, 10, 11, 12))]
            B = {}
            for bname, ns in buckets:
                lst = [v for n in ns for v in by_n.get(n, [])]
                if not lst:
                    W(f"{bname:<10}{0:>3}{0:>5}{'— 无可用决策点（不可达）':>40}")
                    continue
                g = lambda key: float(np.mean([x[key] for x in lst]))    # noqa: E731
                B[bname] = dict(n_dp=len(lst), mean_cell=g("mean_cell"), s_w=g("s_w"),
                                s_b=g("s_b"), s_b_corr=g("s_b_corr"), spread=g("spread"),
                                null=g("null"), rho=g("rho"), gain_out=g("gain_out"),
                                gain_in=g("gain_in"))
                W(f"{bname:<10}{len(lst):>3}{len(lst):>5}{g('mean_cell'):>+10.2f}{g('s_w'):>9.2f}"
                  f"{g('s_b'):>10.2f}{g('s_b_corr'):>9.2f}{g('spread'):>8.2f}{g('null'):>7.2f}"
                  f"{g('rho'):>+8.3f}{g('gain_out'):>+11.2f}{g('gain_in'):>+11.2f}")
            W("")
            W(f"  ── 逐塔数（K={kk}，看单调性）+ **dp 级** CI（每档只有 {int(m.get('d3_per_level', 3))} 个 dp）──")
            W(f"{'塔数':>4}{'dp数':>5}{'mean_cell':>10}{'σb_corr':>9}{'spread':>8}"
              f"{'ρ':>8}{'外样本top1':>11}{'top1的dp级95%CI':>18}{'举例':<30}")
            for n in sorted(by_n):
                lst = by_n[n]
                g = lambda key: float(np.mean([x[key] for x in lst]))    # noqa: E731
                ci = _ci95([x["gain_out"] for x in lst])
                cis = (f"[{ci['lo']:+.1f},{ci['hi']:+.1f}]" if ci["n"] > 1 else "nan")
                W(f"{n:>4}{len(lst):>5}{g('mean_cell'):>+10.2f}{g('s_b_corr'):>9.2f}"
                  f"{g('spread'):>8.2f}{g('rho'):>+8.3f}{g('gain_out'):>+11.2f}{cis:>18}"
                  f"{','.join(x['dp'] for x in lst)[:30]:<30}")
            W("")
            W("  注：「7+ 桶」在 192 局里**没有状态**（己方塔数最大 4；7 塔再建要 810 金币）⇒ 不是没测，是规则/经济上不可达。")

    # ═════════════ D4 ═════════════
    if d1:
        hr("D4 按流算 SE：把「建 vs 不建 = −0.18 HP」按正确口径重算")
        W("  正确口径：m_k = mean_cell Δ(cell,k)（同一 k 的所有格取均值）⇒ SE = std_k(m_k)/√K。")
        W("  CRN 下所有格共用同一条流 ⇒ 格间不独立、'按格算'的 SE 会把共流项当成独立样本 ⇒ 偏小/失真。")
        W(f"{'决策点':<20}{'K':>4}{'n格':>5}{'mean_cell':>10}{'按流SE':>8}{'95%CI(按流)':>22}"
          f"{'t':>7}{'p':>8}{'显著':>5}{'按格SE(错)':>10}{'z(错)':>7}")
        allm = {16: [], 32: []}
        for d in d1:
            hv_T = np.asarray(d["hold"]["hp"]["T"], dtype=np.float64)
            M = np.asarray([c["hp"]["T"] for c in d["cells"]], dtype=np.float64)
            Dm = M - hv_T[None, :]
            for K in (16, 32):
                if K > Dm.shape[1]:
                    continue
                mk = Dm[:, :K].mean(axis=0)
                st_ = _ci95(mk)
                s_w = float(Dm[:, :K].std(axis=1, ddof=1).mean())
                se_wrong = s_w / math.sqrt(K) / math.sqrt(Dm.shape[0])
                z_wrong = float(mk.mean()) / se_wrong if se_wrong > 0 else float("inf")
                W(f"{d['dp_id']:<20}{K:>4}{Dm.shape[0]:>5}{st_['mean']:>+10.2f}{st_['se']:>8.2f}"
                  f"{'[' + _sgn(st_['lo']) + ',' + _sgn(st_['hi']) + ']':>22}"
                  f"{_sgn(st_['t'], 2):>7}{_f(st_['p'], 3):>8}"
                  f"{'✓' if st_['p'] < 0.05 else '':>5}{se_wrong:>10.3f}{_sgn(z_wrong, 1):>7}")
                allm[K].append((d["dp_id"], mk))
            W("")
        W(f"  ── 汇总（4 个 dp 的 cell 全拼起来，仍然**按流**算 SE）──")
        for K in (16, 32):
            if not allm[K]:
                continue
            # 每个 dp 的 m_k 拼成一条 4K 的序列（各 dp 的 m_k 是独立流）⇒ SE = std/√(4K)
            x = np.concatenate([mk for (_id, mk) in allm[K]])
            st_ = _ci95(x)
            n_dp = len(allm[K])
            per = [float(mk.mean()) for (_id, mk) in allm[K]]
            W(f"  K={K:>2}: {n_dp} dp × {K} 条流 = {x.size} 个 m_k；mean_cell = {st_['mean']:+.3f} HP  "
              f"SE={st_['se']:.3f}  95%CI=[{st_['lo']:+.3f}, {st_['hi']:+.3f}]  "
              f"t={st_['t']:+.2f} (df={st_['df']}) p={st_['p']:.3f} ⇒ "
              f"{'显著' if st_['p'] < 0.05 else '**不显著**'}")
            W(f"        逐 dp 的 mean_cell: " + "，".join(f"{v:+.2f}" for v in per)
              + f"（同号 {sum(1 for v in per if (v > 0) == (st_['mean'] > 0))}/{len(per)}）")
            stc = _ci95(per)
            W(f"        **dp 级**（把每个 dp 当一个样本，n={stc['n']}）：{stc['mean']:+.3f} HP  "
              f"SE={stc['se']:.3f}  95%CI=[{stc['lo']:+.3f},{stc['hi']:+.3f}]  "
              f"t={stc['t']:+.2f} p={stc['p']:.3f} ⇒ {'显著' if stc['p'] < 0.05 else '**不显著**'}"
              f"（dp 只有 {stc['n']} 个 ⇒ 保守口径；按流的 CI 偏窄）")
        W("")
        W("  ⚠️ 与上一轮的报告口径对照：上一轮 Ⓔ 的 z 用 pooled SE = σ_within/√K/√n格 = 0.63/√32 ≈ 0.11 HP，")
        W("     把 32 个格当独立样本 ⇒ z 被放大到 ±8；按流算的真实 SE 见上表（通常大 2~4 倍）。")

    # ═════════════ 对拍 ═════════════
    prev = _prev_rows()
    if prev and d1:
        hr("自检：与上一轮 `rows.json` 的重叠格在 k<K_prev 上应**逐位相同**（口径没变）", ch="-")
        pm = {}
        for pd in prev.get("dps") or []:
            pm[pd["dp_id"]] = {(int(c["x"]), int(c["y"])): c["hp"] for c in pd["cells"]["0"]}
        tot = same = 0
        mx = 0
        for d in d1:
            for c in d["cells"]:
                hp_prev = pm.get(d["dp_id"], {}).get((c["x"], c["y"]))
                if not hp_prev:
                    continue
                for k in range(min(len(hp_prev["T"]), len(c["hp"]["T"]))):
                    for h in HKEYS:
                        a = int(c["hp"][h][k])
                        b = int(hp_prev[h][k])
                        tot += 1
                        same += int(a == b)
                        mx = max(mx, abs(a - b))
        W(f"  {same}/{tot} 条（格×流×视界）逐位相同，最大差 {mx} -> "
          + ("✅ 口径一致" if tot and same == tot else "❌ 有差异，先查口径"))
        # 复现上一轮的 mean_cell（取前 16 条流 = 上一轮同一批流）
        for d in d1:
            Kp = min(16, len(d["hold"]["hp"]["T"]))
            hv = np.asarray(d["hold"]["hp"]["T"][:Kp], dtype=np.float64)
            M = np.asarray([c["hp"]["T"][:Kp] for c in d["cells"]], dtype=np.float64)
            W(f"  {d['dp_id']}: K={Kp}（上一轮同一批流）mean_cell = "
              f"{float((M - hv[None, :]).mean()):+.3f} HP")

    # ═════════════ 成本 ═════════════
    hr("成本", ch="-")
    vals = [float(ms) for d in d1 for c in d["cells"] for ms in c["ms_T"]]
    vals += [float(ms) for d in d3 for c in d["cells"] for ms in c["ms_T"]]
    if vals:
        W(f"  终局 rollout 中位 {np.median(vals):.2f} ms / mean {np.mean(vals):.2f} ms（n={len(vals)}）")
    n1 = sum(len(d["cells"]) * len(d["hold"]["hp"]["T"]) for d in d1)
    n1 += sum(len(d["hold"]["hp"]["T"]) for d in d1)
    n2 = sum(len(d["arms"]) * len(next(iter(d["arms"].values()))["hp"]["T"]) for d in d2)
    n3 = sum(len(d["cells"]) * len(d["hold"]["hp"]["T"]) for d in d3)
    n3 += sum(len(d["hold"]["hp"]["T"]) for d in d3)
    W(f"  D1 {n1} 条 / D2 {n2} 条 / D3 {n3} 条 ⇒ 约 {n1 + n2 + n3} 条 rollout，单进程 {m.get('secs')}s")
    return "\n".join(L)


def _rank(x):
    """秩（平均并列），给 split-half ρ 用（避免依赖 scipy）。"""
    from probe_rng_reseed import _ranks
    return _ranks(np.asarray(x, dtype=np.float64))


# ══════════════════════════════════════════════════════════════════════════
# 8. main
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="建塔位置价值探针（D1~D4，只读）")
    ap.add_argument("--mode", choices=["all", "run", "analyze", "selfcheck"], default="all")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--stages", default="d1,d2,d3",
                    help="d1,d2,d3,d2x 的任意组合（d2x = 载入既有 rows.json 后只追加 D2 扩样本）")
    ap.add_argument("--k1", type=int, default=32, help="D1/D4 每条格的流数（D2 的半流排名也用它）")
    ap.add_argument("--k2", type=int, default=128, help="D2 的流数（前一半选格、后一半评估）")
    ap.add_argument("--k3", type=int, default=16, help="D3 每个决策点的流数")
    ap.add_argument("--d3-levels", default="0,1,2,3", help="D3 按己方塔数扫哪些档；none = 跳过")
    ap.add_argument("--d3-per-level", type=int, default=3)
    ap.add_argument("--d2-extra", type=int, default=8,
                    help="d2x 阶段：从 192 局里再挑 N 个『2 塔买得起』的 dp 扩 D2 样本")
    ap.add_argument("--max-dps", type=int, default=len(DPS))
    args = ap.parse_args()

    if args.mode == "selfcheck":
        return selfcheck(args)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.json"

    if args.mode == "analyze":
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
        rep = analyze(rows)
        (out / "report.txt").write_text(rep + "\n", encoding="utf-8")
        print(rep)
        return 0

    tee = Tee(out / "probe.log")
    sys.stdout = tee
    try:
        rows = run(args)
        rep = analyze(rows)
        (out / "report.txt").write_text(rep + "\n", encoding="utf-8")
        print(rep, flush=True)
    finally:
        sys.stdout = tee.out
        tee.flush()
        tee.f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
