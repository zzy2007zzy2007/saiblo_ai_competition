# -*- coding: utf-8 -*-
"""**击杀数 vs 施法位置** + **两个代理裁判下的选择器对照**（只读探针，一轮收口）。

上游
----
* 复用（**唯一**的引擎/replay 口径来源）：`code/test_match/probe_rng_reseed.py` ——
  `bootstrap_rng(rng_engine.enable) / Replayer / legal_cells / derive_rng_state / load_models /
  rollout / spearman / OP_LIGHT / CLASS_LIGHT`，RNG 接口一行都不新建；
* 位置网分数：`probe_rng_reseed_allcells.pos_action_map`；
* 值网读数：`probe_value_vs_hp.make_value_fn`（`tanh(value)`，与 HP 同视角）；
* 击杀口径：**直接 import** `my_ai.az_intent.az_selfplay._ant_kill_snapshot /
  `_kills_from_snapshot`（`消失 = 击杀 + 老死(工蚁 age>=65) + 抵达(基地掉血)`），不自造口径。

问题
----
值网 `V(s)` 偏好**靠敌方基地**的闪电落点，而 `Δhp_us@32` 不支持（`docs/value_vs_hp_agreement_20261115.md`，
残差对距离 `d_opp` 回归 t≈−10~−12）。**这可能不是偏差而是真机制**：敌蚁刚出生时在兵营附近扎堆，
一发范围闪电打到的数量更多；快到我方基地时已经散开。
⇒ 本探针直接数**每次施法的击杀数**，看它是否随 `d_opp` 单调。

① 击杀数 × 位置（成本秒级）
--------------------------
* 决策点：从 `training_history/collect_v3_full/*.replay.json` 现扫，条件
  `round∈[150,299] ∧ coins≥90 ∧ 闪电冷却==0 ∧ 合法闪电格≥15 ∧ 合法建塔格≥8 ∧ remain≥70`，
  按 round 四个 band 各取 4 个 ⇒ 16 个 dp（`--mode scan` 落 `dps.json`，之后免费复用）；
* 每个 dp：合法闪电格按**到敌方基地的 hex 距离 `d_opp`** 排序，取三分位
  （近敌基地 / 中路 / 近我基地）各 **5 格**；
* 每格 **K=64 条流**（`derive_rng_state(dp_id, k)`，**格与格共用流 = CRN**），
  放一发 `USE_LIGHTNING_STORM` → 跑到 **H=32**（顺带终局），**逐回合**用
  `_kills_from_snapshot` 数击杀（含施法那一回合，快照取在**落子前**）；
* 读数：三档「每次施法击杀数」均值 + **按流配对 CI**（`d = 档均值(near) − 档均值(own)`，
  逐 `(dp, k)` 配对，SE 同时给 naive 与 **按 dp 聚类**两种）、`kills ~ d_opp` 的
  组内（dp 固定效应）回归斜率/逐 dp Spearman；同表并列 `Δhp_us@32`（看击杀与 HP 是否同向）。

② 两个裁判（**都只是代理**，只有 A/B 是真裁判）
---------------------------------------------
* 同一批 16 dp × 8 格（4 posnet-top + 4 均匀，**建塔类 0**）× K=32，跑到终局，记逐回合 hp 时间线；
* **J1 = 双方静默**（现有 idle 口径 = 落子后双方全 HOLD）；
* **J2 = 我方静默 + 对手每回合随机合法单动作**（`make_position_masks` + `make_class_mask`
  在 `{建塔0, 闪电17, EMP18, 偏转19, 闪避20}` 里均匀挑一类、再均匀挑一格；抽不到就 HOLD。
  随机源 = 独立的 `numpy.default_rng(derive_rng_state(dp_id,k,"opp"))`，与引擎 RNG 无关）；
* 三个选择器（**同一裁判内**，split-half 选/评，HP 当值）：`HP@32` / `V(s_32)` / 随机；
* 判据位置：J1、J2 各自给出选择器排名，并**明确写死**「J2 也只是代理」。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING="utf-8"; $env:AZAI_TORCH_THREADS="1"
& $py -u code/test_match/probe_kills_by_position.py --mode all --workers 4 `
    --out match_results/kills_by_position_20261115
# 只重跑分析（复用 rows.json，秒级）
& $py -u code/test_match/probe_kills_by_position.py --mode analyze `
    --out match_results/kills_by_position_20261115
# 串并行对拍（同一条代码路径，只差 --workers）
& $py -u code/test_match/probe_kills_by_position.py --mode speedtest `
    --out match_results/kills_by_position_20261115/_speed
```

纪律
----
纯只读：不改 `code/my_ai/`、不改引擎、不新建 pyd；`--workers` 默认 4（机器上还有 8-worker 采集）；
worker 内 `torch.set_num_threads(1)` 且**先** `rng_engine.enable()`；SE 按流算（CRN）；
`--workers 1` 走同一条代码路径 ⇒ 与并行逐位等价（`--mode speedtest` 对拍）。
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from probe_rng_reseed import (  # noqa: E402
    CLASS_BUILD,
    CLASS_LIGHT,
    DATA_DIR,
    DEFAULT_CKPT,
    MAX_ROUNDS,
    OP_LIGHT,
    REPO,
    Replayer,
    _op,
    bootstrap_rng,
    derive_rng_state,
    hp_diff,
    legal_cells,
    load_models,
    rollout,
    spearman,
)
from probe_rng_reseed_allcells import pos_action_map  # noqa: E402

DEFAULT_OUT = REPO / "match_results" / "kills_by_position_20261115"

BANDS = ((150, 185), (185, 220), (220, 255), (255, 300))
KILL_BANDS = ("near", "mid", "own")          # 近敌基地 / 中路 / 近我基地（按 d_opp 升序）
BAND_CN = {"near": "近敌基地", "mid": "中路", "own": "近我基地"}
HP_SCALE = 20.0
OPP_CLASSES = (0, 17, 18, 19, 20)            # 建塔 / 闪电 / EMP / 偏转 / 闪避（位置类，安全）
N_SPLIT = 200


# ══════════════════════════════════════════════════════════════════════════
# 0. 击杀口径：**直接复用** az_selfplay（worker 内 import，避免父进程提前碰引擎）
# ══════════════════════════════════════════════════════════════════════════
_KAPI: dict = {"snap": None, "kills": None}


def _kill_api() -> tuple:
    if _KAPI["snap"] is None:
        from my_ai.az_intent import az_selfplay as az
        _KAPI["snap"] = az._ant_kill_snapshot
        _KAPI["kills"] = az._kills_from_snapshot
    return _KAPI["snap"], _KAPI["kills"]


def _snap(s) -> tuple:
    return _kill_api()[0](s)


def _kills(snapshot, after, victim: int) -> int:
    return int(_kill_api()[1](snapshot, after, int(victim)))


# ══════════════════════════════════════════════════════════════════════════
# 1. 决策点扫描（现扫，`dps.json` 缓存）
# ══════════════════════════════════════════════════════════════════════════
def _geo(st, player: int, x: int, y: int) -> dict:
    from SDK.utils.constants import PATH_CELLS
    from SDK.utils.geometry import hex_distance
    b_own, b_opp = st.bases[player], st.bases[1 - player]
    mid = [p for p in PATH_CELLS if int(p[0]) == 9] or list(PATH_CELLS)
    # **机制量**：施法瞬间落在半径 3 内的敌方蚂蚁数（引擎口径 `distance(...) <= 3`）
    cover = sum(1 for a in st.ants_of(1 - player)
                if hex_distance(x, y, int(a.x), int(a.y)) <= 3)
    return dict(
        d_opp=int(hex_distance(x, y, int(b_opp.x), int(b_opp.y))),
        d_own=int(hex_distance(x, y, int(b_own.x), int(b_own.y))),
        d_mid=int(min(hex_distance(x, y, int(p[0]), int(p[1])) for p in mid)),
        cover=int(cover),
    )


def scan_dps(n_want: int, max_games: int = 80, verbose: bool = True) -> list:
    """扫中局决策点：闪电可放 + 合法格够多 + 离终局足够远；按 round 四个 band 填。"""
    t0 = time.time()
    per_band: dict = {b: [] for b in range(len(BANDS))}
    games = 0
    for p in sorted(DATA_DIR.glob("*.replay.json")):
        if games >= max_games:
            break
        j = json.loads(p.read_text(encoding="utf-8"))
        seed = int(j["seed"])
        rounds = int((j.get("result") or {}).get("rounds") or len(j["steps"]))
        if rounds < 330:
            continue
        games += 1
        rp = Replayer(seed)
        cur = rp.st
        for r in range(0, 300):
            rec = rp.by_round.get(r)
            if rec is None or cur.terminal:
                break
            if 150 <= r <= 299 and rounds - r >= 70:
                for pl in (0, 1):
                    if int(cur.coins[pl]) < 90:
                        continue
                    if int(cur.weapon_cooldowns[pl, 1]) != 0:
                        continue
                    nl = len(legal_cells(cur, pl, CLASS_LIGHT))
                    if nl < 15:
                        continue
                    nb = len(legal_cells(cur, pl, CLASS_BUILD))
                    if nb < 8:
                        continue
                    bi = next(i for i, (lo, hi) in enumerate(BANDS) if lo <= r < hi)
                    per_band[bi].append(dict(seed=seed, round=int(r), player=int(pl),
                                             rounds=int(rounds), remain=int(rounds - r),
                                             coins=int(cur.coins[pl]), n_light=nl, n_build=nb))
            for pl in (0, 1):
                ops = [_op(t, a0, a1) for (t, a0, a1) in rec[f"op{pl}"]]
                if ops:
                    cur.apply_operation_list(pl, ops)
            if not cur.terminal:
                cur.advance_round()
        if all(len(v) >= 4 for v in per_band.values()) and games >= 12:
            break
    picked: list = []
    used_seeds: set = set()
    want = max(1, int(n_want))
    while len(picked) < want:
        progressed = False
        for bi in range(len(BANDS)):
            if len(picked) >= want:
                break
            cand = [c for c in per_band[bi] if c["seed"] not in used_seeds]
            if not cand:
                continue
            cand.sort(key=lambda c: (-c["remain"], c["seed"], c["round"], c["player"]))
            best = cand[0]
            picked.append(best)
            used_seeds.add(best["seed"])
            progressed = True
        if not progressed:                 # band 里有 seed 复用不可行 ⇒ 允许同 seed 不同 round
            for bi in range(len(BANDS)):
                if len(picked) >= want:
                    break
                cand = [c for c in per_band[bi] if all(c["seed"] != q["seed"] or c["round"] != q["round"]
                                                       for q in picked)]
                if not cand:
                    continue
                cand.sort(key=lambda c: (-c["remain"], c["seed"], c["round"]))
                picked.append(cand[0])
        if not progressed and not any(c for v in per_band.values() for c in v):
            break
        if not progressed:
            break
    for d in picked:
        d["dp_id"] = f"s{d['seed']}r{d['round']}p{d['player']}"
    if verbose:
        print(f"[scan] {games} 局、{time.time() - t0:.1f}s ⇒ {len(picked)} 个决策点", flush=True)
        for d in picked:
            print(f"[scan]   {d['dp_id']} remain={d['remain']} coins={d['coins']} "
                  f"闪电格={d['n_light']} 建塔格={d['n_build']}", flush=True)
    return picked


# ══════════════════════════════════════════════════════════════════════════
# 2. 单条 rollout：落子 → 逐回合数击杀 / 记 hp / 可选对手随机
# ══════════════════════════════════════════════════════════════════════════
def _rand_opp_op(s, opp: int, rng, hold_p: float = 0.5):
    """对手随机**合法单动作**（`make_position_masks` + `make_class_mask`），抽不到就 HOLD。"""
    from my_ai.decoder import (CHANNEL_TO_SUPER_WEAPON, SUPER_WEAPON_TO_OP_TYPE,
                               make_class_mask, make_position_masks)
    pm = make_position_masks(s, opp, intent_decoding=False)
    cm = make_class_mask(s, opp, position_mask=pm, intent_decoding=False)
    cand = [c for c in OPP_CLASSES if c < len(cm) and bool(cm[c])]
    if not cand or float(rng.random()) < hold_p:
        return None
    cls = int(cand[int(rng.integers(len(cand)))])
    cells = np.argwhere(pm[cls])
    if cells.size == 0:
        return None
    x, y = int(cells[int(rng.integers(len(cells)))][0]), int(cells[int(rng.integers(len(cells)))][1])
    if cls == 0:
        ot = 11                                    # OperationType.BUILD_TOWER
    else:
        ot = int(SUPER_WEAPON_TO_OP_TYPE[CHANNEL_TO_SUPER_WEAPON[cls]])
    ops = [_op(ot, x, y)]
    s.apply_operation_list(opp, ops)
    return (ot, x, y)


def _roll(st, player: int, act, rng_state: int, *, H: int = 32, want_kills: bool = False,
          opp_cfg: dict | None = None, vhook=None, timeline: bool = False,
          keep: int = 0) -> dict:
    """克隆 → `set_rng_state(rng_state)` → 落子（可选）→ 逐回合推进。

    * `act=None` ⇒ HOLD 基线；`act=(op, x, y)` ⇒ 该动作（**只**落一次）；
    * `want_kills` ⇒ 逐回合 `_kills_from_snapshot`（第一窗的快照取在**落子之前**，
      覆盖「施法 + 对手动作 + 本回合结算」，与 `az_selfplay` 的决策快照口径一致）；
    * `opp_cfg` ⇒ 每回合先让对手随机出一招（J2），`rng` 是独立流；
    * `vhook` ⇒ 在记录 H 视界 HP 的**同一时刻、同一状态**上取值网（`V(s_H)`）；
    * `timeline` ⇒ 逐回合 `(回合偏移, hp_us-hp_opp, 累计击杀)`；
    * `keep` ⇒ 额外保留中间快照（调试用，0 = 不保留）。
    """
    t0 = time.perf_counter()
    s = st.clone()
    g = s._g
    g.set_rng_state(int(rng_state))
    s._cache.clear()
    snap_now = _snap(s) if want_kills else None      # ← **落子前**的快照
    snap0 = snap_now
    applied = None
    if act is not None:
        before = (len(s.towers), int(s.super_weapon_usage[player]), int(s.coins[player]))
        s.apply_operation_list(player, [_op(act[0], act[1], act[2])])
        after = (len(s.towers), int(s.super_weapon_usage[player]), int(s.coins[player]))
        applied = before != after
    out = dict(hp={}, term={}, kills_me=0, kills_opp=0, tl=[], ms_setup=0.0,
               opp_ops=0, opp_err=0, applied=applied, v=None, n_rounds=0, draw=[])
    n = 0
    km = ko = 0
    while True:
        if n == int(H) and str(H) not in out["hp"]:
            out["hp"][str(H)] = int(hp_diff(s, player))
            out["term"][str(H)] = bool(s.terminal)
            if vhook is not None:
                out["v"] = float(vhook(s))
        if timeline:
            out["tl"].append([int(n), int(hp_diff(s, player)), int(km), int(ko)])
        if s.terminal or n >= MAX_ROUNDS:
            break
        if opp_cfg is not None:
            try:
                got = _rand_opp_op(s, 1 - player, opp_cfg["rng"], opp_cfg.get("hold_p", 0.5))
            except Exception:                       # noqa: BLE001 —— 对手随机绝不允许炸掉采集
                got = None
                out["opp_err"] += 1
            if got is not None:
                out["opp_ops"] += 1
        if want_kills:
            if n == 0:
                snap_now = snap0
            else:
                snap_now = _snap(s)
        if keep:
            out["draw"].append(int(g.get_rng_state()))
        s.advance_round()
        n += 1
        if want_kills:
            km += _kills(snap_now, s, 1 - player)
            ko += _kills(snap_now, s, player)
    out["n_rounds"] = n
    if str(H) not in out["hp"]:                     # 提前终局 ⇒ 按终局读（term=True 标注）
        out["hp"][str(H)] = int(hp_diff(s, player))
        out["term"][str(H)] = True
        if vhook is not None:
            out["v"] = float(vhook(s))
    out["hp"]["T"] = int(hp_diff(s, player))
    out["term"]["T"] = bool(s.terminal)
    if vhook is not None and out["v"] is None:
        out["v"] = float(vhook(s))
    out["kills_me"], out["kills_opp"] = int(km), int(ko)
    out["ms_setup"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


# ══════════════════════════════════════════════════════════════════════════
# 3. 计划（父进程）：格集合 / band 划分
# ══════════════════════════════════════════════════════════════════════════
def pick_kill_cells(st, player: int, n_per_band: int, rng) -> dict:
    """合法闪电格按 `d_opp` 三分位分档，每档均匀取 `n_per_band` 格。"""
    cells = legal_cells(st, player, CLASS_LIGHT)
    geo = {c: _geo(st, player, c[0], c[1]) for c in cells}
    order = sorted(cells, key=lambda c: (geo[c]["d_opp"], geo[c]["d_own"], c[0], c[1]))
    n = len(order)
    thirds = [order[: n // 3], order[n // 3: 2 * n // 3], order[2 * n // 3:]]
    out: dict = {}
    for name, chunk in zip(KILL_BANDS, thirds):
        idx = rng.permutation(len(chunk))[: min(n_per_band, len(chunk))]
        out[name] = [dict(x=int(chunk[int(i)][0]), y=int(chunk[int(i)][1]),
                          **{k: int(v) for k, v in geo[chunk[int(i)]].items()})
                     for i in sorted(int(i) for i in idx)]
    return out


def pick_judge_cells(st, player: int, models, n_top: int, n_rand: int, rng) -> list:
    """建塔类 0：posnet top-`n_top` + 均匀 `n_rand`（沿用 `--build` 的选格口径）。"""
    cells = legal_cells(st, player, CLASS_BUILD)
    am = pos_action_map(st, player, models)
    sc = {c: float(am[CLASS_BUILD, c[0], c[1]]) for c in cells}
    order = sorted(cells, key=lambda c: (-sc[c], c[0], c[1]))
    top = order[:n_top]
    rest = [c for c in order if c not in set(top)]
    idx = rng.permutation(len(rest))[:n_rand] if rest else []
    sel = [(c, "top") for c in top] + [(rest[int(i)], "rand") for i in idx]
    return [dict(x=int(c[0]), y=int(c[1]), pos=float(sc[c]), kind=k) for (c, k) in sel]


def build_plans(args, models, dps: list) -> list:
    """把 dp 描述 + 格集合 + 几何/posnet 分数补齐（父进程一次，随任务传给 worker）。"""
    plans = []
    rng = np.random.default_rng(20261115)
    for d in dps:
        rp = Replayer(int(d["seed"]))
        st = rp.state_at_decision(int(d["round"]), int(d["player"]))
        rec = dict(d, hp0=int(st.bases[0].hp), hp1=int(st.bases[1].hp),
                   n_towers=len(st.towers), n_ants=len(st.ants),
                   coins=[int(x) for x in st.coins],
                   base_rng=int(st._g.get_rng_state()))
        rec["cells_kill"] = pick_kill_cells(st, int(d["player"]), int(args.n_per_band), rng)
        rec["cells_judge"] = pick_judge_cells(st, int(d["player"]), models,
                                              int(args.n_top), int(args.n_rand), rng)
        plans.append(rec)
    return plans


# ══════════════════════════════════════════════════════════════════════════
# 4. 并行骨架（粒度 = 一个 (dp, 格, 流, 模式)）
# ══════════════════════════════════════════════════════════════════════════
_W: dict = {"models": None, "plans": {}, "st": {}, "value": False}


def _w_init(ckpt: str, plans: list, value: bool) -> None:
    import torch
    if os.environ.get("AZAI_TORCH_THREADS") is None:
        os.environ["AZAI_TORCH_THREADS"] = "1"
    bootstrap_rng(verbose=False)                    # = rng_engine.enable()，必须早于第一次建局
    from my_ai.az_intent import rng_engine
    if not rng_engine.available():
        raise RuntimeError("[worker] rng_engine 不可用")
    torch.set_num_threads(1)
    _W["models"] = load_models(Path(ckpt))
    _W["plans"] = {p["dp_id"]: p for p in plans}
    _W["st"] = {}
    _W["value"] = bool(value)
    _kill_api()                                     # 提前 import（不碰引擎，只 import 模块）
    if plans:
        p0 = plans[0]
        st0 = Replayer(p0["seed"], verbose=False).state_at_decision(p0["round"], p0["player"])
        if not rng_engine.available(st0):
            raise RuntimeError("[worker] 局面上拿不到 consume_rng")


def _w_state(dp_id: str):
    got = _W["st"].get(dp_id)
    if got is None:
        p = _W["plans"][dp_id]
        got = Replayer(p["seed"], verbose=False).state_at_decision(p["round"], p["player"])
        _W["st"][dp_id] = got
    return got


def _w_task(task: tuple) -> dict:
    mode, dp_id, judge, x, y, k = task
    p = _W["plans"][dp_id]
    st = _w_state(dp_id)
    player = int(p["player"])
    if mode == "K":
        r = _roll(st, player, (OP_LIGHT, int(x), int(y)), derive_rng_state(dp_id, k),
                  H=32, want_kills=True, timeline=True, keep=int(p.get("keep", 0)))
    elif mode == "H":                              # HOLD 基线（同一批流）
        r = _roll(st, player, None, derive_rng_state(dp_id, k), H=32, want_kills=True,
                  timeline=True, keep=int(p.get("keep", 0)))
    else:                                          # J：裁判（"1"/"2"）
        vhook = None
        if _W["value"]:
            from probe_value_vs_hp import make_value_fn
            _hook = make_value_fn(_W["models"], player, False, {})

            def vhook(s, _h=_hook):                # noqa: F811 —— 只取决策点玩家视角的 v
                return float(_h(s)["v"])
        cfg = None
        if judge == "2":
            cfg = {"rng": np.random.default_rng(derive_rng_state(dp_id, k, "opp")), "hold_p": 0.5}
        r = _roll(st, player, (11, int(x), int(y)), derive_rng_state(dp_id, k),
                  H=32, want_kills=False, opp_cfg=cfg, vhook=vhook, timeline=True)
    out = dict(mode=mode, dp_id=dp_id, judge=judge, x=x, y=y, k=int(k),
               hp32=int(r["hp"]["32"]), hpT=int(r["hp"]["T"]),
               term32=bool(r["term"]["32"]), n_rounds=int(r["n_rounds"]),
               kills_me=int(r["kills_me"]), kills_opp=int(r["kills_opp"]),
               opp_ops=int(r["opp_ops"]), opp_err=int(r["opp_err"]), ms=float(r["ms_setup"]))
    if r["v"] is not None:
        out["V32"] = float(r["v"])
    tl = r["tl"]
    if tl and mode in ("K", "H"):
        # 逐回合累计击杀 / HP 曲线（施法回合 = 第 1 个窗口），截到 H+1 项
        cum = [int(e[2]) for e in tl][:34]
        hpc = [int(e[1]) for e in tl][:34]
        out["cum"] = cum + [cum[-1]] * (34 - len(cum))
        out["hpc"] = hpc + [hpc[-1]] * (34 - len(hpc))
    elif tl:
        out["tl"] = tl[:34]                        # 裁判：前 32 回合的时间线（够用）
    out["applied"] = r["applied"] if mode != "J" else None
    return out


def _dispatch(tasks: list, pool, workers: int, label: str = "") -> dict:
    res: dict = {}

    def _key(r):
        return (r["mode"], r["judge"], r["dp_id"], r["x"], r["y"], r["k"])

    def _put(r):
        res[_key(r)] = r

    if pool is None:
        for i, t in enumerate(tasks):
            _put(_w_task(t))
            if (i + 1) % 500 == 0:
                print(f"    [ser] {i + 1}/{len(tasks)} {label}", flush=True)
        return res
    chunk = max(1, len(tasks) // (workers * 8))
    n, t0 = 0, time.time()
    for r in pool.imap_unordered(_w_task, tasks, chunksize=chunk):
        _put(r)
        n += 1
        if n % 2000 == 0:
            el = time.time() - t0
            print(f"    [par] {n}/{len(tasks)}  {el:>5.1f}s  "
                  f"({n / max(el, 1e-9):.0f} 任务/s, {workers}w) {label}", flush=True)
    return res


# ══════════════════════════════════════════════════════════════════════════
# 5. 主流程
# ══════════════════════════════════════════════════════════════════════════
def _assemble_kills(plan: dict, res: dict, K: int) -> dict:
    dp_id = plan["dp_id"]
    plan["hold"] = {"hp32": [], "hpT": [], "kills": [], "kills_opp": [], "ms": [],
                    "cum": [], "hpc": []}
    for k in range(K):
        r = res[("H", "", dp_id, None, None, k)]
        plan["hold"]["hp32"].append(r["hp32"])
        plan["hold"]["hpT"].append(r["hpT"])
        plan["hold"]["kills"].append(r["kills_me"])
        plan["hold"]["kills_opp"].append(r["kills_opp"])
        plan["hold"]["ms"].append(r["ms"])
        plan["hold"]["cum"].append(r.get("cum"))
        plan["hold"]["hpc"].append(r.get("hpc"))
    for band in KILL_BANDS:
        for c in plan["cells_kill"][band]:
            c.update(hp32=[], hpT=[], kills=[], kills_opp=[], term32=[], applied=[],
                     cum=[], hpc=[])
            for k in range(K):
                r = res[("K", "", dp_id, c["x"], c["y"], k)]
                c["hp32"].append(r["hp32"])
                c["hpT"].append(r["hpT"])
                c["kills"].append(r["kills_me"])
                c["kills_opp"].append(r["kills_opp"])
                c["term32"].append(r["term32"])
                c["applied"].append(r["applied"])
                c["cum"].append(r.get("cum"))
                c["hpc"].append(r.get("hpc"))
    return plan


def _assemble_judge(plan: dict, res: dict, K: int, judge: str) -> None:
    dp_id = plan["dp_id"]
    j = plan.setdefault("judge", {}).setdefault(judge, {"cells": [], "hold": {}})
    j["hold"] = {"hp32": [], "hpT": [], "V32": [], "kills": [], "opp_ops": []}
    for k in range(K):
        r = res[("J", judge, dp_id, -1, -1, k)]
        j["hold"]["hp32"].append(r["hp32"])
        j["hold"]["hpT"].append(r["hpT"])
        j["hold"].setdefault("V32", []).append(r.get("V32"))
        j["hold"]["kills"].append(r["kills_me"])
        j["hold"]["opp_ops"].append(r["opp_ops"])
        j["hold"].setdefault("opp_err", []).append(r.get("opp_err", 0))
    for c in plan["cells_judge"]:
        cc = dict(c, hp32=[], hpT=[], V32=[], kills=[], opp_ops=[], tl=[])
        for k in range(K):
            r = res[("J", judge, dp_id, c["x"], c["y"], k)]
            cc["hp32"].append(r["hp32"])
            cc["hpT"].append(r["hpT"])
            cc["V32"].append(r.get("V32"))
            cc["kills"].append(r["kills_me"])
            cc["opp_ops"].append(r["opp_ops"])
        j["cells"].append(cc)


def run_all(args) -> dict:
    t_all = time.time()
    info = bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    print(f"[model] ckpt={args.ckpt}", flush=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dps_path = out_dir / "dps.json"
    if dps_path.exists() and not args.rescan:
        dps = json.loads(dps_path.read_text(encoding="utf-8"))
        print(f"[scan] 复用 {dps_path}（{len(dps)} 个 dp）", flush=True)
    else:
        dps = scan_dps(int(args.n_dps), max_games=int(args.max_games))
        dps_path.write_text(json.dumps(dps, ensure_ascii=False, indent=1), encoding="utf-8")
    if not dps:
        raise SystemExit("[scan] ❌ 没扫到决策点")
    plans = build_plans(args, models, dps)
    print(f"[plan] {len(plans)} 个 dp；每 dp 击杀格 "
          f"{sum(len(v) for v in plans[0]['cells_kill'].values())}，裁判格 {len(plans[0]['cells_judge'])}",
          flush=True)

    K1, K2 = int(args.k_kills), int(args.k_judge)
    workers = int(args.workers)
    pool = None if workers <= 1 or args.mode == "speedtest" else mp.Pool(
        workers, initializer=_w_init, initargs=(str(args.ckpt), plans, bool(args.record_value)))
    if pool is None:
        _w_init(str(args.ckpt), plans, bool(args.record_value))    # 串行：同一条代码路径
    try:
        # ── ① 击杀 × 位置 ──
        if args.mode in ("all", "kills"):
            t0 = time.time()
            tasks = []
            for p in plans:
                for k in range(K1):
                    tasks.append(("H", p["dp_id"], "", None, None, k))
                    for band in KILL_BANDS:
                        for c in p["cells_kill"][band]:
                            tasks.append(("K", p["dp_id"], "", c["x"], c["y"], k))
            print(f"\n[①] {len(tasks)} 个任务（{len(plans)}dp × "
                  f"{3 * int(args.n_per_band)}格 × K={K1} + HOLD）", flush=True)
            res = _dispatch(tasks, pool, workers, label="① 击杀")
            for p in plans:
                _assemble_kills(p, res, K1)
            print(f"[①] 完成 {time.time() - t0:.1f}s", flush=True)

        # ── ② 两个裁判 ──
        if args.mode in ("all", "judges"):
            for judge in ("1", "2"):
                t0 = time.time()
                tasks = []
                for p in plans:
                    for k in range(K2):
                        tasks.append(("J", p["dp_id"], judge, -1, -1, k))
                        for c in p["cells_judge"]:
                            tasks.append(("J", p["dp_id"], judge, c["x"], c["y"], k))
                print(f"\n[②] J{judge}: {len(tasks)} 个任务", flush=True)
                res = _dispatch(tasks, pool, workers, label=f"J{judge}")
                for p in plans:
                    _assemble_judge(p, res, K2, judge)
                print(f"[②] J{judge} 完成 {time.time() - t0:.1f}s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    rows = {"meta": {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": str(args.ckpt),
                     "k_kills": K1, "k_judge": K2, "n_per_band": int(args.n_per_band),
                     "workers": workers, "wall_s": round(time.time() - t_all, 1),
                     "engine": {k: v for k, v in info.items() if k != "replay"},
                     "modes": args.mode, "n_top": int(args.n_top), "n_rand": int(args.n_rand)},
            "dps": plans}
    (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"[save] {out_dir / 'rows.json'}  ({time.time() - t_all:.1f}s)", flush=True)
    rep = analyze(rows)
    (out_dir / "report.txt").write_text(rep, encoding="utf-8")
    print(rep, flush=True)
    return rows


# ══════════════════════════════════════════════════════════════════════════
# 6. 统计
# ══════════════════════════════════════════════════════════════════════════
def _mean(x) -> float:
    a = np.asarray([v for v in x if v is not None], dtype=np.float64)
    return float(a.mean()) if a.size else float("nan")


def _se(x) -> float:
    a = np.asarray([v for v in x if v is not None], dtype=np.float64)
    if a.size < 2:
        return float("nan")
    return float(a.std(ddof=1) / math.sqrt(a.size))


def _ci(x, nd: int = 3) -> str:
    """`±95% CI`（正态近似）；`x` 是逐单元观测（paired 单元 ⇒ 就是配对 CI）。"""
    a = np.asarray([v for v in x if v is not None], dtype=np.float64)
    if a.size < 2:
        return "±nan"
    se = a.std(ddof=1) / math.sqrt(a.size)
    return f"±{1.96 * se:.{nd}f} (n={a.size})"


def _cluster_se(vals: dict) -> tuple:
    """按 dp 聚类的均值 SE（cluster-robust，13 个簇时更保守）。`vals: dp -> [单元]`。"""
    means = [float(np.mean(v)) for v in vals.values() if len(v)]
    if len(means) < 2:
        return float(np.mean(means)) if means else float("nan"), float("nan")
    m = float(np.mean(means))
    se = float(np.std(means, ddof=1) / math.sqrt(len(means)))
    return m, se


def _ols_fe(x, y, groups) -> dict:
    """组内（dp 固定效应）OLS：`y = a_g + b·x`；b 的 naive 与聚类（按 g）SE。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = np.asarray(groups)
    xd = np.zeros_like(x)
    yd = np.zeros_like(y)
    for gg in np.unique(g):
        m = g == gg
        xd[m] = x[m] - x[m].mean()
        yd[m] = y[m] - y[m].mean()
    den = float((xd * xd).sum())
    if den <= 1e-12:
        return dict(b=float("nan"), se=float("nan"), t=float("nan"), n=int(x.size))
    b = float((xd * yd).sum() / den)
    resid = yd - b * xd
    n, k = int(x.size), int(len(np.unique(g)))
    dof = max(1, n - k - 1)
    s2 = float((resid * resid).sum()) / dof
    se_naive = math.sqrt(max(s2, 0.0) / den)
    meat = 0.0
    for gg in np.unique(g):
        m = g == gg
        meat += float((xd[m] * resid[m]).sum()) ** 2
    se_cl = math.sqrt(meat) / den * math.sqrt(max(1.0, n - 1) / dof) if den > 0 else float("nan")
    return dict(b=b, se=se_naive, se_cl=se_cl, t=b / se_naive if se_naive > 0 else float("nan"),
                t_cl=b / se_cl if se_cl > 0 else float("nan"), n=n, n_groups=k)


def _series(p: dict, band: str, key: str, sub: int = 0) -> list:
    """某 dp 某档的**逐流**序列：先跨格取均值，`sub=1` 再减同一 (dp,k) 的 HOLD 基线。

    `key` 支持 `"kills" / "hp32" / "hpT"`（标量）与 `"cum:<r>" / "hpc:<r>"`（逐回合累计曲线的第 r 项）；
    第 r 项 = 推进 r 回合后的累计值（r=1 ⇒ **施法那一回合结束**）。
    `sub=1` 是**低方差**口径：32 回合里塔的自然击杀有 ~20 个，跨格/跨档几乎一样但逐流波动大；
    减掉共用流的 HOLD 基线后剩下的就是「这一发闪电的边际量」。
    """
    cells = p["cells_kill"][band]
    n = len(cells[0]["kills"])
    if ":" in key:
        kk, rr = key.split(":")
        rr = int(rr)
    out = []
    for k in range(n):
        if ":" in key:
            v = float(np.mean([c[kk][k][rr] for c in cells]))
            if sub:
                v -= float(p["hold"][kk][k][rr])
        else:
            v = float(np.mean([c[key][k] for c in cells]))
            if sub:
                v -= float(p["hold"][key][k])
        out.append(v)
    return out


def _cellval(p: dict, band: str, key: str, sub: int = 0) -> list:
    """某 dp 某档的**逐格**值（跨流均值，`sub=1` 时减该 dp 的 HOLD 均值）——回归用。"""
    if ":" in key:
        kk, rr = key.split(":")
        rr = int(rr)
        hm = float(np.mean([h[rr] for h in p["hold"][kk]])) if sub else 0.0
        return [float(np.mean([c[kk][k][rr] for k in range(len(c["kills"]))])) - hm
                for c in p["cells_kill"][band]]
    hm = float(np.mean(p["hold"][key])) if sub else 0.0
    return [float(np.mean(c[key])) - hm for c in p["cells_kill"][band]]


def analyze_kills(rows: dict, K: int) -> str:
    plans = [p for p in rows["dps"] if "hold" in p]
    L: list[str] = []
    L.append("=" * 78)
    L.append("① 击杀数 × 施法位置（K=%d 条流/格，CRN：同 dp 的格共用流）" % K)
    L.append("=" * 78)
    L.append("口径：每个 dp 把合法闪电格按 d_opp（到**敌方基地** hex 距离）三分位分档，"
             "每档 5 格；")
    L.append("      击杀 = 每回合 `_kills_from_snapshot`（消失 − 老死 − 抵达，下界 0）求和，"
             "窗口含施法回合；Δhp = hp_us−hp_opp。")
    L.append("")

    # 逐 dp 三档
    L.append("-- 1.1 逐 dp 三档（格均值 → 流均值；括号内为单位） --")
    hdr = f"{'dp':<18}{'coins':>6}" + "".join(f"{BAND_CN[b]:>16}" for b in KILL_BANDS)
    L.append(hdr + f"{'HOLD':>14}")
    for p in plans:
        row = f"{p['dp_id']:<18}{p['coins'][p['player']]:>6}"
        for b in KILL_BANDS:
            cells = p["cells_kill"][b]
            v = _mean([np.mean(c["kills"]) for c in cells])
            d = _mean([np.mean(c["hp32"]) for c in cells])
            row += f"{v:>8.2f}/{d:>+7.2f}"
        row += f"{_mean(p['hold']['kills']):>7.2f}/{_mean(p['hold']['hp32']):>+6.2f}"
        L.append(row + "   (击杀/Δhp32)")
    L.append("")

    # 三档汇总 + 配对 CI
    L.append("-- 1.2 三档汇总（格×流全部单元；`−HOLD` = 同一 (dp,k) 减 HOLD 基线 ⇒ 闪电的边际量） --")
    L.append(f"{'档':<10}{'d_opp':>7}{'半径3敌蚁':>10}{'击杀/次':>9}{'±95%CI':>18}"
             f"{'击杀−HOLD':>11}{'±95%CI':>18}{'首回合−HOLD':>13}"
             f"{'Δhp32':>8}{'Δhp32−HOLD':>12}")
    band_stat: dict = {}
    for b in KILL_BANDS:
        allk, allh, allt, allsub, dopp, cov = [], [], [], [], [], []
        for p in plans:
            allsub += _series(p, b, "kills", sub=1)
            for c in p["cells_kill"][b]:
                allk += c["kills"]
                allh += c["hp32"]
                allt += c["hpT"]
                dopp.append(c["d_opp"])
                cov.append(c["cover"])
        r1 = [v for p in plans for v in _series(p, b, "cum:1", sub=1)]
        band_stat[b] = dict(kill=allk, hp32=allh, hpT=allt, kill_sub=allsub,
                            cover=float(np.mean(cov)), d_opp=float(np.mean(dopp)),
                            r1=float(np.mean(r1)),
                            cells=sum(len(p["cells_kill"][b]) for p in plans))
        L.append(f"{BAND_CN[b]:<10}{np.mean(dopp):>7.2f}{np.mean(cov):>10.2f}{np.mean(allk):>9.3f}"
                 f"{_ci(allk, 3):>18}{np.mean(allsub):>+11.3f}{_ci(allsub, 3):>18}"
                 f"{np.mean(r1):>+13.3f}"
                 f"{np.mean(allh):>+8.2f}"
                 f"{np.mean([_series(p, b, 'hp32', 1)[k] for p in plans for k in range(K)]):>+12.2f}")
    hold_k = [k for p in plans for k in p["hold"]["kills"]]
    hold_h = [h for p in plans for h in p["hold"]["hp32"]]
    L.append(f"{'HOLD':<10}{'-':>7}{'-':>10}{np.mean(hold_k):>9.3f}{_ci(hold_k, 3):>18}"
             f"{'-':>11}{'-':>18}{'-':>13}"
             f"{np.mean(hold_h):>+8.2f}{'-':>12}")
    L.append("")

    # 关键对比 near vs own（paired by flow，按 dp 聚类）
    L.append("-- 1.3 判据：**近敌基地 − 近我基地**（同一 (dp,k) 上配对；CRN ⇒ 位置差 = 因果差） --")
    L.append(f"{'指标':<12}{'配对差均值':>11}{'naive SE':>9}{'t':>7}"
             f"{'dp聚类SE':>10}{'t_cl':>7}{'95%CI(聚类)':>21}{'胜/负 dp':>10}")
    verdict: dict = {}
    specs = (("击杀/次", "kills", 0, 3), ("击杀−HOLD", "kills", 1, 3),
             ("首回合击杀", "cum:1", 0, 3), ("首回合击杀−HOLD", "cum:1", 1, 3),
             ("前15回合击杀−HOLD", "cum:15", 1, 3),
             ("Δhp32", "hp32", 0, 2), ("Δhp32−HOLD", "hp32", 1, 2),
             ("终局Δhp", "hpT", 0, 2), ("终局Δhp−HOLD", "hpT", 1, 2))
    for name, key, sub, nd in specs:
        deltas: dict = {}
        for p in plans:
            a, o = _series(p, "near", key, sub), _series(p, "own", key, sub)
            deltas[p["dp_id"]] = [a[i] - o[i] for i in range(len(a))]
        allv = [v for vs in deltas.values() for v in vs]
        m, se_cl = _cluster_se(deltas)
        se = _se(allv)
        t = m / se_cl if se_cl and se_cl > 0 else float("nan")
        pos = sum(1 for vs in deltas.values() if np.mean(vs) > 0)
        L.append(f"{name:<12}{m:>11.3f}{se:>9.3f}{m / se if se > 0 else float('nan'):>7.2f}"
                 f"{se_cl:>10.3f}{t:>7.2f}"
                 f"{f'[{m - 1.96 * se_cl:>+.3f}, {m + 1.96 * se_cl:>+.3f}]':>21}"
                 f"{f'{pos}/{len(deltas) - pos}':>10}")
        verdict[key + ("_sub" if sub else "")] = dict(
            delta=m, se_naive=se, se_cl=se_cl, t=t, n_pos=pos, n_dp=len(deltas))
    # 机制量：施法瞬间半径 3 内的敌蚁数（无流维度 ⇒ 逐 dp 配对，n = dp 数）
    cov: dict = {}
    for p in plans:
        a = float(np.mean([c["cover"] for c in p["cells_kill"]["near"]]))
        o = float(np.mean([c["cover"] for c in p["cells_kill"]["own"]]))
        cov[p["dp_id"]] = [a - o]
    m, se_cl = _cluster_se(cov)
    pos = sum(1 for v in cov.values() if v[0] > 0)
    L.append(f"{'半径3敌蚁数':<12}{m:>11.3f}{float('nan'):>9.3f}{float('nan'):>7.2f}"
             f"{se_cl:>10.3f}{(m / se_cl if se_cl > 0 else float('nan')):>7.2f}"
             f"{f'[{m - 1.96 * se_cl:>+.3f}, {m + 1.96 * se_cl:>+.3f}]':>21}"
             f"{f'{pos}/{len(cov) - pos}':>10}")
    verdict["cover"] = dict(delta=m, se_cl=se_cl,
                            t=(m / se_cl if se_cl > 0 else float("nan")), n_pos=pos, n_dp=len(cov))
    L.append("")

    # 回归：击杀/Δhp ~ d_opp（dp 固定效应）+ 逐 dp Spearman
    L.append("-- 1.4 「击杀数 ~ 到敌基地距离」回归（组内 = dp 固定效应；格均值当观测） --")
    L.append(f"{'因变量':<12}{'斜率 b':>10}{'naive SE':>10}{'t':>8}{'聚类 SE':>10}{'t_cl':>8}"
             f"{'n':>6}{'逐dp ρ 中位':>12}{'ρ<0 dp':>9}{'pooled ρ':>10}")
    for key, sub, cn in (("kills", 0, "击杀/次"), ("kills", 1, "击杀−HOLD"),
                         ("cum:1", 1, "首回合击杀−HOLD"), ("cover", 0, "半径3敌蚁数"),
                         ("hp32", 0, "Δhp32"), ("hpT", 0, "终局Δhp")):
        xs, ys, gs, rhos = [], [], [], []
        ck_all, cd_all = [], []
        for p in plans:
            cd = [c["d_opp"] for b in KILL_BANDS for c in p["cells_kill"][b]]
            ck = [_cellval(p, b, key, sub) for b in KILL_BANDS]
            ck = [v for vs in ck for v in vs]
            xs += cd
            ys += ck
            gs += [p["dp_id"]] * len(ck)
            rhos.append(spearman(cd, ck))
            ck_all += ck
            cd_all += cd
        fe = _ols_fe(xs, ys, gs)
        rho_med = float(np.nanmedian(rhos))
        neg = sum(1 for r in rhos if r < 0)
        rho_pool = spearman(cd_all, ck_all)
        L.append(f"{cn:<12}{fe['b']:>10.4f}{fe.get('se', float('nan')):>10.4f}"
                 f"{fe.get('t', float('nan')):>8.2f}{fe.get('se_cl', float('nan')):>10.4f}"
                 f"{fe.get('t_cl', float('nan')):>8.2f}{fe['n']:>6}{rho_med:>12.3f}"
                 f"{neg:>5}/{len(rhos)}{rho_pool:>10.3f}")
    L.append("      注：斜率 >0 ⇔ 离敌基地**越近**（d_opp 小）击杀越**多**；ρ 为逐 dp 的 "
             "Spearman(d_opp, 格均值)。")
    L.append("")

    # 判据
    kn = band_stat["near"]["kill"]
    ko = band_stat["own"]["kill"]
    eff = verdict.get("kills", {})
    effs = verdict.get("kills_sub", {})
    L.append("-- 1.5 判据（预注册） --")
    L.append("若「近敌基地」档击杀数**显著高于**「近我基地」档 ⇒ V 的偏好是真机制；"
             "若相反/无差 ⇒ V 的偏好更像偏差。")
    L.append(f"  三档击杀/次：近敌基地 {np.mean(kn):.3f} / 中路 {np.mean(band_stat['mid']['kill']):.3f}"
             f" / 近我基地 {np.mean(ko):.3f}（HOLD {np.mean(hold_k):.3f}）")
    L.append(f"  ① 原始口径：配对差（近敌−近我）= {eff.get('delta', float('nan')):+.3f} 击杀/次，"
             f"dp 聚类 SE {eff.get('se_cl', float('nan')):.3f}，t={eff.get('t', float('nan')):.2f}，"
             f"同号 dp {eff.get('n_pos', 0)}/{eff.get('n_dp', 0)}")
    L.append(f"  ② 减 HOLD 口径（边际击杀，主口径）：配对差 = "
             f"{effs.get('delta', float('nan')):+.3f} 击杀/次，"
             f"dp 聚类 SE {effs.get('se_cl', float('nan')):.3f}，t={effs.get('t', float('nan')):.2f}，"
             f"同号 dp {effs.get('n_pos', 0)}/{effs.get('n_dp', 0)}")
    L.append(f"  ③ 机制量：施法瞬间半径 3 内敌蚁数 近敌−近我 = "
             f"{verdict.get('cover', {}).get('delta', float('nan')):+.2f} 只"
             f"（dp 聚类 t={verdict.get('cover', {}).get('t', float('nan')):.2f}，"
             f"同号 dp {verdict.get('cover', {}).get('n_pos', 0)}/{verdict.get('cover', {}).get('n_dp', 0)}）")
    L.append(f"  ④ 首回合边际击杀（施法当回合）：近敌−近我 = "
             f"{verdict.get('cum:1_sub', {}).get('delta', float('nan')):+.3f}，"
             f"t={verdict.get('cum:1_sub', {}).get('t', float('nan')):.2f}，"
             f"同号 dp {verdict.get('cum:1_sub', {}).get('n_pos', 0)}/{verdict.get('cum:1_sub', {}).get('n_dp', 0)}")
    rel = effs.get("delta", float("nan")) / max(1e-9, float(np.mean(band_stat["near"]["kill_sub"])))
    L.append(f"  效应量：边际击杀相对近敌基地档自身 {rel * 100:+.1f}%；"
             f"HP 侧同口径配对差 = {verdict.get('hp32_sub', {}).get('delta', float('nan')):+.2f} HP"
             f"（t={verdict.get('hp32_sub', {}).get('t', float('nan')):.2f}）")
    ok = (effs.get("delta", 0.0) > 0) and (effs.get("t", 0.0) > 2.0) and (
        effs.get("n_pos", 0) >= 0.75 * effs.get("n_dp", 1))
    ok_raw = (eff.get("delta", 0.0) > 0) and (eff.get("t", 0.0) > 2.0)
    L.append("  ⇒ 结论：" + ("**击杀数显著偏向敌基地一侧 ⇒ V 的偏好是真机制**（见上效应量）。"
                             if ok else
                             "击杀数**没有**显著偏向敌基地一侧 ⇒ **V 的偏好更像偏差**。"))
    L.append(f"     原始口径{'同向' if ok_raw else '不同向'}；"
             + ("两种口径一致。" if ok == ok_raw else
                "两种口径**不一致**（以减 HOLD 的边际口径为主，它在 CRN 下方差更小）。"))
    L.append("")
    return "\n".join(L), dict(band=band_stat, verdict=verdict, hold_kill=float(np.mean(hold_k)))


def analyze_judges(rows: dict, K: int) -> str:
    plans = [p for p in rows["dps"] if "judge" in p and "1" in p["judge"]]
    L: list[str] = []
    L.append("=" * 78)
    L.append("② 三个选择器在两个**代理裁判**下的外样本 top-1 增益（split-half 选/评，HP 当值）")
    L.append("=" * 78)
    L.append("裁判：J1 = 双方静默（idle）；J2 = 我方静默 + 对手每回合随机合法单动作。"
             "格 = 建塔类 0 的 4 posnet-top + 4 均匀。")
    L.append("增益定义：选中格在**评估半**上的 mean Δhp_us@32 − 同一 dp 8 格在评估半上的均值"
             "（随机选择器的期望 = 0）。")
    L.append("")
    for judge, jname in (("1", "J1 双方静默"), ("2", "J2 我方静默 + 对手随机")):
        L.append("-" * 78)
        L.append(f"[{jname}]  （{len(plans)} dp × 8 格 × K={K}）")
        L.append("")
        holds = [h for p in plans for h in p["judge"][judge]["hold"]["hp32"]]
        holdsT = [h for p in plans for h in p["judge"][judge]["hold"]["hpT"]]
        ops = [o for p in plans for o in p["judge"][judge]["hold"]["opp_ops"]]
        L.append(f"  HOLD 基线：Δhp32 = {np.mean(holds):+.2f} ± {1.96 * _se(holds):.2f}；"
                 f"终局 Δhp = {np.mean(holdsT):+.2f} ± {1.96 * _se(holdsT):.2f}；"
                 f"对手随机动作数/流 = {np.mean(ops):.1f}")
        # 格级读数
        rng = np.random.default_rng(777)
        acc: dict = {"HP@32": [], "V(s32)": [], "随机": [], "oracle": [], "worst": [],
                     "命中": {"HP@32": 0, "V(s32)": 0, "随机": 0}}
        per_dp: dict = {k: [] for k in ("HP@32", "V(s32)", "随机")}
        for p in plans:
            cells = p["judge"][judge]["cells"]
            hp = np.array([c["hp32"] for c in cells], dtype=np.float64)      # (8, K)
            vv = np.array([[np.nan if x is None else x for x in c["V32"]] for c in cells],
                          dtype=np.float64)
            n = hp.shape[1]
            half = n // 2
            for s in range(N_SPLIT):
                perm = rng.permutation(n)
                A, B = perm[:half], perm[half:]
                hpA, hpB = hp[:, A].mean(1), hp[:, B].mean(1)
                vA = np.nanmean(vv[:, A], axis=1)
                i_hp = int(np.argmax(hpA))
                i_v = int(np.argmax(vA)) if np.isfinite(vA).all() else i_hp
                i_r = int(rng.integers(len(cells)))
                base = float(hpB.mean())
                g_hp = float(hpB[i_hp] - base)
                g_v = float(hpB[i_v] - base)
                g_r = float(hpB[i_r] - base)
                acc["HP@32"].append(g_hp)
                acc["V(s32)"].append(g_v)
                acc["随机"].append(g_r)
                acc["oracle"].append(float(hpB.max() - base))
                acc["worst"].append(float(hpB.min() - base))
                for nm, i in (("HP@32", i_hp), ("V(s32)", i_v), ("随机", i_r)):
                    if hpB[i] >= hpB.max() - 1e-12:
                        acc["命中"][nm] += 1
                per_dp["HP@32"].append(g_hp)
                per_dp["V(s32)"].append(g_v)
                per_dp["随机"].append(g_r)
        L.append(f"  {'选择器':<10}{'增益(HP@32)':>14}{'±95%CI(按split)':>20}"
                 f"{'按dp聚类 SE':>14}{'top-1 命中率':>14}")
        rows_out = {}
        tot = N_SPLIT * len(plans)
        for nm in ("HP@32", "V(s32)", "随机", "oracle", "worst"):
            a = acc[nm]
            hit = acc["命中"].get(nm)
            hit_s = f"{hit / tot * 100:.1f}%" if hit is not None else "-"
            L.append(f"  {nm:<10}{np.mean(a):>+14.3f}{_ci(a, 3):>20}"
                     f"{_se(a):>14.3f}{hit_s:>14}")
            rows_out[nm] = float(np.mean(a))
        # 配对差：HP 选择器 − V 选择器
        d_hv = np.array(acc["HP@32"]) - np.array(acc["V(s32)"])
        d_hr = np.array(acc["HP@32"]) - np.array(acc["随机"])
        d_vr = np.array(acc["V(s32)"]) - np.array(acc["随机"])
        L.append("")
        L.append(f"  配对差（同一 split 上）HP−V = {np.mean(d_hv):+.3f} ± {1.96 * _se(list(d_hv)):.3f}；"
                 f"HP−随机 = {np.mean(d_hr):+.3f} ± {1.96 * _se(list(d_hr)):.3f}；"
                 f"V−随机 = {np.mean(d_vr):+.3f} ± {1.96 * _se(list(d_vr)):.3f}（n={len(d_hv)}）")
        # 逐 dp 排名
        win = {k: 0 for k in ("HP@32", "V(s32)", "随机")}
        for p in plans:
            i = plans.index(p) * N_SPLIT
            m = {k: float(np.mean(per_dp[k][i:i + N_SPLIT])) for k in win}
            win[max(m, key=m.get)] += 1
        L.append(f"  逐 dp 冠军次数（按该 dp 的平均增益）：" +
                 " / ".join(f"{k} {v}" for k, v in win.items()))
        order = sorted(("HP@32", "V(s32)", "随机"), key=lambda k: -rows_out[k])
        L.append(f"  ⇒ **{jname} 下的排名：{' > '.join(order)}**")
        L.append("")
    L.append("-" * 78)
    L.append("⚠️ **J1 和 J2 都只是代理（proxy），只有真正的 A/B 对战是真裁判。**")
    L.append("   J1（双方静默）丢掉了双方的真实策略互动；J2 只把对手换成随机合法动作，")
    L.append("   依然不是我方 AI 会遇到的真实对手分布，也**没**模拟我方后续决策。")
    L.append("   本节的排名只能说明「在该代理裁判的 HP 口径下谁挑格挑得好」，")
    L.append("   **不能**当成位置标签/落点选择器的上线依据。")
    L.append("")
    return "\n".join(L)


def analyze(rows: dict) -> str:
    K1 = int(rows["meta"].get("k_kills", 64))
    K2 = int(rows["meta"].get("k_judge", 32))
    parts = []
    if any("hold" in p for p in rows["dps"]):
        txt, _ = analyze_kills(rows, K1)
        parts.append(txt)
    if any("judge" in p for p in rows["dps"]):
        parts.append(analyze_judges(rows, K2))
    return "\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════
# 7. 串并行对拍
# ══════════════════════════════════════════════════════════════════════════
def speedtest(args) -> int:
    """小规模：串行 vs 4 workers 逐位比较 + 与 `probe_rng_reseed.rollout` 的 HP 对拍。"""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    dps = scan_dps(1, max_games=20)[:1]
    plans = build_plans(args, models, dps)
    p = plans[0]
    cells = [(c["x"], c["y"]) for b in KILL_BANDS for c in p["cells_kill"][b]][:3]
    tasks = [("H", p["dp_id"], "", None, None, k) for k in range(2)]
    tasks += [("K", p["dp_id"], "", x, y, k) for (x, y) in cells for k in range(2)]
    tasks += [("J", p["dp_id"], "1", -1, -1, k) for k in range(2)]
    tasks += [("J", p["dp_id"], "2", c["x"], c["y"], k)
              for c in p["cells_judge"][:2] for k in range(2)]
    _w_init(str(args.ckpt), plans, bool(args.record_value))
    t0 = time.time()
    ser = _dispatch(tasks, None, 1, "serial")
    t_ser = time.time() - t0
    pool = mp.Pool(4, initializer=_w_init, initargs=(str(args.ckpt), plans, bool(args.record_value)))
    try:
        t0 = time.time()
        par = _dispatch(tasks, pool, 4, "parallel")
        t_par = time.time() - t0
    finally:
        pool.close()
        pool.join()
    bad = 0
    for key in sorted(ser, key=str):
        a, b = ser[key], par[key]
        for f in ("hp32", "hpT", "kills_me", "kills_opp", "n_rounds", "term32"):
            if a[f] != b[f]:
                bad += 1
                print(f"  ❌ {key} {f}: {a[f]} != {b[f]}")
        if "V32" in a or "V32" in b:
            if abs(float(a.get("V32", 0)) - float(b.get("V32", 0))) > 1e-9:
                bad += 1
                print(f"  ❌ {key} V32: {a.get('V32')} != {b.get('V32')}")
        if a.get("tl") != b.get("tl"):
            bad += 1
            print(f"  ❌ {key} timeline 不等")
    # 与 rollout() 的 HP 对拍（同一 rng_state、无对手、HOLD/落子各一条）
    st = Replayer(p["seed"], verbose=False).state_at_decision(p["round"], p["player"])
    pl = int(p["player"])
    ref_bad = 0
    for act in (None, (OP_LIGHT, cells[0][0], cells[0][1])):
        r_ref = rollout(st, pl, act, derive_rng_state(p["dp_id"], 0))
        mine = _roll(st, pl, act, derive_rng_state(p["dp_id"], 0), H=32, want_kills=True)
        if int(mine["hp"]["32"]) != int(r_ref["hp"]["32"]) or int(mine["hp"]["T"]) != int(r_ref["hp"]["T"]):
            ref_bad += 1
            print(f"  ❌ rollout 对拍 act={act}: {mine['hp']} vs {r_ref['hp']}")
    res = dict(n_tasks=len(tasks), n_mismatch=bad, n_ref_mismatch=ref_bad,
               t_serial=round(t_ser, 2), t_parallel=round(t_par, 2),
               speedup=round(t_ser / max(t_par, 1e-9), 2), dp=p["dp_id"])
    (out_dir / "speedtest.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[对拍] " + json.dumps(res, ensure_ascii=False), flush=True)
    print(("[对拍] ✅ 串并行逐位一致 & 与 rollout() 的 HP 一致" if bad == 0 and ref_bad == 0
           else "[对拍] ❌ 有分歧，见上"), flush=True)
    return 0 if bad == 0 and ref_bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all",
                    choices=["all", "kills", "judges", "analyze", "speedtest", "scan"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k-kills", type=int, default=64)
    ap.add_argument("--k-judge", type=int, default=32)
    ap.add_argument("--n-dps", type=int, default=16)
    ap.add_argument("--max-games", type=int, default=80)
    ap.add_argument("--n-per-band", type=int, default=5)
    ap.add_argument("--n-top", type=int, default=4)
    ap.add_argument("--n-rand", type=int, default=4)
    ap.add_argument("--max-dps", type=int, default=0, help="调试：只用前 N 个 dp")
    ap.add_argument("--record-value", action="store_true", default=True)
    ap.add_argument("--no-value", dest="record_value", action="store_false")
    ap.add_argument("--rescan", action="store_true")
    args = ap.parse_args()

    if args.mode == "analyze":
        rows = json.loads((Path(args.out) / "rows.json").read_text(encoding="utf-8"))
        rep = analyze(rows)
        (Path(args.out) / "report.txt").write_text(rep, encoding="utf-8")
        print(rep, flush=True)
        return 0
    if args.mode == "speedtest":
        return speedtest(args)
    if args.mode == "scan":
        bootstrap_rng(verbose=False)
        dps = scan_dps(int(args.n_dps), max_games=int(args.max_games))
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "dps.json").write_text(json.dumps(dps, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
        return 0
    if args.max_dps:
        args.n_dps = min(int(args.n_dps), int(args.max_dps))
    run_all(args)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
