# -*- coding: utf-8 -*-
"""**HP 口径 vs 值网口径的一致性探针**——位置标签到底该用 `HP@H` 还是 `V(叶子)@H`。

上游
----
* 规格 + **预注册判据**：`docs/plan_probe_value_vs_hp_20261115.md`（判据在看到任何 V 读数之前写死）；
* 复用（**唯一**的引擎/口径来源）：`code/test_match/probe_rng_reseed.py` ——
  `Replayer / bootstrap_rng(rng_engine.enable) / legal_cells / rollout / derive_rng_state / load_models /
  spearman`，一行逻辑都不复制；
* 决策点与格集合：`code/test_match/probe_rng_reseed_allcells.py` 的 `DPS / pos_action_map`（同一批 4 个 dp）；
* 结论：`docs/value_vs_hp_agreement_20261115.md`。

一句话口径
----------
在**同一批 (决策点 × 格 × RNG 流 × 视界)** 上，除了 `HP@H = hp_us − hp_opp`，
在**记录该视界 HP 的同一时刻、同一个状态 `s_H`** 上再取一次值网：`V(s_H) = tanh(value_state(...))`。
值网训练目标 = `clip((hp_us−hp_opp)/20, ±1)`（`mcts.HP_SCALE = 20`）⇒ **`V × 20 ≈ HP 预期`**，
所以全文用 `ΔV×20` 与 `ΔHP` 直接对话。

读数（`--mode analyze` 的 report.txt 逐节成表）
---------------------------------------------
1 跨流相关（固定 (dp,格)，K=32 条流上 `V(s_H)` vs `HP@H`）／2 决策点内跨格排序一致（Spearman）／
3 标定斜率 `ΔV×20 = a + b·ΔHP`／4 **位置相关偏差**（残差 vs 格子的几何属性）／
5 **winner's curse 对照**（HP 当统一裁判，split-half 选格/评估）／6 饱和比例 + 量级 + 跨流 σ 对照。

🔴 两个必须先知道的坑（写在脚本里，防止误读）：
* `FeatureExtractor.encode_stats` **直接含 `hp_own/50`、`hp_enemy/50`**（`Ant-Game/SDK/utils/features.py:229-230`）
  ⇒ 值网可以「读」出当前 HP 差 ⇒ **读数 1 的高相关有一部分是平凡的**（只证明 V 没瞎）。
* `V(s_H)` 与 `HP@H` 是**同一个状态**的两个读数 ⇒ 读数 1 不是「谁更能预测未来」，V 的优势只能来自
  **方差更小**（读数 6③）而不是「看得更远」。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"; $env:AZAI_TORCH_THREADS = "1"
# 全量（4 dp × 建塔全格 + 闪电 24 格 × K=32 × H=16/32/终局），8 workers ≈40 s
& $py -u code/test_match/probe_value_vs_hp.py --mode all --k 32 --workers 8 `
    --out match_results/value_vs_hp_20261115
# 只重跑分析（复用 rows.json，秒级）
& $py -u code/test_match/probe_value_vs_hp.py --mode analyze `
    --out match_results/value_vs_hp_20261115
# **串并行对拍 + 加速比**（同一条代码路径，只差 --workers；证明逐位等价）
& $py -u code/test_match/probe_value_vs_hp.py --mode speedtest --out match_results/value_vs_hp_speed
# 冒烟（1 dp、K=4、闪电 8 格、串行，~20 s）
& $py -u code/test_match/probe_value_vs_hp.py --mode all --k 4 --max-dps 1 --light-n 8 --workers 1 `
    --out match_results/value_vs_hp_smoke
# 稳健性：闪电全部 271 格（8 workers ≈5 min）
& $py -u code/test_match/probe_value_vs_hp.py --mode all --k 32 --light-n all --workers 8 `
    --out match_results/value_vs_hp_20261115_alllight
```

并行骨架（**后面真正的标签采集要复用这一套**）
--------------------------------------------
* **粒度** `(dp_id, cls, cell, k)`，`cls<0` = HOLD 基线；`rng_state` 由 `(dp_id, k)` 确定性派生
  ⇒ 任务之间**零通信、顺序无关** ⇒ **串行与并行逐位等价**（`--mode speedtest` 对拍 + 逐位比较）；
* **worker 初始化**（`_w_init`，Windows spawn ⇒ 每个子进程各做一遍）：
  ① `rng_engine.enable()` **必须早于第一次建局**（父进程的 `sys.path` 改动不会被继承）；
  ② `rng_engine.available()` 断言两次（模块级 + 一局真局面）；
  ③ 值网只加载一次并复用；④ `torch.set_num_threads(1)`；
* **不跨进程传引擎/pybind 对象**：只传 `(ckpt 路径, dp 描述, cell, k)`，worker 内部自己 replay
  （每个 worker 每个 dp 只 replay 一次，缓存在 `_W["st"]`）；
* `--workers 1` 走**同一条代码路径**（`pool=None`），所以对拍是真正的 apples-to-apples。

⚠️ 硬边界（与上一轮一致）：① 重掷只能用于标定/采集标签，**绝不能**进搜索 rollout
（`docs/engine_rng_survey.md:441`）；② **纯只读**（不改 `code/my_ai/`、不改引擎、不新建 pyd）；
③ 仓库纪律：**总进程数 ≤16** ⇒ `--workers` 上限按 8~12 给，别开 16。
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
    DEFAULT_CKPT,
    HORIZ_LABEL,
    OP_BUILD,
    OP_LIGHT,
    REPO,
    Replayer,
    bootstrap_rng,
    derive_rng_state,
    legal_cells,
    load_models,
    rollout,
    spearman,
)
from probe_rng_reseed_allcells import CLS_NAME, CLS_SHORT, DPS, pos_action_map  # noqa: E402

DEFAULT_OUT = REPO / "match_results" / "value_vs_hp_20261115"

# 本探针只在这三个视界上取值网（HP 四个视界照旧免费记录）
VKEYS = ("16", "32", "T")
HP_SCALE = 20.0          # value target = clip((hp_us - hp_opp)/HP_SCALE, ±1)（mcts.HP_SCALE）
OPP_K = 8                # 前 OPP_K 条流额外记 1−player 视角（检验值网的视角反对称性）
SAT = 0.99               # |V| ≥ SAT 记饱和
N_SPLIT = 50             # 读数 5 的随机划分次数


# ══════════════════════════════════════════════════════════════════════════
# 1. 值网读数（唯一碰 value_model 的地方）
# ══════════════════════════════════════════════════════════════════════════
def make_value_fn(models, player: int, with_opp: bool, t_acc: dict):
    """返回 `hook(s) -> {"v": float, "v_opp": float|None}`。

    `v` = **决策点玩家视角**的值网输出（`tanh(raw)`，与 `make_three_net_fn` 的 `value_tanh=True` 同口径），
    这样 `v × 20` 与 `HP@H = hp_us − hp_opp` 是**同一视角、同一量纲**。
    """
    import torch
    feat, vmodel = models["feat"], models["value_model"]
    zeros = np.zeros(96)

    def _v(s, pl: int) -> float:
        t0 = time.perf_counter()
        obs = feat.encode_observation(s, pl, zeros)
        b = torch.from_numpy(obs["board"]).unsqueeze(0).float()
        st_ = torch.from_numpy(obs["stats"]).unsqueeze(0).float()
        with torch.no_grad():
            out = vmodel(b, st_)
        v = float(torch.tanh(out["value"]).reshape(-1)[0].item())
        t_acc["ms"] = t_acc.get("ms", 0.0) + (time.perf_counter() - t0) * 1000.0
        t_acc["n"] = t_acc.get("n", 0) + 1
        return v

    def hook(s):
        d = {"v": _v(s, player), "v_opp": None}
        if with_opp:
            d["v_opp"] = _v(s, 1 - player)
        return d

    return hook


def cell_geo(st, player: int, x: int, y: int) -> dict:
    """格子的几何属性（读数 4 的自变量）：到己方基地 / 敌方基地 / 中部蚁道 / 最近蚁道格 的 hex 距离。"""
    from SDK.utils.constants import PATH_CELLS
    from SDK.utils.geometry import hex_distance
    b_own = st.bases[player]
    b_opp = st.bases[1 - player]
    mid = [p for p in PATH_CELLS if int(p[0]) == 9] or list(PATH_CELLS)
    return dict(
        d_own=int(hex_distance(x, y, int(b_own.x), int(b_own.y))),
        d_opp=int(hex_distance(x, y, int(b_opp.x), int(b_opp.y))),
        d_mid=int(min(hex_distance(x, y, int(p[0]), int(p[1])) for p in mid)),
        d_path=int(min(hex_distance(x, y, int(p[0]), int(p[1])) for p in PATH_CELLS)),
    )


def pick_light_cells(st, player: int, am, n_want, rng) -> tuple:
    """闪电格：posnet 分数 top-8 + 均匀抽样补到 `n_want`（`n_want=None/all` ⇒ 全 271 格）。"""
    cells = legal_cells(st, player, CLASS_LIGHT)
    if n_want is not None and int(n_want) <= 0:
        return [], {"mode": "none", "top": [], "rand": []}
    if n_want is None or int(n_want) >= len(cells):
        return cells, {"mode": "all", "top": [], "rand": []}
    sc = {c: float(am[CLASS_LIGHT, c[0], c[1]]) for c in cells}
    order = sorted(cells, key=lambda c: (-sc[c], c[0], c[1]))
    n_top = min(8, max(0, int(n_want) // 3))
    top = order[:n_top]
    tset = set(top)
    rest = [c for c in order if c not in tset]
    n_rand = max(0, int(n_want) - len(top))
    idx = rng.permutation(len(rest))[:n_rand] if rest else []
    rand = [rest[int(i)] for i in idx]
    return top + rand, {"mode": "top+rand", "top": [list(c) for c in top],
                        "rand": [list(c) for c in rand]}


# ══════════════════════════════════════════════════════════════════════════
# 2. 任务单元 + 并行骨架（粒度 = `(dp_id, cls, cell, k)`）
# ══════════════════════════════════════════════════════════════════════════
# 为什么这样切：`rng_state` 由 `derive_rng_state(dp_id, k)` **确定性派生** ⇒ 任务之间
# 互不通信、**顺序无关**，串行与并行**逐位等价**（用 `--mode speedtest` 对拍证明）。
# 跨进程只传可序列化的参数（ckpt 路径 + dp 描述 + cell + k）；**绝不传引擎/pybind 对象**，
# worker 内部自己 `replay`（每个 dp 每个 worker 只 replay 一次，缓存在 `_W["st"]`）。
_W: dict = {"models": None, "plans": {}, "st": {}, "record_value": True}


def _w_init(ckpt: str, record_value: bool, plans: list) -> None:
    """子进程初始化（Windows = spawn ⇒ **每个**子进程都要自己做一遍）。

    顺序写死（踩过的坑）：
    ① `rng_engine.enable()` **必须早于第一次 `GameStateFacade.initial()`** ——
       `enable()` 只是把 `code/cpp_engine/rng_build` 插到 `sys.path[0]`，
       而 `native_game` 是在第一次建局时才 import 的；父进程的 `sys.path` 改动**不会**
       被子进程继承，所以每个 worker 必须自己 enable；
    ② `rng_engine.available()` 断言两次：模块级一次 + **在一局真局面上**再一次
       （拿不到就抛错，绝不静默算成现役 pyd）；
    ③ 值网只加载一次并复用（不是每任务重建）；
    ④ 单 worker 单线程（`torch.set_num_threads(1)`），别让 8 个 worker × 多线程互相抢核。
    """
    import os
    import torch
    if os.environ.get("AZAI_TORCH_THREADS") is None:
        os.environ["AZAI_TORCH_THREADS"] = "1"
    bootstrap_rng(verbose=False)                    # ← 内部就是 rng_engine.enable()
    from my_ai.az_intent import rng_engine
    if not rng_engine.available():
        raise RuntimeError("[worker] ❌ rng_engine 不可用（native_game 不是 rng_build 变体）")
    torch.set_num_threads(1)
    _W["models"] = load_models(Path(ckpt))
    _W["record_value"] = bool(record_value)
    _W["plans"] = {p["dp_id"]: p for p in plans}
    _W["st"] = {}
    if plans:                                       # 在真局面上再断言一次 + 顺手预热
        p0 = plans[0]
        st0 = Replayer(p0["seed"], verbose=False).state_at_decision(p0["round"], p0["player"])
        if not rng_engine.available(st0):
            raise RuntimeError("[worker] ❌ 局面上拿不到 consume_rng ⇒ 会算成现役 pyd")
        _W["st"][p0["dp_id"]] = st0


def _w_state(dp_id: str):
    """worker 内的 dp 状态缓存（每个 dp 只 replay 一次）。"""
    got = _W["st"].get(dp_id)
    if got is None:
        p = _W["plans"][dp_id]
        got = Replayer(p["seed"], verbose=False).state_at_decision(p["round"], p["player"])
        _W["st"][dp_id] = got
    return got


def _w_task(task: tuple) -> dict:
    """一个任务 = `(dp_id, cls, x, y, k)`；`cls < 0` ⇒ HOLD 基线。"""
    dp_id, cls, x, y, k = task
    cls, k = int(cls), int(k)
    p = _W["plans"][dp_id]
    st = _w_state(dp_id)
    player = int(p["player"])
    t_acc: dict = {}
    hooks = None
    if _W["record_value"]:
        opp = k < OPP_K
        hooks = {h: make_value_fn(_W["models"], player, opp, t_acc) for h in VKEYS}
    act = None
    if cls >= 0:
        act = (OP_BUILD if cls == CLASS_BUILD else OP_LIGHT, int(x), int(y))
    r = rollout(st, player, act, derive_rng_state(dp_id, k), value_hooks=hooks)
    out = dict(dp_id=dp_id, cls=cls, x=x, y=y, k=k, applied=r["applied"],
               hp={h: int(r["hp"][h]) for h in r["hp"]},
               ms={h: float(r["ms"][h]) for h in r["ms"]},
               v_n=int(t_acc.get("n", 0)), v_ms=float(t_acc.get("ms", 0.0)))
    if hooks:
        out["V"] = {h: float(r["V"][h]["v"]) for h in VKEYS}
        out["V_opp"] = {h: r["V"][h]["v_opp"] for h in VKEYS}
    return out


def _tasks_for(plan: dict, K: int) -> list:
    """一个 dp 的全部任务（HOLD 基线也走同一套；顺序无关）。"""
    out = [(plan["dp_id"], -1, None, None, k) for k in range(K)]
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for c in plan["cells"][str(cls)]:
            out += [(plan["dp_id"], cls, int(c["x"]), int(c["y"]), k) for k in range(K)]
    return out


def _dispatch(tasks: list, pool, workers: int) -> dict:
    """串行（`pool=None`）或并行跑一批任务，按 key 收集（**顺序无关**）。"""
    res: dict = {}

    def _put(r):
        res[(r["dp_id"], r["cls"], r["x"], r["y"], r["k"])] = r

    if pool is None:
        for t in tasks:
            _put(_w_task(t))
        return res
    chunk = max(1, len(tasks) // (workers * 8))
    n, t0 = 0, time.time()
    for r in pool.imap_unordered(_w_task, tasks, chunksize=chunk):
        _put(r)
        n += 1
        if n % 2000 == 0:
            el = time.time() - t0
            print(f"    [par] {n}/{len(tasks)}  {el:>5.1f}s  "
                  f"({n / max(el, 1e-9):.0f} 任务/s, {workers} workers)", flush=True)
    return res


def _assemble(plan: dict, res: dict, K: int, record_value: bool) -> dict:
    """把结果**按 k 顺序**填回 plan（⇒ 与串行逐位等价，和派发顺序无关）。"""
    dp_id = plan["dp_id"]
    for k in range(K):
        h = res[(dp_id, -1, None, None, k)]
        for hz, v in h["hp"].items():
            plan["hold"]["hp"].setdefault(hz, []).append(int(v))
            plan["hold"]["ms"].setdefault(hz, []).append(float(h["ms"][hz]))
        if record_value:
            for hz in VKEYS:
                plan["hold"]["V"].setdefault(hz, []).append(float(h["V"][hz]))
                if h["V_opp"][hz] is not None:
                    plan["hold"]["V_opp"].setdefault(hz, []).append(float(h["V_opp"][hz]))
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for c in plan["cells"][str(cls)]:
            for k in range(K):
                r = res[(dp_id, cls, c["x"], c["y"], k)]
                for hz, v in r["hp"].items():
                    c["hp"][hz].append(int(v))
                    c["ms"][hz].append(float(r["ms"][hz]))
                if record_value:
                    for hz in VKEYS:
                        c["V"][hz].append(float(r["V"][hz]))
                        if r["V_opp"][hz] is not None:
                            c["V_opp"][hz].append(float(r["V_opp"][hz]))
                c["applied"].append(r["applied"])
    plan["apply_fail"] = {str(cls): sum(1 for c in plan["cells"][str(cls)]
                                        for a in c["applied"] if a is False)
                          for cls in (CLASS_BUILD, CLASS_LIGHT)}
    return plan


# ══════════════════════════════════════════════════════════════════════════
# 3. 采集主流程（plan → 任务 → 分发 → 装配）
# ══════════════════════════════════════════════════════════════════════════
def run_probe(args, save: bool = True) -> dict:
    t_all = time.time()
    rng_info = bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    print(f"[model] ckpt={args.ckpt}  record_value={args.record_value}", flush=True)

    K = int(args.k)
    dps = DPS[: max(1, int(args.max_dps))]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_light = None if str(args.light_n).lower() in ("all", "-1") else int(args.light_n)
    max_build = int(getattr(args, "max_build_cells", 0) or 0)
    print(f"[cfg] K={K}  VKEYS={VKEYS}  闪电格={n_light if n_light is not None else '全部'}  "
          f"OPP_K={OPP_K}  建塔格上限={max_build or '不限'}", flush=True)

    rng = np.random.default_rng(0x20261115)
    plans: list = []
    rows = {"meta": {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": str(args.ckpt),
                     "k": K, "mode": "value_vs_hp", "vkeys": list(VKEYS),
                     "hp_scale": HP_SCALE, "sat": SAT, "opp_k": OPP_K,
                     "record_value": bool(args.record_value),
                     "light_n": (None if n_light is None else int(n_light)),
                     "dps_cfg": [list(d) for d in dps],
                     "engine": {k: v for k, v in rng_info.items() if k != "replay"}},
            "dps": []}

    for di, (seed, rnd, player) in enumerate(dps):
        dp_id = f"s{seed}r{rnd}p{player}"
        td = time.time()
        rp = Replayer(seed, verbose=True)
        st = rp.state_at_decision(rnd, player)
        rec = dict(dp_id=dp_id, seed=int(seed), round=int(rnd), player=int(player),
                   rounds=int(rp.rounds), remain=int(rp.rounds - rnd),
                   hp0=int(st.bases[0].hp), hp1=int(st.bases[1].hp),
                   coins=[int(x) for x in st.coins], base_rng=int(st._g.get_rng_state()),
                   n_towers=len(st.towers), n_ants=len(st.ants),
                   base_xy=[[int(st.bases[0].x), int(st.bases[0].y)],
                            [int(st.bases[1].x), int(st.bases[1].y)]],
                   hold={"hp": {}, "V": {}, "V_opp": {}, "ms": {}}, cells={}, light_sel=None)
        print(f"\n[dp {di + 1}/{len(dps)}] {dp_id} hp={rec['hp0']},{rec['hp1']} "
              f"coins={rec['coins']} towers={rec['n_towers']} ants={rec['n_ants']} "
              f"base={rec['base_xy']} 剩余~{rec['remain']} 回合", flush=True)

        # ── 格集合 ──
        am = pos_action_map(st, player, models)
        cells_of, meta_of = {}, {}
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            if cls == CLASS_BUILD:
                cells = legal_cells(st, player, CLASS_BUILD)
                if max_build > 0:
                    cells = cells[:max_build]
                sel_meta = {"mode": "all", "top": [], "rand": []}
            else:
                cells, sel_meta = pick_light_cells(st, player, am, n_light, rng)
            if cls == CLASS_LIGHT:
                rec["light_sel"] = sel_meta
            cells_of[cls] = [dict(x=int(x), y=int(y), pos=float(am[cls, x, y]),
                                  geo=cell_geo(st, player, int(x), int(y)),
                                  hp={h: [] for h in ("16", "32", "64", "T")},
                                  ms={h: [] for h in ("16", "32", "64", "T")},
                                  V={h: [] for h in VKEYS}, V_opp={h: [] for h in VKEYS},
                                  applied=[])
                             for (x, y) in cells]
            meta_of[cls] = dict(n_legal=len(legal_cells(st, player, cls)),
                                n_taken=len(cells), **sel_meta)
            print(f"[cell] 类{cls:>2}（{CLS_NAME[cls]}）合法={meta_of[cls]['n_legal']} "
                  f"取={len(cells)} 模式={sel_meta['mode']}", flush=True)
        rec["meta_cells"] = {str(c): meta_of[c] for c in (CLASS_BUILD, CLASS_LIGHT)}

        # ── 本 dp 的 plan 收尾（任务统一在 dp 循环外 dispatch）──
        rec["cells"] = {str(cls): cells_of[cls] for cls in (CLASS_BUILD, CLASS_LIGHT)}
        plans.append(rec)
        print(f"[plan] {dp_id} 就绪：建塔 {len(cells_of[CLASS_BUILD])} + 闪电 "
              f"{len(cells_of[CLASS_LIGHT])} 格 × K={K} = "
              f"{(1 + len(cells_of[CLASS_BUILD]) + len(cells_of[CLASS_LIGHT])) * K} 个任务"
              f"（plan 用时 {time.time() - td:.1f}s）", flush=True)

    # ══════════ 分发：串行（workers=1）或 mp.Pool（Windows = spawn）══════════
    workers = max(1, int(getattr(args, "workers", 1)))
    t_disp = time.time()
    pool = None
    if workers > 1:
        pool = mp.get_context("spawn").Pool(
            workers, initializer=_w_init,
            initargs=(str(args.ckpt), bool(args.record_value), plans))
        print(f"[par] spawn Pool × {workers} workers（每个 worker 自己 enable rng_engine、"
              f"加载一次值网、每个 dp 自己 replay 一次）", flush=True)
    else:
        _w_init(str(args.ckpt), bool(args.record_value), plans)
        print("[par] 串行 workers=1（**同一条代码路径**，用于对拍）", flush=True)
    v_n, v_ms = 0, 0.0
    try:
        for di, plan in enumerate(plans):
            tasks = _tasks_for(plan, K)
            res = _dispatch(tasks, pool, workers)
            rec = _assemble(plan, res, K, bool(args.record_value))
            v_n += sum(int(r["v_n"]) for r in res.values())
            v_ms += sum(float(r["v_ms"]) for r in res.values())
            rows["dps"].append(rec)
            print(f"[dp {di + 1}/{len(plans)}] {rec['dp_id']} 完成 {len(tasks)} 个任务  "
                  f"未生效 建塔={rec['apply_fail']['0']} 闪电={rec['apply_fail']['17']}  "
                  f"累计 {time.time() - t_disp:.1f}s", flush=True)
            if save:
                (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False),
                                                   encoding="utf-8")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    rows["meta"]["secs"] = round(time.time() - t_all, 1)
    rows["meta"]["dispatch_secs"] = round(time.time() - t_disp, 1)
    rows["meta"]["workers"] = workers
    rows["meta"]["cpu_count"] = os.cpu_count()
    rows["meta"]["value_forward"] = dict(n=int(v_n), ms=round(v_ms, 1),
                                         ms_each=round(v_ms / max(1, v_n), 3))
    if save:
        (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        print(f"\n[out] -> {out_dir / 'rows.json'} "
              f"({(out_dir / 'rows.json').stat().st_size / 1e6:.1f} MB)  "
              f"净耗时 {rows['meta']['secs']}s（分发 {rows['meta']['dispatch_secs']}s，"
              f"{workers} workers）  值网前向 {rows['meta']['value_forward']}", flush=True)
    return rows


# ══════════════════════════════════════════════════════════════════════════
# 3. 统计工具（故意不用 scipy：仓库其它探针也不依赖它）
# ══════════════════════════════════════════════════════════════════════════
def pearson(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or a.size != b.size:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def ols(x, y) -> dict:
    """一元 OLS y = a + b·x，带 SE / t / R²。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = int(x.size)
    if n < 4 or y.size != n:
        return {}
    xm, ym = float(x.mean()), float(y.mean())
    sxx = float(((x - xm) ** 2).sum())
    syy = float(((y - ym) ** 2).sum())
    if sxx <= 0 or syy <= 0:
        return {}
    sxy = float(((x - xm) * (y - ym)).sum())
    b = sxy / sxx
    a = ym - b * xm
    sse = float(((y - (a + b * x)) ** 2).sum())
    r2 = 1.0 - sse / syy
    dof = n - 2
    s2 = sse / dof if dof > 0 else float("nan")
    se_b = math.sqrt(s2 / sxx) if s2 == s2 else float("nan")
    se_a = math.sqrt(s2 * (1.0 / n + xm * xm / sxx)) if s2 == s2 else float("nan")
    return dict(n=n, a=a, b=b, r2=r2, se_a=se_a, se_b=se_b,
                t_a=(a / se_a if se_a and se_a > 0 else float("nan")),
                t_b=(b / se_b if se_b and se_b > 0 else float("nan")),
                pearson=sxy / math.sqrt(sxx * syy))


def mlr(X, y) -> dict:
    """多元 OLS（含截距）+ 各系数 t / R²。`X`: (n, p)。"""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n = int(y.size)
    if n < X.shape[1] + 3 or X.ndim != 2 or X.shape[0] != n:
        return {}
    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    sse = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    s2 = sse / max(1, n - Xd.shape[1])
    try:
        cov = s2 * np.linalg.inv(Xd.T @ Xd)
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(Xd.shape[1], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    return dict(n=n, beta=beta, se=se, t=t,
                r2=(1.0 - sse / sst) if sst > 0 else float("nan"))


def _z(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def _fi(x, nd=2) -> str:
    if x is None:
        return "nan"
    x = float(x)
    if math.isnan(x):
        return "nan"
    if not np.isfinite(x) or abs(x) >= 9999:
        return "inf"
    return f"{x:.{nd}f}"


def _med(x) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.median(v)) if v else float("nan")


def _mean(x) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.mean(v)) if v else float("nan")


# ══════════════════════════════════════════════════════════════════════════
# 4. 分析
# ══════════════════════════════════════════════════════════════════════════
def build_arrays(rows: dict) -> dict:
    """把 rows.json 摊成 `{(dp_id, cls): {H: {...}}}` 的 numpy 视图（唯一的数据入口）。"""
    out: dict = {}
    for d in rows["dps"]:
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            cells = d["cells"].get(str(cls)) or []
            if not cells:
                continue
            per: dict = {"cells": cells, "player": d["player"], "dp_id": d["dp_id"]}
            for h in VKEYS:
                M_hp = np.asarray([c["hp"][h] for c in cells], dtype=np.float64)
                hold_hp = np.asarray(d["hold"]["hp"][h], dtype=np.float64)
                if M_hp.ndim != 2 or M_hp.shape[1] != hold_hp.size:
                    continue
                rec = dict(M_hp=M_hp, hold_hp=hold_hp, D_hp=M_hp - hold_hp[None, :],
                           geo=np.asarray([[c["geo"]["d_own"], c["geo"]["d_opp"],
                                            c["geo"]["d_mid"]] for c in cells],
                                          dtype=np.float64),
                           pos=np.asarray([c["pos"] for c in cells], dtype=np.float64),
                           K=int(M_hp.shape[1]), n=len(cells))
                if d["hold"].get("V", {}).get(h):
                    M_v = np.asarray([c["V"][h] for c in cells], dtype=np.float64) * HP_SCALE
                    hold_v = np.asarray(d["hold"]["V"][h], dtype=np.float64) * HP_SCALE
                    rec.update(M_v=M_v, hold_v=hold_v, D_v=M_v - hold_v[None, :])
                    vo = d["hold"].get("V_opp", {}).get(h) or []
                    if vo and cls in (CLASS_BUILD, CLASS_LIGHT):
                        Mo = [c["V_opp"][h] for c in cells]
                        if all(len(r) == len(vo) for r in Mo):
                            rec["M_v_opp"] = np.asarray(Mo, dtype=np.float64) * HP_SCALE
                            rec["hold_v_opp"] = np.asarray(vo, dtype=np.float64) * HP_SCALE
                per[h] = rec
            out[(d["dp_id"], cls)] = per
    return out


def analyze(rows: dict) -> str:
    L: list = []
    W = L.append

    def hr(title, ch="="):
        W("")
        W(ch * 132)
        W(f"=== {title} ===")
        W(ch * 132)

    m = rows["meta"]
    A = build_arrays(rows)
    if not A:
        return "没有可用数据（rows.json 为空）"
    has_v = any("D_v" in per.get(h, {}) for per in A.values() for h in VKEYS)

    W("#" * 132)
    W("# HP 口径 vs 值网口径一致性探针 —— 自动生成，勿手改；结论见 docs/value_vs_hp_agreement_20261115.md")
    W("#" * 132)
    W(f"# 生成 {m['ts']}  ckpt={Path(m['ckpt']).name}  K={m['k']}  决策点={len(rows['dps'])}  "
      f"视界(值网)={m['vkeys']}  ×{m['hp_scale']} ⇒ HP 量纲  净耗时={m.get('secs')}s")
    W(f"# 值网前向：{m.get('value_forward')}   引擎：{m.get('engine', {}).get('loaded')}")
    W(f"# 口径：Δ(c,H,k) = ·(c,H,k) − ·(HOLD,H,k)（paired CRN：同一个 k 共用一条流）；"
      f"ΔV×{m['hp_scale']:.0f} 与 ΔHP 直接可比")
    W("")
    W(f"{'决策点':<20}{'回合':>5}{'玩家':>5}{'剩余':>5}{'建塔格':>7}{'闪电格':>7}"
      f"{'hp0':>5}{'hp1':>5}{'base(own/opp)':>16}  未生效(建/闪)  闪电格模式")
    for d in rows["dps"]:
        nb = len(d["cells"]["0"])
        nl = len(d["cells"]["17"])
        af = d.get("apply_fail") or {}
        bx = d.get("base_xy") or [[-1, -1], [-1, -1]]
        own, opp = bx[d["player"]], bx[1 - d["player"]]
        W(f"{d['dp_id']:<20}{d['round']:>5}{d['player']:>5}{d['remain']:>5}{nb:>7}{nl:>7}"
          f"{d['hp0']:>5}{d['hp1']:>5}"
          f"{f'{tuple(own)}/{tuple(opp)}':>16}  {af.get('0', 0)}/{af.get('17', 0)}"
          f"    {(d.get('light_sel') or {}).get('mode', '-')}")
    if not has_v:
        W("")
        W("⚠️ 本份 rows.json 没有值网读数（`--no-record-value` 跑的）⇒ 只能出 HP 侧摘要。")
        return "\n".join(L)

    # ═════════════ Ⓥ0 量级与饱和（读数 6 的① ②） ═════════════
    hr("Ⓥ0 量级与饱和（读数 6①②）：`V×20` 是不是和 `HP` 同尺度？`|V| ≥ 0.99` 的比例？")
    W("  raw = 绝对值口径（含 dp 间差异，用来比量级）；Δ = 减掉同流 HOLD 后的配对差（后面所有读数都用它）")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}"
      f"{'HP mean':>9}{'HP sd':>8}{'20V mean':>10}{'20V sd':>8}"
      f"{'ΔHP sd_k':>10}{'Δ20V sd_k':>11}{'σ比 V/HP':>10}"
      f"{'|V|≥.99':>9}{'|V|≥.99(Δ)':>11}{'|HP|≥20':>9}")
    agg0: dict = {}
    for (dp_id, cls), per in sorted(A.items()):
        for h in VKEYS:
            x = per.get(h)
            if not x or "D_v" not in x:
                continue
            M_hp, M_v = x["M_hp"], x["M_v"]
            D_hp, D_v = x["D_hp"], x["D_v"]
            sd_hp = float(np.mean(D_hp.std(axis=1, ddof=1))) if x["K"] > 1 else float("nan")
            sd_v = float(np.mean(D_v.std(axis=1, ddof=1))) if x["K"] > 1 else float("nan")
            sat = float(np.mean(np.abs(M_v / HP_SCALE) >= m["sat"]))
            sat_d = float(np.mean(np.abs(D_v / HP_SCALE) >= m["sat"]))
            sat_t = float(np.mean(np.abs(M_hp) >= HP_SCALE))
            W(f"{dp_id:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{x['n']:>5}"
              f"{M_hp.mean():>+9.2f}{M_hp.std(ddof=1):>8.2f}"
              f"{M_v.mean():>+10.2f}{M_v.std(ddof=1):>8.2f}"
              f"{sd_hp:>10.2f}{sd_v:>11.2f}"
              f"{(sd_v / sd_hp if sd_hp > 0 else float('nan')):>10.2f}"
              f"{sat * 100:>8.1f}%{sat_d * 100:>9.1f}%{sat_t * 100:>8.1f}%")
            agg0.setdefault((cls, h), []).append((sd_hp, sd_v, sat, sat_d, sat_t))
    W("")
    W(f"  {'汇总(4 dp 均值)':<20}{'类':>5}{'视界':>6}{'ΔHP sd_k':>10}{'Δ20V sd_k':>11}"
      f"{'σ比 V/HP':>10}{'|V|≥.99':>9}{'|V|≥.99(Δ)':>11}")
    for (cls, h), v in sorted(agg0.items()):
        a = np.asarray(v, dtype=np.float64)
        W(f"  {'':<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{a[:, 0].mean():>10.2f}"
          f"{a[:, 1].mean():>11.2f}"
          f"{(a[:, 1].mean() / a[:, 0].mean() if a[:, 0].mean() > 0 else float('nan')):>10.2f}"
          f"{a[:, 2].mean() * 100:>8.1f}%{a[:, 3].mean() * 100:>10.1f}%")
    W("")
    W("  读法：`σ比 V/HP` = mean_cell std_k(ΔV×20) / mean_cell std_k(ΔHP)。")
    W("        **< 1 ⇒ 同一个 K 下 V 的每格 SE 更小（V 是降噪器）**；> 1 ⇒ V 比 HP 还吵；")
    W("        ≈ 1 ⇒ V 没有降噪，选 V 只是因为「连续/确定性」而没有任何方差收益。")

    # 视角反对称性
    hr("Ⓥ0b 值网的玩家视角反对称性（`V(s, p)` 与 `−V(s, 1−p)` 差多少）——顺带查『玩家侧偏置』")
    W("  只在前 OPP_K 条流上记了 1−player 视角。若两者差异大 ⇒ 值网对『谁在问』不反对称，")
    W("  位置偏差里就会混进一个**座位相关**的成分（4 个 dp 是 p0/p1 交替的，能部分抵消）。")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}{'mean|V+ − V−|':>15}{'格间sd':>8}"
      f"{'corr(V+, −V−)':>15}")
    for (dp_id, cls), per in sorted(A.items()):
        for h in VKEYS:
            x = per.get(h) or {}
            if "M_v_opp" not in x:
                continue
            vp, vo = x["M_v"], -x["M_v_opp"]          # 期望 vo ≈ vp
            vp = vp[:, :vo.shape[1]]                  # M_v 是全部 K 条流；V_opp 只在前 OPP_K 条
            per_cell = np.abs(vp - vo).mean(axis=1)   # 每格平均差
            r = pearson(vp.ravel(), vo.ravel())
            W(f"{dp_id:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{x['n']:>5}"
              f"{float(per_cell.mean()):>15.2f}{float(per_cell.std(ddof=1)):>8.2f}{r:>15.3f}")
    W("  注：单位是 HP（×20 后）。`格间sd` 是逐格平均差的 std（含格间差异）。")

    # ═════════════ Ⓥ1 跨流相关（读数 1） ═════════════
    hr("Ⓥ1【读数 1】同一 (dp, 格) 的**跨流相关**：固定格，K 条流上 `V(s_H)` vs `HP@H`（值网能不能看到随机性）")
    W("  raw = (V×20, HP@H) 的跨流相关；Δ = (ΔV×20, ΔHP) 的跨流相关（把同流的 HOLD 常数吸收掉）")
    W("  ⚠️ `stats` 里直接含 hp_own/hp_enemy ⇒ **raw 相关有一部分是平凡的**（值网能『读』HP），")
    W("     它只证明『V 没瞎』，不代表 V 有超出 HP 的信息。**判决要看 Ⓥ3/Ⓥ4/Ⓥ5。**")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}"
      f"{'rawPearson中位':>14}{'rawPear>0':>10}{'rawPear>.5':>11}"
      f"{'rawSpear中位':>13}{'dPearson中位':>13}{'dPear>0':>9}")
    agg1: dict = {}
    for (dp_id, cls), per in sorted(A.items()):
        for h in VKEYS:
            x = per.get(h) or {}
            if "D_v" not in x:
                continue
            rp, rs, dp = [], [], []
            for i in range(x["n"]):
                rp.append(pearson(x["M_v"][i], x["M_hp"][i]))
                rs.append(spearman(x["M_v"][i], x["M_hp"][i]))
                dp.append(pearson(x["D_v"][i], x["D_hp"][i]))
            W(f"{dp_id:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{x['n']:>5}"
              f"{_med(rp):>14.3f}{float(np.mean([v > 0 for v in rp if v == v])):>10.2f}"
              f"{float(np.mean([v > 0.5 for v in rp if v == v])):>11.2f}"
              f"{_med(rs):>13.3f}{_med(dp):>13.3f}"
              f"{float(np.mean([v > 0 for v in dp if v == v])):>9.2f}")
            agg1.setdefault((cls, h), []).append((_med(rp), _med(rs), _med(dp)))
    W("")
    W(f"  {'汇总(dp 均值)':<20}{'类':>5}{'视界':>6}{'rawPearson':>12}{'rawSpearman':>13}"
      f"{'dPearson':>10}{'判据1(≥.5)':>12}")
    for (cls, h), v in sorted(agg1.items()):
        a = np.asarray(v, dtype=np.float64)
        W(f"  {'':<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{a[:, 0].mean():>12.3f}"
          f"{a[:, 1].mean():>13.3f}{a[:, 2].mean():>10.3f}"
          f"{('✓' if a[:, 0].mean() >= 0.5 else '✗'):>12}")
    W("  n 提示：K=32 时相关系数的 SE ≈ 1/√(K−3) ≈ 0.19 ⇒ 中位 0.5 ≈ 2.6σ、0.7 ≈ 3.6σ。")

    # ═════════════ Ⓥ2 决策点内跨格排序一致（读数 2） ═════════════
    hr("Ⓥ2【读数 2】决策点内**跨格排序**一致：`Spearman(mean_k ΔV×20, mean_k ΔHP)`（每 (dp,类,视界) 一个）")
    W("  这是『两个口径会不会把格子排成同一个顺序』——位置标签真正用到的东西。")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}{'ρ(ΔV,ΔHP)':>11}"
      f"{'ΔV spread':>10}{'ΔHP spread':>11}{'ΔV mean':>9}{'ΔHP mean':>9}")
    agg2: dict = {}
    for (dp_id, cls), per in sorted(A.items()):
        for h in VKEYS:
            x = per.get(h) or {}
            if "D_v" not in x:
                continue
            mv = x["D_v"].mean(axis=1)
            mh = x["D_hp"].mean(axis=1)
            r = spearman(mv, mh)
            W(f"{dp_id:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{x['n']:>5}{_fi(r, 3):>11}"
              f"{float(mv.max() - mv.min()):>10.2f}{float(mh.max() - mh.min()):>11.2f}"
              f"{float(mv.mean()):>+9.2f}{float(mh.mean()):>+9.2f}")
            agg2.setdefault((cls, h), []).append(r)
    W("")
    W(f"  {'汇总':<20}{'类':>5}{'视界':>6}{'ρ中位':>9}{'ρ均值':>9}{'≥0.7 比例':>11}{'≥0.4 比例':>11}"
      f"{'判据2(≥.7)':>11}")
    for (cls, h), v in sorted(agg2.items()):
        v2 = [x for x in v if x == x]
        W(f"  {'':<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{_med(v2):>+9.3f}{_mean(v2):>+9.3f}"
          f"{float(np.mean([x >= 0.7 for x in v2])) if v2 else float('nan'):>11.2f}"
          f"{float(np.mean([x >= 0.4 for x in v2])) if v2 else float('nan'):>11.2f}"
          f"{('✓' if _med(v2) >= 0.7 else '✗'):>11}")

    # ═════════════ Ⓥ3 标定斜率（读数 3） ═════════════
    hr("Ⓥ3【读数 3】标定：`ΔV×20 = a + b·ΔHP`（pooled 于该 (dp,类,视界) 的全部 格×流）")
    W("  b ≪ 1 ⇒ 值网对 16/32 回合的叶子**过冲/回归均值**（V 的变化幅度比真实 HP 小）；")
    W("  b ≫ 1 ⇒ 值网放大；a ≈ 0 ⇒ 无系统偏移（a 用『ΔV 减 b·ΔHP 后的公共偏移』读）。")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n点':>6}{'a':>8}{'a的t':>7}{'b':>7}{'b的t':>8}"
      f"{'R²':>7}{'Pearson':>8}{'ΔHP sd':>8}{'ΔV sd':>8}")
    agg3: dict = {}
    for (dp_id, cls), per in sorted(A.items()):
        for h in VKEYS:
            x = per.get(h) or {}
            if "D_v" not in x:
                continue
            f = ols(x["D_hp"].ravel(), x["D_v"].ravel())
            if not f:
                continue
            W(f"{dp_id:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{f['n']:>6}"
              f"{f['a']:>+8.2f}{f['t_a']:>+7.1f}{f['b']:>7.3f}{f['t_b']:>+8.1f}"
              f"{f['r2']:>7.3f}{f['pearson']:>8.3f}"
              f"{float(x['D_hp'].std()):>8.2f}{float(x['D_v'].std()):>8.2f}")
            agg3.setdefault((cls, h), []).append(f)
    W("")
    W(f"  {'汇总(pooled over 4 dp)':<22}{'类':>5}{'视界':>6}{'a':>8}{'b':>7}{'b的t':>8}"
      f"{'R²':>7}{'Pearson':>8}{'逐dp b':>26}")
    for (cls, h), v in sorted(agg3.items()):
        ys, xs = [], []
        for (dp_id, c2), per in sorted(A.items()):
            if c2 != cls or h not in per or "D_v" not in per[h]:
                continue
            xs.append(per[h]["D_hp"].ravel())
            ys.append(per[h]["D_v"].ravel())
        if not xs:
            continue
        f = ols(np.concatenate(xs), np.concatenate(ys))
        bs = [f2["b"] for f2 in v]
        W(f"  {'':<22}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{f['a']:>+8.2f}{f['b']:>7.3f}"
          f"{f['t_b']:>+8.1f}{f['r2']:>7.3f}{f['pearson']:>8.3f}"
          f"{('[' + ', '.join(f'{b:.2f}' for b in bs) + ']'):>26}")
    W("")
    W("  ⚠️ 这里的 ΔHP 本身是**带流噪声的整数**（σ_within 1.3~3.1 HP），所以 b<1 有两个来源：")
    W("     (i) 值网真的回归均值（对叶子的预测更平）；(ii) 变量误差（errors-in-variables 让斜率向下偏）。")
    W("     两者在**排序**上等价，但在**标定**上不同 —— Ⓥ5 的外样本比较不受这个混淆影响。")

    # ═════════════ Ⓥ4 位置相关偏差（读数 4，**关键**） ═════════════
    hr("Ⓥ4【读数 4｜关键】位置相关偏差：残差 `e = ΔV×20 − (a + b·ΔHP)` 对**格子几何属性**回归")
    W("  做法：① 逐 (dp,类,视界) 拟合 a/b；② 逐格取残差均值 r_c；③ r_c 对 d_own / d_opp / d_mid 求 Spearman；")
    W("       ④ 再把 4 dp 的全部格拼起来做多元 OLS（几何列**已 z-score** ⇒ 系数单位 = HP / 1σ几何），带 t。")
    W("  判据：|ρ| ≥ 0.35 且 4/4 dp 同号 ⇒ 『值网的偏差不是公共偏移，会污染位置排序』。")
    GEO = (("d_own", "离己方基地"), ("d_opp", "离敌方基地"), ("d_mid", "到中部蚁道"))
    agg4: dict = {}
    rc_store: dict = {}
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for h in VKEYS:
            hr2 = f"{CLS_NAME[cls]} / {HORIZ_LABEL[h]}"
            W("")
            W(f"  ── {hr2} ──")
            W(f"  {'决策点':<20}{'n格':>5}{'r_c sd':>8}"
              + "".join(f"{'ρ(' + g + ')':>12}" for g, _ in GEO)
              + f"{'b_own':>8}{'t':>7}{'b_opp':>8}{'t':>7}{'b_mid':>8}{'t':>7}{'R²':>7}")
            pooledX, pooledy = [], []
            for (dp_id, c2), per in sorted(A.items()):
                if c2 != cls or h not in per or "D_v" not in per[h]:
                    continue
                x = per[h]
                f = ols(x["D_hp"].ravel(), x["D_v"].ravel())
                if not f:
                    continue
                E = x["D_v"] - (f["a"] + f["b"] * x["D_hp"])
                r_c = E.mean(axis=1)
                rc_store[(dp_id, cls, h)] = r_c
                rhos = [spearman(r_c, x["geo"][:, j]) for j in range(3)]
                gz = np.column_stack([_z(x["geo"][:, j]) for j in range(3)])
                mf = mlr(gz, r_c)
                if mf:
                    W(f"{dp_id:<20}{x['n']:>5}{float(r_c.std(ddof=1)):>8.2f}"
                      + "".join(f"{_fi(v, 3):>12}" for v in rhos)
                      + f"{mf['beta'][1]:>+8.2f}{mf['t'][1]:>+7.1f}"
                        f"{mf['beta'][2]:>+8.2f}{mf['t'][2]:>+7.1f}"
                        f"{mf['beta'][3]:>+8.2f}{mf['t'][3]:>+7.1f}{mf['r2']:>7.3f}")
                else:
                    W(f"{dp_id:<20}{x['n']:>5}{float(r_c.std(ddof=1)):>8.2f}"
                      + "".join(f"{_fi(v, 3):>12}" for v in rhos))
                pooledX.append(gz)
                pooledy.append(r_c)
                for j, (g, _) in enumerate(GEO):
                    agg4.setdefault((cls, h, g), []).append(float(rhos[j]))
            if pooledX:
                X = np.vstack(pooledX)
                y = np.concatenate(pooledy)
                mf = mlr(X, y)
                if mf:
                    W(f"  {'POOLED(4 dp)':<20}{len(y):>5}{float(y.std(ddof=1)):>8.2f}"
                      + "".join(f"{'':>12}" for _ in GEO)
                      + f"{mf['beta'][1]:>+8.2f}{mf['t'][1]:>+7.1f}"
                        f"{mf['beta'][2]:>+8.2f}{mf['t'][2]:>+7.1f}"
                        f"{mf['beta'][3]:>+8.2f}{mf['t'][3]:>+7.1f}{mf['r2']:>7.3f}")
    W("")
    W(f"  {'汇总':<10}{'类':>5}{'视界':>6}" + "".join(f"{'ρ(' + g + ')中位':>16}" for g, _ in GEO)
      + f"{'命中几个':>9}{'判据4(位置有关)':>16}")
    pos_bias = {}
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for h in VKEYS:
            row = f"  {'':<10}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}"
            flags = []
            for g, _ in GEO:
                v = agg4.get((cls, h, g), [])
                v2 = [t for t in v if t == t]
                row += f"{_med(v2):>+16.3f}"
                if v2:
                    same = (all(t > 0 for t in v2) or all(t < 0 for t in v2)) and len(v2) >= 4
                    flags.append(bool(abs(_med(v2)) >= 0.35 and same))
            bad = any(flags)
            pos_bias[(cls, h)] = bad
            row += f"{f'{sum(flags)}/3':>9}"
            row += f"{('⚠️ 有关' if bad else '无关'):>16}"
            W(row)
    W("  注：残差 r_c 在**aggregate**上对 ΔHP 正交（OLS 的性质），所以『r_c 与几何相关』不等于『ΔHP 与几何相关』；")
    W("      它问的是『**扣掉 HP 之后**，值网的剩余判断是否随位置系统变化』——正是位置标签最怕的东西。")

    # ── Ⓥ4b 两个标签**本身**与几何的关系（机制：V 是"偏好更强"还是"偏好不同"）──
    W("")
    W(f"  ── Ⓥ4b 机制对照：`mean_k ΔHP` 与 `mean_k ΔV` **各自**与几何的 Spearman（4 dp 中位）──")
    W(f"  {'类':>5}{'视界':>6}" + "".join(f"{'ρ(ΔHP,' + g + ')':>15}{'ρ(ΔV,' + g + ')':>14}"
                                     for g, _ in GEO))
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for h in VKEYS:
            row = f"  {CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}"
            for j, (g, _) in enumerate(GEO):
                ah, av = [], []
                for (dp_id, c2), per in sorted(A.items()):
                    if c2 != cls or h not in per or "D_v" not in per[h]:
                        continue
                    x = per[h]
                    ah.append(spearman(x["D_hp"].mean(axis=1), x["geo"][:, j]))
                    av.append(spearman(x["D_v"].mean(axis=1), x["geo"][:, j]))
                row += f"{_med(ah):>+15.3f}{_med(av):>+14.3f}"
            W(row)
    W("  读法：若两者同号且 ΔV 更负 ⇒ V **放大**了同一个几何偏好；若 ΔHP≈0 而 ΔV 明显非零 ⇒")
    W("        V 有一个 **HP 口径不支持**的位置偏好（这就是 Ⓥ4 残差里被检出来的那部分）。")

    # ═════════════ Ⓥ5 winner's curse 对照（读数 5，**最终裁决**） ═════════════
    hr("Ⓥ5【读数 5｜最终裁决】HP 当统一裁判：一半流选 top-1 格、另一半流评 `ΔHP`")
    W("  三个臂（都用前 K/2 条流选格，都在**后 K/2 条流的 ΔHP** 上评估）：")
    W("    · HP 臂：按 mean_A ΔHP 选 argmax          · V 臂：按 mean_A ΔV×20 选 argmax")
    W("    · 混合臂（附加，非预注册）：0.5·z(mean_A ΔV) + 0.5·z(mean_A ΔHP) 选 argmax")
    W("  增益 = mean_B ΔHP(选中格) − mean_cells(mean_B ΔHP)（相对『随便挑一格』，单位 HP）")
    W("  先给**固定前后半**（k<16 选 / k≥16 评），再给 50 次随机 16/16 划分的均值±SE（paired）。")

    arms = ("HP", "V", "blend")

    def _pick_gain(D_hp, D_v, idxA, idxB):
        mh = D_hp[:, idxA].mean(axis=1)
        mv = D_v[:, idxA].mean(axis=1)
        blend = 0.5 * _z(mv) + 0.5 * _z(mh)
        out = {}
        base_B = D_hp[:, idxB].mean(axis=1)
        for name, score in (("HP", mh), ("V", mv), ("blend", blend)):
            i = int(np.argmax(score))
            out[name] = (int(i), float(base_B[i] - base_B.mean()),
                         float(score[i] - score.mean()))
        return out

    W("")
    W("  ── (a) 固定前后半 ──")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}{'K_A/K_B':>8}"
      f"{'gain(HP选)':>11}{'gain(V选)':>10}{'gain(混合)':>10}{'V−HP':>8}"
      f"{'选同格?':>8}{'in-sample V−HP':>15}")
    agg5: dict = {}
    for (dp_id, cls), per in sorted(A.items()):
        for h in VKEYS:
            x = per.get(h) or {}
            if "D_v" not in x:
                continue
            K = x["K"]
            hf = K // 2
            idxA, idxB = np.arange(hf), np.arange(hf, K)
            g = _pick_gain(x["D_hp"], x["D_v"], idxA, idxB)
            W(f"{dp_id:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{x['n']:>5}"
              f"{f'{hf}/{K - hf}':>8}"
              f"{g['HP'][1]:>+11.2f}{g['V'][1]:>+10.2f}{g['blend'][1]:>+10.2f}"
              f"{g['V'][1] - g['HP'][1]:>+8.2f}"
              f"{('是' if g['V'][0] == g['HP'][0] else '否'):>8}"
              f"{g['V'][2] - g['HP'][2]:>+15.2f}")
            for a in arms:
                agg5.setdefault((cls, h, a), []).append(g[a][1])
    W("")
    W(f"  {'汇总(4 dp 均值)':<20}{'类':>5}{'视界':>6}{'gain(HP选)':>11}{'gain(V选)':>10}"
      f"{'gain(混合)':>10}{'V−HP':>8}{'判据5(V≥HP)':>13}")
    v5_ok = {}
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for h in VKEYS:
            a = agg5.get((cls, h, "HP"))
            b = agg5.get((cls, h, "V"))
            c = agg5.get((cls, h, "blend"))
            if not a or not b:
                continue
            d = np.asarray(b) - np.asarray(a)
            ok = bool(np.mean(d) >= 0 and int(np.sum(d >= 0)) >= 3)
            v5_ok[(cls, h)] = ok
            W(f"  {'':<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{np.mean(a):>+11.2f}"
              f"{np.mean(b):>+10.2f}{(np.mean(c) if c else float('nan')):>+10.2f}"
              f"{np.mean(d):>+8.2f}{('✓' if ok else '✗'):>13}")
    W("")
    W("  ── (b) 50 次随机 16/16 划分（paired；± 是逐 dp 均值的 SE）──")
    rng = np.random.default_rng(0x5EED)
    W(f"  {'类':>5}{'视界':>6}{'gain(HP选)':>12}{'gain(V选)':>11}{'gain(混合)':>11}"
      f"{'V−HP':>9}{'SE(V−HP)':>10}{'V赢的比例':>11}{'V≥HP dp数':>11}")
    v5r_ok = {}
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for h in VKEYS:
            gh, gv, gb, wins = [], [], [], []
            for (dp_id, c2), per in sorted(A.items()):
                if c2 != cls or h not in per or "D_v" not in per[h]:
                    continue
                x = per[h]
                K = x["K"]
                hf = K // 2
                if hf < 4:
                    continue
                acc = {a: [] for a in arms}
                for _ in range(N_SPLIT):
                    perm = rng.permutation(K)
                    g = _pick_gain(x["D_hp"], x["D_v"], perm[:hf], perm[hf:])
                    for a in arms:
                        acc[a].append(g[a][1])
                gh.append(float(np.mean(acc["HP"])))
                gv.append(float(np.mean(acc["V"])))
                gb.append(float(np.mean(acc["blend"])))
                wins.append(float(np.mean(np.asarray(acc["V"]) >= np.asarray(acc["HP"]))))
            if not gh:
                continue
            d = np.asarray(gv) - np.asarray(gh)
            se = float(np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
            v5r_ok[(cls, h)] = bool(np.mean(d) >= 0)
            W(f"  {CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{np.mean(gh):>+12.2f}{np.mean(gv):>+11.2f}"
              f"{np.mean(gb):>+11.2f}{np.mean(d):>+9.2f}{se:>10.2f}"
              f"{np.mean(wins):>11.2f}{int(np.sum(d >= 0))}/{len(d):>3}")
    W("  注：`gain` 已经减掉『后一半流上的格均值』⇒ 随机挑格的期望是 0，所以**正数 = 真有外样本增益**。")
    W("      4 个 dp 之间不独立（同一批 replay），所以别把 dp 数当样本量做显著性检验。")

    W("")
    W("  ── (c) 外样本**排序迁移**：用前一半流的分数排序，在后一半流的 `ΔHP` 上算 Spearman ──")
    W("      （位置标签最终是拿来学**排序**的，这条比 top-1 更贴近真实用法；裁判仍是 HP）")
    W(f"  {'类':>5}{'视界':>6}{'ρ(HP选→HP评)':>15}{'ρ(V选→HP评)':>14}{'ρ(混合→HP评)':>15}"
      f"{'V−HP':>8}{'V≥HP dp数':>11}")
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for h in VKEYS:
            rh, rv, rb = [], [], []
            for (dp_id, c2), per in sorted(A.items()):
                if c2 != cls or h not in per or "D_v" not in per[h]:
                    continue
                x = per[h]
                K = x["K"]
                hf = K // 2
                if hf < 3:
                    continue
                mhA = x["D_hp"][:, :hf].mean(axis=1)
                mvA = x["D_v"][:, :hf].mean(axis=1)
                mhB = x["D_hp"][:, hf:].mean(axis=1)
                bl = 0.5 * _z(mvA) + 0.5 * _z(mhA)
                rh.append(spearman(mhA, mhB))
                rv.append(spearman(mvA, mhB))
                rb.append(spearman(bl, mhB))
            if not rh:
                continue
            d = np.asarray(rv) - np.asarray(rh)
            W(f"  {CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{_mean(rh):>+15.3f}{_mean(rv):>+14.3f}"
              f"{_mean(rb):>+15.3f}{np.mean(d):>+8.3f}{int(np.sum(d >= 0))}/{len(d):>3}")

    # ── (d) 账本：**位置偏差的尺度** vs **降噪收益**（解释为什么 V 明明更平滑却挑得更差）──
    W("")
    W("  ── (d) 账本：`sd_cells(r_c)`（位置偏差尺度）vs `(σ_HP − σ_V)/√(K/2)`（选格那一半的降噪收益）──")
    W("     两边都是 HP 单位；偏差 ≫ 收益 ⇒ 无论 V 多平滑，都会把排序带偏。")
    W(f"  {'类':>5}{'视界':>6}{'σ_HP':>8}{'σ_V':>8}{'降噪收益':>10}"
      f"{'偏差 sd(r_c)':>13}{'偏差/收益':>10}{'净结论':>10}")
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for h in VKEYS:
            s_hp, s_v, bias = [], [], []
            for (dp_id, c2), per in sorted(A.items()):
                if c2 != cls or h not in per or "D_v" not in per[h]:
                    continue
                x = per[h]
                s_hp.append(float(np.mean(x["D_hp"].std(axis=1, ddof=1))))
                s_v.append(float(np.mean(x["D_v"].std(axis=1, ddof=1))))
                rc = rc_store.get((dp_id, cls, h))
                if rc is not None and rc.size > 2:
                    bias.append(float(rc.std(ddof=1)))
            if not s_hp:
                continue
            K = int(rows["meta"]["k"])
            sh, sv, bi = _mean(s_hp), _mean(s_v), _mean(bias)
            gain = (sh - sv) / math.sqrt(max(1.0, K / 2.0))
            ratio = bi / gain if gain > 0 else float("inf")
            W(f"  {CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>6}{sh:>8.2f}{sv:>8.2f}{gain:>+10.2f}"
              f"{bi:>13.2f}{_fi(ratio, 1):>10}{('V亏' if ratio > 1 else 'V赚'):>10}")

    # ═════════════ Ⓥ6 结论判据（预注册） ═════════════
    hr("Ⓥ6 按**预注册判据**（`docs/plan_probe_value_vs_hp_20261115.md` §3）自动裁决")
    c1 = _mean([t[0] for lst in agg1.values() for t in lst])   # 跨流 raw Pearson 的 dp 均值
    c2 = _med([x for v in agg2.values() for x in v if x == x])
    c3 = any(pos_bias.values())
    c4 = all(v5_ok.values()) if v5_ok else False
    c4r = all(v5r_ok.values()) if v5r_ok else False
    W(f"  判据1 跨流相关（raw Pearson，4dp/类/视界均值）= {_fi(c1, 3)}  （阈值 ≥0.5）  -> "
      f"{'✓' if c1 >= 0.5 else '✗'}")
    W(f"  判据2 排序一致（ρ 的中位，全部 dp×类×视界）= {_fi(c2, 3)}  （阈值 ≥0.7）  -> "
      f"{'✓' if c2 >= 0.7 else '✗'}")
    W(f"  判据3 残差与位置无关（逐 (类,视界) 都判『无关』）-> {'✓' if not c3 else '✗'}"
      f"（有关的位置效应：{[(' '.join([CLS_SHORT[c], HORIZ_LABEL[h]])) for (c, h), bad in pos_bias.items() if bad]}）")
    W(f"  判据4 V 挑格的 HP 增益 ≥ HP 自己挑的（固定前后半，全部 (类,视界)）-> {'✓' if c4 else '✗'}"
      f"（随机划分版：{'✓' if c4r else '✗'}）")
    W("")
    if c1 < 0.5:
        verdict = ("**值网对这 16/32 回合的叶子没有分辨力**（跨流相关 ≈0）⇒ 标签只能用 HP"
                   "（与预注册第 3 条一致）")
    elif c3:
        verdict = ("**值网有位置相关偏差**（残差随几何系统变化）⇒ 即便排序一致也要谨慎：**用 HP，或 HP+V 混合**"
                   "（与预注册第 2 条一致）")
    elif c2 >= 0.7 and c4:
        verdict = "**V 是更好的标签**（更低方差、无位置偏差、外样本挑格不输 HP）（预注册第 1 条）"
    else:
        verdict = "**混合/保守**：条件没有全部满足（见上面 4 条），默认退回 HP"
    W(f"  ==> {verdict}")

    # ═════════════ Ⓥ7 成本 ═════════════
    hr("Ⓥ7 成本实测")
    vf = m.get("value_forward") or {}
    n_pts = 0
    for (dp_id, cls), per in A.items():
        for h in VKEYS:
            x = per.get(h) or {}
            n_pts += x["n"] * x.get("K", 0)
    W(f"  值网前向 {vf.get('n')} 次，累计 {vf.get('ms')} ms（含 encode），单次 {vf.get('ms_each')} ms")
    W(f"  被分析的 (格×流×视界) 点数 = {n_pts}（其余是 HOLD 基线与 1−player 视角）")
    W(f"  端到端净耗时 {m.get('secs')} s（{m.get('workers', '?')} workers，分发 "
      f"{m.get('dispatch_secs', '?')} s；HP 的 4 个视界是同一个 rollout 的副产品）")
    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════════════
# 5. 串并行对拍（`--mode speedtest`）：同一条代码路径，串行 vs Pool
# ══════════════════════════════════════════════════════════════════════════
def _cmp_rows(ra: dict, rb: dict) -> list:
    """逐位比较两份 rows（**故意不比较 `ms`**，那是墙钟）。返回差异清单。"""
    diffs: list = []
    if len(ra.get("dps") or []) != len(rb.get("dps") or []):
        return [f"dp 数不同 {len(ra['dps'])} vs {len(rb['dps'])}"]
    for da, db in zip(ra["dps"], rb["dps"]):
        if da["dp_id"] != db["dp_id"]:
            diffs.append(f"dp_id {da['dp_id']} vs {db['dp_id']}")
            continue
        for hz in (da["hold"].get("hp") or {}):
            if list(da["hold"]["hp"][hz]) != list(db["hold"]["hp"][hz]):
                diffs.append(f"{da['dp_id']} hold.hp[{hz}]")
        for hz in (da["hold"].get("V") or {}):
            if list(da["hold"]["V"][hz]) != list(db["hold"]["V"][hz]):
                diffs.append(f"{da['dp_id']} hold.V[{hz}]")
        for hz in (da["hold"].get("V_opp") or {}):
            if list(da["hold"]["V_opp"][hz]) != list(db["hold"]["V_opp"][hz]):
                diffs.append(f"{da['dp_id']} hold.V_opp[{hz}]")
        for cls in ("0", "17"):
            ca, cb = da["cells"][cls], db["cells"][cls]
            if [(c["x"], c["y"]) for c in ca] != [(c["x"], c["y"]) for c in cb]:
                diffs.append(f"{da['dp_id']} 类{cls} 格集合不同")
                continue
            for x_, y_ in zip(ca, cb):
                tag = f"{da['dp_id']} 类{cls}({x_['x']},{x_['y']})"
                for hz in (x_.get("hp") or {}):
                    if list(x_["hp"][hz]) != list(y_["hp"][hz]):
                        diffs.append(f"{tag}.hp[{hz}]")
                for hz in (x_.get("V") or {}):
                    if list(x_["V"][hz]) != list(y_["V"][hz]):
                        diffs.append(f"{tag}.V[{hz}]")
                for hz in (x_.get("V_opp") or {}):
                    if list(x_["V_opp"][hz]) != list(y_["V_opp"][hz]):
                        diffs.append(f"{tag}.V_opp[{hz}]")
                if list(x_["applied"]) != list(y_["applied"]):
                    diffs.append(f"{tag}.applied")
    return diffs


def speedtest(args) -> int:
    """同一条代码路径，串行 vs 并行：墙钟 + **逐位等价**证明（两个子集规模各一次）。"""
    import copy
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = [(int(args.speed_cells), int(args.speed_k)),
            (int(args.speed_cells2), int(args.speed_k2))]
    rows_out = []
    all_diffs: list = []
    for (n_cells, kk) in grid:
        base = copy.copy(args)
        base.max_dps = 1
        base.k = int(kk)
        base.light_n = "0"                       # 测速子集不含闪电（省时间）
        base.max_build_cells = int(n_cells)
        n_task = (n_cells + 1) * int(kk)
        print(f"[speed] 子集 = 1 dp × {n_cells} 建塔格 × K={kk}"
              f"（+ 每 k 一条 HOLD；共 {n_task} 个任务）", flush=True)
        a = copy.copy(base)
        a.workers = 1
        w0 = time.time()
        rows_s = run_probe(a, save=False)
        t_s = time.time() - w0
        b = copy.copy(base)
        b.workers = max(1, int(args.workers))
        w0 = time.time()
        rows_p = run_probe(b, save=False)
        t_p = time.time() - w0
        diffs = _cmp_rows(rows_s, rows_p)
        all_diffs += diffs
        n_hp = sum(len(v) for d in rows_s["dps"] for c in d["cells"]["0"]
                   for v in c["hp"].values())
        n_v = sum(len(v) for d in rows_s["dps"] for c in d["cells"]["0"]
                  for v in c["V"].values())
        rows_out.append(dict(cells=n_cells, k=kk, tasks=n_task,
                             serial_wall_s=round(t_s, 2), par_wall_s=round(t_p, 2),
                             speedup=round(t_s / max(t_p, 1e-9), 2),
                             serial_secs=rows_s["meta"].get("secs"),
                             par_secs=rows_p["meta"].get("secs"),
                             serial_dispatch=rows_s["meta"].get("dispatch_secs"),
                             par_dispatch=rows_p["meta"].get("dispatch_secs"),
                             n_hp_values=n_hp, n_v_values=n_v,
                             equal=bool(not diffs), n_diff=len(diffs)))
    res = dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), workers=int(args.workers),
               cpu_count=os.cpu_count(), subsets=rows_out,
               equal=bool(not all_diffs), diffs=all_diffs[:20])
    (out_dir / "speedtest.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    L = ["", "=" * 104,
         "=== 串并行对拍（**同一条代码路径**，只差 `--workers`） ===",
         "=" * 104,
         f"  cpu_count={os.cpu_count()}  workers={int(args.workers)}  "
         f"（每个 worker `torch.set_num_threads(1)`）",
         f"{'子集(1dp×格×K)':<22}{'任务数':>7}{'串行墙钟':>10}{'并行墙钟':>10}"
         f"{'加速比':>8}{'串行/并行 compute':>22}{'逐位等价':>10}"]
    for r in rows_out:
        label = f"{r['cells']}格 × K={r['k']}"
        prog = f"{r['serial_secs']}/{r['par_secs']}s"
        L.append(f"{label:<22}{r['tasks']:>7}"
                 f"{r['serial_wall_s']:>10.2f}{r['par_wall_s']:>10.2f}"
                 f"{r['speedup']:>7.2f}×{prog:>22}"
                 f"{('✅' if r['equal'] else '❌'):>10}")
    L += [f"  逐位比较：HP 值 {rows_out[0]['n_hp_values']} + V 值 {rows_out[0]['n_v_values']} "
          f"（小集）/ {rows_out[-1]['n_hp_values']} + {rows_out[-1]['n_v_values']}（大集）"
          f" + V_opp + applied；**不比 ms**"
          f" -> {'✅ 全部完全相同' if not all_diffs else f'❌ {len(all_diffs)} 处不同'}",
          "  读法：小集里并行**比串行还慢**是正常的 —— 8 个 spawn worker 的固定开销",
          "        （import torch + 载 ckpt + 每个 dp replay 一次，实测 ~3~5 s）摊不掉 36 个任务；",
          "        任务数上千后固定开销被摊平，加速比才接近 workers 数（见文档里的全量实测）。"]
    for d in all_diffs[:10]:
        L.append(f"    ✗ {d}")
    rep = "\n".join(L)
    (out_dir / "speedtest.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep, flush=True)
    return 0 if not all_diffs else 1


# ══════════════════════════════════════════════════════════════════════════
# 6. main
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="HP 口径 vs 值网口径一致性探针（只读）")
    ap.add_argument("--mode", choices=["all", "run", "analyze", "speedtest"], default="all")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--k", type=int, default=32, help="每条格的流数（paired CRN）")
    ap.add_argument("--max-dps", type=int, default=len(DPS), help="只跑前 N 个决策点（冒烟用）")
    ap.add_argument("--light-n", default="24",
                    help="闪电取多少格：整数（默认 24 = posnet top-8 + 均匀 16）、0（不取）或 all")
    ap.add_argument("--max-build-cells", type=int, default=0,
                    help="只取前 N 个建塔格（冒烟/测速用；0 = 全取）")
    ap.add_argument("--workers", type=int, default=8,
                    help="并行 worker 数；1 = 串行（仓库纪律：总进程数 ≤16）")
    ap.add_argument("--speed-k", type=int, default=4, help="speedtest 小集的 K")
    ap.add_argument("--speed-cells", type=int, default=8, help="speedtest 小集的建塔格数")
    ap.add_argument("--speed-k2", type=int, default=8, help="speedtest 大集的 K")
    ap.add_argument("--speed-cells2", type=int, default=33, help="speedtest 大集的建塔格数")
    ap.add_argument("--record-value", action=argparse.BooleanOptionalAction, default=True,
                    help="是否记录值网 V(s_H)（默认开；--no-record-value 可只跑 HP 侧做成本对照）")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.json"

    if args.mode == "speedtest":
        return speedtest(args)

    if args.mode == "analyze":
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
        rep = analyze(rows)
        (out / "report.txt").write_text(rep + "\n", encoding="utf-8")
        print(rep)
        return 0

    rows = run_probe(args)
    rep = analyze(rows)
    (out / "report.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
