# -*- coding: utf-8 -*-
"""**位置标签采集器 v2**：RNG 重掷 × K=32 + HOLD 基线（CRN）+ 8 workers —— 建塔（类 0）pilot。

规格 / 口径（**唯一来源，本脚本不重新讨论**）
--------------------------------------------
* `docs/plan_posnet_retrain_20261115.md` §3.1/§3.2/§3.3/§4：
  **标签 = `HP@H`**；**建塔 H=16**、闪电 H=32；**K≥32**；类内 per-decision z-score；**不换 V、不混合**；
* `docs/value_vs_hp_agreement_20261115.md` §0/§5：为什么不用 `V(叶子)`（压缩 2~4× + 闪电有位置相关偏差）；
* `docs/plan_pos_rng_collect_pilot_20261115.md`：本采集器的**计划 + 抽样规则 + 判据**（预注册）。

一句话
------
对每个「建塔合法」的决策点，取 **12 格**（4 = posnet top + 8 = 均匀随机），每格跑 **K=32 条重掷流**，
**HOLD 基线共用同一批流**（CRN 配对）⇒ `Δ(cell,k) = HP@H(cell,k) − HP@H(HOLD,k)`；
落盘 `training_history/pos_rng/<tag>.npz`（字段与 `train_pos_rollout.py` 的 loader 对齐）。

复用（**一行逻辑都不复制**）
--------------------------
`code/test_match/probe_rng_reseed.py` 的
`Replayer / bootstrap_rng(rng_engine.enable) / legal_cells / rollout / derive_rng_state / load_models / spearman`。
并行骨架照抄 `probe_value_vs_hp.py`：粒度 `(dp_id, cls, cell_idx, k)` + `imap_unordered`，
worker 内先 `rng_engine.enable()`、`available()` 断言两次、值网（可选）只加载一次、`torch.set_num_threads(1)`。

🔴 四条写死的边界
----------------
1. **重掷只用于采集标签，绝不进搜索 rollout**（`docs/engine_rng_survey.md:441`）；
2. **不改搜索代码 / 引擎 / pyd**（全程只读引擎，复用 `code/cpp_engine/rng_build/native_game.pyd`）；
3. **总进程数 ≤16** ⇒ `--workers` 默认 8（1 父 + 8 worker = 9）；
4. **`cell` 存 `(x, y)`**：`action_map` 的空间轴是 `[x][y]`（`decoder.py:204`、`mc_quiet.py:156`、
   `features.py:179`）⇒ `am[cls, cell[0], cell[1]]` 才命中该格。
   `train_pos_rollout.py` 头部注释的 "(row,col)=(y,x)" 与它自己的 loader 自相矛盾，存 (y,x) 会把目标转置；
   本脚本另存 `cell_yx` 仅供对拍，并做方向自检（`pos_legal_mean` vs `pos_trans_mean`）。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"; $env:AZAI_TORCH_THREADS = "1"

# ① 串并行逐位对拍（同 1 dp × 4 格 × 4 流，含 HOLD；必须 0 处差异）≈ 30 s
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode verify --workers 8

# ② pilot（10 局 × ≤24 dp，12 格 × K=32，8 workers）≈ 5~10 min
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode all --workers 8 `
    --out training_history/pos_rng/pilot10

# ③ 只重跑分析（复用 npz，秒级）→ 四个质量读数
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode analyze `
    --out training_history/pos_rng/pilot10

# 冒烟（1 局、2 dp、K=4、串行）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode all --games 1 `
    --max-dp-per-game 2 --k 4 --workers 1 --out training_history/pos_rng/smoke
```

产物
----
| 文件 | 内容 |
|---|---|
| `<out>.npz` | 训练行（`board/stats/player/head/cls/cell/adv/cnt` + `d16/d32/dT/hold*/pos/is_top/...`） |
| `<out>.summary.json` | 规模、成本、方向自检、逐 dp 元信息 |
| `<out>.report.txt` | `--mode analyze` 的四个质量读数（人读） |
| `<out>.mem.csv` | 每 2 s 的父子进程 RSS 采样 |
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
_TEST = _REPO / "code" / "test_match"
for _p in (str(_TEST), str(_REPO / "code"), str(_REPO / "Ant-Game"), str(_REPO / "Ant-Game" / "SDK")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from probe_rng_reseed import (  # noqa: E402
    CLASS_BUILD,
    DEFAULT_CKPT,
    HKEYS,
    HORIZ_LABEL,
    OP_BUILD,
    REPO,
    Replayer,
    bootstrap_rng,
    derive_rng_state,
    legal_cells,
    load_models,
    rollout,
    spearman,
)

DATA_DIR = REPO / "training_history" / "collect_v3_full"
DEFAULT_OUT = REPO / "training_history" / "pos_rng" / "pilot10"
PREV_VS_HP = REPO / "match_results" / "value_vs_hp_20261115" / "rows.json"   # 重叠对拍用

# `probe_*` 的 4 个决策点（同一批 replay、同一个 dp_id）—— pilot 里**强制包含**，用于逐位对拍
PROBE_DPS = ((9000543, 155, 0), (9000592, 202, 1), (9000426, 244, 0), (9000508, 280, 1))
VKEYS = ("16", "32")            # 只有 --record-value 时才取值网（默认关）
MAIN_H = "16"                   # 建塔主标签视界（§3.2）
EVAL_H = "32"                   # 评估视界（§3.2）


# ══════════════════════════════════════════════════════════════════════════
# 0. 小工具
# ══════════════════════════════════════════════════════════════════════════
def _seed_of(dp_id: str) -> int:
    """格抽样用的**确定性**种子（与流种子分开：抽样不许扰动 RNG 流）。"""
    return int.from_bytes(hashlib.blake2b(dp_id.encode(), digest_size=8).digest(), "big")


def _rec_ops(rec, pl):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return [Operation(OperationType(int(t)), int(a0), int(a1)) for (t, a0, a1) in rec[f"op{pl}"]]


def _make_op(op_type: int, x: int, y: int):
    """`Operation(op_type, x, y)`（惰性 import：建局之后才可用）。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType(int(op_type)), int(x), int(y))


def _fi(x, nd=2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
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


def _q(x, p) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.percentile(v, p)) if v else float("nan")


class MemSampler(threading.Thread):
    """每 2 s 采一次「本进程 + 全部子进程」的 RSS（`--workers` 并行时看内存）。"""

    def __init__(self, path: Path, interval: float = 2.0):
        super().__init__(daemon=True)
        self.path, self.interval = Path(path), float(interval)
        self.stop_evt = threading.Event()
        self.peak = 0.0
        self.n_peak = 0
        self.rows: list = []

    def run(self) -> None:
        try:
            import psutil
        except Exception:
            return
        me = psutil.Process()
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("t_s,n_proc,rss_mb\n")
            t0 = time.time()
            while not self.stop_evt.is_set():
                tot, n = 0, 0
                try:
                    for q in [me] + me.children(recursive=True):
                        try:
                            tot += int(q.memory_info().rss)
                            n += 1
                        except Exception:
                            pass
                except Exception:
                    pass
                mb = tot / 1e6
                self.rows.append((time.time() - t0, n, mb))
                if mb > self.peak:
                    self.peak, self.n_peak = mb, n
                f.write(f"{time.time() - t0:.1f},{n},{mb:.1f}\n")
                f.flush()
                self.stop_evt.wait(self.interval)

    def stop(self) -> dict:
        self.stop_evt.set()
        self.join(timeout=5.0)
        return dict(peak_rss_mb=round(self.peak, 1), peak_nproc=int(self.n_peak),
                    samples=len(self.rows))


# ══════════════════════════════════════════════════════════════════════════
# 1. 决策点扫描 / 选择 / 格抽样（**父进程**，需要 posnet 前向）
# ══════════════════════════════════════════════════════════════════════════
def game_meta(seed: int) -> dict | None:
    p = DATA_DIR / f"az_selfplay_seed{int(seed)}.replay.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    rounds = int((j.get("result") or {}).get("rounds") or len(j["steps"]))
    return dict(seed=int(seed), rounds=rounds, path=str(p))


def scan_candidates(seed: int, rounds: int, from_round: int, to_round: int,
                    min_remain: int) -> list:
    """扫一个 replay：返回 `[(round, player, n_legal_build, coins, remain)]`（**只读**）。"""
    rp = Replayer(seed, verbose=False)
    out: list = []
    st = rp.st
    for r in range(0, int(to_round) + 1):
        rec = rp.by_round.get(r)
        if rec is None or st.terminal:
            break
        ops0, ops1 = _rec_ops(rec, 0), _rec_ops(rec, 1)
        for pl, ops_before in ((0, None), (1, (0, ops0))):
            if not (int(from_round) <= r <= int(to_round)):
                continue
            remain = int(rounds - r)
            if remain < int(min_remain):
                continue
            if ops_before is not None and ops_before[1]:
                st.apply_operation_list(ops_before[0], ops_before[1])
                ops0 = []                            # 已落地，别重复 apply
            n_legal = len(legal_cells(st, pl, CLASS_BUILD))
            if n_legal <= 0:
                continue
            out.append(dict(round=int(r), player=int(pl), n_legal=int(n_legal),
                            coins=int(st.coins[pl]), remain=remain))
        if ops0:
            st.apply_operation_list(0, ops0)
        if ops1:
            st.apply_operation_list(1, ops1)
        if st.terminal:
            break
        st.advance_round()
    return out


def select_dps(cands: list, stride: int, max_n: int) -> list:
    """「每 `stride` 个候选取 1 个」→ 超过 `max_n` 则**均匀截断**（保留首尾）。"""
    sel = list(cands[::max(1, int(stride))])
    if max_n > 0 and len(sel) > int(max_n):
        idx = np.unique(np.round(np.linspace(0, len(sel) - 1, int(max_n))).astype(int))
        sel = [sel[int(i)] for i in idx]
    return sel


def sample_cells(st, player: int, am: np.ndarray, n_cells: int, n_top: int,
                 rng: np.random.Generator) -> tuple:
    """**抽样规则**（写进 `docs/plan_pos_rng_collect_pilot_20261115.md` §3）：

    1. `legal = legal_cells(st, player, 0)`（`make_position_masks` + 引擎 dry-run）；
    2. 按 posnet 分 `(-score, x, y)` 排序取前 `n_top`；
    3. 余下格均匀**无放回**抽 `n_cells - n_top`；
    4. `n_legal <= n_cells` ⇒ 全取（`is_top` 仍标前 `n_top`）。
    """
    legal = legal_cells(st, player, CLASS_BUILD)
    n_legal = len(legal)
    if n_legal == 0:
        return [], dict(n_legal=0)
    sc = {c: float(am[CLASS_BUILD, int(c[0]), int(c[1])]) for c in legal}
    order = sorted(legal, key=lambda c: (-sc[c], c[0], c[1]))
    want = min(int(n_cells), n_legal)
    top = order[:min(int(n_top), want)]
    tset = set(top)
    rest = [c for c in order if c not in tset]
    n_rand = max(0, want - len(top))
    rand = ([rest[int(i)] for i in rng.permutation(len(rest))[:n_rand]] if n_rand and rest else [])
    cells = [dict(x=int(c[0]), y=int(c[1]), pos=float(sc[c]), is_top=bool(c in tset))
             for c in (top + rand)]
    return cells, dict(n_legal=int(n_legal), n_top=len(top), n_rand=len(rand),
                       all=bool(want == n_legal))


def _pos_forward(models, st, player: int, zeros: np.ndarray) -> np.ndarray:
    import torch
    feat, pos_model = models["feat"], models["pos_model"]
    obs = feat.encode_observation(st, player, zeros)
    with torch.no_grad():
        out = pos_model(torch.from_numpy(obs["board"]).unsqueeze(0).float(),
                        torch.from_numpy(obs["stats"]).unsqueeze(0).float())
    return out["action_map"][0].numpy()


def build_plans(seeds: list, args, models) -> list:
    """两遍：① 扫候选 → 选 dp；② 单次 replay 到每个选中 dp 即抽格（**顺序推进，不重复 replay**）。

    返回的 plan 里有 `board/stats`（父进程用来落 npz）与 `cells`（worker 只需要 `cells_xy`）。
    """
    zeros = np.zeros(96)
    plans: list = []
    for seed in seeds:
        gm = game_meta(seed)
        if gm is None:
            print(f"[scan] ⚠️ 缺 replay: seed={seed}", flush=True)
            continue
        cands = scan_candidates(seed, gm["rounds"], args.from_round, args.to_round,
                               args.min_remain)
        sel = select_dps(cands, args.dp_stride, args.max_dp_per_game)
        force = [d for d in PROBE_DPS if int(d[0]) == int(seed)]
        for (rnd, pl) in [(d[1], d[2]) for d in force]:
            if not any((c["round"], c["player"]) == (rnd, pl) for c in cands):
                print(f"[scan] ⚠️ 强制 dp {(seed, rnd, pl)} 不在候选里（不采）", flush=True)
                continue
            if not any((c["round"], c["player"]) == (rnd, pl) for c in sel):
                sel.append(next(c for c in cands
                                if (c["round"], c["player"]) == (rnd, pl)))
        sel.sort(key=lambda c: (c["round"], c["player"]))
        wanted = {(c["round"], c["player"]) for c in sel}
        print(f"[scan] seed={seed} 回合={gm['rounds']} 候选={len(cands)} "
              f"（回合 {args.from_round}–{args.to_round}、剩余≥{args.min_remain}、建塔合法）"
              f" → 选 {len(sel)} 个 dp", flush=True)
        if not wanted:
            continue

        # ── 第二遍：一次 replay 走到每个选中 dp，就地抽格 ──
        rp = Replayer(seed, verbose=False)
        st = rp.st
        got = 0
        for r in range(0, int(args.to_round) + 1):
            rec = rp.by_round.get(r)
            if rec is None or st.terminal:
                break
            ops0, ops1 = _rec_ops(rec, 0), _rec_ops(rec, 1)
            for pl in (0, 1):
                if (r, pl) not in wanted:
                    continue
                if pl == 1 and ops0:
                    st.apply_operation_list(0, ops0)
                    ops0 = []
                dp_id = f"s{seed}r{r}p{pl}"
                am = _pos_forward(models, st, pl, zeros)
                cells, cmeta = sample_cells(st, pl, am, args.cells, args.top,
                                            np.random.default_rng(_seed_of(dp_id)))
                if not cells:
                    print(f"[dp] ⚠️ {dp_id} 建塔合法格=0（跳过）", flush=True)
                    continue
                obs = models["feat"].encode_observation(st, pl, zeros)
                legal = legal_cells(st, pl, CLASS_BUILD)
                # ── 方向自检（§4.1 坐标坑）：**不依赖位置网质量**的两条硬检查 ──
                # ① `board[1+player]` 是己方高地通道（features.py:168-172）⇒ 合法格在该通道上必须=1，
                #    而**转置**位置应为 0（若两边都=1，说明高地对转置不变，这条检查无鉴别力）；
                # ② 在 clone 上真的落一次 BUILD，塔必须出现在 **(x, y)**（引擎侧闭环）。
                hi = 1 + int(pl)
                B = obs["board"]
                high_xy = float(np.mean([float(B[hi, int(x), int(y)]) >= 0.99 for (x, y) in legal]))
                high_yx = float(np.mean([float(B[hi, int(y), int(x)]) >= 0.99 for (x, y) in legal]))
                landed = 0
                for c in cells:
                    s2 = st.clone()
                    s2.apply_operation_list(pl, [_make_op(OP_BUILD, c["x"], c["y"])])
                    tw = s2.tower_at(int(c["x"]), int(c["y"]))
                    landed += int(tw is not None and int(tw.player) == int(pl))
                # 位置网分数（信息性：现役建塔先验几乎是平的，别拿它当方向判据）
                p_legal = float(np.mean([float(am[CLASS_BUILD, x, y]) for (x, y) in legal]))
                p_trans = float(np.mean([float(am[CLASS_BUILD, y, x]) for (x, y) in legal]))
                gx, gy = np.unravel_index(int(np.argmax(am[CLASS_BUILD])),
                                          am[CLASS_BUILD].shape)
                plans.append(dict(
                    dp_id=dp_id, seed=int(seed), round=int(r), player=int(pl),
                    rounds=int(gm["rounds"]), remain=int(gm["rounds"] - r),
                    n_legal=int(cmeta["n_legal"]), coins=int(st.coins[pl]),
                    n_towers=int(len(st.towers)), n_ants=int(len(st.ants)),
                    hp0=int(st.bases[0].hp), hp1=int(st.bases[1].hp),
                    base_rng=int(st._g.get_rng_state()),
                    board=np.asarray(obs["board"], dtype=np.float16),
                    stats=np.asarray(obs["stats"], dtype=np.float16),
                    cells=[dict(c) for c in cells],
                    highland_xy=high_xy, highland_yx=high_yx,
                    landed_xy=float(landed / max(1, len(cells))),
                    pos_legal_mean=p_legal, pos_trans_mean=p_trans,
                    pos_argmax_xy=[int(gx), int(gy)],
                    pos_argmax_is_legal=bool((int(gx), int(gy)) in set(legal)),
                    pos_argmax_trans_is_legal=bool((int(gy), int(gx)) in set(legal)),
                    hold={"hp": {h: [] for h in HKEYS}, "V": {h: [] for h in VKEYS}},
                    meta_cells=cmeta,
                ))
                got += 1
            if ops0:
                st.apply_operation_list(0, ops0)
            if ops1:
                st.apply_operation_list(1, ops1)
            if st.terminal:
                break
            st.advance_round()
        print(f"[plan] seed={seed} 抽出 {got} 个 dp（累计 {len(plans)}）", flush=True)
    return plans


def light_plans(plans: list) -> list:
    """只把 worker 需要的字段跨进程传（**不含 board/stats**，否则每个 worker 多收几十 MB）。"""
    return [dict(dp_id=p["dp_id"], player=int(p["player"]),
                 cells=[[int(c["x"]), int(c["y"])] for c in p["cells"]]) for p in plans]


# ══════════════════════════════════════════════════════════════════════════
# 2. worker（**唯一**碰 set_rng_state 的地方在 rollout 里）
# ══════════════════════════════════════════════════════════════════════════
_W: dict = {"plans": {}, "st": {}, "models": None, "record_value": False}


def _value_hook(models, player: int, t_acc: dict):
    """`V(s_H) = tanh(value_state)`（默认不启用；`--record-value` 才挂）。"""
    import torch
    feat, vmodel = models["feat"], models["value_model"]
    zeros = np.zeros(96)

    def _v(s) -> float:
        t0 = time.perf_counter()
        obs = feat.encode_observation(s, player, zeros)
        b = torch.from_numpy(obs["board"]).unsqueeze(0).float()
        st_ = torch.from_numpy(obs["stats"]).unsqueeze(0).float()
        with torch.no_grad():
            out = vmodel(b, st_)
        t_acc["ms"] = t_acc.get("ms", 0.0) + (time.perf_counter() - t0) * 1000.0
        t_acc["n"] = t_acc.get("n", 0) + 1
        return float(torch.tanh(out["value"]).reshape(-1)[0].item())
    return _v


def _w_init(plans_light: list, ckpt: str, record_value: bool) -> None:
    """子进程初始化（Windows spawn ⇒ 每个 worker 各做一遍）。

    ① `rng_engine.enable()` **必须早于第一次建局**（父进程的 `sys.path` 不被继承）；
    ② `rng_engine.available()` 断言两次（模块级 + **一局真局面上**）；
    ③ 值网只在 `--record-value` 时加载一次（默认关 ⇒ worker 完全不碰 torch 前向）；
    ④ `torch.set_num_threads(1)`（8 workers 各吃 1 核，别互相抢）。
    """
    bootstrap_rng(verbose=False)
    from my_ai.az_intent import rng_engine
    if not rng_engine.available():
        raise RuntimeError("[worker] ❌ rng_engine 不可用（native_game 不是 rng_build 变体）")
    _W["record_value"] = bool(record_value)
    if record_value:
        import os
        if os.environ.get("AZAI_TORCH_THREADS") is None:
            os.environ["AZAI_TORCH_THREADS"] = "1"
        import torch
        torch.set_num_threads(1)
        _W["models"] = load_models(Path(ckpt))
    _W["plans"] = {p["dp_id"]: p for p in plans_light}
    _W["st"] = {}
    if plans_light:                                  # 在真局面上再断言一次 + 预热
        st0 = _w_state(plans_light[0]["dp_id"])
        if not rng_engine.available(st0):
            raise RuntimeError("[worker] ❌ 局面上拿不到 consume_rng ⇒ 会算成现役 pyd")


def _w_state(dp_id: str):
    """worker 内 dp 状态缓存（每个 dp 只 replay 一次；状态只被 `rollout` clone 走）。"""
    got = _W["st"].get(dp_id)
    if got is None:
        seed, rest = dp_id[1:].split("r")
        rnd, pl = rest.split("p")
        got = Replayer(int(seed), verbose=False).state_at_decision(int(rnd), int(pl))
        _W["st"][dp_id] = got
    return got


def _w_task(task: tuple) -> dict:
    """一个任务 = `(dp_id, cls, cell_idx, k)`；`cell_idx < 0` ⇒ HOLD 基线（cls 恒 0）。"""
    dp_id, cls, ci, k = task
    cls, ci, k = int(cls), int(ci), int(k)
    p = _W["plans"][dp_id]
    st = _w_state(dp_id)
    player = int(p["player"])
    act = None if ci < 0 else (OP_BUILD, int(p["cells"][ci][0]), int(p["cells"][ci][1]))
    hooks, t_acc = None, {}
    if _W["record_value"]:
        hook = _value_hook(_W["models"], player, t_acc)
        hooks = {h: hook for h in VKEYS}
    r = rollout(st, player, act, derive_rng_state(dp_id, k), value_hooks=hooks)
    out = dict(dp_id=dp_id, cls=cls, ci=ci, k=k, applied=r["applied"],
               hp={h: int(r["hp"][h]) for h in HKEYS}, msT=float(r["ms"]["T"]))
    if hooks:
        out["V"] = {h: float(r["V"][h]) for h in VKEYS}
        out["v_ms"] = float(t_acc.get("ms", 0.0))
        out["v_n"] = int(t_acc.get("n", 0))
    return out


def _tasks_for(plan: dict, K: int) -> list:
    """一个 dp 的全部任务：HOLD 基线 + 每格 × K 条流（顺序无关）。"""
    out = [(plan["dp_id"], CLASS_BUILD, -1, k) for k in range(K)]
    for ci in range(len(plan["cells"])):
        out += [(plan["dp_id"], CLASS_BUILD, ci, k) for k in range(K)]
    return out


def _dispatch(tasks: list, pool, workers: int) -> dict:
    """串行（`pool=None`）或并行；按 key 收集（**顺序无关**）。"""
    res: dict = {}

    def _put(r):
        res[(r["dp_id"], r["cls"], r["ci"], r["k"])] = r

    if pool is None:
        for t in tasks:
            _put(_w_task(t))
        return res
    chunk = max(1, len(tasks) // (workers * 8))
    for r in pool.imap_unordered(_w_task, tasks, chunksize=chunk):
        _put(r)
    return res


def _assemble(plan: dict, res: dict, K: int, record_value: bool) -> dict:
    """按 k 顺序填回 plan（⇒ 与派发顺序无关、与串行逐位一致）。"""
    dp_id = plan["dp_id"]
    for k in range(K):
        h = res[(dp_id, CLASS_BUILD, -1, k)]
        for hz in HKEYS:
            plan["hold"]["hp"][hz].append(int(h["hp"][hz]))
        if record_value:
            for hz in VKEYS:
                plan["hold"]["V"][hz].append(float(h["V"][hz]))
    for ci, c in enumerate(plan["cells"]):
        c["hp"] = {h: [] for h in HKEYS}
        c["applied"] = []
        if record_value:
            c["V"] = {h: [] for h in VKEYS}
        for k in range(K):
            r = res[(dp_id, CLASS_BUILD, ci, k)]
            for hz in HKEYS:
                c["hp"][hz].append(int(r["hp"][hz]))
            c["applied"].append(r["applied"])
            if record_value:
                for hz in VKEYS:
                    c["V"][hz].append(float(r["V"][hz]))
    plan["apply_fail"] = int(sum(1 for c in plan["cells"] for a in c["applied"] if a is False))
    return plan


# ══════════════════════════════════════════════════════════════════════════
# 3. 落盘
# ══════════════════════════════════════════════════════════════════════════
def _pad2(rows, dtype=np.int16, fill=-1):
    C = max((len(r) for r in rows), default=1)
    arr = np.full((len(rows), C, 2), fill, dtype=dtype)
    for i, r in enumerate(rows):
        arr[i, :len(r)] = r
    return arr


def plans_to_npz(plans: list, K: int, path: Path, meta: dict) -> dict:
    """写 npz（训练字段 + 分析字段）。`cell` = **(x, y)**；`cell_yx` 仅供对拍。"""
    N = len(plans)
    C = max((len(p["cells"]) for p in plans), default=1)
    board = np.asarray([p["board"] for p in plans], dtype=np.float16)
    stats = np.asarray([p["stats"] for p in plans], dtype=np.float16)
    cell = np.full((N, C, 2), -1, np.int16)
    pos = np.full((N, C), np.nan, np.float32)
    is_top = np.zeros((N, C), bool)
    d = {h: np.zeros((N, C, K), np.int16) for h in HKEYS}
    adv = {h: np.zeros((N, C), np.float32) for h in HKEYS}
    hold = {h: np.zeros((N, K), np.int16) for h in HKEYS}
    cnt = np.zeros(N, np.int16)
    for i, p in enumerate(plans):
        n = len(p["cells"])
        cnt[i] = n
        for j, c in enumerate(p["cells"]):
            cell[i, j] = (int(c["x"]), int(c["y"]))
            pos[i, j] = float(c["pos"])
            is_top[i, j] = bool(c["is_top"])
            for h in HKEYS:
                v = np.asarray(c["hp"][h], np.int32)
                d[h][i, j] = v - np.asarray(p["hold"]["hp"][h], np.int32)
                adv[h][i, j] = float(np.mean(d[h][i, j]))
        for h in HKEYS:
            hold[h][i] = np.asarray(p["hold"]["hp"][h], np.int16)
    # 主标签 per-decision z-score + clip ±3σ（计划 §4 L1；loader 也会做一遍 z，幂等）
    a16 = adv[MAIN_H]
    mu = np.nanmean(a16, axis=1, keepdims=True)
    sd = np.nanstd(a16, axis=1, keepdims=True)
    z = (a16 - mu) / np.where(sd > 1e-12, sd, 1.0)
    adv_z = np.clip(np.nan_to_num(z, nan=0.0), -3.0, 3.0).astype(np.float32)
    out = dict(
        # ── 训练字段（与 train_pos_rollout.py 的 loader 对齐）──
        board=board, stats=stats,
        player=np.asarray([p["player"] for p in plans], np.int8),
        head=np.zeros(N, np.int8), cls=np.full(N, CLASS_BUILD, np.int16),
        cell=cell, adv=adv[MAIN_H].astype(np.float32), cnt=cnt,
        # ── 分析字段 ──
        adv32=adv[EVAL_H].astype(np.float32), advT=adv["T"].astype(np.float32),
        adv_z=adv_z, pos=pos, is_top=is_top,
        cell_yx=cell[..., ::-1].copy(),
        n_legal=np.asarray([p["n_legal"] for p in plans], np.int16),
        coins=np.asarray([[int(p["coins"])] for p in plans], np.int16),
        seed=np.asarray([p["seed"] for p in plans], np.int64),
        round=np.asarray([p["round"] for p in plans], np.int16),
        dp_id=np.asarray([p["dp_id"] for p in plans], dtype="<U28"),
        **{f"d{h}": d[h] for h in HKEYS},
        **{f"hold{h}": hold[h] for h in HKEYS},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    meta["npz"] = dict(path=str(path), mb=round(path.stat().st_size / 1e6, 2),
                       N=int(N), C=int(C), K=int(K),
                       keys=sorted(out.keys()))
    return out


def _summary(plans: list, meta: dict) -> dict:
    s = dict(meta)
    s["n_dp"] = len(plans)
    s["n_rows"] = len(plans)
    s["n_cells_total"] = int(sum(len(p["cells"]) for p in plans))
    s["n_rollouts"] = int(sum((1 + len(p["cells"])) for p in plans) * int(meta["k"]))
    s["apply_fail"] = int(sum(p.get("apply_fail", 0) for p in plans))
    s["cells_per_dp"] = dict(mean=float(np.mean([len(p["cells"]) for p in plans])),
                             min=int(min(len(p["cells"]) for p in plans)),
                             max=int(max(len(p["cells"]) for p in plans)))
    s["n_legal"] = dict(mean=float(np.mean([p["n_legal"] for p in plans])),
                        min=int(min(p["n_legal"] for p in plans)),
                        max=int(max(p["n_legal"] for p in plans)))
    s["coins"] = dict(mean=float(np.mean([p["coins"] for p in plans])),
                      min=int(min(p["coins"] for p in plans)),
                      max=int(max(p["coins"] for p in plans)))
    s["rounds"] = dict(mean=float(np.mean([p["round"] for p in plans])),
                       min=int(min(p["round"] for p in plans)),
                       max=int(max(p["round"] for p in plans)))
    # 方向自检（V2）：**不依赖位置网质量**的两条硬检查
    s["orient"] = dict(
        highland_xy=float(np.mean([p["highland_xy"] for p in plans])),
        highland_yx=float(np.mean([p["highland_yx"] for p in plans])),
        landed_xy=float(np.mean([p["landed_xy"] for p in plans])),
        pos_legal_mean=float(np.mean([p["pos_legal_mean"] for p in plans])),
        pos_trans_mean=float(np.mean([p["pos_trans_mean"] for p in plans])),
        argmax_is_legal=float(np.mean([p["pos_argmax_is_legal"] for p in plans])),
        argmax_trans_is_legal=float(np.mean([p["pos_argmax_trans_is_legal"] for p in plans])),
    )
    s["dp_meta"] = [dict(dp_id=p["dp_id"], seed=p["seed"], round=p["round"],
                         player=p["player"], n_legal=p["n_legal"], coins=p["coins"],
                         remain=p["remain"], n_cells=len(p["cells"]),
                         n_top=sum(1 for c in p["cells"] if c["is_top"]),
                         apply_fail=p.get("apply_fail", 0),
                         secs=round(float(p.get("secs", 0.0)), 2),
                         ms_median=round(float(np.median(p.get("ms") or [0.0])), 3))
                    for p in plans]
    return s


# ══════════════════════════════════════════════════════════════════════════
# 4. 主流程（run / verify）
# ══════════════════════════════════════════════════════════════════════════
def choose_seeds(args) -> list:
    """pilot 的局：`probe_*` 用过的 4 局（**强制包含**，用于逐位对拍）+ 其余均匀铺开。"""
    all_seeds = sorted(int(p.name.split("seed")[1].split(".")[0])
                       for p in DATA_DIR.glob("*.replay.json"))
    if args.seeds:
        return [int(s) for s in str(args.seeds).split(",") if s.strip()]
    probe_seeds = [d[0] for d in PROBE_DPS]
    rest = [s for s in all_seeds if s not in probe_seeds]
    n_extra = max(0, int(args.games) - len(probe_seeds))
    if n_extra and rest:
        idx = np.unique(np.round(np.linspace(0, len(rest) - 1, n_extra)).astype(int))
        extra = [rest[int(i)] for i in idx]
    else:
        extra = []
    return sorted(set(probe_seeds + extra))


def run_pipeline(plans: list, args, K: int, record_value: bool) -> tuple:
    """分发 → 装配。`--workers 1` 走**同一条代码路径**（`pool=None`）。"""
    workers = max(1, int(args.workers))
    pool = None
    lp = light_plans(plans)
    if workers > 1:
        pool = mp.get_context("spawn").Pool(workers, initializer=_w_init,
                                            initargs=(lp, str(args.ckpt), bool(record_value)))
        print(f"[par] spawn Pool × {workers}（每个 worker 自己 enable rng_engine / 断言 / "
              f"（可选）载值网 / 每个 dp 自己 replay 一次）", flush=True)
    else:
        _w_init(lp, str(args.ckpt), bool(record_value))
        print("[par] 串行 workers=1（**同一条代码路径**，用于对拍）", flush=True)
    t0 = time.time()
    try:
        for i, plan in enumerate(plans):
            td = time.time()
            tasks = _tasks_for(plan, K)
            res = _dispatch(tasks, pool, workers)
            _assemble(plan, res, K, bool(record_value))
            plan["ms"] = [float(r["msT"]) for r in res.values()]
            plan["secs"] = time.time() - td
            print(f"  [dp {i + 1}/{len(plans)}] {plan['dp_id']} 格={len(plan['cells'])} "
                  f"任务={len(tasks)} 未生效={plan['apply_fail']} "
                  f"rollout 中位={np.median(plan['ms']):.2f} ms  {plan['secs']:.1f}s "
                  f"累计 {time.time() - t0:.1f}s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return plans, time.time() - t0


def run_all(args) -> dict:
    t_all = time.time()
    K = int(args.k)
    record_value = bool(args.record_value)
    rng_info = bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    print(f"[model] ckpt={args.ckpt}  record_value={record_value}", flush=True)

    seeds = choose_seeds(args)
    print(f"[cfg] 局数={len(seeds)} 种子={seeds}\n"
          f"      K={K}  格/决策={args.cells}（top={args.top}+随机）  主标签 H={MAIN_H}、"
          f"评估 H={EVAL_H}  workers={args.workers}  记录V={record_value}", flush=True)
    mp_ = MemSampler(Path(str(args.out) + ".mem.csv"))
    mp_.start()
    t_plan = time.time()
    plans = build_plans(seeds, args, models)
    t_plan = time.time() - t_plan
    if not plans:
        raise SystemExit("[run] ❌ 没抽到任何 dp")
    meta = dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), mode="pos_rng_collect",
                ckpt=str(args.ckpt), k=K, cells=int(args.cells), top=int(args.top),
                main_h=MAIN_H, eval_h=EVAL_H, record_value=record_value,
                workers=int(args.workers), seeds=seeds,
                cfg=dict(from_round=int(args.from_round), to_round=int(args.to_round),
                         min_remain=int(args.min_remain), dp_stride=int(args.dp_stride),
                         max_dp_per_game=int(args.max_dp_per_game),
                         probe_dps=[list(d) for d in PROBE_DPS]),
                engine={k: v for k, v in rng_info.items() if k != "replay"},
                plan_secs=round(t_plan, 1), cpu_count=__import__("os").cpu_count())
    plans, t_disp = run_pipeline(plans, args, K, record_value)
    t_stop = time.time()
    mem = mp_.stop()
    meta.update(dispatch_secs=round(t_disp, 1), secs=round(time.time() - t_all, 1),
                mem=mem)
    meta["rollout_ms"] = dict(
        median=round(float(np.median([m for p in plans for m in p["ms"]])), 3),
        mean=round(float(np.mean([m for p in plans for m in p["ms"]])), 3),
        n=int(sum(len(p["ms"]) for p in plans)))
    meta["per_dp_secs"] = dict(
        mean=round(float(np.mean([p["secs"] for p in plans])), 2),
        median=round(float(np.median([p["secs"] for p in plans])), 2),
        last10_mean=round(float(np.mean([p["secs"] for p in plans[-10:]])), 2))
    out = Path(args.out)
    plans_to_npz(plans, K, Path(str(out) + ".npz"), meta)
    summ = _summary(plans, meta)
    Path(str(out) + ".summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(f"\n[out] npz={meta['npz']['path']} ({meta['npz']['mb']} MB)  行={summ['n_rows']} "
          f"dp={summ['n_dp']}  rollout={summ['n_rollouts']}  未生效={summ['apply_fail']}\n"
          f"      rollout 中位={meta['rollout_ms']['median']} ms  "
          f"plan={meta['plan_secs']}s  dispatch={meta['dispatch_secs']}s  "
          f"总={meta['secs']}s  峰值RSS={mem['peak_rss_mb']} MB / {mem['peak_nproc']} 进程\n"
          f"      方向自检: 合法格在高地通道=1 的比率={summ['orient']['highland_xy']:.2%} "
          f"(转置位置 {summ['orient']['highland_yx']:.2%})；落 BUILD 命中 (x,y) 比率="
          f"{summ['orient']['landed_xy']:.2%}", flush=True)
    return summ


# ══════════════════════════════════════════════════════════════════════════
# 5. 串并行逐位对拍（`--mode verify`）
# ══════════════════════════════════════════════════════════════════════════
def run_verify(args) -> int:
    """同 1 dp × N 格 × K 流（含 HOLD），串行 vs 并行逐个 `(dp,cls,cell,k,视界)` 比较。"""
    K = int(args.verify_k)
    seed, rnd, pl = (int(x) for x in str(args.verify_dp).split(","))
    bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    args.cells = int(args.verify_cells)
    args.top = max(1, int(args.verify_cells) // 2)
    dp_id = f"s{seed}r{rnd}p{pl}"
    print(f"[verify] dp={dp_id}  格={args.cells}（top={args.top}）  K={K}  "
          f"workers={args.workers}", flush=True)
    plans = build_plans([seed], _Namespace(from_round=rnd, to_round=rnd, min_remain=0,
                                          dp_stride=1, max_dp_per_game=1, cells=args.cells,
                                          top=args.top), models)
    plans = [p for p in plans if p["dp_id"] == dp_id] or plans
    if not plans:
        print("[verify] ❌ 没抽到 dp", flush=True)
        return 2
    tasks = _tasks_for(plans[0], K)

    lp = light_plans(plans)
    _w_init(lp, str(args.ckpt), bool(args.record_value))
    t0 = time.time()
    res_s = _dispatch(tasks, None, 1)
    t_ser = time.time() - t0
    pool = mp.get_context("spawn").Pool(max(1, int(args.workers)), initializer=_w_init,
                                        initargs=(lp, str(args.ckpt), bool(args.record_value)))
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
        for hz in HKEYS:
            n_cmp += 1
            if int(a["hp"][hz]) == int(b["hp"][hz]):
                n_eq += 1
            elif len(diffs) < 8:
                diffs.append(dict(key=list(key), hz=hz, serial=a["hp"][hz], parallel=b["hp"][hz]))
        n_cmp += 1
        n_eq += int(a["applied"] == b["applied"])
        if a["applied"] != b["applied"] and len(diffs) < 8:
            diffs.append(dict(key=list(key), applied=[a["applied"], b["applied"]]))
    ok = bool(n_cmp and n_cmp == n_eq)
    print(f"\n[verify] 任务={len(tasks)}  (dp,cls,cell,k)={len(res_s)}\n"
          f"         串行 {t_ser:.2f}s / 并行({args.workers}) {t_par:.2f}s = "
          f"{t_ser / max(t_par, 1e-9):.2f}×\n"
          f"         逐位比较：HP 值 {n_cmp} 项 ⇒ {n_eq}/{n_cmp} 相同  "
          f"{'✅ 完全一致' if ok else '❌ 有差异'}", flush=True)
    if diffs:
        print(f"         前几处差异: {json.dumps(diffs, ensure_ascii=False)}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".verify.json").write_text(json.dumps(dict(
        dp_id=plans[0]["dp_id"], k=K, cells=len(plans[0]["cells"]), n_tasks=len(tasks),
        serial_secs=round(t_ser, 3), parallel_secs=round(t_par, 3),
        speedup=round(t_ser / max(t_par, 1e-9), 3), workers=int(args.workers),
        n_cmp=int(n_cmp), n_eq=int(n_eq), ok=ok, diffs=diffs,
    ), indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if ok else 1


class _Namespace(dict):
    """给 `build_plans` 传只读配置的小工具（支持 `args.x` 访问）。"""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.__dict__.update(kw)

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


# ══════════════════════════════════════════════════════════════════════════
# 6. 质量读数（`--mode analyze`）—— pilot 的核心产出
# ══════════════════════════════════════════════════════════════════════════
def _load_npz(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _split_metrics(d: np.ndarray, d_eval: np.ndarray, cnt: int, is_top: np.ndarray,
                   pos: np.ndarray, n_rand: int = 50, seed: int = 0) -> dict:
    """一个 dp 的 split-half 读数（d = 选格用的 ΔHP@H；d_eval = 评估用的 ΔHP@H'）。

    约定：A 半 = 前 K/2 条流（固定）/ 随机 16/16（重复 `n_rand` 次）；B 半 = 另一半。
    """
    C, K = d.shape
    h = K // 2
    A = d[:, :h]
    B = d[:, h:]
    Be = d_eval[:, h:]
    a, b = A.mean(axis=1), B.mean(axis=1)
    be = Be.mean(axis=1)
    rho = spearman(a, b)
    i = int(np.argmax(a))
    gain_out = float(be[i] - be.mean())                       # vs 全部抽样格
    rand_idx = np.where(~is_top)[0]
    gain_out_rand = float(be[i] - be[rand_idx].mean()) if len(rand_idx) else float("nan")
    gain_in = float(a[i] - a.mean())
    j = int(np.argmax(pos))
    gain_pos = float(be[j] - be.mean())
    pos_gain_rand = float(be[j] - be[rand_idx].mean()) if len(rand_idx) else float("nan")

    rng = np.random.default_rng(seed)
    rhos, gs, gsr, gps = [], [], [], []
    for _ in range(int(n_rand)):
        p = rng.permutation(K)
        ia, ib = p[:h], p[h:]
        aa = d[:, ia].mean(axis=1)
        bb = d[:, ib].mean(axis=1)
        be2 = d_eval[:, ib].mean(axis=1)
        rhos.append(spearman(aa, bb))
        k = int(np.argmax(aa))
        gs.append(float(be2[k] - be2.mean()))
        gsr.append(float(be2[k] - be2[rand_idx].mean()) if len(rand_idx) else float("nan"))
        gps.append(float(be2[j] - be2.mean()))
    return dict(rho_fixed=rho, rho_mean=_mean(rhos), rho_p10=_q(rhos, 10), rho_p90=_q(rhos, 90),
                gain_fixed=gain_out, gain_rand_fixed=gain_out_rand, gain_in=gain_in,
                gain_mean=_mean(gs), gain_se=float(np.std(gs, ddof=1) / math.sqrt(len(gs)))
                if len(gs) > 1 else float("nan"),
                gain_rand_mean=_mean(gsr), gain_pos_mean=_mean(gps),
                gain_pos_fixed=gain_pos, gain_pos_rand_fixed=pos_gain_rand,
                n_cells=int(C), n_top=int(is_top.sum()), n_rand=int(C - is_top.sum()))


def analyze(args) -> int:
    out = Path(args.out)
    npz_path = Path(args.npz) if args.npz else Path(str(out) + ".npz")
    Z = _load_npz(npz_path)
    d16, d32, dT = Z["d16"], Z["d32"], Z["dT"]
    N, C, K = d16.shape
    cnt = Z["cnt"].astype(int)
    is_top = Z["is_top"]
    pos = Z["pos"]
    dp_ids = [str(s) for s in Z["dp_id"]]
    L: list = []
    W = L.append

    def hr(t, ch="="):
        W(""); W(ch * 120); W(f"=== {t} ==="); W(ch * 120)

    W("#" * 120)
    W("# 位置标签采集器 pilot（建塔 类0，RNG 重掷 × K + HOLD CRN）—— 四个质量读数")
    W("# 自动生成，勿手改；结论见 docs/pos_label_collect_pilot_20261115.md")
    W("#" * 120)
    W(f"# npz={npz_path}  行(dp)={N}  格/行={C}  K={K}  主标签=HP@{MAIN_H}  评估=HP@{EVAL_H}")

    # ── 0. 规模与元信息 ──
    hr("0 规模 / 成本 / 方向自检")
    seeds = sorted(set(int(s) for s in Z["seed"]))
    W(f"  局数={len(seeds)}  决策点={N}  格×流={N * C * K}  rollout={N * (C + 1) * K}  "
      f"种子={seeds}")
    W(f"  每 dp 格数: {np.bincount(cnt)[cnt.min():].tolist() if cnt.min() < cnt.max() else C}；"
      f"合法格数 mean={Z['n_legal'].mean():.1f} (min {Z['n_legal'].min()}, max {Z['n_legal'].max()})")
    W(f"  posnet-top 格占 {(is_top.sum(axis=1).mean() / C) * 100:.0f}%（设计 4/{C}）")
    s_path = Path(str(out) + ".summary.json")
    if s_path.exists():
        s = json.loads(s_path.read_text(encoding="utf-8"))
        W(f"  墙钟: 总 {s.get('secs')}s（plan {s.get('plan_secs')}s + dispatch "
          f"{s.get('dispatch_secs')}s，{s.get('workers')} workers）  "
          f"rollout 中位 {s.get('rollout_ms', {}).get('median')} ms  "
          f"每 dp {s.get('per_dp_secs', {}).get('mean')} s  "
          f"峰值 RSS {s.get('mem', {}).get('peak_rss_mb')} MB / "
          f"{s.get('mem', {}).get('peak_nproc')} 进程  未生效 {s.get('apply_fail')}")
        o = s.get("orient") or {}
        W(f"  方向自检（§4.1 坐标坑）：合法格在 `board[己方高地]` 通道上=1 的比例 "
          f"{o.get('highland_xy', 0) * 100:.1f}%（**转置**位置 {o.get('highland_yx', 0) * 100:.1f}%）；"
          f"clone 上落 BUILD 后塔真的在 (x,y) 的比例 {o.get('landed_xy', 0) * 100:.1f}%")
        ok_orient = (o.get("highland_xy", 0) >= 0.999 and o.get("landed_xy", 0) >= 0.999)
        W(f"    ⇒ {'✅ `cell` 存 (x,y) 与 `board/action_map` 的 `[x][y]` 轴序一致' if ok_orient else '⚠️ 方向可疑，先查轴序'}")
        W(f"    （信息性）现役 posnet 在合法格上的均分 {o.get('pos_legal_mean'):+.3f} vs 转置 "
          f"{o.get('pos_trans_mean'):+.3f}；全盘 argmax 落在合法格 {o.get('argmax_is_legal', 0) * 100:.1f}%"
          f" —— 建塔先验几乎是平的，**别拿它当方向判据**")

    # ── 1. split-half ρ ──
    hr(f"1【读数1】每决策 split-half ρ：A 半（k<{K // 2}）格均值排序 vs B 半排序，Spearman")
    W("  格均值 = mean_k ΔHP@16（主标签视界）；ρ 越接近 1 ⇒ 12 格的标签排序越可复现")
    W(f"{'dp_id':<24}{'n格':>4}{'ρ(固定)':>9}{'ρ(均值)':>9}{'p10':>7}{'p90':>7}"
      f"{'σ_w':>6}{'σ_b':>6}{'σb_corr':>9}{'SE/格':>7}")
    rows: list = []
    for i in range(N):
        c = int(cnt[i])
        m = _split_metrics(d16[i, :c], d32[i, :c], c, is_top[i, :c], pos[i, :c])
        D = d16[i, :c].astype(np.float64)
        mean_k = D.mean(axis=1)
        within = D.std(axis=1, ddof=1)
        s_w = float(within.mean())
        s_b = float(mean_k.std(ddof=1)) if c > 1 else float("nan")
        s_bc = math.sqrt(max(0.0, s_b * s_b - s_w * s_w / K)) if c > 1 else float("nan")
        m.update(dp_id=dp_ids[i], s_w=s_w, s_b=s_b, s_b_corr=s_bc,
                 se=float(s_w / math.sqrt(K)), spread=float(mean_k.max() - mean_k.min()),
                 mean_cell=float(mean_k.mean()),
                 hstd=float(np.std(Z["hold16"][i].astype(np.float64), ddof=1)),
                 hstdT=float(np.std(Z["holdT"][i].astype(np.float64), ddof=1)),
                 flat=bool(float(mean_k.max() - mean_k.min()) <= 0.0),
                 pos_rho=spearman(pos[i, :c], mean_k))
        rows.append(m)
        W(f"{dp_ids[i]:<24}{c:>4}{m['rho_fixed']:>+9.3f}{m['rho_mean']:>+9.3f}"
          f"{m['rho_p10']:>+7.3f}{m['rho_p90']:>+7.3f}"
          f"{s_w:>6.2f}{s_b:>6.2f}{s_bc:>9.2f}{m['se']:>7.2f}")
    rhos_f = [r["rho_fixed"] for r in rows if r["rho_fixed"] == r["rho_fixed"]]
    rhos_m = [r["rho_mean"] for r in rows if r["rho_mean"] == r["rho_mean"]]
    W("")
    W(f"  {'汇总 (N dp)':<24}{N:>4}{_med(rhos_f):>+9.3f}{_med(rhos_m):>+9.3f}"
      f"{_med([r['rho_mean'] for r in rows]):>+7.3f}"
      f"{_mean([r['rho_mean'] for r in rows]):>+7.3f}")
    W(f"  固定划分：ρ 中位 {_med(rhos_f):+.3f} / 均值 {_mean(rhos_f):+.3f} / "
      f"ρ>0 占 {np.mean([x > 0 for x in rhos_f]) * 100:.0f}% / "
      f"ρ≥0.4 占 {np.mean([x >= 0.4 for x in rhos_f]) * 100:.0f}% / "
      f"ρ≥0.7 占 {np.mean([x >= 0.7 for x in rhos_f]) * 100:.0f}%")
    W(f"  50 次随机划分：ρ 均值的中位 {_med([r['rho_mean'] for r in rows]):+.3f} / "
      f"均值 {_mean([r['rho_mean'] for r in rows]):+.3f} / "
      f"p10 {_q([r['rho_mean'] for r in rows], 10):+.3f} / "
      f"p90 {_q([r['rho_mean'] for r in rows], 90):+.3f}")
    W(f"  ⇒ **判据 ρ≥0.4**：{'✅ 通过' if _med(rhos_m) >= 0.4 else '❌ 不通过'} "
      f"（用 50 次随机划分的中位，比固定划分稳；固定划分也给出便于与 probe 对拍）")

    # ── 2. 外样本 top-1 增益 ──
    hr(f"2【读数2】外样本 top-1 增益：A 半按 ΔHP@{MAIN_H} 选 argmax 格，B 半 HP@{EVAL_H} 评估")
    W("  gain = mean_B Δ(选中格) − mean_B Δ(参照)；参照两种：**8 个随机格**（≈全格无偏均值，主口径）")
    W("  与 全部 12 格（抽样设计均值，次口径）。随机选格的期望增益 = 0 ⇒ 正数才是真收益。")
    W(f"{'dp_id':<24}{'gain(固定)':>11}{'vs8随机':>9}{'随机划分均值':>13}{'SE':>6}"
      f"{'posnet选':>9}{'posnet vs8':>11}{'in-sample':>10}")
    for r in rows:
        W(f"{r['dp_id']:<24}{r['gain_fixed']:>+11.2f}{r['gain_rand_fixed']:>+9.2f}"
          f"{r['gain_mean']:>+13.2f}{r['gain_se']:>6.2f}"
          f"{r['gain_pos_fixed']:>+9.2f}{r['gain_pos_rand_fixed']:>+11.2f}"
          f"{r['gain_in']:>+10.2f}")
    gs = [r["gain_rand_mean"] for r in rows]
    g_all = [r["gain_mean"] for r in rows]
    g_pos = [r["gain_pos_rand_fixed"] for r in rows]
    W("")
    W(f"  {'汇总 (N dp 均值)':<24}{_mean([r['gain_fixed'] for r in rows]):>+11.2f}"
      f"{_mean(gs):>+9.2f}{_mean(g_all):>+13.2f}{_mean([r['gain_se'] for r in rows]):>6.2f}"
      f"{_mean(g_pos):>+9.2f}{_med(g_pos):>+11.2f}{_mean([r['gain_in'] for r in rows]):>+10.2f}")
    W(f"  分布：vs8随机 中位 {_med(gs):+.2f} / 均值 {_mean(gs):+.2f} / "
      f"p10 {_q(gs, 10):+.2f} / p90 {_q(gs, 90):+.2f} / "
      f">0 的 dp 占 {np.mean([x > 0 for x in gs]) * 100:.0f}%")
    W(f"  ⇒ **判据 增益≥0.5 HP**（vs 8 随机格）："
      f"{'✅ 通过' if _mean(gs) >= 0.5 else '❌ 不通过'}（In-sample 增益 {_mean([r['gain_in'] for r in rows]):+.2f} "
      f"是 winner's curse，别拿它当收益）")
    W(f"  附：posnet 自己挑的格（不用任何流）在同口径上的增益 {_mean(g_pos):+.2f} HP "
      f"⇒ 现役位置网{'还有 headroom' if _mean(gs) > _mean(g_pos) else '已经吃满（HP 口径打平）'}")

    # ── 3. σ 分解 ──
    hr(f"3【读数3】标签噪声：σ_within / σ_between / σ_between_corr（H={MAIN_H}，K={K}）")
    W("  σ_within = mean_cell std_k(Δ)；σ_between = std_cell(mean_k Δ)；")
    W("  σ_between_corr = sqrt(max(0, σ_b² − σ_w²/K))（扣掉残余流噪声 ⇒ **真信号**）；SE/格 = σ_w/√K")
    W(f"{'量':<28}{'mean':>9}{'median':>9}{'p10':>8}{'p90':>8}")
    for name, key in (("σ_within", "s_w"), ("σ_between", "s_b"), ("σ_between_corr", "s_b_corr"),
                      ("SE/格 (=σ_w/√K)", "se"), ("spread (12 格 in-sample)", "spread"),
                      ("mean_cell E[Δ]（建 vs 不建）", "mean_cell")):
        v = [r[key] for r in rows]
        W(f"{name:<28}{_mean(v):>9.3f}{_med(v):>9.3f}{_q(v, 10):>8.3f}{_q(v, 90):>8.3f}")
    sw, sb, sbc = _mean([r["s_w"] for r in rows]), _mean([r["s_b"] for r in rows]), \
        _mean([r["s_b_corr"] for r in rows])
    W("")
    W(f"  within/between_corr = {_fi(sw / sbc if sbc > 0 else float('inf'))}  "
      f"SNR = {_fi(sbc / (sw / math.sqrt(K)) if sw > 0 else float('inf'))}  "
      f"（SNR>1 ⇒ 每格均值的噪声小于格间真差异）")
    W(f"  ⚠️ spread 是 **12 格抽样**的 in-sample 极差，**向上有偏**（全格 33 格的 spread 会更大，"
      f"见 rng_reseed_allcells Ⓐ/Ⓗ）；要拿它估真信号得用全格口径。")
    W(f"  ⚠️ SE 必须按流算（CRN 配对）：本表已经这么算；按格算会把 SE 低估 3~4.6×（旧坑）。")

    # ── 4. 与 probe 的重叠对拍 ──
    hr("4【读数4】与已有探针的重叠对拍（同一 dp / 同一条流 ⇒ 必须**逐位相同**）")
    if not PREV_VS_HP.exists():
        W(f"  ⚠️ 找不到 {PREV_VS_HP}，跳过")
    else:
        prev = json.loads(PREV_VS_HP.read_text(encoding="utf-8"))
        pmap = {d["dp_id"]: d for d in prev["dps"]}
        W(f"{'dp_id':<24}{'重叠格':>7}{'重叠(格×流)':>12}{'HP@16 逐位':>12}"
          f"{'HP@32 逐位':>12}{'终局 逐位':>11}{'HOLD 逐位':>10}")
        tot = {h: [0, 0] for h in ("16", "32", "T", "HOLD")}
        n_ov = 0
        for i in range(N):
            dp = dp_ids[i]
            p = pmap.get(dp)
            if not p:
                continue
            n_ov += 1
            pcell = {}
            for cc in p["cells"].get(str(CLASS_BUILD)) or []:
                pcell[(int(cc["x"]), int(cc["y"]))] = cc
            n_cell = n_eq16 = n_eq32 = n_eqT = 0
            n16 = n32 = nT = 0
            for j in range(int(cnt[i])):
                kk = (int(Z["cell"][i, j, 0]), int(Z["cell"][i, j, 1]))
                cc = pcell.get(kk)
                if cc is None:
                    continue
                n_cell += 1
                for hz, store in (("16", "d16"), ("32", "d32"), ("T", "dT")):
                    ours = Z[store][i, j].astype(np.int64) + Z[f"hold{hz}"][i].astype(np.int64)
                    theirs = np.asarray(cc["hp"][hz], np.int64)
                    m = min(len(ours), len(theirs))
                    if hz == "16":
                        n16 += m
                        n_eq16 += int(np.sum(ours[:m] == theirs[:m]))
                    elif hz == "32":
                        n32 += m
                        n_eq32 += int(np.sum(ours[:m] == theirs[:m]))
                    else:
                        nT += m
                        n_eqT += int(np.sum(ours[:m] == theirs[:m]))
            hn = he = 0
            for hz in HKEYS:
                ours = Z["hold" + hz][i].astype(np.int64)
                theirs = np.asarray((p.get("hold") or {}).get("hp", {}).get(hz) or [], np.int64)
                m = min(len(ours), len(theirs))
                hn += m
                he += int(np.sum(ours[:m] == theirs[:m]))
            W(f"{dp:<24}{n_cell:>7}{n16:>12}{n_eq16:>7}/{n16:<4}{n_eq32:>7}/{n32:<4}"
              f"{n_eqT:>6}/{nT:<5}{he:>5}/{hn:<4}")
            for key, a, b in (("16", n_eq16, n16), ("32", n_eq32, n32), ("T", n_eqT, nT),
                              ("HOLD", he, hn)):
                tot[key][0] += a
                tot[key][1] += b
        if n_ov:
            W("")
            W(f"  重叠 dp = {n_ov}（probe_value_vs_hp 的 4 个 dp）")
            for key, (a, b) in tot.items():
                W(f"    {key:>5}: {a}/{b} 逐位相同 "
                  f"{'✅' if b and a == b else ('（无重叠）' if not b else '❌ 有差异，先查口径')}")
        else:
            W("  本批 dp 与 probe 的 4 个 dp **没有重叠**（可以用 `--dp-extra` 强制包含）")
        W("  注：本采集器只抽 12/33 格 ⇒ 重叠只在**被抽到的格**上比较；HOLD 是全 K 比较。")

    # ── 5. 诊断：K 够不够 / 格数够不够 / 信号在哪些 dp / 有没有廉价筛选 ──
    hr("5【诊断】K 曲线 / 候选格数曲线 / dp 分层 / 廉价筛选（**同一份 npz 的事后分析**，不额外跑 rollout）")
    rng5 = np.random.default_rng(0x5EED)

    # 5a) ρ 随 K 的变化
    W("  a) split-half ρ 随 K 的变化（每个 K：20 次随机流子集 × 对半划分；逐 dp 平均后再取中位）")
    W(f"{'K':>5}{'ρ 中位':>9}{'ρ 均值':>9}{'n dp':>6}{'ρ/ρ(K=max)':>12}")
    kcurve = []
    for Ks in [k for k in (4, 8, 16, 32) if k <= K]:
        h = Ks // 2
        per = []
        for i in range(N):
            D = d16[i, :int(cnt[i])].astype(np.float64)
            vals = [spearman(D[:, p[:h]].mean(axis=1), D[:, p[h:]].mean(axis=1))
                    for p in (rng5.permutation(K)[:Ks] for _ in range(20))]
            per.append(_mean(vals))
        per = [x for x in per if x == x]
        kcurve.append((Ks, _med(per), _mean(per), len(per)))
    kmax = kcurve[-1][1] if kcurve else float("nan")
    for Ks, md, mn, n in kcurve:
        W(f"{Ks:>5}{md:>+9.3f}{mn:>+9.3f}{n:>6}{_fi(md / kmax if kmax else float('nan')):>12}")
    W("     读法：ρ 到 K=32 还在**明显**上升 ⇒ K 不够；已平台 ⇒ 加 K 没用，问题在『格集合 / dp 选择』。")

    # 5b) 外样本 top-1 增益随候选格数 n
    W("")
    W("  b) 外样本 top-1 增益 随**候选格数 n** 的变化（从这 C 格里随机取 n 个当候选；"
      "30 子集 × 6 次流划分）")
    W(f"{'n':>5}{'gain(H16选/H32评)':>20}{'同视界 gain(16选16评)':>23}{'in-sample':>11}")
    for n in [x for x in (3, 4, 6, 8, 10, 12) if x <= C]:
        g32s, g16s, gins = [], [], []
        for i in range(N):
            c = int(cnt[i])
            if c < n:
                continue
            D = d16[i, :c].astype(np.float64)
            E = d32[i, :c].astype(np.float64)
            reps = []
            for _ in range(30):
                idx = rng5.choice(c, size=n, replace=False)
                Di, Ei = D[idx], E[idx]
                for _ in range(6):
                    p = rng5.permutation(K)
                    h = K // 2
                    a = Di[:, p[:h]].mean(axis=1)
                    b = Di[:, p[h:]].mean(axis=1)
                    be = Ei[:, p[h:]].mean(axis=1)
                    j = int(np.argmax(a))
                    reps.append((float(be[j] - be.mean()), float(b[j] - b.mean()),
                                 float(a[j] - a.mean())))
            if reps:
                arr = np.asarray(reps)
                g32s.append(float(arr[:, 0].mean()))
                g16s.append(float(arr[:, 1].mean()))
                gins.append(float(arr[:, 2].mean()))
        if g32s:
            W(f"{n:>5}{_mean(g32s):>+20.3f}{_mean(g16s):>+23.3f}{_mean(gins):>+11.3f}")
    W("     读法：增益随 n **上升** ⇒ 『格集合太小』是主因（建塔只有 32~33 个合法格 ⇒ **直接全格**最省事）；")
    W("           不随 n 上升 ⇒ 是标签噪声/信号本身的问题，加格没用。")

    # 5c) dp 分层（按 σ_between 四分位，另按 σ_within）
    W("")
    W("  c) dp 分层：信号是不是只集中在少数 dp 上？（按 σ_between 四分位分组）")
    W(f"{'σ_b 分位组':<14}{'n dp':>6}{'σ_w':>7}{'σ_b':>7}{'ρ 中位':>9}{'ρ>0.4 占比':>11}"
      f"{'gain 均值':>10}{'gain 中位':>10}{'flat 占比':>9}")
    sbs = np.asarray([r["s_b"] for r in rows], np.float64)
    edges = np.percentile(sbs, [0, 25, 50, 75, 100])
    for q in range(4):
        lo, hi = edges[q], edges[q + 1]
        sel = [r for r in rows if (lo <= r["s_b"] <= hi) if q == 0 or r["s_b"] > lo]
        sel = [r for r in sel if r["s_b"] <= hi]
        if not sel:
            continue
        W(f"Q{q + 1} [{lo:.2f},{hi:.2f}]".ljust(14)
          + f"{len(sel):>6}{_mean([r['s_w'] for r in sel]):>7.2f}"
          f"{_mean([r['s_b'] for r in sel]):>7.2f}"
          f"{_med([r['rho_mean'] for r in sel]):>+9.3f}"
          f"{np.mean([r['rho_mean'] >= 0.4 for r in sel]) * 100:>10.0f}%"
          f"{_mean([r['gain_rand_mean'] for r in sel]):>+10.2f}"
          f"{_med([r['gain_rand_mean'] for r in sel]):>+10.2f}"
          f"{np.mean([r['flat'] for r in sel]) * 100:>8.0f}%")
    W(f"     全批 flat（12 格 E[Δ] 全相等）占比 **{np.mean([r['flat'] for r in rows]) * 100:.0f}%**；"
      f"σ_b<0.10 的 dp 占 {np.mean([r['s_b'] < 0.10 for r in rows]) * 100:.0f}%")
    W("     ⇒ 若 ρ/gain 随 σ_b 单调上升 ⇒ **标签本身没问题，是很多 dp 根本没有位置信号**"
      "（把无信号 dp 混进中位数会低估质量）。")

    # 5d) 廉价筛选：HOLD 的跨流 std 能否预测 ρ / σ_b
    W("")
    W("  d) **廉价筛选**：`std_k(HOLD@16)`（只跑 K 条 HOLD 流，成本 1/(C+1)）能否预测 ρ 与 σ_b？")
    for tag, key in (("std_k(HOLD@16)", "hstd"), ("std_k(HOLD@终局)", "hstdT")):
        xs = [r[key] for r in rows]
        W(f"    {tag:<20} Spearman(ρ_50次)={spearman(xs, [r['rho_mean'] for r in rows]):+.3f}"
          f"  Spearman(σ_b)={spearman(xs, [r['s_b'] for r in rows]):+.3f}"
          f"  Spearman(gain)={spearman(xs, [r['gain_rand_mean'] for r in rows]):+.3f}")
    sel = [r for r in rows if r["hstd"] >= _med([r["hstd"] for r in rows])]
    rest = [r for r in rows if r["hstd"] < _med([r["hstd"] for r in rows])]
    W(f"    按 median 切成两半：高 `hstd` 半 ρ 中位 {_med([r['rho_mean'] for r in sel]):+.3f} / "
      f"gain {_mean([r['gain_rand_mean'] for r in sel]):+.2f} HP（n={len(sel)}） vs "
      f"低半 ρ {_med([r['rho_mean'] for r in rest]):+.3f} / gain "
      f"{_mean([r['gain_rand_mean'] for r in rest]):+.2f} HP（n={len(rest)}）")
    W("     ⇒ 若高半显著更好 ⇒ 下一轮可以用『先跑 K 条 HOLD 估 RNG 敏感度，再决定是否采格』做**两段筛选**，")
    W("        把预算集中在有信号的 dp 上（HOLD-only 的成本是整格的 1/(C+1)）。")

    # ── 6. 自动判据小结 ──
    hr("6 判据小结（预注册：ρ≥0.4 且 外样本 top-1 增益≥0.5 HP ⇒ 扩规模 + 开始训）")
    rho_ok = _med([r["rho_mean"] for r in rows]) >= 0.4
    gain_ok = _mean([r["gain_rand_mean"] for r in rows]) >= 0.5
    W(f"  ρ（50 次随机划分的中位，全 dp）      = {_med([r['rho_mean'] for r in rows]):+.3f}  "
      f"{'≥0.4 ✅' if rho_ok else '<0.4 ❌'}")
    W(f"  外样本 top-1 增益（vs 8 随机格）      = {_mean([r['gain_rand_mean'] for r in rows]):+.3f} HP  "
      f"{'≥0.5 ✅' if gain_ok else '<0.5 ❌'}")
    W(f"  → **{'通过：建议扩到 30 局并开始训位置网' if (rho_ok and gain_ok) else '不通过：先报数字，别硬上训练'}**")
    if not (rho_ok and gain_ok):
        sb_hi = [r for r in rows if r["s_b"] >= _q([r["s_b"] for r in rows], 75)]
        W(f"  但要看分层：σ_b 最高四分位的 {len(sb_hi)} 个 dp 上 ρ 中位 "
          f"{_med([r['rho_mean'] for r in sb_hi]):+.3f}、gain {_mean([r['gain_rand_mean'] for r in sb_hi]):+.2f} HP")
        W("  ⇒ 结论要区分「标签不可靠」与「很多 dp 本来没有位置信号 / 候选格太少」，见 `docs/pos_label_collect_pilot_20261115.md`。")

    rep = "\n".join(L)
    Path(str(out) + ".report.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep, flush=True)
    return 0


# ══════════════════════════════════════════════════════════════════════════
# 7. main
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="位置标签采集器 v2（RNG 重掷 × K + HOLD CRN + 并行）")
    ap.add_argument("--mode", choices=["all", "run", "analyze", "verify"], default="all")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--npz", default=None, help="analyze 时显式指定 npz（默认 <out>.npz）")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="posnet（取 top 格 + 方向自检）")
    # 规模
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seeds", default="", help="逗号分隔的局种子（覆盖 --games 的选择）")
    ap.add_argument("--k", type=int, default=32, help="每格流数（K≥32，§3.2）")
    ap.add_argument("--cells", type=int, default=12, help="每 dp 记录的格数")
    ap.add_argument("--top", type=int, default=4, help="其中 posnet top 的格数")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--from-round", type=int, default=150)
    ap.add_argument("--to-round", type=int, default=300)
    ap.add_argument("--min-remain", type=int, default=40)
    ap.add_argument("--dp-stride", type=int, default=2, help="「每 2 个决策取 1 个」")
    ap.add_argument("--max-dp-per-game", type=int, default=24)
    ap.add_argument("--record-value", action="store_true",
                    help="顺带记 V(s_H)×20（默认关；§3.3 已裁决标签不用 V）")
    # verify
    ap.add_argument("--verify-dp", default="9000543,155,0", help="verify 用的 (seed,round,player)")
    ap.add_argument("--verify-cells", type=int, default=4)
    ap.add_argument("--verify-k", type=int, default=4)
    args = ap.parse_args()

    if args.mode == "analyze":
        return analyze(args)
    if args.mode == "verify":
        return run_verify(args)
    run_all(args)
    return analyze(args)


if __name__ == "__main__":
    sys.exit(main())
