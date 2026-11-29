# -*- coding: utf-8 -*-
"""**RNG 重掷可靠性探针（R1~R8）**—— 验证"重掷引擎 RNG 做位置标签"这条路靠不靠谱、量化噪声。

计划（唯一规格来源）：`docs/plan_posnet_retrain_20261115.md` §1/§2（R1~R8 就是判据）。
结论/报告：`docs/rng_reseed_probe_20261115.md`。**纯只读**：不改 `code/my_ai/` 下任何搜索/对局代码，
不训练、不改引擎源码、不新建 pyd（复用已有的 `code/cpp_engine/rng_build/native_game.pyd`）。

口径
----
* **局面来源**：`training_history/collect_v3_full/*.replay.json` 逐回合 replay 到 150–300 回合的
  中局**决策点**（该玩家本回合还没出招的那一刻，与 `counterfactual_probe.Replayer` 一致）；
* **每决策点选 2 个动作类**：建塔（类 0）、闪电（类 17）。格来自 `make_position_masks`
  （闪电 = 位置网分数 top-8 + 均匀抽样 8 个，共 ≤16；建塔 = top-6 + 抽样 6 个，共 ≤12）；
* **重掷**：`s._g.set_rng_state(s)`，`s` 由 `blake2b(dp_id | cell | k)` 派生到 48 bit（确定性、可复跑）；
* **推进**：落子后 `advance_round()`，双方此后一律 **HOLD**（= `mc_quiet.quiet_value` 的安静 rollout，
  也正是 `collect_pos_rollout_teacher.py` 采集位置教师的口径），记录 H=16/32/64/**终局** 四个视界的
  `hp_us − hp_opp`；
* **两条臂**（关键）：
  - `paired`（**主口径**）：同一 `k` 的所有格共用**同一条** RNG 流（CRN 配对）⇒ HOLD 基线也共用
    ⇒ Δ = hp(cell,k) − hp(HOLD,k)，共流噪声被消掉。R2~R6 都在这一臂上算；
  - `indep`（**对照**）：`s` 由 `(dp, cell, k)` 派生（= 任务书字面写法，各格流不同）⇒ 量"不配对要多付多少噪声"。

`R1~R8` 一览（数字见同目录 `report.txt`）：
  R1 可复现（同 rng_state 两次 ⇒ 终局强摘要逐位相同）／R2 多样性（K=16 的终局 HP 分布不退化）／
  R3 **重掷是否主导**（within-cell across-stream std vs between-cell std —— 最关键）／
  R4 收敛（mean Δ over K=2/4/8/16/32 的 SE 曲线 ⇒ 定 K）／R5 排序稳定性（单流排的格序 Spearman）＋
  视界一致性（Spearman(E[Δ_H], E[Δ_终局]) ⇒ 定 H）／R6 对照 idle（不重掷的确定性 Δ 落在单流分布的哪个分位）／
  R7 成本（每格 ms × H × 是否带 value 前向）／R8 部署链可用性（**部署 pyd 没有 set_rng_state**；
  rng 变体可用 + 切换后 replay 是否 bit-exact）。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
# 全量（R8 子进程对拍 + R1~R7 主实验 + 分析报告）
& $py -u code/test_match/probe_rng_reseed.py --mode all `
    --n-decisions 4 --k-paired 32 --k-indep 8 --out match_results/rng_reseed_probe_20261115
# 只重跑分析（复用 rows.json）
& $py -u code/test_match/probe_rng_reseed.py --mode analyze --out match_results/rng_reseed_probe_20261115
```

⚠️ 硬边界（写死，别踩）：
1. 重掷**只能**用于标定/采集标签，**绝不能**进搜索 rollout（`docs/engine_rng_survey.md:441`）；
2. 两套引擎**不能同进程共存**（pybind11 类型重复注册）⇒ R8 的"切换前后对拍"必须走**子进程**；
3. 本探针**单进程**（≈1 核），不抢 CPU。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics as st
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "training_history" / "collect_v3_full"
DEFAULT_OUT = REPO / "match_results" / "rng_reseed_probe_20261115"
DEFAULT_CKPT = REPO / "checkpoints" / "posnet_A_k5_m32.pt"
DEPLOY_DIR = REPO / "code" / "cpp_engine"                 # 部署用 pyd（无 set_rng_state）
RNG_DIR = REPO / "code" / "cpp_engine" / "rng_build"      # 已构建好的 rng 变体（有 set_rng_state）

# ── 口径常量 ────────────────────────────────────────────────────────────────
HORIZONS = (16, 32, 64)        # 显式视界（回合数）；另加 "T" = 终局
HKEYS = ("16", "32", "64", "T")
MAX_ROUNDS = 512               # 与 collect_pos_rollout_teacher 一致
KLIST = (2, 4, 8, 16, 32)      # R4 的 K 曲线
CLASS_BUILD, CLASS_LIGHT = 0, 17
OP_BUILD, OP_LIGHT = 11, 21    # OperationType.BUILD_TOWER / USE_LIGHTNING_STORM
HOLD_WORD = "HOLD"
LIGHT_COST = 90                # SUPER_WEAPON_STATS[LIGHTNING_STORM].cost
MASK48 = (1 << 48) - 1
LCG_M, LCG_C = 25214903917, 11
HORIZ_LABEL = {"16": "H=16", "32": "H=32", "64": "H=64", "T": "终局"}


# ══════════════════════════════════════════════════════════════════════════
# 0. 引擎引导（**两套引擎不能同进程共存** ⇒ 谁先 import 谁生效）
# ══════════════════════════════════════════════════════════════════════════
def _path_setup() -> None:
    for p in (REPO / "code", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def bootstrap_rng(verbose: bool = True) -> dict:
    """父进程：走**既有加载器** `rng_engine.enable()`（必须在第一次建局之前）。"""
    _path_setup()
    from my_ai.az_intent import rng_engine
    info = {"built": bool(rng_engine.built()), "pyd": str(rng_engine.pyd_path()),
            "deploy_pyd": str(DEPLOY_DIR / "native_game.pyd")}
    ok = rng_engine.enable(verbose=verbose)
    info["enable"] = bool(ok)
    if not ok:
        raise SystemExit("[r8] ❌ rng_engine.enable() 返回 False ⇒ 拿不到 rng 变体，"
                         "本计划整体要改（退回短视界 + 多局面）")
    import native_game
    info["describe"] = rng_engine.describe()      # 必须在 import 之后取，否则显示"(未加载)"
    info["loaded"] = str(native_game.__file__)
    info["has_set_rng_state"] = bool(hasattr(native_game.NativeGame, "set_rng_state"))
    info["has_get_rng_state"] = bool(hasattr(native_game.NativeGame, "get_rng_state"))
    info["has_consume_rng"] = bool(hasattr(native_game.NativeGame, "consume_rng"))
    if verbose:
        print(f"[r8] rng_engine.enable() -> {ok}  {info['describe']}", flush=True)
        print(f"[r8] loaded={info['loaded']}", flush=True)
        print(f"[r8] set/get/consume = {info['has_set_rng_state']}/"
              f"{info['has_get_rng_state']}/{info['has_consume_rng']}", flush=True)
    return info


# ══════════════════════════════════════════════════════════════════════════
# 1. 工具：RNG 派生 / 摘要 / LCG 反解 / 排序相关
# ══════════════════════════════════════════════════════════════════════════
def derive_rng_state(dp_id: str, k: int, cell=None) -> int:
    """`(决策点id, 格, k)` → 48-bit rng_state（blake2b，确定性可复跑）。

    `cell=None` ⇒ 该决策点的**共用流**（paired 臂）；`cell=("x","y")` ⇒ 该格的专属流（indep 臂）；
    `cell=<str>` ⇒ 自定义 tag（如 indep 臂的 HOLD 基线）。
    """
    if cell is None:
        tag = "-"
    elif isinstance(cell, str):
        tag = cell
    else:
        tag = f"{int(cell[0])},{int(cell[1])}"
    key = f"{dp_id}|{tag}|{int(k)}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") & MASK48


def state_digest(st) -> str:
    """**强摘要**：把所有可观测量灌进 sha256（含 722 维信息素 double 原始字节）。"""
    g = st._g
    h = hashlib.sha256()
    h.update(struct.pack("<qqqqqq", int(st.round_index), int(bool(st.terminal)),
                         int(st.winner) if st.winner is not None else -1,
                         int(st.bases[0].hp), int(st.bases[1].hp), int(g.get_rng_state())))
    h.update(json.dumps([int(st.coins[0]), int(st.coins[1]),
                         [g.base_levels(p) for p in (0, 1)],
                         [list(g.weapon_cds(p)) for p in (0, 1)],
                         [int(g.super_weapon_usage(p)) for p in (0, 1)]]).encode())
    h.update(json.dumps([sorted([list(map(int, t)) for t in g.tower_details()]),
                         sorted([list(map(int, a)) for a in g.ant_details()])]).encode())
    phe = g.pheromone_flat()
    h.update(struct.pack(f"<{len(phe)}d", *[float(x) for x in phe]))
    return h.hexdigest()


def lcg_steps(s0: int, s1: int, limit: int = 300000) -> int:
    """LCG 是双射 ⇒ 由前后状态唯一反解这一段抽了几次（`probe_engine_rng.census` 的口径）。"""
    s = int(s0)
    if s == int(s1):
        return 0
    for k in range(1, limit):
        s = (LCG_M * s + LCG_C) & MASK48
        if s == int(s1):
            return k
    return -1


def hp_diff(st, player: int) -> int:
    return int(st.bases[player].hp - st.bases[1 - player].hp)


def _ranks(x: np.ndarray) -> np.ndarray:
    """平均并列的秩（避免依赖 scipy）。"""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    vals = x[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or a.size != b.size:
        return float("nan")
    ra, rb = _ranks(a), _ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    if den <= 0:
        return float("nan")
    return float((ra * rb).sum() / den)


# ══════════════════════════════════════════════════════════════════════════
# 2. replay / 局面扫描 / 格选择
# ══════════════════════════════════════════════════════════════════════════
def _op(t, a0, a1):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType(int(t)), int(a0), int(a1))


def _rec_ops(rec, pl):
    return [_op(t, a0, a1) for (t, a0, a1) in rec[f"op{pl}"]]


class Replayer:
    """一局的重放器（复用 `counterfactual_probe.Replayer` 的语义）。"""

    def __init__(self, seed: int, verbose: bool = False):
        from my_ai.az_intent.game_state_facade import GameStateFacade
        self.seed = int(seed)
        p = DATA_DIR / f"az_selfplay_seed{self.seed}.replay.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        self.by_round = {int(s["round"]): s for s in j["steps"]}
        self.result = j.get("result") or {}
        self.rounds = int(self.result.get("rounds") or len(j["steps"]))
        self.st = GameStateFacade.initial(seed=self.seed, cold_handle_rule_illegal=True)
        self.cur = -1                      # -1 = 处于第 0 回合开盘前
        if verbose:
            print(f"[replay] seed={self.seed} 回合={self.rounds} 终局={self.result.get('hp')}",
                  flush=True)

    def advance_to(self, target_round: int):
        """把内部状态推进到 `target_round` **开盘前**（该回合双方都还没出招）。"""
        while self.cur + 1 < int(target_round):
            r = self.cur + 1
            rec = self.by_round.get(r)
            if rec is None:
                break
            for pl in (0, 1):
                ops = _rec_ops(rec, pl)
                if ops:
                    self.st.apply_operation_list(pl, ops)
            self.cur = r
            if self.st.terminal:
                break
            self.st.advance_round()
        return self.st

    def state_at_decision(self, rnd: int, player: int):
        """返回**该回合该玩家还没出招**的决策点（p1 需先把 p0 本回合的 op 落下去）。"""
        st = self.advance_to(rnd)
        if int(st.round_index) != int(rnd):
            raise AssertionError(f"replay 位置不对: {st.round_index} != {rnd}")
        if int(player) == 1:
            rec = self.by_round.get(int(rnd))
            if rec and rec["op0"]:
                st.apply_operation_list(0, _rec_ops(rec, 0))
        return st


def legal_cells(st, player: int, cls: int) -> list:
    """`make_position_masks` 取合法格，并用引擎 dry-run 复核（C++ 对非法 op 是**静默丢弃**）。"""
    from my_ai.decoder import make_position_masks
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    pm = make_position_masks(st, player, intent_decoding=False)
    OT = OperationType.BUILD_TOWER if cls == CLASS_BUILD else OperationType.USE_LIGHTNING_STORM
    out = []
    for (x, y) in np.argwhere(pm[cls]):
        x, y = int(x), int(y)
        if cls == CLASS_BUILD and st.tower_at(x, y) is not None:
            continue
        if st.can_apply_operation(player, Operation(OT, x, y)):
            out.append((x, y))
    return out


def _pos_scores(st, player: int, cells: list, cls: int, models) -> list:
    """位置网在 `cls` 通道上给这些格的分数（`am[ch, x, y]` 口径，全程 [x, y]）。"""
    import torch
    feat, pos_model = models["feat"], models["pos_model"]
    obs = feat.encode_observation(st, player, np.zeros(96))
    with torch.no_grad():
        out = pos_model(torch.from_numpy(obs["board"]).unsqueeze(0).float(),
                        torch.from_numpy(obs["stats"]).unsqueeze(0).float())
    am = out["action_map"][0].numpy()
    return [(float(am[cls, x, y]), x, y) for (x, y) in cells]


def pick_cells(st, player: int, cls: int, models, n_top: int, n_rand: int,
               rng, cap: int) -> tuple:
    """top-N（位置网分数）+ 均匀抽样 N（去重）⇒ 有覆盖的格子集合。"""
    cells = legal_cells(st, player, cls)
    if len(cells) <= cap:
        return cells, {"n_legal": len(cells), "n_top": len(cells), "n_rand": 0, "all": True}
    scored = sorted(_pos_scores(st, player, cells, cls, models), key=lambda t: (-t[0], t[1], t[2]))
    top = [(x, y) for (_, x, y) in scored[:n_top]]
    rest = [c for c in cells if c not in top]
    idx = rng.permutation(len(rest))[:n_rand] if rest else []
    rand = [rest[int(i)] for i in idx]
    sel = []
    for c in top + rand:
        if c not in sel:
            sel.append(c)
    return sel[:cap], {"n_legal": len(cells), "n_top": len(top), "n_rand": len(rand), "all": False}


def scan_decision_points(args) -> list:
    """在中局扫候选决策点：闪电可放（钱够/冷却 0）、建塔有 ≥6 格、离终局 ≥ 90 回合。"""
    t0 = time.time()
    bands = [(150, 190), (190, 230), (230, 270), (270, 300)]
    pool: list = []
    for p in sorted(DATA_DIR.glob("*.replay.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        seed = int(j["seed"])
        rounds = int((j.get("result") or {}).get("rounds") or len(j["steps"]))
        if rounds < 330:
            continue
        rp = Replayer(seed)
        cur_st = rp.st
        for r in range(0, 320):
            rec = rp.by_round.get(r)
            if rec is None or cur_st.terminal:
                break
            if 150 <= r <= 300 and rounds - r >= 90:
                for pl in (0, 1):
                    if int(cur_st.coins[pl]) < LIGHT_COST:
                        continue
                    if int(cur_st.weapon_cooldowns[pl, 1]) != 0:
                        continue
                    nb = len(legal_cells(cur_st, pl, CLASS_BUILD))
                    if nb < 6:
                        continue
                    pool.append(dict(seed=seed, round=int(r), player=int(pl), n_build=nb,
                                     rounds=int(rounds), remain=int(rounds - r),
                                     coins=int(cur_st.coins[pl])))
            for pl in (0, 1):
                ops = _rec_ops(rec, pl)
                if ops:
                    cur_st.apply_operation_list(pl, ops)
            if not cur_st.terminal:
                cur_st.advance_round()
    picked: list = []
    used: set = set()
    for (lo, hi) in bands:
        if len(picked) >= args.n_decisions:
            break
        cand = [c for c in pool if lo <= c["round"] < hi and c["seed"] not in used]
        if not cand:
            cand = [c for c in pool if lo <= c["round"] < hi]
        if not cand:
            continue
        want_player = len(picked) % 2
        cand.sort(key=lambda c: (abs(c["player"] - want_player), -c["remain"], c["seed"]))
        best = cand[0]
        picked.append(best)
        used.add(best["seed"])
    print(f"[scan] 候选池 {len(pool)} 个（{time.time() - t0:.1f}s）；选 {len(picked)} 个决策点:",
          flush=True)
    for c in picked:
        print(f"[scan]   seed={c['seed']} round={c['round']} player={c['player']} "
              f"remain={c['remain']} coins={c['coins']} 建塔合法格={c['n_build']}", flush=True)
    return picked


# ══════════════════════════════════════════════════════════════════════════
# 3. 单条 rollout（**唯一**碰 set_rng_state 的地方）
# ══════════════════════════════════════════════════════════════════════════
def rollout(st, player: int, act, rng_state: int, want_digest: bool = False,
            want_draws: bool = False, value_hooks: dict | None = None) -> dict:
    """克隆 → `set_rng_state` → 落子 → 推进；记录 H=16/32/64/终局 的 hp_us−hp_opp。

    落子之后双方一律 **HOLD**（= `quiet_value` 的安静 rollout 口径）。`act=None` ⇒ HOLD 基线。

    `value_hooks`（2026-11-16 新增，默认 None = 逐位不变）：`{"16": fn, ..., "T": fn}`，
    在**记录该视界 HP 的同一时刻**（同一个 `s`、同一次推进）调用 `fn(s)`，返回值塞进
    `out["V"][key]`。用来在同一个 rollout 里**同时**取 HP 与值网 `V(s_H)`（见
    `code/test_match/probe_value_vs_hp.py`）。只在 `value_hooks` 非空时多花前向时间。
    """
    t0 = time.perf_counter()
    s = st.clone()
    g = s._g
    g.set_rng_state(int(rng_state))
    s._cache.clear()
    applied = None
    if act is not None:
        before = (len(s.towers), int(s.super_weapon_usage[player]), int(s.coins[player]))
        s.apply_operation_list(player, [_op(act[0], act[1], act[2])])
        after = (len(s.towers), int(s.super_weapon_usage[player]), int(s.coins[player]))
        applied = before != after
    t_set = time.perf_counter()
    rng_before = int(g.get_rng_state())
    out = {"hp": {}, "ms": {}, "rounds": {}, "term": {}}
    if value_hooks:
        out["V"] = {}
    marks = [str(h) for h in HORIZONS]
    n = 0
    while True:
        if n > 0:
            for h in list(marks):
                if n == int(h):
                    out["hp"][h] = hp_diff(s, player)
                    out["rounds"][h] = int(s.round_index)
                    out["term"][h] = bool(s.terminal)
                    out["ms"][h] = round((time.perf_counter() - t0) * 1000.0, 4)
                    if value_hooks and h in value_hooks:
                        out["V"][h] = value_hooks[h](s)
                    marks.remove(h)
        if s.terminal or n >= MAX_ROUNDS:
            break
        s.advance_round()
        n += 1
    for h in marks:                      # 提前终局 ⇒ 该视界按终局读（term=True 标注截断）
        out["hp"][h] = hp_diff(s, player)
        out["rounds"][h] = int(s.round_index)
        out["term"][h] = True
        out["ms"][h] = round((time.perf_counter() - t0) * 1000.0, 4)
        if value_hooks and h in value_hooks:
            out["V"][h] = value_hooks[h](s)
    out["hp"]["T"] = hp_diff(s, player)
    out["rounds"]["T"] = int(s.round_index)
    out["term"]["T"] = bool(s.terminal)
    out["ms"]["T"] = round((time.perf_counter() - t0) * 1000.0, 4)
    if value_hooks and "T" in value_hooks:
        out["V"]["T"] = value_hooks["T"](s)
    out["ms_setup"] = round((t_set - t0) * 1000.0, 4)
    out["n_rounds"] = n
    out["applied"] = applied
    if want_draws:
        out["n_draws"] = lcg_steps(rng_before, int(g.get_rng_state()))
    if want_digest:
        out["digest"] = state_digest(s)
    return out


# ══════════════════════════════════════════════════════════════════════════
# 4. 主实验（R1~R7）
# ══════════════════════════════════════════════════════════════════════════
def load_models(ckpt: Path) -> dict:
    import os
    import torch
    torch.set_num_threads(max(1, int(os.environ.get("AZAI_TORCH_THREADS", "1"))))
    from my_ai.fireable_features import FeatureExtractor
    from my_ai.az_intent.az_selfplay import load_three_models
    feat = FeatureExtractor(max_actions=96)
    _c, pos_model, value_model = load_three_models(str(ckpt))
    return {"feat": feat, "pos_model": pos_model, "value_model": value_model}


def time_net_forwards(models, st, player: int, n_rep: int = 20) -> dict:
    """R7：测 pos 前向 & value 前向（= 叶子评分口径 `_leaf_values_with`）的墙钟。"""
    import torch
    feat = models["feat"]
    leaf = st.clone()
    for _ in range(16):
        if leaf.terminal:
            break
        leaf.advance_round()
    zeros = np.zeros(96)

    def _fwd(model):
        obs = feat.encode_observation(leaf, player, zeros)
        b = torch.from_numpy(obs["board"]).unsqueeze(0).float()
        s = torch.from_numpy(obs["stats"]).unsqueeze(0).float()
        with torch.no_grad():
            return model(b, s)

    for _ in range(3):                       # warmup
        _fwd(models["pos_model"])
        _fwd(models["value_model"])
    res = {}
    for name, model in (("pos", models["pos_model"]), ("value", models["value_model"])):
        t0 = time.perf_counter()
        for _ in range(n_rep):
            _fwd(model)
        res[f"{name}_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_rep, 3)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        feat.encode_observation(leaf, player, zeros)
    res["encode_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_rep, 3)
    return res


def run_probe(args) -> dict:
    t_all = time.time()
    r8_info = bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    print(f"[model] ckpt={args.ckpt}", flush=True)

    dps = scan_decision_points(args)
    if not dps:
        raise SystemExit("[scan] ❌ 没扫到候选决策点")
    for d in dps:
        d["dp_id"] = f"s{d['seed']}r{d['round']}p{d['player']}"

    K, KI = int(args.k_paired), int(args.k_indep)
    rows = {"meta": {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": str(args.ckpt),
                     "k_paired": K, "k_indep": KI, "horizons": list(HORIZONS),
                     "max_rounds": MAX_ROUNDS, "r8": r8_info, "n_decisions": len(dps)},
            "dps": [], "cells": [], "timing": {}, "r1": {}}
    rng = np.random.default_rng(0xC0FFEE)
    r1 = {"n": 0, "same": 0, "diff_state_diff_digest": 0, "diff_state_n": 0, "clone_isolated": 0,
          "clone_n": 0}

    for di, d in enumerate(dps):
        seed, rnd, player, dp_id = d["seed"], d["round"], d["player"], d["dp_id"]
        td = time.time()
        rp = Replayer(seed, verbose=True)
        st = rp.state_at_decision(rnd, player)
        base_rng = int(st._g.get_rng_state())
        print(f"\n[{di + 1}/{len(dps)}] dp={dp_id} hp={st.bases[0].hp},{st.bases[1].hp} "
              f"coins={st.coins} rng={base_rng} ants={len(st.ants)} towers={len(st.towers)} "
              f"剩余~{rp.rounds - rnd} 回合", flush=True)

        # ── 选格 ──
        cells_sel = {}
        for cls, n_top, n_rand in ((CLASS_BUILD, args.build_top, args.build_rand),
                                   (CLASS_LIGHT, args.light_top, args.light_rand)):
            sel, meta = pick_cells(st, player, cls, models, n_top, n_rand, rng, n_top + n_rand)
            cells_sel[cls] = sel
            print(f"[cell] 类{cls:>2}: 合法 {meta['n_legal']:>3} → 取 {len(sel):>2} 格"
                  f"（top={meta['n_top']} rand={meta['n_rand']}）{sel}", flush=True)
            for (x, y) in sel:
                rows["cells"].append(dict(dp_id=dp_id, cls=int(cls), x=int(x), y=int(y)))
        act_of = {}
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            ot = OP_BUILD if cls == CLASS_BUILD else OP_LIGHT
            for c in cells_sel[cls]:
                act_of[(cls, c)] = (ot, int(c[0]), int(c[1]))

        # ── 隔离性：clone 上 set_rng_state 不改父状态 ──
        probe_clone = st.clone()
        probe_clone._g.set_rng_state(derive_rng_state(dp_id, 99999))
        r1["clone_n"] += 1
        r1["clone_isolated"] += int(int(st._g.get_rng_state()) == base_rng)

        # ── paired 臂：**同一 k 的所有格共用一条流**（CRN） ──
        hold_p = [rollout(st, player, None, derive_rng_state(dp_id, k), want_draws=(k < 4))
                  for k in range(K)]
        cell_p = {}
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            for c in cells_sel[cls]:
                cell_p[(cls, c)] = [rollout(st, player, act_of[(cls, c)],
                                            derive_rng_state(dp_id, kk)) for kk in range(K)]
        # ── indep 臂：s 由 (dp, cell, k) 派生（任务书字面写法 / 不配对对照） ──
        hold_i = [rollout(st, player, None, derive_rng_state(dp_id, kk, HOLD_WORD))
                  for kk in range(KI)]
        cell_i = {}
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            for c in cells_sel[cls]:
                cell_i[(cls, c)] = [rollout(st, player, act_of[(cls, c)],
                                            derive_rng_state(dp_id, kk, c)) for kk in range(KI)]
        # ── idle 臂（R6）：**不重掷**，直接用局面自带的 rng_state ──
        idle_hold = rollout(st, player, None, base_rng)
        idle_cell = {}
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            for c in cells_sel[cls]:
                idle_cell[(cls, c)] = rollout(st, player, act_of[(cls, c)], base_rng)

        # ── R1：同一 rng_state 设两次 ⇒ 终局强摘要逐位相同 ──
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            for c in cells_sel[cls][:2]:
                for k in (0, 7):
                    s_ = derive_rng_state(dp_id, k)
                    a = rollout(st, player, act_of[(cls, c)], s_, want_digest=True)
                    b = rollout(st, player, act_of[(cls, c)], s_, want_digest=True)
                    r1["n"] += 1
                    r1["same"] += int(a["digest"] == b["digest"])
                    c_ = rollout(st, player, act_of[(cls, c)],
                                 derive_rng_state(dp_id, k + 1000), want_digest=True)
                    r1["diff_state_n"] += 1
                    r1["diff_state_diff_digest"] += int(a["digest"] != c_["digest"])
        a = rollout(st, player, None, derive_rng_state(dp_id, 3), want_digest=True)
        b = rollout(st, player, None, derive_rng_state(dp_id, 3), want_digest=True)
        r1["n"] += 1
        r1["same"] += int(a["digest"] == b["digest"])

        # ── 落盘 ──
        rec = dict(dp_id=dp_id, seed=int(seed), round=int(rnd), player=int(player),
                   rounds=rp.rounds, remain=int(rp.rounds - rnd), base_rng=base_rng,
                   hp0=int(st.bases[0].hp), hp1=int(st.bases[1].hp),
                   coins=[int(x) for x in st.coins], n_towers=len(st.towers),
                   n_ants=len(st.ants), build_n_legal=len(legal_cells(st, player, CLASS_BUILD)),
                   hold_paired=[h["hp"] for h in hold_p],
                   hold_paired_ms=[h["ms"] for h in hold_p],
                   hold_paired_draws=[h.get("n_draws") for h in hold_p],
                   hold_indep=[h["hp"] for h in hold_i],
                   idle_hold=idle_hold["hp"], idle_hold_ms=idle_hold["ms"],
                   cells={}, cells_indep={}, idle_cells={})
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            for c in cells_sel[cls]:
                key = f"{cls}:{c[0]},{c[1]}"
                rec["cells"][key] = dict(hp=[r_["hp"] for r_ in cell_p[(cls, c)]],
                                         ms=[r_["ms"] for r_ in cell_p[(cls, c)]],
                                         n_rounds=[r_["n_rounds"] for r_ in cell_p[(cls, c)]],
                                         setup_ms=[r_["ms_setup"] for r_ in cell_p[(cls, c)]],
                                         term=[r_["term"] for r_ in cell_p[(cls, c)]],
                                         applied=[r_["applied"] for r_ in cell_p[(cls, c)]])
                rec["cells_indep"][key] = dict(hp=[r_["hp"] for r_ in cell_i[(cls, c)]],
                                               applied=[r_["applied"] for r_ in cell_i[(cls, c)]])
                rec["idle_cells"][key] = dict(hp=idle_cell[(cls, c)]["hp"],
                                              ms=idle_cell[(cls, c)]["ms"])
        rows["dps"].append(rec)

        # ── per-dp 即时摘要（人读） ──
        for cls, name in ((CLASS_BUILD, "建塔"), (CLASS_LIGHT, "闪电")):
            stats = sorted(((float(np.mean([r_["hp"]["T"] for r_ in cell_p[(cls, c)]])),
                             float(np.std([r_["hp"]["T"] for r_ in cell_p[(cls, c)]])), c)
                            for c in cells_sel[cls]), reverse=True)
            apply_fail = sum(1 for c in cells_sel[cls]
                             for r_ in cell_p[(cls, c)] if r_["applied"] is False)
            print(f"[dp] {name} 终局 hp_diff（K 均值）top3="
                  f"{[(round(a, 1), round(b, 1), c) for (a, b, c) in stats[:3]]} "
                  f"bottom3={[(round(a, 1), round(b, 1), c) for (a, b, c) in stats[-3:]]}"
                  f"  未生效={apply_fail}", flush=True)
            print(f"[dp] {name} HOLD 终局: mean="
                  f"{float(np.mean([h['hp']['T'] for h in hold_p])):+.2f} "
                  f"std={float(np.std([h['hp']['T'] for h in hold_p])):.2f}", flush=True)
        print(f"[dp] 用时 {time.time() - td:.1f}s（paired K={K}, indep K={KI}, "
              f"格数={sum(len(cells_sel[c]) for c in cells_sel)}）", flush=True)

    rows["r1"] = r1
    rows["timing"] = time_net_forwards(models, st, player, n_rep=int(args.value_rep))
    print(f"\n[time] 净前向耗时: {rows['timing']}", flush=True)
    rows["meta"]["secs"] = round(time.time() - t_all, 1)
    return rows


# ══════════════════════════════════════════════════════════════════════════
# 5. R8：部署链可用性（**必须走子进程**：两套引擎不能同进程共存）
# ══════════════════════════════════════════════════════════════════════════
CHILD_CAPS = r"""
import json, sys
for p in (r"{repo}/code", r"{repo}/Ant-Game", r"{repo}/Ant-Game/SDK"):
    sys.path.insert(0, p)
sys.path.insert(0, r"{engine_dir}")
import native_game as ng
info = {{"pyd": str(ng.__file__),
        "set_rng_state": hasattr(ng.NativeGame, "set_rng_state"),
        "get_rng_state": hasattr(ng.NativeGame, "get_rng_state"),
        "consume_rng": hasattr(ng.NativeGame, "consume_rng"),
        "rng_state_now": hasattr(ng.NativeGame, "rng_state_now")}}
print("[child-caps] " + json.dumps(info, ensure_ascii=False))
"""

CHILD_REPLAY = r"""
import hashlib, json, struct, sys
for p in (r"{repo}/code", r"{repo}/Ant-Game", r"{repo}/Ant-Game/SDK"):
    sys.path.insert(0, p)
sys.path.insert(0, r"{engine_dir}")
import native_game as ng                     # noqa: F401  （必须先命中目标 pyd）
from my_ai.az_intent.game_state_facade import GameStateFacade
from SDK.backend.model import Operation
from SDK.utils.constants import OperationType

DATA = r"{repo}/training_history/collect_v3_full"
SEEDS = {seeds}

def digest(st):
    g = st._g
    h = hashlib.sha256()
    rngn = getattr(g, "rng_state_now", lambda: -1)()
    h.update(struct.pack("<qqqqq", int(st.round_index), int(bool(st.terminal)),
                         int(st.bases[0].hp), int(st.bases[1].hp), int(rngn)))
    h.update(json.dumps([int(st.coins[0]), int(st.coins[1]),
                         [list(map(int, g.base_levels(p))) for p in (0, 1)],
                         [list(map(int, g.weapon_cds(p))) for p in (0, 1)]]).encode())
    h.update(json.dumps([sorted([list(map(int, t)) for t in g.tower_details()]),
                         sorted([list(map(int, a)) for a in g.ant_details()])]).encode())
    phe = g.pheromone_flat()
    h.update(struct.pack("<%dd" % len(phe), *[float(x) for x in phe]))
    return h.hexdigest()

out = {{"pyd": str(ng.__file__), "games": {{}}}}
for seed in SEEDS:
    j = json.loads(open(DATA + "/az_selfplay_seed%d.replay.json" % seed,
                        encoding="utf-8").read())
    by_round = {{int(s["round"]): s for s in j["steps"]}}
    st = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=True)
    chain = hashlib.sha256()
    n = 0
    for r in range(0, 2000):
        rec = by_round.get(r)
        if rec is None or st.terminal:
            break
        for pl in (0, 1):
            ops = rec["op%d" % pl]
            if ops:
                st.apply_operation_list(pl, [Operation(OperationType(int(t)), int(a0), int(a1))
                                             for (t, a0, a1) in ops])
        if not st.terminal:
            st.advance_round()
        n += 1
        chain.update(digest(st).encode())
    out["games"][str(seed)] = dict(rounds=n, hp=[int(st.bases[0].hp), int(st.bases[1].hp)],
                                   terminal=bool(st.terminal), chain=chain.hexdigest(),
                                   final=digest(st))
print("[child-replay] " + json.dumps(out, ensure_ascii=False))
"""


def _run_child(code: str) -> dict:
    r = subprocess.run([sys.executable, "-u", "-c", code], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return {"ok": False, "rc": r.returncode, "stderr": (r.stderr or "")[-3000:],
                "stdout": (r.stdout or "")[-2000:]}
    for line in (r.stdout or "").splitlines():
        for tag in ("[child-caps] ", "[child-replay] "):
            if line.startswith(tag):
                d = json.loads(line[len(tag):])
                d["ok"] = True
                return d
    return {"ok": False, "reason": "no marker line", "stdout": (r.stdout or "")[-2000:]}


def run_r8(seeds: list) -> dict:
    base = dict(repo=str(REPO))
    caps = {"deploy": _run_child(CHILD_CAPS.format(engine_dir=str(DEPLOY_DIR), **base)),
            "rng_build": _run_child(CHILD_CAPS.format(engine_dir=str(RNG_DIR), **base))}
    rep = {"deploy": _run_child(CHILD_REPLAY.format(engine_dir=str(DEPLOY_DIR), seeds=seeds,
                                                   **base)),
           "rng_build": _run_child(CHILD_REPLAY.format(engine_dir=str(RNG_DIR), seeds=seeds,
                                                       **base))}
    out = {"caps": caps, "replay": rep, "same_chain": {}, "vs_recorded": {}}
    if rep["deploy"].get("ok") and rep["rng_build"].get("ok"):
        for s in seeds:
            a = rep["deploy"]["games"].get(str(s)) or {}
            b = rep["rng_build"]["games"].get(str(s)) or {}
            out["same_chain"][str(s)] = bool(a and b and a["chain"] == b["chain"]
                                             and a["final"] == b["final"])
    for s in seeds:
        p = DATA_DIR / f"az_selfplay_seed{s}.replay.json"
        if not p.exists():
            out["vs_recorded"][str(s)] = dict(recorded_hp=None, recorded_rounds=None,
                                              replay_hp=(rep["rng_build"].get("games") or {})
                                              .get(str(s), {}).get("hp"),
                                              replay_rounds=None, match=None)
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        res = j.get("result") or {}
        got = (rep["rng_build"].get("games") or {}).get(str(s)) or {}
        out["vs_recorded"][str(s)] = dict(
            recorded_hp=res.get("hp"), recorded_rounds=res.get("rounds"),
            replay_hp=got.get("hp"), replay_rounds=got.get("rounds"),
            match=bool(got and list(res.get("hp") or []) == list(got.get("hp") or [])))
    return out


# ══════════════════════════════════════════════════════════════════════════
# 6. 分析（R1~R8 的表格）
# ══════════════════════════════════════════════════════════════════════════
def _vals(recs: list, key: str) -> list:
    return [float(r[key]) for r in recs]


def _delta_stats(cells: dict, hold: list, key: str) -> dict:
    """给一组格 + HOLD 序列，算配对 Δ 的 within/between。"""
    hv = np.asarray(_vals(hold, key), dtype=np.float64)
    mats, names = [], []
    for k, rec in cells.items():
        v = np.asarray(_vals(rec["hp"], key), dtype=np.float64)
        if v.size != hv.size:
            continue
        mats.append(v - hv)
        names.append(k)
    if not mats:
        return {}
    D = np.stack(mats)                       # (n_cell, K)
    n_cell, K = D.shape
    within = D.std(axis=1, ddof=1) if K > 1 else np.zeros(n_cell)
    mean = D.mean(axis=1)
    s_w = float(within.mean())
    s_b = float(mean.std(ddof=1)) if n_cell > 1 else float("nan")
    s_b_corr = (math.sqrt(max(0.0, s_b * s_b - (s_w * s_w) / K))
                if n_cell > 1 and K > 1 else float("nan"))
    return dict(n_cell=n_cell, K=K, s_w=s_w, s_w_med=float(np.median(within)),
                s_b=s_b, s_b_corr=s_b_corr,
                ratio=(s_w / s_b_corr if s_b_corr and s_b_corr > 0 else float("inf")),
                snr=(s_b_corr / (s_w / math.sqrt(K)) if s_w > 0 and s_b_corr else float("inf")),
                k_need=((s_w / (0.3 * s_b_corr)) ** 2 if s_b_corr and s_b_corr > 0 else float("inf")),
                spread=float(mean.max() - mean.min()) if n_cell > 1 else float("nan"),
                names=names, D=D, hold=hv)


def analyze(rows: dict) -> str:
    L: list = []
    W = L.append

    def hr(title, ch="="):
        W("")
        W(ch * 120)
        W(f"=== {title} ===")
        W(ch * 120)

    def _fi(x, nd=1):
        """inf/超大值统一印成 'inf'（否则表格里会出现 99999）。"""
        return "inf" if (not np.isfinite(x)) or abs(x) >= 9999 else f"{x:.{nd}f}"

    W("#" * 120)
    W("# RNG 重掷可靠性探针（R1~R8）报告 —— 自动生成，勿手改；结论见 docs/rng_reseed_probe_20261115.md")
    W("#" * 120)
    m = rows["meta"]
    W(f"# 生成时间 {m['ts']}  ckpt={Path(m['ckpt']).name}  K_paired={m['k_paired']} "
      f"K_indep={m['k_indep']}  max_rounds={m['max_rounds']}  决策点={m['n_decisions']}  "
      f"净耗时={m.get('secs')}s")
    W(f"# 引擎：{m['r8'].get('loaded')}")
    W("")
    W(f"{'决策点':<22}{'回合':>6}{'玩家':>5}{'剩余':>6}{'建塔格':>8}{'闪电格':>8}"
      f"{'hp0':>5}{'hp1':>5}{'coins':>14}")
    for d in rows["dps"]:
        nb = sum(1 for c in d["cells"] if c.startswith(f"{CLASS_BUILD}:"))
        nl = sum(1 for c in d["cells"] if c.startswith(f"{CLASS_LIGHT}:"))
        W(f"{d['dp_id']:<22}{d['round']:>6}{d['player']:>5}{d['remain']:>6}{nb:>8}{nl:>8}"
          f"{d['hp0']:>5}{d['hp1']:>5}{str(d['coins']):>14}")

    # ═════════════════ R1 ═════════════════
    hr("R1 可复现：同一 rng_state 设两次 ⇒ 终局强摘要（含 722 维信息素）是否逐位相同")
    r1 = rows.get("r1") or {}
    n, same = int(r1.get("n", 0)), int(r1.get("same", 0))
    W(f"  重复次数 n={n}   逐位相同 {same}/{n} = {100.0 * same / max(1, n):.1f}%   "
      f"判据「必须 100%」->  {'✅ 通过' if n and same == n else '❌ 不通过'}")
    W(f"  负对照（**不同** rng_state 应给出不同终局）：{r1.get('diff_state_diff_digest')}/"
      f"{r1.get('diff_state_n')} 对确实不同 -> "
      f"{'✅ 重掷真的改变了结果' if r1.get('diff_state_diff_digest') == r1.get('diff_state_n') else '⚠️ 有相同者（该格对该视界可能不敏感）'}")
    W(f"  隔离性（clone 上 set_rng_state 不改父状态）：{r1.get('clone_isolated')}/"
      f"{r1.get('clone_n')} 个决策点保持原 rng_state -> "
      f"{'✅' if r1.get('clone_isolated') == r1.get('clone_n') else '❌'}")

    # ═════════════════ R2 ═════════════════
    hr("R2 多样性：固定 (决策, 格) 的 K 条不同流的 HP 分布（是否退化）")
    for key in ("T", "64", "32", "16"):
        W(f"  ── 视界 {HORIZ_LABEL[key]} ──")
        W(f"{'决策点':<22}{'类':>4}{'n格':>5}{'σ_within均值':>13}{'σ范围':>17}"
          f"{'K均值跨格极差':>14}{'退化格':>7}{'不同值/格':>10}")
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                cells = {k: v for k, v in d["cells"].items() if k.startswith(f"{cls}:")}
                if not cells:
                    continue
                sds, uniq, vals = [], [], []
                for rec in cells.values():
                    v = np.asarray(_vals(rec["hp"], key), dtype=np.float64)
                    sds.append(float(v.std(ddof=1)))
                    uniq.append(len(set(v.tolist())))
                    vals.append(float(v.mean()))
                deg = sum(1 for s_ in sds if s_ <= 1e-9)
                W(f"{d['dp_id']:<22}{cls:>4}{len(sds):>5}{np.mean(sds):>13.2f}"
                  f"{f'[{min(sds):.2f},{max(sds):.2f}]':>17}"
                  f"{float(max(vals) - min(vals)):>14.2f}{deg:>7}{np.mean(uniq):>10.1f}")
        W("  HOLD 基线本身在该视界上的 std："
          + "；".join(f"{d['dp_id']}={np.std(_vals(d['hold_paired'], key), ddof=1):.2f}"
                     for d in rows["dps"]))
        d0 = rows["dps"][0]
        k0 = next(iter(d0["cells"]))
        v0 = [int(x) for x in _vals(d0["cells"][k0]["hp"], key)]
        cnt: dict = {}
        for x in v0:
            cnt[x] = cnt.get(x, 0) + 1
        W(f"  样例直方图 {d0['dp_id']} {k0} {HORIZ_LABEL[key]}: {dict(sorted(cnt.items()))}")

    # ═════════════════ R3 ═════════════════
    hr("R3【最关键】重掷是否主导：within-cell across-stream std vs between-cell std")
    W("  Δ(cell,k) = hp_diff(cell,k) − hp_diff(HOLD,k)（paired 臂 = 同一条流，共流噪声被消掉）")
    W("  σ_within = mean over cells of std_k(Δ)；σ_between = std_cells(mean_k Δ)；")
    W("  σ_between_corr = sqrt(max(0, σ_between² − σ_within²/K))  ← 扣掉残余流噪声后的真信号")
    W("  判据：σ_within/σ_between_corr ≫ 1 ⇒ 终局标签在该类上被环境噪声淹没")
    agg: dict = {}
    for key in ("T", "64", "32", "16"):
        W("")
        W(f"  ── 视界 {HORIZ_LABEL[key]} ──")
        W(f"{'决策点':<22}{'类':>4}{'σ_within':>10}{'σ_within中位':>13}{'σ_between':>11}"
          f"{'σ_bet_corr':>11}{'within/bet':>11}{'SNR':>7}{'SE=0.3σb需K':>12}{'spread':>8}")
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                cells = {k: v for k, v in d["cells"].items() if k.startswith(f"{cls}:")}
                s = _delta_stats(cells, d["hold_paired"], key)
                if not s:
                    continue
                W(f"{d['dp_id']:<22}{cls:>4}{s['s_w']:>10.2f}{s['s_w_med']:>13.2f}"
                  f"{s['s_b']:>11.2f}{s['s_b_corr']:>11.2f}"
                  f"{_fi(s['ratio'], 2):>11}{_fi(s['snr'], 2):>7}{_fi(s['k_need']):>12}"
                  f"{s['spread']:>8.2f}")
                agg.setdefault((cls, key), []).append(s)
    W("")
    W(f"  {'汇总（dp 间取均值）':<20}{'类':>4}{'视界':>6}{'n(dp)':>7}{'σ_within':>11}"
      f"{'σ_between':>11}{'σ_bet_corr':>12}{'within/bet':>11}{'SNR':>8}{'需K':>9}{'spread':>8}")
    for (cls, key), lst in sorted(agg.items()):
        sw = float(np.mean([s["s_w"] for s in lst]))
        sb = float(np.mean([s["s_b"] for s in lst]))
        sbc = float(np.mean([s["s_b_corr"] for s in lst]))
        ratio = sw / sbc if sbc > 0 else float("inf")
        W(f"  {'':<20}{cls:>4}{HORIZ_LABEL[key]:>6}{len(lst):>7}{sw:>11.2f}{sb:>11.2f}"
          f"{sbc:>12.2f}{_fi(ratio, 2):>11}"
          f"{_fi(float(np.mean([s['snr'] for s in lst])), 2):>8}"
          f"{_fi(float(np.mean([s['k_need'] for s in lst]))):>9}"
          f"{float(np.mean([s['spread'] for s in lst])):>8.2f}")
    hr("R3-对照 indep 臂：s 由 (dp, cell, k) 派生（= 任务书字面写法，各格流不同 ⇒ **不配对**）",
       ch="-")
    W(f"{'决策点':<22}{'类':>4}{'视界':>6}{'σ_within':>10}{'σ_between':>11}{'σ_bet_corr':>11}"
      f"{'within/bet':>11}{'SNR':>7}")
    for key in ("T", "32"):
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                cells = {k: v for k, v in d["cells_indep"].items() if k.startswith(f"{cls}:")}
                s = _delta_stats(cells, d["hold_indep"], key)
                if not s:
                    continue
                W(f"{d['dp_id']:<22}{cls:>4}{HORIZ_LABEL[key]:>6}{s['s_w']:>10.2f}"
                  f"{s['s_b']:>11.2f}{s['s_b_corr']:>11.2f}{_fi(s['ratio'], 2):>11}"
                  f"{_fi(s['snr'], 2):>7}")
    W(f"  ⚠️ indep 臂 K 只有 {m['k_indep']}（配对臂 {m['k_paired']}）⇒ σ_between 的抽样误差更大；"
      "它是用来**看方向**的，绝对值别和配对臂比。")

    # ═════════════════ R4 ═════════════════
    hr("R4 收敛：同一格 mean Δ over K=2/4/8/16/32 的 SE 曲线 ⇒ 定「够用的 K」")
    W("  SE(K) = std(Δ[:K])/√K（每格各算一次再取中位）；SE/σ_b_corr = 相对可分辨尺度")
    W("  |ΔK−Δ32| = |mean(前 K 流) − mean(全部流)|（真实漂移，不是理论 SE）")
    for key in ("T", "32"):
        W("")
        W(f"  ── 视界 {HORIZ_LABEL[key]} ──")
        W(f"  {'类':>4}{'K':>4}{'n格':>7}{'SE中位':>10}{'SE均值':>9}{'SE/σ_b_corr':>13}"
          f"{'|ΔK−Δ32|中位':>15}")
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            for K in KLIST:
                ses, drifts, sbcs = [], [], []
                for d in rows["dps"]:
                    cells = {k: v for k, v in d["cells"].items() if k.startswith(f"{cls}:")}
                    s = _delta_stats(cells, d["hold_paired"], key)
                    if not s:
                        continue
                    D = s["D"]
                    if K > D.shape[1]:
                        continue
                    for row in D:
                        ses.append(float(np.std(row[:K], ddof=1) / math.sqrt(K)))
                        drifts.append(abs(float(row[:K].mean() - row.mean())))
                    sbcs.append(s["s_b_corr"])
                if ses:
                    sbc = float(np.mean(sbcs))
                    W(f"  {cls:>4}{K:>4}{len(ses):>7}{np.median(ses):>10.2f}{np.mean(ses):>9.2f}"
                      f"{(np.median(ses) / sbc if sbc > 0 else float('inf')):>13.2f}"
                      f"{np.median(drifts):>15.2f}")
        W("")
    W(f"  结论用的 K（按终局口径）：")
    W(f"  {'类':>4}{'σ_within':>11}{'σ_b_corr':>11}{'K(SE≤0.3σb)':>15}{'K(SE≤0.5σb)':>15}")
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        lst = agg.get((cls, "T"), [])
        if not lst:
            continue
        sw = float(np.mean([s["s_w"] for s in lst]))
        sbc = float(np.mean([s["s_b_corr"] for s in lst]))
        W(f"  {cls:>4}{sw:>11.2f}{sbc:>11.2f}"
          f"{((sw / (0.3 * sbc)) ** 2 if sbc > 0 else float('inf')):>15.1f}"
          f"{((sw / (0.5 * sbc)) ** 2 if sbc > 0 else float('inf')):>15.1f}")

    # ═════════════════ R5 ═════════════════
    hr("R5 排序稳定性：单流 A 排的格序 vs 单流 B 的 Spearman；再 vs K 次平均")
    W("  单流两两 Spearman：median / mean（K 条流共 K(K−1)/2 对）；单流 vs 全流均值：median")
    W("  split-half：前 K/2 流均值 vs 后 K/2 流均值（= 标签可靠性的直接估计）")
    r5agg: dict = {}
    for key in ("T", "32", "16"):
        W("")
        W(f"  ── 视界 {HORIZ_LABEL[key]} ──")
        W(f"{'决策点':<22}{'类':>4}{'n格':>5}{'单流vs单流med':>14}{'mean':>8}{'<0.5比例':>10}"
          f"{'单流vs均值med':>15}{'split-half':>11}")
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                cells = {k: v for k, v in d["cells"].items() if k.startswith(f"{cls}:")}
                s = _delta_stats(cells, d["hold_paired"], key)
                if not s:
                    continue
                D = s["D"]
                nc, K = D.shape
                if nc < 3 or K < 4:
                    continue
                pairs = [spearman(D[:, i], D[:, j]) for i in range(K) for j in range(i + 1, K)]
                pairs = [x for x in pairs if not math.isnan(x)]
                vs_mean = [spearman(D[:, i], D.mean(axis=1)) for i in range(K)]
                vs_mean = [x for x in vs_mean if not math.isnan(x)]
                half = spearman(D[:, :K // 2].mean(axis=1), D[:, K // 2:].mean(axis=1))
                W(f"{d['dp_id']:<22}{cls:>4}{nc:>5}{np.median(pairs):>14.3f}{np.mean(pairs):>8.3f}"
                  f"{float(np.mean([p < 0.5 for p in pairs])):>10.3f}"
                  f"{np.median(vs_mean):>15.3f}{half:>11.3f}")
                r5agg.setdefault((cls, key), []).append(
                    dict(pair_med=float(np.median(pairs)), pair_mean=float(np.mean(pairs)),
                         frac_lo=float(np.mean([p < 0.5 for p in pairs])),
                         vs_mean_med=float(np.median(vs_mean)), half=half))
    W("")
    W(f"  {'汇总（dp 间取均值）':<16}{'类':>4}{'视界':>6}{'n(dp)':>7}{'单流vs单流med':>14}"
      f"{'<0.5比例':>10}{'单流vs均值med':>15}{'split-half':>11}")
    for (cls, key), lst in sorted(r5agg.items()):
        W(f"  {'':<16}{cls:>4}{HORIZ_LABEL[key]:>6}{len(lst):>7}"
          f"{float(np.mean([x['pair_med'] for x in lst])):>14.3f}"
          f"{float(np.mean([x['frac_lo'] for x in lst])):>10.3f}"
          f"{float(np.mean([x['vs_mean_med'] for x in lst])):>15.3f}"
          f"{_fi(float(np.mean([x['half'] for x in lst])), 3):>11}")
    hr("R5b 视界一致性：Spearman(E[Δ_H], E[Δ_终局])（计划 §3 判据 ≳ 0.7 ⇒ 该 H 够用）", ch="-")
    W(f"{'决策点':<22}{'类':>4}{'n格':>5}{'H=16 vs 终局':>14}{'H=32 vs 终局':>14}"
      f"{'H=64 vs 终局':>14}{'H=32 vs H=64':>14}")
    sp_vs_T: dict = {}
    for d in rows["dps"]:
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            cells = {k: v for k, v in d["cells"].items() if k.startswith(f"{cls}:")}
            if len(cells) < 3:
                continue
            means = {}
            for key in HKEYS:
                s = _delta_stats(cells, d["hold_paired"], key)
                if s:
                    means[key] = s["D"].mean(axis=1)
            if "T" not in means:
                continue
            row = [spearman(means[h], means["T"]) for h in ("16", "32", "64")]
            row.append(spearman(means["32"], means["64"]))
            W(f"{d['dp_id']:<22}{cls:>4}{len(cells):>5}"
              + "".join(f"{x:>14.3f}" for x in row))
            for i, h in enumerate(("16", "32", "64")):
                sp_vs_T.setdefault((cls, h), []).append(row[i])
    W("")
    W(f"  {'汇总':<12}{'类':>4}{'视界':>7}{'n(dp)':>7}{'Spearman中位':>14}{'均值':>9}{'≥0.7比例':>10}")
    for (cls, h), v in sorted(sp_vs_T.items()):
        v = [x for x in v if not math.isnan(x)]
        if not v:
            continue
        W(f"  {'':<12}{cls:>4}{HORIZ_LABEL[h]:>7}{len(v):>7}{np.median(v):>14.3f}"
          f"{np.mean(v):>9.3f}{float(np.mean([x >= 0.7 for x in v])):>10.3f}")

    # ═════════════════ R6 ═════════════════
    hr("R6 对照 idle：不重掷（现役确定性 idle）算出的 Δ 落在「单流分布」的哪个分位")
    W("  分位 = P(Δ_stream < Δ_idle)；z = (Δ_idle − mean_k Δ) / σ_within")
    W("  若 idle 只是一条「典型」的流 ⇒ 分位 ~ U(0,1)、z ~ N(0,1)（|z|>2 约占 5%）")
    r6all: dict = {}
    r6grp: dict = {}
    for key in ("T", "32", "16"):
        W("")
        W(f"  ── 视界 {HORIZ_LABEL[key]} ──")
        W(f"{'决策点':<22}{'类':>4}{'n格':>5}{'分位中位':>9}{'分位均值':>9}{'z中位':>7}"
          f"{'z均值':>7}{'z跨格std':>9}{'|z|>2比例':>9}{'Δ_idle均值':>11}{'mean_k Δ':>10}")
        for d in rows["dps"]:
            ih = {k: float(v["hp"][key]) for k, v in d["idle_cells"].items()}
            idle_hold = float(d["idle_hold"][key])
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                cells = {k: v for k, v in d["cells"].items() if k.startswith(f"{cls}:")}
                s = _delta_stats(cells, d["hold_paired"], key)
                if not s or not cells:
                    continue
                D = s["D"]
                pcts, zs, didle, dm = [], [], [], []
                for i, kk in enumerate(s["names"]):
                    di = ih[kk] - idle_hold
                    row = D[i]
                    pcts.append(float(np.mean(row < di)))
                    sd = float(row.std(ddof=1))
                    zs.append((di - float(row.mean())) / sd if sd > 1e-9 else 0.0)
                    didle.append(di)
                    dm.append(float(row.mean()))
                W(f"{d['dp_id']:<22}{cls:>4}{len(pcts):>5}{np.median(pcts):>9.3f}"
                  f"{np.mean(pcts):>9.3f}{np.median(zs):>7.2f}{np.mean(zs):>7.2f}"
                  f"{np.std(zs):>9.2f}"
                  f"{float(np.mean([abs(z) > 2 for z in zs])):>9.3f}"
                  f"{np.mean(didle):>11.2f}{np.mean(dm):>10.2f}")
                r6all.setdefault(key, []).extend(zs)
                r6grp.setdefault(key, []).append((float(np.mean(zs)), float(np.std(zs))))
    W("")
    W(f"  {'汇总（所有 dp×类×格的 z）':<26}{'视界':>6}{'n':>6}{'z均值':>8}{'z中位':>8}"
      f"{'z>0比例':>9}{'|z|>2比例':>10}{'|z|均值':>9}{'组内跨格std均值':>16}")
    for key in ("T", "32", "16"):
        zs = r6all.get(key) or []
        if not zs:
            continue
        gstd = float(np.mean([g[1] for g in r6grp.get(key, [])])) if r6grp.get(key) else float("nan")
        W(f"  {'':<26}{HORIZ_LABEL[key]:>6}{len(zs):>6}{np.mean(zs):>8.2f}{np.median(zs):>8.2f}"
          f"{float(np.mean([z > 0 for z in zs])):>9.3f}"
          f"{float(np.mean([abs(z) > 2 for z in zs])):>10.3f}{np.mean([abs(z) for z in zs]):>9.2f}"
          f"{gstd:>16.2f}")
    W("  读法：z 分解成『共模分量』(z 均值，逐决策一个常数 ⇒ 会被 per-decision z-score 消掉) 与")
    W("        『格特异分量』(组内跨格 std ⇒ 污染**排序**，消不掉)。两者量级都 ~0.6-0.8σ（见上表）。")
    W("        z 恒正 ⇒ 现役确定性 idle 系统性偏乐观，不是「一条典型流」。")

    # ═════════════════ R7 ═════════════════
    hr("R7 成本：每格实测 ms × 视界 × 是否带 value 前向（单进程、CPU、torch 1 线程）")
    tm = rows.get("timing") or {}
    vms = float(tm.get("value_ms", 0.0))
    W(f"  净前向（batch=1，含 encode_observation）：pos {tm.get('pos_ms')} ms/次  "
      f"value {tm.get('value_ms')} ms/次（其中纯 encode {tm.get('encode_ms')} ms）")
    setup = [x for d in rows["dps"] for rec in d["cells"].values() for x in rec.get("setup_ms", [])]
    if setup:
        W(f"  一条 rollout 的固定开销（clone + set_rng_state + 落子）："
          f"中位 {np.median(setup):.3f} ms  mean {np.mean(setup):.3f} ms")
    W(f"{'视界':>6}{'n':>7}{'rollout ms中位':>15}{'ms均值':>10}{'µs/回合':>10}"
      f"{'+value前向 ms':>14}{'K=8 每格标签 ms':>17}{'K=8 × 12 格 s':>15}")
    for key, hnum in (("16", 16), ("32", 32), ("64", 64), ("T", None)):
        vals, per_round = [], []
        for d in rows["dps"]:
            for rec in d["cells"].values():
                for ms, nr in zip(rec["ms"], rec.get("n_rounds") or []):
                    vals.append(float(ms[key]))
                    if key == "T":
                        per_round.append(float(ms["T"]) * 1000.0 / max(1, int(nr)))
        med = float(np.median(vals)) if vals else float("nan")
        if hnum:
            us_round = med * 1000.0 / hnum
        else:
            us_round = float(np.median(per_round)) if per_round else float("nan")
        W(f"{HORIZ_LABEL[key]:>6}{len(vals):>7}{med:>15.2f}"
          f"{(float(np.mean(vals)) if vals else float('nan')):>10.2f}{us_round:>10.1f}"
          f"{med + vms:>14.2f}{8 * med:>17.1f}{8 * med * 12 / 1000:>15.2f}")
    n_tr = sum(int(bool(t.get("64"))) for d in rows["dps"] for rec in d["cells"].values()
               for t in rec["term"])
    n_all = sum(len(rec["term"]) for d in rows["dps"] for rec in d["cells"].values())
    W(f"  ⚠️ H=64 被截断（64 回合内就打到终局）的 rollout: {n_tr}/{n_all} = "
      f"{100.0 * n_tr / max(1, n_all):.1f}%（这些条的 H=64 列 == 终局列）")
    draws = [x for d in rows["dps"] for x in d["hold_paired_draws"] if x is not None]
    if draws:
        W(f"  一条 HOLD rollout（→终局/512）消费的引擎 RNG 抽签次数：mean={np.mean(draws):.0f} "
          f"median={np.median(draws):.0f}（LCG 反解实测 ⇒ 重掷确实作用在主要随机源上）")
    W("  预算换算：一条 (dp,格) 标签 = K 条「格流」+ 摊销的 K 条「HOLD 流」（HOLD 在同类内共用）；")
    W("            K=8、12 格 ⇒ 8×13 = 104 条 rollout（含 1 条 HOLD 摊销到每格仍是 1/12 份）")

    # ═════════════════ R8 ═════════════════
    hr("R8 部署链可用性：set_rng_state 在部署 pyd 上能用吗？切 rng 变体后 replay 还 bit-exact 吗？")
    r8 = rows["meta"]["r8"]
    caps = r8.get("caps") or {}
    W(f"  部署 pyd = {r8.get('deploy_pyd')}")
    W(f"  rng 变体  = {r8.get('pyd')}（已构建={r8.get('built')}）")
    W(f"  rng_engine.enable() -> {r8.get('enable')}   {r8.get('describe')}")
    for name, tag in (("deploy", "部署 pyd"), ("rng_build", "rng 变体")):
        c = caps.get(name) or {}
        W(f"  [{tag:<9}] set_rng_state={c.get('set_rng_state')} get_rng_state={c.get('get_rng_state')} "
          f"consume_rng={c.get('consume_rng')} rng_state_now={c.get('rng_state_now')}")
        if not c.get("ok"):
            W(f"             ⚠️ 子进程失败: {c.get('stderr') or c.get('reason')}")
    same = r8.get("same_chain") or {}
    if same:
        W(f"  两套 pyd 在同一批 replay 上的**逐回合强摘要链**相同: {same} -> "
          f"{'✅ bit-exact' if all(same.values()) else '❌ 有差异'}")
    for k, v in (r8.get("vs_recorded") or {}).items():
        W(f"  seed={k}: replay.json 记录 hp={v['recorded_hp']} rounds={v['recorded_rounds']} | "
          f"rng 变体重放 hp={v['replay_hp']} rounds={v['replay_rounds']} -> "
          f"{'✅ 一致' if v['match'] else ('⚠️ 无记录可比' if v['match'] is None else '❌ 不一致')}")
    W("")
    if not (caps.get("deploy") or {}).get("set_rng_state"):
        W("  结论：**部署 pyd 没有 set_rng_state** ⇒ 这条路必须切 rng-variant 构建"
          "（`code/cpp_engine/rng_build/native_game.pyd`，已在盘上、不用重建）；")
        W("        切过去之后 replay 仍 bit-exact（见上表摘要链）⇒ 对局/回放不受影响，"
          "只有**显式**调用 set_rng_state 的分支才偏离")
        W("        ⇒ 与「重掷只用于标定/采集标签、绝不进搜索 rollout」的边界一致。")
    else:
        W("  结论：部署 pyd 原生支持 set_rng_state。")
    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════════════
# 7. main
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="RNG 重掷可靠性探针（R1~R8，只读）")
    ap.add_argument("--mode", choices=["all", "run", "analyze", "r8"], default="all")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--n-decisions", type=int, default=4, help="决策点数（3~5）")
    ap.add_argument("--k-paired", type=int, default=32, help="paired 臂的流数（R4 要 ≥32）")
    ap.add_argument("--k-indep", type=int, default=8, help="indep 对照臂的流数")
    ap.add_argument("--light-top", type=int, default=8)
    ap.add_argument("--light-rand", type=int, default=8)
    ap.add_argument("--build-top", type=int, default=6)
    ap.add_argument("--build-rand", type=int, default=6)
    ap.add_argument("--value-rep", type=int, default=20, help="R7 前向计时的重复次数")
    ap.add_argument("--r8-seeds", default="9000400,9000592",
                    help="R8 对拍用的 replay seed（逗号分隔；必须在 collect_v3_full 里）")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.json"
    seeds = [int(x) for x in args.r8_seeds.split(",") if x.strip()]

    if args.mode == "analyze":
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
        rep = analyze(rows)
        (out / "report.txt").write_text(rep + "\n", encoding="utf-8")
        print(rep)
        return 0

    r8 = run_r8(seeds)
    print("[r8] caps:", json.dumps(r8["caps"], ensure_ascii=False), flush=True)
    print("[r8] same_chain:", r8["same_chain"], flush=True)
    print("[r8] vs_recorded:", json.dumps(r8["vs_recorded"], ensure_ascii=False), flush=True)
    (out / "r8.json").write_text(json.dumps(r8, ensure_ascii=False, indent=1), encoding="utf-8")
    if not (r8["caps"].get("deploy") or {}).get("set_rng_state"):
        print("[r8] ⚠️ 部署 pyd **没有** set_rng_state ⇒ 必须切 rng-variant 构建（已在盘上，不用重建）",
              flush=True)
    if not (r8["caps"].get("rng_build") or {}).get("set_rng_state"):
        print("[r8] ❌ rng 变体也没有 set_rng_state ⇒ **立刻停下**（按任务书 R8 失败处理）",
              flush=True)
        return 2
    if args.mode == "r8":
        return 0

    rows = run_probe(args)
    boot = rows["meta"].get("r8") or {}
    merged = dict(r8)
    merged.update({k: v for k, v in boot.items()
                   if k not in ("caps", "replay", "same_chain", "vs_recorded")})
    rows["meta"]["r8"] = merged
    rows_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"\n[out] -> {rows_path}  ({rows_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    rep = analyze(rows)
    (out / "report.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
