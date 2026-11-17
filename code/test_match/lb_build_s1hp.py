# -*- coding: utf-8 -*-
"""**`bs1hp<H>` / `bs1hp<H>K<K>` 臂**：建塔落点 = **决策时现算的单流 clone rollout Δhp_us@H**。

补的缺口（`docs/plan_build_s1hp_20261117.md`）：闪电那边**同一个标签**下「训练成网 = 32.8%（输）」
vs「决策时现算 Δhp = 75.0%（大胜）」（`docs/lightning_s1hp_vs_rule_20261117.md`）；
建塔那边只测过训练成网那一支（`e3 vs rule` = 41.0%、Δhp −1.24，
`docs/build_landing_ab_20261117.md`），**现算 Δhp 这一支从来没测过**。

一拍 `choose_cell(state, player, cells)`：

  1. **候选** = **全部合法建塔格**（~31.7 个，`topk=0` 不预筛）。
     ⚠️ `light_s1hp` 那条"半径 3 内敌蚁数 top-K 预筛"是**为闪电设计的**（271 个候选必须砍），
     建塔只有 ~31.7 个 ⇒ 默认不预筛；`topk>0` 只留作消融口（那时预筛顺序 ≠ 规则臂的战略序）。
  2. **每个偏移 k**：`HOLD 基线` = `clone → 双方 idle 推进 H → hp_us`；
     逐候选 `clone → apply(BUILD_TOWER=11, x, y) → 双方 idle 推进 H → hp_us(x,y)`；
     `Δ_k(x,y) = hp_us(x,y) − hp_us(HOLD)`（**同一个 clone 起点 ⇒ CRN 配对，不重掷**）。
  3. **K 条偏移平均**：`Δ(x,y) = mean_k Δ_k(x,y)`。K=1 时它逐位等于闪电 `s1hp` 的口径。
  4. 把 Δ 灌回 `(19,19)` 分数表（非合法格 = `-inf`），**调与其它建塔臂同一个
     `lb_lightning_common.pick_best_cell`** ⇒ 取最大、**并列按 (x,y) 字典序**。

## K>1 的 RNG 偏移（**只在打分路径**，`docs/engine_rng_survey.md:441-443`）

`Δ` 是"给定 RNG 流下的未来"，单流估计的 `σ_within ≈ 1.42 HP`（建塔，
`docs/posnet_rng_train_20261115.md` §），而格间真信号 `σ_between ≈ 0.30 HP`
⇒ **单流 SNR ≈ 0.21，argmax 基本被噪声决定**。K>1 的做法 = 对 K 条 RNG 偏移取平均（降方差）：

* 偏移从 `blake2b(seed | serial | cell | k)` 派生到 48 bit（`derive_rng_state`），
  `serial = round_index*2 + player`（同一决策点稳定、可复跑）；
* `cell = "-"`（**跨候选共享**）⇒ 这就是 `docs/engine_rng_survey.md` §5.2 的 **CRN 配对**：
  同一个偏移下比较"落这格 vs 落那格"，共模噪声抵消；**每格专属流只留作消融口**
  （`cell=(x,y)`），因为"K 条偏移平均"的本意就是平均掉**同一条**偏移上的运气。
* 只有 `state.clone()` 的副本会 `set_rng_state` ⇒ 主对局 RNG 流零污染
  （`--verify` 里用"决策回放对拍"正面断言：主状态的 `rng_state` 序列逐回合不变）。

⚠️ K>1 的估计是**被平滑过**的（`docs/engine_rng_survey.md` §5.4）：它答的是
"在这个格上平均而言会不会更好"，不是"这个 seed 下会发生什么"。**能部署的是 K=1**；
K>1 只用来回答"单流噪声是不是致命"这个诊断问题。

⚠️ 分数**短视且有偏**：只数「H 回合内我方基地少掉的血」，完全忽略 H 回合之后才到账的收益
（塔存活/经济/危险区封锁），也忽略"落子花掉的金币"的长期机会成本
（不过 HOLD 项对同决策点所有候选是同一常数，在 argmax 里**抵消**——
`σ_between(Δ) ≡ σ_between(hp)`，见 `docs/rng_reseed_probe_20261115.md:107-108`；
保留 HOLD 基线只是为了报出 Δ 的绝对值）。

用法：
    python code/test_match/lb_build_s1hp.py --seed=42000 --round=30 --h=32 --k=1
    python code/test_match/lb_build_s1hp.py --verify          # ①② 两个自检
    python code/test_match/lb_build_s1hp.py --verify --pyd=rng  # 引擎等价性（另一侧）
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # 让 `import lb_build_common` 生效
import lb_build_common as C                                    # noqa: E402

# **单一实现**：rollout 循环与预筛网格都来自 `my_ai/az_intent/light_s1hp.py`（部署搜索共用），
# 本文件只加「落哪个 op」「要不要多偏移平均」两件事。
from my_ai.az_intent.light_s1hp import (                        # noqa: E402
    enemy_count_grid,
    rollout_hp_us,
    rollout_hp_us_after,
)

H_DEFAULT = int(os.environ.get("AZAI_BS1HP_H", "32"))
K_DEFAULT = int(os.environ.get("AZAI_BS1HP_K", "1"))
# 0 = **不预筛**（全部合法建塔格；建塔只有 ~31.7 个候选，不需要砍）
TOPK_DEFAULT = int(os.environ.get("AZAI_BS1HP_TOPK", "0"))

MASK48 = (1 << 48) - 1


def arm_name(horizon: int, n_off: int = 1, cells_mode: str = "all") -> str:
    """`bs1hp32`（K=1）/ `bs1hp32K8`（K=8）/ `bs1hp32sel12`（训练语料那 12 格）。"""
    return (f"bs1hp{int(horizon)}" + (f"K{int(n_off)}" if int(n_off) > 1 else "")
            + ("sel12" if str(cells_mode) == "train12" else ""))


DESC = ("clone → apply(11,x,y) → 双方 idle 推进 H 回合 → hp_us，减 HOLD 基线（同起点 CRN）；"
        "候选 = 全部合法建塔格；并列按 (x,y) 字典序")


# ══════════════════════════════════════════════════════════════════════════
# ① RNG 偏移派生（**只在打分路径**；`docs/engine_rng_survey.md:441-443`）
# ══════════════════════════════════════════════════════════════════════════
def derive_rng_state(seed: int, serial: int, k: int, cell=None) -> int:
    """`(seed, 决策点serial, cell, 偏移k)` → 48-bit rng_state（blake2b，确定性可复跑）。

    `cell=None`（默认）⇒ **该决策点的共用流**：同一 k 下所有候选 + HOLD 基线用同一条流
    ⇒ CRN 配对（`docs/engine_rng_survey.md` §5.2）。`cell=(x,y)` ⇒ 该格专属流（只作消融口）。
    与 `code/test_match/probe_rng_reseed.py:125` 的 `derive_rng_state` 同构（key 多了 `seed`）。
    """
    if cell is None:
        tag = "-"
    elif isinstance(cell, str):
        tag = cell
    else:
        tag = f"{int(cell[0])},{int(cell[1])}"
    key = f"{int(seed)}|{int(serial)}|{tag}|{int(k)}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") & MASK48


def make_build_op(x: int, y: int):
    """`Operation(BUILD_TOWER=11, x, y)`（走共享内核，不自己造）。"""
    return C.make_build_op(int(x), int(y))


# ══════════════════════════════════════════════════════════════════════════
# ② 单条 rollout（K=1 时**逐字复用** light_s1hp；K>1 时多一步 set_rng_state）
# ══════════════════════════════════════════════════════════════════════════
def rollout_hp(st, player: int, horizon: int, ops=(), rng_state=None) -> int:
    """`clone → (可选 set_rng_state) → 落 ops → 双方 idle 推进 H → hp_us`。

    `rng_state is None` ⇒ **直接交给 `light_s1hp.rollout_hp_us_after`**（单一实现，不复制循环）；
    只有 K>1 的偏移路径才在本文件里多做一次 `set_rng_state`（**只在 clone 上**）。
    """
    if rng_state is None:
        return int(rollout_hp_us_after(st, player, horizon, ops))
    s = st.clone()
    s._g.set_rng_state(int(rng_state))
    s._cache = {}
    if ops:
        s.apply_operation_list(int(player), list(ops))
    for _ in range(int(horizon)):
        if s.terminal:
            break
        s.advance_round()
    return int(s.bases[int(player)].hp)


# ══════════════════════════════════════════════════════════════════════════
# ③ 候选格
# ══════════════════════════════════════════════════════════════════════════
def candidate_cells(state, player: int, cells, topk: int = TOPK_DEFAULT):
    """候选格有序表 `[(x,y), ...]` + 预筛读数。

    `topk <= 0`（**默认**）⇒ 全部合法格，顺序 = `(x,y)` 字典序（`np.nonzero` 的顺序）；
    `topk > 0` ⇒ 按「半径内敌蚁数降序, x, y」取前 top-K（与 `pick_best_cell` 同序）——
    **只作消融**：建塔的规则臂是战略序，不是敌蚁数，所以这个预筛与 `rule` 的首格无关。
    """
    mask = np.asarray(cells, dtype=bool)
    xs, ys = np.nonzero(mask)
    if xs.size == 0:
        return [], dict(n_legal=0, n_prescreen=0, prescreen=[])
    if int(topk) <= 0:
        cand = [(int(x), int(y)) for x, y in zip(xs, ys)]
        return cand, dict(n_legal=int(xs.size), n_prescreen=int(xs.size), prescreen=list(cand))
    grid = enemy_count_grid(state, player)
    order = np.lexsort((ys, xs, -grid[xs, ys]))
    k = min(int(topk), order.size)
    cand = [(int(xs[i]), int(ys[i])) for i in order[:k]]
    return cand, dict(n_legal=int(xs.size), n_prescreen=int(k), prescreen=cand)


# ══════════════════════════════════════════════════════════════════════════
# ④ 打分本体
# ══════════════════════════════════════════════════════════════════════════
def score_cells_bs1hp_with_meta(state, player: int, cells, horizon: int = H_DEFAULT,
                                topk: int = TOPK_DEFAULT, n_off: int = 1,
                                seed: int = 0, serial: int | None = None):
    """逐格 `Δhp_us` 打分（建塔版，带体检读数）。

    返回 `(scores, meta)`：

    * `scores`：`{(x,y): float(Δ)}`，**只含** `can_apply` 通过的候选，插入顺序 = 候选顺序；
    * `meta`：`dict(h=, n_off=, topk=, n_legal=, n_prescreen=, n_scored=, apply_fail=,
      hold_hp=, deltas=[...], prescreen=[...], cells_empty=, t_pre_ms=, t_roll_ms=,
      rng_used=, n_rollout=)`

    ⚠️ 主状态一个字节都不动：只有 `state.clone()` 的副本被 `apply/advance/set_rng_state`。
    """
    player = int(player)
    horizon = int(horizon)
    n_off = max(1, int(n_off))
    serial = (int(state.round_index) * 2 + player) if serial is None else int(serial)
    t0 = time.perf_counter()

    cand, pre = candidate_cells(state, player, cells, topk)
    meta = dict(h=horizon, n_off=n_off, topk=int(topk), n_legal=int(pre["n_legal"]),
                n_prescreen=int(pre["n_prescreen"]), n_scored=0, apply_fail=0,
                hold_hp=0.0, deltas=[], prescreen=list(pre["prescreen"]),
                cells_empty=bool(not cand), t_pre_ms=0.0, t_roll_ms=0.0,
                rng_used=bool(n_off > 1), serial=int(serial), n_rollout=0)
    if not cand:
        meta["t_pre_ms"] = (time.perf_counter() - t0) * 1000.0
        return {}, meta
    meta["t_pre_ms"] = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    rngs = [None] * n_off if n_off == 1 else [
        derive_rng_state(seed, serial, k, None) for k in range(n_off)]
    # ── HOLD 基线（每个偏移一条；与候选**同一条流** ⇒ CRN）
    holds = [rollout_hp(state, player, horizon, (), rs) for rs in rngs]
    meta["n_rollout"] += n_off
    meta["hold_hp"] = float(np.mean(holds))

    scores: dict = {}
    for (x, y) in cand:
        op = make_build_op(x, y)
        # 与 `light_s1hp` 同口径的 dry-run 复核（**在父状态上**做，不下 clone：
        # `can_apply_dry` 不改状态；`legal_cells()` 已经过一遍，这里只是自证 0 拒）
        if not state.can_apply_operation(player, op, []):
            meta["apply_fail"] = int(meta["apply_fail"]) + 1
            continue
        d = 0.0
        for rs, hold in zip(rngs, holds):
            d += float(rollout_hp(state, player, horizon, [op], rs) - hold)
        scores[(x, y)] = d / float(n_off)
        meta["n_rollout"] += n_off
        meta["deltas"].append(scores[(x, y)])
    meta["n_scored"] = int(len(scores))
    meta["t_roll_ms"] = (time.perf_counter() - t1) * 1000.0
    return scores, meta


def score_cells_bs1hp(state, player: int, cells, horizon: int = H_DEFAULT,
                      topk: int = TOPK_DEFAULT, n_off: int = 1,
                      seed: int = 0) -> dict:
    """纯函数版：`{(x,y): Δhp_us}`（单一实现 = `score_cells_bs1hp_with_meta`）。"""
    return score_cells_bs1hp_with_meta(state, player, cells, horizon=horizon, topk=topk,
                                       n_off=n_off, seed=seed)[0]


# ══════════════════════════════════════════════════════════════════════════
# ⑤ 臂本体（一局一个实例 ⇒ 读数可按局归集；K>1 时建实例即开 rng 变体）
# ══════════════════════════════════════════════════════════════════════════
# ── 候选格模式 ─────────────────────────────────────────────────────────────
CELLS_ALL = "all"          # 全部合法格（~31.5 = 己方高地里能建的那些）
CELLS_TRAIN12 = "train12"  # **与训练语料完全相同的 12 格**：4 posnet-top + 8 均匀随机
N_CELLS_TRAIN = 12
N_TOP_TRAIN = 4


def train12_cells(state, player: int, seed: int):
    """跑**采集器自己那份**抽样代码，返回 `([(x,y), ...], meta)`。

    为什么不自己写：`my_ai/az_intent/collect_pos_rng_labels.sample_cells` 就是生成训练语料
    候选格的那一支（`docs/plan_pos_rng_collect_pilot_20261115.md` §3），
    `dp_id = s{seed}r{round}p{player}`、`np.random.default_rng(_seed_of(dp_id))`、
    `n_cells=12, n_top=4`、posnet = 现役 `checkpoints/posnet_A_k5_m32.pt` 的 `action_map[0]`。
    **直接 import，一行都不重写** ⇒ "同样的 12 格"不是靠复述，是靠同一份代码。

    ⚠️ 它内部用 `probe_rng_reseed.legal_cells`（`intent_decoding=False` + 引擎 dry-run）；
    对**类 0** 这与本 harness 的 `lb_build_common.legal_cells`（`intent_decoding=True`）等价
    （`intent_decoding` 只影响超武通道 17-20）——`--verify-sel12` 正面断言两者逐格相同。
    """
    from my_ai.az_intent.collect_pos_rng_labels import _seed_of, sample_cells
    import lb_build_inc as inc                                # 现役 posnet_A_k5_m32

    player = int(player)
    dp_id = f"s{int(seed)}r{int(state.round_index)}p{player}"
    am = np.asarray(inc.action_map(state, player), dtype=np.float32)
    cells, cmeta = sample_cells(state, player, am, N_CELLS_TRAIN, N_TOP_TRAIN,
                                np.random.default_rng(_seed_of(dp_id)), cls=0)
    out = [(int(c["x"]), int(c["y"])) for c in cells]
    meta = dict(dp_id=dp_id, n_legal_sampler=int(cmeta.get("n_legal", 0)),
                n_top=int(cmeta.get("n_top", 0)), n_rand=int(cmeta.get("n_rand", 0)),
                all_cells=bool(cmeta.get("all", False)),
                is_top=[bool(c["is_top"]) for c in cells])
    return out, meta


def _rule_arm():
    """懒加载规则臂（只用来算"与规则首格的重合率"这个诊断，**不参与选格**）。"""
    global _RULE
    if _RULE is None:
        import lb_build_rule as m
        _RULE = m
    return _RULE


_RULE = None


class BuildS1HpArm:
    """`horizon` = H；`n_off` = K 条 RNG 偏移；`topk` = 预筛（`<=0` ⇒ 全部合法格）。

    `cells_mode`：`"all"`（默认，全部合法格）或 `"train12"`（**与训练语料相同的 12 格**，
    见 `train12_cells`；用来把"多流平均"与"格采样"两个混淆变量拆开）。
    """

    def __init__(self, horizon: int = H_DEFAULT, n_off: int = K_DEFAULT,
                 topk: int = TOPK_DEFAULT, seed: int = 0, name: str | None = None,
                 cells_mode: str = CELLS_ALL):
        self.horizon = int(horizon)
        self.n_off = max(1, int(n_off))
        self.topk = int(topk)
        self.seed = int(seed)
        self.cells_mode = str(cells_mode)
        if self.cells_mode not in (CELLS_ALL, CELLS_TRAIN12):
            raise SystemExit(f"未知 cells_mode {self.cells_mode!r}")
        self.NAME = name or arm_name(self.horizon, self.n_off, self.cells_mode)
        self.DESC = DESC
        self.rng_enabled = False
        if self.n_off > 1:
            # ⚠️ 必须在**第一次建局之前**切 rng 变体（否则 set_rng_state 不存在）
            from my_ai.az_intent import rng_engine
            if not rng_engine.enable(verbose=False):
                raise RuntimeError(
                    f"{self.NAME} 需要 rng-variant 引擎（set_rng_state）但切换失败；"
                    f"先跑 python code/cpp_engine/build_rng_variant.py")
            import native_game                       # noqa: F401  —— 现在就加载（命中 rng_build）
            if not hasattr(native_game.NativeGame, "set_rng_state"):
                raise RuntimeError(
                    f"{self.NAME}: 加载到的 native_game 不支持 set_rng_state"
                    f"（{getattr(native_game, '__file__', '?')}）")
            self.rng_pyd = str(getattr(native_game, "__file__", ""))
            self.rng_enabled = True
        self.st = dict(
            n_dec=0, n_empty=0, n_no_score=0, n_scored_cand=0, apply_fail=0,
            n_cells_sum=0, n_same_rule=0, n_tie_max=0, n_tie_all=0, n_pos_best=0,
            d_sum=0.0, d_sqsum=0.0, d_n=0, d_nonzero=0,
            d_min=float("inf"), d_max=float("-inf"), d_best_sum=0.0,
            spread_sum=0.0, n_distinct_sum=0,
            hold_sum=0.0, t_ms=[], t_pre_ms=[], t_roll_ms=[], n_rollout=0,
            # train12 专用：抽样与合法格的对齐情况（0 才是对的口径）
            n_sampled=0, n_drop_illegal=0, n_top_picked=0,
        )

    # ── 统计快照（→ 跨进程回传给驱动）──────────────────────────────────
    def snapshot(self) -> dict:
        s = self.st
        t = np.asarray(s["t_ms"], dtype=np.float64)
        n = int(s["n_dec"])
        dn = int(s["d_n"])
        mean = (s["d_sum"] / dn) if dn else 0.0
        var = max(0.0, (s["d_sqsum"] / dn) - mean * mean) if dn else 0.0
        return dict(
            name=self.NAME, horizon=self.horizon, n_off=self.n_off, topk=self.topk,
            seed=self.seed, rng_used=bool(self.rng_enabled),
            cells_mode=str(self.cells_mode),
            n_sampled=int(s["n_sampled"]), n_drop_illegal=int(s["n_drop_illegal"]),
            n_top_picked=int(s["n_top_picked"]),
            n_dec=n, n_empty=int(s["n_empty"]), n_no_score=int(s["n_no_score"]),
            n_scored_cand=int(s["n_scored_cand"]), apply_fail=int(s["apply_fail"]),
            n_cells_mean=(s["n_cells_sum"] / n if n else 0.0),
            n_rollout=int(s["n_rollout"]),
            n_same_rule=int(s["n_same_rule"]),
            same_rule_rate=(s["n_same_rule"] / n if n else 0.0),
            n_tie_max=int(s["n_tie_max"]), tie_max_rate=(s["n_tie_max"] / n if n else 0.0),
            n_tie_all=int(s["n_tie_all"]), tie_all_rate=(s["n_tie_all"] / n if n else 0.0),
            n_pos_best=int(s["n_pos_best"]),
            pos_best_rate=(s["n_pos_best"] / n if n else 0.0),
            d_mean=float(mean), d_sd=float(np.sqrt(var)), d_n=dn,
            d_sum=float(s["d_sum"]), d_sqsum=float(s["d_sqsum"]),
            d_nonzero=int(s["d_nonzero"]),
            d_nonzero_rate=(s["d_nonzero"] / dn if dn else 0.0),
            d_min=(float(s["d_min"]) if dn else 0.0),
            d_max=(float(s["d_max"]) if dn else 0.0),
            d_best_mean=(s["d_best_sum"] / n if n else 0.0),
            d_best_sum=float(s["d_best_sum"]),
            spread_mean=(s["spread_sum"] / n if n else 0.0),
            n_distinct_mean=(s["n_distinct_sum"] / n if n else 0.0),
            hold_mean=(s["hold_sum"] / n if n else 0.0),
            t_ms_sum=float(t.sum()),
            t_ms_mean=(float(t.mean()) if t.size else 0.0),
            t_ms_p50=(float(np.percentile(t, 50)) if t.size else 0.0),
            t_ms_p95=(float(np.percentile(t, 95)) if t.size else 0.0),
            t_ms_max=(float(t.max()) if t.size else 0.0),
            t_ms_list=[float(x) for x in s["t_ms"]],
            t_pre_ms_mean=(float(np.mean(s["t_pre_ms"])) if s["t_pre_ms"] else 0.0),
            t_roll_ms_mean=(float(np.mean(s["t_roll_ms"])) if s["t_roll_ms"] else 0.0),
        )

    # ── 影子专用选格口：**独立实例**（统计丢弃）⇒ 本臂的 snapshot 只含真决策 ──
    @property
    def shadow_cell(self):
        """`lb_build_common.play_game(shadow=True)` 用它算"对面那个臂会选哪一格"。

        必须是**另一个实例**：否则影子的调用会把 `n_dec / d_* / n_same_rule / t_ms`
        一起污染（影子在对面座位的决策点上也跑完整 rollout）。
        """
        if getattr(self, "_shadow_arm", None) is None:
            self._shadow_arm = BuildS1HpArm(self.horizon, self.n_off, self.topk,
                                            seed=self.seed, cells_mode=self.cells_mode)
        return self._shadow_arm.choose_cell

    # ── 唯一的决策接口（签名与其它建塔臂逐字相同）──────────────────────
    def choose_cell(self, state, player: int, cells: np.ndarray) -> tuple[int, int] | None:
        t0 = time.perf_counter()
        player = int(player)
        cells = np.asarray(cells, dtype=bool)
        s = self.st
        s["n_dec"] += 1
        if not cells.any():
            s["n_empty"] += 1
            s["t_ms"].append((time.perf_counter() - t0) * 1000.0)
            s["t_pre_ms"].append(0.0)
            s["t_roll_ms"].append(0.0)
            return None

        n_legal_full = int(np.count_nonzero(cells))
        cand_mask = cells
        if self.cells_mode == CELLS_TRAIN12:
            # **与训练语料相同的 12 格**（采集器同一份代码）；再与本 harness 的合法格求交
            sampled, cmeta = train12_cells(state, player, self.seed)
            sub = np.zeros(cells.shape, dtype=bool)
            drop = 0
            for (x, y) in sampled:
                if 0 <= x < cells.shape[0] and 0 <= y < cells.shape[1] and cells[x, y]:
                    sub[x, y] = True
                else:
                    drop += 1
            s["n_sampled"] += len(sampled)
            s["n_drop_illegal"] += int(drop)
            s["n_top_picked"] += int(cmeta["n_top"])
            if not sub.any():
                s["n_no_score"] += 1
                s["t_ms"].append((time.perf_counter() - t0) * 1000.0)
                s["t_pre_ms"].append(0.0)
                s["t_roll_ms"].append(0.0)
                return None
            cand_mask = sub

        scores_map, meta = score_cells_bs1hp_with_meta(
            state, player, cand_mask, horizon=self.horizon, topk=self.topk,
            n_off=self.n_off, seed=self.seed)
        t_end = time.perf_counter()
        s["apply_fail"] += int(meta["apply_fail"])
        s["n_rollout"] += int(meta["n_rollout"])
        s["hold_sum"] += float(meta["hold_hp"])
        s["n_cells_sum"] += n_legal_full
        s["t_pre_ms"].append(float(meta["t_pre_ms"]))
        s["t_roll_ms"].append(float(meta["t_roll_ms"]))

        ds = list(meta["deltas"])
        if not ds:
            s["n_no_score"] += 1
            s["t_ms"].append((t_end - t0) * 1000.0)
            return None

        # Δ 灌回 (19,19) 分数表（非候选 = -inf），再调与其它臂**同一个**取格函数
        # ⇒ 只在**候选集**里取最大（`train12` 时就是那 12 格）
        scores = np.full(cells.shape, -np.inf, dtype=np.float64)
        for (x, y), d in scores_map.items():
            scores[x, y] = d
        cell = C.pick_best_cell(scores, cand_mask)

        dmax = max(ds)
        dmin = min(ds)
        s["n_scored_cand"] += len(ds)
        s["d_sum"] += float(sum(ds))
        s["d_sqsum"] += float(sum(d * d for d in ds))
        s["d_n"] += len(ds)
        s["d_nonzero"] += int(sum(1 for d in ds if d != 0.0))
        s["d_min"] = min(s["d_min"], dmin)
        s["d_max"] = max(s["d_max"], dmax)
        s["d_best_sum"] += dmax
        s["spread_sum"] += float(dmax - dmin)
        s["n_distinct_sum"] += len(set(ds))
        s["n_pos_best"] += int(dmax > 0.0)
        if sum(1 for d in ds if d == dmax) > 1:
            s["n_tie_max"] += 1
        if len(set(ds)) == 1:
            s["n_tie_all"] += 1
        # 与规则臂首格的重合率（**臂内部诊断**，规则臂打分只看常量表 ⇒ 0.02 ms）
        rule_cell = _rule_arm().choose_cell(state, player, cells)
        if (cell is not None and rule_cell is not None
                and (int(cell[0]), int(cell[1])) == (int(rule_cell[0]), int(rule_cell[1]))):
            s["n_same_rule"] += 1

        s["t_ms"].append((t_end - t0) * 1000.0)
        return cell


def make_arm(horizon: int = H_DEFAULT, n_off: int = K_DEFAULT,
             topk: int = TOPK_DEFAULT, seed: int = 0,
             cells_mode: str = CELLS_ALL) -> BuildS1HpArm:
    """造一个 (H, K, topk, cells_mode) 指定的臂实例（K>1 时这里会切成 rng-variant 引擎）。"""
    return BuildS1HpArm(horizon=horizon, n_off=n_off, topk=topk, seed=seed,
                        cells_mode=cells_mode)


# ── 模块级默认臂（让本文件也能像 rule/e3 一样直接当 arm 模块用；不切 rng）──────
_ARM = BuildS1HpArm(H_DEFAULT, K_DEFAULT, TOPK_DEFAULT, 0, arm_name(H_DEFAULT, K_DEFAULT))
NAME = _ARM.NAME
choose_cell = _ARM.choose_cell          # 绑定方法：签名 (state, player, cells)
stats = _ARM.snapshot


# ══════════════════════════════════════════════════════════════════════════
# ⑥ 自检
# ══════════════════════════════════════════════════════════════════════════
def _play_recorded(seed: int, arm, max_rounds: int = C.MAX_ROUNDS):
    """用 `arm` 打一局，逐回合记录**主状态**的 rng_state + hp + 每次落子。

    返回 `(trace, decisions)`：
    * `trace`：`[(round_index, rng_state, hp0, hp1, terminal), ...]`（每回合末一行）
    * `decisions`：`[(round, player, cell|None), ...]`（回放用）
    """
    st = C.new_state(int(seed))
    trace, decisions = [], []
    for rnd in range(1, int(max_rounds) + 1):
        if st.terminal:
            break
        for player in (0, 1):
            if st.terminal:
                break
            ops, info = C.decide(st, player, arm.choose_cell)
            decisions.append((int(info["round"]), int(player),
                              (int(info["cell"][0]), int(info["cell"][1])) if info["fired"] else None))
            C.apply_ops(st, player, ops)
        trace.append((int(st.round_index), int(st._g.get_rng_state()),
                      int(st.bases[0].hp), int(st.bases[1].hp), bool(st.terminal)))
        if st.terminal:
            break
        st.advance_round()
    return trace, decisions


def _replay_scripted(seed: int, decisions, max_rounds: int = C.MAX_ROUNDS):
    """把记录下来的决策**照抄**重放（不跑任何打分/rollout），记录同一条 trace。"""
    st = C.new_state(int(seed))
    it = iter(decisions)
    trace = []
    for rnd in range(1, int(max_rounds) + 1):
        if st.terminal:
            break
        for player in (0, 1):
            if st.terminal:
                break
            _r, _p, cell = next(it)
            if cell is None:
                C.apply_ops(st, player, [])
            else:
                op = make_build_op(*cell)
                assert st.can_apply_operation(player, op, []), f"回放落子被拒 {cell}"
                C.apply_ops(st, player, [op])
        trace.append((int(st.round_index), int(st._g.get_rng_state()),
                      int(st.bases[0].hp), int(st.bases[1].hp), bool(st.terminal)))
        if st.terminal:
            break
        st.advance_round()
    return trace


def verify_rollout_refactor(seeds=(42000, 42003), rounds=(1, 40, 120, 240)) -> dict:
    """**① 重构等价性**：`rollout_hp_us` ≡ 原来那 4 行内联实现（逐位相同）。

    同时断言 `rollout_hp_us(st, ..) == rollout_hp_us_after(st, .., ())`。
    """
    import lb_build_rule as rule_arm

    def _inline(st, player, horizon):
        s = st.clone()
        for _ in range(int(horizon)):
            if s.terminal:
                break
            s.advance_round()
        return int(s.bases[int(player)].hp)

    bad = n = 0
    for seed in seeds:
        st = C.new_state(int(seed))
        for rnd in rounds:
            while int(st.round_index) < rnd and not st.terminal:
                for pl in (0, 1):
                    if st.terminal:
                        break
                    ops, _ = C.decide(st, pl, rule_arm.choose_cell)
                    C.apply_ops(st, pl, ops)
                if st.terminal:
                    break
                st.advance_round()
            if st.terminal:
                break
            for pl in (0, 1):
                for h in (8, 32, 64):
                    n += 1
                    a = rollout_hp_us(st, pl, h)
                    b = rollout_hp_us_after(st, pl, h, ())
                    c = _inline(st, pl, h)
                    if not (a == b == c):
                        bad += 1
    return dict(checked=n, mismatch=bad)


def verify_rng_purity(seed: int = 42000) -> dict:
    """**② 主对局 RNG 零污染**：K=8 臂跑一局，把落子记录**照抄回放**（不跑打分），
    比较两次的**主状态 rng_state 序列 / hp / 终局**是否逐回合相同。

    相同 ⇒ `set_rng_state` 只作用在 clone 上，主对局流一格没动。
    另附：clone 上 `set_rng_state` 不改父状态（直接断言）。
    """
    from my_ai.az_intent import rng_engine
    if not rng_engine.enable(verbose=False):
        return dict(error="rng_engine.enable() 失败")
    arm = BuildS1HpArm(int(os.environ.get("AZAI_BS1HP_H", "32")), 8, TOPK_DEFAULT, seed=seed)
    if not arm.rng_enabled:
        return dict(error="臂没切到 rng 变体")
    t0 = time.perf_counter()
    trace_k, decisions = _play_recorded(seed, arm, max_rounds=140)
    t_k = time.perf_counter() - t0
    trace_r = _replay_scripted(seed, decisions, max_rounds=140)
    same_rng = sum(1 for a, b in zip(trace_k, trace_r) if a[1] == b[1])
    same_hp = sum(1 for a, b in zip(trace_k, trace_r) if a[2:4] == b[2:4])
    # 直接断言：clone 上 set_rng_state 不改父状态
    st = C.new_state(int(seed))
    base = int(st._g.get_rng_state())
    cl = st.clone()
    cl._g.set_rng_state(derive_rng_state(seed, 0, 0, None))
    iso_parent = int(st._g.get_rng_state()) == base
    iso_child = int(cl._g.get_rng_state()) != base
    snap = arm.snapshot()
    return dict(
        seed=int(seed), rounds=len(trace_k), n_dec=int(snap["n_dec"]),
        n_rollout=int(snap["n_rollout"]), rng_same=same_rng, hp_same=same_hp,
        rng_states_checked=len(trace_k), trace_len_equal=len(trace_k) == len(trace_r),
        decisions=int(len(decisions)), wall_s=round(t_k, 2),
        clone_isolated_parent=bool(iso_parent), child_rng_differs=bool(iso_child),
        final_hp=[trace_k[-1][2], trace_k[-1][3]] if trace_k else None,
        ok=bool(len(trace_k) == len(trace_r) and same_rng == len(trace_k)
                and same_hp == len(trace_k) and iso_parent and iso_child),
    )


def engine_digest(seeds=(42000, 42001, 42002), max_rounds: int = C.MAX_ROUNDS) -> dict:
    """**③ 引擎等价性（一侧）**：用规则臂打几局，打印逐回合 `(rng_state, hp0, hp1)` 摘要。

    由外部对跑两次（`--pyd deploy` / `--pyd rng`）后比对：
    **不调用 `set_rng_state/consume_rng` 时两套 pyd 必须逐位相同**。
    """
    import hashlib
    import lb_build_rule as rule_arm
    out = dict(pyd=str(getattr(sys.modules.get("native_game"), "__file__", "")),
               has_set_rng_state=False, games=[])
    ng = sys.modules.get("native_game")
    if ng is not None:
        out["has_set_rng_state"] = bool(hasattr(ng.NativeGame, "set_rng_state"))
    for seed in seeds:
        st = C.new_state(int(seed))
        h = hashlib.sha256()
        seq = []
        for rnd in range(1, int(max_rounds) + 1):
            if st.terminal:
                break
            for pl in (0, 1):
                if st.terminal:
                    break
                ops, _ = C.decide(st, pl, rule_arm.choose_cell)
                C.apply_ops(st, pl, ops)
            row = (int(st.round_index), int(st._g.get_rng_state()),
                   int(st.bases[0].hp), int(st.bases[1].hp), bool(st.terminal))
            seq.append(row)
            h.update(repr(row).encode())
            if st.terminal:
                break
            st.advance_round()
        out["games"].append(dict(seed=int(seed), rounds=len(seq), digest=h.hexdigest(),
                                 tail=seq[-1] if seq else None))
    return out


def state_hash(st) -> int:
    """状态指纹（只用于打印/对拍，不参与决策）。"""
    import hashlib
    import struct
    h = hashlib.sha256()
    h.update(struct.pack("<qqqq", int(st.round_index), int(st.bases[0].hp),
                         int(st.bases[1].hp), int(st.coins[0])))
    h.update(struct.pack("<q", int(st.coins[1])))
    return int(h.hexdigest()[:12], 16)


def selftest_train12(seeds=(42000, 42001), rounds=(1, 60, 140, 220)) -> dict:
    """**`sel12` 口径自检**（三个断言 + 两个读数）：

    1. 采集器的 `probe_rng_reseed.legal_cells(st, pl, 0)` 与本 harness 的
       `lb_build_common.legal_cells(st, pl)` **逐格相同**（⇒ 抽样的"合法格"与对局的"合法格"同一集合）；
    2. `lb_build_inc.action_map` 与采集器的 `_pos_forward`（`load_models` + `encode_observation`
       + `zeros(96)`）**逐元素相同**（⇒ top-4 的打分是同一张网、同一口径）；
    3. 抽样恒为 `n_top=4 + n_rand=8`、全部落在合法格里、**同一决策点两次抽样完全相同**。
    """
    import lb_build_inc as inc
    from my_ai.az_intent.collect_pos_rng_labels import _pos_forward
    from probe_rng_reseed import legal_cells as sampler_legal_cells
    from probe_rng_reseed import load_models

    models = load_models(Path(inc.CKPT))
    zeros = np.zeros(96)
    tot = dict(dps=0, legal_sets_equal=0, legal_n_mismatch=0, am_max_abs_diff=0.0,
               n_top_ok=0, n_rand_ok=0, cells_in_legal=0, cells_out_legal=0,
               deterministic=0, sampled_n=0, harness_n=0, top_in_legal=0, top_total=0,
               want_lt12=0, want_sum=0)
    ex = None
    for seed in seeds:
        st = C.new_state(int(seed))
        for rnd in rounds:
            while int(st.round_index) < rnd and not st.terminal:
                for pl in (0, 1):
                    if st.terminal:
                        break
                    ops, _ = C.decide(st, pl, _rule_arm().choose_cell)
                    C.apply_ops(st, pl, ops)
                if st.terminal:
                    break
                st.advance_round()
            if st.terminal:
                break
            for pl in (0, 1):
                if not C.build_fireable(st, pl):
                    # 只在**门控开**（买得起）的决策点上验：`legal_cells` 的位置掩码对塔类
                    # 本身就含「coins ≥ 造价」⇒ 没钱时合法格是空的（臂也只在门控开时才被调）
                    tot["gate_closed"] = int(tot.get("gate_closed", 0)) + 1
                    continue
                a = sampler_legal_cells(st, pl, 0)
                b = C.legal_cells_list(st, pl)
                tot["dps"] += 1
                tot["legal_sets_equal"] += int(sorted(a) == sorted(b))
                tot["legal_n_mismatch"] += int(len(a) != len(b))
                am_inc = np.asarray(inc.action_map(st, pl), dtype=np.float32)
                am_col = np.asarray(_pos_forward(models, st, pl, zeros), dtype=np.float32)
                tot["am_max_abs_diff"] = max(tot["am_max_abs_diff"],
                                             float(np.max(np.abs(am_inc - am_col))))
                cells, cmeta = train12_cells(st, pl, int(seed))
                cells2, _ = train12_cells(st, pl, int(seed))
                # 采集器的规则：`want = min(n_cells, n_legal)`（n_legal 不够就全取）
                want = min(N_CELLS_TRAIN, int(cmeta["n_legal_sampler"]))
                n_top = min(N_TOP_TRAIN, want)
                tot["want_sum"] += want
                tot["want_lt12"] += int(want < N_CELLS_TRAIN)
                tot["deterministic"] += int(cells == cells2)
                tot["sampled_n"] += len(cells)
                tot["harness_n"] += len(b)
                tot["n_top_ok"] += int(cmeta["n_top"] == n_top)
                tot["n_rand_ok"] += int(cmeta["n_rand"] == want - n_top)
                legal_set = set(b)
                tot["cells_in_legal"] += sum(1 for c in cells if c in legal_set)
                tot["cells_out_legal"] += sum(1 for c in cells if c not in legal_set)
                tot["top_total"] += n_top
                tot["top_in_legal"] += int(sum(1 for t, c in zip(cmeta["is_top"], cells)
                                               if t and c in legal_set))
                if ex is None:
                    ex = dict(dp_id=cmeta["dp_id"], digest=int(state_hash(st)),
                              harness_n_legal=len(b), sampler_n_legal=len(a),
                              cells=cells, is_top=cmeta["is_top"])
    out = dict(tot)
    out["am_max_abs_diff"] = float(tot["am_max_abs_diff"])
    out["example"] = ex
    out["sampled_mean"] = (tot["sampled_n"] / tot["dps"] if tot["dps"] else 0.0)
    out["harness_mean"] = (tot["harness_n"] / tot["dps"] if tot["dps"] else 0.0)
    out["ok"] = bool(tot["dps"] > 0 and tot["legal_sets_equal"] == tot["dps"]
                     and tot["am_max_abs_diff"] < 1e-5 and tot["deterministic"] == tot["dps"]
                     and tot["n_top_ok"] == tot["dps"] and tot["n_rand_ok"] == tot["dps"]
                     and tot["cells_out_legal"] == 0)
    return out


def verify(which: str = "all") -> int:
    """`--verify`：①（rollout 重构等价性，现役 pyd）；`--verify-rng`：②（RNG 零污染，rng 变体）；
    `--verify-engine [--pyd=rng]`：③（引擎等价性的一侧，外部对拍）。

    ⚠️ ①② 必须**分两个进程**跑：`rng_engine.enable()` 只能在第一次建局之前生效，
    不能在已经建过局的进程里切引擎（见 `my_ai/az_intent/rng_engine.py:51`）。
    """
    import json
    if which in ("all", "refactor"):
        r = verify_rollout_refactor()
        print("[verify ①] rollout 重构等价性:", json.dumps(r, ensure_ascii=False), flush=True)
        assert r["mismatch"] == 0, "rollout_hp_us 与内联实现不一致 ⇒ 重构改变了行为"
        if which == "all":
            print("[verify] ① PASS。② 要另起一个进程：`--verify-rng`（切 rng 变体）", flush=True)
        else:
            print("[verify ①] PASS", flush=True)
        return 0
    if which == "purity":
        from my_ai.az_intent import rng_engine
        rng_engine.enable(verbose=True)          # **必须先于任何状态创建**
        r = verify_rollout_refactor()
        print("[verify ①'] rollout 重构等价性（rng 变体 pyd 上再验一次）:",
              json.dumps(r, ensure_ascii=False), flush=True)
        assert r["mismatch"] == 0
        p = verify_rng_purity()
        print("[verify ②] 主对局 RNG 零污染:", json.dumps(p, ensure_ascii=False), flush=True)
        assert p.get("ok"), f"K=8 的 set_rng_state 污染了主对局 RNG 流（或 clone 不隔离）: {p}"
        print("[verify ②] PASS", flush=True)
        return 0
    if which == "engine":
        print("[verify ③]", json.dumps(engine_digest(), ensure_ascii=False), flush=True)
        return 0
    if which == "sel12":
        r = selftest_train12()
        print("[verify ④] sel12 口径自检（采集器同一份抽样 / 同一张网）:",
              json.dumps(r, ensure_ascii=False), flush=True)
        assert r["ok"], f"sel12 口径与采集器不一致: {r}"
        print("[verify ④] PASS", flush=True)
        return 0
    raise SystemExit(f"未知 --verify={which}")


# ══════════════════════════════════════════════════════════════════════════
# ⑦ 调试入口
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    seed, rnd = 42000, 30
    horizon, n_off, topk = H_DEFAULT, K_DEFAULT, TOPK_DEFAULT
    verify_mode = ""
    pyd = "deploy"
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--round="):
            rnd = int(a.split("=", 1)[1])
        elif a.startswith("--h="):
            horizon = int(a.split("=", 1)[1])
        elif a.startswith("--k="):
            n_off = int(a.split("=", 1)[1])
        elif a.startswith("--topk="):
            topk = int(a.split("=", 1)[1])
        elif a == "--verify":
            verify_mode = "all"
        elif a == "--verify-rng":
            verify_mode = "purity"
        elif a == "--verify-engine":
            verify_mode = "engine"
        elif a == "--verify-sel12":
            verify_mode = "sel12"
        elif a.startswith("--pyd="):
            pyd = a.split("=", 1)[1]
    if pyd == "rng":
        from my_ai.az_intent import rng_engine
        rng_engine.enable()
    if verify_mode:
        return verify(verify_mode)

    # ⚠️ K>1 必须**先**切 rng 变体再建局（建过局就没法换了）⇒ 在 `C.new_state()` 之前做，
    #    不能等 `BuildS1HpArm.__init__`（那时这局已经建好了）。
    if n_off > 1:
        from my_ai.az_intent import rng_engine
        if not rng_engine.enable(verbose=True):
            raise SystemExit(f"--k={n_off} 需要 rng-variant 引擎；先跑 "
                             f"python code/cpp_engine/build_rng_variant.py")

    import lb_build_rule as rule_arm
    state = C.new_state(seed)
    while int(state.round_index) < rnd and not state.terminal:
        for pl in (0, 1):
            if state.terminal:
                break
            ops, _ = C.decide(state, pl, rule_arm.choose_cell)
            C.apply_ops(state, pl, ops)
        if state.terminal or int(state.round_index) >= rnd:
            break
        state.advance_round()
    print(f"seed={seed} round={state.round_index} terminal={state.terminal} "
          f"hp={[int(b.hp) for b in state.bases]} coins={[int(c) for c in state.coins]}")
    arm = BuildS1HpArm(horizon, n_off, topk, seed=seed)
    print(f"臂 = {arm.NAME}（H={horizon} K={n_off} topk={topk} rng={arm.rng_enabled}）")
    for pl in (0, 1):
        cells = C.legal_cells(state, pl)
        fireable = C.build_fireable(state, pl)
        n = int(np.count_nonzero(cells))
        print(f"p{pl} fireable={fireable} n_legal={n}")
        if not fireable or n == 0:
            continue
        scores, meta = score_cells_bs1hp_with_meta(state, pl, cells, horizon=horizon,
                                                   topk=topk, n_off=n_off, seed=seed)
        print(f"  HOLD hp_us@{horizon} = {meta['hold_hp']:.3f}（{n_off} 条偏移均值）"
              f"｜候选 {meta['n_scored']}/{n}｜rollout 数 {meta['n_rollout']}"
              f"｜t_roll={meta['t_roll_ms']:.1f}ms")
        order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        print("  top 候选 Δhp_us：")
        for (x, y), d in order[:10]:
            print(f"    ({x:2d},{y:2d})  Δ={d:+.3f}")
        rc = rule_arm.choose_cell(state, pl, cells)
        sc = arm.choose_cell(state, pl, cells)
        s = arm.snapshot()
        print(f"  rule={rc}  {arm.NAME}={sc}  same={tuple(rc) == tuple(sc)}"
              f"｜并列(最大Δ)={int(s['n_tie_max'])>0} 全并列={int(s['n_tie_all'])>0}"
              f"｜单决策 {s['t_ms_mean']:.1f} ms（其中 rollout {s['t_roll_ms_mean']:.1f} ms）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
