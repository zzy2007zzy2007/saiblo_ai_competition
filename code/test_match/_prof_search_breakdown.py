"""**只读 profiling**：把"部署口径的一次搜索决策"拆成 (a) 引擎 / (b) torch / (c) 纯 Python。

回答的问题：`docs/search_cpp_rewrite_feasibility_20261122.md` §1 ——
现役搜索 AI 每决策 p50 0.48 s / p95 3.05 s，这些时间到底花在
`native_game`（已经是 C++）、torch 前向、还是 Python 逻辑上？
（决定了"重写成 C++"有没有意义：引擎占大头 ⇒ 收益小；Python 占大头 ⇒ 收益大。）

## 做法（不跑对局）
1. 按**部署口径**构造搜索器：`import az_bridge_ai_<arm>` 设 env（与 ladder 逐字同一套 BASE），
   再调 `az_bridge_ai.build_engine(seed, player)` 拿 `(mcts, model, feat)`。
   ⇒ 候选生成（`pos_menu_ppo.PpoMenu`）、阶段 2（`FlatRolloutGreedy`）、叶子评估器
   （legacy 值网 / M52 critic）**全部是部署时那套对象**，不是复刻。
2. 局面：用一个**便宜的脚本策略**（建塔/降级/闪电，纯 `native_game`）把引擎推到目标回合
   ⇒ 真实中局局面（有塔、有蚂蚁、金币有分布）。不跑任何"搜索 AI 对局"。
   ⚠️ 这是本脚本**唯一**的近似：局面分布由脚本策略决定，不由冠军策略决定
   （见文档 §1.4 的"代表性"讨论 + 与真实对局日志逐回合读数对照）。
3. 分段计时：`perf_counter` 包住
   * (a) 引擎 = `GameStateFacade.{advance_round, apply_operation_list, clone, can_apply_operation}`
     （这 4 个就是 `native_game` 的 C++ 入口）
   * (b) torch = **最外层** `torch.nn.Module.__call__`（深度守卫 ⇒ 子模块不重复计）
   * (c) 纯 Python = 总时长 − (a) − (b)
   同时统计**调用次数**（advance/clone/apply/can_apply/前向/特征编码）。
4. `cProfile` 另跑一轮（同局面、同配置）⇒ 热函数清单（self time 排序）。

## 用法
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/_prof_search_breakdown.py \
        --arm m52 --states 8 --reps 2

    --arm m52         = 部署臂（`az_bridge_ai_m52_criticleaf`，critic 叶 + ppo 菜单）
    --arm m44         = 上一代现役（`az_bridge_ai_ppo_e3`，legacy 值网叶 + ppo 菜单）
    其它参数见 --help。

⚠️ 只读：不改任何既有文件、不写仓库内产物（日志请重定向到仓库外）。
"""
from __future__ import annotations

import argparse
import cProfile
import io as _io
import json
import os
import pstats
import statistics
import sys
import time
from pathlib import Path

import numpy as np

# ⚠️ 部署侧（`az_bridge_ai` 模块）会把 `sys.stdout` 指到 stderr 且有大量中文/emoji 日志；
#    Windows 控制台默认 GBK ⇒ `UnicodeEncodeError`（真实对局里 bridge 用 UTF-8 重定向，
#    所以这条只在手工跑脚本时才踩）。这里把两个流都强制 UTF-8。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                        # noqa: BLE001
        pass

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / "code",
           _REPO / "code" / "cpp_engine",
           _REPO / "code" / "test_match",
           _REPO / "Ant-Game",
           _REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: 目标回合（覆盖"开局后不久"到"后期"）。--rounds 可覆盖。
DEFAULT_ROUNDS = (40, 70, 100, 130, 160, 190, 220, 260)

ARMS = {
    # 臂名 -> (模块名, 说明)
    "m52": ("az_bridge_ai_m52_criticleaf", "M52 critic 叶（部署臂；LEAF_SRC=critic）"),
    "m44": ("az_bridge_ai_ppo_e3", "M44 legacy 值网叶（ppo 菜单 + flat rollout）"),
}


# ────────────────────────────────────────────────────────────────────────────
# 0. 计数器 / 分段计时器
# ────────────────────────────────────────────────────────────────────────────
class Buckets:
    """三段计时 + 调用次数。`engine_s` / `torch_s` 由猴子补丁累加，`total_s` 由外层包。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.engine_s = 0.0
        self.torch_s = 0.0
        self.encode_s = 0.0
        self.total_s = 0.0
        self.n_advance = 0
        self.n_apply = 0
        self.n_clone = 0
        self.n_can = 0
        self.n_fwd = 0
        self.n_encode = 0
        self.engine_by = {}          # 4 个入口各自的时间/次数

    def _bump(self, name: str, dt: float) -> None:
        cur = self.engine_by.get(name) or [0.0, 0]
        cur[0] += dt
        cur[1] += 1
        self.engine_by[name] = cur

    def snapshot(self) -> dict:
        return {
            "total_s": self.total_s,
            "engine_s": self.engine_s,
            "torch_s": self.torch_s,
            "python_s": self.total_s - self.engine_s - self.torch_s,
            "encode_s": self.encode_s,
            "n_advance": self.n_advance,
            "n_apply": self.n_apply,
            "n_clone": self.n_clone,
            "n_can": self.n_can,
            "n_fwd": self.n_fwd,
            "n_encode": self.n_encode,
            "engine_by": {k: list(v) for k, v in self.engine_by.items()},
        }


ACC = Buckets()


def install_probes() -> dict:
    """猴子补丁：引擎 4 入口 + 最外层 nn.Module.__call__ + encode_observation。返回原函数供恢复。"""
    import torch
    from my_ai.az_intent.game_state_facade import GameStateFacade

    orig = {
        "advance_round": GameStateFacade.advance_round,
        "apply_operation_list": GameStateFacade.apply_operation_list,
        "clone": GameStateFacade.clone,
        "can_apply_operation": GameStateFacade.can_apply_operation,
        "module_call": torch.nn.Module.__call__,
    }

    def wrap_engine(name, fn, count_attr):
        def _patched(self, *a, **kw):
            t0 = time.perf_counter()
            try:
                return fn(self, *a, **kw)
            finally:
                dt = time.perf_counter() - t0
                ACC.engine_s += dt
                setattr(ACC, count_attr, getattr(ACC, count_attr) + 1)
                ACC._bump(name, dt)
        return _patched

    GameStateFacade.advance_round = wrap_engine("advance_round", orig["advance_round"], "n_advance")
    GameStateFacade.apply_operation_list = wrap_engine(
        "apply_operation_list", orig["apply_operation_list"], "n_apply")
    GameStateFacade.clone = wrap_engine("clone", orig["clone"], "n_clone")
    GameStateFacade.can_apply_operation = wrap_engine(
        "can_apply_operation", orig["can_apply_operation"], "n_can")

    # torch：只计**最外层** module 调用（子模块走 quick path）⇒ 不重复计
    depth = {"d": 0}

    def _patched_call(self, *a, **kw):
        if depth["d"] > 0:
            return orig["module_call"](self, *a, **kw)
        depth["d"] = 1
        t0 = time.perf_counter()
        try:
            return orig["module_call"](self, *a, **kw)
        finally:
            ACC.torch_s += time.perf_counter() - t0
            ACC.n_fwd += 1
            depth["d"] = 0

    torch.nn.Module.__call__ = _patched_call

    # 特征编码（numpy，属"纯 Python"桶；单独量一下，它是 C++ 重写的候选之一）
    try:
        from my_ai.fireable_features import FeatureExtractor
        _orig_enc = FeatureExtractor.encode_observation

        def _patched_enc(self, *a, **kw):
            t0 = time.perf_counter()
            try:
                return _orig_enc(self, *a, **kw)
            finally:
                ACC.encode_s += time.perf_counter() - t0
                ACC.n_encode += 1

        FeatureExtractor.encode_observation = _patched_enc
        orig["encode_observation"] = _orig_enc
    except Exception as exc:                                  # noqa: BLE001
        print(f"[prof] ⚠️ 特征编码计时未挂上：{type(exc).__name__}: {exc}")

    return orig


def remove_probes(orig: dict) -> None:
    import torch
    from my_ai.az_intent.game_state_facade import GameStateFacade

    GameStateFacade.advance_round = orig["advance_round"]
    GameStateFacade.apply_operation_list = orig["apply_operation_list"]
    GameStateFacade.clone = orig["clone"]
    GameStateFacade.can_apply_operation = orig["can_apply_operation"]
    torch.nn.Module.__call__ = orig["module_call"]
    if "encode_observation" in orig:
        from my_ai.fireable_features import FeatureExtractor
        FeatureExtractor.encode_observation = orig["encode_observation"]


# ────────────────────────────────────────────────────────────────────────────
# 1. 局面构造：脚本策略自走（只用引擎，不跑搜索 AI）
# ────────────────────────────────────────────────────────────────────────────
def build_midgame(seed: int, target_round: int, rng: np.random.Generator,
                  build_p: float = 0.60):
    """把引擎从第 0 回合推到 `target_round`：双方各按"有钱就建塔 / 否则偶尔拆塔 / 有闪电就放"。

    只用 `GameStateFacade` 的 4 个 native 入口 ⇒ 便宜（~300 回合 = 几十毫秒）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType
    from my_ai.az_intent.game_state_facade import GameStateFacade

    st = GameStateFacade.initial(seed)
    BT = int(OperationType.BUILD_TOWER)
    DG = int(OperationType.DOWNGRADE_TOWER)
    LT = int(OperationType.USE_LIGHTNING_STORM)
    while st.round_index < target_round and not st.terminal:
        for pl in (0, 1):
            ops = []
            coins = int(st.coins[pl])
            towers = list(st.towers_of(pl))
            cost = int(st.build_tower_cost(len(towers)))
            # 闪电：cd==0 且买得起就放（制造武器/能量状态，让局面更接近真实）
            cd_light = int(st.weapon_cooldowns[pl][1])
            if cd_light == 0 and coins >= 90 and rng.random() < 0.5:
                cells = list(HIGHLAND_CELLS[pl])
                if cells:
                    x, y = cells[int(rng.integers(len(cells)))]
                    ops.append(Operation(OperationType(LT), int(x), int(y)))
            elif coins >= cost and rng.random() < build_p:
                occ = {(t.x, t.y) for t in list(st.towers)}
                cells = [c for c in HIGHLAND_CELLS[pl] if (int(c[0]), int(c[1])) not in occ]
                if cells:
                    x, y = cells[int(rng.integers(len(cells)))]
                    ops.append(Operation(OperationType(BT), int(x), int(y)))
            elif towers and rng.random() < 0.20:
                tw = towers[int(rng.integers(len(towers)))]
                ops.append(Operation(OperationType(DG), int(tw.tower_id), -1))
            for op in ops:
                try:
                    st.apply_operation_list(pl, [op])
                except Exception:                             # noqa: BLE001 —— 引擎拒绝就当空过
                    pass
        if st.terminal:
            break
        st.advance_round()
    return st


# ────────────────────────────────────────────────────────────────────────────
# 2. 主体
# ────────────────────────────────────────────────────────────────────────────
def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return float(xs[k])


def clear_menu_cache(mcts) -> int:
    """清掉 `PpoMenu._cache`（**必须**：真对局里每个回合的局面指纹都是新的 ⇒ 阶段 1 恒冷启动。

    ⚠️ 不清理的话 warm-up 会把菜单缓存预热 ⇒ 阶段 1 成本被**系统性低估**（实测差 10-20 ms/决策，
    以及 s1hp 的整段 rollout 完全消失）。这是本脚本第一版踩到的坑。
    """
    fn = getattr(mcts, "candidate_fn", None)
    cache = getattr(fn, "_cache", None)
    if not isinstance(cache, dict):
        return 0
    n = len(cache)
    cache.clear()
    return n


def _micro_one(st, feat, mcts, n: int) -> dict:
    out = {}
    sims = [st.clone() for _ in range(4)]
    t0 = time.perf_counter()
    for i in range(n):
        sims[i % 4].advance_round()
    out["advance_round_us"] = (time.perf_counter() - t0) / n * 1e6

    t0 = time.perf_counter()
    keep = [st.clone() for _ in range(n)]
    out["clone_us"] = (time.perf_counter() - t0) / n * 1e6
    del keep

    zeros = np.zeros(96)
    t0 = time.perf_counter()
    for _ in range(n):
        feat.encode_observation(st, 0, zeros)
    out["encode_us"] = (time.perf_counter() - t0) / n * 1e6

    # can_apply_dry（= legality 检查的裸成本）
    try:
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType
        op = Operation(OperationType(int(OperationType.BUILD_TOWER)), 5, 9)
        t0 = time.perf_counter()
        for _ in range(n):
            st.can_apply_operation(0, op)
        out["can_apply_us"] = (time.perf_counter() - t0) / n * 1e6
    except Exception as exc:                                   # noqa: BLE001
        out["can_apply_us"] = float("nan")
        print(f"[micro] can_apply 失败：{type(exc).__name__}: {exc}")

    # 叶子评估器：batch=16 的一次 `values()`（含特征编码！）—— 与 `encode_us` 相减即得纯前向
    try:
        cl = getattr(mcts, "critic_leaf", None)
        leaves = [st.clone() for _ in range(16)]
        reps = max(1, n // 10)
        t0 = time.perf_counter()
        if cl is not None:
            for _ in range(reps):
                cl.values(leaves, 0, root_round=st.round_index,
                          hp_now=float(int(st.bases[0].hp) - int(st.bases[1].hp)))
        else:
            for _ in range(reps):
                mcts._leaf_values(leaves, 0)
        out["leaf_eval16_us"] = (time.perf_counter() - t0) / reps * 1e6
    except Exception as exc:                                   # noqa: BLE001
        out["leaf_eval16_us"] = float("nan")
        print(f"[micro] 叶子评估失败：{type(exc).__name__}: {exc}")
    return out


def _micro(states, feat, mcts, n: int = 100) -> list:
    """逐局面微基准（无插桩）。返回每行一个 dict。"""
    rows = []
    for r, st in states:
        if st.terminal:
            continue
        row = {"round": int(r), "round_index": int(st.round_index),
               "coins": [int(c) for c in st.coins], "n_towers": len(list(st.towers)),
               "n_ants": len(list(st.ants))}
        # 阶段 1 的**冷启动**成本：清缓存后单独调一次 candidate_fn
        clear_menu_cache(mcts)
        t0 = time.perf_counter()
        try:
            bundles = mcts.candidate_fn(st.clone(), 0, mcts.k)
        except Exception as exc:                               # noqa: BLE001
            bundles = []
            print(f"[micro] candidate_fn 失败：{type(exc).__name__}: {exc}")
        row["menu_cold_ms"] = (time.perf_counter() - t0) * 1e3
        row["n_cand_menu"] = len(bundles or ())
        row.update(_micro_one(st, feat, mcts, n=n))
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="m52", choices=sorted(ARMS))
    ap.add_argument("--states", type=int, default=8, help="局面数")
    ap.add_argument("--reps", type=int, default=2, help="每个局面计时重复次数（取中位）")
    ap.add_argument("--rounds", default="", help="逗号分隔的目标回合，覆盖默认")
    ap.add_argument("--seed", type=int, default=732, help="引擎种子（= 对局 seed）")
    ap.add_argument("--player", type=int, default=0, help="决策方（0 先手 / 1 后手）")
    ap.add_argument("--cprofile", type=int, default=1, help="1 = 另跑一轮 cProfile")
    ap.add_argument("--micro", type=int, default=100, help="微基准迭代数（0 = 跳过）")
    ap.add_argument("--json", default="", help="把逐决策读数写成 JSON（路径）")
    args = ap.parse_args()

    rounds = ([int(x) for x in args.rounds.split(",") if x.strip()]
              if args.rounds else list(DEFAULT_ROUNDS))[: args.states]

    # ── ① 按部署口径设 env（arm 模块的 BASE 就是 ladder 用的那一套）──────────────
    mod_name, desc = ARMS[args.arm]
    _saved_stdout = sys.stdout
    arm_mod = __import__(mod_name)
    import az_bridge_ai as AZ                        # 注意：import 会把 sys.stdout 指到 stderr
    sys.stdout = _saved_stdout
    print(f"[arm] {args.arm} = {mod_name} —— {desc}")
    print(f"[arm] AZAI_CKPT={os.environ.get('AZAI_CKPT')} "
          f"SEARCH={os.environ.get('AZAI_SEARCH')} POSPIN={os.environ.get('AZAI_POSPIN')} "
          f"LEAF_SRC={os.environ.get('AZAI_LEAF_SRC')} "
          f"K={os.environ.get('AZAI_K')} ROLLOUTS={os.environ.get('AZAI_FLAT_ROLLOUTS')} "
          f"HORIZON={os.environ.get('AZAI_FLAT_HORIZON')} "
          f"ROUNDS={os.environ.get('AZAI_FLAT_ROUNDS')}")
    del arm_mod

    print("[engine] 构造搜索器（部署口径）…", flush=True)
    t0 = time.perf_counter()
    mcts, _model, _feat = AZ.build_engine(seed=int(args.seed), player=int(args.player))
    print(f"[engine] 构造完成 {time.perf_counter() - t0:.1f} s；"
          f"torch threads={__import__('torch').get_num_threads()}")
    menu = getattr(mcts, "_M30", None)
    print(f"[engine] searcher={type(mcts).__name__} "
          f"candidate_fn={type(getattr(mcts, 'candidate_fn', None)).__name__} "
          f"critic_leaf={getattr(mcts, 'critic_leaf', None) is not None} "
          f"rollout_mode={mcts.rollout_mode} share_prefix={mcts.rollout_share_prefix} "
          f"n_rollouts={mcts.rollouts_per_candidate} horizon={mcts.horizon} "
          f"max_total_rounds={mcts.max_total_rounds}")

    # ── ② 局面 ─────────────────────────────────────────────────────────────
    rng = np.random.default_rng(int(args.seed) + 11)
    states = []
    for r in rounds:
        st = build_midgame(int(args.seed), int(r), rng)
        states.append((r, st))
        print(f"[state] target_round={r:>4} → round_index={st.round_index:>4} "
              f"hp={[int(b.hp) for b in st.bases]} coins={[int(c) for c in st.coins]} "
              f"towers={len(list(st.towers))} ants={len(list(st.ants))}", flush=True)

    # ── ③ 分段计时（先 warm-up 一次，丢弃）──────────────────────────────────
    orig = install_probes()
    rows = []
    try:
        for r, st in states:
            # warm-up（构建 PpoMenu 缓存 / torch JIT 预热；不计入）
            ACC.reset()
            mcts.search(st.clone(), int(args.player), temperature=0.0)
            warm = ACC.snapshot()

            per_rep = []
            for _rep in range(int(args.reps)):
                # ⚠️ 每次计时前清菜单缓存：真对局每回合都是新指纹 ⇒ 阶段 1 恒冷启动
                clear_menu_cache(mcts)
                ACC.reset()
                t0 = time.perf_counter()
                res = mcts.search(st.clone(), int(args.player), temperature=0.0)
                ACC.total_s = time.perf_counter() - t0
                snap = ACC.snapshot()
                snap["n_cand"] = len(res.bundles)
                snap["last_timing"] = dict(getattr(mcts, "last_timing", {}) or {})
                snap["n_rounds_rollout"] = int(getattr(mcts, "last_rounds", 0))
                snap["n_rollouts"] = int(getattr(mcts, "last_rollouts", 0))
                per_rep.append(snap)
            # 取 total 中位的那次（读数内部自洽，不跨rep混拼）
            per_rep.sort(key=lambda s: s["total_s"])
            med = per_rep[len(per_rep) // 2]
            med["round"] = int(r)
            med["round_index"] = int(st.round_index)
            med["hp"] = [int(b.hp) for b in st.bases]
            med["coins"] = [int(c) for c in st.coins]
            med["n_towers"] = len(list(st.towers))
            med["n_ants"] = len(list(st.ants))
            med["warm_total_s"] = warm["total_s"]
            rows.append(med)
            print(f"[dec] round={r:>4} n_cand={med['n_cand']:>3} "
                  f"n_rollouts={med['n_rollouts']:>3} rollout_rounds={med['n_rounds_rollout']:>6} "
                  f"total={med['total_s'] * 1e3:7.1f}ms 引擎={med['engine_s'] * 1e3:7.1f}ms"
                  f"({100 * med['engine_s'] / max(med['total_s'], 1e-9):4.1f}%) "
                  f"torch={med['torch_s'] * 1e3:6.1f}ms"
                  f"({100 * med['torch_s'] / max(med['total_s'], 1e-9):4.1f}%) "
                  f"py={med['python_s'] * 1e3:7.1f}ms  "
                  f"| adv={med['n_advance']:>5} clone={med['n_clone']:>5} "
                  f"apply={med['n_apply']:>4} can={med['n_can']:>5} "
                  f"fwd={med['n_fwd']:>3} enc={med['n_encode']:>4}", flush=True)
    finally:
        remove_probes(orig)

    # ── ④ 微基准（不插桩；独立口径）──────────────────────────────────────────
    micro_rows = []
    if int(args.micro) and states:
        micro_rows = _micro(states, _feat, mcts, n=int(args.micro))
        print("\n=== 微基准（无插桩；当前机器负载下）===")
        print(f"{'回合':>5} {'塔':>3} {'蚁':>3} {'金币':>9} {'菜单冷启动':>10} {'n_cand':>6} "
              f"{'advance':>9} {'clone':>8} {'encode':>8} {'can_apply':>10} {'叶评估16':>10}")
        for m in micro_rows:
            print(f"{m['round_index']:>5} {m['n_towers']:>3} {m['n_ants']:>3} "
                  f"{str(m['coins']):>9} {m['menu_cold_ms']:>9.1f}ms {m['n_cand_menu']:>6} "
                  f"{m['advance_round_us']:>8.1f}µ {m['clone_us']:>7.1f}µ "
                  f"{m['encode_us']:>7.1f}µ {m['can_apply_us']:>9.2f}µ "
                  f"{m['leaf_eval16_us']:>9.1f}µ")

    # ── ⑤ cProfile 一轮（同局面、同配置）────────────────────────────────────
    if int(args.cprofile):
        pr = cProfile.Profile()
        for _r, st in states:
            if st.terminal:
                continue
            clear_menu_cache(mcts)
            pr.enable()
            mcts.search(st.clone(), int(args.player), temperature=0.0)
            pr.disable()
        buf = _io.StringIO()
        ps = pstats.Stats(pr, stream=buf).sort_stats("tottime")
        ps.print_stats(35)
        print("\n=== cProfile（按 self/tottime 排序，前 35）===")
        print(buf.getvalue())

        buf2 = _io.StringIO()
        ps2 = pstats.Stats(pr, stream=buf2).sort_stats("cumulative")
        ps2.print_stats(30)
        print("\n=== cProfile（按 cumulative 排序，前 30）===")
        print(buf2.getvalue())

    # ── ⑥ 汇总（只看真的做过搜索的决策：n_cand>0）──────────────────────────
    rows = [r for r in rows if r["n_cand"] > 0 and r["total_s"] > 1e-3]
    tot = [r["total_s"] for r in rows]
    eng = [r["engine_s"] / max(r["total_s"], 1e-9) for r in rows]
    tor = [r["torch_s"] / max(r["total_s"], 1e-9) for r in rows]
    py = [r["python_s"] / max(r["total_s"], 1e-9) for r in rows]
    print("\n=== 汇总（中位；n=%d 个局面 × %d 次取中位）===" % (len(rows), int(args.reps)))
    print(f"每决策耗时: p50={statistics.median(tot) * 1e3:.1f} ms  "
          f"min={min(tot) * 1e3:.1f}  max={max(tot) * 1e3:.1f} ms")
    print(f"占比中位: 引擎 {100 * statistics.median(eng):.1f}% "
          f"| torch {100 * statistics.median(tor):.1f}% "
          f"| 纯Python {100 * statistics.median(py):.1f}%")
    print(f"绝对值中位: 引擎 {statistics.median([r['engine_s'] for r in rows]) * 1e3:.1f} ms "
          f"| torch {statistics.median([r['torch_s'] for r in rows]) * 1e3:.1f} ms "
          f"| 纯Python {statistics.median([r['python_s'] for r in rows]) * 1e3:.1f} ms")
    for key, label in (("n_advance", "advance_round"), ("n_clone", "clone"),
                       ("n_apply", "apply_operation_list"), ("n_can", "can_apply_operation"),
                       ("n_fwd", "torch 前向(最外层)"), ("n_encode", "encode_observation")):
        vals = [r[key] for r in rows]
        print(f"调用次数/决策 {label:<22} 中位 {statistics.median(vals):>8.0f}  "
              f"(min {min(vals)}, max {max(vals)})")
    by = {}
    for r in rows:
        for k, (s, n) in r["engine_by"].items():
            cur = by.setdefault(k, [0.0, 0])
            cur[0] += s
            cur[1] += n
    print("\n引擎入口分解（全部局面累计）:")
    for k, (s, n) in sorted(by.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:<22} {s * 1e3:8.1f} ms  n={n:<7} 每次 {s / max(n, 1) * 1e6:7.2f} µs")

    # 四桶（把"纯 Python"再拆出**特征编码**这一块：它是 C++ 移植的候选）
    enc = [r["encode_s"] / max(r["total_s"], 1e-9) for r in rows]
    rest = [r["python_s"] / max(r["total_s"], 1e-9) - e for r, e in zip(rows, enc)]
    print("\n四桶占比中位（把纯 Python 里的特征编码单列）:")
    print(f"  (a) 引擎 native_game   {100 * statistics.median(eng):6.1f}%  "
          f"{statistics.median([r['engine_s'] for r in rows]) * 1e3:7.1f} ms")
    print(f"  (b) torch 前向          {100 * statistics.median(tor):6.1f}%  "
          f"{statistics.median([r['torch_s'] for r in rows]) * 1e3:7.1f} ms")
    print(f"  (c) 特征编码(纯 Python) {100 * statistics.median(enc):6.1f}%  "
          f"{statistics.median([r['encode_s'] for r in rows]) * 1e3:7.1f} ms")
    print(f"  (d) 其它纯 Python       {100 * statistics.median(rest):6.1f}%  "
          f"{statistics.median([r['python_s'] - r['encode_s'] for r in rows]) * 1e3:7.1f} ms")

    # 阶段 1 / 阶段 2（部署代码自己的分段：expand_s 含 PpoMenu+s1hp+子节点构造）
    exp = [r["last_timing"].get("expand_s", 0.0) for r in rows]
    rol = [r["last_timing"].get("rollout_s", 0.0) for r in rows]
    print("\n部署代码自带的分段（search 内部）:")
    print(f"  阶段1 expand（候选菜单：PPO+s1hp+建子节点） 中位 {statistics.median(exp) * 1e3:7.2f} ms"
          f"（占决策 {100 * statistics.median([e / max(r['total_s'], 1e-9) for e, r in zip(exp, rows)]):4.1f}%）")
    print(f"  阶段2 rollout（clone+apply+advance+叶评估）中位 {statistics.median(rol) * 1e3:7.1f} ms"
          f"（占决策 {100 * statistics.median([x / max(r['total_s'], 1e-9) for x, r in zip(rol, rows)]):4.1f}%）")

    if args.json:
        Path(args.json).write_text(
            json.dumps({"rows": rows, "micro": micro_rows}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"\n[out] 逐决策读数 + 微基准 → {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
