# -*- coding: utf-8 -*-
"""闪电落点规则（半径 3 内敌蚁最多）接进部署搜索候选生成：**零影响对拍 + 开启冒烟**。

计划：`docs/plan_light_rule_wiring_20261117.md`
结果：`docs/light_rule_wiring_20261117.md`
上游证据：`docs/lightning_landing_net_vs_rule_20261117.md`（规则落点真对局 A/B 胜率 67.2%）。

## 这个脚本验什么

走**部署装配路径**（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` +
`AZAI_CAND_MODE=unified`，即 `UnifiedCandFlatSearch`），在**同一批真对局 dp** 上跑
`search()`，把下面这些**位级** dump 出来：

  · `net_fn` 的 `action_map`（sha256 + 统计量）
  · 候选 `res.bundles` / 每条候选的阶段 2 分 `mcts.last_scores` / `chosen_index` /
    `chosen_bundle` / `root_value`（浮点用 `float.hex()` ⇒ 字符串逐位可比）
  · 生成器内部 `cells[17]`（闪电合法格 + 该格的**分值**）的 sha ⇒ 「分值来源有没有被换」的
    唯一证据

三种用法：

1. **零影响**（改代码前后各跑一次，比对必须逐位相同）
   ```powershell
   $py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
   & $py -u code/test_match/probe_light_rule_wiring.py --out _tmp/lrz_before.json
   #   ← 这里改代码（接 `AZAI_CAND_LIGHT_RULE`）
   & $py -u code/test_match/probe_light_rule_wiring.py --out _tmp/lrz_after.json
   & $py -u code/test_match/probe_light_rule_wiring.py --diff _tmp/lrz_before.json _tmp/lrz_after.json
   ```
2. **接线是活的**（只把 env 打开，其余一字不改）
   ```powershell
   & $py -u code/test_match/probe_light_rule_wiring.py --rule --out _tmp/lrz_on.json
   & $py -u code/test_match/probe_light_rule_wiring.py --diff _tmp/lrz_after.json _tmp/lrz_on.json --expect-diff
   ```
3. **开启冒烟**（落点确实变了 / 全部 can_apply 通过 / 其它类未动 / 单 dp 额外耗时）
   ```powershell
   & $py -u code/test_match/probe_light_rule_wiring.py --rule --smoke --out _tmp/lrz_smoke.json
   ```

`--diff` 的**严格集合** = `STRICT_KEYS`（action_map / bundles / chosen / root_value / scores /
闪电格与分值摘要）——这就是「默认路径逐位不变」的判据。生成器 `last_stats` 里的
`light_*` 新字段只作**信息**打印：改代码前后这些字段本来就会多出来，不能算违规。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\2026智能体大赛_新2_distill")
for _p in [ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
           ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ── 部署口径的 env（**只 setdefault**；`AZAI_CAND_LIGHT_RULE` 本脚本自己不动，由 --rule 决定）──
#   K / steps_total 调小 ⇒ 每个 dp 亚秒级；其余照部署 BASE（flat + unified）。
ENV_DEFAULT = {
    "AZAI_CKPT": str(ROOT / "checkpoints" / "posnet_A_k5_m32.pt"),
    "AZAI_SEARCH": "flat",
    "AZAI_CAND_MODE": "unified",
    "AZAI_K": "16",
    "AZAI_MODE": "pos-only",
    "AZAI_POSPIN": "mc_quiet",
    "AZAI_CAND_STEPS_TOTAL": "192",
    "AZAI_FLAT_ROLLOUTS": "1",
    "AZAI_FLAT_HORIZON": "16",
    "AZAI_FLAT_BATCH": "16",
    "AZAI_FLAT_ROUNDS": "39000",
    "AZAI_FLAT_ROLLOUT_MODE": "idle",
    "AZAI_TORCH_THREADS": "1",
    "AZAI_ITERS": "64",
    "AZAI_SAMPLE_MULT": "1",
    "AZAI_CAND_VERBOSE": "0",
}
for _k, _v in ENV_DEFAULT.items():
    os.environ.setdefault(_k, _v)

# 固定的真对局 dp：(seed, round, player)。取自 `training_history/collect_v2_s1` 的 replay
# （与 `probe_e3_zero_impact.py` 同一套 replay 源）；这 11 个 dp 上闪电**门控是开的**
# （`class_legal_mask(...,'fireable')[17]` = True），且 10/11 个 dp 的 net/rule argmax 不同。
DPS = (
    (9000000, 116, 0), (9000000, 128, 0), (9000000, 163, 1), (9000000, 165, 0),
    (9000000, 219, 0), (9000000, 223, 0), (9000000, 224, 1), (9000000, 264, 1),
    (9000000, 266, 0), (9000000, 267, 0), (9000000, 307, 0),
)

LIGHTNING_CH = 17
LIGHTNING_OP = 21

# ── `--diff` 的**严格**判据：这些字段必须逐位相同（默认路径零影响）──
STRICT_KEYS = ("am", "bundles", "chosen_index", "chosen_bundle", "root_value", "scores",
               "light_n_cells", "light_cells_sha", "light_vals_sha")


# ══════════════════════════════════════════════════════════════════════════
# 位级摘要小工具
# ══════════════════════════════════════════════════════════════════════════
def _digest(a) -> str:
    import numpy as np
    arr = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:32]


def _stats(a) -> dict:
    import numpy as np
    arr = np.asarray(a, dtype=np.float64)
    return dict(shape=list(arr.shape), sum_bits=float(arr.sum()).hex(),
                min_bits=float(arr.min()).hex(), max_bits=float(arr.max()).hex(),
                sha=_digest(np.asarray(a, dtype=np.float32)))


# ══════════════════════════════════════════════════════════════════════════
# 独立于 `unified_cand` 的**参考实现**（冒烟里用来对拍生成器内部的分值）
# ══════════════════════════════════════════════════════════════════════════
def _light_radius() -> int:
    """引擎口径的闪电半径（不硬编码 3）。"""
    from SDK.utils.constants import SUPER_WEAPON_STATS, SuperWeaponType
    return int(SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].attack_range)


def _rule_counts_ref(state, player: int, xs, ys, radius: int = None):
    """参考实现：逐格用**引擎的** `hex_distance` 数半径内敌方蚂蚁（慢，但口径无争议）。"""
    from SDK.utils.geometry import hex_distance
    R = _light_radius() if radius is None else int(radius)
    ants = [(int(a.x), int(a.y)) for a in state.ants
            if int(a.player) != int(player) and a.is_alive()]
    out = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        out.append(sum(1 for (ax, ay) in ants if hex_distance(int(x), int(y), ax, ay) <= R))
    return out


def _argmax_cell_ref(xs, ys, vals) -> tuple:
    """argmax；并列按 (x,y) 字典序（np.nonzero 出来本来就是 x 主序，argmax 取第一个极大）。"""
    import numpy as np
    i = int(np.argmax(np.asarray(vals, dtype=np.float64)))
    return (int(xs[i]), int(ys[i]))


def _check_hexdist_impl(n_cells: int = 19) -> int:
    """自我校验：`unified_cand` 里的向量化 hex 距离 ≡ 引擎 `hex_distance`（全格对）。"""
    import numpy as np
    from SDK.utils.geometry import hex_distance
    from my_ai.az_intent.unified_cand import _hex_dist_np
    cells = [(x, y) for x in range(n_cells) for y in range(n_cells)]
    X = np.array([c[0] for c in cells])
    Y = np.array([c[1] for c in cells])
    got = _hex_dist_np(X[:, None], Y[:, None], X[None, :], Y[None, :])
    ref = np.array([[hex_distance(int(a), int(b), int(c), int(d)) for (c, d) in cells]
                    for (a, b) in cells])
    bad = int(np.count_nonzero(got != ref))
    print(f"[smoke] hex 距离：{n_cells*n_cells}×{n_cells*n_cells} = "
          f"{len(cells)*len(cells)} 格对，与引擎 `hex_distance` 不一致 {bad} 个", flush=True)
    return bad


# ══════════════════════════════════════════════════════════════════════════
# 取 dp / 跑一个决策
# ══════════════════════════════════════════════════════════════════════════
def _load_dp_states(dps=DPS):
    """用 `counterfactual_probe.Replayer` 把 (seed, round, player) 的决策点状态重放出来。"""
    import counterfactual_probe as cp
    cp._O = cp._engine()
    want = {(int(r), int(p)): (int(s), int(p)) for (s, r, p) in dps}
    out = {}
    by_seed = {}
    for (s, r, p) in dps:
        by_seed.setdefault(int(s), []).append((int(r), int(p)))
    for seed, keys in by_seed.items():
        rp = cp.Replayer(seed, cp._O)
        for r, st, who in rp.states():
            pl = 0 if who == "p0" else 1
            if (r, pl) in keys and (seed, r, pl) not in out:
                out[(seed, r, pl)] = st.clone()
        missing = [k for k in keys if (seed, k[0], k[1]) not in out]
        if missing:
            raise RuntimeError(f"replay 里找不到 dp seed={seed} {missing}")
    return out


def _one_dp(mcts, net_fn, st, player: int) -> dict:
    """跑**一个决策**：dump 零影响判据 + 生成器内部闪电格摘要 + 统计字段。"""
    import numpy as np

    out = dict(player=int(player), round=int(st.round_index))
    net_out = net_fn(st.clone(), player)
    out["am"] = _stats(net_out["action_map"])
    out["value"] = float(net_out["value"]).hex()

    res = mcts.search(st.clone(), player)
    out["bundles"] = [[list(map(int, op)) for op in (b or ())] for b in res.bundles]
    _ls = getattr(mcts, "last_scores", None)
    out["scores"] = ([float(v).hex() for v in np.asarray(_ls).ravel()]
                     if _ls is not None else [])
    out["chosen_index"] = int(res.chosen_index)
    out["chosen_bundle"] = [list(map(int, op)) for op in (res.chosen_bundle or ())]
    out["root_value"] = float(res.root_value).hex()

    cg = getattr(mcts, "cand_gen", None)
    c17 = (cg.cells or {}).get(LIGHTNING_CH) if cg is not None else None
    if c17 is not None:
        out["light_cells"] = [[int(a), int(b)] for a, b in zip(c17.xs.tolist(), c17.ys.tolist())]
        out["light_cells_sha"] = _digest(np.stack([c17.xs, c17.ys], axis=1).astype(np.int64))
        out["light_n_cells"] = int(len(c17))
        out["light_vals_sha"] = _digest(np.asarray(c17.vals, dtype=np.float64))
        out["light_kth0"] = list(map(int, c17.argmax_cell()))
    else:
        out.update(light_cells=[], light_cells_sha="", light_n_cells=0,
                   light_vals_sha="", light_kth0=None)

    # 生成器统计（`light_*` 是本次新增字段；改代码**前**的 dump 里它们不存在 ⇒ None）
    stt = dict(getattr(cg, "last_stats", {}) or {})
    out["stats"] = {k: stt.get(k) for k in
                    ("light_rule", "light_argmax_posnet", "light_argmax_rule",
                     "light_argmax_changed", "light_cand_n", "light_cand_posnet_n",
                     "n_pool", "n_cand", "steps", "p1_ms", "resample")}
    out["last_cand_stats"] = {k: (mcts.last_cand_stats or {}).get(k) for k in
                             ("light_chosen_posnet", "n_cand", "decide_ms", "p1_ms")}
    return out


def _smoke_one(mcts, net_fn, st, player: int, dps_label: str) -> dict:
    """开启冒烟：在**同一 dp** 上验「规则分值/落点/合法性/额外耗时」。"""
    import numpy as np
    from my_ai.decoder import make_position_masks
    from my_ai.az_intent import unified_cand as uc

    R = _light_radius()
    pm = make_position_masks(st, player, intent_decoding=False)
    xs, ys = np.nonzero(pm[LIGHTNING_CH])
    net_out = net_fn(st.clone(), player)
    am = np.asarray(net_out["action_map"], dtype=np.float32)
    posnet_vals = am[LIGHTNING_CH][xs, ys].astype(np.float64)
    ref_counts = _rule_counts_ref(st, player, xs, ys, radius=R)
    net_cell = _argmax_cell_ref(xs, ys, posnet_vals)
    rule_cell = _argmax_cell_ref(xs, ys, ref_counts)

    res = mcts.search(st.clone(), player)
    cg = mcts.cand_gen
    c17 = cg.cells.get(LIGHTNING_CH)
    row = dict(dp=dps_label, radius=int(R), n_legal_cells=int(len(xs)),
               n_ants_opp=int(sum(1 for a in st.ants
                                  if int(a.player) != int(player) and a.is_alive())),
               posnet_argmax=list(net_cell), rule_argmax=list(rule_cell),
               argmax_changed=int(tuple(net_cell) != tuple(rule_cell)))

    # ① 生成器内部的闪电分值 ≡ 参考命中数 + (x,y) 并列序编码（逐个名次对拍，见 ①b）
    got_vals = np.asarray(c17.vals, dtype=np.float64) if c17 is not None else None
    row["vals_match_ref"] = int(
        got_vals is not None
        and got_vals.shape == np.asarray(ref_counts).shape
        # 分值 = count − i·1e-9（i < 271 ⇒ 最多低 2.71e-7）⇒ 差值必须落在 [0, 3e-7]
        and bool(np.all(got_vals <= np.asarray(ref_counts, dtype=np.float64) + 0)
                 and np.all(np.asarray(ref_counts, dtype=np.float64) - got_vals <= 3e-7)))
    row["n_bad_cells"] = int(0 if got_vals is None else np.count_nonzero(
        np.abs(got_vals - np.asarray(ref_counts, dtype=np.float64)) > 3e-7))
    # ② 生成器的 argmax / 游标第 0 名 == 规则 argmax（并列按 (x,y) 字典序）
    row["gen_argmax"] = list(map(int, c17.argmax_cell())) if c17 is not None else None
    row["gen_kth0"] = list(map(int, c17.kth_cell(0))) if c17 is not None else None
    row["rule_argmax_match"] = int(row["gen_argmax"] == list(rule_cell)
                                   and row["gen_kth0"] == list(rule_cell))
    # ②b **全部名次**对拍：kth_cell(0..n-1) 必须逐格等于「命中数降序 + (x,y) 升序」
    _order = sorted(range(len(xs)), key=lambda i: (-int(ref_counts[i]), int(xs[i]), int(ys[i])))
    _ref_cells = [(int(xs[i]), int(ys[i])) for i in _order]
    _got_cells = ([tuple(map(int, c17.kth_cell(k))) for k in range(len(_ref_cells))]
                  if c17 is not None else [])
    row["n_order_bad"] = int(sum(1 for a, b in zip(_got_cells, _ref_cells) if a != b))
    row["order_match"] = int(c17 is not None and _got_cells == _ref_cells)
    # ③ posnet argmax 在规则排序里掉到第几名（越大 ⇒ 落点被搬得越远）
    row["posnet_argmax_rule_rank"] = int(c17.rank_of(net_cell)) if c17 is not None else -1
    # ④ 其它类（!= 17）的分值必须与 action_map 逐位相同（「其它类完全不动」）
    n_ch_checked = n_ch_bad = 0
    for ch, cc in (cg.cells or {}).items():
        if int(ch) == LIGHTNING_CH:
            continue
        ref_vals = np.asarray(am[int(ch)][cc.xs, cc.ys], dtype=np.float64)
        n_ch_checked += 1
        if not np.array_equal(np.asarray(cc.vals, dtype=np.float64), ref_vals):
            n_ch_bad += 1
    row.update(other_ch_checked=int(n_ch_checked), other_ch_bad=int(n_ch_bad))

    # ⑤ 候选全部 `can_apply` 通过（按束内顺序逐条复核；独立于 `_decode_group`）
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    legal_light = {(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist())}
    n_cand = n_ops = n_reject = n_light_cand = n_light_illegal = 0
    light_cells_in_cands = []
    for b in res.bundles:
        n_cand += 1
        pending = []
        for (t, a0, a1) in b:
            op = Operation(OperationType(int(t)), int(a0), int(a1))
            ok = bool(st.can_apply_operation(player, op, pending))
            n_ops += 1
            if not ok:
                n_reject += 1
            else:
                pending.append(op)
        for (t, a0, a1) in b:
            if int(t) == LIGHTNING_OP:
                n_light_cand += 1
                cell = (int(a0), int(a1))
                light_cells_in_cands.append(cell)
                if cell not in legal_light:
                    n_light_illegal += 1
    row.update(n_cand_total=int(n_cand), n_ops_checked=int(n_ops), n_cand_reject=int(n_reject),
               n_light_cand=int(n_light_cand), n_light_cand_illegal_cell=int(n_light_illegal),
               n_light_cand_at_rule_argmax=int(sum(1 for c in light_cells_in_cands
                                                   if c == tuple(rule_cell))),
               n_light_cand_at_posnet_argmax=int(sum(1 for c in light_cells_in_cands
                                                     if c == tuple(net_cell))),
               light_cand_cells=[list(c) for c in light_cells_in_cands])

    # ⑥ 单 dp 额外耗时：规则分值（命中数 + 并列序编码）+ 两次 argmax 的**新增**计算量（中位数）
    _t = []
    for _ in range(31):
        t0 = time.perf_counter()
        vals = uc.light_rule_vals(st, player, xs, ys)
        _ = (int(np.argmax(vals)), )
        _t.append((time.perf_counter() - t0) * 1000.0)
    row["extra_ms_median"] = float(np.median(_t))
    row["extra_ms_p95"] = float(np.percentile(_t, 95))
    # ⑥b 同进程**配对**的 p1_ms（off vs on 交替）⇒ 把整条新分支（分值 + 游标并列排序）的
    #    额外耗时量出来，不受机器负载影响。`light_rule` 是生成器的运行时属性，翻它等价于开/关 env。
    _off, _on = [], []
    for _ in range(2):
        cg.light_rule = False
        mcts.search(st.clone(), player)
        _off.append(float((cg.last_stats or {}).get("p1_ms", float("nan"))))
        cg.light_rule = True
        mcts.search(st.clone(), player)
        _on.append(float((cg.last_stats or {}).get("p1_ms", float("nan"))))
    cg.light_rule = True          # 复原（后续读数/下一 dp 都按"开"）
    row["p1_ms_paired_off"] = float(np.median(_off))
    row["p1_ms_paired_on"] = float(np.median(_on))
    row["p1_ms_paired_delta"] = float(row["p1_ms_paired_on"] - row["p1_ms_paired_off"])
    row["p1_ms"] = float((cg.last_stats or {}).get("p1_ms", float("nan")))

    # ⑥c 游标取格的**并列排序**开销：规则分值是整数 ⇒ 并列组很大，`kth_cell` 要多排一撮。
    #    量「每次 kth_cell 多花多少」，分两个口径：
    #      · `kth_extra_ms_actual` = 每次增量 × **本决策闪电槽的实际步数**（真实增量）；
    #      · `kth_extra_ms_upper` = 每次增量 × 本决策**全部**步数（假设步数全花在闪电上的上界）。
    #    ⚠️ 单次 2000 次的量法在本机（隔壁还在跑采集）噪声有 ±1 us、会让结论在 0.5 ms 边界上抖，
    #    所以改成 **A/B 交替跑多批、各取最小值**（min 是最不受负载漂移影响的估计量）。
    def _kth_us_pair(cc_a, cc_b, reps: int = 300, batches: int = 9):
        ta, tb = [], []
        for _ in range(batches):
            t0 = time.perf_counter()
            for _k in range(reps):
                cc_a.kth_cell(_k % max(1, len(cc_a)))
            ta.append((time.perf_counter() - t0) * 1e6 / reps)
            t0 = time.perf_counter()
            for _k in range(reps):
                cc_b.kth_cell(_k % max(1, len(cc_b)))
            tb.append((time.perf_counter() - t0) * 1e6 / reps)
        return min(ta), min(tb)

    _cc_rule = uc._ClassCells(xs, ys, uc.light_rule_vals(st, player, xs, ys))
    _cc_net = uc._ClassCells(xs, ys, posnet_vals)
    row["kth_us_rule"], row["kth_us_posnet"] = (float(v) for v in _kth_us_pair(_cc_rule, _cc_net))
    row["kth_us_delta"] = float(row["kth_us_rule"] - row["kth_us_posnet"])
    _steps = int((cg.last_stats or {}).get("steps", 0))
    row["steps"] = _steps
    # 实际有多少次 `kth_cell` 落在**闪电槽**上（游标按形状记 t ⇒ 含 17 的形状的 t × 17 的槽数）
    _n_light_steps = 0
    for _shape, _stt in (cg.cursor or {}).items():
        _n17 = sum(1 for _c in _shape if int(_c) == LIGHTNING_CH)
        if _n17:
            _n_light_steps += int(_stt.get("t", 0)) * _n17
    row["n_light_steps"] = int(_n_light_steps)
    row["kth_extra_ms_actual"] = float(max(0.0, row["kth_us_delta"]) * _n_light_steps / 1000.0)
    row["kth_extra_ms_upper"] = float(max(0.0, row["kth_us_delta"]) * _steps / 1000.0)
    row["decide_ms"] = float((mcts.last_cand_stats or {}).get("decide_ms", float("nan")))
    row["stats_light_rule"] = (cg.last_stats or {}).get("light_rule")
    row["stats_chosen_posnet"] = (mcts.last_cand_stats or {}).get("light_chosen_posnet")
    return row


# ══════════════════════════════════════════════════════════════════════════
# 运行
# ══════════════════════════════════════════════════════════════════════════
def run(out_path: str, smoke: bool) -> int:
    import torch
    torch.set_num_threads(1)
    import az_bridge_ai as br

    _rule_env = os.environ.get("AZAI_CAND_LIGHT_RULE", "")
    print(f"[lrz] env AZAI_CAND_LIGHT_RULE={_rule_env!r} "
          f"CAND_MODE={os.environ.get('AZAI_CAND_MODE')} SEARCH={os.environ.get('AZAI_SEARCH')} "
          f"K={os.environ.get('AZAI_K')} ckpt={os.environ.get('AZAI_CKPT')}", flush=True)

    if smoke:
        if str(_rule_env).strip() != "1":
            print("❌ --smoke 需要 AZAI_CAND_LIGHT_RULE=1（用 --rule 或自己设）", flush=True)
            return 2
        bad = _check_hexdist_impl()
        if bad:
            print(f"❌ 向量化 hex 距离与引擎不一致（{bad} 对）", flush=True)
            return 1

    states = _load_dp_states()
    mcts, model, feat = br.build_engine(seed=DPS[0][0], player=DPS[0][2])
    net_fn = mcts.net_fn
    rows, smoke_rows = [], []
    for (seed, rnd, pl) in DPS:
        st = states[(seed, rnd, pl)]
        label = f"seed{seed}/r{rnd}/p{pl}"
        row = _one_dp(mcts, net_fn, st, pl)
        row.update(seed=int(seed), round=int(rnd))
        rows.append(row)
        _l = (row["light_kth0"], row["stats"].get("light_argmax_changed"),
              row["stats"].get("light_cand_n"), row["stats"].get("light_cand_posnet_n"))
        print(f"  {label}: n_cand={len(row['bundles'])} chosen={row['chosen_bundle']} "
              f"root_value={row['root_value'][:12]} light_kth0={_l[0]} "
              f"changed={_l[1]} light_cand={_l[2]}/{_l[3]} "
              f"p1_ms={float(row['stats'].get('p1_ms') or 0):.1f}", flush=True)
        if smoke:
            sr = _smoke_one(mcts, net_fn, st, pl, label)
            smoke_rows.append(sr)
            print(f"      ⤷ vals_match={sr['vals_match_ref']} rule_argmax_match="
                  f"{sr['rule_argmax_match']} changed={sr['argmax_changed']} "
                  f"posnet_rank_in_rule={sr['posnet_argmax_rule_rank']} "
                  f"cand_reject={sr['n_cand_reject']} light_cand={sr['n_light_cand']} "
                  f"extra_ms={sr['extra_ms_median']*1000:.1f}us "
                  f"kthΔ={sr['kth_us_delta']:+.2f}us×{sr['n_light_steps']}步="
                  f"{sr['kth_extra_ms_actual']:.2f}ms "
                  f"p1Δ={sr['p1_ms_paired_delta']:+.1f}ms", flush=True)

    payload = dict(dps=[list(d) for d in DPS],
                   env={k: os.environ.get(k, "") for k in
                        ("AZAI_CAND_LIGHT_RULE", "AZAI_CAND_MODE", "AZAI_SEARCH", "AZAI_K",
                         "AZAI_MODE", "AZAI_FLAT_ROLLOUTS", "AZAI_FLAT_HORIZON",
                         "AZAI_FLAT_ROLLOUT_MODE")},
                   rows=rows, smoke=smoke_rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[lrz] -> {out_path}", flush=True)

    if smoke:
        return _smoke_verdict(smoke_rows)
    return 0


def _smoke_verdict(rows) -> int:
    """冒烟判据（全部硬断言，README 里逐条写了理由）。"""
    import numpy as np
    n = len(rows)
    n_changed = sum(int(r["argmax_changed"]) for r in rows)
    checks = [
        ("生成器闪电分值 ≡ 引擎命中数（差 ≤3e-7，来自并列序编码）",
         all(r["vals_match_ref"] for r in rows),
         f"{sum(r['vals_match_ref'] for r in rows)}/{n}（坏格 {sum(r['n_bad_cells'] for r in rows)} 个）"),
        ("生成器全部名次 == (命中数降序, (x,y) 升序)",
         all(r["order_match"] for r in rows),
         f"{sum(r['order_match'] for r in rows)}/{n}（错格 {sum(r['n_order_bad'] for r in rows)} 个）"),
        ("生成器 argmax / 游标第 0 名 == 规则 argmax", all(r["rule_argmax_match"] for r in rows),
         f"{sum(r['rule_argmax_match'] for r in rows)}/{n}"),
        ("落点确实变了（posnet argmax ≠ 规则 argmax）", n_changed > 0, f"{n_changed}/{n} dp"),
        ("其它类（≠17）分值 == action_map（逐位）", all(r["other_ch_bad"] == 0 for r in rows),
         f"坏 {sum(r['other_ch_bad'] for r in rows)} 个通道"),
        ("候选全部 can_apply 通过", all(r["n_cand_reject"] == 0 for r in rows),
         f"拒绝 {sum(r['n_cand_reject'] for r in rows)}/{sum(r['n_ops_checked'] for r in rows)} 条 op"),
        ("闪电候选落点都在闪电合法格里", all(r["n_light_cand_illegal_cell"] == 0 for r in rows),
         f"越界 {sum(r['n_light_cand_illegal_cell'] for r in rows)} 条"),
        ("至少有一条闪电候选落在规则 argmax 上",
         sum(r["n_light_cand_at_rule_argmax"] for r in rows) > 0,
         f"{sum(r['n_light_cand_at_rule_argmax'] for r in rows)} 条"),
        ("单 dp 额外耗时中位数 < 0.5 ms",
         float(np.max([r["extra_ms_median"] for r in rows])) < 0.5,
         f"max {1000*float(np.max([r['extra_ms_median'] for r in rows])):.1f} us"),
        ("游标并列排序的**实际**增量 < 0.5 ms",
         float(np.max([r["kth_extra_ms_actual"] for r in rows])) < 0.5,
         f"max {float(np.max([r['kth_extra_ms_actual'] for r in rows])):.3f} ms "
         f"(闪电槽步数 {min(r['n_light_steps'] for r in rows)}~{max(r['n_light_steps'] for r in rows)}，"
         f"kthΔ {min(r['kth_us_delta'] for r in rows):+.2f}~{max(r['kth_us_delta'] for r in rows):+.2f} us/次；"
         f"全步数上界 max {float(np.max([r['kth_extra_ms_upper'] for r in rows])):.2f} ms)"),
        ("统计字段 light_rule == 1", all(int(r["stats_light_rule"] or 0) == 1 for r in rows),
         f"{sum(1 for r in rows if int(r['stats_light_rule'] or 0) == 1)}/{n}"),
    ]
    ok = True
    print("\n[lrz] 冒烟判据：", flush=True)
    for name, passed, detail in checks:
        print(f"  {'✅' if passed else '❌'} {name}（{detail}）", flush=True)
        ok = ok and bool(passed)
    print(f"\n[lrz] {'✅ 全绿' if ok else '❌ 有失败项'}", flush=True)
    return 0 if ok else 1


# ══════════════════════════════════════════════════════════════════════════
# 对拍
# ══════════════════════════════════════════════════════════════════════════
def diff(a_path: str, b_path: str, expect_diff: bool = False, keys=None) -> int:
    """逐位对拍两个 dump。`keys=None` ⇒ 用本脚本的 `STRICT_KEYS`

    （建塔版 `probe_build_rule_wiring.py` 复用这个函数，只换自己的严格字段集）。
    """
    _keys = tuple(STRICT_KEYS if keys is None else keys)
    A = json.loads(Path(a_path).read_text(encoding="utf-8"))
    B = json.loads(Path(b_path).read_text(encoding="utf-8"))
    print(f"A = {a_path}  (AZAI_CAND_LIGHT_RULE={A['env'].get('AZAI_CAND_LIGHT_RULE')!r} "
          f"AZAI_CAND_BUILD_RULE={A['env'].get('AZAI_CAND_BUILD_RULE')!r})")
    print(f"B = {b_path}  (AZAI_CAND_LIGHT_RULE={B['env'].get('AZAI_CAND_LIGHT_RULE')!r} "
          f"AZAI_CAND_BUILD_RULE={B['env'].get('AZAI_CAND_BUILD_RULE')!r})")
    if len(A["rows"]) != len(B["rows"]):
        print(f"❌ 行数不同 {len(A['rows'])} vs {len(B['rows'])}")
        return 1
    n_diff = 0
    for ra, rb in zip(A["rows"], B["rows"]):
        d = [k for k in _keys if ra.get(k) != rb.get(k)]
        # 统计字段（新字段）只作信息：改代码前后本来就会多出 `light_*` / `build_*`
        sa, sb = ra.get("stats") or {}, rb.get("stats") or {}
        d_stats = [k for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)]
        tag = "同" if not d else "**不同**"
        print(f"  seed={ra['seed']} r={ra['round']} p={ra['player']}: {tag} "
              f"（严格 {len(_keys)} 字段，差异 {len(d)}：{d[:6]}）", flush=True)
        print(f"      统计字段信息差异：{d_stats[:8]}", flush=True)
        if d:
            for k in d[:6]:
                print(f"      {k}:\n        A={str(ra.get(k))[:140]}\n"
                      f"        B={str(rb.get(k))[:140]}")
        n_diff += len(d)
    same = (n_diff == 0)
    print()
    if expect_diff:
        print("✅ 期望**不同**：严格集合上确实有差异 ⇒ 接线是活的"
              if not same else
              "❌ 期望不同但逐位相同 ⇒ 接线没生效（或该批 dp 上规则与 posnet 恰好同分/同格）")
        return 0 if not same else 1
    print("✅ 严格集合逐位相同（零影响）" if same else f"❌ 有 {n_diff} 个字段不同 ⇒ 破坏了默认路径")
    return 0 if same else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--diff", nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--rule", action="store_true",
                    help="设 AZAI_CAND_LIGHT_RULE=1（等价于环境里自己设）")
    ap.add_argument("--smoke", action="store_true",
                    help="开启后的冒烟断言（要求 AZAI_CAND_LIGHT_RULE=1）")
    args = ap.parse_args()
    if args.diff:
        return diff(args.diff[0], args.diff[1], expect_diff=args.expect_diff)
    if not args.out:
        ap.error("要么 --out <path>，要么 --diff A B")
    if args.rule:
        os.environ["AZAI_CAND_LIGHT_RULE"] = "1"
    return run(args.out, smoke=args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
