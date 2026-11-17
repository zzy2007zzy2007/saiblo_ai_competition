# -*- coding: utf-8 -*-
"""建塔落点「决策时现算 Δhp_us@H」（`build_s1hp`）接进部署搜索候选生成：**零影响对拍 + 开启冒烟**。

结果：`docs/build_s1hp_wiring_20261117.md`
上游证据：`docs/build_s1hp_vs_rule_20261117.md`（commit `d3417c2`/`be12316`；只建塔 + HOLD 的真对局，
n=128/组、paired sides：`bs1hp32` vs 规则 **83.6% [76.2,89.0]、Δhp +4.45±0.98**；
vs 同一标签训出来的网 **92.2%**；`bs1hp64`/`bs1hp32K8` 都是 66.4% ⇒ H 更长更差、K>1 更差）。
套路来源：闪电版 `docs/light_s1hp_wiring_20261117.md` / 建塔规则版
`docs/build_rule_wiring_20261117.md`（**完全同构**，只是换了类号、op 和分值来源）。

## 这个脚本验什么

**对拍框架直接复用 `probe_build_rule_wiring.py`**（`DPS` / `_load_dp_states` / `_one_dp` /
`STRICT_KEYS` / `diff` 全部 import 过来，不复制一份口径；那个脚本本身又 import 闪电版
`probe_light_rule_wiring.py` 的 `_digest/_stats/_load_dp_states/_argmax_cell_ref/diff`），
走同一条**部署装配路径**（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` +
`AZAI_CAND_MODE=unified` = `UnifiedCandFlatSearch`），在 11 个**真对局 dp** 上跑 `search()`。

严格判据 = 建塔规则那条轴用的**同一套 9 个字段**（`am` / `bundles` / `chosen_index` /
`chosen_bundle` / `root_value` / `scores` / `build_n_cells` / `build_cells_sha` / `build_vals_sha`）
⇒ "不设 env 时默认路径逐位不变"的判据里**包含建塔格分值 sha**，正好是这次唯一会变的东西。

额外记录（只作信息，不进严格集合）：
  · `bs1hp`：`build_s1hp_{h,ms,argmax,changed,n_scored,hold_hp,apply_fail}`
  · 建塔 Δ 表结构：`b_vals_n_finite` / `b_vals_n_distinct` / `b_tie_max`（最大 Δ 并列几个格）
  · `n_ops_checked` / `n_cand_reject`（候选逐条 `can_apply_operation` 复核）
  · `n_build_cand` / `chosen_build_cell`（top-k 里 `op 11` 条数 / 选中束的建塔落点）
  · `build_chosen_s1hp`（决策级覆盖率，基准 = `build_s1hp` 的 Δ argmax）

四种用法：

1. **零影响**（改代码前后各跑一次，严格集合上必须逐位相同；两遍都**不设** env）
   ```powershell
   $py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
   & $py -u code/test_match/probe_build_s1hp_wiring.py --out _tmp/bs1_zi_before.json
   #   ← 这里改代码（接 `AZAI_CAND_BUILD_S1HP`）
   & $py -u code/test_match/probe_build_s1hp_wiring.py --out _tmp/bs1_zi_after.json
   & $py -u code/test_match/probe_build_s1hp_wiring.py --diff _tmp/bs1_zi_before.json _tmp/bs1_zi_after.json
   ```
2. **接线是活的**（只把 env 打开，其余一字不改）
   ```powershell
   & $py -u code/test_match/probe_build_s1hp_wiring.py --s1hp 32 --out _tmp/bs1_on32.json
   & $py -u code/test_match/probe_build_s1hp_wiring.py --diff _tmp/bs1_zi_after.json _tmp/bs1_on32.json --expect-diff
   ```
3. **配对读数**（落点变化率 / 单决策耗时 / can_apply / 并列率 / `build_s1hp_changed`）
   ```powershell
   & $py -u code/test_match/probe_build_s1hp_wiring.py --report _tmp/bs1_zi_after.json _tmp/bs1_on32.json
   ```
4. **独立复算冒烟**（生成器 `vals` ≡ 独立调 `light_s1hp.score_cells_s1hp_with_meta`、
   argmax 一致、其它类未动、配对 `p1_ms`）
   ```powershell
   & $py -u code/test_match/probe_build_s1hp_wiring.py --s1hp 32 --smoke
   ```
"""
from __future__ import annotations

import argparse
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

# ⚠️ 先 import 建塔规则版（它顺手 setdefault 了部署口径的 env；本脚本不覆盖这些默认值）
import probe_build_rule_wiring as bz      # noqa: E402
import probe_light_rule_wiring as lrz     # noqa: E402  （`diff` 的严格字段可换）

DPS = bz.DPS
# 两套真对局 dp：`build` = 建塔门控开着的 11 个（本轮主读数）；`light` = 闪电门控开着的 11 个
# （闪电版那套，用来量「两个 s1hp 同时开」的总耗时 —— 建塔那套里闪电门控基本不开）。
DPS_SETS = {"build": bz.DPS, "light": lrz.DPS}
STRICT_KEYS = bz.STRICT_KEYS             # 与 build_rule 那条轴**同一套**零影响判据
BUILD_CH = 0                             # **位置网类通道号**（建 BASIC）
BUILD_OP = 11                            # **op 类型号** `OperationType.BUILD_TOWER`
LEGACY_KEYS = bz.STRICT_KEYS

# 本轴的统计字段（生成器 `last_stats`；env 关 ⇒ 全 None/0）
S1HP_KEYS = ("build_s1hp_h", "build_s1hp_ms", "build_s1hp_argmax",
             "build_s1hp_changed", "build_s1hp_n_scored", "build_s1hp_hold_hp",
             "build_s1hp_apply_fail")
# 闪电那条轴的同一批字段 —— 只用来量「两个 env 同时开」的总耗时（本文 §"总耗时"）。
LIGHT_S1HP_KEYS = ("light_s1hp_h", "light_s1hp_ms", "light_s1hp_argmax",
                   "light_s1hp_changed", "light_s1hp_n_scored")


def _build_cells_of(bundle):
    """束里的**建塔**落点（`op 11` 的 (x,y) 列表）。"""
    return [(int(o[1]), int(o[2])) for o in (bundle or ()) if int(o[0]) == BUILD_OP]


def _can_apply_all(st, player: int, bundles) -> tuple[int, int]:
    """候选逐条 `can_apply_operation`（按束内顺序、空 pending 起）⇒ `(n_ops, n_reject)`。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    n_ops = n_reject = 0
    for b in bundles:
        pending = []
        for (t, a0, a1) in b:
            op = Operation(OperationType(int(t)), int(a0), int(a1))
            n_ops += 1
            if bool(st.can_apply_operation(player, op, pending)):
                pending.append(op)
            else:
                n_reject += 1
    return n_ops, n_reject


def _vals_shape(c0) -> dict:
    """建塔 `_ClassCells.vals` 的结构读数：有限值个数 / 不同值个数 / 最大值的并列个数。"""
    import numpy as np

    if c0 is None:
        return dict(b_vals_n_finite=0, b_vals_n_distinct=0, b_vals_vmax=None,
                    b_tie_max=0, b_vals_all_finite=0)
    v = np.asarray(c0.vals, dtype=np.float64)
    fin = v[np.isfinite(v)]
    if not fin.size:
        return dict(b_vals_n_finite=0, b_vals_n_distinct=0, b_vals_vmax=None,
                    b_tie_max=0, b_vals_all_finite=0)
    vmax = float(fin.max())
    return dict(b_vals_n_finite=int(fin.size),
                b_vals_n_distinct=int(len(np.unique(fin))),
                b_vals_vmax=vmax,
                b_tie_max=int(np.count_nonzero(fin == vmax)),
                b_vals_all_finite=int(fin.size == v.size))


def _one_dp(mcts, net_fn, st, player: int) -> dict:
    """跑一个决策：框架的 `bz._one_dp`（零影响判据）+ 本轴的 s1hp/合法性/Δ表读数。"""
    row = bz._one_dp(mcts, net_fn, st, player)
    cg = getattr(mcts, "cand_gen", None)
    stt = dict(getattr(cg, "last_stats", {}) or {})
    row["bs1hp"] = {k: stt.get(k) for k in S1HP_KEYS}
    row["light_s1hp"] = {k: stt.get(k) for k in LIGHT_S1HP_KEYS}
    row["build_rule_on"] = stt.get("build_rule")
    c0 = (cg.cells or {}).get(BUILD_CH) if cg is not None else None
    row.update(_vals_shape(c0))
    n_ops, n_rej = _can_apply_all(st, player,
                                  [tuple(tuple(x) for x in b) for b in row["bundles"]])
    row["n_ops_checked"] = int(n_ops)
    row["n_cand_reject"] = int(n_rej)
    row["n_build_cand"] = int(sum(len(_build_cells_of([tuple(o) for o in (b or [])]))
                                  for b in row["bundles"]))
    row["chosen_build_cell"] = ([list(c) for c in _build_cells_of(
        [tuple(o) for o in (row["chosen_bundle"] or [])])] or None)
    lcs = dict(getattr(mcts, "last_cand_stats", {}) or {})
    row["build_chosen_posnet"] = lcs.get("build_chosen_posnet")
    row["build_chosen_s1hp"] = lcs.get("build_chosen_s1hp")
    return row


def _smoke_one(mcts, net_fn, st, player: int, label: str, horizon: int) -> dict:
    """独立复算冒烟：生成器 `cells[0].vals` ≡ 另一条独立调用的 `score_cells_s1hp_with_meta`。"""
    import numpy as np
    from my_ai.decoder import make_position_masks
    from my_ai.az_intent import light_s1hp as L

    pm = make_position_masks(st, player, intent_decoding=False)
    xs, ys = np.nonzero(pm[BUILD_CH])
    net_out = net_fn(st.clone(), player)
    am = np.asarray(net_out["action_map"], dtype=np.float32)
    posnet_vals = am[BUILD_CH][xs, ys].astype(np.float64)
    posnet_cell = lrz._argmax_cell_ref(xs, ys, posnet_vals)

    res = mcts.search(st.clone(), player)
    cg = mcts.cand_gen
    c0 = (cg.cells or {}).get(BUILD_CH)
    row = dict(dp=label, h=int(horizon), n_legal_cells=int(xs.size),
               n_towers=int(st.tower_count(player)), coins=int(st.coins[player]),
               posnet_argmax=list(posnet_cell))

    # ① **独立复算**（不经过生成器）：同样的 helper，`prescreen=False` ⇒ 全部合法格都算
    t0 = time.perf_counter()
    d_ref, meta = L.score_cells_s1hp_with_meta(
        st, player, pm[BUILD_CH], horizon=horizon, topk=0, prescreen=False,
        make_op=L.make_build_op)
    row["ref_ms"] = (time.perf_counter() - t0) * 1000.0
    ref_vals = np.full(xs.shape, -np.inf, dtype=np.float64)
    for i, (x, y) in enumerate(zip(xs.tolist(), ys.tolist())):
        ref_vals[i] = float(d_ref.get((int(x), int(y)), -np.inf))
    ref_cell = lrz._argmax_cell_ref(xs, ys, ref_vals)
    row["ref_n_scored"] = int(meta["n_scored"])
    row["ref_apply_fail"] = int(meta["apply_fail"])
    row["ref_hold_hp"] = int(meta["hold_hp"])
    row["ref_argmax"] = list(ref_cell)
    row["ref_n_finite"] = int(np.count_nonzero(np.isfinite(ref_vals)))
    row["ref_n_tie_max"] = int(np.count_nonzero(ref_vals == np.max(ref_vals)))

    # ② 生成器分值与独立复算**逐位相等**（含 -inf 的位置）
    got = np.asarray(c0.vals, dtype=np.float64) if c0 is not None else None
    row["vals_match"] = int(got is not None and got.shape == ref_vals.shape
                            and np.array_equal(got, ref_vals))
    row["n_bad_cells"] = int(0 if got is None else np.count_nonzero(got != ref_vals))
    row["gen_argmax"] = list(map(int, c0.argmax_cell())) if c0 is not None else None
    row["gen_kth0"] = list(map(int, c0.kth_cell(0))) if c0 is not None else None
    row["argmax_match"] = int(row["gen_argmax"] == list(ref_cell)
                              and row["gen_kth0"] == list(ref_cell))
    # ③ 合法格集合 == `make_position_masks` 的建塔掩码（s1hp 一格都不动）
    row["cells_same_as_mask"] = int(
        c0 is not None and [int(x) for x in c0.xs.tolist()] == [int(x) for x in xs.tolist()]
        and [int(y) for y in c0.ys.tolist()] == [int(y) for y in ys.tolist()])
    # ④ 其它类（≠0）的分值必须与 action_map 逐位相同
    n_ch_checked = n_ch_bad = 0
    for ch, cc in (cg.cells or {}).items():
        if int(ch) == BUILD_CH:
            continue
        ref = np.asarray(am[int(ch)][cc.xs, cc.ys], dtype=np.float64)
        n_ch_checked += 1
        if not np.array_equal(np.asarray(cc.vals, dtype=np.float64), ref):
            n_ch_bad += 1
    row.update(other_ch_checked=int(n_ch_checked), other_ch_bad=int(n_ch_bad))
    # ⑤ 候选全部 can_apply + 建塔候选落点都在建塔合法格里
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    legal = {(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist())}
    n_cand = n_ops = n_reject = n_bcand = n_billegal = 0
    b_cells = []
    for b in res.bundles:
        n_cand += 1
        pending = []
        for (t, a0, a1) in b:
            op = Operation(OperationType(int(t)), int(a0), int(a1))
            n_ops += 1
            if bool(st.can_apply_operation(player, op, pending)):
                pending.append(op)
            else:
                n_reject += 1
        for (t, a0, a1) in b:
            if int(t) == BUILD_OP:
                n_bcand += 1
                cell = (int(a0), int(a1))
                b_cells.append(cell)
                n_billegal += int(cell not in legal)
    row.update(n_cand_total=int(n_cand), n_ops_checked=int(n_ops), n_cand_reject=int(n_reject),
               n_build_cand=int(n_bcand), n_build_cand_illegal_cell=int(n_billegal),
               n_build_cand_at_ref=int(sum(1 for c in b_cells if c == tuple(ref_cell))),
               n_build_cand_at_posnet=int(sum(1 for c in b_cells if c == tuple(posnet_cell))))
    # ⑥ 统计字段：`build_s1hp_ms` / `argmax` / `changed`
    stt = dict(cg.last_stats or {})
    row["stats_build_s1hp_h"] = stt.get("build_s1hp_h")
    row["stats_build_s1hp_ms"] = stt.get("build_s1hp_ms")
    row["stats_build_s1hp_argmax"] = stt.get("build_s1hp_argmax")
    row["stats_build_s1hp_changed"] = stt.get("build_s1hp_changed")
    row["stats_build_s1hp_n_scored"] = stt.get("build_s1hp_n_scored")
    row["stats_build_s1hp_apply_fail"] = stt.get("build_s1hp_apply_fail")
    row["changed_vs_posnet"] = int(tuple(ref_cell) != tuple(posnet_cell))
    row["n_posnet_rank"] = int(c0.rank_of(posnet_cell)) if c0 is not None else -1
    # ⑦ 同进程**配对** `p1_ms`（off ↔ on 交替；`build_s1hp_h` 是运行时属性，翻它等价于开/关 env）
    _off, _on = [], []
    for _ in range(2):
        cg.build_s1hp_h = 0
        mcts.search(st.clone(), player)
        _off.append(float((cg.last_stats or {}).get("p1_ms", float("nan"))))
        cg.build_s1hp_h = int(horizon)
        mcts.search(st.clone(), player)
        _on.append(float((cg.last_stats or {}).get("p1_ms", float("nan"))))
    cg.build_s1hp_h = int(horizon)          # 复原
    row["p1_ms_paired_off"] = float(np.median(_off))
    row["p1_ms_paired_on"] = float(np.median(_on))
    row["p1_ms_paired_delta"] = float(row["p1_ms_paired_on"] - row["p1_ms_paired_off"])
    row["p1_ms"] = float((cg.last_stats or {}).get("p1_ms", float("nan")))
    row["decide_ms"] = float((mcts.last_cand_stats or {}).get("decide_ms", float("nan")))
    row["build_chosen_s1hp"] = (mcts.last_cand_stats or {}).get("build_chosen_s1hp")
    row["build_chosen_posnet"] = (mcts.last_cand_stats or {}).get("build_chosen_posnet")
    return row


def run(out_path: str, smoke: bool = False, dps_name: str = "build") -> int:
    import torch
    torch.set_num_threads(1)
    import az_bridge_ai as br

    _h_env = os.environ.get("AZAI_CAND_BUILD_S1HP", "")
    print(f"[bs1w] env AZAI_CAND_BUILD_S1HP={_h_env!r} "
          f"AZAI_CAND_BUILD_RULE={os.environ.get('AZAI_CAND_BUILD_RULE','')!r} "
          f"CAND_MODE={os.environ.get('AZAI_CAND_MODE')} SEARCH={os.environ.get('AZAI_SEARCH')} "
          f"K={os.environ.get('AZAI_K')} steps_total={os.environ.get('AZAI_CAND_STEPS_TOTAL')} "
          f"ckpt={os.environ.get('AZAI_CKPT')}", flush=True)
    if smoke and str(_h_env).strip() in ("", "0"):
        print("❌ --smoke 需要 AZAI_CAND_BUILD_S1HP=<H>（用 --s1hp 32 或自己设）", flush=True)
        return 2
    horizon = int(str(_h_env).strip() or 0)
    dps = DPS_SETS[str(dps_name)]
    print(f"[bs1w] dp 集合 = {dps_name}（{len(dps)} 个）", flush=True)
    states = lrz._load_dp_states(dps)
    mcts, _model, _feat = br.build_engine(seed=dps[0][0], player=dps[0][2])
    net_fn = mcts.net_fn
    rows, smoke_rows = [], []
    for (seed, rnd, pl) in dps:
        st = states[(seed, rnd, pl)]
        label = f"seed{seed}/r{rnd}/p{pl}"
        row = _one_dp(mcts, net_fn, st, pl)
        row.update(seed=int(seed), round=int(rnd))
        rows.append(row)
        s1 = row["bs1hp"]
        print(f"  {label}: n_cand={len(row['bundles'])} build_cand={row['n_build_cand']} "
              f"chosen={row['chosen_bundle']} build@chosen={row['chosen_build_cell']} "
              f"bs1hp(h={s1.get('build_s1hp_h')} ms={s1.get('build_s1hp_ms')} "
              f"argmax={s1.get('build_s1hp_argmax')} changed={s1.get('build_s1hp_changed')} "
              f"n_scored={s1.get('build_s1hp_n_scored')}) "
              f"Δdiv={row['b_vals_n_distinct']} tie_max={row['b_tie_max']} "
              f"cand_reject={row['n_cand_reject']}/{row['n_ops_checked']}", flush=True)
        if smoke:
            sr = _smoke_one(mcts, net_fn, st, pl, label, horizon)
            smoke_rows.append(sr)
            print(f"      ⤷ vals_match={sr['vals_match']} argmax_match={sr['argmax_match']} "
                  f"ref={sr['ref_argmax']} posnet={sr['posnet_argmax']} "
                  f"changed={sr['changed_vs_posnet']} n_finite={sr['ref_n_finite']}/"
                  f"{sr['n_legal_cells']} tie_max={sr['ref_n_tie_max']} "
                  f"ms={sr['stats_build_s1hp_ms']} p1Δ={sr['p1_ms_paired_delta']:+.1f}ms "
                  f"cand_reject={sr['n_cand_reject']}/{sr['n_ops_checked']}", flush=True)

    payload = dict(dps=[list(d) for d in dps], dps_set=str(dps_name),
                   env={k: os.environ.get(k, "") for k in
                        ("AZAI_CAND_BUILD_S1HP", "AZAI_CAND_BUILD_RULE",
                         "AZAI_CAND_LIGHT_S1HP", "AZAI_CAND_LIGHT_RULE", "AZAI_CAND_MODE",
                         "AZAI_SEARCH", "AZAI_K", "AZAI_CAND_STEPS_TOTAL", "AZAI_MODE",
                         "AZAI_FLAT_ROLLOUTS", "AZAI_FLAT_HORIZON", "AZAI_FLAT_ROLLOUT_MODE")},
                   rows=rows, smoke=smoke_rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[bs1w] -> {out_path}", flush=True)
    if smoke:
        return _smoke_verdict(smoke_rows)
    return 0


def _smoke_verdict(rows) -> int:
    import numpy as np
    n = len(rows)
    ms = np.asarray([r["stats_build_s1hp_ms"] for r in rows if r["stats_build_s1hp_ms"]],
                    dtype=np.float64)
    # 多行表达式不能塞进 f-string（Python < 3.12）⇒ 先算好
    n_changed_ok = sum(1 for r in rows
                       if int(r["stats_build_s1hp_changed"] or 0) == int(r["changed_vs_posnet"]))
    n_argmax_ok = sum(1 for r in rows
                      if list(r["stats_build_s1hp_argmax"] or []) == list(r["ref_argmax"]))
    checks = [
        ("独立复算 == 生成器 `cells[0].vals`（逐位，含 -inf 位置）",
         all(r["vals_match"] for r in rows),
         f"{sum(r['vals_match'] for r in rows)}/{n}（坏格 {sum(r['n_bad_cells'] for r in rows)} 个）"),
        ("生成器 argmax / 游标第 0 名 == 独立复算 argmax（并列 (x,y) 字典序）",
         all(r["argmax_match"] for r in rows), f"{sum(r['argmax_match'] for r in rows)}/{n}"),
        ("不预筛 ⇒ 全部合法格都打上了分（无 -inf）",
         all(r["ref_n_finite"] == r["n_legal_cells"] for r in rows),
         f"{sum(1 for r in rows if r['ref_n_finite'] == r['n_legal_cells'])}/{n}"
         f"（有限值 {min(r['ref_n_finite'] for r in rows)}~{max(r['ref_n_finite'] for r in rows)}，"
         f"合法格 {min(r['n_legal_cells'] for r in rows)}~{max(r['n_legal_cells'] for r in rows)}）"),
        ("建塔合法格集合 == `make_position_masks[0]`（s1hp 一格都不动）",
         all(r["cells_same_as_mask"] for r in rows),
         f"{sum(r['cells_same_as_mask'] for r in rows)}/{n}"),
        ("落点确实变了（Δ argmax ≠ posnet argmax）",
         sum(int(r["changed_vs_posnet"]) for r in rows) > 0,
         f"{sum(int(r['changed_vs_posnet']) for r in rows)}/{n} dp"),
        ("其它类（≠0）分值 == action_map（逐位）", all(r["other_ch_bad"] == 0 for r in rows),
         f"坏 {sum(r['other_ch_bad'] for r in rows)} 个通道"),
        ("候选全部 can_apply 通过", all(r["n_cand_reject"] == 0 for r in rows),
         f"拒绝 {sum(r['n_cand_reject'] for r in rows)}/{sum(r['n_ops_checked'] for r in rows)} 条 op"),
        ("建塔候选落点都在建塔合法格里", all(r["n_build_cand_illegal_cell"] == 0 for r in rows),
         f"越界 {sum(r['n_build_cand_illegal_cell'] for r in rows)} 条"),
        ("clone 上 can_apply 失败（helper `meta.apply_fail`）",
         sum(int(r["ref_apply_fail"]) for r in rows) == 0,
         f"合计 {sum(int(r['ref_apply_fail']) for r in rows)}"),
        ("统计字段 `build_s1hp_h` == 请求的 H",
         all(int(r["stats_build_s1hp_h"] or 0) == int(r["h"]) for r in rows),
         f"{sorted({int(r['stats_build_s1hp_h'] or 0) for r in rows})}（请求 {rows[0]['h']}）"),
        ("`build_s1hp_changed` ≡ (Δ argmax ≠ posnet argmax)",
         all(int(r["stats_build_s1hp_changed"] or 0) == int(r["changed_vs_posnet"]) for r in rows),
         f"{n_changed_ok}/{n}"),
        ("统计字段 `build_s1hp_argmax` == 独立复算 argmax",
         all(list(r["stats_build_s1hp_argmax"] or []) == list(r["ref_argmax"]) for r in rows),
         f"{n_argmax_ok}/{n}"),
        ("单决策 `build_s1hp_ms` 落在 100–400 ms",
         bool(ms.size) and 100.0 <= float(ms.mean()) <= 400.0,
         f"mean {ms.mean():.1f} / p50 {np.percentile(ms, 50):.1f} / "
         f"p95 {np.percentile(ms, 95):.1f} / max {ms.max():.1f}"),
        ("单决策 `build_s1hp_ms` < 600 ms（warning 阈值）",
         bool(ms.size) and float(ms.max()) < 600.0, f"max {ms.max():.1f} ms"),
    ]
    ok = True
    print("\n[bs1w] 冒烟判据：", flush=True)
    for name, passed, detail in checks:
        print(f"  {'✅' if passed else '❌'} {name}（{detail}）", flush=True)
        ok = ok and bool(passed)
    print(f"\n[bs1w] {'✅ 全绿' if ok else '❌ 有失败项'}", flush=True)
    return 0 if ok else 1


def diff(a_path: str, b_path: str, expect_diff: bool = False) -> int:
    """严格集合（= `probe_build_rule_wiring.STRICT_KEYS`）逐位对拍。"""
    A = json.loads(Path(a_path).read_text(encoding="utf-8"))
    B = json.loads(Path(b_path).read_text(encoding="utf-8"))
    print(f"A = {a_path}  (AZAI_CAND_BUILD_S1HP={A['env'].get('AZAI_CAND_BUILD_S1HP')!r} "
          f"AZAI_CAND_BUILD_RULE={A['env'].get('AZAI_CAND_BUILD_RULE')!r})")
    print(f"B = {b_path}  (AZAI_CAND_BUILD_S1HP={B['env'].get('AZAI_CAND_BUILD_S1HP')!r} "
          f"AZAI_CAND_BUILD_RULE={B['env'].get('AZAI_CAND_BUILD_RULE')!r})")
    return lrz.diff(a_path, b_path, expect_diff=expect_diff, keys=STRICT_KEYS)


def report(off_path: str, on_path: str) -> int:
    """配对读数：落点变化率 / 单决策耗时 / can_apply / 并列率 / `build_s1hp_changed`。"""
    import numpy as np

    A = json.loads(Path(off_path).read_text(encoding="utf-8"))
    B = json.loads(Path(on_path).read_text(encoding="utf-8"))
    print(f"off = {off_path}（AZAI_CAND_BUILD_S1HP={A['env'].get('AZAI_CAND_BUILD_S1HP')!r}）")
    print(f"on  = {on_path}（AZAI_CAND_BUILD_S1HP={B['env'].get('AZAI_CAND_BUILD_S1HP')!r}）")
    rows = list(zip(A["rows"], B["rows"]))
    n = len(rows)
    ms, hs, nscored, holdhp, afail = [], [], [], [], []
    n_changed = 0
    n_pair_build = n_pair_build_diff = 0
    n_cand_diff = n_chosen_diff = n_valsdiff = 0
    n_reject = n_ops = n_build_cand = n_tie = n_tie_cells = 0
    n_changed_bad = 0
    n_cells_sha_diff = 0
    print("\n  dp | posnet argmax → Δhp argmax | changed | ms | 选中建塔落点 off → on | "
          "Δ不同值/最大Δ并列")
    for (ra, rb) in rows:
        s = rb.get("bs1hp") or {}
        bstats = rb.get("stats") or {}
        ch = int(s.get("build_s1hp_changed") or 0)
        n_changed += ch
        if s.get("build_s1hp_ms") is not None:
            ms.append(float(s["build_s1hp_ms"]))
        if s.get("build_s1hp_h") is not None:
            hs.append(int(s["build_s1hp_h"]))
        nscored.append(int(s.get("build_s1hp_n_scored") or 0))
        holdhp.append(s.get("build_s1hp_hold_hp"))
        afail.append(int(s.get("build_s1hp_apply_fail") or 0))
        n_reject += int(rb.get("n_cand_reject") or 0)
        n_ops += int(rb.get("n_ops_checked") or 0)
        n_build_cand += int(rb.get("n_build_cand") or 0)
        n_cand_diff += int(ra.get("bundles") != rb.get("bundles"))
        n_chosen_diff += int(ra.get("chosen_bundle") != rb.get("chosen_bundle"))
        n_valsdiff += int(ra.get("build_vals_sha") != rb.get("build_vals_sha"))
        n_cells_sha_diff += int(ra.get("build_cells_sha") != rb.get("build_cells_sha"))
        n_tie += int(int(rb.get("b_tie_max") or 0) > 1)
        n_tie_cells += int(rb.get("b_tie_max") or 0)
        co = {tuple(c) for c in (ra.get("chosen_build_cell") or [])}
        cn = {tuple(c) for c in (rb.get("chosen_build_cell") or [])}
        if co or cn:
            n_pair_build += 1
            n_pair_build_diff += int(co != cn)
        _pa, _am = bstats.get("build_argmax_posnet"), s.get("build_s1hp_argmax")
        n_changed_bad += int(ch != int(_pa != _am))
        print(f"  seed{ra['seed']}/r{ra['round']}/p{ra['player']} | {_pa} → {_am} | {ch} | "
              f"{(s.get('build_s1hp_ms') or 0):.0f} | {sorted(co)} → {sorted(cn)} | "
              f"{rb.get('b_vals_n_distinct')}/{rb.get('b_tie_max')}")
    ms_a = np.asarray(ms, dtype=np.float64)
    _req_h = str(B["env"].get("AZAI_CAND_BUILD_S1HP") or "").strip()
    req_h = int(_req_h) if _req_h.isdigit() else None
    print("\n[bs1w] 冒烟读数：")
    checks = [
        ("统计字段 build_s1hp_h 恒 = 请求的 H", bool(hs) and set(hs) == {req_h},
         f"{sorted(set(hs))}（请求 {req_h}）"),
        ("`build_s1hp_changed` ≡ (Δ argmax ≠ posnet argmax)", n_changed_bad == 0,
         f"不自洽 {n_changed_bad}/{n} dp"),
        ("落点 argmax 变化率（Δhp argmax ≠ posnet argmax）", n_changed > 0,
         f"{n_changed}/{n} dp"),
        ("**选中束**的建塔落点变化率（配对：至少一臂建了塔的 dp）",
         n_pair_build_diff > 0, f"{n_pair_build_diff}/{n_pair_build} dp"),
        ("建塔合法格集合 sha **一次都没变**", n_cells_sha_diff == 0,
         f"{n - n_cells_sha_diff}/{n} dp 相同"),
        ("建塔格**分值** sha 变了", n_valsdiff == n, f"{n_valsdiff}/{n} dp"),
        ("候选集 `bundles` 有变化的 dp", True, f"{n_cand_diff}/{n}（信息）"),
        ("**选中动作**有变化的 dp", True, f"{n_chosen_diff}/{n}（信息）"),
        ("候选全部 can_apply 通过", n_reject == 0, f"拒绝 {n_reject}/{n_ops} 条 op"),
        ("单决策 `build_s1hp_ms` 落在 100–400 区间",
         bool(ms_a.size) and 100.0 <= float(ms_a.mean()) <= 400.0,
         f"mean {ms_a.mean():.1f} / p50 {np.percentile(ms_a, 50):.1f} / "
         f"p95 {np.percentile(ms_a, 95):.1f} / max {ms_a.max():.1f}"),
        ("单决策 `build_s1hp_ms` < 600 ms（warning 阈值）",
         bool(ms_a.size) and float(ms_a.max()) < 600.0, f"max {ms_a.max():.1f} ms"),
        ("每决策打分的候选数（= clone 次数）", True,
         f"min {min(nscored)} max {max(nscored)} mean {np.mean(nscored):.1f}"),
        ("clone 上 can_apply 失败（helper meta.apply_fail）", sum(afail) == 0,
         f"合计 {sum(afail)}"),
        ("**最大 Δ 并列**的 dp 数（并列 ≥2 格）", True,
         f"{n_tie}/{n} dp（平均并列 {n_tie_cells/max(1,n):.1f} 格）"),
        ("进 top-k 的建塔候选条数（on）", n_build_cand > 0, f"{n_build_cand} 条"),
        ("HOLD 基线 hp（Δ 表的地板；0 ⇒ 该决策可能退化）", True,
         f"{[None if h is None else int(h) for h in holdhp]}"),
    ]
    ok = True
    for name, passed, detail in checks:
        print(f"  {'✅' if passed else '❌'} {name}（{detail}）")
        ok = ok and bool(passed)
    print(f"\n[bs1w] {'✅ 全绿' if ok else '❌ 有失败项'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--diff", nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--report", nargs=2, default=None, metavar=("OFF", "ON"))
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--s1hp", type=int, default=None,
                    help="设 AZAI_CAND_BUILD_S1HP=<H>（等价于环境里自己设）")
    ap.add_argument("--smoke", action="store_true",
                    help="独立复算冒烟（要求 AZAI_CAND_BUILD_S1HP>0）")
    ap.add_argument("--dps", choices=sorted(DPS_SETS), default="build",
                    help="dp 集合：build = 建塔门控开着的 11 个（默认）；"
                         "light = 闪电门控开着的 11 个（量两个 s1hp 同时开的总耗时用）")
    args = ap.parse_args()
    if args.report:
        return report(args.report[0], args.report[1])
    if args.diff:
        return diff(args.diff[0], args.diff[1], expect_diff=args.expect_diff)
    if not args.out:
        ap.error("要么 --out <path>，要么 --diff A B / --report OFF ON")
    if args.s1hp is not None:
        os.environ["AZAI_CAND_BUILD_S1HP"] = str(int(args.s1hp))
    return run(args.out, smoke=args.smoke, dps_name=args.dps)


if __name__ == "__main__":
    raise SystemExit(main())
