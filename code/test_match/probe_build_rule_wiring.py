# -*- coding: utf-8 -*-
"""建塔落点规则（`STRATEGIC_BUILD_ORDER` 首个合法格）接进部署搜索候选生成：**零影响对拍 + 开启冒烟**。

计划：`docs/plan_build_rule_wiring_20261117.md`
结果：`docs/build_rule_wiring_20261117.md`
上游证据：`docs/build_landing_ab_20261117.md`（只建塔+HOLD 的真对局：`rule`(战略序) 对现役
位置网 **77.3% [69.4,83.7]、Δhp +3.11±0.69**；E3 赢现役 +2.20 但输规则 −1.24）。

## 这个脚本验什么

走**部署装配路径**（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` +
`AZAI_CAND_MODE=unified`，即 `UnifiedCandFlatSearch`），在**同一批真对局 dp** 上跑
`search()`，把下面这些**位级** dump 出来：

  · `net_fn` 的 `action_map`（sha256 + 统计量）
  · 候选 `res.bundles` / 每条候选的阶段 2 分 `mcts.last_scores` / `chosen_index` /
    `chosen_bundle` / `root_value`（浮点用 `float.hex()` ⇒ 字符串逐位可比）
  · 生成器内部 `cells[0]`（**建塔**合法格 + 该格的**分值**）的 sha ⇒「分值来源有没有被换」的证据

框架/工具函数直接复用闪电版 `code/test_match/probe_light_rule_wiring.py`
（`_digest` / `_stats` / `_load_dp_states` / `_argmax_cell_ref` / `diff`）。

三种用法：

1. **零影响**（改代码前后各跑一次，比对必须逐位相同）
   ```powershell
   $py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
   & $py -u code/test_match/probe_build_rule_wiring.py --out _tmp/bz_before.json
   #   ← 这里改代码（接 `AZAI_CAND_BUILD_RULE`）
   & $py -u code/test_match/probe_build_rule_wiring.py --out _tmp/bz_after.json
   & $py -u code/test_match/probe_build_rule_wiring.py --diff _tmp/bz_before.json _tmp/bz_after.json
   ```
2. **接线是活的**（只把 env 打开，其余一字不改）
   ```powershell
   & $py -u code/test_match/probe_build_rule_wiring.py --rule --out _tmp/bz_on.json
   & $py -u code/test_match/probe_build_rule_wiring.py --diff _tmp/bz_after.json _tmp/bz_on.json --expect-diff
   ```
3. **开启冒烟**（落点确实变了 / **100% 命中战略序首个合法格** / 全部 can_apply / 其它类未动 / 耗时）
   ```powershell
   & $py -u code/test_match/probe_build_rule_wiring.py --rule --smoke --out _tmp/bz_smoke.json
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

# 复用闪电版的框架（顺带把部署口径的 env default 也设好：CAND_MODE=unified / SEARCH=flat / K=16）
from probe_light_rule_wiring import (   # noqa: E402
    _argmax_cell_ref,
    _digest,
    _load_dp_states,
    _stats,
    diff as _shared_diff,
)

BUILD_CH = 0
BUILD_OP = 11

# 固定的真对局 dp：(seed, round, player)。取自 `training_history/collect_v2_s1` 的 replay
# （与闪电版同一套 replay 源）。这 11 个 dp 上**建塔门控是开的**（`cd` 无关，币够 + 有空高地），
# 且 11/11 个 dp 的 posnet argmax ≠ 战略序首个合法格（实测见文档 §5.1）。
DPS = (
    (9000000, 0, 0), (9000000, 37, 0), (9000000, 134, 0), (9000000, 158, 0),
    (9000000, 184, 0), (9000000, 204, 0), (9000000, 225, 0), (9000000, 244, 0),
    (9000000, 260, 1), (9000000, 278, 0), (9000000, 296, 0),
)

# `--diff` 的**严格**判据：这些字段必须逐位相同（默认路径零影响）
STRICT_KEYS = ("am", "bundles", "chosen_index", "chosen_bundle", "root_value", "scores",
               "build_n_cells", "build_cells_sha", "build_vals_sha")


# ══════════════════════════════════════════════════════════════════════════
# 独立于 `unified_cand` 的**参考实现**（冒烟里用来对拍生成器内部的分值/名次）
# ══════════════════════════════════════════════════════════════════════════
def _build_rank(player: int) -> dict:
    """`{(x,y): rank}`：`STRATEGIC_BUILD_ORDER[player]` 的下标（重复取最早，与 A/B 臂同口径）。"""
    from SDK.utils.constants import STRATEGIC_BUILD_ORDER
    rank: dict = {}
    for k, c in enumerate(STRATEGIC_BUILD_ORDER[int(player)]):
        rank.setdefault((int(c[0]), int(c[1])), int(k))
    return rank


def _ref_vals(player: int, xs, ys, am_vals):
    """参考分值 + 参考全序：`-rank`；不在战略序里的格给最低分，按 `action_map` 降序、并列 `(x,y)`。

    返回 `(vals, seq)`：`vals[i]` = 第 i 个合法格的分值；`seq` = **期望的名次顺序**（cell 列表）。
    """
    rank = _build_rank(player)
    n_order = len(rank)
    cells = [(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist())]
    listed = [(rank[c], i, c) for i, c in enumerate(cells) if c in rank]
    unlisted = [i for i, c in enumerate(cells) if c not in rank]
    vals = [0.0] * len(cells)
    seq = []
    for k, _i, c in sorted(listed, key=lambda t: t[0]):
        vals[_i] = -float(k)
        seq.append(c)
    # 后备格：-(L+1+名次)；名次 = action_map 降序、并列 (x,y) 字典序
    un_sorted = sorted(unlisted, key=lambda i: (-float(am_vals[i]), cells[i][0], cells[i][1]))
    for k, i in enumerate(un_sorted):
        vals[i] = -(float(n_order) + 1.0 + float(k))
        seq.append(cells[i])
    return vals, seq


def _unit_check_fallback() -> dict:
    """后备排序（不在战略序里的合法格）**单元自检**：合成输入 + 期望顺序。

    这些 dp 上真实局面里一次都没触发后备分支（合法格全在战略序内），所以这里用合成格验证：
      · 不在序里的格全部**低于**任何序内格；
      · 后备格之间按 `action_map` **降序**、同分按 `(x,y)` **字典序**；
      · 分值互不相同（`kth_cell` 不会进并列分支）。
    """
    import numpy as np
    from my_ai.az_intent.unified_cand import _ClassCells, build_rule_order, build_rule_vals

    order = build_rule_order(0)
    os_ = set(order)
    # 找两个「不在战略序里」的格（19x19 里随便挑，直到挑到）
    free = [(x, y) for x in range(19) for y in range(19) if (x, y) not in os_]
    assert len(free) >= 3, "战略序几乎覆盖全图？单元自检需要至少 3 个序外格"
    u1, u2, u3 = free[0], free[1], free[2]
    xs = np.array([order[1][0], order[3][0], u1[0], u2[0], u3[0]], dtype=np.int64)
    ys = np.array([order[1][1], order[3][1], u1[1], u2[1], u3[1]], dtype=np.int64)
    # 序内两格分值很高；u1/u2 **同分** ⇒ 按 (x,y)；u3 更低
    am = np.array([0.30, 0.20, 0.90, 0.90, 0.10], dtype=np.float64)
    got = build_rule_vals(0, xs, ys, am)
    ref_vals, ref_seq = _ref_vals(0, xs, ys, am)
    cc = _ClassCells(xs, ys, got)
    got_seq = [cc.kth_cell(k) for k in range(len(xs))]
    ok_vals = bool(np.allclose(got, np.asarray(ref_vals, dtype=np.float64)))
    ok_seq = (got_seq == ref_seq)
    ok_unique = bool(len(np.unique(got)) == got.size)
    ok_below = bool(np.all([got[i] < -float(len(order)) for i in range(2, 5)]))
    return dict(xs=xs.tolist(), ys=ys.tolist(), am=am.tolist(), got=[float(v) for v in got],
                ref=[float(v) for v in ref_vals], ref_seq=[list(c) for c in ref_seq],
                got_seq=[list(c) for c in got_seq],
                ok_vals=int(ok_vals), ok_seq=int(ok_seq), ok_unique=int(ok_unique),
                ok_below=int(ok_below))


# ══════════════════════════════════════════════════════════════════════════
# 跑一个决策 / 冒烟一个决策
# ══════════════════════════════════════════════════════════════════════════
def _one_dp(mcts, net_fn, st, player: int) -> dict:
    """跑**一个决策**：dump 零影响判据 + 生成器内部建塔格摘要 + 统计字段。"""
    import numpy as np

    out = dict(player=int(player), round=int(st.round_index))
    net_out = net_fn(st.clone(), player)
    out["am"] = _stats(net_out["action_map"])
    out["value"] = float(net_out["value"]).hex()

    res = mcts.search(st.clone(), player)
    out["bundles"] = [[list(map(int, op)) for op in (b or ())] for b in res.bundles]
    _ls = getattr(mcts, "last_scores", None)
    out["scores"] = ([float(v).hex() for v in np.asarray(_ls).ravel()] if _ls is not None else [])
    out["chosen_index"] = int(res.chosen_index)
    out["chosen_bundle"] = [list(map(int, op)) for op in (res.chosen_bundle or ())]
    out["root_value"] = float(res.root_value).hex()

    cg = getattr(mcts, "cand_gen", None)
    c0 = (cg.cells or {}).get(BUILD_CH) if cg is not None else None
    if c0 is not None:
        out["build_cells"] = [[int(a), int(b)] for a, b in zip(c0.xs.tolist(), c0.ys.tolist())]
        out["build_cells_sha"] = _digest(np.stack([c0.xs, c0.ys], axis=1).astype(np.int64))
        out["build_n_cells"] = int(len(c0))
        out["build_vals_sha"] = _digest(np.asarray(c0.vals, dtype=np.float64))
        out["build_kth0"] = list(map(int, c0.argmax_cell()))
    else:
        out.update(build_cells=[], build_cells_sha="", build_n_cells=0,
                   build_vals_sha="", build_kth0=None)

    stt = dict(getattr(cg, "last_stats", {}) or {})
    out["stats"] = {k: stt.get(k) for k in
                    ("build_rule", "build_argmax_posnet", "build_argmax_rule",
                     "build_argmax_changed", "build_cand_n", "build_cand_posnet_n",
                     "n_pool", "n_cand", "steps", "p1_ms")}
    out["last_cand_stats"] = {k: (mcts.last_cand_stats or {}).get(k) for k in
                              ("build_chosen_posnet", "n_cand", "decide_ms", "p1_ms")}
    return out


def _smoke_one(mcts, net_fn, st, player: int, label: str) -> dict:
    """开启冒烟：在**同一 dp** 上验「战略序分值 / 首个合法格 / 合法性 / 额外耗时」。"""
    import numpy as np
    from my_ai.decoder import make_position_masks
    from my_ai.az_intent import unified_cand as uc

    pm = make_position_masks(st, player, intent_decoding=False)
    xs, ys = np.nonzero(pm[BUILD_CH])
    net_out = net_fn(st.clone(), player)
    am = np.asarray(net_out["action_map"], dtype=np.float32)
    posnet_vals = am[BUILD_CH][xs, ys].astype(np.float64)
    ref_vals, ref_seq = _ref_vals(player, xs, ys, posnet_vals)
    net_cell = _argmax_cell_ref(xs, ys, posnet_vals)

    res = mcts.search(st.clone(), player)
    cg = mcts.cand_gen
    c0 = cg.cells.get(BUILD_CH)
    row = dict(dp=label, n_legal_cells=int(xs.size), n_towers=int(st.tower_count(player)),
               coins=int(st.coins[player]), posnet_argmax=list(net_cell))

    # ① 生成器分值与参考实现**逐位相等**；② 无并列；③ 全名次对拍
    got = np.asarray(c0.vals, dtype=np.float64) if c0 is not None else None
    row["vals_match"] = int(got is not None and np.array_equal(got, np.asarray(ref_vals)))
    row["n_bad_cells"] = int(0 if got is None else np.count_nonzero(got != np.asarray(ref_vals)))
    row["no_ties"] = int(got is not None and len(np.unique(got)) == got.size)
    got_seq = ([tuple(map(int, c0.kth_cell(k))) for k in range(len(ref_seq))]
               if c0 is not None else [])
    row["n_order_bad"] = int(sum(1 for a, b in zip(got_seq, ref_seq) if a != b))
    row["order_match"] = int(c0 is not None and got_seq == ref_seq)
    # ④ **必须 100%**：规则 argmax == 战略序**第一个合法格**
    rank = _build_rank(player)
    legal = [(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist())]
    listed = sorted([(rank[c], c) for c in legal if c in rank])
    first_legal = listed[0][1] if listed else (ref_seq[0] if ref_seq else None)
    row["first_strategic_legal"] = list(first_legal) if first_legal is not None else None
    row["gen_argmax"] = list(map(int, c0.argmax_cell())) if c0 is not None else None
    row["argmax_is_first_legal"] = int(row["gen_argmax"] == row["first_strategic_legal"])
    row["first_legal_rank"] = int(listed[0][0]) if listed else -1
    row["n_listed"] = int(len(listed))
    row["n_unlisted"] = int(len(legal) - len(listed))
    row["changed"] = int(tuple(net_cell) != tuple(first_legal) if first_legal else 0)
    row["posnet_is_first_legal"] = int(tuple(net_cell) == tuple(first_legal))

    # ⑤ 其它类（≠0）的分值必须与 action_map 逐位相同
    n_ch_checked = n_ch_bad = 0
    for ch, cc in (cg.cells or {}).items():
        if int(ch) == BUILD_CH:
            continue
        ref = np.asarray(am[int(ch)][cc.xs, cc.ys], dtype=np.float64)
        n_ch_checked += 1
        if not np.array_equal(np.asarray(cc.vals, dtype=np.float64), ref):
            n_ch_bad += 1
    row.update(other_ch_checked=int(n_ch_checked), other_ch_bad=int(n_ch_bad))

    # ⑥ 候选全部 `can_apply` 通过（按束内顺序逐条复核；独立于 `_decode_group`）
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    n_cand = n_ops = n_reject = n_build_cand = n_build_illegal = 0
    build_cells_in_cands = []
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
            if int(t) == BUILD_OP:
                n_build_cand += 1
                cell = (int(a0), int(a1))
                build_cells_in_cands.append(cell)
                if cell not in set(legal):
                    n_build_illegal += 1
    row.update(n_cand_total=int(n_cand), n_ops_checked=int(n_ops), n_cand_reject=int(n_reject),
               n_build_cand=int(n_build_cand), n_build_cand_illegal_cell=int(n_build_illegal),
               n_build_cand_at_first=int(sum(1 for c in build_cells_in_cands
                                             if c == tuple(first_legal))),
               n_build_cand_at_posnet=int(sum(1 for c in build_cells_in_cands
                                              if c == tuple(net_cell))))

    # ⑦ 单 dp 额外耗时：规则分值（字典查表 + 两次 argmax）的中位
    _t = []
    for _ in range(31):
        t0 = time.perf_counter()
        vals = uc.build_rule_vals(player, xs, ys, posnet_vals)
        _ = (int(np.argmax(vals)), )
        _t.append((time.perf_counter() - t0) * 1000.0)
    row["extra_ms_median"] = float(np.median(_t))
    row["n_legal_steps_hint"] = int(xs.size)
    # ⑦b 同进程**配对**的 p1_ms（off vs on 交替）⇒ 量整条新分支的额外耗时（不受机器负载影响）。
    #   `build_rule` 是生成器的运行时属性，翻它等价于开/关 env。
    _off, _on = [], []
    for _ in range(2):
        cg.build_rule = False
        mcts.search(st.clone(), player)
        _off.append(float((cg.last_stats or {}).get("p1_ms", float("nan"))))
        cg.build_rule = True
        mcts.search(st.clone(), player)
        _on.append(float((cg.last_stats or {}).get("p1_ms", float("nan"))))
    cg.build_rule = True
    row["p1_ms_paired_off"] = float(np.median(_off))
    row["p1_ms_paired_on"] = float(np.median(_on))
    row["p1_ms_paired_delta"] = float(row["p1_ms_paired_on"] - row["p1_ms_paired_off"])
    row["p1_ms"] = float((cg.last_stats or {}).get("p1_ms", float("nan")))
    row["decide_ms"] = float((mcts.last_cand_stats or {}).get("decide_ms", float("nan")))
    row["stats_build_rule"] = (cg.last_stats or {}).get("build_rule")
    row["stats_chosen_posnet"] = (mcts.last_cand_stats or {}).get("build_chosen_posnet")
    return row


# ══════════════════════════════════════════════════════════════════════════
# 运行 / 判据
# ══════════════════════════════════════════════════════════════════════════
def run(out_path: str, smoke: bool) -> int:
    import torch
    torch.set_num_threads(1)
    import az_bridge_ai as br

    _rule_env = os.environ.get("AZAI_CAND_BUILD_RULE", "")
    print(f"[bz] env AZAI_CAND_BUILD_RULE={_rule_env!r} "
          f"CAND_MODE={os.environ.get('AZAI_CAND_MODE')} SEARCH={os.environ.get('AZAI_SEARCH')} "
          f"K={os.environ.get('AZAI_K')} ckpt={os.environ.get('AZAI_CKPT')}", flush=True)
    if smoke and str(_rule_env).strip() != "1":
        print("❌ --smoke 需要 AZAI_CAND_BUILD_RULE=1（用 --rule 或自己设）", flush=True)
        return 2
    unit = _unit_check_fallback() if smoke else None
    if smoke:
        print(f"[smoke] 后备排序单元自检：vals={unit['ok_vals']} seq={unit['ok_seq']} "
              f"unique={unit['ok_unique']} below_listed={unit['ok_below']} "
              f"got={['%.1f' % v for v in unit['got']]} "
              f"seq={unit['got_seq']}", flush=True)

    states = _load_dp_states(DPS)
    mcts, model, feat = br.build_engine(seed=DPS[0][0], player=DPS[0][2])
    net_fn = mcts.net_fn
    rows, smoke_rows = [], []
    for (seed, rnd, pl) in DPS:
        st = states[(seed, rnd, pl)]
        label = f"seed{seed}/r{rnd}/p{pl}"
        row = _one_dp(mcts, net_fn, st, pl)
        row.update(seed=int(seed), round=int(rnd))
        rows.append(row)
        print(f"  {label}: n_cand={len(row['bundles'])} chosen={row['chosen_bundle']} "
              f"root_value={row['root_value'][:12]} build_kth0={row['build_kth0']} "
              f"rule={row['stats'].get('build_argmax_rule')} "
              f"changed={row['stats'].get('build_argmax_changed')} "
              f"build_cand={row['stats'].get('build_cand_n')}/"
              f"{row['stats'].get('build_cand_posnet_n')} "
              f"p1_ms={float(row['stats'].get('p1_ms') or 0):.1f}", flush=True)
        if smoke:
            sr = _smoke_one(mcts, net_fn, st, pl, label)
            smoke_rows.append(sr)
            print(f"      ⤷ vals_match={sr['vals_match']} order_match={sr['order_match']} "
                  f"argmax_is_first_legal={sr['argmax_is_first_legal']} "
                  f"first_legal={sr['first_strategic_legal']}(rank {sr['first_legal_rank']}) "
                  f"n_unlisted={sr['n_unlisted']} changed={sr['changed']} "
                  f"cand_reject={sr['n_cand_reject']} build_cand={sr['n_build_cand']} "
                  f"extra_ms={sr['extra_ms_median']*1000:.1f}us", flush=True)

    payload = dict(dps=[list(d) for d in DPS],
                   env={k: os.environ.get(k, "") for k in
                        ("AZAI_CAND_BUILD_RULE", "AZAI_CAND_MODE", "AZAI_SEARCH", "AZAI_K",
                         "AZAI_MODE", "AZAI_FLAT_ROLLOUTS", "AZAI_FLAT_HORIZON",
                         "AZAI_FLAT_ROLLOUT_MODE")},
                   rows=rows, smoke=smoke_rows, unit=unit)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[bz] -> {out_path}", flush=True)
    if smoke:
        return _smoke_verdict(smoke_rows, unit)
    return 0


def _smoke_verdict(rows, unit) -> int:
    import numpy as np
    n = len(rows)
    n_changed = sum(int(r["changed"]) for r in rows)
    n_first = sum(int(r["argmax_is_first_legal"]) for r in rows)
    checks = [
        ("**规则 argmax == 战略序第一个合法格（必须 100%）**", n_first == n, f"{n_first}/{n}"),
        ("生成器建塔分值 == 参考实现（逐位）", all(r["vals_match"] for r in rows),
         f"{sum(r['vals_match'] for r in rows)}/{n}（坏格 {sum(r['n_bad_cells'] for r in rows)} 个）"),
        ("生成器全部名次 == (战略序 rank 升序, 后备 am 降序/(x,y))",
         all(r["order_match"] for r in rows),
         f"{sum(r['order_match'] for r in rows)}/{n}（错格 {sum(r['n_order_bad'] for r in rows)} 个）"),
        ("分值无并列（kth_cell 不进并列分支）", all(r["no_ties"] for r in rows),
         f"{sum(r['no_ties'] for r in rows)}/{n}"),
        ("落点确实变了（posnet argmax ≠ 战略序首个合法格）", n_changed == n, f"{n_changed}/{n} dp"),
        ("其它类（≠0）分值 == action_map（逐位）", all(r["other_ch_bad"] == 0 for r in rows),
         f"坏 {sum(r['other_ch_bad'] for r in rows)} 个通道"),
        ("候选全部 can_apply 通过", all(r["n_cand_reject"] == 0 for r in rows),
         f"拒绝 {sum(r['n_cand_reject'] for r in rows)}/{sum(r['n_ops_checked'] for r in rows)} 条 op"),
        ("建塔候选落点都在建塔合法格里", all(r["n_build_cand_illegal_cell"] == 0 for r in rows),
         f"越界 {sum(r['n_build_cand_illegal_cell'] for r in rows)} 条"),
        ("至少有一条建塔候选落在战略序首个合法格上",
         sum(r["n_build_cand_at_first"] for r in rows) > 0,
         f"{sum(r['n_build_cand_at_first'] for r in rows)} 条"),
        ("单 dp 额外耗时中位数 < 0.1 ms",
         float(np.max([r["extra_ms_median"] for r in rows])) < 0.1,
         f"max {1000*float(np.max([r['extra_ms_median'] for r in rows])):.1f} us"),
        ("统计字段 build_rule == 1", all(int(r["stats_build_rule"] or 0) == 1 for r in rows),
         f"{sum(1 for r in rows if int(r['stats_build_rule'] or 0) == 1)}/{n}"),
        ("后备排序单元自检（合成格）", bool(unit is not None and unit["ok_vals"]
                                            and unit["ok_seq"] and unit["ok_unique"]
                                            and unit["ok_below"]),
         f"vals={unit['ok_vals']} seq={unit['ok_seq']} unique={unit['ok_unique']} "
         f"below={unit['ok_below']}" if unit else "n/a"),
    ]
    ok = True
    print("\n[bz] 冒烟判据：", flush=True)
    for name, passed, detail in checks:
        print(f"  {'✅' if passed else '❌'} {name}（{detail}）", flush=True)
        ok = ok and bool(passed)
    print(f"\n[bz] {'✅ 全绿' if ok else '❌ 有失败项'}", flush=True)
    return 0 if ok else 1


def _diff(a: str, b: str, expect_diff: bool = False) -> int:
    return _shared_diff(a, b, expect_diff=expect_diff, keys=STRICT_KEYS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--diff", nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--rule", action="store_true",
                    help="设 AZAI_CAND_BUILD_RULE=1（等价于环境里自己设）")
    ap.add_argument("--smoke", action="store_true",
                    help="开启后的冒烟断言（要求 AZAI_CAND_BUILD_RULE=1）")
    args = ap.parse_args()
    if args.diff:
        return _diff(args.diff[0], args.diff[1], expect_diff=args.expect_diff)
    if not args.out:
        ap.error("要么 --out <path>，要么 --diff A B")
    if args.rule:
        os.environ["AZAI_CAND_BUILD_RULE"] = "1"
    return run(args.out, smoke=args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
