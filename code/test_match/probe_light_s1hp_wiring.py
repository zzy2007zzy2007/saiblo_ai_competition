# -*- coding: utf-8 -*-
"""闪电落点「现算 Δhp_us@H」（s1hp）接进部署搜索候选生成：**零影响对拍 + 开启冒烟**。

计划/结果：`docs/light_s1hp_wiring_20261117.md`
上游证据：`docs/lightning_s1hp_vs_rule_20261117.md`（s1hp32 vs 规则 75.0%，Δhp +7.00 ± 0.78）

## 这个脚本验什么

**对拍框架直接复用 `probe_light_rule_wiring.py`**（`DPS` / `_load_dp_states` / `_one_dp` /
`_stats` / `_digest` / `STRICT_KEYS` 全部 import 过来，不复制一份口径），走同一条**部署装配路径**
（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` + `AZAI_CAND_MODE=unified`
= `UnifiedCandFlatSearch`），在 11 个**真对局 dp** 上跑 `search()`，额外记录：

  · `s1hp`：`light_s1hp_h / light_s1hp_ms / light_s1hp_argmax / light_s1hp_changed`
    （生成器 `last_stats` 的新字段；env 关 ⇒ 恒 `None/0`）
  · `chosen_light_cell`：本决策**选中束**里的闪电落点（没有闪电 ⇒ `None`）
  · `n_cand_reject` / `n_ops_checked`：候选逐条 `can_apply_operation` 复核（按束内顺序、空 pending）

三种用法：

1. **零影响**（改代码前后各跑一次，严格集合上必须逐位相同；两遍都**不设** env）
   ```powershell
   & $py -u code/test_match/probe_light_s1hp_wiring.py --out _tmp/s1hp_zi_before.json
   #   ← 这里改代码（接 `AZAI_CAND_LIGHT_S1HP`）
   & $py -u code/test_match/probe_light_s1hp_wiring.py --out _tmp/s1hp_zi_after.json
   & $py -u code/test_match/probe_light_s1hp_wiring.py --diff _tmp/s1hp_zi_before.json _tmp/s1hp_zi_after.json
   ```
2. **接线是活的**（只把 env 打开，其余一字不改）
   ```powershell
   & $py -u code/test_match/probe_light_s1hp_wiring.py --s1hp 32 --out _tmp/s1hp_on.json
   & $py -u code/test_match/probe_light_s1hp_wiring.py --diff _tmp/s1hp_zi_after.json _tmp/s1hp_on.json --expect-diff
   ```
3. **冒烟读数**（落点变化率 / 单决策耗时 / can_apply / `light_s1hp_changed`；配对读 off↔on）
   ```powershell
   & $py -u code/test_match/probe_light_s1hp_wiring.py --report _tmp/s1hp_zi_after.json _tmp/s1hp_on.json
   ```
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(r"D:\2026智能体大赛_新2_distill")
for _p in [ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
           ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ⚠️ 先 import 框架（它顺手 setdefault 了部署口径的 env；本脚本不覆盖这些默认值）
import probe_light_rule_wiring as base  # noqa: E402

STRICT_KEYS = base.STRICT_KEYS          # 与 light_rule 那条轴**同一套**零影响判据
LIGHTNING_OP = 21

# s1hp 的统计字段（生成器 `last_stats`；env 关 ⇒ 全 None/0）
S1HP_KEYS = ("light_s1hp_h", "light_s1hp_ms", "light_s1hp_argmax",
             "light_s1hp_changed", "light_s1hp_n_scored", "light_s1hp_hold_hp",
             "light_s1hp_apply_fail")


def _light_cells_of(bundle):
    """束里的闪电落点（`op 21` 的 (x,y) 列表）。"""
    return [(int(o[1]), int(o[2])) for o in (bundle or ()) if int(o[0]) == LIGHTNING_OP]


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


def _one_dp(mcts, net_fn, st, player: int) -> tuple[dict, dict]:
    """跑一个决策：框架的 `base._one_dp`（零影响判据）+ 本轴的 s1hp/合法性读数。"""
    row = base._one_dp(mcts, net_fn, st, player)
    cg = getattr(mcts, "cand_gen", None)
    stt = dict(getattr(cg, "last_stats", {}) or {})
    row["s1hp"] = {k: stt.get(k) for k in S1HP_KEYS}
    row["chosen_light_cell"] = ([list(c) for c in _light_cells_of(
        [tuple(o) for o in (row["chosen_bundle"] or [])])] or None)
    n_ops, n_rej = _can_apply_all(st, player, [tuple(tuple(x) for x in b) for b in row["bundles"]])
    row["n_ops_checked"] = int(n_ops)
    row["n_cand_reject"] = int(n_rej)
    row["n_light_cand"] = int(sum(len(_light_cells_of([tuple(o) for o in (b or [])]))
                                  for b in row["bundles"]))
    return row, stt


def run(out_path: str) -> int:
    import torch
    torch.set_num_threads(1)
    import az_bridge_ai as br

    print(f"[s1hpw] env AZAI_CAND_LIGHT_S1HP={os.environ.get('AZAI_CAND_LIGHT_S1HP')!r} "
          f"CAND_MODE={os.environ.get('AZAI_CAND_MODE')} SEARCH={os.environ.get('AZAI_SEARCH')} "
          f"K={os.environ.get('AZAI_K')} steps_total={os.environ.get('AZAI_CAND_STEPS_TOTAL')} "
          f"ckpt={os.environ.get('AZAI_CKPT')}", flush=True)
    states = base._load_dp_states()
    mcts, _model, _feat = br.build_engine(seed=base.DPS[0][0], player=base.DPS[0][2])
    net_fn = mcts.net_fn
    rows = []
    for (seed, rnd, pl) in base.DPS:
        st = states[(seed, rnd, pl)]
        row, _stt = _one_dp(mcts, net_fn, st, pl)
        row.update(seed=int(seed), round=int(rnd))
        rows.append(row)
        s1 = row["s1hp"]
        print(f"  seed{seed}/r{rnd}/p{pl}: n_cand={len(row['bundles'])} "
              f"chosen={row['chosen_bundle']} light@chosen={row['chosen_light_cell']} "
              f"s1hp(h={s1.get('light_s1hp_h')} ms={s1.get('light_s1hp_ms')} "
              f"argmax={s1.get('light_s1hp_argmax')} changed={s1.get('light_s1hp_changed')}) "
              f"cand_reject={row['n_cand_reject']}/{row['n_ops_checked']}", flush=True)
    payload = dict(dps=[list(d) for d in base.DPS],
                   env={k: os.environ.get(k, "") for k in
                        ("AZAI_CAND_LIGHT_RULE", "AZAI_CAND_LIGHT_S1HP", "AZAI_CAND_MODE",
                         "AZAI_SEARCH", "AZAI_K", "AZAI_CAND_STEPS_TOTAL", "AZAI_MODE",
                         "AZAI_FLAT_ROLLOUTS", "AZAI_FLAT_HORIZON", "AZAI_FLAT_ROLLOUT_MODE")},
                   rows=rows, smoke=[])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[s1hpw] -> {out_path}", flush=True)
    return 0


def diff(a_path: str, b_path: str, expect_diff: bool = False) -> int:
    """严格集合（= `probe_light_rule_wiring.STRICT_KEYS`）逐位对拍。"""
    A = json.loads(Path(a_path).read_text(encoding="utf-8"))
    B = json.loads(Path(b_path).read_text(encoding="utf-8"))
    print(f"A = {a_path}  (AZAI_CAND_LIGHT_S1HP={A['env'].get('AZAI_CAND_LIGHT_S1HP')!r})")
    print(f"B = {b_path}  (AZAI_CAND_LIGHT_S1HP={B['env'].get('AZAI_CAND_LIGHT_S1HP')!r})")
    if len(A["rows"]) != len(B["rows"]):
        print(f"❌ 行数不同 {len(A['rows'])} vs {len(B['rows'])}")
        return 1
    n_diff = 0
    for ra, rb in zip(A["rows"], B["rows"]):
        d = [k for k in STRICT_KEYS if ra.get(k) != rb.get(k)]
        print(f"  seed={ra['seed']} r={ra['round']} p={ra['player']}: "
              f"{'同' if not d else '**不同**'}（严格 {len(STRICT_KEYS)} 字段，差异 {len(d)}：{d[:6]}）",
              flush=True)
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
              "❌ 期望不同但逐位相同 ⇒ 接线没生效（或该批 dp 上 s1hp 与 posnet 恰好同格）")
        return 0 if not same else 1
    print("✅ 严格集合逐位相同（零影响）" if same else f"❌ 有 {n_diff} 个字段不同 ⇒ 破坏了默认路径")
    return 0 if same else 1


def report(off_path: str, on_path: str) -> int:
    """配对读数：落点变化率 / 单决策耗时 / can_apply / `light_s1hp_changed`。"""
    import numpy as np

    A = json.loads(Path(off_path).read_text(encoding="utf-8"))
    B = json.loads(Path(on_path).read_text(encoding="utf-8"))
    print(f"off = {off_path}（AZAI_CAND_LIGHT_S1HP={A['env'].get('AZAI_CAND_LIGHT_S1HP')!r}）")
    print(f"on  = {on_path}（AZAI_CAND_LIGHT_S1HP={B['env'].get('AZAI_CAND_LIGHT_S1HP')!r}）")
    rows = list(zip(A["rows"], B["rows"]))
    n = len(rows)
    ms, hs, nscored, holdhp, afail = [], [], [], [], []
    n_changed_argmax = 0
    n_pair_light = 0          # 两臂至少一个选中束里有闪电的 dp 数
    n_pair_light_diff = 0     # 其中落点（集合）不同的 dp 数
    n_cand_diff = 0
    n_chosen_diff = 0
    n_reject = n_ops = 0
    n_light_cand = 0
    n_changed_bad = 0
    print("\n  dp | posnet argmax → s1hp argmax | changed | ms | chosen 闪电落点 off → on")
    for (ra, rb) in rows:
        s = rb.get("s1hp") or {}
        bstats = rb.get("stats") or {}
        ostats = ra.get("stats") or {}
        ch = int(s.get("light_s1hp_changed") or 0)
        n_changed_argmax += ch
        if s.get("light_s1hp_ms") is not None:
            ms.append(float(s["light_s1hp_ms"]))
        if s.get("light_s1hp_h") is not None:
            hs.append(int(s["light_s1hp_h"]))
        nscored.append(int(s.get("light_s1hp_n_scored") or 0))
        holdhp.append(s.get("light_s1hp_hold_hp"))
        afail.append(int(s.get("light_s1hp_apply_fail") or 0))
        n_reject += int(rb.get("n_cand_reject") or 0)
        n_ops += int(rb.get("n_ops_checked") or 0)
        n_light_cand += int(rb.get("n_light_cand") or 0)
        n_cand_diff += int(ra.get("bundles") != rb.get("bundles"))
        n_chosen_diff += int(ra.get("chosen_bundle") != rb.get("chosen_bundle"))
        co = {tuple(c) for c in (ra.get("chosen_light_cell") or [])}
        cn = {tuple(c) for c in (rb.get("chosen_light_cell") or [])}
        if co or cn:
            n_pair_light += 1
            n_pair_light_diff += int(co != cn)
        # 自洽性：`light_s1hp_changed` 必须 ≡ (s1hp argmax ≠ posnet argmax)
        _pa, _am = bstats.get("light_argmax_posnet"), s.get("light_s1hp_argmax")
        n_changed_bad += int(ch != int(_pa != _am))
        print(f"  seed{ra['seed']}/r{ra['round']}/p{ra['player']} | "
              f"{_pa} → {s.get('light_s1hp_argmax')} | {ch} | "
              f"{s.get('light_s1hp_ms')} | {sorted(co)} → {sorted(cn)}")
    ms_a = np.asarray(ms, dtype=np.float64)
    _req_h = str(B["env"].get("AZAI_CAND_LIGHT_S1HP") or "").strip()
    req_h = int(_req_h) if _req_h.isdigit() else None
    print("\n[s1hpw] 冒烟读数：")
    checks = [
        ("统计字段 light_s1hp_h 恒 = 请求的 H", bool(hs) and set(hs) == {req_h},
         f"{sorted(set(hs))}（请求 {req_h}）"),
        ("`light_s1hp_changed` ≡ (s1hp argmax ≠ posnet argmax)", n_changed_bad == 0,
         f"不自洽 {n_changed_bad}/{n} dp"),
        ("落点 argmax 变化率（s1hp argmax ≠ posnet argmax）",
         n_changed_argmax > 0, f"{n_changed_argmax}/{n} dp"),
        ("**选中束**的闪电落点变化率（配对：至少一臂选了闪电的 dp）",
         n_pair_light_diff > 0, f"{n_pair_light_diff}/{n_pair_light} dp"),
        ("候选集 `bundles` 有变化的 dp", True, f"{n_cand_diff}/{n}（信息）"),
        ("**选中动作**有变化的 dp", True, f"{n_chosen_diff}/{n}（信息）"),
        ("候选全部 can_apply 通过", n_reject == 0, f"拒绝 {n_reject}/{n_ops} 条 op"),
        ("单决策 s1hp 耗时（ms）落在 70–150 区间",
         bool(ms) and 70.0 <= float(ms_a.mean()) <= 150.0,
         f"mean {ms_a.mean():.1f} / p50 {np.percentile(ms_a, 50):.1f} / "
         f"p95 {np.percentile(ms_a, 95):.1f} / max {ms_a.max():.1f}"),
        ("单决策 s1hp 耗时 < 400 ms（无 warning 阈值）", bool(ms) and float(ms_a.max()) < 400.0,
         f"max {ms_a.max():.1f} ms"),
        ("每决策打分的候选数（= clone 次数）", True,
         f"min {min(nscored)} max {max(nscored)} mean {np.mean(nscored):.1f}"),
        ("clone 上 can_apply 失败（helper meta.apply_fail）", sum(afail) == 0,
         f"合计 {sum(afail)}"),
        ("进 top-k 的闪电候选条数（on）", n_light_cand > 0, f"{n_light_cand} 条"),
    ]
    ok = True
    for name, passed, detail in checks:
        print(f"  {'✅' if passed else '❌'} {name}（{detail}）")
        ok = ok and bool(passed)
    print(f"\n[s1hpw] {'✅ 全绿' if ok else '❌ 有失败项'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--diff", nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--report", nargs=2, default=None, metavar=("OFF", "ON"))
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--s1hp", type=int, default=None,
                    help="设 AZAI_CAND_LIGHT_S1HP=<H>（等价于环境里自己设）")
    args = ap.parse_args()
    if args.report:
        return report(args.report[0], args.report[1])
    if args.diff:
        return diff(args.diff[0], args.diff[1], expect_diff=args.expect_diff)
    if not args.out:
        ap.error("要么 --out <path>，要么 --diff A B / --report OFF ON")
    if args.s1hp is not None:
        os.environ["AZAI_CAND_LIGHT_S1HP"] = str(int(args.s1hp))
    return run(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
