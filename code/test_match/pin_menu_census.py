#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pin 阶段 1 的**菜单普查**（全体决策点，不重跑搜索；2026-11-05）。

要回答的问题：pin 攒到 90（34% 决策 coins≥90）时，它的**候选菜单**里到底有没有"建塔"这一项？
`bundle_mcts._expand` 的 `pos_pin="mc_quiet"` 分支只放**一个经济类**（`_econ_rank[0]`）的最热
`AZAI_MC_CELLS` 个位置 + 我方全部塔格 ⇒ 当那个类落到**降级(16)** 时，菜单里**一个建塔候选都没有**。

本脚本把那段菜单构造**原样复刻**（只读、不评分、不 rollout），跑遍 16 局 × 每一回合，得到
population 级的读数：
  · `has_build`   = 菜单里有没有任何一条能解成 BUILD 的候选
  · `econ_class`  = 那个被选中的经济类
  · 与**实际动作**、**金币**、**cd** 的交叉表

自检（必须成立）：`acted==build ⇒ has_build==True`（pin 建过塔的回合，菜单里一定有建塔候选）。
若自检不通过，说明复刻与生产代码不一致，读数不可信。

用法：
    python -u code/test_match/pin_menu_census.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "code" / "cpp_engine",
           REPO / "Ant-Game"):
    sys.path.insert(0, str(_p))

import os  # noqa: E402

try:
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
    os.add_dll_directory(r"C:/mingw64/bin")
except OSError:
    pass

import numpy as np  # noqa: E402

from arm_salvage_gold import NAME_RE, _HEAD, split_sides  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402

PROGRESS = REPO / "training_history" / "progress"
HORIZON_CELLS = 4          # AZAI_MC_CELLS=4（`_us_vs_external.sh:68`）
CKPT = "checkpoints/posnet_A_k5_m32.pt"


def classify_ops(ops: list) -> str:
    if not ops:
        return "hold"
    nums = {int(o.op_type) for o in ops}
    if 21 in nums:
        return "lightning"
    if 11 in nums:
        return "build"
    if 12 in nums:
        return "upgrade"
    if 13 in nums:
        return "downgrade"
    return "other"


def build_menu(st, player, hl0, amap, cm, pm, n_cells: int):
    """复刻 `bundle_mcts._expand` 的 mc_quiet 菜单（`mc_cells=4`、`mc_upg=0`、`mc_topk=0`）。"""
    from my_ai.az_intent.mc_quiet import _decode_class_op, _decode_class_op_at_cell
    econ_rank = []
    for c in range(0, 17):                      # _hi = 17（mc_no_downgrade=0）
        if cm[c] and pm[c].any():
            v = float(np.where(pm[c], amap[c], -np.inf).max())
            if np.isfinite(v):
                econ_rank.append((v, int(c)))
    econ_rank.sort(key=lambda x: -x[0])
    econ = econ_rank[0][1] if econ_rank else None
    cands = [23]
    if _decode_class_op(hl0, amap, cm, pm, st, player, 17) is not None:
        cands.insert(0, 17)
    if econ is not None:
        pm0 = pm[econ]
        xi, yi = np.where(pm0)
        if len(xi):
            vals = amap[econ][xi, yi]
            order = np.argsort(-vals)
            for i in order[: max(1, int(n_cells))]:
                cands.append((econ, int(xi[i]), int(yi[i])))
        for tw in st.towers_of(int(player)):
            cands.append((econ, int(tw.x), int(tw.y)))
    # 解成 op 类
    kinds = []
    for c in cands:
        if isinstance(c, tuple):
            op = _decode_class_op_at_cell(hl0, amap, cm, pm, st, player, int(c[0]),
                                          int(c[1]), int(c[2]))
        elif int(c) == 23:
            op = None
        else:
            op = _decode_class_op(hl0, amap, cm, pm, st, player, int(c))
        kinds.append("hold" if op is None else
                     {11: "build", 12: "upgrade", 13: "downgrade", 21: "lightning"}.get(
                         int(op[0]), f"op{op[0]}"))
    return {"econ": econ, "n_cand": len(cands), "kinds": kinds,
            "has_build": "build" in kinds, "has_downgrade": "downgrade" in kinds,
            "has_lightning": "lightning" in kinds}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="vs_pin_20261105_100619")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default=str(REPO / "match_results" / "pin_save34_20261105"
                                         / "pin_menu_census.txt"))
    ap.add_argument("--jsonl", default=str(REPO / "match_results" / "pin_save34_20261105"
                                           / "pin_menu_census.jsonl"))
    args = ap.parse_args()

    from my_ai.fireable_features import FeatureExtractor
    from my_ai.az_intent.az_selfplay import make_net_fn_from_ckpt
    from my_ai.decoder import make_class_mask, make_position_masks

    feat = FeatureExtractor(max_actions=96)
    _m, net_fn = make_net_fn_from_ckpt(str((REPO / args.ckpt).resolve()), feat,
                                       value_tanh=True, value_rel_to_abs=0.0)

    lines: list[str] = []

    def P(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    rows: list[dict] = []
    fh = open(args.jsonl, "w", encoding="utf-8")
    P(f"# pin 阶段1 菜单普查（全体决策点）  ckpt={args.ckpt} cells={HORIZON_CELLS}")
    for f in sorted((PROGRESS / args.dir).glob("az_progress_seed*.txt")):
        m = NAME_RE.match(f.name)
        if not m:
            continue
        seed, file_side = int(m.group(1)), int(m.group(2))
        pin = 1 - file_side
        st = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
        n_pt = 0
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.rstrip()
            if not ln:
                continue
            if ln.startswith("terminal"):
                break
            hm = _HEAD.match(ln)
            if not hm:
                continue
            ops0, ops1 = split_sides(hm.group(6))
            ops_mine = (ops0, ops1)[pin]
            nn = net_fn(st, int(pin))
            hl0 = np.asarray(nn["head_logits"][0], dtype=np.float32)
            amap = np.asarray(nn["action_map"], dtype=np.float32)
            pm = make_position_masks(st, int(pin), intent_decoding=True)
            cm = make_class_mask(st, int(pin), position_mask=pm, intent_decoding=True)
            mu = build_menu(st, int(pin), hl0, amap, cm, pm, HORIZON_CELLS)
            rec = {"seed": seed, "pin_side": pin, "round": int(hm.group(1)),
                   "coins": int(st.coins[pin]), "cd": int(st.weapon_cooldowns[pin][1]),
                   "n_towers": int(st.tower_count(pin)),
                   "acted": classify_ops(ops_mine), **mu}
            rows.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_pt += 1
            st.apply_operation_list(0, ops0)
            st.apply_operation_list(1, ops1)
            st.advance_round()
        P(f"  seed{seed} pin=p{pin}: {n_pt} 个决策点")
    fh.close()

    n = len(rows)
    P(f"\n=== 决策点 {n} 个 ===")

    def pc(k, d=None):
        d = n if d is None else d
        return 100.0 * k / d if d else 0.0

    # 自检
    bad = sum(1 for r in rows if r["acted"] == "build" and not r["has_build"])
    bad2 = sum(1 for r in rows if r["acted"] == "lightning" and not r["has_lightning"])
    P(f"自检 ①：acted==build 但菜单里没有建塔候选：{bad}（应为 0）")
    P(f"自检 ②：acted==lightning 但菜单里没有闪电候选：{bad2}（应为 0；非 0 属正常——"
      f"闪电也可能从位置/其他路径出，但 pin 的闪电只从 MC 菜单来）")

    has = [r for r in rows if r["has_build"]]
    nob = [r for r in rows if not r["has_build"]]
    P(f"\n## §1 菜单里有没有建塔候选")
    P(f"  有建塔候选：{len(has)}/{n} = {pc(len(has)):.1f}%")
    P(f"  没有建塔候选：{len(nob)}/{n} = {pc(len(nob)):.1f}%"
      f"（这些点的非 HOLD 选项只有：卖塔 / 闪电）")
    P(f"  菜单里含降级候选：{sum(1 for r in rows if r['has_downgrade'])}"
      f"（{pc(sum(1 for r in rows if r['has_downgrade'])):.1f}%）")

    P("\n## §2 经济类号分布（菜单里被选中的那个类）")
    hist = {}
    for r in rows:
        hist[r["econ"]] = hist.get(r["econ"], 0) + 1
    for k in sorted(hist, key=lambda k: -hist[k])[:10]:
        lab = "降级(16)" if k == 16 else (f"塔型通道{k}" if k is not None else "None")
        P(f"  类 {k} {lab:<12} {hist[k]:5d} = {pc(hist[k]):5.1f}%")

    P("\n## §3 金币 × 有没有建塔候选（关键交叉表）")
    P(f"  {'coins':<10}{'决策点':>7}{'有建塔':>7}{'占比':>8}{'HOLD率(有建塔)':>15}"
      f"{'HOLD率(无建塔)':>15}{'build率(有建塔)':>16}")
    for lo, hi, lab in ((0, 15, "0-14"), (15, 45, "15-44"), (45, 90, "45-89"),
                        (90, 150, "90-149"), (150, 10 ** 6, "150+")):
        sub = [r for r in rows if lo <= r["coins"] < hi]
        if not sub:
            continue
        a = [r for r in sub if r["has_build"]]
        b = [r for r in sub if not r["has_build"]]
        ha = sum(1 for r in a if r["acted"] == "hold")
        hb = sum(1 for r in b if r["acted"] == "hold")
        ba = sum(1 for r in a if r["acted"] == "build")
        P(f"  {lab:<10}{len(sub):>7}{len(a):>7}{pc(len(a), len(sub)):>7.1f}%"
          f"{(pc(ha, len(a)) if a else float('nan')):>14.1f}%"
          f"{(pc(hb, len(b)) if b else float('nan')):>14.1f}%"
          f"{(pc(ba, len(a)) if a else float('nan')):>15.1f}%")

    P("\n## §4 实际动作 × 有没有建塔候选（行为的**条件**分布）")
    for name, sub in (("有建塔候选", has), ("无建塔候选", nob)):
        cnt = {}
        for r in sub:
            cnt[r["acted"]] = cnt.get(r["acted"], 0) + 1
        P(f"  [{name}] n={len(sub)}：" + "  ".join(
            f"{k}={cnt[k]}({pc(cnt[k], len(sub)):.1f}%)"
            for k in sorted(cnt, key=lambda k: -cnt[k])))
    P(f"\n  解读：pin 的建塔 {sum(1 for r in rows if r['acted'] == 'build')} 次里，"
      f"{sum(1 for r in has if r['acted'] == 'build')} 次发生在'菜单有建塔'的点"
      f" ⇒ 有建塔时的建塔率 = "
      f"{pc(sum(1 for r in has if r['acted'] == 'build'), len(has)):.1f}%")

    P("\n## §5 塔数 × 有没有建塔候选")
    P(f"  {'塔数':<6}{'决策点':>7}{'有建塔':>7}{'占比':>8}")
    for k in range(0, 5):
        sub = [r for r in rows if r["n_towers"] == k]
        if not sub:
            continue
        a = sum(1 for r in sub if r["has_build"])
        P(f"  {k:<6}{len(sub):>7}{a:>7}{pc(a, len(sub)):>7.1f}%")

    P("\n## §6 闪电冷却 × 有没有建塔候选")
    for lo, hi, lab in ((0, 1, "cd=0"), (1, 10, "cd 1-9"), (10, 25, "cd 10-24"),
                        (25, 10 ** 6, "cd 25+")):
        sub = [r for r in rows if lo <= r["cd"] < hi]
        if not sub:
            continue
        a = sum(1 for r in sub if r["has_build"])
        P(f"  {lab:<10}{len(sub):>6}  有建塔 {a:>5} = {pc(a, len(sub)):5.1f}%")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
