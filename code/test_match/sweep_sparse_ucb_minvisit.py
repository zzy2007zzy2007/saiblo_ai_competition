"""min-visit k 与 root_c_puct 的离线扫描（2026-11-08）。

方案：`docs/plan_sparse_ucb_perdecision_fix_20261107.md` §3.2（min-visit k）与 §4.4（多局面确认）。

判据（reviewer 给的）：**"与大队列 argmax 一致率"** —— 把"总迭代 ×4"的 per-decision 结果当参考
（样本更多 ⇒ 更像"真赢家"），看各设置在正常预算（候选数×64）下选中的候选跟它一致的比例。
另附：最终 top-1 占比、min/max 访问数（看动态分配还剩多少）。

用法：python code/test_match/sweep_sparse_ucb_minvisit.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import _sparse_ucb_util as U  # noqa: E402
from my_ai.az_intent.unified_cand import make_unified_searcher_class  # noqa: E402


def run_one(Cls, seed, rnd, pl, mult, min_visit, c_root):
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
    os.environ["AZAI_SPARSE_UCB_MINVISIT"] = str(min_visit)
    os.environ["AZAI_SPARSE_UCB_ROOT_C_PUCT"] = str(c_root)
    st = U.replay("BASELINE_REP", str(seed), rnd)
    s = U.build_searcher(cls=Cls, cand_mode="unified")
    # 用 "rollouts × mult" 放大总迭代（总迭代 = 候选数 × rollouts）
    s.rollouts_per_candidate = int(s.rollouts_per_candidate) * int(mult)
    r = s.search(st.clone(), pl, temperature=0.0)
    o = s.last_perdec or {}
    ns = o.get("cand_n") or []
    return dict(cand=r.chosen_index, n=len(ns), ns=ns,
                top1=(max(ns) / max(1, sum(ns))) if ns else float("nan"),
                mn=(min(ns) if ns else 0), mx=(max(ns) if ns else 0))


def main() -> int:
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
    os.environ["AZAI_SPARSE_UCB_FIRSTVISIT"] = "1"
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    Cls = make_unified_searcher_class()

    states = [(102, 180, 0), (100, 180, 0), (103, 180, 0)]
    print("参考 = 总迭代 ×4（min_visit=1, c_root=2.0）\n")
    refs = {}
    for (seed, rnd, pl) in states:
        refs[(seed, rnd, pl)] = run_one(Cls, seed, rnd, pl, 4, 1, 2.0)
        print(f"  ref seed{seed} r{rnd} p{pl}: 候选 {refs[(seed, rnd, pl)]['n']} "
              f"选中 #{refs[(seed, rnd, pl)]['cand']}")

    print("\n===== min-visit k（budget = 候选数×64，c_root=2.0）=====")
    print(f"{'pos':<20}{'k':>4}{'cand':>6}{'top1%':>8}{'min':>6}{'max':>6}{'选中':>6}{'与参考一致':>10}")
    agree = {1: [], 4: [], 8: []}
    for (seed, rnd, pl) in states:
        for k in (1, 4, 8):
            r = run_one(Cls, seed, rnd, pl, 1, k, 2.0)
            same = (r["cand"] == refs[(seed, rnd, pl)]["cand"])
            agree[k].append(same)
            print(f"seed{seed}_r{rnd}_p{pl:<4}{k:>4}{r['n']:>6}{100*r['top1']:>7.1f}%"
                  f"{r['mn']:>6}{r['mx']:>6}{r['cand']:>6}{str(same):>10}")
    print("  一致率：" + "  ".join(
        f"k={k}: {sum(v)}/{len(v)} = {100.0*sum(v)/len(v):.0f}%" for k, v in agree.items()))

    print("\n===== root_c_puct（k=1，budget = 候选数×64）=====")
    print(f"{'pos':<20}{'c':>5}{'cand':>6}{'top1%':>8}{'min':>6}{'max':>6}{'选中':>6}{'与参考一致':>10}")
    agree2 = {}
    for (seed, rnd, pl) in states:
        for c in (1.0, 2.0, 5.0):
            r = run_one(Cls, seed, rnd, pl, 1, 1, c)
            same = (r["cand"] == refs[(seed, rnd, pl)]["cand"])
            agree2.setdefault(c, []).append(same)
            print(f"seed{seed}_r{rnd}_p{pl:<4}{c:>5.1f}{r['n']:>6}{100*r['top1']:>7.1f}%"
                  f"{r['mn']:>6}{r['mx']:>6}{r['cand']:>6}{str(same):>10}")
    print("  一致率：" + "  ".join(
        f"c={c}: {sum(v)}/{len(v)} = {100.0*sum(v)/len(v):.0f}%" for c, v in sorted(agree2.items())))
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "0"
    os.environ["AZAI_SPARSE_UCB_MINVISIT"] = "1"
    os.environ["AZAI_SPARSE_UCB_ROOT_C_PUCT"] = "2.0"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
