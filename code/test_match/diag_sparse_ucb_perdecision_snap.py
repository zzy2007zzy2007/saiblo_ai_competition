"""per-decision 树的**候选访问分布随迭代演化**（2026-11-08）。

用户问题：根上 top-1 占到 40~82%，是不是**过早集中/探索不足**（锁定了噪声 Q）？

做法：在 `SparseUcbTree.run()` 里（`AZAI_SPARSE_UCB_SNAP=1`）记录迭代里程碑
48 / 150 / 300 / 600 / 1200 / 3072 时**根上每个候选的访问数**，然后在 48 候选的富局面上打印：
  · top-1 / top-3 / top-10 的累计占比；
  · 当前"领先者"（访问最多的候选）是谁、它的 Q；
  · 领先者在里程碑之间**有没有换过**（换过 ⇒ 还在探索；一直不变 ⇒ 早期就锁了）。

判据（写进文档时按这个读）：
  · 150~300 次时 top-1 已 ≥50% 且之后领先者不再变 ⇒ **过早集中/探索不足**（锁的是噪声 Q）；
  · 300 次时还比较均匀、集中主要发生在 600+ ⇒ **健康利用**（Q 稳定了才集中）。

用法：
    python code/test_match/diag_sparse_ucb_perdecision_snap.py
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

SNAP_ITERS = (48, 150, 300, 600, 1200, 3072)


def shares(ns, k):
    s = sum(ns) or 1
    top = sorted(ns, reverse=True)[:k]
    return sum(top) / s


def main() -> int:
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
    os.environ["AZAI_SPARSE_UCB_SNAP"] = "1"
    os.environ["AZAI_SPARSE_UCB_SNAP_ITERS"] = ",".join(str(x) for x in SNAP_ITERS)
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    Cls = make_unified_searcher_class()

    # 找"48 候选"的富局面（前面 bench 用的 r180_p0 就是 48）
    cand_pos = []
    for (seed, rnd) in ((102, 180), (100, 180), (103, 180), (102, 240), (101, 180)):
        st = U.replay("BASELINE_REP", str(seed), rnd)
        for pl in (0, 1):
            s = U.build_searcher(cls=Cls, cand_mode="unified")
            os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "0"
            _r = s.search(st.clone(), pl, temperature=0.0)
            n = len(_r.bundles)
            os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
            if n >= 40:
                cand_pos.append((seed, rnd, pl, n))
            if len(cand_pos) >= 3:
                break
        if len(cand_pos) >= 3:
            break

    print(f"[pos] 富局面（≥40 候选）：{cand_pos}")
    for (seed, rnd, pl, n_c) in cand_pos:
        st = U.replay("BASELINE_REP", str(seed), rnd)
        s = U.build_searcher(cls=Cls, cand_mode="unified")
        os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
        r = s.search(st.clone(), pl, temperature=0.0)
        o = s.last_perdec or {}
        snap = o.get("snap_n") or {}
        cand_q = o.get("cand_q") or []
        cand_bundle = o.get("cand_bundle") or []
        iters = n_c * int(s.last_rollouts)
        print(f"\n===== seed{seed} r{rnd} p{pl}：候选 {n_c}，总迭代 {iters} =====")
        print(f"  {'it':>5}{'top1%':>8}{'top3%':>8}{'top10%':>8}{'min':>6}{'max':>6}"
              f"{'零访问':>7}  领先者  其Q   变化")
        prev_leader = None
        for it in SNAP_ITERS:
            ns = snap.get(it) or snap.get(str(it))
            if not ns:
                continue
            ns = [int(x) for x in ns]
            leader = int(np.argmax(ns))
            q = cand_q[leader] if leader < len(cand_q) else None
            changed = ("—" if prev_leader is None
                       else ("**换人**" if leader != prev_leader else "不变"))
            nz = sum(1 for x in ns if x == 0)
            print(f"  {it:>5}{100*shares(ns,1):>7.1f}%{100*shares(ns,3):>7.1f}%"
                  f"{100*shares(ns,10):>7.1f}%{min(ns):>6}{max(ns):>6}{nz:>7}"
                  f"  #{leader:<4} {('     ' if q is None else f'{q:+.3f}')}  {changed}")
            prev_leader = leader
        # 最终：真赢家（Q 最高）在前几个里程碑时排第几
        qs = [(q if q is not None else -9e9, i) for i, q in enumerate(cand_q)]
        qs.sort(reverse=True)
        final_best = qs[0][1] if qs else -1
        print(f"  最终 Q 最高的候选 = #{final_best}（Q={qs[0][0]:+.3f}，"
              f"bundle={[list(x) for x in (cand_bundle[final_best] if final_best < len(cand_bundle) else [])]}）")
        for it in SNAP_ITERS:
            ns = snap.get(it) or snap.get(str(it))
            if not ns:
                continue
            ns = [int(x) for x in ns]
            if final_best < len(ns):
                rank = 1 + sum(1 for x in ns if x > ns[final_best])
                print(f"    it={it:<5} 真赢家的访问数 {ns[final_best]:>5}"
                      f"（名次 {rank}/{len(ns)}）", end="")
                print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
