"""扫描 root_c_puct（首采一轮固定开）看"集中度 vs 锁定"的折中（2026-11-08）。

在 48 候选的富局面（seed102 r180 p0，v1 时病态锁定的那个）上，每个 c_root 跑一次 per-decision 搜索：
  · it=48 时的零访问候选数（应为 0）；
  · 最终 top-1 占比 / max÷min（衡量"还剩多少动态分配"）；
  · 最终 argmax(Q) 候选与 leader 是否同一个。

用法：python code/test_match/sweep_sparse_ucb_root_cpuct.py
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


def main() -> int:
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
    os.environ["AZAI_SPARSE_UCB_SNAP"] = "1"
    os.environ["AZAI_SPARSE_UCB_SNAP_ITERS"] = "48,3072"
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    Cls = make_unified_searcher_class()

    st = U.replay("BASELINE_REP", "102", 180)
    print(f"{'c_root':>8}{'fv':>4}{'cand':>6}{'零@48':>7}{'top1%':>8}{'top3%':>8}"
          f"{'max':>6}{'min':>5}{'max/min':>9}{'argmaxQ==leader':>17}")
    for fv in (1,):
        for c_root in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
            os.environ["AZAI_SPARSE_UCB_FIRSTVISIT"] = str(fv)
            os.environ["AZAI_SPARSE_UCB_ROOT_C_PUCT"] = str(c_root)
            s = U.build_searcher(cls=Cls, cand_mode="unified")
            r = s.search(st.clone(), 0, temperature=0.0)
            o = s.last_perdec or {}
            snap = o.get("snap_n") or {}
            ns48 = snap.get(48) or snap.get("48") or []
            ns = o.get("cand_n") or []
            cq = o.get("cand_q") or []
            sc = np.asarray(s.last_scores, np.float64)
            tot = sum(ns) or 1
            top1 = max(ns) / tot
            top3 = sum(sorted(ns, reverse=True)[:3]) / tot
            z48 = sum(1 for x in ns48 if int(x) == 0) if ns48 else -1
            print(f"{c_root:>8.1f}{fv:>4}{len(ns):>6}{z48:>7}{100*top1:>7.1f}%{100*top3:>7.1f}%"
                  f"{max(ns):>6}{min(ns):>5}{max(ns)/max(1,min(ns)):>9.1f}"
                  f"{str(int(np.argmax(sc)) == int(np.argmax(ns))):>17}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
