"""快速验证：`AZAI_SPARSE_UCB_PRIOR_MODE=uniform` 到底改了什么？2026-11-08。

对同一个局面、同一个候选，比较 `prob` / `uniform` 两种模式下
**per-candidate 子树根**的 `root.priors`（长度 = 该节点合法类数）。

若两者**完全相同** ⇒ 该开关在 per-decision 形态下没有作用（实验会"测了个空"）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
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
import my_ai.az_intent.sparse_ucb as su  # noqa: E402


def main() -> int:
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    searcher = U.build_searcher()
    lf = lambda pl: (lambda sts: searcher._leaf_values_with(
        searcher.value_model, searcher.feature_extractor, sts, pl))

    st = U.replay("BASELINE_REP", "100", 120)
    st2 = st.clone()
    for mode in ("prob", "uniform"):
        os.environ["AZAI_SPARSE_UCB_PRIOR_MODE"] = mode
        cfg = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                 leaf_feat=searcher.feature_extractor)
        tr = su.SparseUcbTree(st2.clone(), 0, 16, cfg, lf(0), seed=7)
        tr.run(64)
        # 取一棵 per-candidate 子树的根：用 _Node 不方便 ⇒ 从 payload 里读第一棵树的根边 prior
        pl = tr.payload()
        kids = [e for e in (pl.get("edges") or []) if int(e.get("parent", -1)) == 0]
        pv = [round(float(e.get("prior") or 0.0), 4) for e in kids]
        print(f"mode={mode:<8} 根子节点 {len(kids)} 个, prior={pv}")
    os.environ.pop("AZAI_SPARSE_UCB_PRIOR_MODE", None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
