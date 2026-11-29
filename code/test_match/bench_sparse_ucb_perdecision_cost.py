"""per-decision vs per-candidate：**同局面 / 同 3072 总迭代**下的三个计数对比（2026-11-08）。

用户提问：per-decision 更快（0.59×）是**叶子缓存/转置**，还是**欠探索**（树没走那么深）？

三个计数（都从 `SparseUcbTree.run()` 的返回里取）：
  · `n_advances`   = 引擎 `advance_round()` 调用次数（展开推进 + 叶子 tail）；
  · `n_leaf_evals` = **V 网实际调用次数**（叶子缓存命中就不调 ⇒ 反映"去重后的叶子数"）；
  · `n_nodes`      = 展开的节点数（每条迭代至少 1 个，除非整条路径都命中缓存）。

判据（写进文档时按这个读）：
  · 若 `n_advances` 两形态**基本相同**、只有 `n_leaf_evals` 少 ⇒ 是**叶子缓存/转置**（正确，不是欠探索）；
  · 若 `n_advances` 也明显变少 ⇒ 要么"树走得更浅"（欠探索），要么"不同叶子更少"（动态分配的集中）。
    这两种要靠 `n_advances / n_leaf_evals`（**平均 tail 长度**）区分：
    平均 tail 长度**相近** ⇒ 深度没变浅，而是"不同叶子更少"（集中，属于预期）；
    平均 tail 长度**明显变小** ⇒ 真的走浅了（欠探索）。

用法：
    python code/test_match/bench_sparse_ucb_perdecision_cost.py
"""
from __future__ import annotations

import os
import statistics as st
import sys
import time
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
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    os.environ.pop("AZAI_SPARSE_UCB_PERDECISION", None)
    Cls = make_unified_searcher_class()

    pos = [(100, 120, 0), (100, 120, 1), (102, 180, 0), (102, 180, 1)]
    print(f"{'pos':<18}{'arm':<15}{'cand':>5}{'iters':>7}{'adv':>8}{'leaf':>7}{'nodes':>7}"
          f"{'adv/leaf':>9}{'leaf/it':>8}{'ms':>8}")
    rows = []
    for (seed, rnd, pl) in pos:
        stt = U.replay("BASELINE_REP", str(seed), rnd)
        for arm, en in (("per-candidate", "0"), ("per-decision", "1")):
            os.environ["AZAI_SPARSE_UCB_PERDECISION"] = en
            s = U.build_searcher(cls=Cls, cand_mode="unified")
            t0 = time.perf_counter()
            r = s.search(stt.clone(), pl, temperature=0.0)
            dt = time.perf_counter() - t0
            n_cand = len(r.bundles)
            iters = n_cand * int(s.last_rollouts)
            if en == "1":
                o = s.last_perdec or {}
                adv = int(o.get("n_advances", 0))
                leaf = int(o.get("n_leaf_evals", 0))
                nodes = int(o.get("n_nodes", 0))
            else:
                sp = s.last_sparse or []
                adv = int(sum(int(x.get("n_advances", 0)) for x in sp))
                leaf = int(sum(int(x.get("n_leaf_evals", 0)) for x in sp))
                nodes = int(sum(int(x.get("n_nodes", 0)) for x in sp))
            row = dict(pos=f"seed{seed}_r{rnd}_p{pl}", arm=arm, n_cand=n_cand, iters=iters,
                       adv=adv, leaf=leaf, nodes=nodes, ms=dt * 1000.0,
                       adv_per_leaf=(adv / leaf if leaf else float("nan")),
                       leaf_per_iter=(leaf / iters if iters else float("nan")))
            rows.append(row)
            print(f"{row['pos']:<18}{arm:<15}{n_cand:>5}{iters:>7}{adv:>8}{leaf:>7}{nodes:>7}"
                  f"{row['adv_per_leaf']:>9.2f}{row['leaf_per_iter']:>8.2f}{row['ms']:>8.0f}")
        os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "0"

    print("\n===== 汇总（逐局面比：per-decision / per-candidate）=====")
    print(f"{'pos':<18}{'adv比':>8}{'leaf比':>8}{'nodes比':>9}{'adv/leaf 比':>12}{'ms 比':>8}")
    ratios = {"adv": [], "leaf": [], "nodes": [], "adv_leaf": [], "ms": []}
    for (seed, rnd, pl) in pos:
        lbl = f"seed{seed}_r{rnd}_p{pl}"
        a = [r_ for r_ in rows if r_["pos"] == lbl and r_["arm"] == "per-decision"][0]
        b = [r_ for r_ in rows if r_["pos"] == lbl and r_["arm"] == "per-candidate"][0]
        ra = a["adv"] / max(1, b["adv"])
        rl = a["leaf"] / max(1, b["leaf"])
        rn = a["nodes"] / max(1, b["nodes"])
        ral = a["adv_per_leaf"] / max(1e-9, b["adv_per_leaf"])
        rm = a["ms"] / max(1e-9, b["ms"])
        for k, v in (("adv", ra), ("leaf", rl), ("nodes", rn), ("adv_leaf", ral), ("ms", rm)):
            ratios[k].append(v)
        print(f"{lbl:<18}{ra:>8.2f}{rl:>8.2f}{rn:>9.2f}{ral:>12.2f}{rm:>8.2f}")
    print("\n中位比（per-decision / per-candidate）："
          f"adv {st.median(ratios['adv']):.2f}× / leaf {st.median(ratios['leaf']):.2f}× / "
          f"nodes {st.median(ratios['nodes']):.2f}× / adv_per_leaf {st.median(ratios['adv_leaf']):.2f}× / "
          f"wall {st.median(ratios['ms']):.2f}×")
    print("\n读法：adv_per_leaf 比 ≈1 ⇒ 叶子深度没变浅（不是欠探索）；"
          "leaf 比 <1 ⇒ 去重后叶子更少（缓存/集中）；wall 比跟着 leaf/nodes 走就是缓存效应。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
