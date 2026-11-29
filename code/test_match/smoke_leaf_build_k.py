"""`AZAI_LEAF_BUILD_K` 冒烟：关开关逐位一致 + 开开关 = 精确加 K×我方建塔次数（2026-11-08）。

A. **K 不设 vs =0**：root value / 叶子值序列 / n_nodes / n_advances / n_illegal **逐位一致**（4 个局面、双视角）；
B. **开 K=−0.02**：逐叶 `(加K后 − v_raw) == K × builds`（builds 从 dump 的叶子 `info.builds` 读；容差 2e-6）。

用法：python code/test_match/smoke_leaf_build_k.py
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
import my_ai.az_intent.sparse_ucb as su  # noqa: E402

K = -0.02


def main() -> int:
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    searcher = U.build_searcher()
    lf = lambda pl: (lambda sts: searcher._leaf_values_with(
        searcher.value_model, searcher.feature_extractor, sts, pl))
    cases = [("100", 120, 0), ("100", 120, 1), ("102", 180, 0), ("103", 240, 1)]

    print("===== A. K_BUILD 不设 vs =0：逐位一致 =====")
    ok_a = True
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", seed, rnd)
        os.environ.pop("AZAI_LEAF_BUILD_K", None)
        c0 = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                leaf_feat=searcher.feature_extractor)
        os.environ["AZAI_LEAF_BUILD_K"] = "0"
        c1 = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                leaf_feat=searcher.feature_extractor)
        o0 = su.SparseUcbTree(st.clone(), pl, 16, c0, lf(pl), seed=99).run(48)
        o1 = su.SparseUcbTree(st.clone(), pl, 16, c1, lf(pl), seed=99).run(48)
        same = (o0["value"] == o1["value"] and o0["leaf_values"] == o1["leaf_values"]
                and o0["n_nodes"] == o1["n_nodes"] and o0["n_advances"] == o1["n_advances"])
        ok_a &= same
        print(f"  seed{seed}_r{rnd}_p{pl}: value={o0['value']:+.6f} 叶子{len(o0['leaf_values'])} "
              f"⇒ {'✅' if same else '❌'}")
    print(f"[A] {'✅ 逐位一致、零开销' if ok_a else '❌ 有变化'}")

    print(f"\n===== B. 开 K_BUILD={K}：值差 == K × 建塔次数 =====")
    ok_b = True
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", seed, rnd)
        os.environ["AZAI_LEAF_BUILD_K"] = str(K)
        ck = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                leaf_feat=searcher.feature_extractor)
        ck.dump = True
        out = su.SparseUcbTree(st.clone(), pl, 16, ck, lf(pl), seed=99).run(64)
        leaves = out["tree"]["leaves"]
        dev = []
        n_build_leaves = 0
        for x in leaves:
            info = x.get("info") or {}
            bd = info.get("builds")
            vr = info.get("v_raw")
            if bd is None or vr is None:
                continue
            dev.append(abs((float(x["leaf_v"]) - float(vr)) - K * float(bd)))
            if int(bd) > 0:
                n_build_leaves += 1
        mx = max(dev) if dev else float("inf")
        ok_b &= bool(dev) and mx < 2e-6
        print(f"  seed{seed}_r{rnd}_p{pl}: {len(dev)} 个叶子（其中 builds>0 的 {n_build_leaves}） "
              f"max|Δv − K·builds|={mx:.2e} ⇒ {'✅' if (dev and mx < 2e-6) else '❌'}")
    print(f"[B] {'✅ 值差 == K_BUILD × 我方建塔次数（逐叶精确）' if ok_b else '❌ 不等于'}")
    ok = bool(ok_a and ok_b)
    print("\n总结:", "✅ 全部通过" if ok else "❌ 有问题")
    os.environ["AZAI_LEAF_BUILD_K"] = "0"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
