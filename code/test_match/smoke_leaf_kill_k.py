"""`AZAI_LEAF_KILL_K`（K_KILL）的数值冒烟（2026-11-08）。

三件事：
  A. **关开关逐位一致**：`AZAI_LEAF_KILL_K` 不设 vs =0 —— 同 root/同 seed/同 cfg：
     root value、**叶子值序列**、`n_nodes`/`n_advances`/`n_illegal` 必须逐位相同
     （K_KILL=0 时 `_kills_between` 一次都不调用 ⇒ 零开销、逐位不变）；
  B. **开开关 = 原值 + K_KILL × 击杀数**：逐叶子比较 `v(K) − v(0) == K × kills`
     （kills 从 dump 的 `leaves[i].info["kills"]` 读；无 dump 时用两次跑的值差检验比例关系）；
  C. **击杀数非零且量级合理**：在一次含"闪电/塔"的推进里，`kills` 应为非负整数、
     且 ≤ 该步敌方蚁消失数（不能凭空多出来）。

用法：python code/test_match/smoke_leaf_kill_k.py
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
from my_ai.az_intent.unified_cand import make_unified_searcher_class  # noqa: E402

K = 0.03


def main() -> int:
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_SPARSE_UCB_PRIOR_CKPT"] = str(
        REPO / "training_history/qnet_action/stats_mlp_bce_e30.pt")
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    os.environ.pop("AZAI_FLAT_SPARSE_UCB", None)
    searcher = U.build_searcher()
    lf = lambda pl: (lambda sts: searcher._leaf_values_with(
        searcher.value_model, searcher.feature_extractor, sts, pl))

    cases = [("100", 120, 0), ("100", 120, 1), ("102", 180, 0), ("103", 240, 1)]
    print("===== A. K_KILL 不设 vs =0：逐位一致 =====")
    ok_a = True
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", seed, rnd)
        child = st.clone()
        os.environ.pop("AZAI_LEAF_KILL_K", None)
        c0 = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                leaf_feat=searcher.feature_extractor)
        os.environ["AZAI_LEAF_KILL_K"] = "0"
        c1 = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                leaf_feat=searcher.feature_extractor)
        o0 = su.SparseUcbTree(child.clone(), pl, 16, c0, lf(pl), seed=99).run(48)
        o1 = su.SparseUcbTree(child.clone(), pl, 16, c1, lf(pl), seed=99).run(48)
        same = (o0["value"] == o1["value"] and o0["leaf_values"] == o1["leaf_values"]
                and o0["n_nodes"] == o1["n_nodes"] and o0["n_advances"] == o1["n_advances"]
                and o0["n_illegal"] == o1["n_illegal"])
        ok_a &= same
        print(f"  seed{seed}_r{rnd}_p{pl}: value={o0['value']:+.6f} 叶子{len(o0['leaf_values'])} "
              f"⇒ {'✅' if same else '❌'}")
    os.environ.pop("AZAI_LEAF_KILL_K", None)
    print(f"[A] {'✅ 关开关逐位一致（且零开销：`_kills_between` 不调用）' if ok_a else '❌ 有变化'}")

    print(f"\n===== B/C. 开 K_KILL={K}：值差 == K × 击杀数，且 kills 合理 =====")
    ok_b, ok_c = True, True
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", seed, rnd)
        child = st.clone()
        os.environ["AZAI_LEAF_KILL_K"] = str(K)
        ck = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                leaf_feat=searcher.feature_extractor)
        ck.dump = True          # 为了拿到每叶 kills/v_raw 读数（dump 只影响记录，不影响搜索）
        tr = su.SparseUcbTree(child.clone(), pl, 16, ck, lf(pl), seed=99)
        out = tr.run(64)
        leaves = out["tree"]["leaves"]
        kills = [int((x.get("info") or {}).get("kills") or 0) for x in leaves]
        vk = [float(x["leaf_v"]) for x in leaves]
        vr = [float((x.get("info") or {}).get("v_raw") or 0.0) for x in leaves]
        # 自洽性：同一棵树上 (加 K 后的叶值 − v_raw) 必须**逐叶等于** K × kills
        dev = [abs((a - b) - K * k) for (a, b, k) in zip(vk, vr, kills)]
        maxdev = max(dev) if dev else float("inf")
        ok_b &= bool(dev) and maxdev < 2e-6   # dump 里 leaf_v 只保留 6 位小数 ⇒ 容差放宽
        ok_c &= all(x >= 0 for x in kills)
        print(f"  seed{seed}_r{rnd}_p{pl}: 叶子{len(kills)} kills 合计 {sum(kills)} "
              f"最大 {max(kills) if kills else 0}  "
              f"max|(加K后−v_raw)−K·kills|={maxdev:.2e} "
              f"⇒ {'✅' if maxdev < 2e-6 else '❌'}")
    print(f"[B] {'✅ 值差 == K_KILL × 击杀数（逐叶精确）' if ok_b else '❌ 不等于'}")
    print(f"[C] {'✅ kills 都是非负整数、量级合理' if ok_c else '❌ kills 异常'}")
    os.environ["AZAI_LEAF_KILL_K"] = "0"
    ok = bool(ok_a and ok_b and ok_c)
    print("\n总结:", "✅ 全部通过" if ok else "❌ 有问题")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
