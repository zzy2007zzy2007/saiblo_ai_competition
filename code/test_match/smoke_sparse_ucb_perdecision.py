"""**per-decision 稀疏 UCB 树** 的正确性冒烟 + 离线判据（2026-11-08）。

方案：`docs/plan_sparse_ucb_perdecision_20261107.md`（一棵树、根=决策点、根子=全部候选 bundle、
总迭代 = 候选数×每候选迭代数、根上 PUCT 动态分配）。

三段：
  A. **关开关 = 逐位一致**：`SparseUcbTree`（当前，`candidates=None`）vs
     `_sparse_ucb_preperdec.py`（改动前逐字拷贝）—— 同 root/同 seed/同 cfg/同 leaf_fn：
     root value、**叶子值序列**、`n_nodes`/`n_advances`/`n_illegal` 必须逐位相同；
     并断言 `perdecision` 关时 `search()` 的 `last_perdec is None`、`last_sparse` 仍是"每候选一条"。
  B. **开开关跑通**：`AZAI_SPARSE_UCB_PERDECISION=1` ⇒ 不崩、`n_illegal=0`、分数有限、
     两次跑逐位可复现、`sum(cand_n) == 候选数×64`（总迭代不省）。
  C. **离线判据**：候选访问分布是不是**动态**的（不是每候选 64 次）、
     动态分配下"选中候选/分数"与 per-candidate 的差异、以及与 `cand_q` 的一致性。

用法：
    python code/test_match/smoke_sparse_ucb_perdecision.py
"""
from __future__ import annotations

import importlib.util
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
import my_ai.az_intent.sparse_ucb as su  # noqa: E402
from my_ai.az_intent.unified_cand import make_unified_searcher_class  # noqa: E402
from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import OperationType  # noqa: E402


def _load_pinned():
    spec = importlib.util.spec_from_file_location(
        "_sparse_ucb_preperdec", REPO / "code/test_match/_sparse_ucb_preperdec.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_sparse_ucb_preperdec"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _bits(a) -> bytes:
    return np.ascontiguousarray(np.asarray(a, np.float64)).tobytes()


def main() -> int:
    pre = _load_pinned()
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_SPARSE_UCB_PRIOR_CKPT"] = str(
        REPO / "training_history/qnet_action/stats_mlp_bce_e30.pt")
    os.environ.pop("AZAI_FLAT_SPARSE_UCB", None)
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    os.environ.pop("AZAI_SPARSE_UCB_PERDECISION", None)

    searcher = U.build_searcher()
    lf0 = lambda sts: searcher._leaf_values_with(searcher.value_model,
                                                 searcher.feature_extractor, sts, 0)
    lf1 = lambda sts: searcher._leaf_values_with(searcher.value_model,
                                                 searcher.feature_extractor, sts, 1)
    cases = [(100, 120, 0), (100, 120, 1), (102, 180, 0)]
    named_all = []
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", str(seed), rnd)
        named_all.append(((seed, rnd, pl), st, pl, U.candidate_bundles(st, pl,
                                                                      np.random.default_rng(7))))

    print("===== A. 关开关：当前(candidates=None) vs 改动前逐字拷贝 =====")
    ok_a, n_a = True, 0
    pc_results = {}
    for ((seed, rnd, pl), st, _pl, named) in named_all:
        for nm, b in named.items():
            child = st.clone()
            if isinstance(b, tuple) and len(b) == 3:
                child.apply_operation_list(pl, [Operation(OperationType(b[0]), b[1], b[2])])
            if pl == 1:
                child.advance_round()
            cfg = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                     leaf_feat=searcher.feature_extractor)
            cfgp = pre.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                       leaf_feat=searcher.feature_extractor)
            assert cfg.perdecision is False
            assert getattr(cfgp, "perdecision", False) is False   # 改动前的 cfg 没有这个字段
            lf = lf1 if pl == 1 else lf0
            o1 = su.SparseUcbTree(child.clone(), pl, 16, cfg, lf, seed=424242).run(32)
            o2 = pre.SparseUcbTree(child.clone(), pl, 16, cfgp, lf, seed=424242).run(32)
            same = (o1["value"] == o2["value"]
                    and o1["leaf_values"] == o2["leaf_values"]
                    and o1["n_nodes"] == o2["n_nodes"]
                    and o1["n_advances"] == o2["n_advances"]
                    and o1["n_illegal"] == o2["n_illegal"]
                    and "is_perdecision" not in o1)
            ok_a &= same
            n_a += 1
            print(f"  seed{seed}_r{rnd}_p{pl} {nm:<10} value={o1['value']:+.6f} "
                  f"叶子{len(o1['leaf_values'])} ⇒ {'✅' if same else '❌'}")
    # 搜索级：关开关 ⇒ 每候选一条 last_sparse、没有 last_perdec
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "0"
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
    Cls = make_unified_searcher_class()
    (seed, rnd, pl), st, _pl, named = named_all[0]
    s = U.build_searcher(cls=Cls, cand_mode="unified")
    r = s.search(st.clone(), pl, temperature=0.0)
    pc_results[f"seed{seed}_r{rnd}_p{pl}"] = (s, r, st, pl)
    ok_a2 = (s.last_perdec is None and s.last_sparse is not None
             and len(s.last_sparse) == len(r.bundles)
             and all("is_perdecision" not in o for o in s.last_sparse))
    ok_a &= ok_a2
    print(f"  [search] 候选 {len(r.bundles)}，last_sparse 条数 {len(s.last_sparse or [])}，"
          f"last_perdec=None ⇒ {'✅' if ok_a2 else '❌'}")
    print(f"[A] {'✅ 关开关零影响' if ok_a else '❌ 关开关有变化'}（{n_a} 个(局面×候选) + 1 个搜索级）")

    print("\n===== B. 开开关（AZAI_SPARSE_UCB_PERDECISION=1）：跑通 / 可复现 =====")
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
    ok_b, n_b = True, 0
    distribution = []
    for ((seed, rnd, pl), st, _pl, named) in named_all[:2]:
        s1 = U.build_searcher(cls=Cls, cand_mode="unified")
        t0 = time.perf_counter()
        r1 = s1.search(st.clone(), pl, temperature=0.0)
        dt = time.perf_counter() - t0
        s2 = U.build_searcher(cls=Cls, cand_mode="unified")
        r2 = s2.search(st.clone(), pl, temperature=0.0)
        pd = s1.last_perdec or {}
        cnd = pd.get("cand_n") or []
        tot_it = len(r1.bundles) * int(s1.last_rollouts)
        same = _bits(s1.last_scores) == _bits(s2.last_scores)
        ill = int(pd.get("n_illegal", -1))
        finite = bool(np.all(np.isfinite(np.asarray(s1.last_scores, np.float64))))
        sumok = (sum(cnd) == tot_it)
        ok = bool(same and ill == 0 and finite and sumok and cnd)
        ok_b &= ok
        n_b += 1
        distribution.append((f"seed{seed}_r{rnd}_p{pl}", cnd, pd.get("cand_q"),
                             s1.last_scores, r1.chosen_index, len(r1.bundles)))
        print(f"  seed{seed}_r{rnd}_p{pl}: 候选 {len(r1.bundles)} 迭代 {tot_it} "
              f"Σcand_n={sum(cnd)} 非法op={ill} 可复现={same} 有限={finite} "
              f"| 决策 {dt*1000:.0f} ms ⇒ {'✅' if ok else '❌'}")
    print(f"[B] {'✅ 跑通、可复现、总迭代不省' if ok_b else '❌ 有问题'}（{n_b} 个决策点）")

    print("\n===== C. 离线判据：候选访问分布是不是动态的 =====")
    ok_c = True
    ok_d = True
    for (label, cnd, cq, scores, chosen, n_c) in distribution:
        if not cnd:
            continue
        per_cand = int(round(sum(cnd) / max(1, n_c)))
        mx, mn = max(cnd), min(cnd)
        med = float(np.median(cnd))
        n_le2 = sum(1 for x in cnd if x <= 2)
        # 访问数与 Q 的关系（访问多的应该 Q 高——PUCT 的"利用"）
        qv = [(n, q) for n, q in zip(cnd, cq or []) if q is not None]
        corr = float(np.corrcoef([a for a, _ in qv], [b for _, b in qv])[0, 1]) if len(qv) > 2 else float("nan")
        top_by_q = int(np.argmax(scores)) if len(scores) else -1
        top_by_n = int(np.argmax(cnd))
        # "动态"的判据（方案 §3.4 要求收紧回 2×，别把退化均匀误判成动态）：
        #   候选数 ≥8 时：赢家访问数 ≥ 均匀的 2 倍；候选数 <8 时动态分配本来就接近均匀 ⇒ 只查"无零样本"。
        if n_c >= 8:
            dyn = (mx >= 2.0 * per_cand) and (mn >= 1)
        else:
            dyn = (mn >= 1)
        ok_c &= bool(dyn)
        print(f"  {label}: 候选 {n_c} 总迭代 {sum(cnd)}（均匀应是每候选 {per_cand}）")
        print(f"    访问分布：min {mn} / 中位 {med:.0f} / max {mx}；n<=2 的候选 {n_le2} 个；"
              f"max/均匀 = {mx / max(1, per_cand):.2f}×；corr(n, Q)={corr:+.2f}")
        print(f"    argmax(Q) 候选 = {top_by_q}（选中 {chosen}）；argmax(访问) 候选 = {top_by_n}；"
              f"{'✅ 动态' if dyn else '❌ 看起来是均匀'}")
    print(f"[C] {'✅ 候选访问分布是动态的（且没有零样本候选）' if ok_c else '❌ 分布不够动态/有零样本'}")

    print("\n===== D. per-decision vs per-candidate（同局面同候选，仅树的形态不同）=====")
    ok_d = True
    for (label, cnd, cq, scores, chosen, n_c) in distribution:
        if label not in pc_results:
            continue
        spc, rpc, st_orig, pl_orig = pc_results[label]
        s_pd = U.build_searcher(cls=Cls, cand_mode="unified")
        os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
        r_pd = s_pd.search(st_orig.clone(), pl_orig, temperature=0.0)
        os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "0"
        s_pc = U.build_searcher(cls=Cls, cand_mode="unified")
        r_pc = s_pc.search(st_orig.clone(), pl_orig, temperature=0.0)
        sc_pd = np.asarray(s_pd.last_scores, np.float64)
        sc_pc = np.asarray(s_pc.last_scores, np.float64)
        same_choice = (tuple(map(tuple, r_pd.chosen_bundle)) == tuple(map(tuple, r_pc.chosen_bundle)))
        # 两套分的 spearman（只在同一候选集上）
        rk_pd = np.argsort(np.argsort(-sc_pd))
        rk_pc = np.argsort(np.argsort(-sc_pc))
        rho = float(np.corrcoef(rk_pd, rk_pc)[0, 1]) if len(sc_pd) > 2 else float("nan")
        ok_d &= bool(len(sc_pd) == len(sc_pc))
        print(f"  {label}: 候选 {len(sc_pd)}")
        print(f"    per-decision 选中 {r_pd.chosen_bundle} score {sc_pd[r_pd.chosen_index]:+.4f} | "
              f"per-candidate 选中 {r_pc.chosen_bundle} score {sc_pc[r_pc.chosen_index]:+.4f} "
              f"⇒ {'同选' if same_choice else '**不同选**'}；分数排序 spearman ρ={rho:.3f}")
        print(f"    决策墙钟：per-decision {np.mean(s_pd.last_sparse_times)*1000:.0f} ms | "
              f"per-candidate {np.mean(s_pc.last_sparse_times)*1000:.1f} ms/候选 "
              f"(共 {np.sum(s_pc.last_sparse_times)*1000:.0f} ms)")
    print(f"[D] {'✅ 两形态都能跑、可对比' if ok_d else '❌ 候选数不一致'}")

    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "0"
    ok = bool(ok_a and ok_b and ok_c and ok_d)
    print("\n总结:", "✅ 全部通过" if ok else "❌ 有问题")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
