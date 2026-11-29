"""**稀疏 UCB 树的正确性冒烟**（2026-11-07，`docs/sparse_ucb_impl_20261107.md` §2）。

三段：
  A. **关开关 = 现役逐位一致**：把 `git HEAD` 版本的 `FlatRolloutGreedy`（固定在
     `code/test_match/_flat_rollout_greedy_presourceucb.py`）和改动后的类**同序、同配置、
     同局面**各跑一遍，断言 `last_scores` **逐位相同**（float64 的 8 字节逐个 ==）、
     选中候选相同、且新类不产生 `last_sparse`（= 稀疏代码一行都没走）。
  B. **开开关跑通**：同一批局面（+ 中局"闪电可放"局面），`AZAI_FLAT_SPARSE_UCB=1` 下
     不崩、`n_illegal == 0`（每个内部 op 都过了 `can_apply_operation`）、分数有限；
     同一配置跑两遍**逐位相同**（可复现）。
  C. **成本**：每候选 wall 秒（稀疏的 `last_sparse_times` 均值）vs 现役
     （`rollout_s / n_cand`），给倍数。**不只估算，实测。**

用法：
    python code/test_match/smoke_sparse_ucb.py                       # 默认：A+B+C
    python code/test_match/smoke_sparse_ucb.py --tag BASELINE_REP --seeds 100 101
"""
from __future__ import annotations

import argparse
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

import _sparse_ucb_util as U  # noqa: E402


def _load_pinned():
    """修正前的 `FlatRolloutGreedy`（git HEAD 逐字拷贝）。"""
    spec = importlib.util.spec_from_file_location(
        "_flat_rollout_greedy_presourceucb",
        REPO / "code/test_match/_flat_rollout_greedy_presourceucb.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_flat_rollout_greedy_presourceucb"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.FlatRolloutGreedy


def _bits(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="BASELINE_REP")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101])
    ap.add_argument("--rounds", type=int, nargs="+", default=[12, 24],
                    help="重放到第几回合（A 段用；与方案 §5 的 `--rounds 24` 一致）")
    ap.add_argument("--mid-rounds", type=int, nargs="+", default=[120, 180],
                    help="B 段额外用的中局回合")
    ap.add_argument("--sparse-rounds", default="1,4,8")
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--iters", type=int, default=0, help=">0 ⇒ 覆盖 AZAI_FLAT_ROLLOUTS")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reps", type=int, default=2, help="C 段每臂重复次数（取中位）")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, a.threads))

    from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy
    Pinned = _load_pinned()

    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = str(a.sparse_rounds)
    os.environ["AZAI_SPARSE_UCB_TOPK"] = str(a.topk)
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    iters = int(a.iters)

    print(f"[env] torch={torch.__version__} threads={torch.get_num_threads()} "
          f"ckpt={Path(U.CKPT).name} 部署配置 N={iters or U.DEPLOY_FLAT['rollouts_per_candidate']} "
          f"h={U.DEPLOY_FLAT['horizon']} decay=(1.0,3.0) share_prefix=1 sparse_rounds={a.sparse_rounds} "
          f"topk={a.topk}", flush=True)

    # ── 局面 ────────────────────────────────────────────────────────────────
    pos_a = []
    for seed in a.seeds:
        for rnd in a.rounds:
            stt = U.replay(a.tag, f"{seed}", rnd)
            for pl in (0, 1):
                pos_a.append((f"seed{seed}_r{rnd}_p{pl}", stt.clone(), pl))
    pos_b = list(pos_a)
    for seed in a.seeds:
        for rnd in a.mid_rounds:
            stt = U.replay(a.tag, f"{seed}", rnd)
            for pl in (0, 1):
                pos_b.append((f"seed{seed}_r{rnd}_p{pl}", stt.clone(), pl))
    print(f"[pos] A 段 {len(pos_a)} 个决策点；B 段 {len(pos_b)} 个", flush=True)

    flat_kw = dict(rollouts_per_candidate=iters) if iters else {}

    # ══════════════════════════════════════════════════════════════════════
    # A. 关开关 = 现役逐位一致
    # ══════════════════════════════════════════════════════════════════════
    print("\n===== A. 关开关（AZAI_FLAT_SPARSE_UCB=0）vs 改动前（git HEAD 逐字拷贝）=====",
          flush=True)
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "0"
    old = U.build_searcher(cls=Pinned, **flat_kw)
    new = U.build_searcher(cls=FlatRolloutGreedy, **flat_kw)
    rows_a, ok_a = [], True
    for (label, state, pl) in pos_a:
        t0 = time.perf_counter(); ro = old.search(state.clone(), pl, temperature=0.0)
        t_old = time.perf_counter() - t0
        t0 = time.perf_counter(); rn = new.search(state.clone(), pl, temperature=0.0)
        t_new = time.perf_counter() - t0
        same_bits = _bits(old.last_scores) == _bits(new.last_scores)
        same_choice = tuple(map(tuple, ro.bundles[ro.chosen_index])) == \
            tuple(map(tuple, rn.bundles[rn.chosen_index]))
        no_sparse = new.last_sparse is None and "sparse_s" not in (new.last_timing or {})
        ok = bool(same_bits and same_choice and no_sparse)
        ok_a &= ok
        rows_a.append((label, same_bits, same_choice, no_sparse, len(ro.bundles),
                       float(np.round(ro.root_value, 6)), t_old, t_new))
        print(f"  {label:<20} 候选 {len(ro.bundles):>3} 逐位={same_bits} 同选={same_choice} "
              f"无稀疏代码={no_sparse} 根值={ro.root_value:+.6f} "
              f"| 旧 {t_old*1000:7.0f} ms 新 {t_new*1000:7.0f} ms", flush=True)
    print(f"[A] {'✅ 逐位一致' if ok_a else '❌ 不一致'}（{len(rows_a)} 个决策点）", flush=True)

    # ══════════════════════════════════════════════════════════════════════
    # B. 开开关跑通 + 可复现
    # ══════════════════════════════════════════════════════════════════════
    print("\n===== B. 开开关（AZAI_FLAT_SPARSE_UCB=1）：跑通 / 无非法 op / 可复现 =====", flush=True)
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
    sp1 = U.build_searcher(cls=FlatRolloutGreedy, **flat_kw)
    sp2 = U.build_searcher(cls=FlatRolloutGreedy, **flat_kw)
    rows_b, ok_b = [], True
    for (label, state, pl) in pos_b:
        t0 = time.perf_counter()
        r1 = sp1.search(state.clone(), pl, temperature=0.0)
        t1 = time.perf_counter() - t0
        r2 = sp2.search(state.clone(), pl, temperature=0.0)
        n_ill = int((sp1.last_timing or {}).get("sparse_n_illegal", -1))
        n_lea = int((sp1.last_timing or {}).get("sparse_n_leaves", -1))
        same = _bits(sp1.last_scores) == _bits(sp2.last_scores)
        finite = bool(np.all(np.isfinite(sp1.last_scores)))
        ok = bool(n_ill == 0 and same and finite and len(r1.bundles) > 0)
        ok_b &= ok
        per_cand = (float(np.mean(sp1.last_sparse_times)) if sp1.last_sparse_times else float("nan"))
        rows_b.append((label, len(r1.bundles), per_cand, n_lea, n_ill, same, finite, t1,
                       sp1.last_rollouts, sp1.last_rounds))
        print(f"  {label:<20} 候选 {len(r1.bundles):>3} 选中 {r1.chosen_bundle} "
              f"分={np.round(sp1.last_scores, 4).tolist()[:4]} "
              f"| 迭代 {sp1.last_rollouts} 叶子 {n_lea} 非法op {n_ill} "
              f"可复现={same} 有限={finite} | 每候选 {per_cand*1000:7.1f} ms "
              f"整决策 {t1*1000:7.0f} ms", flush=True)
    print(f"[B] {'✅ 跑通、无非法 op、可复现' if ok_b else '❌ 有问题'}（{len(rows_b)} 个决策点）",
          flush=True)

    # ══════════════════════════════════════════════════════════════════════
    # C. 成本：每候选 wall 秒（实测；同局面、同 N、交替重复取中位）
    # ══════════════════════════════════════════════════════════════════════
    print("\n===== C. 成本：每候选 wall 秒（稀疏 vs 现役；同位同 N，交替）=====", flush=True)
    inc = U.build_searcher(cls=FlatRolloutGreedy, **flat_kw)
    sp3 = U.build_searcher(cls=FlatRolloutGreedy, **flat_kw)
    per = {"incumbent": [], "sparse": []}
    per_dec = {"incumbent": [], "sparse": []}
    detail = []
    for rep in range(max(1, a.reps)):
        order = ["incumbent", "sparse"] if rep % 2 == 0 else ["sparse", "incumbent"]
        for (label, state, pl) in pos_b:
            for arm in order:
                searcher = inc if arm == "incumbent" else sp3
                os.environ["AZAI_FLAT_SPARSE_UCB"] = "0" if arm == "incumbent" else "1"
                t0 = time.perf_counter()
                searcher.search(state.clone(), pl, temperature=0.0)
                dt = time.perf_counter() - t0
                n_cand = int(len(searcher.last_scores))
                if arm == "incumbent":
                    pc = float((searcher.last_timing or {}).get("rollout_s", dt)) / max(1, n_cand)
                else:
                    pc = float(np.mean(searcher.last_sparse_times)) if searcher.last_sparse_times else float("nan")
                per[arm].append(pc)
                per_dec[arm].append(dt)
                detail.append((label, arm, dt, pc, n_cand))
                print(f"  rep{rep} {arm:<10} {label:<20} 整决策 {dt*1000:7.0f} ms "
                      f"每候选 {pc*1000:7.1f} ms（{n_cand} 候选）", flush=True)
    mi = float(st.median(per["incumbent"])); ms = float(st.median(per["sparse"]))
    di = float(st.median(per_dec["incumbent"])); ds = float(st.median(per_dec["sparse"]))
    print(f"\n[C] 每候选中位：现役 {mi*1000:.1f} ms / 稀疏 {ms*1000:.1f} ms ⇒ **{ms/max(1e-9,mi):.2f}×**",
          flush=True)
    print(f"[C] 整决策中位：现役 {di*1000:.0f} ms / 稀疏 {ds*1000:.0f} ms ⇒ {ds/max(1e-9,di):.2f}×",
          flush=True)
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "0"

    print("\n===== 结论 =====", flush=True)
    print(f"A 关=逐位一致: {'✅' if ok_a else '❌'}", flush=True)
    print(f"B 开=跑通/无非法/可复现: {'✅' if ok_b else '❌'}", flush=True)
    print(f"C 每候选成本倍数: {ms/max(1e-9,mi):.2f}×（判据 ≤1.3× = 可接受，>2× = 太慢）",
          flush=True)
    return 0 if (ok_a and ok_b) else 1


if __name__ == "__main__":
    raise SystemExit(main())
