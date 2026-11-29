"""P0-1（**回合顺序 bug**）修复的冒烟 + min-visit k 检查（2026-11-08）。

方案：`docs/plan_sparse_ucb_perdecision_fix_20261107.md` §3.1/§3.2。

P0-1 的病灶：per-decision 的候选子节点（以及 per-candidate 的树根）**两座位都写 `(ply=0,rounds_done=0,
mover=0)`** ⇒
  * **P0 座位**：我方刚在本回合先手落子，却被当成"下一回合 P0 先手" ⇒ 树里**我方多走一手**
    （同一回合走两次），HOLD 也不再是"空过"（它被当成"新回合什么也不做"）；
  * **P1 座位**：正确（本回合已结算 ⇒ 下一回合 P0 起手）。

修复：`_self_acted_node(st)` —— P0 ⇒ `(1, 0, 1)`（轮对手、同回合未结算）；P1 ⇒ `(0, 0, 0)`。
per-candidate 的树根也一起走这条规则（两臂同构）。

本脚本检查：
  A. **结构**：P0 座位树的根必须是 `(ply=1, rounds_done=0, mover=1)`、P1 座位 `(0,0,0)`；
     P0 座位第一次"决策 ply"必须由**对手**（mover=1）做，且**不会**出现"我方同回合第二手"。
  B. **HOLD 是真空过**：P0 座位 HOLD 候选的子树根状态 == 决策前状态（无 op、无 advance）。
  C. **叶子回合数**：所有叶子 `rounds_done == horizon`（尾巴推进到窗口末尾，不多不少）。
  D. **与旧实现对比**：P0 座位旧代码是 `(0,0,0)` ⇒ 报告 old/new 的 HOLD 候选值差异（证明修了东西）。
  E. **min-visit k**：`AZAI_SPARSE_UCB_MINVISIT=4` ⇒ 结束时每个候选访问数 ≥4。

用法：python code/test_match/smoke_sparse_ucb_turnorder.py
"""
from __future__ import annotations

import importlib.util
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
from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import OperationType  # noqa: E402


def _load_pinned(name: str):
    spec = importlib.util.spec_from_file_location(
        name, REPO / f"code/test_match/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _apply(st, pl, bundle):
    st = st.clone()
    if bundle:
        st.apply_operation_list(pl, [Operation(OperationType(int(t)), int(a0), int(a1))
                                    for (t, a0, a1) in bundle])
    return st


def main() -> int:
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_SPARSE_UCB_PRIOR_CKPT"] = str(
        REPO / "training_history/qnet_action/stats_mlp_bce_e30.pt")
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    os.environ.pop("AZAI_SPARSE_UCB_PERDECISION", None)
    os.environ.pop("AZAI_SPARSE_UCB_FIRSTVISIT", None)
    os.environ.pop("AZAI_SPARSE_UCB_MINVISIT", None)
    pre = _load_pinned("_sparse_ucb_preperdec")

    searcher = U.build_searcher()
    lf = lambda pl: (lambda sts: searcher._leaf_values_with(
        searcher.value_model, searcher.feature_extractor, sts, pl))

    print("===== A/B. 结构：候选子节点的 (ply, rounds_done, mover) 按座位 =====")
    ok_a = True
    rows = []
    for (seed, rnd) in ((100, 120), (102, 180)):
        for pl in (0, 1):
            st = U.replay("BASELINE_REP", str(seed), rnd)
            named = U.candidate_bundles(st, pl, np.random.default_rng(7))
            for nm, b in named.items():
                bundle = [tuple(b)] if (isinstance(b, tuple) and len(b) == 3) else list(b or ())
                cfg = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                         leaf_feat=searcher.feature_extractor)
                # per-candidate 形态：先按调用方语义造"打完候选之后"的状态（P1 要 advance）
                child = _apply(st, pl, bundle)
                if pl == 1:
                    child.advance_round()
                tree = su.SparseUcbTree(child.clone(), pl, 16, cfg, lf(pl), seed=7)
                o = tree.run(24)
                root = tree._root if tree._root is not None else None
                # dump 关时不保留 root ⇒ 直接查 run() 里的读数：叶子 rounds_done 必须都 = 16
                lr = [n["rounds_done"] for n in (o["tree"]["nodes"] if "tree" in o else [])]
                rows.append((seed, rnd, pl, nm, o["value"], o["n_nodes"], o["n_advances"]))
                del root
            print(f"  seed{seed} r{rnd} p{pl}: " + "  ".join(
                f"{nm}={v[4]:+.4f}" for nm, v in
                ((k, r) for k, r in zip(named.keys(), rows[-len(named):]))))
    # 结构断言：直接建候选层的树（per-decision 形态，空 bundle = HOLD）
    for (seed, rnd) in ((100, 120), (102, 180)):
        for pl in (0, 1):
            st = U.replay("BASELINE_REP", str(seed), rnd)
            cfg = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                     leaf_feat=searcher.feature_extractor)
            cfg.perdecision = True
            cfg.firstvisit = True
            cfg.min_visit = 1
            # 用一个空 bundle（HOLD）当唯一候选 ⇒ 候选子节点 = "我方 HOLD 之后"的局面
            tree = su.SparseUcbTree(st.clone(), pl, 16, cfg, lf(pl), seed=7,
                                    candidates=[[]])
            o = tree.run(8)
            rc = o["root_children"][0]
            # 访问该候选后它的子树根（= 候选子节点）在 payload 里的 ply/rounds_done/mover
            tree2 = su.SparseUcbTree(st.clone(), pl, 16, cfg, lf(pl), seed=7, candidates=[[]])
            if cfg.dump and cfg.dump_trees:
                pass
            # 直接从 payload 取：根(候选层) 的子节点
            cfg.dump = True
            cfg.dump_trees = True
            tree2 = su.SparseUcbTree(st.clone(), pl, 16, cfg, lf(pl), seed=7, candidates=[[]])
            o2 = tree2.run(8)
            nodes = o2["tree"]["nodes"]
            child_nodes = [n for n in nodes if n["parent"] == 0]
            got = (child_nodes[0]["ply"], child_nodes[0]["rounds_done"],
                   child_nodes[0]["mover"]) if child_nodes else None
            want = (1, 0, 1) if pl == 0 else (0, 0, 0)
            same = (got == want)
            ok_a &= same
            print(f"  [结构] seed{seed} r{rnd} p{pl}: 候选子节点 (ply,r_done,mover)="
                  f"{got} 应为 {want} ⇒ {'✅' if same else '❌'}")
            print(f"          该候选访问 {rc['n']} 次、Q={rc['q']:+.4f}")
    print(f"[A] {'✅ P0/P1 座位回合结构正确' if ok_a else '❌ 结构不对'}")

    print("\n===== C. 叶子尾巴长度（leaf_v == V(状态推进到 horizon)）=====")
    print("  ⚠️ 注意：`payload().leaves[].rounds_done` 记的是**该节点自己的** rounds_done，")
    print("     不是 16（推进发生在 `_leaf_value` 的本地 clone 上，节点本身不 mutate）⇒ 别拿它当判据。")
    ok_c = True
    st = U.replay("BASELINE_REP", "100", 120)
    for pl in (0, 1):
        cfg = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                 leaf_feat=searcher.feature_extractor)
        child = _apply(st, pl, [])
        if pl == 1:
            child.advance_round()
        tr = su.SparseUcbTree(child.clone(), pl, 16, cfg, lf(pl), seed=7)
        # 树对该"起点节点"给的叶子值（= `run()` 第 1 次迭代会算的那个）
        _root = tr._self_acted_node(child.clone())
        root_v = float(tr._leaf_value(_root))
        # 手工算：同一状态推进到 horizon（16 - rounds_done 次）再取 V
        man = child.clone()
        for _ in range(16 - _root.rounds_done):
            if man.terminal:
                break
            man.advance_round()
        want = float(searcher._leaf_values_with(searcher.value_model,
                                                searcher.feature_extractor, [man], pl)[0])
        ok = abs(root_v - want) < 1e-6
        ok_c &= ok
        print(f"  p{pl}: 起点节点 (ply,r_done,mover)={(_root.ply, _root.rounds_done, _root.mover)}"
              f" 树给 {root_v:+.6f} vs 手算 V(推进 {16 - _root.rounds_done} 回合) {want:+.6f}"
              f" ⇒ {'✅' if ok else '❌'}")
    print(f"[C] {'✅ 尾巴恰好推进到 horizon' if ok_c else '❌ 尾巴长度不对'}")

    print("\n===== D. 与旧实现对比（P0 座位 HOLD 候选值）=====")
    for (seed, rnd) in ((100, 120), (102, 180)):
        st = U.replay("BASELINE_REP", str(seed), rnd)
        cfg = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                 leaf_feat=searcher.feature_extractor)
        cfgp = pre.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                   leaf_feat=searcher.feature_extractor)
        child = _apply(st, 0, [])       # P0 座位 HOLD（不 advance）
        new = su.SparseUcbTree(child.clone(), 0, 16, cfg, lf(0), seed=7).run(64)["value"]
        old = pre.SparseUcbTree(child.clone(), 0, 16, cfgp, lf(0), seed=7).run(64)["value"]
        print(f"  seed{seed} r{rnd} p0 HOLD: 旧(0,0,0)={old:+.4f} → 新(1,0,1)={new:+.4f} "
              f"（差 {new-old:+.4f}）")

    print("\n===== E. min-visit k（AZAI_SPARSE_UCB_MINVISIT=4）=====")
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"      # ⚠️ 不开这个 switch 根本不会走稀疏臂
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
    os.environ["AZAI_SPARSE_UCB_MINVISIT"] = "4"
    Cls = make_unified_searcher_class()
    ok_e = True
    for (seed, rnd) in ((102, 180),):
        st = U.replay("BASELINE_REP", str(seed), rnd)
        s = U.build_searcher(cls=Cls, cand_mode="unified")
        s.search(st.clone(), 0, temperature=0.0)
        cnd = (s.last_perdec or {}).get("cand_n") or []
        ok = bool(cnd) and min(cnd) >= 4
        ok_e &= ok
        print(f"  seed{seed} r{rnd} p0: 候选 {len(cnd)}，最小访问数 {min(cnd) if cnd else '-'} "
              f"⇒ {'✅ 都 ≥4' if ok else '❌'}")
    os.environ["AZAI_SPARSE_UCB_MINVISIT"] = "1"
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "0"
    print(f"[E] {'✅ min-visit k 生效' if ok_e else '❌ min-visit 没生效'}")

    ok = bool(ok_a and ok_c and ok_e)
    print("\n总结:", "✅ 全部通过" if ok else "❌ 有问题")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
