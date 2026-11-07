"""**dump 的零影响 + 成本**冒烟（2026-11-07，`docs/sparse_ucb_dump_format_20261107.md` §4.3）。

三段：
  A. **树级**：`sparse_ucb.SparseUcbTree`（当前，dump 关）vs `_sparse_ucb_predump.SparseUcbTree`
     （dump 改动前的逐字拷贝）—— 同 root / 同 seed / 同 cfg / 同 leaf_fn 跑 `run(32)`：
     `root value`、**叶子值序列**、`n_nodes`/`n_advances`/`n_illegal` 必须**逐位相同**；
  B. **搜索级**：`AZAI_SPARSE_UCB_DUMP` 不设 vs `=1`（unified 候选、同 seed）⇒
     `last_scores` 的 `float64` **逐字节相同**、选中候选相同；
  C. **成本**：`payload()` / `json.dumps` / 落盘 各自的毫秒数 + 每决策行多大。

用法：
    python code/test_match/smoke_sparse_ucb_dump.py
"""
from __future__ import annotations

import importlib.util
import json
import os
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
        "_sparse_ucb_predump", REPO / "code/test_match/_sparse_ucb_predump.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_sparse_ucb_predump"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    pre = _load_pinned()
    tmp = REPO / "training_history/logs/_dump_smoke"
    if tmp.exists():
        for f in tmp.glob("*.jsonl"):
            f.unlink()

    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    # 固定的拷贝在 code/test_match/ 下 ⇒ 它的 `_REPO`（parents[3]）算不到仓库根；
    # 用绝对路径喂先验 ckpt，两边解析就一致了
    os.environ["AZAI_SPARSE_UCB_PRIOR_CKPT"] = str(
        REPO / "training_history/qnet_action/stats_mlp_bce_e30.pt")
    os.environ.pop("AZAI_FLAT_SPARSE_UCB", None)
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)

    searcher = U.build_searcher()          # 只借它的值网/extractor（部署口径）
    lf0 = lambda sts: searcher._leaf_values_with(searcher.value_model,
                                                 searcher.feature_extractor, sts, 0)
    lf1 = lambda sts: searcher._leaf_values_with(searcher.value_model,
                                                 searcher.feature_extractor, sts, 1)
    cases = [(100, 120, 0), (100, 120, 1), (102, 180, 0), (102, 180, 1)]

    print("===== A. 树级：当前(dump 关) vs 改动前逐字拷贝 =====")
    ok_a, n_a = True, 0
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", str(seed), rnd)
        named = U.candidate_bundles(st, pl, np.random.default_rng(7))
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
            lf = lf1 if pl == 1 else lf0
            o1 = su.SparseUcbTree(child.clone(), pl, 16, cfg, lf, seed=424242).run(32)
            o2 = pre.SparseUcbTree(child.clone(), pl, 16, cfgp, lf, seed=424242).run(32)
            same = (o1["value"] == o2["value"]
                    and o1["leaf_values"] == o2["leaf_values"]
                    and o1["n_nodes"] == o2["n_nodes"]
                    and o1["n_advances"] == o2["n_advances"]
                    and o1["n_illegal"] == o2["n_illegal"]
                    and "tree" not in o1)
            ok_a &= same
            n_a += 1
            print(f"  seed{seed}_r{rnd}_p{pl} {nm:<10} value={o1['value']:+.6f} "
                  f"叶子{len(o1['leaf_values'])} 节点{o1['n_nodes']} ⇒ {'✅' if same else '❌'}")
    print(f"[A] {'✅ 树代码零影响' if ok_a else '❌ 树代码变了'}（{n_a} 个 (局面×候选)）")

    print("\n===== B. 搜索级：DUMP 不设 vs DUMP=1（unified 候选） =====")
    Cls = make_unified_searcher_class()
    ok_b, n_b = True, 0
    for (seed, rnd, pl) in cases[:2]:
        st = U.replay("BASELINE_REP", str(seed), rnd)
        os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
        os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
        off = U.build_searcher(cls=Cls, cand_mode="unified")
        r_off = off.search(st.clone(), pl, temperature=0.0)
        os.environ["AZAI_SPARSE_UCB_DUMP"] = "1"
        os.environ["AZAI_SPARSE_UCB_DUMP_PATH"] = str(tmp)
        os.environ["AZAI_SPARSE_UCB_DUMP_CANDS"] = "chosen+hold"
        on = U.build_searcher(cls=Cls, cand_mode="unified")
        r_on = on.search(st.clone(), pl, temperature=0.0)
        b0 = np.ascontiguousarray(np.asarray(off.last_scores, np.float64)).tobytes()
        b1 = np.ascontiguousarray(np.asarray(on.last_scores, np.float64)).tobytes()
        same = (b0 == b1)
        same_choice = (tuple(map(tuple, r_off.bundles[r_off.chosen_index]))
                       == tuple(map(tuple, r_on.bundles[r_on.chosen_index])))
        ok_b &= bool(same and same_choice)
        n_b += 1
        print(f"  seed{seed}_r{rnd}_p{pl} 候选 {len(r_on.bundles)} 分数逐位相同={same} "
              f"同选={same_choice} dump 行数={getattr(on, '_dump_written', 0)} "
              f"⇒ {'✅' if same and same_choice else '❌'}")
    print(f"[B] {'✅ dump 不改搜索行为' if ok_b else '❌ dump 改了行为'}（{n_b} 个决策点）")

    print("\n===== C. 成本（payload / json.dumps / 落盘） =====")
    st = U.replay("BASELINE_REP", "71", 155)
    cfg = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                             leaf_feat=searcher.feature_extractor)
    cfg.dump = True                       # 只为拿 payload()
    tree = su.SparseUcbTree(st.clone(), 0, 16, cfg, lf0, seed=12345)
    tree.run(64)
    t0 = time.perf_counter()
    for _ in range(50):
        payload = tree.payload()
    t_payload = (time.perf_counter() - t0) / 50
    line = {"kind": "decision", "v": 1, "round": 155, "cands": [{"tree": payload}] * 2}
    t0 = time.perf_counter()
    for _ in range(50):
        s = json.dumps(line, ensure_ascii=False)
    t_json = (time.perf_counter() - t0) / 50
    n_kb = len(s.encode("utf-8")) / 1024.0
    tmp.mkdir(parents=True, exist_ok=True)
    io = tmp / "io_test.jsonl"
    t0 = time.perf_counter()
    for _ in range(50):
        with io.open("a", encoding="utf-8") as fh:
            fh.write(s + "\n")
    t_write = (time.perf_counter() - t0) / 50
    io.unlink(missing_ok=True)
    print(f"  节点 {len(payload['nodes'])} 边 {len(payload['edges'])} 叶子 {len(payload['leaves'])} "
          f"⇒ {n_kb:.1f} KB/行（chosen+hold 两棵树）")
    print(f"  payload() {t_payload*1000:.2f} ms | json.dumps {t_json*1000:.2f} ms | "
          f"write+flush {t_write*1000:.2f} ms ⇒ **{(t_payload+t_json+t_write)*1000:.2f} ms/决策行**")
    print(f"  （部署 N=64 时一次决策 6~19 s ⇒ 占比 "
          f"{100*(t_payload+t_json+t_write)/6.0:.4f}%~{100*(t_payload+t_json+t_write)/19.0:.4f}%）")

    ok = bool(ok_a and ok_b)
    print("\n总结:", "✅ 全部通过" if ok else "❌ 有问题")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
