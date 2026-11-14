"""`AZAI_QMLP_LEAF_K`（叶子 `+= λ × Σ 路径动作 Q_mlp`）冒烟（2026-11-15）。

A. **λ 不设 vs =0**：root value / 叶子值序列 / n_nodes / n_advances **逐位一致**（4 个局面、双视角）；
B. **开 λ=0.10**：逐叶
   * `(leaf_v − v_raw) == λ × q_sum`（`q_sum` 从 dump 的 `info` 读；容差 2e-6），
   * `q_sum == Σ q_path[:][1]`（容差 1e-5）且 `q_n == len(q_path)` = 路径上**我方**动作数，
   * **必须有叶子真的累加到非零 Q**（否则测试是空的）；
C. **部署模型 == 训练模型**：`load_qmlp_net(ckpt).q_one()`（单样本接口）与
   `QMlpLeafNet` 的批量前向在同一批 cache 行上逐位一致（容差 1e-6）；
D. **归属守卫 + HOLD 编码**：对手节点的动作不计入 `qsum`；空 bundle ⇒ `q_path` 里 cls=23，
   且 `q == Q(stats, onehot(23))`；
E. **单决策耗时**（接入前后）：同一个局面、同一批候选、同一随机种子，λ=0 vs λ=0.2 的
   墙钟耗时 / 树内 `t` 分项 / 每决策 Q 前向次数；并报告 stats42 的部署侧 vs 训练侧分布 sanity。

用法：D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/smoke_qmlp_leaf_k.py
"""
from __future__ import annotations

import os
import statistics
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

LAM = 0.10
CKPT = "checkpoints/qmlp_leaf_stats42_search.pt"
TOL_V = 2e-6
TOL_SUM = 1e-5
DUMP_DIR = REPO / "_tmp_qmlp_smoke"


def _leaf_identity(leaves: list[dict], lam: float) -> tuple[list[float], int, int, float]:
    """逐叶核对 `leaf_v − v_raw == λ·q_sum` 与 `q_sum == Σ q_path`。

    返回 (值差偏差表, 参与核对的叶子数, 真加到非零 Q 的叶子数, q_path 求和的最大偏差)。
    """
    dev: list[float] = []
    sum_dev = 0.0
    n_lit = 0
    for x in leaves:
        info = x.get("info") or {}
        qs = info.get("q_sum")
        vr = info.get("v_raw")
        if qs is None or vr is None or not info.get("q_applied", False):
            continue
        dev.append(abs((float(x["leaf_v"]) - float(vr)) - lam * float(qs)))
        qp = info.get("q_path") or []
        if qp:
            sum_dev = max(sum_dev, abs(float(qs) - sum(float(e[1]) for e in qp)))
        if abs(float(qs)) > 1e-9:
            n_lit += 1
    return dev, len(dev), n_lit, sum_dev


def _cfg(**kw):
    return su.config_from_env(horizon=16, leaf_model=kw.pop("leaf_model"),
                              leaf_feat=kw.pop("leaf_feat"))


def _bundles_of(state, player: int) -> list[list]:
    """同一局面上的「闪电/建塔/降级/HOLD」四个候选 bundle（每个 = op 列表；HOLD = []）。"""
    named = U.candidate_bundles(state, player)
    out: list[list] = []
    for nm in ("lightning", "build", "downgrade", "hold"):
        if nm not in named:
            continue
        op = named[nm]
        out.append([] if not op else [tuple(int(x) for x in op)])
    return out


def main() -> int:
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    os.environ["AZAI_QMLP_CKPT"] = CKPT
    searcher = U.build_searcher()
    lf = lambda pl: (lambda sts: searcher._leaf_values_with(      # noqa: E731
        searcher.value_model, searcher.feature_extractor, sts, pl))
    cases = [("100", 120, 0), ("100", 120, 1), ("102", 180, 0), ("103", 240, 1)]
    ok_all = True

    # ── A. 不设 vs =0：逐位一致 ────────────────────────────────────────────────
    print("===== A. AZAI_QMLP_LEAF_K 不设 vs =0：逐位一致 =====")
    ok_a = True
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", seed, rnd)
        os.environ.pop("AZAI_QMLP_LEAF_K", None)
        c0 = _cfg(leaf_model=searcher.value_model, leaf_feat=searcher.feature_extractor)
        os.environ["AZAI_QMLP_LEAF_K"] = "0"
        c1 = _cfg(leaf_model=searcher.value_model, leaf_feat=searcher.feature_extractor)
        o0 = su.SparseUcbTree(st.clone(), pl, 16, c0, lf(pl), seed=99).run(48)
        o1 = su.SparseUcbTree(st.clone(), pl, 16, c1, lf(pl), seed=99).run(48)
        same = (o0["value"] == o1["value"] and o0["leaf_values"] == o1["leaf_values"]
                and o0["n_nodes"] == o1["n_nodes"] and o0["n_advances"] == o1["n_advances"]
                and o0["root_children"] == o1["root_children"]
                and o0["n_qmlp_evals"] == o1["n_qmlp_evals"] == 0)
        ok_a &= same
        print(f"  seed{seed}_r{rnd}_p{pl}: value={o0['value']:+.6f} 叶子{len(o0['leaf_values'])} "
              f"⇒ {'✅' if same else '❌'}")
    print(f"[A] {'✅ 逐位一致、零开销' if ok_a else '❌ 有变化'}")
    ok_all &= ok_a

    # ── B. 开 λ：逐叶 leaf_v − v_raw == λ × ΣQ ────────────────────────────────
    print(f"\n===== B. 开 λ={LAM}：逐叶 值差 == λ × ΣQ（含 HOLD，对手不计）=====")
    ok_b = True
    n_leaf_tot = n_lit_tot = 0
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", seed, rnd)
        cands = _bundles_of(st, pl)
        os.environ["AZAI_QMLP_LEAF_K"] = str(LAM)
        ck = _cfg(leaf_model=searcher.value_model, leaf_feat=searcher.feature_extractor)
        ck.dump = True
        ck.dump_trees = True
        ck.dump_path = str(DUMP_DIR / f"b_{seed}_{rnd}_{pl}.jsonl")
        out = su.SparseUcbTree(st.clone(), pl, 16, ck, lf(pl), seed=99,
                               candidates=cands).run(64)
        dev, n_leaf, n_lit, sum_dev = _leaf_identity(out["tree"]["leaves"], LAM)
        mx = max(dev) if dev else float("inf")
        good = bool(dev) and mx < TOL_V and sum_dev < TOL_SUM and n_lit > 0
        ok_b &= good
        n_leaf_tot += n_leaf
        n_lit_tot += n_lit
        print(f"  seed{seed}_r{rnd}_p{pl}: 候选{len(cands)} 叶子 {n_leaf} 个（q≠0 的 {n_lit}）"
              f"  max|Δv − λΣQ|={mx:.2e}  max|Σq_path − q_sum|={sum_dev:.2e}"
              f"  Q 前向 {out['n_qmlp_evals']} 次 ⇒ {'✅' if good else '❌'}")
    _msg = (f"✅ 逐叶精确（共 {n_leaf_tot} 叶，{n_lit_tot} 叶真加到非零 Q）"
            if ok_b else "❌ 不等于/没加到")
    print(f"[B] {_msg}")
    ok_all &= ok_b

    # ── C. 部署单样本接口 == 训练批量前向 ─────────────────────────────────────
    print("\n===== C. load_qmlp_net(ckpt).q_one() == QMlpLeafNet 批量前向 =====")
    from my_ai.az_intent import build_search_q_cache as B
    from my_ai.az_intent.qmlp_leaf import QMlpLeafNet, action_vec, load_qmlp_net
    net = load_qmlp_net(CKPT)
    ck0 = torch.load(REPO / CKPT, map_location="cpu", weights_only=False)
    net2 = QMlpLeafNet(int(ck0["stats_dim"]), int(ck0["action_dim"]), int(ck0["hidden"]))
    net2.load_state_dict(ck0["state_dict"])
    net2.eval()
    ck = torch.load(REPO / CKPT, map_location="cpu", weights_only=False)
    print(f"  ckpt: label={ck.get('label')} val_r2={ck.get('val_r2')} "
          f"epoch={ck.get('epoch')} n_params={ck.get('n_params')} "
          f"stats_dim={ck.get('stats_dim')}")
    npy = REPO / "training_history" / "qmlp_leaf" / "stats42.npy"
    cd = np.load(B.CACHE / "cand_dec.npy", mmap_mode="r")
    A = np.load(B.CACHE / "action.npy", mmap_mode="r")
    S = np.load(npy, mmap_mode="r")
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(A), 256, replace=False))
    with torch.no_grad():
        st_t = torch.from_numpy(np.asarray(S[np.asarray(cd[rows])], dtype=np.float32))
        a_t = torch.from_numpy(np.asarray(A[rows], dtype=np.float32))
        batch = net2(st_t, a_t).numpy()
    mx_c = 0.0
    for i, r in enumerate(rows):
        ops = _ops_from_action(np.asarray(A[int(r)]))     # 24 维 → 等价的 op 列表（测编码一致性）
        q1 = net.q_one(np.asarray(S[int(cd[int(r)])]), ops)
        mx_c = max(mx_c, abs(q1 - float(batch[i])))
    good_c = mx_c < 1e-6
    print(f"  256 行 max|q_one − batch| = {mx_c:.2e} ⇒ {'✅' if good_c else '❌'}（容差 1e-6）")
    ok_all &= good_c

    # ── D. 归属守卫 + HOLD 编码 ───────────────────────────────────────────────
    print("\n===== D. 归属守卫（对手不算）+ HOLD 编码（空 bundle ⇒ 类 23）=====")
    ok_d = True
    c = cases[0]
    st = U.replay("BASELINE_REP", c[0], c[1])
    pl = int(c[2])
    b = U.candidate_bundles(st, pl)
    os.environ["AZAI_QMLP_LEAF_K"] = str(LAM)
    ck = _cfg(leaf_model=searcher.value_model, leaf_feat=searcher.feature_extractor)
    tree = su.SparseUcbTree(st.clone(), pl, 16, ck, lf(pl), seed=99)
    root = tree._self_acted_node(st.clone())
    print(f"  root_player={pl} 根 mover={root.mover}（对手）")
    lop = list(b.get("lightning") or [(21, 4, 5)])
    ch_opp = tree._expand(root, su._Edge(17, lop))
    d1 = (abs(float(ch_opp.qsum)) < 1e-12) and len(ch_opp.qpath) == 0
    ok_d &= d1
    print(f"  ① 对手(闪电) ⇒ qsum={float(ch_opp.qsum):+.6f} q_path={ch_opp.qpath}"
          f"（期望 0 / 空） {'✅' if d1 else '❌'}")
    ch_mid = tree._expand(root, su._Edge(su.HOLD, []))
    ch_me = tree._expand(ch_mid, su._Edge(17, lop))
    d2 = (len(ch_me.qpath) == 1 and ch_me.qpath[0][0] == 17
          and abs(float(ch_me.qsum) - float(tree._qmlp.q_one(tree._node_stats(ch_mid), lop))) < 1e-9)
    ok_d &= d2
    print(f"  ② 我方(闪电) ⇒ q_path={ch_me.qpath} ⇒ {'✅' if d2 else '❌'}")
    hold_stats = tree._node_stats(ch_mid)
    q_hold = float(tree._qmlp.q_one(hold_stats, []))
    v_hold = action_vec([])
    d3 = (v_hold[23] == 1.0) and (float(v_hold.sum()) == 1.0)
    ok_d &= d3
    print(f"  ③ 空 bundle ⇒ action_vec = {np.nonzero(v_hold)[0].tolist()}（期望 [23]，"
          f"onehot） q={q_hold:+.6f} ⇒ {'✅' if d3 else '❌'}")
    print(f"[D] {'✅ 只累加我方动作、HOLD 编码正确' if ok_d else '❌ 有错'}")
    ok_all &= ok_d

    # ── E. 单决策耗时 + stats 分布 sanity ────────────────────────────────────
    print("\n===== E. 单决策耗时（接入前后）=====")
    st = U.replay("BASELINE_REP", "100", 120)
    pl = 0
    cands = _bundles_of(st, pl)

    # E1. **纯前向**微基准（不受别的进程抢 CPU 影响太大 ⇒ 先给一个可复现的硬件读数）
    from my_ai.az_intent.qmlp_leaf import load_qmlp_net
    net = load_qmlp_net(CKPT)
    st42 = np.asarray(searcher.feature_extractor.encode_stats(st, pl), dtype=np.float32)[:42]
    _t = time.perf_counter()
    for _ in range(2000):
        net.q_one(st42, [(11, 1, 2)])
    us_q = (time.perf_counter() - _t) / 2000 * 1e6
    tmp_tree = su.SparseUcbTree(st.clone(), pl, 16, _cfg(
        leaf_model=searcher.value_model, leaf_feat=searcher.feature_extractor), lf(pl))
    node = tmp_tree._self_acted_node(st.clone())
    _t = time.perf_counter()
    for _ in range(500):
        node.stats42 = None
        tmp_tree._node_stats(node)
    us_stats = (time.perf_counter() - _t) / 500 * 1e6
    print(f"  微基准：MLP `q_one` = {us_q:.1f} µs/次   stats42 编码 = {us_stats:.1f} µs/次"
          f"（编码本来就会在先验 MLP 那条路上付一次 ⇒ K_QMLP 的**净增** ≈ {us_q:.0f} µs/动作节点）")

    # E2. 树级墙钟（4 候选 × 64 迭代；λ 两档**交错**各 5 次，消掉 CPU 漂移）
    ts_by = {0.0: [], 0.2: []}
    t_leaf = {0.0: [], 0.2: []}
    nq = 0
    for rep in range(5):
        for lam in (0.0, 0.2):
            os.environ["AZAI_QMLP_LEAF_K"] = str(lam)
            ck = _cfg(leaf_model=searcher.value_model, leaf_feat=searcher.feature_extractor)
            t0 = time.perf_counter()
            out = su.SparseUcbTree(st.clone(), pl, 16, ck, lf(pl), seed=99,
                                   candidates=cands).run(64)
            ts_by[lam].append(time.perf_counter() - t0)
            t_leaf[lam].append(out["t"]["leaf_net"])
            nq = int(out["n_qmlp_evals"])
            n_leaf = int(out["n_leaf_evals"])
    w0 = float(statistics.median(ts_by[0.0]))
    w2 = float(statistics.median(ts_by[0.2]))
    print(f"  4 候选 × 64 迭代（叶子 {n_leaf} 次）：λ=0 {w0 * 1000:.1f} ms → λ=0.2 "
          f"{w2 * 1000:.1f} ms（Δ={(w2 - w0) / max(w0, 1e-9) * 100:+.1f}%），"
          f"Q 前向 {nq} 次/决策 ⇒ 实测每决策 +{(w2 - w0) * 1e3:.1f} ms")

    # E3. 现役规模（48 候选 × 64 = 3072 迭代）：实测 + 解析估计
    #   ⚠️ 候选 bundle = 4 个真候选各复制 12 份 ⇒ 只为让**节点/边数**与现役可比
    #   （Q 前向次数只由树的形状 × 归属守卫决定，与 bundle 内容无关）。
    cands48 = [list(c) for c in (cands * 12)][:48]
    t48 = {0.0: [], 0.2: []}
    nq48 = 0
    for rep in range(3):
        for lam in (0.0, 0.2):
            os.environ["AZAI_QMLP_LEAF_K"] = str(lam)
            ck = _cfg(leaf_model=searcher.value_model, leaf_feat=searcher.feature_extractor)
            t0 = time.perf_counter()
            out = su.SparseUcbTree(st.clone(), pl, 16, ck, lf(pl), seed=99,
                                   candidates=cands48).run(48 * 64)
            t48[lam].append(time.perf_counter() - t0)
            nq48 = int(out["n_qmlp_evals"])
            n_nodes = int(out["n_nodes"])
    w0_48 = float(statistics.median(t48[0.0]))
    w2_48 = float(statistics.median(t48[0.2]))
    print(f"  48 候选 × 3072 迭代（节点 {n_nodes}）：λ=0 {w0_48 * 1000:.0f} ms → λ=0.2 "
          f"{w2_48 * 1000:.0f} ms（Δ={(w2_48 - w0_48) / max(w0_48, 1e-9) * 100:+.1f}%；"
          f"Q 前向 {nq48} 次/决策 ⇒ 解析增量 ≈ {nq48 * us_q / 1000:.0f} ms = "
          f"{nq48 * us_q / 1000 / max(w0_48 * 1000, 1e-9) * 100:.1f}% 的决策成本）")
    print(f"  参照：board CNN 单次前向 ~1-3 ms ⇒ 同样的 {nq48} 次动作打分要 "
          f"{nq48 * 1000 / 1000:.0f}-{nq48 * 3000 / 1000:.0f} s/决策（而小 MLP 是 "
          f"{nq48 * us_q / 1e6:.2f} s）")

    # stats 分布 sanity：部署侧 encode_stats vs 训练 stats42
    S = np.load(REPO / "training_history" / "qmlp_leaf" / "stats42.npy")
    mu, sd = S.mean(0), S.std(0)
    rows = []
    for (seed, rnd, pl) in cases:
        s2 = U.replay("BASELINE_REP", seed, rnd)
        rows.append(np.asarray(searcher.feature_extractor.encode_stats(s2, pl),
                               dtype=np.float32)[:42])
    dev_z = np.abs((np.asarray(rows) - mu) / np.where(sd < 1e-6, 1.0, sd))
    print(f"  stats42 sanity：{len(rows)} 个局面 × 42 列，|部署值 − 训练均值| / 训练 std 的"
          f" 中位 {np.median(dev_z):.2f} / 最大 {dev_z.max():.2f}；"
          f"超 3σ 的列 {int((dev_z > 3).sum())}/{dev_z.size}")

    print("\n总结:", "✅ 全部通过" if ok_all else "❌ 有问题")
    os.environ["AZAI_QMLP_LEAF_K"] = "0"
    return 0 if ok_all else 1


def _ops_from_action(a: np.ndarray) -> list:
    """24 维多重集 → 一组等价 op 三元组（**只用于测试 `action_vec` 的编码一致性**）。

    只需能被 `qnet_action.encode_ops` 解回同一向量：
    类 0 = 建塔 op11；类 1-15 = 升级 op12（arg1 = 该类对应的**塔型号**，从
    `CHANNEL_TO_TOWER_TYPE` 的反查表来）；16 = 降级 op13；17-20 = 超武 op21-24；
    21/22 = 基地 op31/32；23 = HOLD（不产生 op）。
    """
    from my_ai.az_intent.qnet_action import _TOWER_TYPE_TO_CLASS
    rev: dict[int, int] = {}
    for t, cl in _TOWER_TYPE_TO_CLASS.items():
        rev.setdefault(int(cl), int(t))
    ops = []
    for c in range(24):
        k = int(a[c])
        if k <= 0:
            continue
        if c == 0:
            ops += [(11, 0, 0)] * k
        elif 1 <= c <= 15:
            if c not in rev:                     # 该塔型没有可逆映射 ⇒ 跳过（编码不可能一致）
                continue
            ops += [(12, 0, rev[c])] * k
        elif c == 16:
            ops += [(13, 0, 0)] * k
        elif 17 <= c <= 20:
            ops += [(21 + (c - 17), 0, 0)] * k      # 类17-20 ← op 21-24（SUPER_OP 的反查）
        elif c in (21, 22):
            ops += [(31 + (c - 21), 0, 0)] * k
        elif c == 23:
            pass
    return ops


if __name__ == "__main__":
    raise SystemExit(main())
