"""`AZAI_LEAF_LIGHTNING_K` 冒烟（2026-11-12）：关开关逐位一致 + 开开关 = 精确加 K×我方放闪电次数。

A. **K 不设 vs =0**：root value / 叶子值序列 / n_nodes / n_advances **逐位一致**（4 个局面、双视角）；
B. **开 K=0.10**：逐叶 `(加K后 − v_raw) == K × lightnings`（lightnings 从 dump 的叶子 `info.lightnings`
   读；容差 2e-6），且**必须有叶子真的数到闪电**（否则测试是空的）；
C. `_lightnings_in` 纯函数自检：只数 op 21，不数 op 11/12/13；
D. `_expand` 的**归属守卫**自检：只有 `node.mover == root_player` 那一步才累加
   （对手放的闪电不许算进我方动作价值）。

⚠️ 闪电只有"coins≥90 ∧ cd==0"时才可放 ⇒ 早期局面根本碰不到，所以 B/D 先在 replay 里
扫出**闪电可放**的局面（`_sparse_ucb_util.candidate_bundles` 里能构造出 lightning 候选）。

用法：python code/test_match/smoke_leaf_lightning_k.py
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

K = 0.10         # = 2 HP（叶子值 [-1,1] = 20HP）；A/B 三档 0.05/0.10/0.20 的中间那档
LIGHTNING_CLS = 17   # 24 类动作空间里的闪电；⚠️ OperationType 里是 21


def _leaf_identity(leaves: list[dict], k: float) -> tuple[list[float], int, int]:
    """逐叶 `(leaf_v − v_raw) − k×lightnings` 的偏差；返回 (偏差表, 叶子数, 数到闪电的叶子数)。"""
    dev: list[float] = []
    n_lit = 0
    for x in leaves:
        info = x.get("info") or {}
        li = info.get("lightnings")
        vr = info.get("v_raw")
        if li is None or vr is None:
            continue
        dev.append(abs((float(x["leaf_v"]) - float(vr)) - k * float(li)))
        if int(li) > 0:
            n_lit += 1
    return dev, len(dev), n_lit


def find_lightning_states(want: int = 3) -> list[dict]:
    """在 replay 里扫出**闪电可放**的局面（coins≥90 ∧ cd==0），每个座位各取几个。"""
    out: list[dict] = []
    for seed in ("100", "101", "102", "103"):
        for rnd in range(60, 401, 20):
            if len(out) >= want:
                return out
            st = U.replay("BASELINE_REP", seed, rnd)
            if st.terminal:
                continue
            for pl in (0, 1):
                if len(out) >= want:
                    return out
                b = U.candidate_bundles(st, pl)
                if "lightning" not in b:
                    continue
                out.append({"seed": seed, "round": rnd, "player": pl,
                            "state": st.clone(), "lop": b["lightning"]})
    return out


def main() -> int:
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ.pop("AZAI_SPARSE_UCB_DUMP", None)
    searcher = U.build_searcher()
    lf = lambda pl: (lambda sts: searcher._leaf_values_with(      # noqa: E731
        searcher.value_model, searcher.feature_extractor, sts, pl))
    cases = [("100", 120, 0), ("100", 120, 1), ("102", 180, 0), ("103", 240, 1)]

    # ── A. 不设 vs =0：逐位一致 ────────────────────────────────────────────────
    print("===== A. AZAI_LEAF_LIGHTNING_K 不设 vs =0：逐位一致 =====")
    ok_a = True
    for (seed, rnd, pl) in cases:
        st = U.replay("BASELINE_REP", seed, rnd)
        os.environ.pop("AZAI_LEAF_LIGHTNING_K", None)
        c0 = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                leaf_feat=searcher.feature_extractor)
        os.environ["AZAI_LEAF_LIGHTNING_K"] = "0"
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

    # ── B. 开 K：逐叶值差 == K × 我方放闪电次数 ────────────────────────────────
    print(f"\n===== B. 开 K_LIGHTNING={K}：值差 == K × 我方放闪电次数 =====")
    lit = find_lightning_states(want=3)
    if not lit:
        print("  ❌ 扫不到「闪电可放」的局面 ⇒ B 无法验证（不是实现错，是样本稀）")
        return 1
    ok_b = True
    for c in lit:
        st, pl, lop = c["state"], c["player"], c["lop"]
        os.environ["AZAI_LEAF_LIGHTNING_K"] = str(K)
        ck = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                                leaf_feat=searcher.feature_extractor)
        ck.dump = True
        # per-decision 形态：候选 = [闪电, HOLD] ⇒ cand_root 分支一定会走 `_lightnings_in(bundle)`
        out = su.SparseUcbTree(st.clone(), pl, 16, ck, lf(pl), seed=99,
                               candidates=[(lop,), ()]).run(64)
        dev, n_leaf, n_lit = _leaf_identity(out["tree"]["leaves"], K)
        mx = max(dev) if dev else float("inf")
        good = bool(dev) and mx < 2e-6 and n_lit > 0
        ok_b &= good
        print(f"  seed{c['seed']}_r{c['round']}_p{pl}: 候选数=2 叶子 {n_leaf} 个"
              f"（其中 lightnings>0 的 {n_lit}） max|Δv − K·lightnings|={mx:.2e}"
              f" ⇒ {'✅' if good else '❌'}")
    print(f"[B] {'✅ 值差 == K_LIGHTNING × 我方放闪电次数（逐叶精确、且真的数到闪电）' if ok_b else '❌ 不等于/没数到闪电'}")

    # ── C. _lightnings_in 纯函数 ──────────────────────────────────────────────
    print("\n===== C. _lightnings_in 只数 op 21 =====")
    os.environ["AZAI_LEAF_LIGHTNING_K"] = str(K)
    ck = su.config_from_env(horizon=16, leaf_model=searcher.value_model,
                            leaf_feat=searcher.feature_extractor)
    tree = su.SparseUcbTree(lit[0]["state"].clone(), lit[0]["player"], 16, ck, lf(lit[0]["player"]))
    cases_c = [("空", [], 0),
               ("只建塔(op11)", [(11, 1, 2)], 0),
               ("只升级(op12)", [(12, 3, -1)], 0),
               ("单闪电(op21)", [(21, 4, 5)], 1),
               ("混合 21/11/21", [(21, 4, 5), (11, 1, 2), (21, 6, 7)], 2)]
    ok_c = True
    for name, ops, want in cases_c:
        got = tree._lightnings_in(ops)
        good = got == want
        ok_c &= good
        print(f"  {name:<16} ⇒ {got}（期望 {want}） {'✅' if good else '❌'}")
    print(f"[C] {'✅ 只数闪电、不数建塔/升级' if ok_c else '❌ 数错'}")

    # ── D. _expand 的归属守卫：只数我方的闪电 ────────────────────────────────
    print("\n===== D. _expand 归属守卫：对手放的闪电不计入我方 ===")
    c = lit[0]
    pl, lop = int(c["player"]), c["lop"]
    ok_d = True
    tree = su.SparseUcbTree(c["state"].clone(), pl, 16, ck, lf(pl), seed=99)
    root = tree._self_acted_node(c["state"].clone())
    print(f"  root_player={pl} 根 mover={root.mover}（= 对手，才该被守卫挡住）")
    #   ① mover = 对手 ⇒ 即便 edge.op 里塞了闪电也不许累加（没守卫就会变成 1）
    ch_opp = tree._expand(root, su._Edge(LIGHTNING_CLS, [list(lop)]))
    d1 = int(ch_opp.lightnings) == 0
    ok_d &= d1
    print(f"  ① 对手(闪电) ⇒ child.lightnings={int(ch_opp.lightnings)}（期望 0）"
          f" {'✅' if d1 else '❌'}")
    #   ② 先让对手 HOLD 一步 ⇒ 轮到我方（mover == root_player），同样塞闪电 ⇒ 必须 +1
    ch_mid = tree._expand(root, su._Edge(su.HOLD, []))
    print(f"     中间节点 mover={ch_mid.mover}（= 我方）")
    ch_me = tree._expand(ch_mid, su._Edge(LIGHTNING_CLS, [list(lop)]))
    d2 = int(ch_me.lightnings) == int(ch_mid.lightnings) + 1
    ok_d &= d2
    print(f"  ② 我方(闪电) ⇒ child.lightnings={int(ch_me.lightnings)}"
          f"（期望 {int(ch_mid.lightnings) + 1}） {'✅' if d2 else '❌'}")
    print(f"[D] {'✅ 只累加我方闪电' if ok_d else '❌ 归属错'}")

    ok = bool(ok_a and ok_b and ok_c and ok_d)
    print("\n总结:", "✅ 全部通过" if ok else "❌ 有问题")
    os.environ["AZAI_LEAF_LIGHTNING_K"] = "0"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
