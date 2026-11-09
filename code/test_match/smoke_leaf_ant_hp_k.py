"""`AZAI_LEAF_ANT_K` / `AZAI_LEAF_HP_K` 的数值校验（2026-11-08）。

三件事：
  A. **关开关逐位一致**：K=(0,0) 时 `_leaf_values_with` 与"未加这段代码的口径"逐位相同
     —— 用 `AZAI_LEAF_COIN_ALPHA=0` 的现役 searcher 跑两遍（K 不设 vs K=0）比较；
  B. **开开关 = 精确加上线性项**：K=(0.005,0.015) 时，叶子值应**恰好**比 K=0 时多
     `0.005·(我方蚁数−敌方蚁数) + 0.015·(我方基地血−敌方基地血)`（逐样本、误差 < 1e-12）；
  C. **终局叶子不受影响**：terminal 状态的叶子值不应被 K 改动（±1 已由 `_terminal_value` 给）。

用法：python code/test_match/smoke_leaf_ant_hp_k.py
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
from my_ai.az_intent.unified_cand import make_unified_searcher_class  # noqa: E402

K_ANT, K_HP = 0.005, 0.015


def build(ant_k: str, hp_k: str, Cls):
    os.environ["AZAI_CAND_MODE"] = "unified"
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
    os.environ["AZAI_LEAF_ANT_K"] = ant_k
    os.environ["AZAI_LEAF_HP_K"] = hp_k
    return U.build_searcher(cls=Cls, cand_mode="unified")


def main() -> int:
    Cls = make_unified_searcher_class()
    states = []
    for (seed, rnd) in (("100", 60), ("100", 120), ("102", 180), ("103", 240)):
        for pl in (0, 1):
            states.append((U.replay("BASELINE_REP", seed, rnd), pl))
    print(f"[data] {len(states)} 个局面")

    s0 = build("0", "0", Cls)
    s1 = build(str(K_ANT), str(K_HP), Cls)
    # A) K=(0,0) 与"完全不设这两个 env"逐位一致
    os.environ.pop("AZAI_LEAF_ANT_K", None)
    os.environ.pop("AZAI_LEAF_HP_K", None)
    su = U.build_searcher(cls=Cls, cand_mode="unified")
    ok_a = True
    for (st, pl) in states:
        v0 = s0._leaf_values_with(s0.value_model, s0.feature_extractor, [st], pl)
        vu = su._leaf_values_with(su.value_model, su.feature_extractor, [st], pl)
        ok_a &= bool(np.array_equal(v0, vu))
    print(f"[A] K 不设 vs K=0 逐位一致: {ok_a}")

    # B) K 开启后恰好加上线性项
    ok_b, worst = True, 0.0
    for (st, pl) in states:
        v0 = s0._leaf_values_with(s0.value_model, s0.feature_extractor, [st], pl)
        v1 = s1._leaf_values_with(s1.value_model, s1.feature_extractor, [st], pl)
        q = 1 - pl
        expect = (0.0 if st.terminal
                  else K_ANT * (len(list(st.ants_of(pl))) - len(list(st.ants_of(q))))
                  + K_HP * (int(st.bases[pl].hp) - int(st.bases[q].hp)))
        d = float(v1[0] - v0[0]) - expect
        worst = max(worst, abs(d))
        ok_b &= abs(d) < 1e-12
    print(f"[B] K 开启后 = 原值 + K_ANT·Δ蚁 + K_HP·Δ血（最大误差 {worst:.2e}）: {ok_b}")

    # C) 终局叶子不受影响
    term = []
    for (st, pl) in states:
        t = st.clone()
        try:
            while not t.terminal:
                t.advance_round()
        except Exception:  # noqa: BLE001
            pass
        if t.terminal:
            term.append((t, pl))
    ok_c = True
    for (t, pl) in term:
        v0 = s0._leaf_values_with(s0.value_model, s0.feature_extractor, [t], pl)
        v1 = s1._leaf_values_with(s1.value_model, s1.feature_extractor, [t], pl)
        ok_c &= bool(np.array_equal(v0, v1))
    print(f"[C] 终局叶子不被 K 改动（{len(term)} 个终局）: {ok_c}")

    ok = bool(ok_a and ok_b and ok_c)
    print("\n总结:", "✅ 全部通过" if ok else "❌ 有问题")
    os.environ["AZAI_LEAF_ANT_K"] = "0"
    os.environ["AZAI_LEAF_HP_K"] = "0"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
