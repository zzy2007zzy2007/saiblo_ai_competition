"""值网怎么评价"拆塔凑钱 → 放闪电"？（离线分支探针，2026-11-08）

**为什么需要这个探针（而不是直接看树）**：needy 局面（`cd==0 ∧ coins<90`）里，树内**一条
`op_type 21` 边都没有**（`analyze_sparse_ucb_salvage_light.py` 的 dump 统计：39 个 needy 决策、
0 条闪电边）。原因是收益太低——实测本批对局的金币增速只有 **~1.5~3/回合**，
从 65 涨到 90 要 **17 回合**，远超稀疏树的 3 个检查点（当前 / +3 / +7 回合）。
**唯一能在 horizon 内凑到 90 的办法就是拆塔回收金币** —— 这正是要问的那条路。

所以这里**显式手工造出这条路**，再让值网打分（同一局面内四条分支，尾巴都推进到同一 horizon）：

  · **A** 拆塔 → 等 `k` 回合（`k` = 拆塔后还差几回合能放闪电）→ **放闪电**
  · **B** 拆塔 → 同样等 `k` 回合 → **不放**（HOLD）
  · **C** 不拆塔 → 同样等 `k` 回合 → 不放
  · **D** 建塔（非拆塔的"花钱"动作）→ 同样等 `k` 回合 → 不放

比较 `V(A) − V(B)`（同一条拆钱路上"放闪电"值不值）、`V(A) − V(C)`、`V(B) − V(C)`、`V(A) − V(D)`。

用法：python code/test_match/probe_salvage_light_value.py
"""
from __future__ import annotations

import os
import statistics as STATS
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
from my_ai.az_intent.sparse_ucb import (class_legal_mask, sample_op_for_class)  # noqa: E402
from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import OperationType  # noqa: E402

HORIZON = 16
# 类号（不是 op_type）：16 = 降级(拆塔，op 13)、0 = 在空格建 BASIC 塔(op 11)、17 = 闪电(op 21)
CLS_DOWN, CLS_BUILD, CLS_LIGHT = 16, 0, 17


def _mk(ops):
    return [Operation(OperationType(int(t)), int(a0), int(a1)) for (t, a0, a1) in (ops or [])]


def _apply(st, pl, ops):
    if not ops:
        return st.clone()
    s = st.clone()
    s.apply_operation_list(pl, _mk(ops))
    return s


def _settle(st, pl):
    """P1 座位：打完本回合要结算（与 `search()`/树的约定一致）。"""
    if pl == 1 and not st.terminal:
        s = st.clone()
        s.advance_round()
        return s
    return st.clone()


def _advance(st, n):
    s = st.clone()
    for _ in range(int(n)):
        if s.terminal:
            break
        s.advance_round()
    return s


def _tail(st, n):
    """把状态推进 n 回合当叶子（树里叶子 = 推到 horizon）。"""
    return _advance(st, n)


def _rounds_to_light(st, pl, cap=16):
    """还要几回合我的闪电才可放（0 = 现在就能）；超 cap 返回 None。"""
    s = st.clone()
    for k in range(int(cap) + 1):
        if bool(class_legal_mask(s, pl, "fireable")[17]):
            return k
        if s.terminal:
            return None
        s.advance_round()
    return None


def _sample_ok(st, pl, cls, rng, tries=16):
    for _ in range(tries):
        o = sample_op_for_class(st, pl, cls, rng)
        if not o:
            continue
        try:
            if st.can_apply_operation(pl, _mk(o)[0]):
                return o
        except Exception:  # noqa: BLE001
            continue
    return None


def main() -> int:
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    searcher = U.build_searcher()
    model, feat = searcher.value_model, searcher.feature_extractor
    V = lambda sts, pl: np.asarray(searcher._leaf_values_with(model, feat, sts, pl),
                                   dtype=np.float64)

    # ── 1) 扫描：cd==0 ∧ coins<90 ∧ 有塔（能拆）────────────────────────────
    #   ⚠️ 不能"只 advance_round 往前走"——那样不会施加双方的操作、永远没有塔/金币增长。
    #   必须用 `U.replay(tag, seed, rnd)` 真正重放到该回合（每点重放一次，成本 ~0.5s）。
    needy = []
    for seed in ("100", "101", "102", "103", "104", "105", "106", "107"):
        for rnd in range(15, 305, 3):
            s = U.replay("BASELINE_REP", seed, rnd)
            for pl in (0, 1):
                if int(s.weapon_cooldowns[pl][1]) != 0:
                    continue
                if int(s.coins[pl]) >= 90:
                    continue
                if not list(s.towers_of(pl)):
                    continue
                needy.append((seed, rnd, pl, s.clone()))
    print(f"[scan] needy（cd==0 ∧ coins<90）且**有塔可拆**的局面：{len(needy)} 个")

    # ── 2) 手工造四条分支 ──────────────────────────────────────────────────
    rng = np.random.default_rng(20261108)
    rows, skipped_noop, skipped_nok = [], 0, 0
    for (seed, rnd, pl, stt) in needy:
        coins0 = int(stt.coins[pl])
        down_ops = _sample_ok(stt, pl, CLS_DOWN, rng)
        if not down_ops:
            skipped_noop += 1
            continue
        post_down = _settle(_apply(stt, pl, down_ops), pl)
        k = _rounds_to_light(post_down, pl, cap=HORIZON)
        if k is None:
            skipped_nok += 1          # 拆了塔 horizon 内也凑不够 90
            continue
        after = _advance(post_down, k)
        light_ops = _sample_ok(after, pl, CLS_LIGHT, rng) if bool(
            class_legal_mask(after, pl, "fireable")[17]) else None
        A_st = _apply(after, pl, light_ops) if light_ops else None
        B_st = after
        hold0 = _settle(stt.clone(), pl)
        C_st = _advance(hold0, k)
        build_ops = _sample_ok(stt, pl, CLS_BUILD, rng)
        D_st = _advance(_settle(_apply(stt, pl, build_ops), pl), k) if build_ops else None
        # 统一尾巴：都推到"决策点 + HORIZON"
        branches = [("A", A_st), ("B", B_st), ("C", C_st), ("D", D_st)]
        tails, names = [], []
        for nm, stx in branches:
            if stx is None:
                continue
            names.append(nm)
            tails.append(_tail(stx, max(0, HORIZON - k)))
        vals = V(tails, pl)
        rec = dict(seed=seed, rnd=rnd, pl=pl, coins0=coins0, k=int(k),
                   coins_after_down=int(post_down.coins[pl]),
                   fired=bool(light_ops), down_ops=down_ops, light_ops=light_ops)
        for nm, v in zip(names, vals):
            rec[f"v{nm}"] = float(v)
        rows.append(rec)

    print(f"[run] 成功构造 {len(rows)} 个局面（跳过：没塔可拆 {skipped_noop}、"
          f"拆了也凑不够 {skipped_nok}）")

    def m(v):
        return (f"n={len(v):>3}  均值 {STATS.mean(v):+.4f}  中位 {STATS.median(v):+.4f}"
                if v else "—")

    A = [r["vA"] for r in rows if "vA" in r]
    B = [r["vB"] for r in rows if "vB" in r]
    C = [r["vC"] for r in rows if "vC" in r]
    D = [r["vD"] for r in rows if "vD" in r]
    print(f"  A 拆塔→放闪电 : {m(A)}")
    print(f"  B 拆塔→不放   : {m(B)}")
    print(f"  C 不拆塔      : {m(C)}")
    print(f"  D 建塔        : {m(D)}")
    if rows:
        print(f"  （拆塔后平均还等 {STATS.mean([r['k'] for r in rows]):.1f} 回合才凑够 90；"
              f"金币中位 {STATS.median([r['coins0'] for r in rows]):.0f} → "
              f"{STATS.median([r['coins_after_down'] for r in rows]):.0f}）")

    def pair(x, y, nm):
        d = [r[x] - r[y] for r in rows if x in r and y in r]
        if not d:
            print(f"  [{nm}] 无配对")
            return
        se = STATS.pstdev(d) / len(d) ** 0.5 if len(d) > 1 else float("nan")
        print(f"  [{nm}] n={len(d)}  均值差 {STATS.mean(d):+.4f} ± {se:.4f}(se)  "
              f"{sum(1 for v in d if v > 0)}/{len(d)} 为正")

    print("\n===== 配对比较（同一局面内；分数只在同一局面可比）=====")
    pair("vA", "vB", "A(拆塔→放闪电) − B(拆塔→不放)")
    pair("vA", "vC", "A(拆塔→放闪电) − C(不拆塔)")
    pair("vB", "vC", "B(拆塔→不放)   − C(不拆塔)")
    pair("vA", "vD", "A(拆塔→放闪电) − D(建塔)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
