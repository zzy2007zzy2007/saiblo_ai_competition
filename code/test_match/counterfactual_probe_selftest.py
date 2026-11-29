# -*- coding: utf-8 -*-
"""反事实差分探针的**冒烟**：验证 replay 保真、动作构造、rollout 成本与确定性。

不是交付物，只是跑正式探针前把口径钉死（正式脚本 counterfactual_probe.py）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\2026智能体大赛_新2_distill")
for p in [ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
          ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from SDK.backend.model import Operation                       # noqa: E402
from SDK.utils.constants import (HIGHLAND_CELLS, OperationType,  # noqa: E402
                                )
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from my_ai.az_intent.sparse_ucb import class_legal_mask        # noqa: E402

DATA = ROOT / "training_history" / "collect_v2_s1"
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 9000000
MAXR = 512


def load_steps(seed):
    j = json.loads((DATA / f"az_selfplay_seed{seed}.replay.json").read_text(encoding="utf-8"))
    return {int(s["round"]): s for s in j["steps"]}, j.get("result")


def ops_of(rec):
    return [Operation(OperationType(int(t)), int(a0), int(a1)) for (t, a0, a1) in rec]


def hp_diff(st, player):
    return int(st.bases[player].hp - st.bases[1 - player].hp)


def hold_rollout(st, player, max_rounds=MAXR, policy=None):
    """从决策点 st 起 rollout 到终局（policy=None ⇒ 双方 HOLD）。"""
    s = st.clone()
    if policy is not None:
        policy(s, player)
    if player == 1:
        s.advance_round()
    n = 0
    while not s.terminal and s.round_index < max_rounds and n < max_rounds + 8:
        if policy is not None:
            policy(s, 0)
            policy(s, 1)
        s.advance_round()
        n += 1
    return hp_diff(s, player), int(s.round_index), bool(s.terminal)


def main():
    by_round, result = load_steps(SEED)
    print(f"seed={SEED} result={result} n_rounds={len(by_round)}")
    t0 = time.time()
    st = GameStateFacade.initial(seed=SEED, cold_handle_rule_illegal=True)
    for r in range(0, max(by_round) + 1):
        rec = by_round.get(r)
        if rec is None:
            continue
        for pl in (0, 1):
            ops = ops_of(rec[f"op{pl}"])
            if ops:
                st.apply_operation_list(pl, ops)
        if not st.terminal:
            st.advance_round()
    t1 = time.time()
    print(f"[replay 全程] {t1 - t0:.2f}s  terminal={st.terminal} round={st.round_index} "
          f"hp={[b.hp for b in st.bases]} winner={st.winner}")
    assert [b.hp for b in st.bases] == result["hp"], (st.bases, result)

    # ── ents.jsonl 对齐（决策点状态）──
    ents = [json.loads(x) for x in
            (DATA / f"az_selfplay_seed{SEED}.ents.jsonl").read_text(encoding="utf-8").splitlines()]
    ents = [e for e in ents if int(e["round"]) >= 60]
    pick = ents[len(ents) // 2]
    r0, pl0 = int(pick["round"]), int(pick["player"])
    st2 = GameStateFacade.initial(seed=SEED, cold_handle_rule_illegal=True)
    for r in range(0, r0 + 1):
        rec = by_round.get(r)
        if rec is None:
            continue
        if r < r0:
            for pl in (0, 1):
                st2.apply_operation_list(pl, ops_of(rec[f"op{pl}"]))
            if not st2.terminal:
                st2.advance_round()
        else:
            st2.apply_operation_list(0, ops_of(rec["op0"]))
    print(f"[对齐检查] round={r0} player={pl0} coins={list(st2.coins)} vs ents{list(pick['coins'])} "
          f"hp=({st2.bases[0].hp},{st2.bases[1].hp}) vs ents({pick['hp_us']},{pick['hp_opp']}) "
          f"cd={list(np.asarray(st2.weapon_cooldowns)[pl0])} vs {pick['weapon_cd'][pl0]} "
          f"towers={len(st2.towers)} vs {len(pick['towers'])}")

    # ── 合法类掩码 ──
    m = class_legal_mask(st2, pl0, "fireable")
    print(f"[legal mask] 合法类 = {[int(i) for i in np.flatnonzero(m)]}")
    print(f"   coins={int(st2.coins[pl0])} cd_light={int(st2.weapon_cooldowns[pl0,1])} "
          f"n_towers={len(st2.towers_of(pl0))}")

    # ── advance_round 单步成本 ──
    s = st2.clone()
    t0 = time.time()
    for _ in range(64):
        s.advance_round()
    print(f"[成本] advance_round = {(time.time() - t0) / 64 * 1e6:.0f} µs/step")

    # ── HOLD rollout 成本 + 确定性 ──
    for tag, s0 in (("early(r60)", None), ("mid", st2)):
        if s0 is None:
            # 重放到 r=60
            s0 = GameStateFacade.initial(seed=SEED, cold_handle_rule_illegal=True)
            for r in range(0, 61):
                rec = by_round.get(r)
                if rec is None:
                    continue
                for pl in (0, 1):
                    s0.apply_operation_list(pl, ops_of(rec[f"op{pl}"]))
                s0.advance_round()
        t0 = time.time()
        a = hold_rollout(s0, 0)
        dt = time.time() - t0
        b = hold_rollout(s0, 0)
        print(f"[hold rollout {tag}] round={s0.round_index} -> {a}  {dt * 1000:.0f} ms  "
              f"两次一致={a == b}")

    # ── 闪电 vs HOLD（档 1a）──
    cells = [tuple(c) for c in HIGHLAND_CELLS[0] + HIGHLAND_CELLS[1]]
    own_ants = st2.ants_of(1 - pl0)
    from SDK.utils.geometry import hex_distance
    best, best_n = None, -1
    for (x, y) in cells:
        n = sum(1 for a in own_ants if hex_distance(x, y, a.x, a.y) <= 3)
        if n > best_n:
            best, best_n = (x, y), n
    print(f"[闪电落点] 敌蚁最多格={best} 命中敌蚁={best_n}/{len(own_ants)}")
    op_l = Operation(OperationType.USE_LIGHTNING_STORM, best[0], best[1])
    print(f"   can_apply={st2.can_apply_operation(pl0, op_l)}")
    sa = st2.clone()
    sa.apply_operation_list(pl0, [op_l])
    out_a = hold_rollout(sa, pl0)
    out_h = hold_rollout(st2, pl0)
    print(f"[档1a 闪电] outcome(a)={out_a} outcome(HOLD)={out_h} Δ={out_a[0] - out_h[0]} HP")


if __name__ == "__main__":
    main()
