# -*- coding: utf-8 -*-
"""count 模式的硬验收（审计 audit_count_mode_20261127.md 修完后必须过的硬标准）。

count 模式、N=0 时，tab 实际加给：目标 8 = +7.2227、HOLD = +4.3336、DOWN/闪 = -5.0559，
并且与 time 模式逐位相等（同表、同 N=0）。
外加：hits_or_draws 的进度随 draws 增长；pool 含 CTRL 不崩。

用法：P -u code/test_match/_selftest_count_accept.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_train import (GoalBiasController, anneal_progress_counts,
                                         load_goal_bias_table)

FAIL = []
TABLE = str(REPO / "code/test_match/goal_bias_table_a1.json")


def chk(name, ok, detail=""):
    print(("  OK   " if ok else "  FAIL ") + name + ((": " + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def make_ctrl(mode, pool=None):
    table = load_goal_bias_table(TABLE)
    return GoalBiasController(24, p=0.0, pool=(pool or [5, 9, 8]), table=table,
                              macro=list(range(24)), seed=0, seat=-1, c0=0.06, c_grow=8.0,
                              eta_end=0.2, eps=50.0, k_min=0, gate_eta=True,
                              anneal_mode=mode, anneal_Mp=150.0, anneal_M_eta=150.0,
                              anneal_none_weight=3.0, anneal_residual=0.0,
                              anneal_progress="hits_or_draws")


def tab_of(ctrl, gids, it=0, iters=40):
    out = ctrl.draw(it=it, iters=iters, game_ids=gids)
    return out[0]["table"], out[1], out[2]


def main():
    HOLD, DOWN, LIGHT, SNI = 23, 16, 17, 8
    gids = list(range(40))

    print("1) time 模式（N=0）里**点中类 8**那一局的行（关掉退火 ⇒ p_eff = p = 1）")
    ct = make_ctrl("time")
    ct.anneal = False          # 走老路：p_eff = self.p
    ct.p = 1.0
    tab_t, pick_t, _ = tab_of(ct, gids)
    idx8_t = [i for i, g in pick_t.items() if g == SNI]
    row_t = tab_t[idx8_t[0]] if idx8_t else np.zeros(24, dtype=np.float32)
    print("   target8=%.4f hold=%.4f down=%.4f light=%.4f"
          % (row_t[SNI], row_t[HOLD], row_t[DOWN], row_t[LIGHT]))

    print("\n2) count 模式（N=0）必须与 time 逐位相等")
    cc = make_ctrl("count")
    cc.anneal_c_none = 1e-12
    tab_c, pick_c, _ = tab_of(cc, gids)
    rows_c = [tab_c[i] for i, g in pick_c.items() if g == SNI]
    chk("count 抽到了类 8 的局（>0）", len(rows_c) > 0, "%d 局" % len(rows_c))
    if rows_c:
        r = rows_c[0]
        print("   target8=%.4f hold=%.4f down=%.4f light=%.4f"
              % (r[SNI], r[HOLD], r[DOWN], r[LIGHT]))
        chk("目标 8 = +7.2227 (+-0.001)", abs(float(r[SNI]) - 7.2227) < 1e-3,
            "%.4f" % float(r[SNI]))
        chk("HOLD = +4.3336 (+-0.001)", abs(float(r[HOLD]) - 4.3336) < 1e-3,
            "%.4f" % float(r[HOLD]))
        chk("DOWN = -5.0559 (+-0.001)", abs(float(r[DOWN]) + 5.0559) < 1e-3,
            "%.4f" % float(r[DOWN]))
        chk("与 time 模式逐位相等", float(np.abs(r - row_t).max()) == 0.0,
            "max|d| = %.1e" % float(np.abs(r - row_t).max()))

    print("\n3) time 模式的旧行为（p=1 ⇒ 每局都偏置）")
    n_bias_t = sum(1 for v in pick_t.values() if v is not None)
    chk("time: p=1 ⇒ 全部 %d 局都偏置" % len(gids), n_bias_t == len(gids), "%d" % n_bias_t)

    print("\n4) hits_or_draws：SNIPER（draws=55、hits=0）的进度应随 draws 增长")
    p1 = anneal_progress_counts({8: 0}, {8: 10}, mode="hits_or_draws",
                                global_hit_total=10000, global_draw_total=1000)
    p2 = anneal_progress_counts({8: 0}, {8: 55}, mode="hits_or_draws",
                                global_hit_total=10000, global_draw_total=1000)
    chk("draws=10 => 100", abs(p1[8] - 100.0) < 1e-9, "%.2f" % p1[8])
    chk("draws=55 => 550（随 draws 线性）", abs(p2[8] - 550.0) < 1e-9, "%.2f" % p2[8])
    chk("55 次的进度 > 10 次的进度", p2[8] > p1[8])

    print("\n5) pool 含 CTRL 时 count 模式不崩")
    try:
        c2 = make_ctrl("count", pool=[5, "CTRL", 8])
        tab3, pick3, _ = tab_of(c2, gids)
        chk("CTRL 在 pool 里能 draw()", True,
            "偏置局 %d/%d" % (sum(1 for v in pick3.values() if v is not None), len(gids)))
    except Exception as exc:
        chk("CTRL 在 pool 里能 draw()", False, "%s: %s" % (type(exc).__name__, exc))

    print()
    if FAIL:
        print("RESULT: FAIL (%d)" % len(FAIL))
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
