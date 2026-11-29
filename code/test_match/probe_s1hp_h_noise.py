# -*- coding: utf-8 -*-
"""**"零杀蚁基线"探针**：s1hp 的 Δhp_us 里有多少**不是**来自杀蚁？

原本的零假设（**已被数据推翻，见下**）：

* 闪电只伤敌方蚂蚁与塔；本实验两方 0 塔。
* 所以若某候选格**半径 3 内一只敌方蚂蚁都没有**，"放闪电"与"不放"似乎应该等价 ⇒ 真实 Δ ≡ 0。

**实测 Δ ≠ 0**（H=32：mean +1.29 HP、76% 非零、P(|Δ|≥2)=47%）。读引擎源码找到机制
（`code/cpp_engine/src/game.cpp:288-298`）：

    风暴在 `damage_risk_field[!player]`（**敌方**的危险场）里刷出一块半径 3 的
    "危险区"、持续 15 回合；而蚂蚁移动评分里 `- move_weights.control_risk * control_cost`
    （普通蚁 1.15 / 战斗蚁 0.45）⇒ **蚂蚁会绕着风暴区走**。

⇒ 这个读数不是"噪声"，是**威慑/绕路收益**：即使放的那一刻一只蚂蚁都不在范围内，
风暴区也会让后续经过的敌方蚂蚁改道（以及走进来的蚂蚁照样被电）。于是它给出
Δ 的一个**下界分解**：

    Δ(cell) ≈ [这只被电死的收益] + [15 回合危险区的绕路收益]

本探针报告后者随 H 的变化，以及"分辨率"：`sd(Δ_far) ≈ 2 HP` ⇒ **单格 Δ 之间
差不到 ~2 HP 的排序不可信**（含少量"世界线错位"噪声——CRN 只共享起点，落闪电一旦
改变了当回合的蚂蚁数量/位置，引擎每回合的 RNG 抽取次数可能就不同，两条世界线在若干
回合后实际已经错开；本探针**无法**把这块与绕路收益分开，只能说 sd 是**上界**，
且它在 H=32→96 上基本不随 H 增长（1.96→2.10→1.97），说明主要不是雪崩式混沌）。

用法：
    python code/test_match/probe_s1hp_h_noise.py --hs 8 16 24 32 48 64 96 \\
        --seeds 41000 41001 41002 --cells 12
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lb_lightning_common as C          # noqa: E402
import lb_lightning_s1hp as s1           # noqa: E402

from probe_s1hp_h_agreement import collect_states  # noqa: E402  （同一套"真局面"采集）

_arms: dict = {}


def far_cells(state, player, cells, n_pick):
    """合法格中**半径 3 内无敌方蚂蚁**的那些（按字典序等距取 `n_pick` 个，确定性）。"""
    grid = s1.enemy_count_grid(state, player)
    xs, ys = np.nonzero(np.asarray(cells, dtype=bool) & (grid == 0.0))
    if xs.size == 0:
        return []
    order = np.lexsort((ys, xs))
    pick = order[np.linspace(0, order.size - 1, min(n_pick, order.size)).astype(int)]
    return [(int(xs[i]), int(ys[i])) for i in sorted(set(pick.tolist()))]


def delta_for(state, player, cell, hold_hp, horizon):
    s2 = state.clone()
    op = C.make_lightning_op(*cell)
    if not s2.can_apply_operation(player, op, []):
        return None
    s2.apply_operation_list(player, [op])
    return float(s1.rollout_hp_us(s2, player, horizon) - hold_hp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hs", type=int, nargs="+", default=[8, 16, 24, 32, 48, 64, 96])
    ap.add_argument("--seeds", type=int, nargs="+", default=[41000, 41001, 41002])
    ap.add_argument("--cells", type=int, default=12, help="每个决策点取几个'无敌人'格")
    ap.add_argument("--topk", type=int, default=s1.TOPK_DEFAULT)
    ap.add_argument("--out", default="training_history/runs/s1hp_h_noise")
    a = ap.parse_args()

    t0 = time.time()
    states = collect_states(a.seeds)
    print(f"[probe] 可放闪电的决策点 {len(states)} 个（seed {a.seeds}，规则臂推进）", flush=True)

    far_d = {h: [] for h in a.hs}
    sig_gap = {h: [] for h in a.hs}      # 被选中那格 Δ − 候选 Δ 均值（同一次决策内）
    n_used = 0
    for (sd, rnd, pl, st, cells) in states:
        fs = far_cells(st, pl, cells, a.cells)
        if not fs:
            continue
        n_used += 1
        for h in a.hs:
            hold = s1.rollout_hp_us(st, pl, h)
            for cell in fs:
                d = delta_for(st, pl, cell, hold, h)
                if d is not None:
                    far_d[h].append(d)
            # 信号：与 s1hp 同一次决策内的「最优 Δ − 候选 Δ 均值」
            arm = _arms.setdefault(h, s1.make_arm(h, a.topk))
            arm.choose_cell(st, pl, cells)
            sig_gap[h].append(_gap(arm))
    print(f"[probe] 实际参与统计的决策点 {n_used} 个；每点 {len(fs) if n_used else 0} 个无敌人格",
          flush=True)

    print("\n── 零杀蚁基线（放的那一刻半径 3 内无敌人）→ 威慑/绕路收益 + 随机流错位上界 ──")
    rows = []
    for h in a.hs:
        x = np.asarray(far_d[h], dtype=np.float64)
        g = np.asarray(sig_gap[h], dtype=np.float64)
        if x.size == 0:
            continue
        row = dict(H=h, n=int(x.size), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                   absmax=float(np.abs(x).max()),
                   p_abs_ge1=float(np.mean(np.abs(x) >= 1.0)),
                   p_abs_ge2=float(np.mean(np.abs(x) >= 2.0)),
                   frac_nonzero=float(np.mean(x != 0.0)),
                   signal_gap_mean=float(g.mean()) if g.size else 0.0)
        row["snr"] = row["signal_gap_mean"] / row["sd"] if row["sd"] > 0 else float("inf")
        rows.append(row)
        print(f"H={h:<3d} n={row['n']:<5d} mean {row['mean']:+6.3f}  sd {row['sd']:5.3f}  "
              f"max|Δ| {row['absmax']:4.0f}  P(|Δ|≥1) {row['p_abs_ge1']*100:5.1f}%  "
              f"P(|Δ|≥2) {row['p_abs_ge2']*100:5.1f}%  非零 {row['frac_nonzero']*100:5.1f}%  "
              f"｜信号(最优−均值) {row['signal_gap_mean']:+5.2f} ⇒ 信/噪 {row['snr']:5.2f}", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "noise.json").write_text(json.dumps(
        dict(n_decisions=n_used, seeds=a.seeds, cells=a.cells, hs=a.hs,
             arm_file=str(s1.__file__), rows=rows, elapsed_s=time.time() - t0,
             argv=" ".join(sys.argv)), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[probe] 已写 {out}/noise.json（{time.time()-t0:.0f}s）", flush=True)
    return 0


def _gap(arm) -> float:
    """本次决策内 `最优 Δ − 候选 Δ 均值`（用快照累计量做差分，不改臂的任何口径）。"""
    z = arm.snapshot()
    prev = arm.__dict__.setdefault("_gap_prev", {"best": 0.0, "sum": 0.0, "n": 0})
    best_sum = float(z["d_best_mean"]) * int(z["n_dec"])
    d_sum = float(z["d_mean"]) * int(z["d_n"])
    d_n = int(z["d_n"])
    db, ds, dn = best_sum - prev["best"], d_sum - prev["sum"], d_n - prev["n"]
    prev.update(best=best_sum, sum=d_sum, n=d_n)
    return (db - ds / dn) if dn else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
