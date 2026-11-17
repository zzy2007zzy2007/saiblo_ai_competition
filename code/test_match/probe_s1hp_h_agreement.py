# -*- coding: utf-8 -*-
"""**H 的饱和点探针**：同一局面上，不同 H 的 Δhp_us argmax 到底有多一致？

为什么要它：`lb_lightning_s1hp_sweep.py` 用真对局胜负比不同 H（裁判最硬，但每组 256 局）；
这个探针用**选格一致率**直接回答"H 再长还有没有用"：
  * 若 `agreement(H, 32) ≈ 100%` ⇒ H>32 只是多花算力，选格已经收敛；
  * 若仍明显 <100% ⇒ 长视界还在改变决策（那就要看它改得对不对，得靠胜负）。

口径与 `lb_lightning_s1hp.py` 完全一致（同一份 `choose_cell`、同一个 top-K 预筛、
同一个 `pick_best_cell`、并列按 (x,y) 字典序）；局面来自**真对局**（用规则臂推进）。

用法：
    python code/test_match/probe_s1hp_h_agreement.py --hs 8 16 24 32 48 64 96 \\
        --seeds 41000 41001 41002 --topk 24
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
import lb_lightning_rule as rule_arm     # noqa: E402
import lb_lightning_s1hp as s1           # noqa: E402


def collect_states(seeds, max_rounds=C.MAX_ROUNDS):
    """用规则臂把真对局推到底，收集**每一个可放闪电的决策点**（本回合还没结算）。"""
    out = []
    for seed in seeds:
        st = C.new_state(int(seed))
        for _ in range(1, max_rounds + 1):
            if st.terminal:
                break
            for pl in (0, 1):
                if st.terminal:
                    break
                if C.lightning_fireable(st, pl):
                    out.append((int(seed), int(st.round_index), pl,
                                st.clone(), C.legal_cells(st, pl)))
                ops, _info = C.decide(st, pl, rule_arm.choose_cell)
                C.apply_ops(st, pl, ops)
            if st.terminal:
                break
            st.advance_round()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hs", type=int, nargs="+", default=[8, 16, 24, 32, 48, 64, 96])
    ap.add_argument("--seeds", type=int, nargs="+", default=[41000, 41001, 41002])
    ap.add_argument("--topk", type=int, default=s1.TOPK_DEFAULT)
    ap.add_argument("--out", default="training_history/runs/s1hp_h_agreement")
    a = ap.parse_args()

    t0 = time.time()
    states = collect_states(a.seeds)
    print(f"[probe] 可放闪电的决策点 {len(states)} 个（seed {a.seeds}，规则臂推进）", flush=True)

    picks = {h: [] for h in a.hs}
    ms = {h: 0.0 for h in a.hs}
    ties = {h: 0 for h in a.hs}
    same_rule = {h: 0 for h in a.hs}
    dstat = {h: [] for h in a.hs}
    best = {h: [] for h in a.hs}
    for (sd, rnd, pl, st, cells) in states:
        rc = rule_arm.choose_cell(st, pl, cells)
        for h in a.hs:
            arm = s1.make_arm(h, a.topk)
            t1 = time.perf_counter()
            c = arm.choose_cell(st, pl, cells)
            ms[h] += time.perf_counter() - t1
            z = arm.snapshot()
            picks[h].append(tuple(c) if c else None)
            ties[h] += int(z["n_tie_max"])
            same_rule[h] += int(tuple(c) == tuple(rc)) if c else 0
            dstat[h].append(float(z["d_mean"]))
            best[h].append(float(z["d_best_mean"]))

    n = len(states)
    print("\n── 相对 H=32 的选格一致率（H 是否饱和）──────────────────────────")
    ref = picks[32] if 32 in picks else picks[a.hs[len(a.hs) // 2]]
    ref_name = 32 if 32 in picks else a.hs[len(a.hs) // 2]
    agg_ref = {}
    for h in a.hs:
        same = sum(1 for x, y in zip(picks[h], ref) if x == y)
        agg_ref[h] = same / max(n, 1)
    for h in a.hs:
        print(f"H={h:<3d} 与 H={ref_name} 同格 {agg_ref[h]*100:6.1f}%"
              f"｜并列率 {ties[h]/max(n,1)*100:5.1f}%"
              f"｜与规则同格 {same_rule[h]/max(n,1)*100:5.1f}%"
              f"｜Δ 均值 {np.mean(dstat[h]):+6.2f} / 被选格 Δ {np.mean(best[h]):+6.2f}"
              f"｜单决策 {1000*ms[h]/max(n,1):6.1f} ms", flush=True)

    print("\n── 两两一致率矩阵 ──────────────────────────────────────────────")
    hs = list(a.hs)
    print("      " + "".join(f"{h:>8d}" for h in hs))
    mat = {}
    for h1 in hs:
        row = []
        for h2 in hs:
            same = sum(1 for x, y in zip(picks[h1], picks[h2]) if x == y)
            row.append(same / max(n, 1))
        mat[h1] = row
        print(f"H={h1:<4d}" + "".join(f"{v*100:7.1f}%" for v in row), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(n_states=n, seeds=a.seeds, topk=a.topk, hs=hs,
                   arm_file=str(s1.__file__),
                   agreement_to_ref=agg_ref, ref_H=ref_name, matrix=mat,
                   tie_rate={h: ties[h] / max(n, 1) for h in hs},
                   same_as_rule={h: same_rule[h] / max(n, 1) for h in hs},
                   d_mean={h: float(np.mean(dstat[h])) for h in hs},
                   d_best={h: float(np.mean(best[h])) for h in hs},
                   ms_mean={h: 1000 * ms[h] / max(n, 1) for h in hs},
                   elapsed_s=time.time() - t0, argv=" ".join(sys.argv))
    (out / "agreement.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"\n[probe] 已写 {out}/agreement.json（{time.time()-t0:.0f}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
