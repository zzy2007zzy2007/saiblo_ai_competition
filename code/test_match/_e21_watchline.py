# -*- coding: utf-8 -*-
"""E21（两阶段同时开）的**一行**读数 + 告警。供 `_tmp_e21_watch.sh` 每 20 min 调用。

一行里给用户要求监控的全部量：
`min_j hit`（goal-bias 门控）/ `explore_beta_gate_min`（奖励门控）/ none 组 `upg_l2` / `upg_sniper`
/ `coins_p90` / `entropy` / `upg_l1` / 剂量 `std%`。

告警阈值（用户 2026-11-25 定）：
* iter ≥ 80 且 `min_j hit < 50` ⇒ `ALERT`（阶段一都没达标）
* iter ≥ 100 且 `explore_beta_gate_min < 150` ⇒ `ALERT`（K₂ 永不达标，建议降到 100）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="training_history/ppo_v3_e21_both_long")
    ap.add_argument("--alert", action="store_true")
    args = ap.parse_args(argv)
    p = Path(args.dir)
    p = p if p.is_absolute() else (REPO / p)
    f = p / "train.jsonl"
    if not f.exists():
        print("no train.jsonl")
        return 1
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    r = rows[-1]
    it = int(r["iter"])
    nh = r.get("goal_bias_gate_min_hit")
    bm = r.get("explore_beta_gate_min")
    rs, ad = r.get("explore_r_aux_std"), r.get("adv_std")
    pct = (100.0 * float(rs) / float(ad)) if rs and ad else float("nan")
    hp = {str(k): v for k, v in (r.get("upg_trans_hist") or {}).items()}
    tot23 = sum(int(v) for k, v in hp.items() if k.endswith(":23"))
    all23 = 0
    for x in rows:
        for k, v in (x.get("upg_trans_hist") or {}).items():
            if str(k).endswith(":23"):
                all23 += int(v)
    print("iter=%d | min_hit=%s (K1=%s, open=%s, t_open=%s) | beta_gate_min=%s (K2=%s) | "
          "upg_l1=%s upg_l2=%s 2:23(本iter)=%d | coins_p50/p90=%.1f/%.1f | entropy=%.4f | "
          "hold=%.1f%% | dose std%%=%.2f"
          % (it, nh, r.get("goal_bias_gate_k"), r.get("goal_bias_gate_open"),
             r.get("goal_bias_gate_t_open"), bm, r.get("explore_beta_gate_k"),
             r.get("upg_l1"), r.get("upg_l2"), tot23,
             r.get("coins_p50", float("nan")), r.get("coins_p90", float("nan")),
             r.get("entropy", float("nan")), r.get("hold_pct", float("nan")), pct))
    tot_l2 = sum(int(x.get("upg_l2") or 0) for x in rows)
    print("Σupg_l2（全 run）=%d | upg_trans_hist 里 :23 合计（全 run）=%d" % (tot_l2, all23))
    if args.alert:
        if it >= 80 and nh is not None and float(nh) < 50:
            print("ALERT iter=%d：min_j hit=%s < 50 ⇒ 阶段一都没达标（按用户要求停）" % (it, nh))
        if it >= 100 and bm is not None and float(bm) < 150:
            print("ALERT iter=%d：explore_beta_gate_min=%s < K2=150 ⇒ β 永不退火（建议 K₂=100）"
                  % (it, bm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
