# -*- coding: utf-8 -*-
"""E20 监控：β / 覆盖门控 / 剂量 / 升级 / 金币 / 稳定性（只读 jsonl）。

用户要求逐 iter 盯 `explore_beta_gate_min`（**β 门控没有安全阀**）：
若 t≈30 时仍 < K2=60 ⇒ "永不退火"预兆 ⇒ 立刻上报。

用法：`P -u code/test_match/_e20_monitor.py [dir] [--tail N]`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="training_history/ppo_v3_e20_lowfreq_reward")
    ap.add_argument("--tail", type=int, default=0)
    args = ap.parse_args(argv)
    p = REPO / args.dir / "train.jsonl"
    if not p.exists():
        print("还没有 train.jsonl：%s" % p)
        return 1
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.tail:
        rows = rows[-args.tail:]
    print("| iter | β | gate_min | gate | t_open | r_aux_std | adv_std | std% | upg_l1 | upg_l2 "
          "| coins_p50 | coins_p90 | entropy | hold% | ratio_p99 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        # 逐 iter 的门控读数是**平铺键**（`explore_beta_gate_*`）；`summary.json` 里才是嵌套的
        rs = r.get("explore_r_aux_std")
        ad = r.get("adv_std")
        pct = (100.0 * float(rs) / float(ad)) if rs and ad else float("nan")
        print("| %d | %s | %s | %s | %s | %s | %s | %.1f%% | %d | %d | %.1f | %.1f | %.4f "
              "| %.1f | %.4f |"
              % (r["iter"], r.get("explore_beta"), r.get("explore_beta_gate_min"),
                 r.get("explore_beta_gate_open"), r.get("explore_beta_gate_t_open"),
                 ("%.4f" % rs) if rs else "—", ("%.4f" % ad) if ad else "—", pct,
                 r.get("upg_l1", 0), r.get("upg_l2", 0),
                 r.get("coins_p50", float("nan")), r.get("coins_p90", float("nan")),
                 r.get("entropy", float("nan")), r.get("hold_pct", float("nan")),
                 r.get("ratio_p99", float("nan"))))
    k = rows[-1].get("explore_beta_gate_k")
    last = rows[-1]
    mn = last.get("explore_beta_gate_min")
    print("\n- K2 = %s；当前 iter %d 的 `min_j N_j` = **%s**" % (k, last["iter"], mn))
    if k and mn is not None:
        d = float(k) - float(mn)
        print("- 距达标还差 **%d** 次执行" % int(max(d, 0)))
        if len(rows) >= 6:
            m5 = rows[-1].get("explore_beta_gate_min")
            m0 = rows[-6].get("explore_beta_gate_min")
            if m5 is not None and m0 is not None:
                rate = (float(m5) - float(m0)) / 5.0
                print("- 最近 5 iter 速率 = %.1f 次/iter ⇒ 预计还需 %.0f 个 iter%s"
                      % (rate, (d / rate) if rate > 0 else float("inf"),
                         "" if rate > 0 else "（**速率为 0 ⇒ 永不达标，必须上报**）"))
    tot_l2 = sum(int(r.get("upg_l2") or 0) for r in rows)
    print("- Σupg_l2 = %d（%.2f/iter）" % (tot_l2, tot_l2 / max(len(rows), 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
