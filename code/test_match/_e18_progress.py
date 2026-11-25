# -*- coding: utf-8 -*-
"""逐 iter 关键列（进度 + 门控/η + L2 + 稳定性）。只读 jsonl。

用法：`P -u code/test_match/_e18_progress.py [dir] [--tail N]`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="training_history/ppo_v3_e18_ban17_goal")
    ap.add_argument("--tail", type=int, default=0, help="0 = 全部")
    args = ap.parse_args(argv)
    rows = [json.loads(l) for l in
            (REPO / args.dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.tail:
        rows = rows[-args.tail:]
    print("| iter | wall_s | dec | p_eff | η_scale | min_hit | gate | none% | upg_l1 | upg_l2 "
          "| 2:23 | cls8 | coins_p50 | coins_p90 | entropy | hold% | ratio_p99 | clip |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        h = {str(k): v for k, v in (r.get("upg_trans_hist") or {}).items()}
        n23 = sum(int(v) for k, v in h.items() if k.endswith(":23"))
        ch = r.get("class_hist") or []
        c8 = 0
        if isinstance(ch, dict):
            c8 = int(ch.get("8", 0))
        elif len(ch) > 8:
            c8 = int(ch[8])
        print("| %d | %.0f | %d | %.4f | %.4f | %s | %s | %.1f | %d | %d | %d | %d | %.1f | %.1f "
              "| %.4f | %.1f | %.4f | %.4f |"
              % (r["iter"], r.get("wall_iter_s", 0), r.get("decisions", 0),
                 r.get("goal_bias_p_eff", float("nan")), r.get("goal_bias_eta_scale", 1.0),
                 r.get("goal_bias_gate_min_hit"), r.get("goal_bias_gate_open"),
                 r.get("goal_bias_none_pct", float("nan")),
                 r.get("upg_l1", 0), r.get("upg_l2", 0), n23, c8,
                 r.get("coins_p50", float("nan")), r.get("coins_p90", float("nan")),
                 r.get("entropy", float("nan")), r.get("hold_pct", float("nan")),
                 r.get("ratio_p99", float("nan")), r.get("clip_frac", float("nan"))))
    tot_l2 = sum(r.get("upg_l2", 0) for r in rows)
    print("\n- Σupg_l2 = %d（%.2f/iter）" % (tot_l2, tot_l2 / max(len(rows), 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
