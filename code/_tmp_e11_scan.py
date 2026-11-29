"""E11 逐 iter 一行式扫描（临时工具）。用法： python code/_tmp_e11_scan.py <out-dir>"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
rows = [json.loads(x) for x in (d / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
print(f"{d.name}: {len(rows)} iters")
print("it  dec    L2av snip  upg_l2 | 非 0:x 的 upg_trans_hist | c50  c90   建   拆  hold  t(s)  L1av")
for r in rows:
    h = r.get("upg_trans_hist") or {}
    rest = {k: v for k, v in h.items() if not k.startswith("0:")}
    print(f"{r['iter']:>2} {r['decisions']:>6} {r.get('goal_bias_n_avail_l2', 0):>5} "
          f"{r.get('goal_bias_n_avail_UP_SNIPER', 0):>4} {int(r.get('upg_l2') or 0):>6} | "
          f"{rest} | {r['coins_p50']:.1f} {r['coins_p90']:.1f} "
          f"{r['build_per_game']:.1f} {r['demolish_per_game']:.1f} {r['hold_pct']:.1f} "
          f"{r['wall_iter_s']:.0f} {r.get('n_upg_avail', 0)}")
