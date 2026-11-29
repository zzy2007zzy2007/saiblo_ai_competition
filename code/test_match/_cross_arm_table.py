# -*- coding: utf-8 -*-
"""**跨臂对照表**（E8b / E16 / E18 / E19 / E20 / E21）：把"机制"这条线的读数放一张表里。

只读 `train.jsonl`（+ 有 goal-bias 的臂再读 `goal_bias_games.csv`），不跑任何对局。

用法：`P -u code/test_match/_cross_arm_table.py [--md out.md]`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = (
    ("E8b（λ=0 基线）", "training_history/ppo_v3_e8b_scratch_control"),
    ("E16（goal-bias + hit 门控）", "training_history/ppo_v3_e16_hitgate_k50"),
    ("E18（+禁闪电 17）", "training_history/ppo_v3_e18_ban17_goal"),
    ("E19（+η 跟门控）", "training_history/ppo_v3_e19_gateeta_noban"),
    ("E20（低频奖励，无 goal-bias）", "training_history/ppo_v3_e20_lowfreq_reward"),
    ("E21（两阶段同时开，36/160）", "training_history/ppo_v3_e21_both_long_stopped"),
)


def load(d: Path) -> list[dict] | None:
    f = d / "train.jsonl"
    if not f.exists():
        return None
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="")
    args = ap.parse_args(argv)
    out: list[str] = []
    out.append("| 臂 | iters | `upg_l2` Σ | `class_hist[8]` | `2:23` | `upg_l1` Σ | `n_upg_avail` Σ |"
               " `upg_argmax%`（末10） | `coins_p50/p90` | `entropy` min/mean | HOLD% |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, rel in ARMS:
        rows = load(REPO / rel)
        if not rows:
            out.append("| %s | 未测 | — | — | — | — | — | — | — | — | — |" % nm)
            continue
        c8 = 0
        h23 = 0
        for r in rows:
            ch = r.get("class_hist") or []
            c8 += int(ch[8]) if isinstance(ch, list) and len(ch) > 8 else int(ch.get("8", 0))
            for k, v in (r.get("upg_trans_hist") or {}).items():
                if str(k).endswith(":23"):
                    h23 += int(v)
        a = [r["upg_argmax_pct"] for r in rows if r.get("upg_argmax_pct") is not None]
        last10 = sum(a[-10:]) / max(len(a[-10:]), 1) if a else float("nan")
        ent = [r["entropy"] for r in rows if r.get("entropy") is not None]
        out.append("| **%s** | %d | **%d** | **%d** | %d | %d | %d | %.2f%% | %.1f/%.1f | "
                   "%.3f/%.3f | %.1f |"
                   % (nm, len(rows), sum(int(r.get("upg_l2") or 0) for r in rows), c8, h23,
                      sum(int(r.get("upg_l1") or 0) for r in rows),
                      sum(int(r.get("n_upg_avail") or 0) for r in rows),
                      last10,
                      sum(float(r.get("coins_p50") or 0) for r in rows) / len(rows),
                      sum(float(r.get("coins_p90") or 0) for r in rows) / len(rows),
                      min(ent), sum(ent) / len(ent),
                      sum(float(r.get("hold_pct") or 0) for r in rows) / len(rows)))
    out.append("")
    out.append("### `none` 组（完全无偏置的局）—— 主判据")
    out.append("")
    out.append("| 臂 | none 局数 | `upg_l2>0` 局 | `upg_l2` Σ | `upg_sniper>0` 局 |")
    out.append("|---|---|---|---|---|")
    for nm, rel in ARMS:
        f = REPO / rel / "goal_bias_games.csv"
        if not f.exists():
            note = "（无 goal-bias ⇒ 全部局都是无偏置；`upg_l2` 见上表）"
            out.append("| %s | %s | — | — | — |" % (nm, note))
            continue
        import pandas as pd

        d = pd.read_csv(f)
        n = d[d.biased == 0]
        out.append("| **%s** | %d | **%d** | %d | %d |"
                   % (nm, len(n), int((n.upg_l2 > 0).sum()), int(n.upg_l2.sum()),
                      int((n.upg_sniper > 0).sum())))
    text = "\n".join(out)
    print(text)
    if args.md:
        p = Path(args.md)
        p = p if p.is_absolute() else (REPO / p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print("\n[md] -> %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
