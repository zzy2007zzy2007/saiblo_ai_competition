# -*- coding: utf-8 -*-
"""E18 vs E16 vs E8b：逐 iter 行为/金币/升级/塔 的并排读数（只读 jsonl）。"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = (("E8b", "training_history/ppo_v3_e8b_scratch_control"),
        ("E16", "training_history/ppo_v3_e16_hitgate_k50"),
        ("E18", "training_history/ppo_v3_e18_ban17_goal"),
        ("E19", "training_history/ppo_v3_e19_gateeta_noban"),
        ("E20", "training_history/ppo_v3_e20_lowfreq_reward"))
KEYS = ("decisions", "rounds_per_game", "build_per_game", "demolish_per_game",
        "lightning_per_game", "tower_life_mean", "tower_born_per_game", "upg_l1", "upg_l2",
        "upg_producer_root", "hold_pct", "downgrade_pct", "coins_p10", "coins_p50",
        "coins_p90", "coins_ge90_pct", "wall_iter_s", "decisions_per_s", "light_avail_pct")


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    data = {}
    for nm, rel in ARMS:
        f = REPO / rel / "train.jsonl"
        data[nm] = load(f) if f.exists() else None
    print("| 指标 | " + " | ".join(nm for nm, _ in ARMS) + " |")
    print("|---|---|---|---|")
    for k in KEYS:
        cells = []
        for nm, _ in ARMS:
            rows = data[nm]
            if not rows:
                cells.append("—")
                continue
            v = [r[k] for r in rows if r.get(k) is not None]
            if not v:
                cells.append("—")
                continue
            if k in ("upg_l1", "upg_l2", "upg_producer_root"):
                cells.append("Σ%d（%.2f/iter）" % (sum(v), st.mean(v)))
            elif k == "lightning_per_game":
                cells.append("Σ%.1f" % sum(v))
            else:
                cells.append("%.2f" % st.mean(v))
        print("| %s | %s |" % (k, " | ".join(cells)))
    print()
    for nm, _ in ARMS:
        rows = data[nm]
        if not rows:
            continue
        agg: dict[str, int] = {}
        for r in rows:
            ch = r.get("class_hist") or []
            if isinstance(ch, dict):
                for k2, v2 in ch.items():
                    agg[str(k2)] = agg.get(str(k2), 0) + int(v2)
            else:
                for i, v2 in enumerate(ch):
                    if int(v2):
                        agg[str(i)] = agg.get(str(i), 0) + int(v2)
        tot = sum(agg.values())
        print("%s class_hist（%d iter，Σ%d dp）: %s" % (
            nm, len(rows), tot,
            {k2: "%.2f%%" % (100.0 * v2 / tot) for k2, v2 in sorted(agg.items(), key=lambda kv: -kv[1])}))
        h2: dict[str, int] = {}
        for r in rows:
            for k2, v2 in (r.get("upg_trans_hist") or {}).items():
                h2[str(k2)] = h2.get(str(k2), 0) + int(v2)
        print("   upg_trans_hist: %s" % dict(sorted(h2.items(), key=lambda kv: -kv[1])))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
