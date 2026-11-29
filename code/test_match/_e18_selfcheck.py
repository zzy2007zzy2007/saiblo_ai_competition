# -*- coding: utf-8 -*-
"""E18 生效性自检 + 判据汇总（只读 jsonl/csv）。

用法：
  P=D:/anaconda3/envs/pytorch-gpu/python.exe
  $P -u code/test_match/_e18_selfcheck.py training_history/ppo_v3_e18_ban17_goal
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="training_history/ppo_v3_e18_ban17_goal")
    ap.add_argument("--n-head", type=int, default=2, help="前 N 个 iter 详细打（生效性自检）")
    args = ap.parse_args(argv)

    d = REPO / args.dir
    rows = load_jsonl(d / "train.jsonl")
    print(f"# {args.dir}（{len(rows)} iter）")
    k0 = set(rows[0].keys())
    print("keys:", sorted(k0))
    print()
    print("## 生效性自检：class_hist[17] / lightning_per_game / n_light_avail")
    print("| iter | class_hist[17] | lightning/game(算) | lightning_per_game(字段) | n_light_avail "
          "| n_light_avail/game | games | buffered_cls17? |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        ch = r.get("class_hist")
        g = r.get("games_per_iter") or r.get("n_games") or 32
        c17 = None
        if isinstance(ch, dict):
            c17 = ch.get("17", ch.get(17, 0))
        elif isinstance(ch, list) and len(ch) >= 18:
            c17 = ch[17]
        nl = r.get("n_light_avail")
        fld = r.get("lightning_per_game")
        if r["iter"] < args.n_head or r["iter"] in (rows[-1]["iter"],):
            print(f"| {r['iter']} | {c17} | {(c17 / g) if c17 is not None else '?'} | {fld} "
                  f"| {nl} | {(nl / g) if nl is not None else '?'} | {g} | "
                  f"{r.get('buffered_class_cnt', {}).get('17') if isinstance(r.get('buffered_class_cnt'), dict) else '—'} |")
    tot17 = sum((r.get("class_hist") or {}).get("17", 0) if isinstance(r.get("class_hist"), dict)
                else (r["class_hist"][17] if isinstance(r.get("class_hist"), list) and len(r["class_hist"]) > 17 else 0)
                for r in rows)
    nl_tot = sum(int(r.get("n_light_avail") or 0) for r in rows)
    print(f"\n- **class_hist[17] 全 run 合计 = {tot17}**（期望 0）")
    print(f"- **n_light_avail 全 run 合计 = {nl_tot}**（ban 生效时结构性 0：`available_classes` 已剔除 17）")
    # 探针里的闪电条件概率（jsonl 若记）
    pk = [k for k in rows[0] if "probe" in k.lower()]
    print(f"- 探针字段: {pk}")
    for k in pk:
        v = [r[k] for r in rows if r.get(k) is not None]
        if v and isinstance(v[0], dict):
            print(f"  - {k}: 末 iter = {v[-1]}")

    print("\n## 行为/金币/升级 汇总（40 iter 均值）")
    def col(k, f=float):
        return [f(r[k]) for r in rows if r.get(k) is not None]
    for k in ("coins_p10", "coins_p50", "coins_p90", "coins_ge90_pct", "upg_l1", "upg_l2",
              "upg_sniper", "hold_pct", "ratio_p99", "entropy", "clip_frac", "approx_kl"):
        v = col(k)
        if v:
            print(f"- {k}: mean {st.mean(v):.3f} / min {min(v):.3f} / max {max(v):.3f} / sum {sum(v):.1f}")
    print("\n- class_hist 合计（全 run）:")
    agg: dict[str, int] = {}
    for r in rows:
        ch = r.get("class_hist") or {}
        if isinstance(ch, dict):
            for k, v in ch.items():
                agg[str(k)] = agg.get(str(k), 0) + int(v)
        else:                                     # list[24]
            for i, v in enumerate(ch):
                if int(v):
                    agg[str(i)] = agg.get(str(i), 0) + int(v)
    print("  ", dict(sorted(agg.items(), key=lambda kv: -kv[1])))
    print("\n- 逐 iter 行为（build/down/light/tower_life/upg_l1/upg_l2/light_avail_pct）:")
    print("| iter | build/g | demolish/g | light/g | tower_life_mean | upg_l1 | upg_l2 | light_avail% |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %d | %.2f | %.2f | %.3f | %.2f | %d | %d | %.3f |"
              % (r["iter"], r.get("build_per_game", float("nan")),
                 r.get("demolish_per_game", float("nan")),
                 r.get("lightning_per_game", float("nan")),
                 r.get("tower_life_mean", float("nan")),
                 r.get("upg_l1", -1), r.get("upg_l2", -1),
                 r.get("light_avail_pct", float("nan"))))
    print("\n- upg_trans_hist 合计（TowerType 对；2:23 = QUICK→SNIPER）:")
    agg2: dict[str, int] = {}
    for r in rows:
        for k, v in (r.get("upg_trans_hist") or {}).items():
            agg2[str(k)] = agg2.get(str(k), 0) + int(v)
    print("  ", dict(sorted(agg2.items(), key=lambda kv: -kv[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
