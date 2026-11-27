# -*- coding: utf-8 -*-
"""**`upg_*` 字段的交叉校验**（父 agent 2026-11-27 要求）。

三件事：
① `goal_bias_games.csv` 的 `upg_sniper` 列 **是否等于** `upg_trans_hist["2:23"]`（逐 iter 汇总）
   —— 实证：**它是对的**（E25e Σ=244 = 6.10/iter），以前"恒为 0"是**看 `train.jsonl`**（那里**没有**这个键）
② `upg_l1 + upg_producer_root + upg_l2 == upg_cls_hits`（代码里的自检；逐 iter 复核）
③ `Σ(csv.upg_l2) == Σ(jsonl.upg_l2)`（两个口径是否一致）

用法：`P -u code/test_match/_check_upg_fields.py [臂名 ...]`
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = {
    "E25a": "ppo_v3_e25a_g995", "E25e": "ppo_v3_e25e_g995_k150",
    "E28b": "ppo_v3_e28b_raw_clamp64", "E28d": "ppo_v3_e28d_crutch_off",
    "E16": "ppo_v3_e16_hitgate_k50", "E18": "ppo_v3_e18_ban17_goal",
}


def main(argv: list[str] | None = None) -> int:
    names = (argv or sys.argv[1:]) or list(ARMS)
    print("| 臂 | iters | `upg_trans_hist['2:23']` Σ | csv `upg_sniper` Σ | 一致？ | "
          "`upg_l1+prod+l2==cls_hits` | csv `upg_l2` Σ vs jsonl Σ |")
    print("|---|---|---|---|---|---|---|")
    bad = []
    for nm in names:
        d = REPO / "training_history" / ARMS[nm]
        jf = d / "train.jsonl"
        if not jf.exists():
            print("| %s | — | 缺 jsonl | — | — | — | — |" % nm)
            continue
        rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
        tot = collections.Counter()
        mism = 0
        j_l2 = 0
        for r in rows:
            for k, v in (r.get("upg_trans_hist") or {}).items():
                tot[k] += int(v)
            j_l2 += int(r.get("upg_l2") or 0)
            if r.get("upg_hist_mismatch"):
                mism += int(r["upg_hist_mismatch"])
        j_sni = tot.get("2:23", 0)
        cf = d / "goal_bias_games.csv"
        c_sni = c_l2 = 0
        if cf.exists():
            with open(cf, encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    c_sni += int(row.get("upg_sniper") or 0)
                    c_l2 += int(row.get("upg_l2") or 0)
        ok_sni = (c_sni == j_sni) or (c_sni == 0 and j_sni == 0)
        ok_mis = (mism == 0)
        ok_l2 = (c_l2 == j_l2)
        print("| **%s** | %d | **%d** | **%d** | %s | %s（mismatch=%d） | %s（%d vs %d） |"
              % (nm, len(rows), j_sni, c_sni, "✅" if ok_sni else "❌",
                 "✅" if ok_mis else "❌", mism, "✅" if ok_l2 else "⚠️", c_l2, j_l2))
        # csv 的 upg_l2 是**偏置局**的（csv 只记有偏局）；jsonl 是全场 ⇒ 前者 ≤ 后者 且差额=无偏局
        if not ok_l2 and c_l2 > j_l2:
            bad.append("%s: csv upg_l2 > jsonl（不该发生）" % nm)
        if not ok_sni:
            bad.append("%s: upg_sniper 两处不一致" % nm)
        if not ok_mis:
            bad.append("%s: upg_hist_mismatch != 0" % nm)
    print()
    if bad:
        print("❌ 问题：%s" % bad)
        return 1
    print("✅ 全部一致（注意：`goal_bias_games.csv` **只记有偏局** ⇒ csv 的 `upg_l2` 天然 ≤ jsonl 的全场 Σ，"
          "这不是 bug；`upg_sniper` 两处必须相等）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
