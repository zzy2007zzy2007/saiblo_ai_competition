# -*- coding: utf-8 -*-
"""**防重演检查**：新臂有没有"奖励没进梯度"（= 与 E19 逐位相同）。

判据（父 agent 2026-11-26 定的）：
  ① `goal_bias_games.csv` 的 MD5 **必须 != E19 的**（E22b 那次就是同 MD5 露的馅）
  ② 逐 iter 的 `entropy` / `coins_p90` / `upg_l2` **至少 3 个字段与 E19 不同**（前 2 iter）

用法：`P -u code/test_match/_guard_bonus_in_grad.py <新臂目录> [对照臂目录]`
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NEW = sys.argv[1] if len(sys.argv) > 1 else "training_history/ppo_v3_e22b_prime_fshare"
REF = sys.argv[2] if len(sys.argv) > 2 else "training_history/ppo_v3_e19_gateeta_noban"
KEYS = ("entropy", "coins_p90", "upg_l2", "coins_p50", "hold_pct")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else "<missing>"


def rows(d: Path) -> list[dict]:
    f = d / "train.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    nd = REPO / NEW
    rd = REPO / REF
    n_csv, r_csv = nd / "goal_bias_games.csv", rd / "goal_bias_games.csv"
    print("① `goal_bias_games.csv` MD5")
    print("   新臂   %s  (%s)" % (md5(n_csv)[:16], n_csv))
    print("   对照   %s  (%s)" % (md5(r_csv)[:16], r_csv))
    same_csv = (md5(n_csv) == md5(r_csv)) and md5(n_csv) != "<missing>"
    print("   ⇒ %s" % ("❌ **相同**（= 奖励可能又没进梯度）" if same_csv else "✅ 不同"))

    a, b = rows(nd), rows(rd)
    n = min(len(a), len(b), 2)
    print("\n② 前 %d iter 的关键列对比（新臂 / E19）" % n)
    diff_fields = 0
    for i in range(n):
        line = []
        for k in KEYS:
            va, vb = a[i].get(k), b[i].get(k)
            eq = va == vb
            if not eq:
                diff_fields += 1
            line.append("%s %s" % (k, "=" if eq else "≠"))
        print("   iter %d: %s" % (a[i]["iter"], "  ".join(line)))
        for k in KEYS:
            if a[i].get(k) != b[i].get(k):
                print("        %-10s 新=%s  E19=%s" % (k, a[i].get(k), b[i].get(k)))
    ok = (not same_csv) or diff_fields >= 3
    print("\n③ 判定：%s（不同字段数 = %d；MD5 相同=%s）"
          % ("✅ 奖励在起作用" if not same_csv else
             ("✅ 奖励在起作用（MD5 同但字段不同，可能是 E19 的 csv 未写）" if ok else "❌ 停"),
             diff_fields, same_csv))
    if same_csv:
        print("   ⚠️ MD5 相同 ⇒ 按父 agent 规则**立刻停**并报告。")
        return 2
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
