"""各候选类型在**叶子处**的我方塔数（K_TOWER 的作用对象）2026-11-08。

若各类型的叶子塔数几乎一样 ⇒ `K_TOWER×(我方塔数)` 对它们是**几乎相同的平移**，
无法"只压建塔不压拆塔"。
"""
from __future__ import annotations

import json
import statistics as S
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "code" / "test_match"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from simulate_tower_k_rescore import load, kind  # noqa: E402


def main() -> int:
    dumps = ["match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform/dump_a",
             "match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform/dump_b"]
    rows = defaultdict(list)
    for d in dumps:
        for dec in load(REPO / d):
            for c in dec["cands"]:
                rows[c["kind"]].append(c["tow"])
    print(f"{'候选类型':<12}{'n':>7}{'叶子我方塔数 均值':>16}{'中位':>7}")
    for k, xs in sorted(rows.items(), key=lambda kv: -len(kv[1])):
        print(f"{k:<12}{len(xs):>7}{S.mean(xs):>16.2f}{S.median(xs):>7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
