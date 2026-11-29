"""比较两个 dump 目录的**行为**（按中选候选的 op_type 统计）2026-11-08。

用于"只换叶子价值权重"这类镜像 A/B：胜率可能一样，但**选的招**有没有变？
两边都开 `AZAI_SPARSE_UCB_DUMP=1`（`_DUMP_EVERY` 相同 ⇒ 抽样口径相同）即可直接比。

用法：
    python code/test_match/compare_dump_behavior.py \
        --a <out>/dump_a --b <out>/dump_b --label-a "K=0" --label-b "K1"
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OPNAME = {11: "build", 12: "upgrade", 13: "**downgrade**", 21: "**LIGHT**",
          22: "EMP", 23: "DEFLECT", 24: "EVADE", 31: "gen", 32: "ant"}


def scan(path: Path):
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    kinds = Counter()          # 中选候选的 op 组合 key
    op_counter = Counter()     # 单 op 出现次数（bundle 里每个 op 都计）
    n_dec = 0
    n_light = n_down = n_build = n_hold = 0
    n_cand_total = 0
    for f in files:
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") != "decision":
                continue
            n_dec += 1
            n_cand_total += len(d.get("cands") or [])
            ch = next((c for c in (d.get("cands") or []) if c.get("chosen")), None)
            if ch is None:
                continue
            ops = [int(x[0]) for x in (ch.get("bundle") or [])]
            if not ops:
                n_hold += 1
                kinds["HOLD"] += 1
            else:
                kinds["+".join(sorted({OPNAME.get(o, str(o)) for o in ops}))] += 1
            for o in set(ops):
                op_counter[OPNAME.get(o, str(o))] += 1
            if 21 in ops:
                n_light += 1
            if 13 in ops:
                n_down += 1
            if 11 in ops:
                n_build += 1
    return dict(n_dec=n_dec, kinds=kinds, ops=op_counter, n_light=n_light,
                n_down=n_down, n_build=n_build, n_hold=n_hold)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    a = ap.parse_args()
    pa = Path(a.a)
    pb = Path(a.b)
    pa = pa if pa.is_absolute() else (REPO / pa)
    pb = pb if pb.is_absolute() else (REPO / pb)
    A, B = scan(pa), scan(pb)
    print(f"[dump] {a.label_a}: {A['n_dec']} 决策 | {a.label_b}: {B['n_dec']} 决策")
    if not A["n_dec"] or not B["n_dec"]:
        return 1

    def rate(d, k):
        return 100.0 * d[k] / max(1, d["n_dec"])

    print(f"\n{'指标':<16}{a.label_a:>12}{a.label_b:>12}{'差(pp)':>10}")
    print("-" * 52)
    for k, nm in (("n_hold", "HOLD"), ("n_build", "建塔(11)"), ("n_down", "拆塔(13)"),
                  ("n_light", "闪电(21)")):
        print(f"{nm:<16}{rate(A, k):>11.2f}%{rate(B, k):>11.2f}%{rate(B, k) - rate(A, k):>+10.2f}")

    print("\n中选候选的 op 组合（前 10）：")
    print(f"{'组合':<28}{a.label_a:>10}{a.label_b:>10}")
    for k in sorted(set(A["kinds"]) | set(B["kinds"]),
                    key=lambda x: -(A["kinds"][x] + B["kinds"][x]))[:10]:
        print(f"{k:<28}{A['kinds'][k]:>10}{B['kinds'][k]:>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
