"""Summarize compact adaptive-flat Q ranking diagnostics from AI stderr logs."""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

PREFIX = "[adaptive_rank] "


def quantile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    at = (len(ordered) - 1) * p
    lo = int(at)
    hi = min(lo + 1, len(ordered) - 1)
    if hi == lo:
        return ordered[lo]
    return ordered[lo] * (hi - at) + ordered[hi] * (at - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="Glob of A-arm AI stderr files")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    files = sorted(Path(x) for x in glob.glob(args.glob))
    if not files:
        raise FileNotFoundError(args.glob)
    records = []
    for path in files:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(PREFIX):
                record = json.loads(line[len(PREFIX):])
                record["file"] = str(path)
                records.append(record)
    if not records:
        raise ValueError("No [adaptive_rank] records in matching stderr files")
    grouped = defaultdict(list)
    for record in records:
        grouped[int(record["cls"])].append(record)
    summary = {"files": len(files), "decisions": len(records), "by_class": {}}
    for cls, rows in sorted(grouped.items()):
        budgets = [int(x["random"]) for x in rows]
        med_budget = statistics.median(budgets)
        item = {"n": len(rows), "candidates_median": statistics.median(int(x["candidates"]) for x in rows),
                "random_budget_median": med_budget,
                "wall_s_median": statistics.median(float(x["wall_s"]) for x in rows),
                "q_gap_median": statistics.median(float(x["q_gap"]) for x in rows)}
        for label, key in (("top1", "last_top1_change"),
                           ("top3", "last_top3_change"),
                           ("full", "last_full_change")):
            last = [int(x[key]) for x in rows]
            fraction = [int(x[key]) / int(x["random"]) for x in rows]
            item[label] = {"last_median": statistics.median(last),
                           "last_p90": quantile(last, .9),
                           "fraction_median": statistics.median(fraction),
                           "fraction_p90": quantile(fraction, .9),
                           "after_75pct": sum(v > .75 for v in fraction),
                           "after_90pct": sum(v > .9 for v in fraction),
                           "at_final_batch": sum(int(x[key]) == int(x["random"]) for x in rows)}
        summary["by_class"][str(cls)] = item
        print(f"class={cls} n={len(rows)} m~{item['candidates_median']} B~{med_budget} "
              f"top1 last median={item['top1']['last_median']} "
              f"p90={item['top1']['last_p90']:.0f} "
              f">90%={item['top1']['after_90pct']}/{len(rows)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"files={len(files)} decisions={len(records)} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
