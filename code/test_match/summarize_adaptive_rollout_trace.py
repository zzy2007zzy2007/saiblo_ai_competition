"""Summarize adaptive-flat per-decision initial/final Q rank trace JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


CLASS_NAMES = {0: "BUILD_BASIC", 16: "DOWNGRADE", 17: "LIGHTNING"}


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    paths = sorted(args.trace_dir.glob("seed*_p*.jsonl"))
    rows = []
    malformed = []
    for path in paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                row = json.loads(line)
                m = int(row["candidate_count"])
                if len(row["initial_scores"]) != m or len(row["final_q"]) != m:
                    raise ValueError("candidate score vector length mismatch")
                if len(row["rollouts"]) != int(row["random_budget"]):
                    raise ValueError("rollout count does not match random budget")
                if not 1 <= int(row["final_top1_initial_rank"]) <= m:
                    raise ValueError("initial rank out of range")
                rows.append(row)
            except Exception as exc:  # noqa: BLE001
                malformed.append({"file": str(path), "line": line_no,
                                  "error": f"{type(exc).__name__}: {exc}"})

    by_class = {}
    for cls in sorted({int(row["cls"]) for row in rows}):
        subset = [r for r in rows if int(r["cls"]) == cls]
        ranks = [float(r["final_top1_initial_rank"]) for r in subset]
        initial_top1_final_ranks = [float(r["initial_top1_final_rank"]) for r in subset
                                     if r.get("initial_top1_final_rank") is not None]
        by_class[str(cls)] = {
            "name": CLASS_NAMES.get(cls, f"CLASS_{cls}"),
            "decisions": len(subset),
            "candidates_median": percentile([float(r["candidate_count"]) for r in subset], .5),
            "rollout_budget_median": percentile([float(r["random_budget"]) for r in subset], .5),
            "final_top1_initial_rank": {
                "median": percentile(ranks, .5),
                "p75": percentile(ranks, .75),
                "p90": percentile(ranks, .9),
                "mean": float(np.mean(ranks)) if ranks else None,
                "rank1_rate": float(np.mean(np.asarray(ranks) == 1)) if ranks else None,
                "rank3_rate": float(np.mean(np.asarray(ranks) <= 3)) if ranks else None,
                "rank5_rate": float(np.mean(np.asarray(ranks) <= 5)) if ranks else None,
                "rank10_rate": float(np.mean(np.asarray(ranks) <= 10)) if ranks else None,
            },
            "initial_top1_final_rank": {
                "median": percentile(initial_top1_final_ranks, .5),
                "p75": percentile(initial_top1_final_ranks, .75),
                "p90": percentile(initial_top1_final_ranks, .9),
                "final_top1_retention_rate": float(np.mean(np.asarray(initial_top1_final_ranks) == 1))
                if initial_top1_final_ranks else None,
            },
            "rollouts_recorded": sum(len(r["rollouts"]) for r in subset),
        }

    report = {
        "trace_files": len(paths),
        "decisions": len(rows),
        "rollouts_recorded": sum(len(r["rollouts"]) for r in rows),
        "malformed_records": malformed,
        "by_class": by_class,
    }
    encoded = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if rows and not malformed else 1


if __name__ == "__main__":
    raise SystemExit(main())
