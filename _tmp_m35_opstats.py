"""M35 分析：从**裁判日志**直接读"每回合 op 数"与动作构成（P3b / P3 / K2 / BASE 通用）。

用法：
    python _tmp_m35_opstats.py <log_dir> [<log_dir> ...]

读 `[round N] pX(label) 原文='...' -> [Operation(op_type=..., arg0=..., arg1=...)]`，
按 `label` 归属某臂，输出：
* 每回合 op 数（p50 / p90 / mean / max）
* 动作构成（BUILD / UPGRADE / DOWNGRADE / LIGHTNING / 其它 的占比）
* **建-拆 churn**：同一回合内同时出现 BUILD 与 DOWNGRADE 的比例；以及"塔活不过 N 回合"的粗测
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROUND_OP = re.compile(
    r"\[round (\d+)\] p(\d)\(([^)]+)\) 原文=.*?-> \[(.*?)\]\s*$")
OPTYPE = re.compile(r"op_type=<OperationType\.(\w+): (\d+)>")


def parse_log(path: Path) -> dict:
    out = defaultdict(lambda: {"ops_per_round": [], "kinds": Counter(), "rounds": set(),
                               "mix": []})
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = ROUND_OP.search(line)
        if not m:
            continue
        rnd = int(m.group(1))
        label = m.group(3).strip()
        kinds = [k for k, _v in OPTYPE.findall(m.group(4))]
        d = out[label]
        d["ops_per_round"].append(len(kinds))
        d["rounds"].add(rnd)
        for k in kinds:
            d["kinds"][k] += 1
        d["mix"].append((rnd, kinds))
    return out


def report(paths: list[Path]) -> int:
    agg = defaultdict(lambda: {"ops_per_round": [], "kinds": Counter(), "mix": []})
    for p in paths:
        for label, d in parse_log(p).items():
            a = agg[label]
            a["ops_per_round"].extend(d["ops_per_round"])
            a["kinds"].update(d["kinds"])
            a["mix"].extend(d["mix"])
    for label, a in sorted(agg.items()):
        o = np.asarray(a["ops_per_round"], dtype=float)
        tot = max(sum(a["kinds"].values()), 1)
        build = a["kinds"].get("BUILD_TOWER", 0)
        upg = a["kinds"].get("UPGRADE_TOWER", 0)
        down = a["kinds"].get("DOWNGRADE_TOWER", 0)
        light = a["kinds"].get("USE_LIGHTNING_STORM", 0)
        churn = sum(1 for _r, ks in a["mix"] if ("BUILD_TOWER" in ks and "DOWNGRADE_TOWER" in ks))
        print(f"\n=== {label} ===")
        print(f"  回合数 {len(a['mix'])}；每回合 op 数 p50={np.percentile(o,50):.0f} "
              f"p90={np.percentile(o,90):.0f} mean={o.mean():.2f} max={o.max():.0f}")
        print(f"  构成：BUILD {100*build/tot:.1f}% / UPGRADE {100*upg/tot:.1f}% / "
              f"DOWNGRADE {100*down/tot:.1f}% / LIGHTNING {100*light/tot:.1f}%  (共 {tot} op)")
        print(f"  **同回合既有 BUILD 又有 DOWNGRADE 的回合占比 = {100*churn/max(len(a['mix']),1):.1f}%**")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    paths: list[Path] = []
    for d in argv[1:]:
        paths.extend(sorted(Path(d).glob("*.log")))
    if not paths:
        print("没找到日志")
        return 2
    print(f"读入 {len(paths)} 个日志")
    return report(paths)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
