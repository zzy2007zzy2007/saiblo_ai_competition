"""核实"闪电样本 13 vs 行为表 4.12/局"的口径差（2026-11-08）。

三件事：
1. progress 日志里 A 臂实际放了几次 op_type 21（16 局合计、每局）；
2. dump 里"被选中候选的 bundle **含** op21"的决策数（TD 分析用的就是这一口径）；
3. dump 里"选中候选**只有** op21（单独闪电）"的决策数；以及 dump 的抽样率是不是 `_DUMP_EVERY=4`。

用法：
    python code/test_match/audit_lightning_sample.py \
        --dump match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform/dump_a \
        --progress-dir training_history/progress/g1_uniform_20261110_191344
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RE_PROG = re.compile(r"round=(\d+) HP0=(\d+) HP1=(\d+) G0=(\d+) G1=(\d+) P0=\[(.*?)\]\s+P1=\[(.*?)\]")
RE_OP = re.compile(r"([A-Z_]+)\(")
LIGHT = 21


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--progress-dir", required=True)
    a = ap.parse_args()
    dp = Path(a.dump)
    dp = dp if dp.is_absolute() else (REPO / dp)
    pd = Path(a.progress_dir)
    pd = pd if pd.is_absolute() else (REPO / pd)

    # 1) progress：A 臂（文件名 _p{n} ⇒ A 坐 n）实际放闪电次数
    tot = 0
    per_game = []
    for f in sorted(pd.glob("az_progress_seed*.txt")):
        m = re.search(r"_p(\d)\.txt$", f.name)
        if not m:
            continue
        seat = int(m.group(1))
        n = 0
        for ln in f.open(encoding="utf-8", errors="replace"):
            mm = RE_PROG.search(ln)
            if not mm:
                continue
            ops = RE_OP.findall(mm.group(6) if seat == 0 else mm.group(7))
            n += ops.count("LIGHTNING")
        per_game.append(n)
        tot += n
    print(f"[progress] A 臂 16 局实际放闪电 **{tot} 次**（每局 {', '.join(map(str, per_game))}）"
          f" ⇒ 局均 {tot / max(1, len(per_game)):.2f}")

    # 2)+3) dump：含 op21 / 只有 op21 的决策数；dump 抽样率
    files = sorted(dp.glob("*.jsonl")) if dp.is_dir() else [dp]
    n_dec = n_has = n_only = 0
    dump_every = None
    for f in files:
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            d = json.loads(ln)
            if d.get("kind") == "header":
                dump_every = (d.get("cfg") or {}).get("dump_every")
                continue
            if d.get("kind") != "decision":
                continue
            n_dec += 1
            ch = next((c for c in (d.get("cands") or []) if c.get("chosen")), None)
            if not ch:
                continue
            ops = [int(x[0]) for x in (ch.get("bundle") or [])]
            if LIGHT in ops:
                n_has += 1
                if len(ops) == 1:
                    n_only += 1
    print(f"[dump] {len(files)} 个文件 / {n_dec} 个决策（dump_every={dump_every}）")
    print(f"[dump] 选中候选 **含 op21** 的决策：**{n_has}**（其中**只有** op21 的单独闪电：**{n_only}**、"
          f"埋在 bundle 里：{n_has - n_only}）")
    print(f"[对账] progress 实放 {tot} 次 ÷ dump_every {dump_every} ≈ {tot / max(1, dump_every or 1):.1f}，"
          f"dump 里含 op21 的 {n_has} 个 ⇒ {'口径一致（抽样导致）' if abs(n_has - tot / max(1, dump_every or 1)) <= 5 else '仍有差异，需再查'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
