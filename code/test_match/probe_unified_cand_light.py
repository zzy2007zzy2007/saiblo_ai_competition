"""产出"阶段1 候选清单"形态的 dump（`CANDS=all` + `TREES=0` + `CD0=1`），供
`analyze_sparse_ucb_cand_light.py` 分析（2026-11-07）。

做法：用**L0 A 臂的配置**（`AZAI_CAND_MODE=unified` + `AZAI_FLAT_SPARSE_UCB=1` + 部署 BASE），
在**真实对局重放**出来的若干"能放闪电"局面（`cd==0 ∧ coins≥90`）上各跑**一个决策**，
把该决策的**全部候选**（bundle + 分数 + 是否被选中）落盘。

⚠️ 为什么不跑整局：一局 ~400 回合里 `can_light=true` 的决策只占 ~2%（≈8 个/座位），
跑 1-2 小时只能拿到十几个样本；这里用"真实中局 + 每个都给 48 个候选"的横截面，
同样走 `UnifiedCandFlatSearch.search()` 这条**部署同款**代码路径，样本效率高得多。

用法：
    python code/test_match/probe_unified_cand_light.py --want 24
    python code/test_match/analyze_sparse_ucb_cand_light.py --dump training_history/logs/_cand_light
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import _sparse_ucb_util as U  # noqa: E402
from my_ai.az_intent.unified_cand import make_unified_searcher_class  # noqa: E402

OUT = REPO / "training_history/logs/_cand_light"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=24, help="扫多少个'能放闪电'的局面")
    ap.add_argument("--tag", default="BASELINE_REP")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cand-mode", default="unified", choices=("unified", "unified_single"))
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        for f in out.glob("*.jsonl"):
            f.unlink()
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_SPARSE_UCB_DUMP"] = "1"
    os.environ["AZAI_SPARSE_UCB_DUMP_PATH"] = str(out)
    os.environ["AZAI_SPARSE_UCB_DUMP_CANDS"] = "all"      # 全部候选
    os.environ["AZAI_SPARSE_UCB_DUMP_TREES"] = "0"        # 只要清单，不要树
    os.environ["AZAI_SPARSE_UCB_DUMP_CD0"] = "1"          # 只记能放闪电的回合

    pos = U.scan_lightning_positions(a.tag, max_rounds=260, stride=5, max_logs=60, want=a.want)
    print(f"[scan] {len(pos)} 个'能放闪电'局面（{a.tag}）")
    Cls = make_unified_searcher_class()
    s = U.build_searcher(cls=Cls, cand_mode=a.cand_mode)
    t0 = time.perf_counter()
    for i, p in enumerate(pos):
        r = s.search(p["state"].clone(), p["player"], temperature=0.0)
        print(f"  [{i+1}/{len(pos)}] {p['log']} r{p['round']} p{p['player']} 币{p['coins']} "
              f"候选 {len(r.bundles)} 选中 {r.chosen_bundle} "
              f"({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"[done] dump 行数={getattr(s, '_dump_written', 0)} → {out}")
    files = sorted(out.glob("*.jsonl"))
    if files:
        print(f"[done] {files[0].name}: {files[0].stat().st_size/1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
