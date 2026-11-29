"""诊断：稀释到底来自"对手随机 churn"还是"叶子尾巴里的自然刷怪/推进"？

A. 逐局面把 **候选级 4 个分**与 **HOLD 树根 Q** 并排列出（读 `exp_sparse_ucb_value.json`）。
B. **horizon 扫描**（现役臂，固定 N）：h ∈ {4, 8, 16} ⇒ 看"闪电 vs 建塔/降级/HOLD"的
   动作价值差怎么随**叶子尾巴长度**变化。
   若 h 越小闪电越突出 ⇒ 稀释主要来自尾巴里的自然刷怪/推进（不是"对手随机 churn"）
   ⇒ 换掉 churn（本方案）修的不是主要项。
C. 同 h 下把稀疏臂也跑一遍（rounds 自动裁到 ≤h）⇒ 两臂在**同一尾巴长度**下比判据。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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

import _sparse_ucb_util as U  # noqa: E402

NAMES = ("lightning", "build", "downgrade", "hold")
CLS = {"lightning": 17, "build": 0, "downgrade": 16, "hold": 23}


def part_a(path: Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in d["rows"] if r["arm"] == "sparse" and "trees" in r]
    if not rows:
        return
    N = max(r["N"] for r in rows)
    print(f"===== A. 候选级分 vs HOLD 树根 Q（稀疏臂，N={N}）=====")
    print(f"{'局面':<22} {'闪':>7} {'建':>7} {'降':>7} {'持':>7} | "
          f"{'Q闪':>7} {'Q建':>7} {'Q降':>7} {'Q持':>7} | {'n闪':>4} {'n建':>4} {'n降':>4} {'n持':>4}")
    n_agree = n_tot = 0
    for r in rows:
        if r["N"] != N:
            continue
        ch = {x["cls"]: x for x in r["trees"]["hold"]["children"]}
        q = {k: (ch.get(c) or {}).get("q") for k, c in CLS.items()}
        nn = {k: (ch.get(c) or {}).get("n") for k, c in CLS.items()}
        sc = r["scores"]
        print(f"{r['pos']:<22} " + "".join(f"{sc[k]:>+7.4f} " for k in NAMES) + "| " +
              "".join((f"{q[k]:>+7.4f} " if q[k] is not None else "   n/a  ") for k in NAMES) + "| " +
              "".join((f"{nn[k]:>4}" if nn[k] is not None else "   -") for k in NAMES))
        if q["lightning"] is not None and q["build"] is not None:
            n_tot += 1
            if (q["lightning"] > q["build"]) == (sc["lightning"] > sc["build"]):
                n_agree += 1
    print(f"\n[A] 树内(Q闪>Q建) 与 候选级(s闪>s建) 方向一致：{n_agree}/{n_tot}\n")


def _verdict(s: dict) -> dict:
    others = [v for k, v in s.items() if k != "lightning" and v is not None]
    out = {"scores": s}
    out["delta"] = (s["lightning"] - max(others)) if (others and s["lightning"] is not None) else None
    out["top1"] = (s["lightning"] >= max(others)) if (others and s["lightning"] is not None) else None
    out["d_build"] = (s["lightning"] - s["build"]
                      if (s["lightning"] is not None and s["build"] is not None) else None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="training_history/logs/exp_sparse_ucb_value.json")
    ap.add_argument("--tag", default="BASELINE_REP")
    ap.add_argument("--want-pos", type=int, default=20)
    ap.add_argument("--n", type=int, default=32, help="这一节固定用的迭代数")
    ap.add_argument("--horizons", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--arms", nargs="+", default=["incumbent", "sparse"])
    ap.add_argument("--sparse-rounds", default="1,4,8")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="training_history/logs/diag_sparse_ucb_horizon.json")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, a.threads))
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = str(a.sparse_rounds)
    os.environ["AZAI_SPARSE_UCB_TOPK"] = "0"

    jp = Path(a.json)
    jp = jp if jp.is_absolute() else REPO / jp
    if jp.exists():
        part_a(jp)

    pos = U.scan_lightning_positions(a.tag, max_rounds=260, stride=5, max_logs=60,
                                     want=a.want_pos)
    rng = np.random.default_rng(20261107)
    cases = []
    for p in pos:
        named = U.candidate_bundles(p["state"], p["player"], rng)
        if all(k in named for k in NAMES):
            cases.append({**p, "named": named})
    print(f"[scan] {len(cases)} 个局面（闪电可放）")

    rows = []
    print(f"\n===== B/C. horizon 扫描（N={a.n}）=====")
    for h in a.horizons:
        arms = {}
        for arm in a.arms:
            arms[arm] = U.build_searcher(horizon=int(h), rollouts_per_candidate=int(a.n))
        for c in cases:
            label = f"{c['log']}_r{c['round']}_p{c['player']}"
            for arm in a.arms:
                os.environ["AZAI_FLAT_SPARSE_UCB"] = "0" if arm == "incumbent" else "1"
                out = U.score_candidates(arms[arm], c["state"], c["player"], c["named"])
                v = _verdict({k: out["by_name"][k] for k in NAMES})
                v.update(pos=label, h=int(h), arm=arm)
                rows.append(v)
                print(f"  h={h:<3} {arm:<9} {label:<22} 闪{v['scores']['lightning']:+.4f} "
                      f"建{v['scores']['build']:+.4f} 降{v['scores']['downgrade']:+.4f} "
                      f"持{v['scores']['hold']:+.4f} Δ={v['delta']:+.4f}", flush=True)
        os.environ["AZAI_FLAT_SPARSE_UB"] = "0"

    print(f"\n===== 汇总：判据 vs 尾巴长度 h（N={a.n}）=====")
    print(f"{'臂':<10} {'h':>3} {'Δ均值':>9} {'Δ中位':>9} {'闪电top1':>9} {'闪电>建塔':>9} {'s闪均值':>9}")
    summ = []
    for arm in a.arms:
        for h in a.horizons:
            sel = [r for r in rows if r["arm"] == arm and r["h"] == h]
            if not sel:
                continue
            d_ = [r["delta"] for r in sel if r["delta"] is not None]
            row = dict(arm=arm, h=int(h), n=len(sel),
                       delta_mean=float(np.mean(d_)), delta_med=float(np.median(d_)),
                       top1=float(np.mean([bool(r["top1"]) for r in sel if r["top1"] is not None])),
                       gt_build=float(np.mean([r["d_build"] > 0 for r in sel
                                               if r["d_build"] is not None])),
                       s_light=float(np.mean([r["scores"]["lightning"] for r in sel])))
            summ.append(row)
            print(f"{arm:<10} {h:>3} {row['delta_mean']:>+9.4f} {row['delta_med']:>+9.4f} "
                  f"{row['top1']:>9.2f} {row['gt_build']:>9.2f} {row['s_light']:>+9.4f}")

    out = Path(a.out)
    out = out if out.is_absolute() else REPO / out
    out.write_text(json.dumps({"rows": rows, "summary": summ}, ensure_ascii=False, indent=1,
                              default=float), encoding="utf-8")
    print(f"\n[out] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
