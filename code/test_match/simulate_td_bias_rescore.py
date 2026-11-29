"""离线预演"TD 平均补偿"对 argmax 的影响（2026-11-08）。

对每个候选：`Q' = Q − TD(type)`，用 6 臂合并的 **TD16** 偏置表：

| 类型 | TD16（= Q − V，正=高估 ⇒ 补偿要减） |
|---|---|
| 建塔 | **+0.0173** |
| 拆塔/降级 | **−0.0088** |
| HOLD | +0.0003 |
| 闪电（bundle 含 op21） | +0.0090 |
| 升级 | +0.0083 |
| 其它 | 0 |

比较补偿前后的 argmax 分布（整体 / needy / 能放），并且**只在 n>0 的候选里取 argmax**
（未访问候选的 Q 记 0，会把分布带偏；同时也给"全部候选"口径作对照）。

用法：
    python code/test_match/simulate_td_bias_rescore.py \
        --dump match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform/dump_a
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LIGHT, DOWN, BUILD, UPGRADE = 21, 13, 11, 12
TD16 = {"建塔": 0.0173, "拆塔/降级": -0.0088, "HOLD": 0.0003, "闪电": 0.0090,
        "升级": 0.0083, "拆塔+建塔": 0.0120, "其它": 0.0}


def kind(ops) -> str:
    s = set(ops)
    if LIGHT in s:
        return "闪电"
    if DOWN in s and BUILD in s:
        return "拆塔+建塔"
    if DOWN in s:
        return "拆塔/降级"
    if BUILD in s:
        return "建塔"
    if UPGRADE in s:
        return "升级"
    if not ops:
        return "HOLD"
    return "其它"


def load(dump: Path):
    files = sorted(dump.glob("*.jsonl")) if dump.is_dir() else [dump]
    out = []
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
            rs = d.get("root_state") or {}
            p = int(d.get("player", -1))
            if p not in (0, 1):
                continue
            ch = next((c for c in (d.get("cands") or []) if c.get("tree")), None)
            if not ch:
                continue
            kids = [e for e in (ch["tree"].get("edges") or []) if int(e.get("parent", -1)) == 0]
            if not kids:
                continue
            cands = []
            for e in kids:
                ops = [int(x[0]) for x in (e.get("op") or [])]
                n = int(e.get("n") or 0)
                w = float(e.get("w") or 0.0)
                cands.append(dict(kind=kind(ops), q=(w / n if n else 0.0), n=n, ops=ops))
            out.append(dict(
                cd=int((rs.get("cd_light") or [0, 0])[p]),
                coins=int((rs.get("coins") or [0, 0])[p]),
                cands=cands,
            ))
    return out


def argmax(cands, adj=None):
    best, bk = -1e9, None
    for c in cands:
        if c["n"] <= 0:
            continue
        q = c["q"] - (TD16.get(c["kind"], 0.0) if adj else 0.0)
        if q > best:
            best, bk = q, c["kind"]
    return bk


def show(decs, label, adj):
    tot = Counter()
    needy = Counter()
    can = Counter()
    for d in decs:
        k = argmax(d["cands"], adj)
        if k is None:
            continue
        tot[k] += 1
        if d["cd"] == 0 and d["coins"] < 90:
            needy[k] += 1
        if d["cd"] == 0 and d["coins"] >= 90:
            can[k] += 1
    def pct(c):
        n = sum(c.values()) or 1
        return {k: 100.0 * v / n for k, v in c.items()}, n
    t, nt = pct(tot)
    nd, nn = pct(needy)
    ca, nc = pct(can)
    print(f"\n[{label}{'（补偿后）' if adj else '（补偿前）'}] 整体 n={nt} / needy n={nn} / 能放 n={nc}")
    for nm, dd in (("整体", t), ("needy", nd), ("能放", ca)):
        parts = "  ".join(f"{k} {dd.get(k, 0):.1f}%" for k in
                          ("HOLD", "建塔", "拆塔/降级", "拆塔+建塔", "升级", "闪电", "其它")
                          if dd.get(k, 0) > 0)
        print(f"  {nm:<6}{parts}")
    return tot, needy, can


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    a = ap.parse_args()
    dp = Path(a.dump)
    dp = dp if dp.is_absolute() else (REPO / dp)
    decs = load(dp)
    print(f"[dump] {len(decs)} 个决策")
    b_tot, b_need, b_can = show(decs, "A", False)
    a_tot, a_need, a_can = show(decs, "A", True)

    def diff(pre, post, nm):
        n = sum(pre.values()) or 1
        print(f"\n===== {nm} 的变化（补偿后 − 补偿前，pp）=====")
        for k in ("HOLD", "建塔", "拆塔/降级", "拆塔+建塔", "升级", "闪电"):
            d = 100.0 * (post.get(k, 0) - pre.get(k, 0)) / n
            if abs(d) > 0.01:
                print(f"  {k:<10}{d:+.2f}pp")

    diff(b_tot, a_tot, "整体")
    diff(b_need, a_need, "needy")
    diff(b_can, a_can, "能放")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
