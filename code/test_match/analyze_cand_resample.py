#!/usr/bin/env python
"""`AZAI_CAND_RESAMPLE=1`（decode shuffle + 不完整类组作废重采样）的 A/B 汇总（2026-11-14）。

把 `_cand_resample_ab.sh` 跑出来的两臂汇成一张表。读的东西（口径**逐列**复用
`analyze_leaf_lightning_k_lambda.py` 的 `scan_logs` / `scan_dump`，所以与 lightning_k /
s1_light_reward 那两批可以直接对比）：

  * `value_ab_behavior.json`（`ab_search_modes.py` 出）⇒ A 胜率 / Δhp(A−B) / 行为计数
    （kills、建塔、拆塔、升级、HOLD%、塔数）—— churn 判据看这几列；
  * 每局 `seed<N>_p<side>.log`（`--trace-ops`）⇒ **闪电/局**、命中数；
  * 每臂 dump（`dump_a/`、`dump_b/`）⇒ **能放决策数 / 释放率**（"能放时释放率"，口径同
    `analyze_leaf_lightning_k_lambda`：含 op21 的候选 = 能放，选中 = 放了）；
  * 每臂 dump 的 **header** ⇒ `cfg.cand_resample`（sanity：A 臂必须 = 1、B 臂 = 0）。

判据（**预注册，写死在这里**，避免事后挑指标）：
  主判据 = A 胜率 > 50% 或 Δhp(A−B) > 0；
  机制判据 = 释放率 ↑ 且 闪电/局 ↑；
  否决项（churn）= 建塔 < 0.75×B、拆塔 > 1.5×B、闪电/局 < 0.7×B。

用法：
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_cand_resample.py \
        --root match_results/cand_resample_vs_incumbent_ab_20261114 \
        --md-out docs/cand_resample_ab_20261114.md
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import analyze_leaf_lightning_k_lambda as base          # noqa: E402  （复用 scan_logs / scan_dump）


def dump_header_resample(arm_dir: Path) -> dict:
    """读该臂所有 dump 文件的 header：返回 {cand_resample: 文件数}（sanity：A=1、B=0）。"""
    seen: dict[int, int] = {}
    for f in sorted(glob.glob(str(arm_dir / "*.jsonl")))[:400]:
        try:
            with open(f, encoding="utf-8") as fh:
                h = json.loads(fh.readline())
        except Exception:                                     # noqa: BLE001
            continue
        if h.get("kind") != "header":
            continue
        v = ((h.get("cfg") or {}).get("cand_resample"))
        if v is None:
            continue
        seen[int(v)] = seen.get(int(v), 0) + 1
    return seen


def _m(x) -> float:
    return float(x) if isinstance(x, (int, float)) else float("nan")


def _ok(v: float) -> str:
    return "—" if (isinstance(v, float) and v != v) else ("✅" if v else "❌")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="match_results/cand_resample_vs_incumbent_ab_20261114")
    ap.add_argument("--label", default="res", help="A/B 组目录名（`$OUTROOT/<label>`）")
    ap.add_argument("--seeds", default="100-115")
    ap.add_argument("--md-out", default="")
    ap.add_argument("--skip-dump", action="store_true",
                    help="只读日志/behavior（dump 很大时用；释放率列会显示 nan）")
    a = ap.parse_args()
    root = Path(a.root)
    root = root if root.is_absolute() else REPO / root
    seeds = base.parse_seeds(a.seeds)
    g = root / a.label
    if not g.is_dir():
        print(f"[crs] !! {g} 不存在（A/B 还没跑？）", file=sys.stderr)
        return 2

    beh = {}
    jf = g / "value_ab_behavior.json"
    if jf.is_file():
        beh = json.loads(jf.read_text(encoding="utf-8"))
    logs = base.scan_logs(g, seeds)
    if a.skip_dump:
        nan = float("nan")
        da = db = dict(files=0, nlit_dec=0, chosen_lit=0, release=nan, top1=nan, eff=nan,
                       top1_all=nan, n_conc=0, cell_hist={})
        ha, hb = {}, {}
    else:
        da = base.scan_dump(g / "dump_a")
        db = base.scan_dump(g / "dump_b")
        ha, hb = dump_header_resample(g / "dump_a"), dump_header_resample(g / "dump_b")

    n_games = len(seeds) * 2
    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    rate = _m(beh.get("rate"))
    dhp = _m(beh.get("dhp_mean"))
    ca = logs["A"]["casts"] / max(1, n_games)
    cb = logs["B"]["casts"] / max(1, n_games)
    up = (ca / cb - 1.0) * 100 if cb else float("nan")
    rel_a, rel_b = da["release"], db["release"]

    say(f"# decode shuffle + 不完整类组作废重采样（`AZAI_CAND_RESAMPLE=1`）A/B —— "
        f"seeds {seeds[0]}-{seeds[-1]} × 2 座位 = {n_games} 局/臂")
    say("")
    say("A = 挑战臂（现役 + `AZAI_CAND_RESAMPLE=1`），B = 现役（未设）。"
        "**A 胜率 > 50% / Δhp(A−B) > 0 = 挑战臂更好。**")
    say("")
    say("## 1. 主表：胜率 / Δhp / 闪电频率 / 释放率")
    say("")
    say("| A 胜率 | Δhp(A−B) | 闪电/局 A | 闪电/局 B | 相对 B | 能放决策(A) | 释放率(A) | 释放率(B) | 闪电命中数(A) |")
    say("|---|---|---|---|---|---|---|---|---|")
    say(f"| {rate * 100:.1f}% | {dhp:+.1f} | {ca:.2f} | {cb:.2f} | {up:+.0f}% | "
        f"{da['nlit_dec']} | {rel_a * 100:.1f}% | {rel_b * 100:.1f}% | {logs['A']['hits']:.1f} |")
    say("")
    say("## 2. churn 判据（行为计数，A vs B 必须同批可比）")
    say("")
    say("| 击杀/局 A | 击杀/局 B | 建塔/100 A | 建塔/100 B | 拆塔/100 A | 拆塔/100 B | "
        "升级/100 A | 升级/100 B | HOLD% A | HOLD% B | 塔数 A | 塔数 B |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")

    def m(arm, key):
        return _m((beh.get(arm) or {}).get(key))

    say(f"| {m('A', 'kills'):.1f} | {m('B', 'kills'):.1f} | "
        f"{m('A', 'build_p100'):.2f} | {m('B', 'build_p100'):.2f} | "
        f"{m('A', 'downgrade_p100'):.2f} | {m('B', 'downgrade_p100'):.2f} | "
        f"{m('A', 'upgrade_p100'):.2f} | {m('B', 'upgrade_p100'):.2f} | "
        f"{m('A', 'hold_pct'):.1f} | {m('B', 'hold_pct'):.1f} | "
        f"{m('A', 'towers_mean'):.2f} | {m('B', 'towers_mean'):.2f} |")
    say("")
    say("## 3. sanity：dump header 里每臂实际生效的 `cand_resample`")
    say("")
    say(f"* A 臂 header `cand_resample` 分布 = {ha}（**期望只有 1**）；B 臂 = {hb}（**期望只有 0**）")
    say("")
    say("## 4. 落点集中度（dump 口径，参考；口径限制同 lightning_k 的分析脚本）")
    say("")
    say("| 能放决策 A | 释放率 A | 闪电候选 top-1 访问占比 A | 有效候选数 A | 全候选 top-1 占比 A | 每决策不同落点直方图 A |")
    say("|---|---|---|---|---|---|")
    say(f"| {da['nlit_dec']} | {rel_a * 100:.1f}% | {da['top1']:.3f} | {da['eff']:.2f} | "
        f"{da['top1_all']:.3f} | {json.dumps(da['cell_hist'], ensure_ascii=False)} |")
    say("")
    say("## 5. 判据自动裁决（口径写死，不粉饰）")
    say("")
    build_a, build_b = m("A", "build_p100"), m("B", "build_p100")
    down_a, down_b = m("A", "downgrade_p100"), m("B", "downgrade_p100")
    churn_build = (build_b > 0 and build_a < build_b * 0.75)
    churn_down = (down_b > 0 and down_a > down_b * 1.5)
    churn_drop = (cb > 0 and ca < cb * 0.7)
    flags = [_ok(rate > 0.5 if rate == rate else float("nan")),
             _ok(dhp > 0 if dhp == dhp else float("nan")),
             _ok(ca > cb if cb else float("nan")),
             _ok(rel_a > rel_b if (rel_a == rel_a and rel_b == rel_b) else float("nan"))]
    bad = [x for x, b in zip(("建塔暴跌", "拆塔暴涨", "闪电崩"),
                             (churn_build, churn_down, churn_drop)) if b]
    if any(f == "❌" for f in flags[:2]) or bad:
        concl = "不支持" + (f"（churn: {'/'.join(bad)}）" if bad else "")
    elif all(f == "✅" for f in flags):
        concl = "**支持**（四条全过）"
    else:
        concl = "部分（见左列）"
    say("| 胜率>50% | Δhp>0 | 闪电/局↑ | 释放率↑ | 建塔暴跌? | 拆塔暴涨? | 闪电崩? | 结论 |")
    say("|---|---|---|---|---|---|---|---|")
    say(f"| {flags[0]} | {flags[1]} | {flags[2]} | {flags[3]} | "
        f"{'⚠️ 是' if churn_build else '否'} | {'⚠️ 是' if churn_down else '否'} | "
        f"{'⚠️ 是' if churn_drop else '否'} | {concl} |")
    say("")
    say("⚠️ 32 局/臂的 2SE ≈ ±18pp ⇒ 胜率单看点估计会骗人，必须带 Wilson / 配对 t95。")
    say("⚠️ 这一臂会**改候选池的内容**（不只是排序）⇒ 池大小/束长分布可能一起变，"
        "解释胜率时要把它当混杂因素（见实现文档 §4 的冒烟读数）。")
    say("")

    if a.md_out:
        p = Path(a.md_out)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n[crs] → {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
