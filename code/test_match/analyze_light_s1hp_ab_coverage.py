# -*- coding: utf-8 -*-
"""读 **light_s1hp A/B 的 A 臂 stderr**，量「闪电落点覆盖率」——部署预算下的实测读数。

背景：`docs/light_s1hp_ab_20261117.md` 里 A 臂（`AZAI_CAND_LIGHT_S1HP=32`）32 局
20W-12L=62.5%、配对 Δhp +4.94/局；本文档
（`docs/light_s1hp_coverage_diagnosis_20261117.md`）要回答"优势是不是因为落点没生效"。
`code/test_match/probe_light_s1hp_wiring.py --coverage` 给的是**探针预算**下的覆盖率；
本脚本给的是**真对局 A/B（部署预算：rollouts=64 horizon=16 random/opponent）**下的同一个读数。

读什么：A 臂每个决策一行
  · 旧格式（A/B 跑的时候用的）：`[cand] 闪电s1hp落点=32(topk=24) argmax=(x, y) posnet=(x, y)
    改动=0 打分=24格 耗时=..ms 选中同s1hp=-1`
  · 新格式（2026-11-17 之后，`AZAI_CAND_VERBOSE=1`）：
    `[cand] s1hp_cov gate=1 chosen=1 argmax=(x, y) pos=(x, y) rule=(x, y) hit_pos=0 hit_rule=1
     n_light_cand=2 n_cell=1 cells=[(x, y)]`
两种都认（先找 `s1hp_cov`，没有再退回旧行）。

判据（写进文档）：
  · `gate` = 这一决策**闪电能不能放**（`pmask[17]` 非空 ⟺ `cd_light==0 ∧ coins≥90`）。
    `argmax=None` ⇒ 本决策 s1hp **一行都没算** ⇒ 这条干预在那一步没有机会生效；
  · `chosen` = 选中束的闪电落点是否 == s1hp argmax（-1 = 没选闪电，作分母用）。

用法：
    & $py -u code/test_match/analyze_light_s1hp_ab_coverage.py
    & $py -u code/test_match/analyze_light_s1hp_ab_coverage.py --root match_results/<AB 结果目录>
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import Counter, defaultdict

_ROOT_DEFAULT = "match_results"   # A/B 驱动把 AI 进程的 stderr 落在 match_results/ 根目录

_RE_CELL = r"\((?:None|\(?\d+,\s*\d+\)?)\)"
_RE_OLD = re.compile(r"闪电s1hp落点=(\d+).*?argmax=(None|\(\d+,\s*\d+\)).*?"
                     r"选中同s1hp=(-?\d+)")
_RE_NEW = re.compile(r"s1hp_cov gate=(\d+) chosen=(-?\d+).*?"
                     r"n_light_cand=(\d+) n_cell=(\d+)")


def _seat_of(path: str) -> int:
    return 1 if path.endswith("p1.stderr.log") else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=_ROOT_DEFAULT)
    ap.add_argument("--glob", default="ai*_lights1hp_*.stderr.log")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.root, args.glob)))
    if not files:
        raise SystemExit(f"{args.root} 下没有 {args.glob}")

    n_dec = n_gate = n_lit = n_hit = 0
    by_seat = defaultdict(lambda: Counter())
    by_seed = defaultdict(lambda: Counter())
    n_cell_dist = Counter()
    a_arm_files = []
    for f in files:
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        # 只认 A 臂：构造行里必须有 light_s1hp=<H>
        if not any("light_s1hp=" in ln for ln in lines if ln.startswith("[unified]")):
            continue
        a_arm_files.append(f)
        seat = _seat_of(f)
        seed = int(re.search(r"seed(\d+)", f).group(1))
        for ln in lines:
            m_new = _RE_NEW.search(ln)
            m_old = None if m_new else _RE_OLD.search(ln)
            if not (m_new or m_old):
                continue
            n_dec += 1
            by_seat[seat]["decisions"] += 1
            by_seed[seed]["decisions"] += 1
            if m_new:
                gate, chosen = int(m_new.group(1)), int(m_new.group(2))
                n_cell = int(m_new.group(4))
                n_cell_dist[n_cell] += 1
            else:
                gate = 0 if m_old.group(2) == "None" else 1
                chosen = int(m_old.group(3))
                n_cell = -1
            n_gate += gate
            by_seat[seat]["gate"] += gate
            by_seed[seed]["gate"] += gate
            if chosen >= 0:
                n_lit += 1
                by_seat[seat]["lit"] += 1
                by_seed[seed]["lit"] += 1
                if chosen == 1:
                    n_hit += 1
                    by_seat[seat]["hit"] += 1
                    by_seed[seed]["hit"] += 1

    print(f"[ab-cov] root={args.root}")
    print(f"[ab-cov] A 臂（stderr 里有 light_s1hp=）文件 {len(a_arm_files)}/{len(files)} 个")
    print(f"[ab-cov] 决策行 {n_dec}；其中闪电门控开着（算了 s1hp）={n_gate} "
          f"({100.0*n_gate/max(n_dec,1):.2f}%)")
    print(f"[ab-cov] 选了闪电的决策 = {n_lit}（{100.0*n_lit/max(n_dec,1):.2f}% 的决策）")
    print(f"[ab-cov] **覆盖率** P(选中落点 == s1hp argmax | 选了闪电) = "
          f"{n_hit}/{n_lit} = {100.0*n_hit/max(n_lit,1):.1f}%")
    print(f"[ab-cov] 落点被改掉 = {n_lit-n_hit}/{n_lit} = "
          f"{100.0*(n_lit-n_hit)/max(n_lit,1):.1f}%")
    print()
    print("  座位 | 决策 | 门控开 | 选闪电 | 覆盖率")
    for seat in sorted(by_seat):
        c = by_seat[seat]
        print(f"  p{seat}   | {c['decisions']:5d} | {c['gate']:5d} | {c['lit']:5d} | "
              f"{c['hit']}/{c['lit']} = {100.0*c['hit']/max(c['lit'],1):.1f}%")
    print()
    print("  seed | 决策 | 门控开 | 选闪电 | 覆盖率")
    for seed in sorted(by_seed):
        c = by_seed[seed]
        if c["lit"] == 0:
            continue
        print(f"  {seed:4d} | {c['decisions']:5d} | {c['gate']:5d} | {c['lit']:5d} | "
              f"{c['hit']}/{c['lit']}")
    if n_cell_dist:
        print()
        print(f"  候选落点种数 n_cell 分布（只有新格式才有）= {dict(sorted(n_cell_dist.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
