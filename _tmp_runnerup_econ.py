"""M38 离线分析：**逆推亚军的 op 序列 / 升级类型 / 塔构成**（纯读日志）。

数据：`match_results/ladder_logs/M38_*/<tok>.log`
* `[round N] towers=[(tower_id, player, x, y, int(tower_type), hp), ...]`
  （格式见 `match_via_sdk.py:836`；`TowerType`: BASIC=0 HEAVY=1 QUICK=2 MORTAR=3 **PRODUCER=4**
   HEAVY_PLUS=11 ICE=12 BEWITCH=13 QUICK_PLUS=21 DOUBLE=22 SNIPER=23 MORTAR_PLUS=31 PULSE=32
   MISSILE=33 **PRODUCER_FAST=41 PRODUCER_SIEGE=42 PRODUCER_MEDIC=43**）
* `[round N] pX(label) 原文='..' -> [Operation(op_type=<...>, arg0=.., arg1=..)]`
  （`UPGRADE_TOWER` 的 `arg1` = **目标 TowerType**；`BUILD_TOWER` 的 arg0/arg1 = x,y）

⚠️ **进度行里没有逐回合金币**（只有 RESULT 的终局 coins）⇒ "收入斜率 vs 累计升级"这条**本批日志做不了**；
   需要给进度行加一个 `coins=` 字段（一行改动，等 `code/` 解冻后再做）。本脚本先把**能挖的**挖出来。

用法： python _tmp_runnerup_econ.py [log_dir ...]
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TT = {0: "BASIC", 1: "HEAVY", 2: "QUICK", 3: "MORTAR", 4: "PRODUCER", 11: "HEAVY_PLUS", 12: "ICE",
      13: "BEWITCH", 21: "QUICK_PLUS", 22: "DOUBLE", 23: "SNIPER", 31: "MORTAR_PLUS",
      32: "PULSE", 33: "MISSILE", 41: "PRODUCER_FAST", 42: "PRODUCER_SIEGE", 43: "PRODUCER_MEDIC"}
PRODUCERS = {4, 41, 42, 43}
OPKIND = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHTNING"}

OPS = re.compile(r"\[round (\d+)\] p\d\(([^)]+)\) 原文=.*?-> \[(.*?)\]\s*$")
ONEOP = re.compile(r"op_type=<OperationType\.(\w+): (\d+)>, arg0=(-?\d+), arg1=(-?\d+)")
TWR = re.compile(r"\[round (\d+)\] towers=\[(.*?)\]\s*$")
TUP = re.compile(r"\(([^)]*)\)")


def analyze(d: Path) -> dict:
    per_label = defaultdict(lambda: {
        "decisions": 0, "ops": Counter(), "upg_targets": Counter(),
        "first_upg": None, "tower_births": Counter(), "downgrades": 0,
        "producer_rounds": 0, "rounds_seen": set(), "tower_types_seen": Counter(),
        "life": [], "final_coins": None, "final_hp": None,
    })
    for f in sorted(d.glob("*.log")):
        t = f.read_text(encoding="utf-8", errors="replace")
        tokens = [ln for ln in t.splitlines()]
        # 塔快照（按 player 索引）
        snap = defaultdict(dict)          # round -> {player: [types]}
        for ln in tokens:
            m = TWR.search(ln)
            if not m:
                continue
            rnd = int(m.group(1))
            by_pl = defaultdict(list)
            for inner in TUP.findall(m.group(2)):
                p = [x.strip() for x in inner.split(",")]
                if len(p) < 5:
                    continue
                try:
                    pl, ty = int(p[1]), int(p[4])
                except ValueError:
                    continue
                by_pl[pl].append(ty)
            snap[rnd] = by_pl
        # 每方塔寿命（按 tower_id）
        seen, last = {}, {}
        for ln in tokens:
            m = TWR.search(ln)
            if not m:
                continue
            rnd = int(m.group(1))
            for inner in TUP.findall(m.group(2)):
                p = [x.strip() for x in inner.split(",")]
                if len(p) < 5:
                    continue
                try:
                    tid, pl = int(p[0]), int(p[1])
                except ValueError:
                    continue
                seen.setdefault((pl, tid), rnd)
                last[(pl, tid)] = rnd
        # op 序列
        for ln in tokens:
            m = OPS.search(ln)
            if not m:
                continue
            rnd, label, body = int(m.group(1)), m.group(2).strip(), m.group(3)
            a = per_label[label]
            a["rounds_seen"].add(rnd)
            a["decisions"] += 1
            for kind, code, a0, a1 in ONEOP.findall(body):
                code, a0, a1 = int(code), int(a0), int(a1)
                a["ops"][OPKIND.get(code, kind)] += 1
                if code == 12:
                    a["upg_targets"][TT.get(a1, str(a1))] += 1
                    if a["first_upg"] is None:
                        a["first_upg"] = rnd
                elif code == 11:
                    a["tower_births"][TT.get(0, "BASIC")] += 1
                elif code == 13:
                    a["downgrades"] += 1
        # 塔构成（按 label 归属：用 player 号无法直接映射 label，故用"该 side 的塔类型随回合"）
        #   ⇒ 这里只统计**双方合计**的塔型出现次数，避免错误归属
        for rnd, by_pl in snap.items():
            for pl, types in by_pl.items():
                for ty in types:
                    per_label[f"p{pl}"]["tower_types_seen"][TT.get(ty, str(ty))] += 1
                if any(ty in PRODUCERS for ty in types):
                    per_label[f"p{pl}"]["producer_rounds"] += 1
        for (pl, tid), r0 in seen.items():
            per_label[f"p{pl}"]["life"].append(last[(pl, tid)] - r0 + 1)
        mm = re.search(r"回合: (\d+).*?\n\s*base_hp: \[(\d+), (\d+)\]\s+coins: \[(\d+), (\d+)\]", t, re.S)
        if mm:
            for pl in (0, 1):
                per_label[f"p{pl}"]["final_coins"] = int(mm.group(3 + pl + 1))
                per_label[f"p{pl}"]["final_hp"] = int(mm.group(1 + pl + 1))
    return per_label


def main(argv: list[str]) -> int:
    dirs = argv[1:] or [str(p) for p in sorted(Path("match_results/ladder_logs").glob("M38*"))]
    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        res = analyze(p)
        print(f"\n{'='*84}\n{p.name}\n{'='*84}")
        for label, a in sorted(res.items()):
            tot = max(sum(a["ops"].values()), 1)
            nd = max(a["decisions"], 1)
            print(f"[{label}] 决策 {a['decisions']}  动作 {tot}"
                  f"（每 100 决策 {100.0*tot/nd:.1f} 个）")
            print("   构成: " + "  ".join(f"{k}={v}({100.0*v/tot:.1f}%)"
                                          for k, v in a["ops"].most_common()))
            print(f"   **升级率 = {100.0*a['ops'].get('UPGRADE',0)/nd:.2f} / 100 决策**；"
                  f"首次升级回合 = {a['first_upg']}")
            if a["upg_targets"]:
                print("   升级目标类型: " + "  ".join(f"{k}={v}" for k, v in a["upg_targets"].most_common()))
            if a["life"]:
                life = np.asarray(a["life"])
                print(f"   塔数 {len(life)}；寿命 p50={np.percentile(life,50):.0f} mean={life.mean():.1f}")
            print("   塔型（快照计数前 6）: " +
                  "  ".join(f"{k}={v}" for k, v in a["tower_types_seen"].most_common(6)))
            print(f"   **有生产者塔的回合数 = {a['producer_rounds']}** / {len(a['rounds_seen'])}")
            if a["final_coins"] is not None:
                print(f"   终局：hp={a['final_hp']} coins={a['final_coins']}")
    print("\n⚠️ 进度行里**没有逐回合金币** ⇒ '收入斜率 vs 累计升级' 本批做不了；"
          "需给进度行加 `coins=` 字段（一行改动）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
