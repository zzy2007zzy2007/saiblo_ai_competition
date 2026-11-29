"""汇总 `probe_value_enemy_ants.py` 的产物：11 个 ckpt 的 蚁/塔/币 定价（2026-11-08）。

从 `match_results/probe_arms_<tag>.txt` 里抓四个数（都是"×20 = HP"口径）：
  · **∂V/∂敌蚁**（删 1 只最靠近我基地的敌蚁，自洽）= 蚁定价
  · **建 BASIC 塔（含 15 币）** = 塔定价
  · **花 90 币** / **我方金币 +90** = 币价（双侧）
  · 顺带：闪电簇全灭、敌蚁全灭、我方基地血 −20（主币）
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TAGS = [
    ("incumbent", "现役 valnet_A2（基线）"),
    ("arm_terminal", "重训 arm_terminal（terminal 标签）"),
    ("arm_kgeo50", "arm_kgeo50"),
    ("arm_kgeo25", "arm_kgeo25"),
    ("arm_kgeo10", "arm_kgeo10"),
    ("arm_kgeo100", "arm_kgeo100"),
    ("arm_rel50", "arm_rel50"),
    ("arm_relk50", "arm_relk50"),
    ("arm_abs50", "arm_abs50"),
    ("arm_aux2_kgeo50", "arm_aux2_kgeo50"),
]

PATS = {
    "ant": r"删 1 只敌蚁（最靠近我基地）· 自洽\s+([+\-0-9.]+)\s+([+\-0-9.]+)",
    "tower": r"建一座 BASIC 塔（含 15 币）· 自洽\s+([+\-0-9.]+)\s+([+\-0-9.]+)",
    "coin_out": r"花 90 币（闪电价格）· 自洽\s+([+\-0-9.]+)\s+([+\-0-9.]+)",
    "coin_in": r"我方金币 \+90 · 自洽\s+([+\-0-9.]+)\s+([+\-0-9.]+)",
    "cluster": r"闪电簇（半径3最密处全灭）· 自洽\s+([+\-0-9.]+)\s+([+\-0-9.]+)",
    "allkill": r"敌蚁全灭 · 自洽\s+([+\-0-9.]+)\s+([+\-0-9.]+)",
    "basehp": r"我方基地血 −20（值网主币）· 自洽\s+([+\-0-9.]+)\s+([+\-0-9.]+)",
    "netlight": r"闪电 t\+0 净收益（簇灭\+击杀金币−90币）\s+([+\-0-9.]+)\s+([+\-0-9.]+)",
}


def parse(path: Path) -> dict:
    if not path.exists():
        return {}
    s = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for k, pat in PATS.items():
        m = re.search(pat, s)
        if m:
            out[k] = (float(m.group(1)), float(m.group(2)))
    return out


def main() -> int:
    rows = []
    for tag, cn in TAGS:
        p = REPO / f"match_results/probe_arms_{tag}.txt"
        d = parse(p)
        rows.append((tag, cn, d))
        print(f"{tag:<18}{cn:<28}{'OK' if d else '**缺**'}")

    print("\n" + "=" * 108)
    print("11 个 ckpt 的定价（单位 HP；正 = 对我有利）")
    print("=" * 108)
    hdr = (f"{'ckpt':<18}{'∂V/∂敌蚁':>10}{'建塔(含15币)':>13}{'花90币':>9}"
           f"{'+90币':>9}{'闪电簇全灭':>11}{'敌蚁全灭':>9}{'基地血-20':>10}")
    print(hdr)
    print("-" * 108)
    base = None
    for tag, cn, d in rows:
        if not d:
            print(f"{tag:<18}{'—':>10}")
            continue
        g = lambda k: (d[k][1] if k in d else float("nan"))
        ant, tow, co, ci = g("ant"), g("tower"), g("coin_out"), g("coin_in")
        if base is None:
            base = (ant, tow, co, ci)
        print(f"{tag:<18}{ant:>+10.3f}{tow:>+13.3f}{co:>+9.3f}{ci:>+9.3f}"
              f"{g('cluster'):>+11.3f}{g('allkill'):>+9.3f}{g('basehp'):>+10.2f}")

    print("\n" + "=" * 108)
    print("相对现役 valnet_A2 的变化（蚁价 / 塔价）")
    print("=" * 108)
    if base:
        print(f"{'ckpt':<18}{'Δ蚁价':>10}{'蚁价×':>8}{'Δ塔价':>10}{'塔价×':>8}{'塔/蚁':>9}")
        for tag, cn, d in rows:
            if not d:
                continue
            ant, tow = d["ant"][1], d["tower"][1]
            ratio_t = (tow / base[1]) if abs(base[1]) > 1e-9 else float("nan")
            print(f"{tag:<18}{ant-base[0]:>+10.3f}{ant/base[0]:>8.2f}"
                  f"{tow-base[1]:>+10.3f}{ratio_t:>8.2f}{tow/max(1e-9, ant):>9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
