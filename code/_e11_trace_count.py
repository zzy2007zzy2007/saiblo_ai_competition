#!/usr/bin/env python3
"""**E11 部署侧 op 流水统计**（只读）：`match_results/e11_trace/*.log` ⇒ 按**臂**×**座位**的 op 直方图。

回答的问题（`docs/e11_goal_bias_20261123.md` §X/§9）
--------------------------------------------------
E11 的训练侧有 `upg_l2 = 234`（其中 `QUICK(5) → SNIPER(8)` **85 次**），但**部署侧从来没落过 op
流水** ⇒「对局里到底有没有升到 SNIPER」一直是未知。本脚本读 `--trace-ops` 的流水，直接数：

* `UPGRADE_TOWER`(op_type=**12**) 的 **`arg1` = 目标 `TowerType` 数值** 直方图
  —— **⚠️ 这不是类号**：`TowerType` 是 0/1/2/3/4、11/12/13、21/22/**23=SNIPER**、31/32/33、41/42/43，
  而**类号**是 0..23（类 8 = `UP_SNIPER`）。两者恰好都有一个 23 ⇒ 极易读反，所以本脚本
  **一律把数值翻成名字**（`23 → SNIPER`），并对 `cls` 与目标塔型做**一致性交叉校验**。
* `DOWNGRADE_TOWER`(13) / `BUILD_TOWER`(11) / 闪电(21) / EMP(22) / 偏转(23) / 急避(24) 次数。
* 终局 `base_hp` 与 `winner`（A 每 seed 换一次座位 ⇒ 按**臂**归并才是"哪条臂"的读数）。

输入格式（`eval_ppo_v3_vs_ppo.py --trace-ops <dir>` 落的，**纯 ASCII**）
--------------------------------------------------
```
[trace] ckpt_a=… ckpt_b=… seed=… seat_a=… rng_mode=… pos_a=… pos_b=… policy_mode_a=… …
[round 0] p0 side=a cls=23 ops=[]
[round 12] p1 side=b cls=8 ops=[(12, 7, 23)]
RESULT seed=7000000 seat_a=0 seat_b=1 winner=b a_hp=0 b_hp=11 hp=0,11 rounds=... terminal=True ...
```

用法
----
    python code/_e11_trace_count.py                          # 默认读 match_results/e11_trace
    python code/_e11_trace_count.py --dir match_results/e11_trace --json x.json --md x.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

REPO = Path(__file__).resolve().parents[1]

# ─── 语义表（**两份 23 不是一回事**，见模块 docstring） ─────────────────────────
#: `OperationType`（op 元组的第 1 个分量）
OP_NAME: dict[int, str] = {
    11: "BUILD_TOWER", 12: "UPGRADE_TOWER", 13: "DOWNGRADE_TOWER",
    21: "LIGHTNING_STORM", 22: "EMP_BLASTER", 23: "DEFLECTOR", 24: "EMERGENCY_EVASION",
    31: "UPGRADE_GENERATION_SPEED", 32: "UPGRADE_GENERATED_ANT",
}
#: `UPGRADE_TOWER` 的 `arg1` = **目标 `TowerType` 数值**（`Ant-Game/SDK/utils/constants.py`）
TOWER_TYPE_NAME: dict[int, str] = {
    0: "BASIC", 1: "HEAVY", 2: "QUICK", 3: "MORTAR", 4: "PRODUCER",
    11: "HEAVY_PLUS", 12: "ICE", 13: "BEWITCH",
    21: "QUICK_PLUS", 22: "DOUBLE", 23: "SNIPER",
    31: "MORTAR_PLUS", 32: "PULSE", 33: "MISSILE",
    41: "PRODUCER_FAST", 42: "PRODUCER_SIEGE", 43: "PRODUCER_MEDIC",
}
#: L1 / L2 分组（L1 直接从 BASIC 升；其余是二级/三级塔型）
L1_TYPES = frozenset((1, 2, 3, 4))
#: **类号 → 该类**可能**的目标塔型**（`my_ai/az_intent/ppo_v3_pos.CLASS_SHORT` 的同口径反查；
#: 只用于交叉校验 `cls` 与 `arg1` 自洽，**不参与任何计数**）。
#: ⚠️ 类 13 给的是**集合** `{PRODUCER(4), PRODUCER_FAST(41)}`：`tower_type_to_class()` 里
#: `m.setdefault(TowerType.PRODUCER, 13)` 是**反查兜底**（PRODUCER 没有独立位置通道），所以
#: "BASIC→PRODUCER"（arg1=**4**）与"PRODUCER→PRODUCER_FAST"（arg1=41）**都用类 13**。
#: 第一版写成单值 41 ⇒ 14 条全部误报（本批 4 局实测：所有 cls=13 的 op 的 arg1 都是 4）。
CLS_TO_TT_ANY: dict[int, frozenset[int]] = {
    1: frozenset((1,)), 2: frozenset((11,)), 3: frozenset((12,)), 4: frozenset((13,)),
    5: frozenset((2,)), 6: frozenset((21,)), 7: frozenset((22,)), 8: frozenset((23,)),
    9: frozenset((3,)), 10: frozenset((31,)), 11: frozenset((32,)), 12: frozenset((33,)),
    13: frozenset((4, 41)), 14: frozenset((42,)), 15: frozenset((43,)),
}
#: 类号短名（与 `ppo_v3_pos.CLASS_SHORT` 一致；只用于打印）
CLS_NAME: dict[int, str] = {
    0: "BUILD_BASIC", 1: "UP_HEAVY", 2: "UP_HEAVY_PLUS", 3: "UP_ICE", 4: "UP_BEWITCH",
    5: "UP_QUICK", 6: "UP_QUICK_PLUS", 7: "UP_DOUBLE", 8: "UP_SNIPER", 9: "UP_MORTAR",
    10: "UP_MORTAR_PLUS", 11: "UP_PULSE", 12: "UP_MISSILE", 13: "UP_PRODUCER_FAST",
    14: "UP_PRODUCER_SIEGE", 15: "UP_PRODUCER_MEDIC", 16: "DOWNGRADE", 17: "LIGHTNING",
    18: "EMP", 19: "DEFLECTOR", 20: "EVASION", 21: "UP_BASE_SPEED", 22: "UP_BASE_ANT",
    23: "HOLD",
}
SIDE_ARM = {"a": "A=E11", "b": "B=E8b"}       # A = 挑战臂（E11），B = 对照臂（E8b）

# ─── 解析（**只认 ASCII token**：`M48_*` 那种中文双重编码的坑不在这里复现） ──────
RE_HEAD = re.compile(r"^\[trace\]\s*(.*)$")
RE_DEC = re.compile(r"^\[round (\d+)\] p([01]) side=([ab]) cls=(-?\d+) ops=\[(.*)\]\s*$")
RE_OP = re.compile(r"\((?:OperationType\.[A-Z_]+:\s*)?(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\)")
RE_RESULT = re.compile(r"^RESULT\s+(.*)$")


def _kv(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def parse_log(path: Path) -> dict[str, Any]:
    """一份流水 ⇒ {header, rows:[{round,player,side,cls,ops}], result}。"""
    head: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip()
        if not line:
            continue
        m = RE_HEAD.match(line)
        if m:
            head = _kv(m.group(1))
            continue
        m = RE_DEC.match(line)
        if m:
            body = m.group(5).strip()
            ops = [tuple(int(x) for x in t) for t in RE_OP.findall(body)] if body else []
            rows.append({"round": int(m.group(1)), "player": int(m.group(2)),
                         "side": m.group(3), "cls": int(m.group(4)), "ops": ops})
            continue
        m = RE_RESULT.match(line)
        if m:
            result = _kv(m.group(1))
    return {"path": path, "header": head, "rows": rows, "result": result}


def tower_name(v: int) -> str:
    return TOWER_TYPE_NAME.get(int(v), f"?{int(v)}")


def arm_of(side: str) -> str:
    return SIDE_ARM.get(side, side)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E11 部署侧 op 流水统计（只读）")
    ap.add_argument("--dir", default="match_results/e11_trace", help="`--trace-ops` 落的目录")
    ap.add_argument("--json", default="", help="把汇总写成 JSON")
    ap.add_argument("--md", default="", help="把汇总写成 markdown")
    args = ap.parse_args(argv)

    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    logs = sorted(p for p in d.glob("*.log"))
    if not logs:
        print(f"!! {d} 里没有 *.log（先跑 `eval_ppo_v3_vs_ppo.py --trace-ops {args.dir}`）",
              file=sys.stderr)
        return 2

    games = [parse_log(p) for p in logs]
    # (arm, seat) → Counter；seat = 该臂在**那一局**坐的座位（0=先手）
    op_cnt: dict[tuple[str, int], Counter] = defaultdict(Counter)
    upg_cnt: dict[tuple[str, int], Counter] = defaultdict(Counter)   # 目标 TowerType 数值
    upg_by_cls: dict[tuple[str, int], Counter] = defaultdict(Counter)
    n_dec: dict[tuple[str, int], int] = defaultdict(int)
    n_hold: dict[tuple[str, int], int] = defaultdict(int)
    mismatch: list[str] = []
    unparsed: list[str] = []
    has_upgrade_row = False

    for g in games:
        seat_a = int(g["header"].get("seat_a", "-1"))
        for r in g["rows"]:
            seat = seat_a if r["side"] == "a" else 1 - seat_a
            key = (arm_of(r["side"]), seat)
            n_dec[key] += 1
            if not r["ops"]:
                n_hold[key] += 1
            for (t, a0, a1) in r["ops"]:
                op_cnt[key][int(t)] += 1
                if int(t) == 12:                      # UPGRADE_TOWER：arg1 = 目标塔型
                    has_upgrade_row = True
                    upg_cnt[key][int(a1)] += 1
                    upg_by_cls[key][int(r["cls"])] += 1
                    want = CLS_TO_TT_ANY.get(int(r["cls"]))
                    if want is not None and int(a1) not in want:
                        mismatch.append(
                            f"{g['path'].name} round={r['round']} p{r['player']} "
                            f"cls={r['cls']}({CLS_NAME.get(int(r['cls']), '?')}) "
                            f"实际目标塔型={int(a1)}({tower_name(a1)}) "
                            f"期望={'/'.join(f'{w}({tower_name(w)})' for w in sorted(want))}")
            # ops 只保留 (t,a0,a1) 三元组：解析不出任何东西但 ops 段非空 ⇒ 记一条
        for r in g["rows"]:
            if r["ops"] and any(len(o) != 3 for o in r["ops"]):
                unparsed.append(g["path"].name)

    arms = sorted({k[0] for k in n_dec})
    seats = sorted({k[1] for k in n_dec})
    n_games_arm: Counter = Counter()
    for g in games:
        seat_a = int(g["header"].get("seat_a", "-1"))
        n_games_arm["A=E11"] += 1
        assert seat_a in (0, 1), f"{g['path']}: seat_a={seat_a}"
        n_games_arm["B=E8b"] += 1

    # ─── 输出 ────────────────────────────────────────────────────────────────
    out: dict[str, Any] = {"dir": str(d), "n_files": len(logs), "arms": arms,
                           "seats": seats, "games": [], "ops": {}, "upgrade_targets": {},
                           "mismatch": mismatch, "unparsed": unparsed}
    L: list[str] = []
    L.append(f"## 流水统计（{len(logs)} 局；{d.as_posix()}）\n")
    hdr0 = games[0]["header"]
    L.append(f"* ckpt_a = `{hdr0.get('ckpt_a', '')}`（**A = E11**，挑战臂）")
    L.append(f"* ckpt_b = `{hdr0.get('ckpt_b', '')}`（**B = E8b**，对照臂）")
    L.append(f"* rng_mode = `{hdr0.get('rng_mode', '')}`、pos_a/b = "
             f"`{hdr0.get('pos_a', '')}`/`{hdr0.get('pos_b', '')}`、"
             f"policy_mode = `{hdr0.get('policy_mode_a', '')}`/`{hdr0.get('policy_mode_b', '')}`")
    L.append(f"* 决策总数（含 HOLD，按臂×座位）= "
             f"{sum(n_dec.values())}\n")

    # ① 终局
    L.append("### 逐局终局（A 每 seed 换一次座位 ⇒ 按**臂**归并）\n")
    L.append("| 文件 | seed | A 座位 | winner | **A(E11) hp** | **B(E8b) hp** | 座位0/1 hp | rounds |")
    L.append("|---|---|---|---|---|---|---|---|")
    for g in sorted(games, key=lambda x: (int(x["header"].get("seed", -1)),
                                          int(x["header"].get("seat_a", -1)))):
        h, r = g["header"], g["result"]
        L.append(f"| {g['path'].name} | {h.get('seed', '')} | {h.get('seat_a', '')} | "
                 f"**{r.get('winner', '?')}** | {r.get('a_hp', '?')} | {r.get('b_hp', '?')} | "
                 f"{r.get('hp', '?')} | {r.get('rounds', '?')} |")
        out["games"].append({"file": g["path"].name, "seed": int(h.get("seed", -1)),
                             "seat_a": int(h.get("seat_a", -1)),
                             "winner": r.get("winner"), "a_hp": _int(r.get("a_hp")),
                             "b_hp": _int(r.get("b_hp")), "hp": r.get("hp"),
                             "rounds": _int(r.get("rounds")),
                             "terminal": r.get("terminal"), "illegal": _int(r.get("illegal"))})
    L.append("")

    # ② op 分类计数
    L.append("### op 分类计数（按臂×座位）\n")
    cols = [(a, s) for a in arms for s in seats if (a, s) in n_dec]
    L.append("| op（op_type） | " + " | ".join(f"{a} 座位{s}" for a, s in cols) + " | "
             + " | ".join(f"**{a} 合计**" for a in arms) + " |")
    L.append("|---" * (1 + len(cols) + len(arms)) + "|")
    for t in sorted({t for c in op_cnt.values() for t in c}):
        nm = f"{OP_NAME.get(t, '?')}({t})"
        cells = [str(op_cnt[(a, s)].get(t, 0)) for a, s in cols]
        tot = [str(sum(op_cnt[(a, s)].get(t, 0) for s in seats)) for a in arms]
        L.append(f"| {nm} | " + " | ".join(cells) + " | " + " | ".join(f"**{v}**" for v in tot) + " |")
    L.append(f"| HOLD（空 ops） | " + " | ".join(str(n_hold[(a, s)]) for a, s in cols) + " | "
             + " | ".join(f"**{sum(n_hold[(a, s)] for s in seats)}**" for a in arms) + " |")
    L.append(f"| 决策数 | " + " | ".join(str(n_dec[(a, s)]) for a, s in cols) + " | "
             + " | ".join(f"**{sum(n_dec[(a, s)] for s in seats)}**" for a in arms) + " |")
    L.append("")
    for t, c in sorted(op_cnt.items()):
        pass
    out["ops"] = {f"{a}|seat{s}": dict(sorted(op_cnt[(a, s)].items())) for a, s in cols}

    # ③ UPGRADE_TOWER 目标塔型直方图（**核心读数**）
    L.append("### `UPGRADE_TOWER`(12) 的**目标塔型**直方图 —— `arg1` 是 `TowerType` 数值，不是类号\n")
    if not has_upgrade_row:
        L.append("> ⚠️ **这批流水里一次 `UPGRADE_TOWER` 都没有（0 次）** —— 不是解析失败，"
                 "上面 op 分类表里 `UPGRADE_TOWER(12)` 整行就是 0。\n")
    else:
        L.append("| arg1 | 塔型名 | 层级 | " + " | ".join(f"{a} 座位{s}" for a, s in cols)
                 + " | " + " | ".join(f"**{a} 合计**" for a in arms) + " |")
        L.append("|---" * (3 + len(cols) + len(arms)) + "|")
        tt_all = sorted({v for c in upg_cnt.values() for v in c})
        for tt in tt_all:
            lv = "L1" if int(tt) in L1_TYPES else "L2+"
            cells = [str(upg_cnt[(a, s)].get(tt, 0)) for a, s in cols]
            tot = [str(sum(upg_cnt[(a, s)].get(tt, 0) for s in seats)) for a in arms]
            star = " ⭐" if int(tt) == 23 else ""
            L.append(f"| **{int(tt)}** | **{tower_name(tt)}**{star} | {lv} | "
                     + " | ".join(cells) + " | " + " | ".join(f"**{v}**" for v in tot) + " |")
        tot_row = [str(sum(upg_cnt[(a, s)].values())) for a, s in cols]
        tot_all = [str(sum(sum(upg_cnt[(a, s)].values()) for s in seats)) for a in arms]
        L.append("| — | **合计** | — | " + " | ".join(tot_row) + " | "
                 + " | ".join(f"**{v}**" for v in tot_all) + " |")
        L.append("")
        # SNIPER 单独点名
        for a in arms:
            n_sniper = sum(upg_cnt[(a, s)].get(23, 0) for s in seats)
            n_upg = sum(sum(upg_cnt[(a, s)].values()) for s in seats)
            L.append(f"* **{a}：SNIPER(23) 升了 {n_sniper} 次**（该臂全部升级 {n_upg} 次 ⇒ "
                     f"{100.0 * n_sniper / max(n_upg, 1):.1f}%）")
        L.append("")
        L.append("> 交叉校验：`cls`（决策用的类号）与 `arg1`（目标 `TowerType`）逐条对齐 —— "
                 f"不一致 **{len(mismatch)} 条**。")
        for m in mismatch[:10]:
            L.append(f">   * {m}")
        L.append("")
        out["upgrade_targets"] = {
            f"{a}|seat{s}": {str(k): int(v) for k, v in sorted(upg_cnt[(a, s)].items())}
            for a, s in cols}
        out["upgrade_by_cls"] = {f"{a}|seat{s}": {str(k): int(v) for k, v in
                                                  sorted(upg_by_cls[(a, s)].items())}
                                 for a, s in cols}

    # ④ 每臂小表（给父 agent 直接抄）
    L.append("### 每臂一句话\n")
    for a in arms:
        sn = sum(upg_cnt[(a, s)].get(23, 0) for s in seats)
        up = sum(sum(upg_cnt[(a, s)].values()) for s in seats)
        dn = sum(op_cnt[(a, s)].get(13, 0) for s in seats)
        bd = sum(op_cnt[(a, s)].get(11, 0) for s in seats)
        li = sum(op_cnt[(a, s)].get(21, 0) for s in seats)
        em = sum(op_cnt[(a, s)].get(22, 0) for s in seats)
        df = sum(op_cnt[(a, s)].get(23, 0) for s in seats)
        ev = sum(op_cnt[(a, s)].get(24, 0) for s in seats)
        L.append(f"* **{a}**（{n_games_arm[a]} 局）：SNIPER **{sn}** 次 / 升级合计 {up} 次 / "
                 f"DOWN {dn} 次 / BUILD {bd} 次 / 闪电 {li} 次 / EMP {em} 次 / "
                 f"偏转 {df} 次 / 急避 {ev} 次")
    L.append("")

    text = "\n".join(L)
    print(text)
    if args.json:
        p = Path(args.json)
        if not p.is_absolute():
            p = REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"→ {p}")
    if args.md:
        p = Path(args.md)
        if not p.is_absolute():
            p = REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print(f"→ {p}")
    return 0


def _int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
