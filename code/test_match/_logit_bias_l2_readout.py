#!/usr/bin/env python
"""**只读**读数器：把一个 `run_logit_bias_ab.py` 的产物目录 → 报告用的表（2026-11-27）。

为什么单独一支（而不是塞回 `run_logit_bias_ab.py`）：正式批跑起来之后**不再改**统计口径的代码，
否则"冒烟"和"正式"两张表不是同一个口径。这里只读盘上的
`summary.json` + `seed<N>_c<cfg>/dec{0,1}/*.jsonl` + `run.log`，因此对**已经跑完**的批次随时可重算。

关键口径（写进文档时必须照这个说）：

* **真正的二级（L2）升级类 = {2,3,4,6,7,8,10,11,12}** —— 每一条都要求 `LEVEL3_TOWER_UPGRADE_COST=200`
  （`Ant-Game/SDK/utils/constants.py:219`）。
* **类 13 单列**：`13 = PRODUCER→FAST`，但**同一类号也承载 `BASIC→PRODUCER`**（60 币的一级升级）
  ⇒ 它"可用"不代表"L2 可用"，混进 L2 会把供给率虚高（实测差 10 倍以上）。
* `op_type=12` 的 `arg1` 是**目标 TowerType**：`23`=SNIPER、`21`=QUICK_PLUS、`11`=HEAVY_PLUS…（**不是类号**）。
* `--coins>=200` 的"占比"分母 = 该臂的**决策数**（每回合 1 个决策）。

用法：
```bash
$P code/test_match/_logit_bias_l2_readout.py match_results/logit_bias/smoke8
```
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

#: 真正的二级升级类（都要 200 币）
L2_TRUE = (2, 3, 4, 6, 7, 8, 10, 11, 12)
CLS13 = 13
#: 目标 TowerType（`UPGRADE_TOWER.arg1`）
TT = {11: "HEAVY_PLUS", 12: "ICE", 13: "BEWITCH", 21: "QUICK_PLUS", 22: "DOUBLE",
      23: "SNIPER", 31: "MORTAR_PLUS", 32: "PULSE", 33: "MISSILE", 41: "PRODUCER_FAST",
      42: "SIEGE", 43: "MEDIC", 1: "HEAVY", 2: "QUICK", 3: "MORTAR", 4: "PRODUCER"}
#: 类号 → 名字（与 `ppo_v3_pos.CLASS_SHORT` 同口径）
CLS = {0: "BUILD", 1: "UP_HEAVY", 2: "UP_HEAVY_PLUS", 3: "UP_ICE", 4: "UP_BEWITCH",
       5: "UP_QUICK", 6: "UP_QUICK_PLUS", 7: "UP_DOUBLE", 8: "UP_SNIPER", 9: "UP_MORTAR",
       10: "UP_MORTAR_PLUS", 11: "UP_PULSE", 12: "UP_MISSILE", 13: "UP_PROD_FAST",
       14: "UP_PROD_SIEGE", 15: "UP_PROD_MEDIC", 16: "DOWNGRADE", 17: "LIGHTNING",
       18: "EMP", 19: "DEFLECTOR", 20: "EVASION", 21: "UP_BASE_SPEED", 22: "UP_BASE_ANT",
       23: "HOLD"}


def _seeds_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("seed*_c*") if p.is_dir())


def _rows(dec_dir: Path) -> list[dict]:
    out = []
    for f in sorted(dec_dir.glob("dec_seed*.jsonl")):
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get("tag") == "dec":
                out.append(r)
    return out


def collect(root: Path) -> dict:
    """按**臂**汇总（A/B 由 cfg 决定：`c0` ⇒ A 在 dec0，`c1` ⇒ A 在 dec1）。"""
    acc = {a: {"dec": 0, "cls": Counter(), "l2": Counter(), "cls13": 0,
               "avail": Counter(), "avail_l2": 0, "avail_8": 0, "avail_6": 0,
               "avail_true_l2": 0, "coins": [], "upg": Counter(),
               "bias_on": 0, "hold": 0, "games": 0} for a in ("A", "B")}
    games = 0
    for g in _seeds_dirs(root):
        cfg = int(g.name.rsplit("_c", 1)[1])
        games += 1
        for arm in ("A", "B"):
            # ⚠️ `run_logit_bias_ab.py` 的口径：AI0 **恒**持 A 的偏置、AI1 **恒**持 B 的
            #   （`cfg` 只决定谁先手/坐哪个座位，**不交换 env**）⇒ `dec0`=A、`dec1`=B，恒定。
            dec_dir = g / ("dec0" if arm == "A" else "dec1")
            rows = _rows(dec_dir)
            if not rows:
                continue
            a = acc[arm]
            a["games"] += 1
            for r in rows:
                a["dec"] += 1
                c = int(r.get("cls", -1))
                a["cls"][c] += 1
                if c in L2_TRUE:
                    a["l2"][c] += 1
                if c == CLS13:
                    a["cls13"] += 1
                if c == 23:
                    a["hold"] += 1
                av = [int(x) for x in (r.get("cls_avail") or [])]
                for x in av:
                    a["avail"][x] += 1
                if any(x in L2_TRUE for x in av):
                    a["avail_true_l2"] += 1
                if 8 in av:
                    a["avail_8"] += 1
                if 6 in av:
                    a["avail_6"] += 1
                cv = r.get("coins")
                if isinstance(cv, int) and cv >= 0:
                    a["coins"].append(cv)
                op = r.get("op")
                if op and int(op[0]) == 12:
                    a["upg"][int(op[2])] += 1
                if r.get("bias_on"):
                    a["bias_on"] += 1
    return {"games": games, "arms": acc}


def _q(xs: list[int], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return float(s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))])


def _result_fields(p: Path) -> dict | None:
    """从 `run.log` 取最后一行 `RESULT` 的关键字段（用来看"两座位是否产出同一局对局"）。"""
    import re
    if not p.exists():
        return None
    last = None
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if "RESULT seed=" in ln:
            last = ln
    if last is None:
        return None
    out = {}
    for k, rx in (("winner_side", r"winner_side=(\S+)"), ("verdict", r"verdict=(\S+)"),
                  ("rounds", r"rounds=(\d+)"), ("base_hp", r"base_hp=(-?\d+),(-?\d+)"),
                  ("coins", r"coins=(-?\d+),(-?\d+)"), ("illegal", r"illegal=(\d+)")):
        m = re.search(rx, last)
        out[k] = (m.group(0) if k in ("base_hp", "coins") else m.group(1)) if m else None
    return out


def pair_identity(root: Path) -> list[tuple[int, bool, dict, dict]]:
    """每个 seed 的两局（`c0` / `c1`，A/B 换座位）是否产出**完全相同**的对局。

    ⚠️ 这是"**干预到底有没有行为效应**"的最硬读数：若 `c0` 与 `c1` 的
    (判词/回合/`base_hp`/`coins`) 全等，说明把 A 和 B 互换座位**什么都没改变**
    ⇒ 在给定配置下 A 与 B 的行为**逐决策等价**（偏置没有落到任何可用的类上）。
    """
    rows = []
    for g in _seeds_dirs(root):
        seed = int(g.name.split("_c", 1)[0].replace("seed", ""))
        if int(g.name.rsplit("_c", 1)[1]) != 0:
            continue
        r0 = _result_fields(g / "run.log")
        r1 = _result_fields(g.parent / f"seed{seed}_c1" / "run.log")
        same = r0 is not None and r0 == r1
        rows.append((seed, same, r0 or {}, r1 or {}))
    return rows


def report(root: Path) -> int:
    if not (root / "summary.json").exists():
        print(f"!! {root} 里没有 summary.json（这局/这批没跑完？）")
        return 1
    summ = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    data = collect(root)
    arms = data["arms"]
    print(f"# {root}")
    print(f"ckpt={summ['ckpt']}  局数={summ['n_games_total']}（有效 {summ['n_games_valid']}）  "
          f"pos_source={summ['pos_source']}  mode={summ['policy_mode']}")
    print(f"A bias={summ['bias_a']}")
    print(f"B bias={summ['bias_b']}")
    print("")
    print("| 臂 | 决策 | 真·L2 被选 | L2 类分布 | 其中 SNIPER(8) | QUICK+(6) | 类13 | HOLD | "
          "6 可用 | 8 可用 | 真·L2 可用 | coins p50 | coins p90 | coins max | coins≥200 | 升级 op |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ("A", "B"):
        a = arms[arm]
        l2tot = sum(a["l2"].values())
        dist = ", ".join(f"{k}:{CLS.get(k, k)}={v}" for k, v in sorted(a["l2"].items()))
        upg = ", ".join(f"{TT.get(k, k)}={v}" for k, v in sorted(a["upg"].items())) or "—"
        n = max(1, a["dec"])
        print(f"| {arm} | {a['dec']} | {l2tot} | {dist or '—'} | {a['l2'].get(8, 0)} | "
              f"{a['l2'].get(6, 0)} | {a['cls13']} | {a['hold']} | "
              f"{100.0 * a['avail_6'] / n:.2f}% | {100.0 * a['avail_8'] / n:.2f}% | "
              f"{100.0 * a['avail_true_l2'] / n:.2f}% | {_q(a['coins'], .5):.0f} | "
              f"{_q(a['coins'], .9):.0f} | {max(a['coins']) if a['coins'] else -1} | "
              f"{100.0 * sum(1 for c in a['coins'] if c >= 200) / n:.2f}% | {upg} |")
    print("")
    for arm in ("A", "B"):
        a = arms[arm]
        top = ", ".join(f"{k}:{CLS.get(k, k)}={v}" for k, v in a["cls"].most_common(10))
        print(f"{arm} 类分布（前 10）: {top}")
        print(f"{arm} 每类可用决策数（L2 真集 + 13）: "
              + ", ".join(f"{c}:{a['avail'].get(c, 0)}" for c in list(L2_TRUE) + [CLS13])
              + f"；bias 生效决策={a['bias_on']}")
    print("")
    print(f"判词：A 胜 {summ['a_wins']}/{summ['n_games_valid']}"
          f"（{100.0 * summ['a_winrate']:.1f}%）；Δhp(A−B) = {summ['dhp_mean']:+.2f} ± "
          f"{summ['dhp_se']:.2f}（se）；非法 op = {summ['illegal_total']}")
    print("")
    pairs = pair_identity(root)
    n_same = sum(1 for _s, same, _a, _b in pairs if same)
    print(f"**A/B 换座位后对局完全相同**：{n_same}/{len(pairs)} 个 seed"
          "（全等 ⇒ 两臂行为逐决策等价，偏置没有落到任何可用的类上）")
    for seed, same, a, b in pairs:
        print(f"  seed {seed}: {'相同' if same else '**不同**'}  c0={a.get('base_hp')}/"
              f"{a.get('coins')}  c1={b.get('base_hp')}/{b.get('coins')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    rc = 0
    for d in argv:
        rc |= report(Path(d))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
