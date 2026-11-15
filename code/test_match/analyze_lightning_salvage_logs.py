#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""「奖励闪电 ⇒ 搜索学会拆塔凑钱放闪电」的**日志侧**读数（2026-11-15，纯读已有数据）。

只读 `match_results/**/seed*_p*.log`（`match_via_sdk --trace-ops`，给 RESULT/胜负/末值）
+ `training_history/progress/<tag>_<stamp>/az_progress_seed*_<tag>_p*.txt`（给**逐回合**
coins `G0/G1`、HP、以及每回合的 op 列表）。**不跑对局**。

为什么需要 progress：trace-ops 日志里**没有逐回合金币**（只有末尾 RESULT 的 coins），
而本机制的核心量「够放闪电的回合数」= `cd_light==0 ∧ coins≥90` 需要逐回合金币。
progress 行格式（`code/...` 里实测）：

    round=0 HP0=50 HP1=50 G0=50 G1=50 P0=[BUILD(7,17), BUILD(5,11)]  P1=[...]

`G*` 是**回合开始时**的金币（round0=50 初始，round1 = 50 − 15 − 30 = 5 ✅ 与引擎
`tower_build_cost_for_count` 交替 ×2/×1.5 一致）。

冷却重建（`Ant-Game/game/src/game.cpp`）：
  · 放闪电 → `item.cd = 35`（`WeaponStats(15, 3, 35, 90)`：持续 15 / 半径 3 / cd 35 / 价 90）；
  · 每回合结束 `update_items()` 里 `if (cd) cd -= 1`；
  ⇒ 第 r 回合放，第 r+35 回合开始 `cd==0`。即 `cd(r) = max(0, 35 − (r − last_cast))`。

四个读数里的三个在这里算（第 2 个读数在 dump 侧，见 `analyze_lightning_salvage_dump.py`）：
  ① 够放闪电的回合数：`cd==0 ∧ coins≥90` 的回合 / 总回合（A vs B）；
  ③ 拆塔→随后放闪电的时序对：`拆塔` 后 k∈{2,4,8} 回合内我方放闪电的比例；反向（闪电前是否在拆塔）；
  ④ 拆塔/局、闪电/局，以及逐局相关（Pearson / 配对 Δ）。

座位约定：`seed<seed>_p<side>.log` 里的 `side` = **A 臂（挑战臂）的座位**；
A 行 = 该局的 A 臂（座位 side），B 行 = 另一座位（现役）。

用法：
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_lightning_salvage_logs.py
  ... --json match_results/.../salvage_logs.json --md-out docs/...
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

LIGHT_COST = 90
LIGHT_CD = 35
PROG_ROOT = REPO / "training_history" / "progress"

# 数据集：名字 -> (日志目录, progress tag, 可能的 progress 目录前缀列表)
#   qmlp 那批 progress 目录统一叫 `res_<stamp>`（tag 写进了文件名：`az_progress_seed*_qmlplam02_p*`）。
DATASETS: dict[str, dict] = {
    "lightning_k λ=1.0 (lk100)": dict(
        logdir="match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk100",
        tag="lk100",
        prog_dirs=["lk100_20261113_183017", "lk100_20261113_223805"],
    ),
    "lightning_k λ=0.5 (lk050)": dict(
        logdir="match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk050",
        tag="lk050",
        prog_dirs=["lk050_20261113_183017", "lk050_20261113_223805"],
    ),
    "qmlp_leaf λ=0.2 (lam02)": dict(
        logdir="match_results/qmlp_leaf_ab_20261115/lam02/res",
        tag="qmlplam02",
        prog_dirs=["res_20261115_020105"],
    ),
}

RE_RESULT = re.compile(
    r"RESULT\s+seed=(\d+)\s+p0=(\S+)\s+p1=(\S+)\s+winner=(\S+)\s+(?:winner_side=(\S+)\s+)?"
    r"verdict=(\S+)\s+engine_winner=(\S+)\s+rounds=(\d+)\s+terminal=(\S+)\s+"
    r"base_hp=(\d+),(\d+)\s+coins=(\d+),(\d+)")
RE_PROG = re.compile(
    r"^round=(\d+)\s+HP0=(\d+)\s+HP1=(\d+)\s+G0=(\d+)\s+G1=(\d+)\s+"
    r"P0=\[(.*?)\]\s+P1=\[(.*?)\]\s*$")
RE_OP = re.compile(r"([A-Z_]+)\(([^)]*)\)")

K_LIST = (0, 2, 4, 8)   # k=0 = **同一回合**内既拆塔又放闪电（最紧的「拆塔退币凑够 90」链）


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
        30: 2.042, 60: 2.000, 120: 1.980}


def t_ci(xs: list[float]):
    xs = [float(x) for x in xs if x == x and abs(x) != float("inf")]
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 4
    mean = S.mean(xs)
    if n < 2:
        return (mean, float("nan"), float("nan"), float("nan"))
    se = S.stdev(xs) / math.sqrt(n)
    df = n - 1
    keys = sorted(_T95)
    tv = _T95[keys[-1]]
    for a, b in zip(keys, keys[1:]):
        if a <= df <= b:
            tv = _T95[a] + (_T95[b] - _T95[a]) * (df - a) / (b - a)
            break
    return (mean, se, mean - tv * se, mean + tv * se)


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = S.mean(xs), S.mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def parse_result(log: Path) -> dict | None:
    for ln in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = RE_RESULT.search(ln)
        if m:
            return dict(seed=int(m.group(1)), winner_side=m.group(5), verdict=m.group(6),
                        rounds=int(m.group(8)), terminal=m.group(9),
                        hp=(int(m.group(10)), int(m.group(11))),
                        coins=(int(m.group(12)), int(m.group(13))))
    return None


def parse_progress(p: Path) -> dict | None:
    """-> {rounds:[(r, hp, coins, ops_per_seat)]}（逐回合，按 round 排序）。"""
    rows = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = RE_PROG.match(ln)
        if not m:
            continue
        r = int(m.group(1))
        hp = (int(m.group(2)), int(m.group(3)))
        coins = (int(m.group(4)), int(m.group(5)))
        ops = tuple(tuple(nm for nm, _arg in RE_OP.findall(m.group(g))) for g in (6, 7))
        rows.append((r, hp, coins, ops))
    if not rows:
        return None
    rows.sort(key=lambda x: x[0])
    # 去重（重跑 append 的情况）：同 round 取**最后**一条
    ded: dict[int, tuple] = {}
    for row in rows:
        ded[row[0]] = row
    return dict(rows=[ded[r] for r in sorted(ded)])


def find_progress(ds: dict, seed: int, side: int) -> list[Path]:
    tag = ds["tag"]
    name = f"az_progress_seed{seed}_{tag}_p{side}.txt"
    out = []
    for d in ds["prog_dirs"]:
        p = PROG_ROOT / d / name
        if p.is_file() and p.stat().st_size > 0:
            out.append(p)
    return out


def seat_metrics(rows: list[tuple], seat: int) -> dict:
    """一个座位（一局）的四个读数原料。"""
    n = len(rows)
    last_light = None
    n_cd0 = 0
    n_rich = 0                 # coins>=90（不管 cd）
    n_ready = 0                # cd==0 ∧ coins>=90
    n_ready_tight = 0          # cd==0 ∧ 80<=coins<90（差一枚金币的"临界"）
    down_rounds: list[int] = []
    down_poor: list[int] = []  # 拆塔时 coins<90（= 真的是"没钱才拆"）
    light_rounds: list[int] = []
    light_rich: list[int] = []  # 放闪电那一手 coins≥90 时是不是本来就有钱
    coins_trace: list[int] = []
    n_build = n_upgrade = n_hold = 0
    for (r, _hp, coins, ops) in rows:
        mine = ops[seat]
        c = coins[seat]
        cd = 0 if last_light is None else max(0, LIGHT_CD - (r - last_light))
        coins_trace.append(c)
        if not mine:
            n_hold += 1
        n_build += sum(1 for nm in mine if nm == "BUILD")
        n_upgrade += sum(1 for nm in mine if nm == "UPGRADE")
        if c >= LIGHT_COST:
            n_rich += 1
        if cd == 0:
            n_cd0 += 1
            if c >= LIGHT_COST:
                n_ready += 1
            elif c >= LIGHT_COST - 10:
                n_ready_tight += 1
        if "DOWNGRADE" in mine:
            down_rounds.append(r)
            if c < LIGHT_COST:
                down_poor.append(r)
        if "LIGHTNING" in mine:
            light_rounds.append(r)
            if c >= LIGHT_COST:
                light_rich.append(r)
            last_light = r
    # 时序：拆塔后 k 回合内放闪电（k=0 = 同一回合内既拆塔又放闪电）
    def _within(a: int, targets: list[int], k: int) -> bool:
        return any(a < t <= a + k for t in targets)

    seq = {}
    same_round = sum(1 for (r, _hp, _c, ops) in rows
                     if "DOWNGRADE" in ops[seat] and "LIGHTNING" in ops[seat])
    same_round_poor = sum(1 for (r, _hp, c, ops) in rows
                          if "DOWNGRADE" in ops[seat] and "LIGHTNING" in ops[seat]
                          and c[seat] < LIGHT_COST)
    seq["down_then_light_0"] = same_round
    seq["poordown_then_light_0"] = same_round_poor
    seq["light_after_down_0"] = same_round
    seq["light_after_poordown_0"] = same_round_poor
    for k in K_LIST:
        if k == 0:      # 同回合已单独算（上面）
            continue
        seq[f"down_then_light_{k}"] = sum(1 for a in down_rounds if _within(a, light_rounds, k))
        seq[f"poordown_then_light_{k}"] = sum(1 for a in down_poor if _within(a, light_rounds, k))
        # 反向：闪电前 k 回合内拆过塔
        seq[f"light_after_down_{k}"] = sum(
            1 for a in light_rounds if any(a - k <= d < a for d in down_rounds))
        seq[f"light_after_poordown_{k}"] = sum(
            1 for a in light_rounds if any(a - k <= d < a for d in down_poor))

    # 条件率（修正「拆塔基线率太高」的稀释）：以**回合**为单位
    #   P(本回合放闪电 | 前 k 回合拆过塔)  vs  P(本回合放闪电 | 前 k 回合没拆塔)  → lift
    #   ⚠️ lift 必须用**合并计数**算（不能逐局算比值再平均：分母小的局比值会炸）
    lift = {}
    for k in K_LIST:
        if k == 0:
            continue
        cond_num = cond_den = ctl_num = ctl_den = 0
        light_set = set(light_rounds)
        for (r, _hp, _c, ops) in rows:
            prev_down = any(r - k <= d < r for d in down_rounds)
            hit = 1 if r in light_set else 0
            if prev_down:
                cond_num += hit
                cond_den += 1
            else:
                ctl_num += hit
                ctl_den += 1
        lift[f"down_num_{k}"] = cond_num
        lift[f"down_den_{k}"] = cond_den
        lift[f"nodown_num_{k}"] = ctl_num
        lift[f"nodown_den_{k}"] = ctl_den

    # 「拆塔之后金币真的到过 90 吗」：没钱拆塔后 k 回合内 coins 峰值 ≥90 的比例
    reach = {}
    for k in (4, 8):
        n_reach = 0
        for a in down_poor:
            pk = max((coins_trace[t] for t in range(a + 1, min(a + k, n - 1) + 1)),
                     default=0)
            if pk >= LIGHT_COST:
                n_reach += 1
        reach[f"reach90_after_poordown_{k}"] = n_reach

    # ③（旧口径表的）反向比率已由 ③″ 修正；这里再给「ready 窗口」：连续 ready 回合的段数
    #   ⚠️ ① 数的是**回合**：若 A 只是把金币长期停在 90+（攒着不放），回合数会虚高，
    #      而"真正的机会"= 连续的 ready 段数。两个都给才诚实。
    win_lens = []
    cur = 0
    last_light = None
    for (r, _hp, coins, ops) in rows:
        cd = 0 if last_light is None else max(0, LIGHT_CD - (r - last_light))
        if cd == 0 and coins[seat] >= LIGHT_COST:
            cur += 1
        else:
            if cur:
                win_lens.append(cur)
            cur = 0
        if "LIGHTNING" in ops[seat]:
            last_light = r
    if cur:
        win_lens.append(cur)

    rr = max(1, n)
    return dict(
        rounds=n,
        n_cd0=n_cd0, n_rich=n_rich, n_ready=n_ready, n_ready_tight=n_ready_tight,
        ready_p100=100.0 * n_ready / rr,
        rich_p100=100.0 * n_rich / rr,
        rich_given_cd0=(100.0 * n_rich / n_cd0 if n_cd0 else float("nan")),
        ready_per_game=float(n_ready),
        downgrade=len(down_rounds), down_poor=len(down_poor),
        lightning=len(light_rounds), light_when_rich=len(light_rich),
        n_build=n_build, n_upgrade=n_upgrade, n_hold=n_hold,
        hold_pct=100.0 * n_hold / rr,
        down_per100=100.0 * len(down_rounds) / rr,
        light_per100=100.0 * len(light_rounds) / rr,
        coins_mean=S.mean(coins_trace) if coins_trace else float("nan"),
        coins_max=max(coins_trace) if coins_trace else 0,
        ready_windows=len(win_lens),
        ready_run_len=(S.mean(win_lens) if win_lens else 0.0),
        cast_per_window=(len(light_rounds) / len(win_lens) if win_lens else float("nan")),
        **seq, **lift, **reach,
    )


def analyse_dataset(name: str, ds: dict, seeds: list[int]) -> dict:
    A, B = [], []
    rows = []
    no_prog, mismatch = [], []
    for seed in seeds:
        for side in (0, 1):
            label = f"seed{seed}_p{side}"
            log = REPO / ds["logdir"] / f"{label}.log"
            if not log.is_file() or log.stat().st_size == 0:
                no_prog.append(label + "(no log)")
                continue
            res = parse_result(log)
            if not res or res["verdict"] != "engine":
                no_prog.append(label + f"(verdict={res and res['verdict']})")
                continue
            cands = find_progress(ds, seed, side)
            if not cands:
                no_prog.append(label + "(no progress)")
                continue
            # 对齐口径（2026-11-15 实测）：progress 的最后一行是**最后一回合开始**的局面，
            #   所以 `len(rows) == RESULT.rounds` 且 HP 末值差 ≤2（最后一回合可能还在掉血）。
            #   ⚠️ 不要用末行 coins 去对齐：日志 RESULT 的 coins 是**回合结算之后**（会含最后
            #   一回合的「蚂蚁到达 +10」），实测正好差 10，按它对齐会把一半局判成"不一致"。
            best, best_score = None, None
            for p in cands:
                prog = parse_progress(p)
                if not prog:
                    continue
                last = prog["rows"][-1]
                d_rounds = abs(len(prog["rows"]) - res["rounds"])
                d_hp = sum(abs(last[1][s] - res["hp"][s]) for s in (0, 1))
                score = (d_rounds, d_hp)
                if best_score is None or score < best_score:
                    best, best_score = prog, score
            if best is None:
                no_prog.append(label + "(progress unreadable)")
                continue
            last = best["rows"][-1]
            d_rounds = abs(len(best["rows"]) - res["rounds"])
            d_hp = sum(abs(last[1][s] - res["hp"][s]) for s in (0, 1))
            # 对齐判据只用**回合数**：progress 末行是「最后一回合开始」，HP 末值差几点是
            # 最后一回合还在掉血（正常）；回合数不等才是"不是同一次 attempt"。
            ok = (d_rounds == 0)
            if not ok:
                mismatch.append((label, f"rounds {len(best['rows'])}/{res['rounds']}",
                                 f"hp {last[1]} vs {res['hp']}"))
            a_metrics = seat_metrics(best["rows"], side)
            b_metrics = seat_metrics(best["rows"], 1 - side)
            A.append(a_metrics)
            B.append(b_metrics)
            rows.append(dict(seed=seed, side=side, label=label, rounds=res["rounds"],
                             prog_rounds=len(best["rows"]),
                             a_hp=res["hp"][side], b_hp=res["hp"][1 - side],
                             a_win=(res["winner_side"] == f"p{side}"),
                             coins_ok=ok,
                             A=a_metrics, B=b_metrics))
    return dict(name=name, rows=rows, A=A, B=B, no_prog=no_prog, mismatch=mismatch)


def mean_of(arm: list[dict], key: str) -> float:
    xs = [x[key] for x in arm if x[key] == x[key]]
    return S.mean(xs) if xs else float("nan")


def tot_of(arm: list[dict], key: str) -> float:
    return float(sum(x[key] for x in arm))


def line(s: str, out: list[str]) -> None:
    print(s, flush=True)
    out.append(s)


def report(res: dict, out: list[str]) -> dict:
    A, B = res["A"], res["B"]
    n = len(A)
    line("", out)
    line(f"################ {res['name']}  （有效局 {n}，A/B 各 {n} 行）", out)
    if res["no_prog"]:
        line(f"  ⚠️ 缺失/跳过：{', '.join(res['no_prog'])}", out)
    if res["mismatch"]:
        line("  ⚠️ progress 与 RESULT 对不齐（回合数/HP 末值）：", out)
        for lab, pc, rc in res["mismatch"][:8]:
            line(f"      {lab}: progress {pc} vs RESULT {rc}", out)
    # ── ① 够放闪电的回合数 ──
    line("", out)
    line("① 够放闪电的回合数（cd==0 ∧ coins≥90）", out)
    line(f"  {'臂':<8}{'回合/局':>9}{'cd0回合':>9}{'coins≥90':>10}{'**ready**':>10}"
         f"{'ready/100':>11}{'临界(80-89)':>12}{'coins均值':>10}{'coins峰':>8}", out)
    keys1 = ("rounds", "n_cd0", "n_rich", "n_ready", "ready_p100", "n_ready_tight",
             "coins_mean", "coins_max")
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        line(f"  {tag:<8}{mean_of(arm, 'rounds'):>9.0f}{mean_of(arm, 'n_cd0'):>9.1f}"
             f"{mean_of(arm, 'n_rich'):>10.1f}{mean_of(arm, 'n_ready'):>10.2f}"
             f"{mean_of(arm, 'ready_p100'):>11.2f}{mean_of(arm, 'n_ready_tight'):>12.2f}"
             f"{mean_of(arm, 'coins_mean'):>10.1f}{mean_of(arm, 'coins_max'):>8.0f}", out)
    d_ready = mean_of(A, "n_ready") - mean_of(B, "n_ready")
    d_p100 = mean_of(A, "ready_p100") - mean_of(B, "ready_p100")
    paired = [r["A"]["n_ready"] - r["B"]["n_ready"] for r in res["rows"]]
    m, _se, lo, hi = t_ci(paired)
    line(f"  Δ(A−B): ready/局 {d_ready:+.2f}（配对 {m:+.2f}，t95 [{lo:+.2f},{hi:+.2f}]，"
         f"n={len(paired)}）；ready/100 {d_p100:+.2f}", out)
    tot_a, tot_b = tot_of(A, "n_ready"), tot_of(B, "n_ready")
    rounds_a, rounds_b = tot_of(A, "rounds"), tot_of(B, "rounds")
    wa, ha = wilson(int(tot_a), int(rounds_a))
    wb, hb = wilson(int(tot_b), int(rounds_b))
    line(f"  率（所有回合合并）：A {100.0 * tot_a / rounds_a:.2f}% [{100 * wa:.2f},{100 * ha:.2f}]"
         f" vs B {100.0 * tot_b / rounds_b:.2f}% [{100 * wb:.2f},{100 * hb:.2f}]", out)
    line(f"  P(coins≥90 | cd==0)：（" + "；".join(
        f"{tag} {mean_of(arm, 'rich_given_cd0'):.2f}%" for arm, tag in ((A, "A"), (B, "B"))) + "）", out)
    line("  ①′ 「可放闪电窗口」= 连续 ready 回合的**段数**（去掉「攒着钱连续 ready」的虚高）：" + "；".join(
        f"{tag} {mean_of(arm, 'ready_windows'):.2f} 段/局（均长 {mean_of(arm, 'ready_run_len'):.2f} 回合，"
        f"每段放 {mean_of(arm, 'cast_per_window'):.2f} 次）"
        for arm, tag in ((A, "A"), (B, "B"))), out)
    for key, nm in (("ready_windows", "窗口段/局"), ("ready_run_len", "段均长"),
                    ("cast_per_window", "每段放闪电")):
        xs = [r["A"][key] - r["B"][key] for r in res["rows"]]
        m2, _s2, l2, h2 = t_ci(xs)
        line(f"    Δ(A−B) {nm} 配对 {m2:+.2f}  t95 [{l2:+.2f},{h2:+.2f}]", out)

    # ── ③ 拆塔→随后放闪电 ──
    line("", out)
    line("③ 拆塔 → 随后放闪电（时序对）", out)
    line("  (a) 以「拆过塔的回合」为分母：其中有多少在 k 回合内（k=0 = 同一回合）我方也放了闪电", out)
    line(f"  {'臂':<8}{'拆塔/局':>9}{'没钱拆塔/局':>12}{'闪电/局':>9}"
         f"{'拆→闪 k=0':>12}{'k=2':>8}{'k=4':>8}{'k=8':>8}", out)
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        down = tot_of(arm, "downgrade")
        def pct(key, denom):
            return 100.0 * tot_of(arm, key) / denom if denom else float("nan")
        line(f"  {tag:<8}{mean_of(arm, 'downgrade'):>9.1f}{mean_of(arm, 'down_poor'):>12.1f}"
             f"{mean_of(arm, 'lightning'):>9.1f}"
             f"{pct('down_then_light_0', down):>12.1f}{pct('down_then_light_2', down):>8.1f}"
             f"{pct('down_then_light_4', down):>8.1f}{pct('down_then_light_8', down):>8.1f}", out)
    line("  (b) 只算「没钱时拆塔」（coins<90）的回合 —— 这一列才是「拆塔退币凑够 90」的链", out)
    line(f"  {'臂':<8}{'没钱拆塔/局':>12}{'占比 k=0':>10}{'k=2':>8}{'k=4':>8}{'k=8':>8}", out)
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        pdown = tot_of(arm, "down_poor")
        def pctp(key):
            return 100.0 * tot_of(arm, key) / pdown if pdown else float("nan")
        line(f"  {tag:<8}{mean_of(arm, 'down_poor'):>12.1f}{pctp('poordown_then_light_0'):>10.2f}"
             f"{pctp('poordown_then_light_2'):>8.2f}{pctp('poordown_then_light_4'):>8.2f}"
             f"{pctp('poordown_then_light_8'):>8.2f}", out)
    line("  (c) 反向：以「放了闪电的回合」为分母，之前 k 回合内是否拆过塔", out)
    line(f"  {'臂':<8}{'闪电/局':>9}{'前有拆塔 k=0':>14}{'k=4':>8}{'k=8':>8}"
         f"{'前有没钱拆塔 k=0':>18}{'k=4':>8}{'k=8':>8}", out)
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        lig = tot_of(arm, "lightning")
        def pct(key, denom=lig):
            return 100.0 * tot_of(arm, key) / denom if denom else float("nan")
        line(f"  {tag:<8}{mean_of(arm, 'lightning'):>9.1f}{pct('light_after_down_0'):>14.1f}"
             f"{pct('light_after_down_4'):>8.1f}{pct('light_after_down_8'):>8.1f}"
             f"{pct('light_after_poordown_0'):>18.1f}{pct('light_after_poordown_4'):>8.1f}"
             f"{pct('light_after_poordown_8'):>8.1f}", out)

    # ── ③′ 条件率（去掉拆塔基线率太高的稀释）+ 拆塔后真的到 90 了吗 ──
    line("", out)
    line("③′ 条件率与「拆完真的凑到 90」", out)
    line(f"  {'臂':<8}{'P(闪|前4拆过)':>15}{'P(闪|前4没拆)':>15}{'lift':>7}"
         f"{'P(闪|前8拆过)':>15}{'P(闪|前8没拆)':>15}{'lift':>7}"
         f"{'拆后8内到90':>12}", out)
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        pdown = tot_of(arm, "down_poor")
        reach = 100.0 * tot_of(arm, "reach90_after_poordown_8") / pdown if pdown else float("nan")

        def cond(k):
            dn, dd = tot_of(arm, f"down_num_{k}"), tot_of(arm, f"down_den_{k}")
            nn, nd = tot_of(arm, f"nodown_num_{k}"), tot_of(arm, f"nodown_den_{k}")
            pc = dn / dd if dd else float("nan")
            pn = nn / nd if nd else float("nan")
            li = (pc / pn) if (pn == pn and pn > 0) else float("nan")
            return pc, pn, li

        c4, n4, l4 = cond(4)
        c8, n8, l8 = cond(8)
        line(f"  {tag:<8}{100 * c4:>15.2f}{100 * n4:>15.2f}{l4:>7.2f}"
             f"{100 * c8:>15.2f}{100 * n8:>15.2f}{l8:>7.2f}{reach:>12.1f}", out)
    line("  lift = P(闪|近期拆过塔) / P(闪|近期没拆塔)；>1 = 拆塔之后更容易放闪电。"
         "最后一列传的是「没钱拆塔后 8 回合内金币摸到过 ≥90」的占比", out)

    # ── ③″ 「拆→闪 k=8」的**基线校正**：A 的闪电总率本来就高，独立假设下这个比例会自动升高 ──
    line("", out)
    line("③″ 把「拆→闪」除掉闪电总率（独立假设基线 = 1−(1−p)^k，p = 闪电/回合）", out)
    line(f"  {'臂':<8}{'闪电/回合p':>11}{'k=4 实测':>9}{'k=4 独立':>9}{'超额×':>7}"
         f"{'k=8 实测':>9}{'k=8 独立':>9}{'超额×':>7}", out)
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        rounds = tot_of(arm, "rounds")
        lig = tot_of(arm, "lightning")
        down = tot_of(arm, "downgrade")
        p = lig / rounds if rounds else float("nan")
        cells = []
        for k in (4, 8):
            obs = 100.0 * tot_of(arm, f"down_then_light_{k}") / down if down else float("nan")
            exp = 100.0 * (1.0 - (1.0 - p) ** k)
            cells += [obs, exp, (obs / exp if exp else float("nan"))]
        line(f"  {tag:<8}{100 * p:>11.3f}{cells[0]:>9.2f}{cells[1]:>9.2f}{cells[2]:>7.2f}"
             f"{cells[3]:>9.2f}{cells[4]:>9.2f}{cells[5]:>7.2f}", out)
    line("  超额× = 实测 / 独立基线；**A 与 B 的超额×接近 ⇒ 「拆→闪」的耦合强度没变**，"
         "k=8 的原始差只是闪电总率变高的副产物", out)

    # ── ④ 拆塔/局 vs 闪电/局 ──
    line("", out)
    line("④ 拆塔/局 vs 闪电/局（+ 逐局相关）", out)
    out4 = {}
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        downs = [x["downgrade"] for x in arm]
        lights = [x["lightning"] for x in arm]
        r = pearson(downs, lights)
        out4[tag] = dict(down_mean=S.mean(downs), light_mean=S.mean(lights),
                         down_tot=sum(downs), light_tot=sum(lights), pearson=r)
        line(f"  {tag:<8} 拆塔/局 {S.mean(downs):.2f}（合计 {sum(downs)}）"
             f"  闪电/局 {S.mean(lights):.2f}（合计 {sum(lights)}）"
             f"  Pearson(拆塔,闪电) = {r:+.3f}", out)
    pd_ = [r["A"]["downgrade"] - r["B"]["downgrade"] for r in res["rows"]]
    pl_ = [r["A"]["lightning"] - r["B"]["lightning"] for r in res["rows"]]
    for nm, xs in (("拆塔/局", pd_), ("闪电/局", pl_)):
        m, _se, lo, hi = t_ci(xs)
        line(f"  Δ(A−B) {nm} 配对 {m:+.2f}  t95 [{lo:+.2f},{hi:+.2f}]", out)
    # 拆塔当"钱不够"的比例：拆塔是否真在凑钱
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        d, p = tot_of(arm, "downgrade"), tot_of(arm, "down_poor")
        line(f"  {tag:<8} 拆塔中「coins<90」占比 {100.0 * p / d:.1f}%（{int(p)}/{int(d)}）", out)
    # 「钱从哪省下来的」：建塔/升级/持币
    line("", out)
    line("  侧写（解释 ① 的钱是哪来的）：", out)
    line(f"  {'臂':<8}{'建塔/局':>9}{'升级/局':>9}{'持币回合%':>11}{'coins均值':>10}", out)
    for arm, tag in ((A, "A(挑战)"), (B, "B(现役)")):
        line(f"  {tag:<8}{mean_of(arm, 'n_build'):>9.1f}{mean_of(arm, 'n_upgrade'):>9.1f}"
             f"{mean_of(arm, 'hold_pct'):>11.1f}{mean_of(arm, 'coins_mean'):>10.1f}", out)
    for nm, key in (("建塔/局", "n_build"), ("升级/局", "n_upgrade"), ("持币%", "hold_pct")):
        xs = [r["A"][key] - r["B"][key] for r in res["rows"]]
        m2, _s2, l2, h2 = t_ci(xs)
        line(f"  Δ(A−B) {nm} 配对 {m2:+.2f}  t95 [{l2:+.2f},{h2:+.2f}]", out)
    def seq_rates(arm: list[dict]) -> dict:
        d_all, d_poor, l_all = (tot_of(arm, "downgrade"), tot_of(arm, "down_poor"),
                                tot_of(arm, "lightning"))
        r = {}
        for k in K_LIST:
            r[f"down_then_light_{k}"] = (100.0 * tot_of(arm, f"down_then_light_{k}") / d_all
                                         if d_all else float("nan"))
            r[f"poordown_then_light_{k}"] = (
                100.0 * tot_of(arm, f"poordown_then_light_{k}") / d_poor
                if d_poor else float("nan"))
            r[f"light_after_down_{k}"] = (100.0 * tot_of(arm, f"light_after_down_{k}") / l_all
                                          if l_all else float("nan"))
            r[f"light_after_poordown_{k}"] = (
                100.0 * tot_of(arm, f"light_after_poordown_{k}") / l_all
                if l_all else float("nan"))
        r["_denoms"] = dict(downgrade=d_all, down_poor=d_poor, lightning=l_all)
        return r

    return dict(
        n=n,
        ready=dict(A=mean_of(A, "n_ready"), B=mean_of(B, "n_ready"),
                   A_p100=mean_of(A, "ready_p100"), B_p100=mean_of(B, "ready_p100"),
                   paired=m, t95=[lo, hi],
                   A_rate=100.0 * tot_a / rounds_a, B_rate=100.0 * tot_b / rounds_b),
        seq=dict(A=seq_rates(A), B=seq_rates(B)),
        per_game=out4,
        rows=[{k: v for k, v in r.items() if k not in ("A", "B")} | {"A": r["A"], "B": r["B"]}
              for r in res["rows"]],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-115")
    ap.add_argument("--only", default="", help="只跑某个数据集（子串匹配）")
    ap.add_argument("--json", default="")
    ap.add_argument("--md-out", default="")
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    out: list[str] = []
    line("=" * 100, out)
    line("「奖励闪电 ⇒ 拆塔凑钱放闪电？」日志侧读数（只读已有数据；不跑对局）", out)
    line(f"seeds {seeds[0]}..{seeds[-1]}；A = 挑战臂（奖励闪电），B = 现役；每 seed 2 局（A 各占一个座位）", out)
    line("闪电：价 90 金 / cd 35 回合；cd 由 progress 的 LIGHTNING op 重建"
         "（cast 后 35 回合满血恢复，与引擎 `update_items` 一致）", out)
    line("=" * 100, out)
    all_json = {}
    for name, ds in DATASETS.items():
        if a.only and a.only not in name:
            continue
        res = analyse_dataset(name, ds, seeds)
        all_json[name] = report(res, out)
    if a.json:
        p = Path(a.json)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(all_json, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[json] {p}")
    if a.md_out:
        p = Path(a.md_out)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(out) + "\n", encoding="utf-8")
        print("[md] " + str(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
