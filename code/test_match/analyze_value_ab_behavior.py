#!/usr/bin/env python
"""值网 A/B（`_value_ab_*.sh` → `ab_search_modes --paired-sides`）的**胜率 + 行为**分析。

为什么另写：`analyze_value_ab.py` 只算胜率/血量；`analyze_coin_kill_combo_ab.py` 虽然行为很全，但它要
`training_history/progress/az_progress_*.txt`（逐回合 HP/金币）。本脚本**只吃对数日志本身**
（`--trace-ops` 的逐回合操作行 + `towers=`/`ants=` 行 + 收尾 `RESULT` 行），所以在 progress 文件没写出来
的时候也能出全套行为读数（2026-11-12：`_v1ab` 那轮 progress 文件是 0 字节，正好靠它）。

口径（**座位约定**）：文件名 `seed<seed>_p<side>.log` 里的 `side` = **A 臂（挑战臂）** 的座位。
A 胜 ⇔ RESULT 的 `winner_side == p<side>`；Δhp = hp[A] − hp[B]。A 胜率 >50% 或 Δhp > 0 ⇒ 挑战臂更好。

读的日志行（全部来自 `match_via_sdk.py --trace-ops`）：
    RESULT seed=100 p0=.. p1=.. winner=.. winner_side=p1 verdict=engine rounds=339 terminal=True
           base_hp=0,1 coins=107,25 illegal=0
      [round 7] p0(az_bridge_ai) 原文='...' -> [Operation(op_type=<OperationType.BUILD_TOWER: 11>, ...)]
      [round 7] towers=[(id, player, x, y, type, hp), ...]
      [round 7] ants=[(id, player, x, y, hp, kind, age), ...]

逐回合指标：
  · 操作：BUILD(11)/UPGRADE(12)/DOWNGRADE(13)/LIGHTNING(21)/EMP(22)/DEFLECTOR(23)/EVASION(24)/
    UP_SPEED(31)/UP_ANT(32)，以及 HOLD%（该回合没有任何 op 的占比）；
  · 塔数（`towers=` 逐回合均值/最大）；
  · 击杀**估计**（口径见 `kills_est`：消失 − 老死 − 抵达基地，抵达用「消失时离我方基地 ≤1 格」近似，
    因为日志里没有逐回合基地血）；
  · 基地血末值（RESULT 的 base_hp）+ 崩速 =（50 − 末值）/ 回合数。

用法（git-bash / pwsh 均可）：
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_value_ab_behavior.py \
        --dir match_results/value_v1_vs_incumbent_ab_20261111 --seeds 100-107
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
for _p in (REPO / "Ant-Game", REPO / "code", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from SDK.utils.constants import PLAYER_BASES          # noqa: E402
from SDK.utils.geometry import hex_distance           # noqa: E402

HP0 = 50.0
OPNAME = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHTNING", 22: "EMP",
          23: "DEFLECTOR", 24: "EVASION", 31: "UP_SPEED", 32: "UP_ANT"}
VALID_VERDICT = "engine"

RE_RESULT = re.compile(
    r"RESULT\s+seed=(\d+)\s+p0=(\S+)\s+p1=(\S+)\s+winner=(\S+)\s+(?:winner_side=(\S+)\s+)?"
    r"verdict=(\S+)\s+engine_winner=(\S+)\s+rounds=(\d+)\s+terminal=(\S+)\s+"
    r"base_hp=(\d+),(\d+)\s+coins=(\d+),(\d+)")
RE_OPS = re.compile(r"\[round (\d+)\] p(\d)\(\S*\) .*-> \[(.*)\]$")
RE_OPTYPE = re.compile(r"<OperationType\.(\w+):\s*(\d+)>")
RE_TOW = re.compile(r"\[round (\d+)\] towers=\[(.*)\]")
RE_TOW_ITEM = re.compile(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+)\)")
RE_ANTS = re.compile(r"\[round (\d+)\] ants=\[(.*)\]")
RE_ANT = re.compile(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+),\s*(\d+)")

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
        30: 2.042, 60: 2.000, 120: 1.980}


def t_ci(xs: list[float]) -> tuple[float, float, float, float]:
    """(mean, se, lo95, hi95)；n<2 时 CI 为 nan。"""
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


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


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


def parse_log(p: Path) -> dict:
    """把一局日志读成 {result, ops[pl][name], towers[round][pl], ants[round]}。"""
    g: dict = {"result": None, "ops": {0: collections.Counter(), 1: collections.Counter()},
               "hold": {0: 0, 1: 0}, "rounds_seen": {0: 0, 1: 0},
               "towers": {}, "ants": {}, "illegal": 0}
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if "ILLEGAL" in ln:
            g["illegal"] += 1
        m = RE_RESULT.search(ln)
        if m:
            g["result"] = dict(seed=int(m.group(1)), p0=m.group(2), p1=m.group(3),
                               winner=m.group(4), winner_side=m.group(5),
                               verdict=m.group(6), rounds=int(m.group(8)),
                               terminal=m.group(9),
                               hp=(int(m.group(10)), int(m.group(11))),
                               coins=(int(m.group(12)), int(m.group(13))))
            continue
        m = RE_OPS.search(ln)
        if m:
            pl = int(m.group(2))
            # ⚠️ 操作名是 `BUILD_TOWER / DOWNGRADE_TOWER / LIGHTNING_STORM …`，按**数字码**归一到
            #    11/12/13/21/22/23/24/31/32，再映射成 OPNAME 里的短名（否则 "BUILD" 永远数不到）
            names = [OPNAME.get(int(t), f"OP{t}") for _nm, t in RE_OPTYPE.findall(m.group(3))]
            g["rounds_seen"][pl] += 1
            if not names:
                g["hold"][pl] += 1
            for n in names:
                g["ops"][pl][n] += 1
            continue
        m = RE_TOW.search(ln)
        if m:
            items = RE_TOW_ITEM.findall(m.group(2))
            g["towers"][int(m.group(1))] = (
                sum(1 for it in items if int(it[1]) == 0),
                sum(1 for it in items if int(it[1]) == 1))
            continue
        m = RE_ANTS.search(ln)
        if m:
            g["ants"][int(m.group(1))] = [
                dict(id=int(i), pl=int(pl), x=int(x), y=int(y), hp=int(h), kind=int(k), age=int(a))
                for (i, pl, x, y, h, k, a) in RE_ANT.findall(m.group(2))]
    return g


def kills_est(g: dict) -> dict[int, int]:
    """击杀**估计**：`消失 − 老死(工蚁 age≥65) − 抵达基地`。

    ⚠️ 日志里没有逐回合基地血，所以"抵达"用近似判据：消失时该蚁距**它进攻方目标基地**
    （即敌方基地 = 我方基地）≤1 格。判据偏保守（真抵达但死在 1 格外会算成击杀）。
    """
    kills = {0: 0, 1: 0}
    for r in sorted(g["ants"]):
        if (r + 1) not in g["ants"]:
            continue
        for pl in (0, 1):
            en = 1 - pl
            before = {a["id"]: a for a in g["ants"][r] if a["pl"] == en}
            after = {a["id"] for a in g["ants"][r + 1] if a["pl"] == en}
            base = PLAYER_BASES[pl]          # 敌方（en）进攻的目标基地
            for i, a in before.items():
                if i in after:
                    continue
                if a["kind"] == 0 and a["age"] >= 65:
                    continue                  # 老死
                if hex_distance(a["x"], a["y"], base[0], base[1]) <= 1:
                    continue                  # 抵达基地（近似）
                kills[pl] += 1
    return kills


def per_arm(g: dict, seat: int) -> dict:
    """一个臂（座位 = seat）的行为读数。"""
    n_rounds = max(1, g["rounds_seen"][seat])
    ops = g["ops"][seat]
    holds = g["hold"][seat]
    tow = [v[seat] for _r, v in sorted(g["towers"].items())]
    kills = kills_est(g)
    res = g["result"] or {}
    hp = (res.get("hp") or (0, 0))[seat]
    rounds = max(1, res.get("rounds") or 1)
    return dict(
        rounds=n_rounds,
        build=ops.get("BUILD", 0), upgrade=ops.get("UPGRADE", 0),
        downgrade=ops.get("DOWNGRADE", 0), lightning=ops.get("LIGHTNING", 0),
        emp=ops.get("EMP", 0), deflector=ops.get("DEFLECTOR", 0),
        evasion=ops.get("EVASION", 0), up_speed=ops.get("UP_SPEED", 0),
        up_ant=ops.get("UP_ANT", 0), hold=holds,
        build_p100=100.0 * ops.get("BUILD", 0) / n_rounds,
        upgrade_p100=100.0 * ops.get("UPGRADE", 0) / n_rounds,
        downgrade_p100=100.0 * ops.get("DOWNGRADE", 0) / n_rounds,
        lightning_p100=100.0 * ops.get("LIGHTNING", 0) / n_rounds,
        hold_pct=100.0 * holds / n_rounds,
        towers_mean=(S.mean(tow) if tow else float("nan")),
        towers_max=(max(tow) if tow else float("nan")),
        kills=kills[seat],
        hp_final=hp,
        decline=(HP0 - hp) / rounds,
        ops=dict(ops),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seeds", default="100-107")
    ap.add_argument("--json", default="")
    ap.add_argument("--md-out", default="", help="把汇总表以 markdown 落盘（给文档用）")
    a = ap.parse_args()
    d = Path(a.dir)
    d = d if d.is_absolute() else REPO / d
    seeds = parse_seeds(a.seeds)

    rows: list[dict] = []
    invalid: list[tuple[str, str]] = []
    missing: list[str] = []
    agg: dict[str, list[dict]] = {"A": [], "B": []}
    for seed in seeds:
        for side in (0, 1):
            label = f"seed{seed}_p{side}"
            log = d / f"{label}.log"
            if not log.is_file() or log.stat().st_size == 0:
                missing.append(label)
                continue
            g = parse_log(log)
            res = g["result"]
            if not res or res["verdict"] != VALID_VERDICT:
                invalid.append((label, str(res and res["verdict"])))
                continue
            a_seat = side
            ws = res["winner_side"]
            a_won = (ws == f"p{a_seat}")
            hp = res["hp"]
            rows.append(dict(seed=seed, side=side, label=label, a_seat=a_seat,
                             winner_side=ws, rounds=res["rounds"],
                             a_won=a_won, a_hp=hp[a_seat], b_hp=hp[1 - a_seat],
                             dhp=hp[a_seat] - hp[1 - a_seat]))
            agg["A"].append(per_arm(g, a_seat))
            agg["B"].append(per_arm(g, 1 - a_seat))

    n = len(rows)
    wins = sum(1 for r in rows if r["a_won"])
    w_lo, w_hi = wilson(wins, n)
    by_seed: dict[int, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    paired = [S.mean([x["dhp"] for x in by_seed[s]]) for s in seeds if len(by_seed.get(s, [])) == 2]
    dhp_m, _dhp_se, dhp_lo, dhp_hi = t_ci(paired)

    def mean_of(arm: str, key: str) -> float:
        xs = [x[key] for x in agg[arm] if x[key] == x[key]]
        return S.mean(xs) if xs else float("nan")

    def tot_of(arm: str, key: str) -> float:
        return float(sum(x[key] for x in agg[arm]))

    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    say(f"=== 值网 A/B（{d.name}）seeds {seeds[0]}..{seeds[-1]} × 2 座位 ================")
    say("座位：A = 挑战臂（--flat-env，文件名 `_p<side>` 就是 A 的座位），B = 现役（--mcts-env）")
    say("判据：A 胜率 >50% 或 Δhp(A−B) > 0 ⇒ 挑战臂更好")
    say("")
    say("—— 1) 胜率（有效局 = verdict=engine）与配对 Δhp ——")
    say(f"  n={n}/{len(seeds) * 2}  {wins}W-{n - wins}L  A 胜率 {wins / n * 100 if n else float('nan'):.1f}%"
        f"  Wilson95 [{w_lo:.3f},{w_hi:.3f}]" if n else "  n=0")
    say(f"  Δhp 配对 mean {dhp_m:+.1f}  t95 [{dhp_lo:+.1f},{dhp_hi:+.1f}]  n_pairs={len(paired)}")
    if rows:
        say("  逐局 Δhp(A−B)：" + "  ".join(f"{x['label']}:{x['dhp']:+d}" for x in rows))
    if invalid:
        say(f"  无效局：{', '.join(f'{l}({v})' for l, v in invalid)}")
    if missing:
        say(f"  缺日志：{', '.join(missing)}")

    say("")
    say("—— 2) 行为对比（每 100 回合口径；括号内是 A−B 差）——")
    hdr = (f"  {'臂':<6}{'建塔/100':>10}{'拆塔/100':>10}{'升级/100':>10}{'闪电/100':>10}"
           f"{'HOLD%':>8}{'塔数':>7}{'击杀/局':>9}{'血末值':>8}{'崩速/回合':>11}{'回合':>7}")
    say(hdr)
    for arm, tag in (("A", "A(V₁)"), ("B", "B(现役)")):
        say(f"  {tag:<6}{mean_of(arm, 'build_p100'):>10.2f}{mean_of(arm, 'downgrade_p100'):>10.2f}"
            f"{mean_of(arm, 'upgrade_p100'):>10.2f}{mean_of(arm, 'lightning_p100'):>10.2f}"
            f"{mean_of(arm, 'hold_pct'):>8.1f}{mean_of(arm, 'towers_mean'):>7.2f}"
            f"{mean_of(arm, 'kills'):>9.1f}{mean_of(arm, 'hp_final'):>8.1f}"
            f"{mean_of(arm, 'decline'):>11.3f}{mean_of(arm, 'rounds'):>7.0f}")
    dA = {k: mean_of("A", k) for k in ("build_p100", "downgrade_p100", "upgrade_p100",
                                      "lightning_p100", "hold_pct", "towers_mean",
                                      "kills", "hp_final", "decline", "rounds")}
    dB = {k: mean_of("B", k) for k in dA}
    say(f"  {'Δ(A−B)':<6}" + "".join(f"{dA[k] - dB[k]:>+10.2f}" if k not in ("decline",)
                                    else f"{dA[k] - dB[k]:>+11.3f}" for k in
                                    ("build_p100", "downgrade_p100", "upgrade_p100",
                                     "lightning_p100", "hold_pct", "towers_mean", "kills",
                                     "hp_final", "decline", "rounds")))
    say("")
    say("  合计（整个批次，不除以回合）："
        f"建塔 A {tot_of('A', 'build'):.0f} vs B {tot_of('B', 'build'):.0f}；"
        f"拆塔 A {tot_of('A', 'downgrade'):.0f} vs B {tot_of('B', 'downgrade'):.0f}；"
        f"升级 A {tot_of('A', 'upgrade'):.0f} vs B {tot_of('B', 'upgrade'):.0f}；"
        f"闪电 A {tot_of('A', 'lightning'):.0f} vs B {tot_of('B', 'lightning'):.0f}；"
        f"EMP A {tot_of('A', 'emp'):.0f} vs B {tot_of('B', 'emp'):.0f}")
    say("  其它 op 合计：A " + json.dumps({k: tot_of("A", k) for k in
                                    ("deflector", "evasion", "up_speed", "up_ant")},
                                   ensure_ascii=False)
        + " / B " + json.dumps({k: tot_of("B", k) for k in
                               ("deflector", "evasion", "up_speed", "up_ant")}, ensure_ascii=False))
    say("")
    say("⚠️ 口径：击杀是**估计**（消失 − 老死 − 抵达基地，抵达用「消失时距目标基地 ≤1 格」近似，"
        "因为日志没有逐回合基地血）；A/B 用同一近似，横向可比。")

    out = dict(dir=str(d), seeds=seeds, n=n, wins=wins, losses=n - wins,
               rate=(wins / n if n else None), wilson=[w_lo, w_hi],
               dhp_mean=dhp_m, dhp_t95=[dhp_lo, dhp_hi], paired=paired,
               rows=rows, invalid=invalid, missing=missing,
               A={k: mean_of("A", k) for k in dA}, B={k: mean_of("B", k) for k in dA},
               totals={"A": {k: tot_of("A", k) for k in
                             ("build", "upgrade", "downgrade", "lightning", "emp")},
                       "B": {k: tot_of("B", k) for k in
                             ("build", "upgrade", "downgrade", "lightning", "emp")}},
               per_game_arms={"A": agg["A"], "B": agg["B"]})
    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else REPO / jp
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[json] {jp}")
    if a.md_out:
        mp = Path(a.md_out)
        mp = mp if mp.is_absolute() else REPO / mp
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[md] {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
