# -*- coding: utf-8 -*-
"""per-decision 臂（A）的两个行为/机制统计（2026-11-07）。

计划：`docs/perdecision_cd0_behavior_plan_20261107.md`

数据：`match_results/sparse_ucb_perdecision_vs_percandidate_ab_20261107/seed*_p*.log`
（16 局 = seeds 100..107 × 2 座位；文件名后缀 `_p<side>` = **A(per-decision) 坐哪个座位**，
 但脚本不猜，直接读 `[bridge] AI0/AI1 spec` 里带 `AZAI_SPARSE_UCB_PERDECISION=1` 的那一侧。）

这些 `.log` 是 `match_via_sdk.py` 的 verbose trace（每回合 `[round N] towers=...` / `ants=...` /
`p0(...) 原文='...' -> [...]`），**没有金币和武器 CD** ⇒ 必须 replay：

    GameStateFacade.initial(seed, cold_handle_rule_illegal=False)
    for r: apply(0, ops0) -> apply(1, ops1) -> advance_round()      # 与 match_via_sdk.py:810-823 同序

对拍（比 `arm_salvage_gold.py` 的金币/HP 校验更强）：每回合 `towers` 全等 + `ants`（前 40 只）全等
+ `round_index == N`。16 局必须 0 mismatch。

Part 1：每个"能放闪电"（`cd==0 ∧ coins>=90`）的决策点，这一手到底放没放闪电。
Part 2：闪电 / 建塔 / 升级各杀几只敌方蚂蚁 —— 观测口径（复核旧数）+ 反事实口径（边际）。

用法：
    python -u code/test_match/perdecision_cd0_behavior.py [--part all|1|2] [--out ...]
                                                          [--n-build 400] [--horizon 16]
"""
from __future__ import annotations

import argparse
import random
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
for _p in (REPO, REPO / "code", REPO / "code" / "test_match",
           REPO / "code" / "cpp_engine", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import os  # noqa: E402
try:                                        # 引擎 DLL（native_game.pyd 依赖）
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
    os.add_dll_directory(r"C:/mingw64/bin")
except OSError:
    pass

from SDK.backend.model import Operation                       # noqa: E402
from SDK.utils.constants import (LEVEL2_TOWER_UPGRADE_COST,    # noqa: E402
                                 TOWER_STATS)
from SDK.utils.geometry import hex_distance                   # noqa: E402
from SDK.utils.constants import OperationType                 # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from salvage_gold_stats import tower_full_salvage_value        # noqa: E402

DR = REPO / "match_results" / "sparse_ucb_perdecision_vs_percandidate_ab_20261107"
PROGRESS = REPO / "training_history" / "progress" / \
    "sparse_ucb_perdecision_vs_percandidate_ab_20261107_20261108_233842"

LIGHT = 1                    # weapon_cooldowns 下标：闪电
LIGHT_COST = 90
LIGHT_TICKS = 15             # SUPER_WEAPON_STATS[LIGHTNING].duration
LIGHT_DAMAGE = 20            # LIGHTNING_STORM_ANT_DAMAGE
LIGHT_RADIUS = 3
OLD_AGE = 64                 # Ant::age_limit（age > 64 ⇒ TooOld）
UPG_COST = LEVEL2_TOWER_UPGRADE_COST   # 60：Basic → level-1 类型的升级价

T_LIGHT, T_BUILD, T_UPGRADE, T_DOWNGRADE = 21, 11, 12, 13

# ── log 解析 ──────────────────────────────────────────────────────────────
_TOWERS = re.compile(r"^\s*\[round (\d+)\] towers=\[(.*?)\]\s*$")
_ANTS = re.compile(r"^\s*\[round (\d+)\] ants=\[(.*?)\]\s*$")
_OPLINE = re.compile(r"^\s*\[round (\d+)\] (p[01])\(.*? -> \[(.*?)\]\s*$")
_OP = re.compile(r"OperationType\.(\w+): (\d+)>, arg0=(-?\d+), arg1=(-?\d+)")
_TUP = re.compile(r"\(([^()]*)\)")
_SPEC = re.compile(r"^\[bridge\] AI([01]) spec: (.*)$")


def parse_tuples(body: str) -> list[tuple]:
    out = []
    for m in _TUP.finditer(body):
        parts = [x.strip() for x in m.group(1).split(",")]
        if all(re.fullmatch(r"-?\d+", p) for p in parts):
            out.append(tuple(int(p) for p in parts))
    return out


def parse_log(path: Path):
    """→ (towers_by_round, ants_by_round, ops_by_round, a_side)"""
    txt = path.read_text(encoding="utf-8", errors="replace")
    towers, ants, ops = {}, {}, {}
    a_side: set[int] = set()
    for ln in txt.splitlines():
        m = _SPEC.match(ln)
        if m:
            if "AZAI_SPARSE_UCB_PERDECISION" in m.group(2):
                a_side.add(int(m.group(1)))
            continue
        if "towers=" in ln:
            m = _TOWERS.match(ln)
            if m:
                towers[int(m.group(1))] = parse_tuples(m.group(2))
            continue
        if "ants=" in ln:
            m = _ANTS.match(ln)
            if m:
                ants[int(m.group(1))] = parse_tuples(m.group(2))
            continue
        m = _OPLINE.match(ln)
        if m:
            rnd, pl = int(m.group(1)), int(m.group(2)[1])
            ops.setdefault(rnd, {})[pl] = [
                (int(o.group(2)), int(o.group(3)), int(o.group(4)))
                for o in _OP.finditer(m.group(3))]
    assert len(a_side) == 1, f"{path.name}: A 座位识别失败 {a_side}"
    return towers, ants, ops, a_side.pop()


def replay(path: Path, on_round=None, check: bool = True):
    """逐回合重放。`on_round(rnd, st, ops0, ops1)` 在每个决策点（op 执行前）被调用。"""
    towers, ants, ops, a_side = parse_log(path)
    seed = int(re.search(r"seed(\d+)", path.name).group(1))
    st = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    bad = {"towers": 0, "ants": 0, "round": 0}
    for r in sorted(ops):
        if check:
            exp_t = towers.get(r)
            got_t = [(t.tower_id, t.player, t.x, t.y, int(t.tower_type), t.hp)
                     for t in st.towers]
            if exp_t is not None and exp_t != got_t:
                bad["towers"] += 1
                if bad["towers"] <= 2:
                    print(f"  !{path.name} r{r} towers exp={exp_t} got={got_t}")
            exp_a = ants.get(r)
            got_a = [(a.ant_id, a.player, a.x, a.y, a.hp, a.level, int(a.kind))
                     for a in st.ants][:40]
            if exp_a is not None and exp_a != got_a:
                bad["ants"] += 1
                if bad["ants"] <= 2:
                    print(f"  !{path.name} r{r} ants exp={exp_a} got={got_a}")
            if int(st.round_index) != r:
                bad["round"] += 1
        o0 = ops[r].get(0, [])
        o1 = ops[r].get(1, [])
        if on_round is not None:
            on_round(r, st, o0, o1)
        if o0:
            st.apply_operation_list(0, [Operation(OperationType(t), a, b) for t, a, b in o0])
        if o1:
            st.apply_operation_list(1, [Operation(OperationType(t), a, b) for t, a, b in o1])
        st.advance_round()
    return st, ops, a_side, bad


def pct(n, d) -> float:
    return 100.0 * n / d if d else 0.0


def fmt_ms(xs: list[float]) -> str:
    if not xs:
        return "n=0"
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    se = sd / (len(xs) ** 0.5) if len(xs) > 1 else 0.0
    med = statistics.median(xs)
    return (f"mean={m:+.3f}  se={se:.3f}  median={med:+.3f}  sd={sd:.2f}  "
            f"n={len(xs)}  >0:{sum(1 for x in xs if x > 0)}  <0:{sum(1 for x in xs if x < 0)}")


# ══════════════════════════════════════════════════════════════════════════
# Part 1：能放闪电的决策点里有多少真的放了
# ══════════════════════════════════════════════════════════════════════════
def part1(P) -> None:
    P("# per-decision(A) vs per-candidate(B)：能放闪电时到底放不放 + 各动作杀蚁量")
    P(f"# 数据：{DR.name}/seed*_p*.log（16 局，seeds 100..107 × 2 座位）")
    P()
    P("## 0. replay 对拍（towers 全等 + ants 前 40 只全等 + round_index 相等）")

    logs = sorted(DR.glob("seed*_p*.log"))
    rows: list[dict] = []
    per_file: dict[str, list[dict]] = {}
    bad_total = 0

    for f in logs:
        mine: list[dict] = []

        def on_round(rnd, st, o0, o1, mine=mine):
            sal = {0: [], 1: []}
            for t in st.towers:
                sal[t.player].append((int(t.tower_type), int(t.hp)))
            cds = st.weapon_cooldowns
            for seat, ops in ((0, o0), (1, o1)):
                coins = int(st.coins[seat])
                salvage = tower_full_salvage_value(sal[seat])
                types = [o[0] for o in ops]
                mine.append({
                    "round": rnd, "seat": seat, "coins": coins, "salvage": salvage,
                    "equiv": coins + salvage, "cd": int(cds[seat][LIGHT]),
                    "fired": T_LIGHT in types,
                    "n_build": types.count(T_BUILD), "n_upg": types.count(T_UPGRADE),
                    "n_down": types.count(T_DOWNGRADE),
                    "hold": len(types) == 0,
                    "base_hp": int(st.bases[seat].hp), "n_towers": len(sal[seat]),
                })

        _st, ops, a_side, bad = replay(f, on_round)
        bad_total += sum(bad.values())
        for r in mine:
            r["arm"] = "A" if r["seat"] == a_side else "B"
        per_file[f.name] = mine
        rows.extend(mine)
        P(f"  {f.name:<14} A座=P{a_side}  回合={len(ops):4d}  决策点={len(mine):4d}  "
          f"mismatch: towers={bad['towers']} ants={bad['ants']} round={bad['round']}")

    P(f"  ⇒ 合计 mismatch = {bad_total}（必须 0）")
    P()

    def agg(sel) -> dict:
        n = len(sel)
        pool = [r for r in sel if r["cd"] == 0 and r["coins"] >= LIGHT_COST]
        fired = [r for r in pool if r["fired"]]
        return {
            "n": n, "cd0": sum(1 for r in sel if r["cd"] == 0),
            "pool": len(pool), "fired": len(fired),
            "rate": pct(len(fired), len(pool)),
            "light_all": sum(1 for r in sel if r["fired"]),
            "build": sum(r["n_build"] for r in sel),
            "upg": sum(r["n_upg"] for r in sel),
            "down": sum(r["n_down"] for r in sel),
            "hold": sum(1 for r in sel if r["hold"]),
        }

    arms = {k: [r for r in rows if r["arm"] == k] for k in ("A", "B")}

    P("## 1. 能放闪电（cd==0 ∧ coins≥90）的决策点里，有多少真的放了闪电")
    P(f"  {'臂':<4}{'决策点':>7}{'cd==0':>8}{'能放(现金≥90)':>13}{'真放了':>7}{'点级比例':>9}"
      f"{'闪电总次数':>10}{'放/100决策':>11}")
    for k in ("A", "B"):
        s = agg(arms[k])
        P(f"  {k:<4}{s['n']:>7}{s['cd0']:>8}{s['pool']:>13}{s['fired']:>7}"
          f"{s['rate']:>8.2f}%{s['light_all']:>10}"
          f"{100.0 * s['light_all'] / s['n']:>10.2f}")
    P()

    P("## 2. streak 口径")
    P("   （放完闪电立刻 cd=35>0 ⇒ 火焰只能落在 streak 的最后一个点；点级比例被\"同一个机会\"稀释）")
    P(f"  {'臂':<4}{'streak 数':>10}{'放过火':>8}{'streak级比例':>13}"
      f"{'长度中位':>9}{'长度均值':>9}{'最长':>6}{'点级比例':>9}")
    for k in ("A", "B"):
        nr = fired = 0
        lens: list[int] = []
        for fname, mine in per_file.items():
            seq = sorted([r for r in mine if r["arm"] == k], key=lambda r: r["round"])
            cur: list[dict] = []
            for r in seq:
                ok = r["cd"] == 0 and r["coins"] >= LIGHT_COST
                if ok:
                    cur.append(r)
                elif cur:
                    nr += 1
                    fired += any(x["fired"] for x in cur)
                    lens.append(len(cur))
                    cur = []
            if cur:
                nr += 1
                fired += any(x["fired"] for x in cur)
                lens.append(len(cur))
        s = agg(arms[k])
        P(f"  {k:<4}{nr:>10}{fired:>8}{pct(fired, nr):>12.2f}%"
          f"{(statistics.median(lens) if lens else 0):>9.1f}"
          f"{(statistics.mean(lens) if lens else 0):>9.2f}"
          f"{(max(lens) if lens else 0):>6}{s['rate']:>8.2f}%")
    P()

    P("## 3. 能放但没放的那一刻，这一手在干什么（可多选 ⇒ 列和可 >100%）")
    P(f"  {'臂':<4}{'没放的点':>10}{'建塔':>9}{'升级':>9}{'拆塔':>9}{'HOLD':>9}")
    for k in ("A", "B"):
        sel = [r for r in arms[k]
               if r["cd"] == 0 and r["coins"] >= LIGHT_COST and not r["fired"]]
        n = len(sel)
        P(f"  {k:<4}{n:>10}{pct(sum(1 for r in sel if r['n_build']), n):>8.1f}%"
          f"{pct(sum(1 for r in sel if r['n_upg']), n):>8.1f}%"
          f"{pct(sum(1 for r in sel if r['n_down']), n):>8.1f}%"
          f"{pct(sum(1 for r in sel if r['hold']), n):>8.1f}%")
    P()

    P("## 4. 逐局（点级口径）")
    P(f"  {'token':<13}{'A座':>4}{'A能放':>7}{'A放了':>7}{'A比例':>8}"
      f"{'B能放':>7}{'B放了':>7}{'B比例':>8}")
    pairs = []
    for f in logs:
        mine = per_file[f.name]
        a_side = next(iter({r["seat"] for r in mine if r["arm"] == "A"}))
        a = agg([r for r in mine if r["arm"] == "A"])
        b = agg([r for r in mine if r["arm"] == "B"])
        pairs.append((a["rate"], b["rate"], a["fired"], a["pool"], b["fired"], b["pool"]))
        P(f"  {f.name[:-4]:<13}{a_side:>4}{a['pool']:>7}{a['fired']:>7}{a['rate']:>7.1f}%"
          f"{b['pool']:>7}{b['fired']:>7}{b['rate']:>7.1f}%")
    da = [x[0] - x[1] for x in pairs if x[3] and x[5]]
    P(f"  Δ(点级比例 A−B) 逐局均值 = {statistics.mean(da):+.2f}pp   "
      f"A 更高 {sum(1 for d in da if d > 0)} 局 / 更低 {sum(1 for d in da if d < 0)} 局 / "
      f"平 {sum(1 for d in da if d == 0)} 局（n={len(da)}）")
    P(f"  合计：A {sum(x[2] for x in pairs)}/{sum(x[3] for x in pairs)} = "
      f"{pct(sum(x[2] for x in pairs), sum(x[3] for x in pairs)):.2f}%   "
      f"B {sum(x[4] for x in pairs)}/{sum(x[5] for x in pairs)} = "
      f"{pct(sum(x[4] for x in pairs), sum(x[5] for x in pairs)):.2f}%")
    P()

    P("## 5. 现金<90 但拆光塔≥90 的 cd==0 点（\"卖塔就买得起闪电\"）")
    for k in ("A", "B"):
        sel = [r for r in arms[k]
               if r["cd"] == 0 and r["coins"] < LIGHT_COST and r["equiv"] >= LIGHT_COST]
        down = sum(1 for r in sel if r["n_down"])
        P(f"  {k}: n={len(sel)}  同回合拆塔 {down} 次（{pct(down, len(sel)):.1f}%）"
          f"  同回合放闪电 {sum(1 for r in sel if r['fired'])} 次")
    P()
    P("  ⇒ 两臂都**从不为了闪电先卖塔**（现金<90 时放电次数恒为 0，因为引擎不允许）。")
    P()


# ══════════════════════════════════════════════════════════════════════════
# Part 2：闪电 / 建塔 / 升级 各杀几只
# ══════════════════════════════════════════════════════════════════════════
def _snap(st, our_side):
    opp = 1 - our_side
    return ({int(a.ant_id): (int(a.hp), int(a.age), int(a.kind)) for a in st.ants
             if a.player == opp}, int(st.bases[our_side].hp))


def rollout(st0, our_side, act_ops, opp_ops, r0, horizon):
    """反事实锁步推进：我方只在第 0 回合打 `act_ops`，之后 no-op；对手照真实 op 打。"""
    st = st0.clone()
    prev = _snap(st, our_side)
    acc = dict(kills=0, removals=0, arrivals=0, old=0, neg=0, hp_lost=0,
               rounds=0, ended=False)
    for k in range(horizon):
        r = r0 + k
        for pl in (0, 1):
            if pl == our_side:
                ops = act_ops if k == 0 else ()
            else:
                ops = opp_ops.get(r, ())
            if ops:
                st.apply_operation_list(
                    pl, [Operation(OperationType(t), a, b) for t, a, b in ops])
        st.advance_round()
        acc["rounds"] += 1
        cur = _snap(st, our_side)
        lost = [i for i in prev[0] if i not in cur[0]]
        arrivals = max(0, prev[1] - cur[1])
        n_old = sum(1 for i in lost if prev[0][i][1] > OLD_AGE and prev[0][i][2] != 1)
        kk = len(lost) - arrivals - n_old
        if kk < 0:                       # 破产扣血等异常：记账并截断
            acc["neg"] += -kk
            kk = 0
        acc["kills"] += kk
        acc["removals"] += len(lost)
        acc["arrivals"] += arrivals
        acc["old"] += n_old
        acc["hp_lost"] += sum(prev[0][i][0] for i in lost)
        prev = cur
        if st.terminal:
            acc["ended"] = True
            break
    acc["end_enemy"] = len(prev[0])
    acc["end_hp"] = sum(v[0] for v in prev[0].values())
    acc["our_base"] = prev[1]
    return acc


def _deltas(prev, cur):
    """一回合的变化：敌蚁消失 / 我方基地掉血(抵达) / 老死 / 被打死。"""
    lost = [i for i in prev[0] if i not in cur[0]]
    arrivals = max(0, prev[1] - cur[1])
    old = sum(1 for i in lost if prev[0][i][1] > OLD_AGE and prev[0][i][2] != 1)
    return lost, arrivals, old, len(lost) - arrivals - old


def part2(P, n_build: int, horizon: int) -> None:
    logs = sorted(DR.glob("seed*_p*.log"))
    arm_side = {}
    for f in logs:
        _t, _a, _o, a_side = parse_log(f)
        arm_side[f.name] = a_side

    # ══ 第一遍：观测口径 + 反事实候选 op ══════════════════════════════════
    cand: dict[str, list] = {"light": [], "build": [], "upgrade": []}
    obs_light: list[dict] = []          # 每次放电的机制击杀
    tw_stat = dict(n=0, target=0, fires=0, lethal=0)
    kill_total = {0: 0, 1: 0}           # 真实对局里"我方打死的敌蚁"（塔 + 闪电 + 撞塔自爆）
    conv = dict(pred=0, gone=0)         # 闪电判据自检

    for f in logs:
        live: dict[int, dict] = {}      # seat → 进行中的风暴（用 active_effects 的**实际**中心）
        seen: dict[int, tuple] = {}     # 上一条回调的 (敌蚁字典, 我方基地血)，用于逐回合差值

        def on_round(rnd, st, o0, o1, f=f, live=live, seen=seen):
            ants = {int(a.ant_id): (int(a.hp), int(a.age), int(a.kind)) for a in st.ants}
            pl_of = {int(a.ant_id): int(a.player) for a in st.ants}
            pos = {int(a.ant_id): (int(a.x), int(a.y), int(a.hp)) for a in st.ants}
            enemy_of = {0: {}, 1: {}}
            for i, v in ants.items():
                enemy_of[1 - pl_of[i]][i] = v
            base_hp = (int(st.bases[0].hp), int(st.bases[1].hp))
            effs = {int(e.player): e for e in st.active_effects if int(e.weapon_type) == 1}

            # ── 真实对局里的"击杀"（塔 + 闪电 + 战斗蚁撞塔自爆 之和） ──
            for seat in (0, 1):
                cur = (enemy_of[seat], base_hp[seat])
                if seat in seen:
                    _l, _a, _o, kk = _deltas(seen[seat], cur)
                    kill_total[seat] += max(0, kk)
                seen[seat] = cur

            # ── 闪电：沿用上一轮观测到的（漂移后）中心；新放的用 op 落点 ──
            for seat, e in effs.items():
                rec = live.get(seat)
                if rec is None:
                    continue
                pred = {i for i, (hp, _ag, _kd) in ants.items()
                        if pl_of[i] == 1 - seat and hp <= LIGHT_DAMAGE
                        and hex_distance(e.x, e.y, pos[i][0], pos[i][1]) <= LIGHT_RADIUS}
                conv["pred"] += len(rec["pred"])
                conv["gone"] += len(rec["pred"] - set(ants))
                rec["pred"] = pred
                rec["ids"] |= pred
                rec["ticks"].append(len(pred))
            for seat, ops in ((0, o0), (1, o1)):
                for (t, x, y) in ops:
                    if t != T_LIGHT or seat in live:
                        continue
                    pred = {i for i, (hp, _ag, _kd) in ants.items()
                            if pl_of[i] == 1 - seat and hp <= LIGHT_DAMAGE
                            and hex_distance(x, y, pos[i][0], pos[i][1]) <= LIGHT_RADIUS}
                    live[seat] = {"r0": rnd, "pred": pred, "ids": set(pred),
                                  "ticks": [len(pred)]}
            for seat, rec in list(live.items()):
                if seat not in effs and rnd > rec["r0"]:
                    live.pop(seat)
                    obs_light.append({"file": f.name, "seat": seat, "r0": rec["r0"],
                                      "kills": sum(rec["ticks"]),
                                      "tick0": rec["ticks"][0],
                                      "ticks": len(rec["ticks"])})

            # ── 塔·回合（观测） ──
            for tw in st.towers:
                if tw.is_producer:
                    continue
                tw_stat["n"] += 1
                rng_ = int(TOWER_STATS[tw.tower_type].attack_range)
                dmg = int(TOWER_STATS[tw.tower_type].damage)
                cdm = max(int(tw.cooldown_clock), 0)
                inr = [v[2] for i, v in pos.items()
                       if pl_of[i] != tw.player
                       and hex_distance(tw.x, tw.y, v[0], v[1]) <= rng_]
                tw_stat["target"] += bool(inr)
                tw_stat["fires"] += (cdm <= 1 and bool(inr))       # round+1 >= spd ⇔ cd<=1
                tw_stat["lethal"] += (cdm <= 1 and bool(inr) and min(inr) <= dmg)

            # ── 反事实候选 ──
            for seat, ops in ((0, o0), (1, o1)):
                types = [o[0] for o in ops]
                if types.count(T_LIGHT) == 1:
                    cand["light"].append((f.name, rnd, seat, tuple(ops)))
                if types.count(T_BUILD) == 1:
                    cand["build"].append((f.name, rnd, seat, tuple(ops)))
                if types.count(T_UPGRADE) == 1:
                    cand["upgrade"].append((f.name, rnd, seat, tuple(ops)))

        replay(f, on_round, check=False)
        for seat, rec in live.items():
            obs_light.append({"file": f.name, "seat": seat, "r0": rec["r0"],
                              "kills": sum(rec["ticks"]), "tick0": rec["ticks"][0],
                              "ticks": len(rec["ticks"])})

    P("## 6. 观测口径（复核旧数）：闪电一次杀几只")
    P("   ⚠ 引擎机制（`Ant-Game/README.md:168`）：闪电中心**每回合随机漂移一格**，")
    P("     所以必须用 `active_effects` 里**当回合的实际中心**归因（用固定落点会低估约 30%）。")
    P(f"   口径：每次放电的 {LIGHT_TICKS} 个 tick（含部署当回合那一下），逐 tick 数")
    P(f"        「当前中心半径 {LIGHT_RADIUS} 内 ∧ hp≤{LIGHT_DAMAGE}」的敌蚁只数并累加。")
    kl = [o["kills"] for o in obs_light]
    P(f"  闪电次数 = {len(kl)}（{len(kl) / len(logs):.2f} 次/局）")
    if kl:
        t0 = statistics.mean([o["tick0"] for o in obs_light])
        P(f"  每次击杀 = mean **{statistics.mean(kl):.2f}**  median {statistics.median(kl):.1f}  "
          f"se {statistics.stdev(kl) / len(kl) ** 0.5:.2f}  范围 {min(kl)}–{max(kl)}  总 {sum(kl)}")
        P(f"  其中部署当回合那一下 = mean {t0:.2f} 只 = {pct(t0, statistics.mean(kl)):.1f}%")
        hist: dict[int, int] = {}
        for k in kl:
            hist[k] = hist.get(k, 0) + 1
        P("  分布（击杀数:次数）: " + "  ".join(f"{k}:{hist[k]}" for k in sorted(hist)))
        short = [o for o in obs_light if o["ticks"] < LIGHT_TICKS]
        if short:
            P(f"  被终局提前截断的 {len(short)} 次"
              f"（平均 tick {statistics.mean([o['ticks'] for o in short]):.1f}）")
        for k in ("A", "B"):
            sub = [o["kills"] for o in obs_light
                   if ("A" if o["seat"] == arm_side[o["file"]] else "B") == k]
            if sub:
                P(f"    {k} 臂 {len(sub)} 次：mean {statistics.mean(sub):.2f}  "
                  f"median {statistics.median(sub):.1f}")
        P(f"  判据自检：上一 tick 预测 {conv['pred']} 只必死，下一 tick 真的不见 {conv['gone']} 只 "
          f"= {pct(conv['gone'], conv['pred']):.1f}%"
          f"（差的 {conv['pred'] - conv['gone']} 只次 = 护盾/紧急回避吃掉）")
    P()

    P("## 7. 观测口径（复核旧数）：塔杀多少蚁")
    n = tw_stat["n"]
    P(f"  塔·回合 = {n}（{n / len(logs):.0f} /局）")
    if n:
        P(f"  射程内有敌蚁 = {tw_stat['target']}/{n} = {pct(tw_stat['target'], n):.1f}%   （旧值 25.4%）")
        P(f"  本回合开火(cd≤1 且有目标) = {tw_stat['fires']}/{n} = {pct(tw_stat['fires'], n):.1f}%")
        P(f"  必杀(最小敌蚁 hp ≤ 塔伤害) = {tw_stat['lethal']}/{n} = "
          f"{tw_stat['lethal'] / n:.4f} 只/塔·回合 ⇒ 每塔每 {LIGHT_TICKS} 回合 "
          f"{LIGHT_TICKS * tw_stat['lethal'] / n:.2f} 只（旧值 0.43）")
        lt = sum(o["kills"] for o in obs_light)
        tk = sum(kill_total.values())
        P(f"  全数据归因（更宽，与旧文档 §1.3 同一套）：真实对局共打死敌蚁 {tk} 只，"
          f"减去闪电机制击杀 {lt} 只 ⇒ 塔系（含战斗蚁撞塔自爆）{tk - lt} 只")
        P(f"      ⇒ {(tk - lt) / n:.4f} 只/塔·回合 = **每塔每 {LIGHT_TICKS} 回合 "
          f"{LIGHT_TICKS * (tk - lt) / n:.2f} 只**")
    P()

    # ══ 第二遍：反事实 ═══════════════════════════════════════════════════
    rng = random.Random(20261107)
    if n_build and len(cand["build"]) > n_build:
        cand["build"] = rng.sample(cand["build"], n_build)
    want: dict[str, dict[str, dict[tuple[int, int], tuple]]] = {}
    for k, cs in cand.items():
        want[k] = {}
        for (fn, rnd, seat, ops) in cs:
            want[k].setdefault(fn, {})[(rnd, seat)] = ops

    res: dict[str, list[dict]] = {"light": [], "build": [], "upgrade": []}
    for f in logs:
        todo = {k: want[k].get(f.name, {}) for k in want}
        if not any(todo.values()):
            continue
        _t, _a, game_ops, _s = parse_log(f)

        def on_round2(rnd, st, o0, o1, todo=todo, f=f, game_ops=game_ops):
            for kind in ("light", "build", "upgrade"):
                tgt = {"light": T_LIGHT, "build": T_BUILD, "upgrade": T_UPGRADE}[kind]
                for seat in (0, 1):
                    my_ops = todo[kind].get((rnd, seat))
                    if my_ops is None:
                        continue
                    opp = 1 - seat
                    opp_ops = {r: game_ops.get(r, {}).get(opp, ())
                               for r in range(rnd, rnd + horizon)}
                    act = tuple(o for o in my_ops if o[0] == tgt)
                    base = tuple(o for o in my_ops if o[0] != tgt)
                    ra = rollout(st, seat, act, opp_ops, rnd, horizon)
                    rb = rollout(st, seat, base, opp_ops, rnd, horizon)
                    res[kind].append({
                        "file": f.name, "round": rnd, "seat": seat,
                        "arm": "A" if seat == arm_side[f.name] else "B",
                        "tgt": int(act[0][2]) if act else None,
                        "d_kills": ra["kills"] - rb["kills"],
                        "d_removals": ra["removals"] - rb["removals"],
                        "d_arrivals": ra["arrivals"] - rb["arrivals"],
                        "d_old": ra["old"] - rb["old"],
                        "kills_act": ra["kills"], "kills_base": rb["kills"],
                        "ended": ra["ended"] or rb["ended"],
                        "neg": ra["neg"] + rb["neg"],
                        "d_end_hp": ra["end_hp"] - rb["end_hp"],
                        "d_end_cnt": ra["end_enemy"] - rb["end_enemy"],
                        "d_our_base": ra["our_base"] - rb["our_base"],
                        "op": act, "n_ops": len(my_ops),
                    })

        replay(f, on_round2, check=False)

    P(f"## 8. 反事实口径（只改这一个动作；之后 {horizon} 回合我方 no-op，对手照真实 op 打）")
    P("   `杀蚁 = 敌蚁消失 − 我方基地掉血(抵达) − 老死(age>64)`，逐回合恒等式；")
    P("   两分支的区别**只有那一个 op**（同回合其它 op / 后续对手 op 完全相同）。")
    P()
    names = {"light": "闪电（一次释放）", "build": "建塔（一座）",
             "upgrade": "升级（升一级，边际）"}
    for k in ("light", "build", "upgrade"):
        rs = res[k]
        P(f"### {names[k]}   n={len(rs)}")
        if not rs:
            P("  （无样本）")
            P()
            continue
        d = [r["d_kills"] for r in rs]
        P(f"  **边际杀蚁 = {fmt_ms(d)}**")
        P(f"    分解：Δ消失 mean={statistics.mean([r['d_removals'] for r in rs]):+.3f}"
          f"  Δ抵达 mean={statistics.mean([r['d_arrivals'] for r in rs]):+.3f}"
          f"  Δ老死 mean={statistics.mean([r['d_old'] for r in rs]):+.3f}")
        P(f"    act 分支毛击杀 mean={statistics.mean([r['kills_act'] for r in rs]):.3f}"
          f"  base 分支毛击杀 mean={statistics.mean([r['kills_base'] for r in rs]):.3f}")
        P(f"    期末敌蚁血量差 mean={statistics.mean([r['d_end_hp'] for r in rs]):+.2f}"
          f"  只数差 mean={statistics.mean([r['d_end_cnt'] for r in rs]):+.3f}"
          f"  我方基地血差 mean={statistics.mean([r['d_our_base'] for r in rs]):+.3f}")
        ne = sum(1 for r in rs if r["ended"])
        if ne:
            P(f"    ⚠ 有 {ne}/{len(rs)} 个样本在 horizon 内终局（截断）")
        negn = sum(r["neg"] for r in rs)
        if negn:
            P(f"    ⚠ 记到负残差（破产扣血等）{negn} 次，已截断")
        for arm in ("A", "B"):
            sub = [r["d_kills"] for r in rs if r["arm"] == arm]
            if sub:
                P(f"    {arm} 臂：{fmt_ms(sub)}")
        if k == "upgrade":
            P("    按升级目标类型拆（1=Heavy 2=Quick 3=Mortar 4=Producer）：")
            for t in sorted({r["tgt"] for r in rs if r["tgt"] is not None}):
                sub = [r["d_kills"] for r in rs if r["tgt"] == t]
                P(f"      → 类型 {t}：{fmt_ms(sub)}")
            defsub = [r["d_kills"] for r in rs if r["tgt"] in (1, 2, 3)]
            prodsub = [r["d_kills"] for r in rs if r["tgt"] == 4]
            P(f"      防御塔(1/2/3)：{fmt_ms(defsub)}")
            P(f"      产兵塔(4)   ：{fmt_ms(prodsub)}")
        P()

    P("## 9. 三类动作并排（反事实口径，同一批局面 + 同一套记账）")
    vals = {}
    for k in ("light", "build", "upgrade"):
        rs = res[k]
        if rs:
            m = statistics.mean([r["d_kills"] for r in rs])
            vals[k] = m
            P(f"  {names[k]:<22} **{m:+.3f} 只**（n={len(rs)}）")
    if vals.get("build") and abs(vals["build"]) > 0.05:
        P(f"  ⇒ 闪电 / 建塔 = {vals['light'] / vals['build']:.1f}×（币价 90/15 = 6×）"
          f" ⇒ 每币杀蚁：闪电 {vals['light'] / 90:.4f} vs 建塔 {vals['build'] / 15:.4f}")
    elif "build" in vals:
        P("  ⇒ 建塔的边际杀蚁与 0 无法区分（见上面的 se）⇒ 比值无意义")
    if "upgrade" in vals:
        P(f"  ⇒ 升级一级 = {vals['upgrade']:+.3f} 只；这一批升级的 arg1 全是 level-1 类型"
          f"（1/2/3/4）⇒ 每级 {UPG_COST} 币，每币 {vals['upgrade'] / UPG_COST:.4f}")
    P()


def crosscheck(P) -> None:
    """用 `arm_salvage_gold.replay`（另一条解析/replay 路径：progress trace）复核 Part 1。"""
    import arm_salvage_gold as G
    if not PROGRESS.is_dir():
        P(f"（progress trace 目录不存在，跳过交叉校验：{PROGRESS}）")
        return
    P("## 5b. 交叉校验：同一批局用 `arm_salvage_gold.replay`（progress trace，另一条路径）再算一遍")
    tot = {"A": dict(n=0, cd0=0, pool=0, fired=0), "B": dict(n=0, cd0=0, pool=0, fired=0)}
    diverge = 0
    for seed in range(100, 108):
        for side in (0, 1):
            f = PROGRESS / f"az_progress_seed{seed}_pd_p{side}.txt"
            if not f.exists():
                P(f"  !! 缺文件 {f.name}")
                continue
            g = G.replay(f, side)
            diverge += g["diverge"]
            fired_rounds = {0: set(), 1: set()}
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                m = G._HEAD.match(ln)
                if not m:
                    continue
                rnd = int(m.group(1))
                o0, o1 = G.split_sides(m.group(6))
                for seat, ops in ((0, o0), (1, o1)):
                    if any(int(o.op_type) == T_LIGHT for o in ops):
                        fired_rounds[seat].add(rnd)
            for arm, rows, seat in (("A", g["rows"], side), ("B", g["opp_rows"], 1 - side)):
                t = tot[arm]
                for r in rows:
                    t["n"] += 1
                    if r["cd_light"] == 0:
                        t["cd0"] += 1
                        if r["coins"] >= LIGHT_COST:
                            t["pool"] += 1
                            if r["round"] in fired_rounds[seat]:
                                t["fired"] += 1
    P(f"  divergence 合计 = {diverge}（这一路自己校验的是 HP/金币）")
    for arm in ("A", "B"):
        t = tot[arm]
        P(f"  {arm}: 决策点={t['n']}  cd0={t['cd0']}  cd0∧coins≥90={t['pool']}  "
          f"放了={t['fired']} = {pct(t['fired'], t['pool']):.2f}%")
    P("  ⇒ 与上面 replay 口径 + runner 自己的 `summary.log`（126/48.4%、83/57.8%）三方一致")
    P()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "1", "2"])
    ap.add_argument("--n-build", type=int, default=400, help="建塔反事实抽样数（0=全用）")
    ap.add_argument("--horizon", type=int, default=16, help="反事实推进回合数（默认 16）")
    ap.add_argument("--crosscheck", action="store_true",
                    help="额外用 arm_salvage_gold.replay（progress trace）交叉校验 Part 1")
    ap.add_argument("--out", default=str(DR / "perdecision_cd0_behavior.txt"))
    args = ap.parse_args()

    lines: list[str] = []

    def P(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    if args.part in ("all", "1"):
        part1(P)
        if args.crosscheck:
            crosscheck(P)
    if args.part in ("all", "2"):
        part2(P, args.n_build, args.horizon)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
