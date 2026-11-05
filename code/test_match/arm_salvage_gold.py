#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三个 arm 的「可回收金币 ≥90」统计（2026-11-05）。

数据：`training_history/progress/<tag>/az_progress_seed<seed>..._p<side>.txt`
（`code/test_match/progress.py` 写的逐回合 trace，每行 = 一个决策时刻的双方状态 +
双方本回合 op）。文件名后缀 `_p0`/`_p1` = **我方（A 臂）**坐哪个座位
（`ab_search_modes.py:419` 的 `DSH_PROGRESS_SUFFIX`）。

关键难点：trace 里只有金币和 op，**没有塔**。但引擎完全确定（单一 LCG，`random_seed`
决定，见 `docs/round_level_resume_20261102.md`）⇒ 用 `(seed + op 历史)` **replay** 就能
精确重建每回合完整局面，包括塔的 type/level/HP。本脚本照 `code/test_match/audit_replay_illegal.py`
的 replay 路子，**不重跑对局**，并逐回合校验 HP/金币与 trace 一致（divergence=0 才可信）。

口径（每个决策点 = 我方的一次决策）：
  · 原始金币     = trace 的 `G<side>`（也等于 replay 的 `coins[side]`，两者互相校验）
  · 可回收金币   = 原始金币 + 拆光己方全部塔的回收值（`tower_full_salvage_value`，
                   权威 C++ `coin.cpp` 整数式，与 `docs/salvage_gold_stats_20261102.md` 同算法）
  · "锁在塔里的钱" = 拆光回收值本身（salvage）

对齐口径：2026-11-02 那次（`collect_v2_s1`，256 局自对弈）报的是 **cd==0（闪电已好）** 子集
（现金 3.22% vs 等价 62.38%），所以这里也分开报「全体」与「cd==0」两套，才可比。

用法：
    python -u code/test_match/arm_salvage_gold.py [--out <txt>] [--limit-games N]
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "test_match"))
sys.path.insert(0, str(REPO / "code" / "cpp_engine"))   # native_game.pyd
sys.path.insert(0, str(REPO / "Ant-Game"))

import os  # noqa: E402

try:                                    # 引擎 DLL（native_game.pyd 依赖）
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
    os.add_dll_directory(r"C:/mingw64/bin")
except OSError:                         # 非 Windows / 路径不在也可以继续
    pass

from salvage_gold_stats import quantiles, tower_full_salvage_value  # noqa: E402
from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import OperationType  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402

PROGRESS = REPO / "training_history" / "progress"
LIGHT = 1            # weapon_cd 下标：闪电
LIGHT_COST = 90

# arm 名 → 进度目录（**A 臂** = 该目录里被评测的那一方）
ARMS: list[tuple[str, str, str]] = [
    ("unified_single", "vs_unified_20261105_100619", "A=unified_single vs B=unified"),
    ("s2_mix", "s2mix_20261105_174106", "A=unified_single+s2_mix(0.3) vs B=纯 unified_single"),
    ("prior", "prior_20261105_174106", "A=unified_single+class_prior vs B=纯 unified_single"),
]

# 文件名 → (seed, 我方座位)。后缀 `_p0`/`_p1` 由 ab_search_modes.py 按 flat(A) 座位写。
NAME_RE = re.compile(r"^az_progress_seed(\d+)(?:_.+)?_p([01])\.txt$")
_HEAD = re.compile(r"^round=(\d+) HP0=(-?\d+) HP1=(-?\d+) G0=(-?\d+) G1=(-?\d+) (.*)$")

# progress.py fmt_op 的反解（同 audit_replay_illegal.py:47-58）
_RE = {
    11: re.compile(r"^BUILD\((-?\d+),(-?\d+)\)$"),
    12: re.compile(r"^UPGRADE\(id=(-?\d+),tgt=(-?\d+)\)$"),
    13: re.compile(r"^DOWNGRADE\(id=(-?\d+)\)$"),
    21: re.compile(r"^LIGHTNING\((-?\d+),(-?\d+)\)$"),
    22: re.compile(r"^EMP\((-?\d+),(-?\d+)\)$"),
    23: re.compile(r"^DEFLECTOR\((-?\d+),(-?\d+)\)$"),
    24: re.compile(r"^EVASION\((-?\d+),(-?\d+)\)$"),
    31: re.compile(r"^UP_SPEED$"),
    32: re.compile(r"^UP_ANT$"),
}


def parse_op(tok: str) -> tuple[int, int, int]:
    tok = tok.strip()
    for t, rx in _RE.items():
        m = rx.match(tok)
        if m:
            g = [int(x) for x in m.groups()]
            if t in (11, 12, 21, 22, 23, 24):
                return (t, g[0], g[1])
            if t == 13:
                return (t, g[0], -1)
            return (t, -1, -1)
    m = re.match(r"^OP(\d+)\((-?\d+),(-?\d+)\)$", tok)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    raise ValueError(f"不认识的 op token: {tok!r}")


def parse_ops_field(s: str) -> list:
    s = s.strip()
    if s in ("[]", ""):
        return []
    assert s.startswith("[") and s.endswith("]"), s
    out = []
    for tok in s[1:-1].strip().split(", "):
        t, a0, a1 = parse_op(tok)
        out.append(Operation(OperationType(t), a0, a1))
    return out


def split_sides(rest: str) -> tuple[list, list]:
    i = rest.find("P1=")
    if i < 0:
        raise ValueError(f"没有 P1= 段: {rest!r}")
    p0s = rest[:i].strip()
    p1s = rest[i:]
    assert p0s.startswith("P0="), p0s
    return parse_ops_field(p0s[3:]), parse_ops_field(p1s[3:])


def tower_level(typ: int) -> int:
    """TowerType → 等级（0=Basic，1=一阶，2=二阶；见 SDK/utils/constants.py）。"""
    return 0 if typ == 0 else (1 if typ < 10 else 2)


def replay(trace: Path, side: int) -> dict:
    """按 (seed + op 历史) 重放一局，返回该局我方每个决策点的读数。"""
    m = NAME_RE.match(trace.name)
    if not m:
        raise ValueError(f"文件名不匹配: {trace.name}")
    seed, file_side = int(m.group(1)), int(m.group(2))
    if file_side != side:
        raise ValueError(f"{trace.name}: 后缀座位 {file_side} != 调用方 {side}")

    st = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    rows: list[dict] = []
    opp_rows: list[dict] = []
    diverge = 0
    bad_lines = 0
    rounds = 0
    terminal_line = ""
    for ln in trace.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.rstrip()
        if not ln:
            continue
        if ln.startswith("terminal"):
            terminal_line = ln
            break
        hm = _HEAD.match(ln)
        if not hm:
            bad_lines += 1
            continue
        rnd = int(hm.group(1))
        hp = (int(hm.group(2)), int(hm.group(3)))
        coins_trace = (int(hm.group(4)), int(hm.group(5)))
        ops0, ops1 = split_sides(hm.group(6))

        # ── 重放忠实性：决策时刻的 round/HP/金币必须与 trace 一致 ──
        cur_hp = tuple(int(b.hp) for b in st.bases)
        cur_coins = tuple(int(c) for c in st.coins)
        if rnd != int(st.round_index) or cur_hp != hp or cur_coins != coins_trace:
            diverge += 1

        # ── 我方决策点读数（操作执行前）；顺手记对手同一时刻的读数当**同局对照** ──
        #    （跨 arm 直接比会被"对手不同 / 局长短不同 / 胜率不同"混淆，同局对照才干净）
        wt = st.towers
        my_towers = [(int(t.tower_type), int(t.hp)) for t in wt if t.player == side]
        op_towers = [(int(t.tower_type), int(t.hp)) for t in wt if t.player != side]
        salvage = tower_full_salvage_value(my_towers)
        coins = int(cur_coins[side])
        my_cd = st.weapon_cooldowns
        rows.append({
            "round": rnd,
            "seed": seed,
            "side": side,
            "coins": coins,
            "salvage": salvage,
            "equiv": coins + salvage,
            "n_towers": len(my_towers),
            "n_lv1": sum(1 for t, _ in my_towers if tower_level(t) == 1),
            "n_lv2": sum(1 for t, _ in my_towers if tower_level(t) == 2),
            "cd_light": int(my_cd[side][LIGHT]),
            "base_hp": cur_hp[side],
        })
        opp = 1 - side
        opp_salv = tower_full_salvage_value(op_towers)
        opp_coins = int(cur_coins[opp])
        opp_rows.append({
            "round": rnd,
            "seed": seed,
            "side": opp,
            "coins": opp_coins,
            "salvage": opp_salv,
            "equiv": opp_coins + opp_salv,
            "n_towers": len(op_towers),
            "cd_light": int(my_cd[opp][LIGHT]),
        })

        st.apply_operation_list(0, ops0)
        st.apply_operation_list(1, ops1)
        st.advance_round()
        rounds += 1

    return {
        "trace": trace,
        "seed": seed,
        "side": side,
        "rows": rows,
        "opp_rows": opp_rows,
        "rounds": rounds,
        "diverge": diverge,
        "bad_lines": bad_lines,
        "terminal": terminal_line,
        "replay_terminal": bool(st.terminal),
        "our_win": _winner_of(terminal_line) == side,
    }


def _winner_of(terminal_line: str) -> int | None:
    m = re.search(r"winner=(-?\d+|None)", terminal_line or "")
    if not m or m.group(1) == "None":
        return None
    return int(m.group(1))


def pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else 0.0


def paired_delta(games: list[dict]) -> dict:
    """同局配对：逐局 mean(salvage_A) - mean(salvage_B)，按"局"为单位做 t / 符号检验。

    以局为单位（而不是决策点为样本）是**保守**的：同一局内的决策点强相关，
    当独立样本会把 se 低估。n=16 局。
    """
    diffs: list[float] = []
    for g in games:
        a = [r["salvage"] for r in g["rows"]]
        b = [r["salvage"] for r in g["opp_rows"]]
        if a and b:
            diffs.append(statistics.mean(a) - statistics.mean(b))
    n = len(diffs)
    if n == 0:
        return {"n": 0}
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / (n ** 0.5) if n > 1 else 0.0
    t = m / se if se > 0 else 0.0
    p = float("nan")
    try:
        from scipy import stats as _st
        p = float(_st.ttest_1samp(diffs, 0.0).pvalue)
    except Exception:  # noqa: BLE001  scipy 不可用时只报 t
        pass
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    # 符号检验（二项，双侧）
    from math import comb
    k = min(pos, neg)
    p_sign = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"n": n, "mean": m, "sd": sd, "se": se, "t": t, "p": p,
            "pos": pos, "neg": neg, "tie": n - pos - neg, "p_sign": p_sign}


def arm_stats(games: list[dict], key: str = "rows") -> dict:
    """`key` = "rows"（我方）或 "opp_rows"（同一批局里对手的对照读数）。"""
    rows = [r for g in games for r in g[key]]
    n = len(rows)
    coins = [r["coins"] for r in rows]
    salv = [r["salvage"] for r in rows]
    equiv = [r["equiv"] for r in rows]
    cd0 = [r for r in rows if r["cd_light"] == 0]
    n0 = len(cd0)
    share = [100.0 * r["salvage"] / r["equiv"] for r in rows if r["equiv"] > 0]
    out = {
        "n_games": len(games),
        "n_rows": n,
        "n_cd0": n0,
        "coins_ge90": sum(1 for c in coins if c >= LIGHT_COST),
        "equiv_ge90": sum(1 for e in equiv if e >= LIGHT_COST),
        "rescue": sum(1 for r in rows if r["coins"] < LIGHT_COST <= r["equiv"]),
        "cd0_coins_ge90": sum(1 for r in cd0 if r["coins"] >= LIGHT_COST),
        "cd0_equiv_ge90": sum(1 for r in cd0 if r["equiv"] >= LIGHT_COST),
        "cd0_rescue": sum(1 for r in cd0 if r["coins"] < LIGHT_COST <= r["equiv"]),
        "q_coins": quantiles(coins),
        "q_salv": quantiles(salv),
        "q_equiv": quantiles(equiv),
        "q_salv_cd0": quantiles([r["salvage"] for r in cd0]) if cd0 else None,
        "q_coins_cd0": quantiles([r["coins"] for r in cd0]) if cd0 else None,
        # 锁钱**份额** = salvage / (coins + salvage)：把"富不富"（绝对量）和"结构"（锁多少比例）分开
        "q_share": quantiles(share) if share else None,
        "mean_share": statistics.mean(share) if share else 0.0,
        "mean_coins": statistics.mean(coins) if coins else 0.0,
        "mean_salv": statistics.mean(salv) if salv else 0.0,
        "mean_equiv": statistics.mean(equiv) if equiv else 0.0,
        "n_lv2": sum(r.get("n_lv2", 0) for r in rows),
        "n_towers": sum(r["n_towers"] for r in rows),
        "tower_cnt_hist": {k: sum(1 for r in rows if r["n_towers"] == k)
                          for k in range(0, 6)},
        "by_seed": {},
        "_salv": salv,
        "_coins": coins,
        "_equiv": equiv,
        "_wins": sum(1 for g in games if g.get("our_win")),
    }
    for g in games:
        rs = g[key]
        if not rs:
            continue
        key2 = (g["seed"], g["side"], key)
        out["by_seed"][key2] = {
            "n": len(rs),
            "med_salv": statistics.median([r["salvage"] for r in rs]),
            "med_coins": statistics.median([r["coins"] for r in rs]),
            "coins_ge90": sum(1 for r in rs if r["coins"] >= LIGHT_COST),
            "equiv_ge90": sum(1 for r in rs if r["equiv"] >= LIGHT_COST),
            "n_towers_end": rs[-1]["n_towers"],
        }
    return out


def ascii_hist(xs, edges):
    counts = [0] * (len(edges) + 1)
    for x in xs:
        for i, e in enumerate(edges):
            if x < e:
                counts[i] += 1
                break
        else:
            counts[len(edges)] += 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "match_results" /
                                        "arm_salvage_gold_20261105" / "arm_salvage_gold.txt"))
    ap.add_argument("--limit-games", type=int, default=0, help="每个 arm 只跑前 N 局（smoke）")
    args = ap.parse_args()

    lines: list[str] = []

    def P(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    P("# 三个 arm 的原始金币 / 可回收金币 ≥90 频率（replay 口径）")
    P()
    results: dict[str, dict] = {}
    games_by_arm: dict[str, list[dict]] = {}
    diverge_total = 0
    bad_total = 0

    for arm, dname, desc in ARMS:
        d = PROGRESS / dname
        if not d.is_dir():
            P(f"!! 目录不存在: {d}")
            continue
        traces = []
        for f in sorted(d.glob("az_progress_seed*.txt")):
            m = NAME_RE.match(f.name)
            if m:
                traces.append((int(m.group(1)), int(m.group(2)), f))
            else:
                P(f"!! 文件名不匹配，跳过: {f.name}")
        traces.sort()
        if args.limit_games:
            traces = traces[: args.limit_games]
        P(f"\n## {arm}  ({desc})")
        P(f"  目录: training_history/progress/{dname}/   局数={len(traces)}")
        games = []
        for seed, side, f in traces:
            g = replay(f, side)
            games.append(g)
            diverge_total += g["diverge"]
            bad_total += g["bad_lines"]
            P(f"  seed{seed} p{side}: 决策点={len(g['rows']):4d} 回合={g['rounds']:4d} "
              f"divergence={g['diverge']} bad_lines={g['bad_lines']} "
              f"trace_terminal={g['terminal']!r}")
        st = arm_stats(games)
        st["opp"] = arm_stats(games, "opp_rows")   # 同一批局里对手(B)的对照
        results[arm] = st
        games_by_arm[arm] = games
        P(f"\n  汇总（{st['n_games']} 局 / {st['n_rows']} 个我方决策点）：")
        P(f"    原始金币 >=90          : {st['coins_ge90']:5d}/{st['n_rows']} = "
          f"{pct(st['coins_ge90'], st['n_rows']):6.2f}%")
        P(f"    可回收金币 >=90        : {st['equiv_ge90']:5d}/{st['n_rows']} = "
          f"{pct(st['equiv_ge90'], st['n_rows']):6.2f}%   "
          f"(+{pct(st['equiv_ge90'] - st['coins_ge90'], st['n_rows']):.2f}pp)")
        P(f"    现金<90 但拆光就够 90 : {st['rescue']:5d}/{st['n_rows']} = "
          f"{pct(st['rescue'], st['n_rows']):6.2f}%")
        P(f"    cd==0（闪电已好）子集  : {st['n_cd0']} 个决策点 "
          f"({pct(st['n_cd0'], st['n_rows']):.1f}% of all)")
        P(f"      · 原始>=90 : {st['cd0_coins_ge90']:5d}/{st['n_cd0']} = "
          f"{pct(st['cd0_coins_ge90'], st['n_cd0']):6.2f}%")
        P(f"      · 可回收>=90: {st['cd0_equiv_ge90']:5d}/{st['n_cd0']} = "
          f"{pct(st['cd0_equiv_ge90'], st['n_cd0']):6.2f}%   "
          f"(+{pct(st['cd0_equiv_ge90'] - st['cd0_coins_ge90'], st['n_cd0']):.2f}pp)")
        P(f"      · 拆光就能放闪电(现金<90): {st['cd0_rescue']:5d}/{st['n_cd0']} = "
          f"{pct(st['cd0_rescue'], st['n_cd0']):6.2f}%")
        for name in ("q_coins", "q_salv", "q_equiv"):
            q = st[name]
            lab = {"q_coins": "coins   ", "q_salv": "salvage ", "q_equiv": "equiv   "}[name]
            mean = {"q_coins": st["mean_coins"], "q_salv": st["mean_salv"],
                    "q_equiv": st["mean_equiv"]}[name]
            P(f"    {lab} mean={mean:7.2f} median={q[0.5]:5d} p10={q[0.1]:4d} p25={q[0.25]:4d} "
              f"p75={q[0.75]:4d} p90={q[0.9]:4d}")
        P("    塔数分布（我方决策点）: " + "  ".join(
            f"{k}:{st['tower_cnt_hist'][k]}" for k in sorted(st["tower_cnt_hist"])))
        P(f"    锁钱份额 salvage/equiv: median={st['q_share'][0.5]:.1f}% "
          f"mean={st['mean_share']:.1f}%  "
          f"(对照 B: median={st['opp']['q_share'][0.5]:.1f}%)")
        P(f"    level-2 塔观测 = {st['n_lv2']} / {st['n_towers']} 个塔观测")
        o = st["opp"]
        P(f"    ── 对手(B)侧 同批局对照（{o['n_rows']} 个决策点）："
          f" 原始>=90={pct(o['coins_ge90'], o['n_rows']):.2f}%"
          f"  可回收>=90={pct(o['equiv_ge90'], o['n_rows']):.2f}%"
          f"  中位锁塔={o['q_salv'][0.5]:.0f}  中位现金={o['q_coins'][0.5]:.0f}"
          f"  中位等价={o['q_equiv'][0.5]:.0f}")

    # 交叉对比 + 直方图
    if len(results) >= 2:
        P("\n## 三个 arm 并排（全体决策点）")
        P(f"  {'arm':<16}{'局':>3}{'决策点':>7}{'原始>=90':>10}{'可回收>=90':>12}"
          f"{'中位锁塔':>9}{'中位现金':>9}")
        for arm, st in results.items():
            P(f"  {arm:<16}{st['n_games']:>3}{st['n_rows']:>7}"
              f"{pct(st['coins_ge90'], st['n_rows']):>9.2f}%"
              f"{pct(st['equiv_ge90'], st['n_rows']):>11.2f}%"
              f"{st['q_salv'][0.5]:>9d}{st['q_coins'][0.5]:>9d}")
        P()
        P("\n## 三个 arm 并排（cd==0，闪电已好；与 2026-11-02 collect_v2_s1 口径可比）")
        P(f"  {'arm':<16}{'cd0 决策点':>11}{'cd0 原始>=90':>13}{'cd0 可回收>=90':>16}"
          f"{'中位锁塔':>9}{'中位现金':>9}")
        for arm, st in results.items():
            qs = st["q_salv_cd0"] or {}
            qc = st["q_coins_cd0"] or {}
            P(f"  {arm:<16}{st['n_cd0']:>11}"
              f"{pct(st['cd0_coins_ge90'], st['n_cd0']):>12.2f}%"
              f"{pct(st['cd0_equiv_ge90'], st['n_cd0']):>15.2f}%"
              f"{qs.get(0.5, 0):>9d}{qc.get(0.5, 0):>9d}")
        P()
        edges = [15, 45, 60, 90, 120, 150, 200, 300]
        labels = ["<15", "15-44", "45-59", "60-89", "90-119", "120-149",
                  "150-199", "200-299", ">=300"]
        P("## 直方图（salvage 拆光回收 = 锁在塔里的钱，占该 arm 决策点 %）")
        P("  " + " " * 9 + "".join(f"{lab:>9}" for lab in labels))
        for arm, st in results.items():
            counts = ascii_hist(st["_salv"], edges)
            row = "  " + f"{arm:<9}" + "".join(f"{100.0 * c / st['n_rows']:8.2f}%" for c in counts)
            P(row)

    # ── 同局配对：A 与 B 谁把钱更少地锁在塔里（控掉地图 / 对手 / 局长短 / 胜负定型） ──
    P("\n## 同局配对对照（A vs 同局 B；逐局比较中位锁塔金币）")
    P(f"  {'arm':<16}{'A中位锁塔':>9}{'B中位锁塔':>9}{'A中位现金':>9}{'B中位现金':>9}"
      f"{'A中位等价':>9}{'B中位等价':>9}{'A锁更少局':>9}{'A锁更多局':>9}")
    for arm, st in results.items():
        o = st["opp"]
        a_low = a_high = 0
        for (seed, side, k), v in st["by_seed"].items():
            if k != "rows":
                continue
            vo = o["by_seed"].get((seed, side, "opp_rows"))
            if not vo:
                continue
            if v["med_salv"] < vo["med_salv"]:
                a_low += 1
            elif v["med_salv"] > vo["med_salv"]:
                a_high += 1
        P(f"  {arm:<16}{st['q_salv'][0.5]:>9.0f}{o['q_salv'][0.5]:>9.0f}"
          f"{st['q_coins'][0.5]:>9.0f}{o['q_coins'][0.5]:>9.0f}"
          f"{st['q_equiv'][0.5]:>9.0f}{o['q_equiv'][0.5]:>9.0f}"
          f"{a_low:>7}/{st['n_games']:<1}{a_high:>7}/{st['n_games']:<1}")
        pd_ = paired_delta(games_by_arm[arm])
        P(f"      逐局平均锁塔 Δ(A−B) = {pd_['mean']:+.1f} 币  se={pd_['se']:.1f}  "
          f"t({pd_['n'] - 1})={pd_['t']:+.2f}  p={pd_['p']:.2f}  "
          f"(A 更高 {pd_['pos']} 局 / A 更低 {pd_['neg']} 局 / 平 {pd_['tie']} 局，"
          f"符号检验 p={pd_['p_sign']:.2f})")

    # 逐局明细（防"某一局异常拉偏"）
    P("\n## 逐局明细（seed/座位 → 决策点数 / 原始>=90 / 可回收>=90 / 中位锁塔 / 末回合塔数）")
    for arm, st in results.items():
        P(f"  [{arm}]  A 战绩 {st['_wins']}W-{st['n_games'] - st['_wins']}L")
        for (seed, side, _k), v in sorted(st["by_seed"].items()):
            P(f"    seed{seed} p{side}: n={v['n']:4d}  原始>=90={v['coins_ge90']:4d}"
              f" ({pct(v['coins_ge90'], v['n']):5.2f}%)  可回收>=90={v['equiv_ge90']:4d}"
              f" ({pct(v['equiv_ge90'], v['n']):5.2f}%)  中位锁塔={v['med_salv']:5.0f}"
              f"  中位现金={v['med_coins']:4.0f}  末回合塔数={v['n_towers_end']}")

    P(f"\n=== replay 校验：总 divergence={diverge_total}  不认识的行={bad_total} ===")

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}", flush=True)
    return 0 if diverge_total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
