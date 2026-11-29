#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pin 为什么能攒到 90 金币（34% 决策 coins≥90）—— 行为侧探针（2026-11-05）。

数据：`training_history/progress/vs_pin_20261105_100619/az_progress_seed*_usingle_vs_pin_p<side>.txt`
（`A = unified_single` vs `B = pin`，`ab_search_modes --paired-sides`，8 seed × 2 座位 = 16 局）。
文件名后缀 `_p<k>` = **A 臂（unified_single）**坐哪个座位（`ab_search_modes.py:419`）
⇒ **pin 的座位 = 1 − k**。每个 trace 里同时有双方的金币与 op ⇒ 两侧都能统计。

做法：**确定性 replay**（seed + 双方 op 历史，逐回合校验 round/HP/coins 与 trace 一致），
再做两件 trace 本身做不到的事：
  ① 每回合从引擎读**闪电冷却 cd**、塔（数量/等级/HP）⇒ 才有"cd 多少时 HOLD"这一刀；
  ② 对每个决策点判**菜单里到底有没有非 HOLD 的合法选项**（build / upgrade / downgrade / lightning）
     —— 这是"主动攒 vs 被动只能 HOLD"的判据（走引擎 `can_apply_operation` + `operation_income`）。

口径（每个决策点 = pin 自己的一个回合，操作执行前）：
  · `coins`     = trace `G<side>`（= replay `coins[side]`，两者互相校验）
  · `cd`        = `weapon_cooldowns[side][LIGHTNING]`（0 = 闪电已好）
  · `act`       = 该回合 pin 实际发出的 op 类（hold/build/upgrade/downgrade/lightning/mixed）
  · `n_opt`     = 合法非 HOLD 选项类别数（0 ⇒ **被动 HOLD**；≥1 ⇒ 有得选却 HOLD = 主动攒）
  · `spend`     = 该回合的净金币变化（`operation_income` 求和，负数 = 花钱）

用法：
    python -u code/test_match/pin_save34_probe.py [--out <txt>]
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
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "code" / "cpp_engine",
           REPO / "Ant-Game"):
    sys.path.insert(0, str(_p))

import os  # noqa: E402

try:                                    # 引擎 DLL（native_game.pyd 依赖）
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
    os.add_dll_directory(r"C:/mingw64/bin")
except OSError:
    pass

from arm_salvage_gold import NAME_RE, _HEAD, parse_ops_field, split_sides  # noqa: E402
from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import (HIGHLAND_CELLS, OperationType,  # noqa: E402
                                 SuperWeaponType)
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402

PROGRESS = REPO / "training_history" / "progress"
TAG_DIR = "vs_pin_20261105_100619"
LIGHT = int(SuperWeaponType.LIGHTNING_STORM)
OT = OperationType


def tower_level(typ: int) -> int:
    return 0 if typ == 0 else (1 if typ < 10 else 2)


def classify(ops: list) -> str:
    """把我们这一回合发出的 op 归类（一回合可能有 2 条 op，按"最花钱的那一类"记）。"""
    if not ops:
        return "hold"
    kinds = {int(o.op_type) for o in ops}
    order = [(int(OT.USE_LIGHTNING_STORM), "lightning"), (int(OT.BUILD_TOWER), "build"),
             (int(OT.UPGRADE_TOWER), "upgrade"), (int(OT.DOWNGRADE_TOWER), "downgrade")]
    hits = [name for t, name in order if t in kinds]
    if len(hits) == 1:
        return hits[0]
    return "mixed" if hits else "other"


def legal_options(st: GameStateFacade, side: int) -> dict:
    """该决策点**菜单层面**有哪些合法的非 HOLD 选项（与 pin 的类菜单同粒度）。

    刻意用引擎 `can_apply_operation`（dry，只读）逐个试，而不是自己复刻规则：
      · build      : 我方高地空格 + 金币够 `build_tower_cost(n)`（造价随塔数变，不能写死）
      · upgrade    : 我方某塔有升级目标且金币够 `upgrade_tower_cost`
      · downgrade  : 我方某塔**不是 Basic**（Basic 不能再降）
      · lightning  : cd==0 且金币 ≥ `weapon_cost`
    """
    n = int(st.tower_count(side))
    coins = int(st.coins[side])
    my_towers = list(st.towers_of(side))
    occupied = {(int(t.x), int(t.y)) for t in st.towers}
    out = {"build": False, "upgrade": False, "downgrade": False, "lightning": False,
           "costs": {}}
    # build
    try:
        bcost = int(st.build_tower_cost(n))
        out["costs"]["build"] = bcost
        if coins >= bcost:
            _tried = 0
            for (x, y) in HIGHLAND_CELLS[side]:
                if (int(x), int(y)) in occupied:
                    continue
                if st.can_apply_operation(side, Operation(OT.BUILD_TOWER, int(x), int(y))):
                    out["build"] = True
                    break
                _tried += 1
                if _tried >= 5:       # 只试前 5 个空格（建塔合法性对格子几乎无差别）
                    out["build"] = True
                    break
    except Exception:  # noqa: BLE001
        pass
    # upgrade / downgrade
    try:
        from SDK.utils.constants import TOWER_UPGRADE_TREE
        for t in my_towers:
            tgts = TOWER_UPGRADE_TREE.get(int(t.tower_type), ()) or ()
            if tgts:
                for tg in list(tgts)[:1]:
                    try:
                        if int(st.upgrade_tower_cost(tg)) <= coins and \
                                st.can_apply_operation(
                                    side, Operation(OT.UPGRADE_TOWER, int(t.tower_id), int(tg))):
                            out["upgrade"] = True
                            break
                    except Exception:  # noqa: BLE001
                        continue
            # Basic 塔**也能降级**（= 拆除拿回款，`destroy_tower_income`）。2026-11-05 才发现：
            # 原来这里写了 `tower_type != 0` 的守卫 ⇒ 把 pin 的"卖塔"选项系统性漏掉
            # （pin 的塔全是 Basic ⇒ opt_down 恒 0、"被动 HOLD"被高估）。
            if st.can_apply_operation(side, Operation(OT.DOWNGRADE_TOWER, int(t.tower_id), -1)):
                out["downgrade"] = True
            if out["upgrade"] and out["downgrade"]:
                break
    except Exception:  # noqa: BLE001
        pass
    # lightning
    try:
        cd = int(st.weapon_cooldowns[side][LIGHT])
        lcost = int(st.weapon_cost(LIGHT))
        out["costs"]["lightning"] = lcost
        out["cd"] = cd
        if cd == 0 and coins >= lcost:
            out["lightning"] = True
    except Exception:  # noqa: BLE001
        out["cd"] = -1
    out["n_opt"] = sum(1 for k in ("build", "upgrade", "downgrade", "lightning") if out[k])
    return out


def op_income_seq(st: GameStateFacade, side: int, ops: list) -> tuple:
    """一回合多条 op 的**净金币变化**（按顺序算，且把"这一回合里塔数变化"算进去）。

    ⚠️ 坑（2026-11-05 实测）：`operation_income` 用 `st.tower_count(player)` 当造价下标；
    一回合连发 3 个 BUILD 时它三次都读**同一个**（未变的）塔数 ⇒ 造价被严重低估
    （15+30+45 被算成 15×3）。所以这里手动维护 running count 并传 `tower_count_hint`。
    返回 `(净金币, [(op_type, 该 op 的金币变化), ...])`。
    """
    n = int(st.tower_count(side))
    total = 0
    detail = []
    for op in ops:
        t = int(op.op_type)
        inc = 0
        try:
            if t == 11:
                inc = -int(st.build_tower_cost(n)); n += 1
            elif t == 13:
                # 降级/拆塔：退款按"拆后塔数"的价目表 ⇒ 传拆前的 n（facade 内部用 build_cost(n-1)）
                inc = int(st.operation_income(side, op, tower_count_hint=n))
                n = max(0, n - 1)
            else:
                inc = int(st.operation_income(side, op))
        except Exception:  # noqa: BLE001
            inc = 0
        total += inc
        detail.append([t, inc])
    return total, detail


def replay_trace(trace: Path, side: int, want_opp: bool = True) -> dict:
    """重放一局，同时收集 **pin 侧**（side）与 **对手侧**（1-side）的逐决策点读数。"""
    m = NAME_RE.match(trace.name)
    if not m:
        raise ValueError(f"文件名不匹配: {trace.name}")
    seed, file_side = int(m.group(1)), int(m.group(2))
    pin_side = 1 - file_side                    # 文件后缀 = A(unified_single) 的座位
    assert pin_side == side, (trace.name, pin_side, side)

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
        cur_hp = tuple(int(b.hp) for b in st.bases)
        cur_coins = tuple(int(c) for c in st.coins)
        if rnd != int(st.round_index) or cur_hp != hp or cur_coins != coins_trace:
            diverge += 1

        ops_by_side = (ops0, ops1)
        for sd, store in ((side, rows), (1 - side, opp_rows)):
            if sd < 0 or (store is opp_rows and not want_opp):
                continue
            ops = ops_by_side[sd]
            lo = legal_options(st, sd)
            my_tw = [(int(t.tower_type), int(t.hp)) for t in st.towers_of(sd)]
            spend, spend_by_op = op_income_seq(st, sd, ops)
            store.append({
                "round": rnd, "seed": seed, "side": sd,
                "coins": int(cur_coins[sd]),
                "hp": int(cur_hp[sd]), "hp_opp": int(cur_hp[1 - sd]),
                "n_towers": len(my_tw),
                "n_lv1": sum(1 for t, _ in my_tw if tower_level(t) == 1),
                "n_lv2": sum(1 for t, _ in my_tw if tower_level(t) == 2),
                "cd": int(lo.get("cd", -1)),
                "act": classify(ops),
                "n_ops": len(ops),
                "ops": [int(o.op_type) for o in ops],
                "spend": int(spend),
                "spend_by_op": spend_by_op,
                "n_opt": int(lo["n_opt"]),
                "opt_build": bool(lo["build"]), "opt_upg": bool(lo["upgrade"]),
                "opt_down": bool(lo["downgrade"]), "opt_light": bool(lo["lightning"]),
                "bld_cost": int(lo["costs"].get("build", -1)),
            })
        st.apply_operation_list(0, ops0)
        st.apply_operation_list(1, ops1)
        st.advance_round()
        rounds += 1

    return {"trace": trace, "seed": seed, "file_side": file_side, "pin_side": side,
            "rows": rows, "opp_rows": opp_rows, "rounds": rounds, "diverge": diverge,
            "bad_lines": bad_lines, "terminal": terminal_line}


def q(xs, p):
    if not xs:
        return float("nan")
    ys = sorted(float(x) for x in xs)
    i = min(len(ys) - 1, max(0, int(round(p * (len(ys) - 1)))))
    return ys[i]


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def runs_of(rows: list[dict], pred) -> list[list[dict]]:
    """把满足 pred 的连续回合切成段（同一局内）。"""
    out, cur = [], []
    for r in rows:
        if pred(r):
            cur.append(r)
        else:
            if cur:
                out.append(cur)
                cur = []
    if cur:
        out.append(cur)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "match_results" / "pin_save34_20261105"
                                         / "pin_save34_probe.txt"))
    ap.add_argument("--dir", default=TAG_DIR)
    args = ap.parse_args()

    d = PROGRESS / args.dir
    traces = []
    for f in sorted(d.glob("az_progress_seed*.txt")):
        m = NAME_RE.match(f.name)
        if m:
            traces.append((int(m.group(1)), 1 - int(m.group(2)), f))
    traces.sort()

    lines: list[str] = []

    def P(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    P(f"# pin 攒钱行为探针（{args.dir}）")
    P(f"# trace = {len(traces)} 局；后缀 _p<k> = A(unified_single) 座位 ⇒ pin 座位 = 1−k")
    games = []
    diverge_total = bad_total = 0
    for seed, pin_side, f in traces:
        g = replay_trace(f, pin_side)
        games.append(g)
        diverge_total += g["diverge"]
        bad_total += g["bad_lines"]
        P(f"  seed{seed} pin=p{pin_side}  回合={g['rounds']:4d} 决策点={len(g['rows']):4d} "
          f"divergence={g['diverge']} bad_lines={g['bad_lines']}  {g['terminal'][:60]}")
    P()
    if diverge_total or bad_total:
        P(f"!! replay 校验失败 divergence={diverge_total} bad_lines={bad_total} ⟹ 下表不可信")
    else:
        P("=== replay 校验：总 divergence=0（逐回合 round/HP/coins 全对）===")

    pin = [r for g in games for r in g["rows"]]
    uni = [r for g in games for r in g["opp_rows"]]
    n_pin, n_uni = len(pin), len(uni)
    P(f"\npin 决策点 {n_pin}；unified_single(对手) 决策点 {n_uni}")

    # ── §2.1 硬币分布 ────────────────────────────────────────────────────
    P("\n## §1 金币分布（每个我方回合 = 一个决策点）")
    P(f"  {'arm':<16}{'决策点':>7}{'mean':>7}{'中位':>6}{'p10':>5}{'p25':>5}{'p75':>5}"
      f"{'p90':>5}{'≥90':>9}{'≥60':>8}{'<15':>8}")
    for name, rows in (("pin", pin), ("unified_single", uni)):
        cs = [r["coins"] for r in rows]
        P(f"  {name:<16}{len(cs):>7}{statistics.mean(cs):>7.1f}{q(cs, .5):>6.0f}"
          f"{q(cs, .1):>5.0f}{q(cs, .25):>5.0f}{q(cs, .75):>5.0f}{q(cs, .9):>5.0f}"
          f"{pct(sum(1 for c in cs if c >= 90), len(cs)):>8.2f}%"
          f"{pct(sum(1 for c in cs if c >= 60), len(cs)):>7.2f}%"
          f"{pct(sum(1 for c in cs if c < 15), len(cs)):>7.2f}%")
    edges = [0, 15, 30, 45, 60, 90, 120, 150, 200, 10 ** 6]
    labels = ["0-14", "15-29", "30-44", "45-59", "60-89", "90-119", "120-149", "150-199", "200+"]
    P("\n  直方图（占该 arm 决策点 %）：")
    P("  " + " " * 16 + "".join(f"{lab:>9}" for lab in labels))
    for name, rows in (("pin", pin), ("unified_single", uni)):
        cs = [r["coins"] for r in rows]
        cnt = [sum(1 for c in cs if edges[i] <= c < edges[i + 1]) for i in range(len(labels))]
        P(f"  {name:<16}" + "".join(f"{pct(c, len(cs)):8.2f}%" for c in cnt))

    # ── §2.2 动作构成 ────────────────────────────────────────────────────
    P("\n## §2 动作构成（每回合实际发出的 op；一回合 ≥2 类记 mixed）")
    kinds = ["hold", "build", "downgrade", "upgrade", "lightning", "mixed", "other"]
    P(f"  {'arm':<16}{'决策点':>7}" + "".join(f"{k:>11}" for k in kinds) +
      f"{'净花钱':>10}{'闪电次数':>9}")
    for name, rows in (("pin", pin), ("unified_single", uni)):
        cnt = {k: sum(1 for r in rows if r["act"] == k) for k in kinds}
        spend = sum(r["spend"] for r in rows)
        P(f"  {name:<16}{len(rows):>7}" +
          "".join(f"{cnt[k]:>6}({pct(cnt[k], len(rows)):4.1f}%)" for k in kinds) +
          f"{spend:>10d}{cnt['lightning']:>9d}")

    # ── §2.3 金币 × 动作（HOLD 率）──────────────────────────────────────
    P("\n## §3 HOLD 率 vs 金币（pin）：有得选却不动 = 主动攒")
    P(f"  {'coins':<10}{'决策点':>7}{'HOLD':>8}{'HOLD%':>8}{'build':>7}{'down':>7}"
      f"{'light':>7}{'中位 spend':>11}{'中位 n_opt':>11}")
    for i, lab in enumerate(labels):
        sub = [r for r in pin if edges[i] <= r["coins"] < edges[i + 1]]
        if not sub:
            continue
        h = sum(1 for r in sub if r["act"] == "hold")
        P(f"  {lab:<10}{len(sub):>7}{h:>8}{pct(h, len(sub)):>7.1f}%"
          f"{sum(1 for r in sub if r['act'] == 'build'):>7}"
          f"{sum(1 for r in sub if r['act'] == 'downgrade'):>7}"
          f"{sum(1 for r in sub if r['act'] == 'lightning'):>7}"
          f"{statistics.median([r['spend'] for r in sub]):>11.1f}"
          f"{statistics.median([r['n_opt'] for r in sub]):>11.1f}")

    P("\n## §4 主动 vs 被动：HOLD 时菜单里到底有没有合法非 HOLD 选项")
    for name, rows in (("pin", pin), ("unified_single", uni)):
        hold = [r for r in rows if r["act"] == "hold"]
        n0 = sum(1 for r in hold if r["n_opt"] == 0)
        P(f"  [{name}] HOLD {len(hold)} 次 / {len(rows)}；其中 n_opt==0（**被动**，无任何合法选项）"
          f"{n0} = {pct(n0, len(hold)):.1f}%，n_opt≥1（**主动**）"
          f"{len(hold) - n0} = {pct(len(hold) - n0, len(hold)):.1f}%")
        # 细分：HOLD 且有 build / light
        P(f"        其中 opt_build={sum(1 for r in hold if r['opt_build'])}"
          f"  opt_light={sum(1 for r in hold if r['opt_light'])}"
          f"  opt_down={sum(1 for r in hold if r['opt_down'])}"
          f"  opt_upg={sum(1 for r in hold if r['opt_upg'])}")
    # 关键子集：闪电可放（cd==0 & coins≥90）时的动作选择
    P("\n## §5 关键时刻：闪电**可放**（cd==0 且 coins≥90）时 pin 选什么")
    for name, rows in (("pin", pin), ("unified_single", uni)):
        sub = [r for r in rows if r["opt_light"]]
        if not sub:
            P(f"  [{name}] 无样本")
            continue
        cnt = {k: sum(1 for r in sub if r["act"] == k) for k in kinds}
        P(f"  [{name}] n={len(sub)}：" + "  ".join(f"{k}={cnt[k]}({pct(cnt[k], len(sub)):.1f}%)"
                                                   for k in kinds if cnt[k]))
    P("\n  闪电已好但没放（cd==0，coins≥90）时 pin 的金币分布：")
    sub = [r for r in pin if r["opt_light"] and r["act"] != "lightning"]
    if sub:
        cs = [r["coins"] for r in sub]
        P(f"    n={len(sub)}  coins 中位={q(cs, .5):.0f} p90={q(cs, .9):.0f} max={max(cs)}"
          f"  ≥120={pct(sum(1 for c in cs if c >= 120), len(cs)):.1f}%")

    # ── §2.4 HOLD 连段 ──────────────────────────────────────────────────
    P("\n## §6 HOLD 连段：攒钱是不是一串 HOLD 然后放闪电")
    for name, rows in (("pin", pin), ("unified_single", uni)):
        by_game: dict = {}
        for r in rows:
            by_game.setdefault((r["seed"], r["side"]), []).append(r)
        all_runs = []
        for k, rs in by_game.items():
            rs = sorted(rs, key=lambda r: r["round"])
            for run in runs_of(rs, lambda r: r["act"] == "hold"):
                # 该段之后的第一手是什么
                nxt = next((r for r in rs if r["round"] > run[-1]["round"]), None)
                all_runs.append({"len": len(run), "start_coins": run[0]["coins"],
                                 "end_coins": run[-1]["coins"], "next": (nxt or {}).get("act")})
        if not all_runs:
            continue
        L = [r["len"] for r in all_runs]
        P(f"  [{name}] HOLD 段 {len(all_runs)} 个；长度 中位={q(L, .5):.0f} mean={statistics.mean(L):.1f} "
          f"p90={q(L, .9):.0f} max={max(L)}；长度≥5 的段占 {pct(sum(1 for x in L if x >= 5), len(L)):.1f}%")
        nxt_cnt: dict = {}
        for r in all_runs:
            nxt_cnt[r["next"]] = nxt_cnt.get(r["next"], 0) + 1
        P("       段后第一手：" + "  ".join(f"{k or 'EOF'}={v}({pct(v, len(all_runs)):.1f}%)"
                                            for k, v in sorted(nxt_cnt.items(), key=lambda kv: -kv[1])))
        # 只看"段末 coins ≥ 90"的段（即攒够了）
        rich = [r for r in all_runs if r["end_coins"] >= 90]
        P(f"       段末 coins≥90 的段 {len(rich)}（占 {pct(len(rich), len(all_runs)):.1f}%）；"
          f"其中下一手是闪电 {sum(1 for r in rich if r['next'] == 'lightning')}")

    # 闪电之前的连续 HOLD 长度
    by_game: dict = {}
    for r in pin:
        by_game.setdefault((r["seed"], r["side"]), []).append(r)
    pre_hold = []
    for k, rs in by_game.items():
        rs = sorted(rs, key=lambda r: r["round"])
        for i, r in enumerate(rs):
            if r["act"] != "lightning":
                continue
            j = i - 1
            c = 0
            while j >= 0 and rs[j]["act"] == "hold":
                c += 1
                j -= 1
            pre_hold.append({"n": c, "coins": r["coins"]})
    if pre_hold:
        ns = [x["n"] for x in pre_hold]
        P(f"  [pin] 每次闪电之前的**连续 HOLD 长度**：n={len(ns)} 中位={q(ns, .5):.0f} "
          f"mean={statistics.mean(ns):.1f}  =0 的占 {pct(sum(1 for x in ns if x == 0), len(ns)):.1f}%"
          f"  ≥3 的占 {pct(sum(1 for x in ns if x >= 3), len(ns)):.1f}%")
        P(f"        闪电当回合 coins 中位={q([x['coins'] for x in pre_hold], .5):.0f} "
          f"min={min(x['coins'] for x in pre_hold)} max={max(x['coins'] for x in pre_hold)}")

    # ── §2.5 从"够 90"到"花掉"的滞后 ───────────────────────────────────
    P("\n## §7 coins≥90 的持续性与花掉方式（pin）")
    rich_runs = []
    for k, rs in by_game.items():
        rs = sorted(rs, key=lambda r: r["round"])
        for run in runs_of(rs, lambda r: r["coins"] >= 90):
            rich_runs.append(run)
    if rich_runs:
        L = [len(x) for x in rich_runs]
        P(f"  coins≥90 的连段 {len(rich_runs)} 个；长度 中位={q(L, .5):.0f} mean={statistics.mean(L):.1f} "
          f"max={max(L)}；长度==1 占 {pct(sum(1 for x in L if x == 1), len(L)):.1f}%"
          f"  ≥3 占 {pct(sum(1 for x in L if x >= 3), len(L)):.1f}%")
        # 这些段的第一回合做了什么（是"刚过 90 就花"还是"过 90 还在 HOLD"）
        first = [run[0] for run in rich_runs]
        cnt = {k: sum(1 for r in first if r["act"] == k) for k in kinds}
        P("  达 90 当回合的动作：" + "  ".join(f"{k}={cnt[k]}({pct(cnt[k], len(first)):.1f}%)"
                                              for k in kinds if cnt[k]))
        inside = [r for run in rich_runs for r in run]
        h = sum(1 for r in inside if r["act"] == "hold")
        P(f"  全部 coins≥90 决策点中 HOLD {h}/{len(inside)} = {pct(h, len(inside)):.1f}%"
          f"（cd==0 时 {pct(sum(1 for r in inside if r['act'] == 'hold' and r['cd'] == 0), max(1, sum(1 for r in inside if r['cd'] == 0))):.1f}%）")
        P(f"  coins≥90 且 cd>0（闪电没好 ⇒ 钱用不掉）占 coins≥90 的 "
          f"{pct(sum(1 for r in inside if r['cd'] > 0), len(inside)):.1f}%")

    # ── §2.7 金币收支分解 ────────────────────────────────────────────────
    P("\n## §9 金币收支分解（op 级计数 + 每回合隐含收入）")
    OT_NAME = {11: "build", 12: "upgrade", 13: "downgrade", 21: "lightning"}
    for name, rows in (("pin", pin), ("unified_single", uni)):
        cnt = {}
        inc = {}
        for r in rows:
            for t, _i in r["spend_by_op"]:
                cnt[t] = cnt.get(t, 0) + 1
                inc[t] = inc.get(t, 0) + int(_i)
        P(f"  [{name}] op 级计数：" + "  ".join(f"{OT_NAME.get(t, t)}={cnt[t]}(净{inc[t]:+d})"
                                              for t in sorted(cnt)))
        tot_spend = sum(r["spend"] for r in rows)
        dcoin = 0
        for r, rn in zip(rows, rows[1:]):
            if rn["round"] == r["round"] + 1:
                dcoin += rn["coins"] - r["coins"]
        # 收入速率：只看**这一回合什么 op 都没发**的相邻回合对 ⇒ Δcoins 就是纯收入
        inc_by, n_by = {}, {}
        for r, rn in zip(rows, rows[1:]):
            if rn["round"] != r["round"] + 1 or r["n_ops"] or rn["n_ops"]:
                continue
            k = (rn["round"] // 50) * 50
            inc_by[k] = inc_by.get(k, 0) + (rn["coins"] - r["coins"])
            n_by[k] = n_by.get(k, 0) + 1
        inc_rate = statistics.mean([(rn["coins"] - r["coins"])
                                    for r, rn in zip(rows, rows[1:])
                                    if rn["round"] == r["round"] + 1
                                    and not r["n_ops"] and not rn["n_ops"]] or [0.0])
        P(f"       实测纯收入速率（相邻两回合都不出招）≈ **{inc_rate:.2f} 币/回合**；"
          f"ΣΔcoins = {dcoin:+d}（{len(rows)} 回合）")
        P(f"       花掉 / 挣到 ≈ {100.0 * -tot_spend / max(1.0, inc_rate * len(rows)):.1f}%"
          f"（挣到 ≈ {inc_rate * len(rows):.0f} 币）")

    # ── §2.8 逐局明细 ────────────────────────────────────────────────────
    P("\n## §8 逐局：pin 的末态与胜率")
    P(f"  {'seed':>5}{'pin座位':>7}{'回合':>5}{'pin胜':>6}{'pin决策点':>9}{'coins≥90':>10}"
      f"{'中位coins':>10}{'闪电':>5}{'建塔':>5}{'降级':>5}{'HOLD':>6}")
    w = 0
    for g in games:
        rs = g["rows"]
        if not rs:
            continue
        won = f"winner={g['pin_side']}" in (g["terminal"] or "")
        w += int(won)
        cnt = {k: sum(1 for r in rs if r["act"] == k) for k in kinds}
        P(f"  {g['seed']:>5}{g['pin_side']:>7}{g['rounds']:>5}{('胜' if won else '负'):>5}"
          f"{len(rs):>9}{sum(1 for r in rs if r['coins'] >= 90):>10}"
          f"{statistics.median([r['coins'] for r in rs]):>10.0f}"
          f"{cnt['lightning']:>5}{cnt['build']:>5}{cnt['downgrade']:>5}{cnt['hold']:>6}")
    P(f"  pin 战绩 {w}W-{len(games) - w}L")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}", flush=True)
    return 0 if diverge_total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
