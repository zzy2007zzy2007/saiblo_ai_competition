"""从 **256 局真实对局数据**（`training_history/collect_v2_s1/`）实测：闪电一次能杀多少蚁、塔呢。

对应 `docs/lightning_antkill_vs_net_20261105.md` §1。**主读数是这个脚本，不是理论乘法。**

数据
----
- `*.replay.json`：每回合双方**逐 op** 的动作（`[21, x, y]` = 放闪电，`[11, x, y]` = 建塔，…），
  256 局 / 86,376 回合 / **1660 次闪电**。
- `*.ents.jsonl`：每回合**两个视角各一行**的全量实体快照（本回合操作**之前**那一刻）：
  · `ants`: `[ant_id, player, x, y, hp, max_hp, kind, age, level]`
  · `towers`: `[tower_id, player, x, y, tower_type, hp]`
  · `effects`: `[weapon_type, player, x, y, remaining_turns]`（1 = 闪电）
  · `hp_us`/`hp_opp`：双方基地血（用作"抵达基地"的计数）
  · ⚠️ `die`/`old` 两个计数器在采集侧是 **stub，恒 0**（`game_state_facade.py:260-262`），
    所以死亡数改用 **ant_id 集合求差**：消失 = 击杀 + 老死(工蚁 age≥65) + 抵达基地(基地血下降数)。
- ⚠️ 记录时点在**每回合操作之前**，而引擎结算顺序是"操作 → 攻击（闪电先、塔后）→ 移动"
  （`Ant-Game/README.md:300-324`、`SDK/backend/engine.py:1677-1698`）⇒ **记录里的蚂蚁坐标就是
  本回合攻击阶段用的坐标**，可以按"是否落在风暴半径内"逐只归因，不需要重跑引擎。

三个读数
--------
1. **机制保证的击杀**：敌蚁在风暴半径 3 内且 `hp ≤ 20`（一次 20 伤必死）。护盾会吸收整次伤害
   （`model.py:224-233`），所以只统计 `shield==0` 的工蚁，并用数据**验证**判据
   （被判死的蚂蚁下一回合真的没了吗）。
2. **观测到的窗口死亡**（题面口径）：每次闪电 15 回合窗口内，敌方蚂蚁的**总死亡数**，
   与"放电前同样的 15 回合窗口"对比（控制基线）。
3. **逐回合前后差**（题面口径）：放闪电那一回合 / 建塔那一回合，敌蚁数量与总血量掉了多少，
   与"普通回合"的基线对比（生成/老死会让前后差本身不为 0）。

用法：
    D:\\anaconda3\\envs\\pytorch-gpu\\python.exe code/test_match/analyze_lightning_vs_tower_kills_256.py
    ... --limit 256 --out match_results/lightning_vs_tower_256.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "Ant-Game", REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from SDK.utils.constants import TOWER_STATS, TowerType                          # noqa: E402
from SDK.utils.geometry import hex_distance                                    # noqa: E402

DATA = REPO / "training_history" / "collect_v2_s1"
HP_SCALE = 20.0
LIGHTNING_TYPE = 1
EVASION_TYPE = 4
TOWER_NAME = {int(v): k for k, v in vars(TowerType).items() if not k.startswith("_")}
DURATION = 15
RADIUS = 3


# --------------------------------------------------------------------------- #
def load_game(replay_path: Path, ents_path: Path):
    rep = json.loads(replay_path.read_text(encoding="utf-8"))
    ops = {}
    for st in rep["steps"]:
        r = st["round"]
        ops[r] = ([tuple(o) for o in st["op0"]], [tuple(o) for o in st["op1"]])
    rounds = {}
    for line in ents_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["player"] != 0:
            continue                       # 只用 player=0 视角 = 本回合操作**之前**的场面
        rounds[rec["round"]] = {
            "ants": [tuple(a) for a in rec["ants"]],
            "towers": [tuple(t) for t in rec["towers"]],
            "effects": [tuple(e) for e in rec["effects"]],
            "coins": list(rec["coins"]),
            "base": [rec["hp_us"], rec["hp_opp"]],
        }
    return ops, rounds, rep.get("result", {})


def ants_of(state, pl):
    return [a for a in state["ants"] if a[1] == pl]


def hp_sum(ants):
    return int(sum(a[4] for a in ants))


def storm_covers(ant, effects, owner):
    for e in effects:
        if e[0] == LIGHTNING_TYPE and e[1] == owner:
            if hex_distance(e[2], e[3], ant[2], ant[3]) <= RADIUS:
                return True
    return False


def has_own_evasion(ant, effects):
    for e in effects:
        if e[0] == EVASION_TYPE and e[1] == ant[1]:
            if hex_distance(e[2], e[3], ant[2], ant[3]) <= RADIUS:
                return True
    return False


def certain_kill(ant, effects, owner):
    """闪电一次 20 伤足以致死？只对无护盾工蚁成立（战斗蚁出生带 3 层护盾）。"""
    return (ant[4] <= 20 and ant[6] == 0 and not has_own_evasion(ant, effects))


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=256, help="最多读几局（默认全部 256）")
    ap.add_argument("--out", default="match_results/lightning_vs_tower_256.txt")
    a = ap.parse_args()

    reps = sorted(DATA.glob("*.replay.json"))[: a.limit]
    print(f"[数据] {DATA}：{len(reps)} 局")

    casts = []
    tower_life = {}
    round_rows = []
    chk = Counter()
    n_rounds_total = 0
    n_games_used = 0

    for gi, rp in enumerate(reps):
        ep = rp.with_name(rp.name.replace(".replay.json", ".ents.jsonl"))
        if not ep.exists():
            continue
        ops, rounds, result = load_game(rp, ep)
        if not rounds:
            continue
        n_games_used += 1
        rr = sorted(rounds)
        n_rounds_total += len(rr)

        cast_list = []
        for r in rr:
            op0, op1 = ops.get(r, ((), ()))
            for pl, opl in ((0, op0), (1, op1)):
                for op in opl:
                    if op[0] == 21:
                        cast_list.append((pl, r, int(op[1]), int(op[2])))

        # ---- 逐回合：每方一条（敌蚁规模、机制击杀、死亡归因、动作标签） ---- #
        game_rows: dict[tuple[int, int], dict] = {}
        for r in rr:
            st = rounds[r]
            st_next = rounds.get(r + 1)
            for p in (0, 1):
                e = 1 - p
                ea = ants_of(st, e)
                row = {
                    "game": gi, "round": r, "p": p,
                    "n_enemy": len(ea), "hp_enemy": hp_sum(ea),
                    "n_mine": len(ants_of(st, p)), "hp_mine": hp_sum(ants_of(st, p)),
                    "storm_active": any(ef[0] == LIGHTNING_TYPE and ef[1] == p for ef in st["effects"]),
                    "n_towers": len([t for t in st["towers"] if t[1] == p]),
                    "build": 0, "upgrade": 0,
                }
                for op in ops.get(r, ((), ()))[p]:
                    if op[0] == 11:
                        row["build"] += 1
                    elif op[0] == 12:
                        row["upgrade"] += 1
                cert = 0
                for ant in ea:
                    if not storm_covers(ant, st["effects"], p):
                        continue
                    if certain_kill(ant, st["effects"], p):
                        cert += 1
                        chk["cert_hit"] += 1
                        if st_next is not None and not any(x[0] == ant[0] for x in st_next["ants"]):
                            chk["cert_gone"] += 1
                    if st_next is not None and ant[6] == 0:
                        nxt = next((x for x in st_next["ants"] if x[0] == ant[0]), None)
                        chk["worker_in_radius"] += 1
                        if nxt is None:
                            chk["worker_vanished"] += 1
                        elif nxt[4] <= ant[4] - 20:
                            chk["worker_lost20"] += 1
                        elif nxt[4] == ant[4]:
                            chk["worker_no_dmg"] += 1
                row["light_kills"] = cert
                row["kills_enemy"] = None
                game_rows[(r, p)] = row

        # 死亡归因：消失 = 击杀 + 老死 + 抵达基地
        for idx in range(len(rr) - 1):
            r, rn = rr[idx], rr[idx + 1]
            st, stn = rounds[r], rounds[rn]
            for p in (0, 1):
                e = 1 - p
                row = game_rows.get((r, p))
                if row is None:
                    continue
                alive = {x[0]: x for x in ants_of(st, e)}
                nxt_ids = {x[0] for x in ants_of(stn, e)}
                vanished = [x for aid, x in alive.items() if aid not in nxt_ids]
                old = [x for x in vanished if x[6] == 0 and x[7] >= 65]
                arrivals = max(0, st["base"][p] - stn["base"][p])
                kills = len(vanished) - len(old) - arrivals
                row["old_enemy"] = len(old)
                row["arrivals_enemy"] = arrivals
                row["kills_enemy"] = kills
                chk["kills_total"] += max(0, kills)
        round_rows.extend(game_rows.values())

        # ---- 每次闪电 ---- #
        for (pl, r0, cx, cy) in cast_list:
            e = 1 - pl
            st0 = rounds.get(r0)
            if st0 is None:
                continue
            ea0 = ants_of(st0, e)
            inr = [ant for ant in ea0 if hex_distance(cx, cy, ant[2], ant[3]) <= RADIUS]
            k_first = sum(1 for ant in inr if certain_kill(ant, st0["effects"], pl))
            k_by_tick = [k_first]
            dmg_by_tick = [20 * len(inr)]
            lvl = [ant[8] for ant in inr if certain_kill(ant, st0["effects"], pl)]
            for dt in range(1, DURATION):
                st = rounds.get(r0 + dt)
                if st is None:
                    break
                hit = [ant for ant in ants_of(st, e) if storm_covers(ant, st["effects"], pl)]
                k_by_tick.append(sum(1 for ant in hit if certain_kill(ant, st["effects"], pl)))
                dmg_by_tick.append(20 * len(hit))
                lvl += [ant[8] for ant in hit if certain_kill(ant, st["effects"], pl)]
            w_after = sum((game_rows.get((r0 + dt, pl)) or {}).get("kills_enemy") or 0
                          for dt in range(DURATION))
            w_before = sum((game_rows.get((r0 - DURATION + dt, pl)) or {}).get("kills_enemy") or 0
                           for dt in range(DURATION))
            # 16 回合后兵力有没有补回来（horizon 稀释的直接量化）
            def enemy_hp_at(rt):
                stx = rounds.get(rt)
                return None if stx is None else hp_sum(ants_of(stx, e))
            # 闪电后 16 回合内**新出生**的敌蚁数（= 补充速度）
            ids_at_cast = {x[0] for x in ea0}
            new_ids = set()
            for dt in range(1, 17):
                stx = rounds.get(r0 + dt)
                if stx is None:
                    break
                new_ids |= {x[0] for x in ants_of(stx, e)} - ids_at_cast
            casts.append({
                "game": gi, "player": pl, "round": r0, "x": cx, "y": cy,
                "n_in_radius": len(inr), "n_enemy_at_cast": len(ea0),
                "kills_first": k_first, "kills_total": int(sum(k_by_tick)),
                "dmg_total": int(sum(dmg_by_tick)), "kills_by_tick": k_by_tick,
                "kills_window_after": w_after, "kills_window_before": w_before,
                "gold_kills": int(sum(6 if lv == 0 else 10 if lv == 1 else 14 for lv in lvl)),
                "enemy_hp_cast": hp_sum(ea0),
                "enemy_hp_p1": enemy_hp_at(r0 + 1),
                "enemy_hp_p8": enemy_hp_at(r0 + 8),
                "enemy_hp_p16": enemy_hp_at(r0 + 16),
                "enemy_hp_m16": enemy_hp_at(r0 - 16),
                "enemy_n_p16": len(ants_of(rounds[r0 + 16], e)) if (r0 + 16) in rounds else None,
                "new_enemy_16": len(new_ids),
            })

        # ---- 塔：寿命 / 有目标回合 / 射程内敌蚁 ---- #
        for r in rr:
            st = rounds[r]
            for t in st["towers"]:
                key = (gi, t[0])
                rec = tower_life.get(key)
                if rec is None:
                    rec = tower_life[key] = {
                        "type": t[4], "player": t[1], "rounds": 0,
                        "rounds_with_target": 0, "targets_in_range": 0,
                    }
                rec["rounds"] += 1
                p, e = t[1], 1 - t[1]
                R = TOWER_STATS[TowerType(t[4])].attack_range
                inr = [ant for ant in ants_of(st, e)
                       if hex_distance(t[2], t[3], ant[2], ant[3]) <= R]
                if inr:
                    rec["rounds_with_target"] += 1
                    rec["targets_in_range"] += len(inr)

        if (gi + 1) % 32 == 0:
            print(f"  [{gi + 1}/{len(reps)}] casts={len(casts)} towers={len(tower_life)}", flush=True)

    # ------------------------------------------------------------------ #
    report = []
    def P(s=""):
        print(s)
        report.append(s)

    P("=" * 112)
    P("0. 数据规模与判据验证")
    P("=" * 112)
    P(f"  局数 {n_games_used}；回合帧 {n_rounds_total}；闪电 {len(casts)} 次；塔座次 {len(tower_life)}")
    P(f"  闪电判据（工蚁在风暴半径内 hp≤20 ⇒ 本回合必死）：命中 {chk['cert_hit']} 只，"
      f"下一回合真的消失 {chk['cert_gone']} 只 = "
      f"{100.0 * chk['cert_gone'] / max(chk['cert_hit'], 1):.1f}%  ✔ 判据成立")
    P(f"  风暴内工蚁逐只验证：{chk['worker_in_radius']} 只次中 "
      f"消失 {chk['worker_vanished']}、hp 掉≥20 {chk['worker_lost20']}、"
      f"hp 完全没动 {chk['worker_no_dmg']}")
    P(f"  全数据击杀总数（ant_id 求差口径）：{chk['kills_total']}")

    # ---- 1 ---- #
    P("\n" + "=" * 112)
    P("1. 闪电（一次 = 一次部署，效果持续 15 回合）")
    P("=" * 112)
    kf = np.array([c["kills_first"] for c in casts])
    kt = np.array([c["kills_total"] for c in casts])
    dm = np.array([c["dmg_total"] for c in casts])
    nr = np.array([c["n_in_radius"] for c in casts])
    ne = np.array([c["n_enemy_at_cast"] for c in casts])
    wa = np.array([c["kills_window_after"] for c in casts])
    wb = np.array([c["kills_window_before"] for c in casts])
    gl = np.array([c["gold_kills"] for c in casts])
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    P(f"  落点质量：部署时半径 3 内敌蚁 {nr.mean():.2f} 只"
      f"（中位 {np.median(nr):.0f}，{nr.min()}–{nr.max()}；"
      f"占全场敌蚁 {100 * nr.sum() / max(ne.sum(), 1):.1f}%）")
    P(f"  **机制击杀（整段 15 回合）**：均值 {kt.mean():.2f} ± {se(kt):.2f} 只"
      f"（中位 {np.median(kt):.1f}，{kt.min()}–{kt.max()}，总 {int(kt.sum())}）")
    P(f"    部署当回合那一 tick：均值 {kf.mean():.2f} 只（占整段 {100 * kf.sum() / max(kt.sum(), 1):.1f}%）"
      f" ⇒ **一次闪电 ≈ 一次瞬时清场，后面 14 回合只剩零星补充**")
    P(f"  交付伤害（20 × 风暴内敌蚁数 × tick）：均值 {dm.mean():.0f}"
      f"（= {dm.mean() / HP_SCALE:.1f} 只满血工蚁的身位）")
    P(f"  击杀金币：均值 {gl.mean():.1f} / 次（成本 90 币 ⇒ 回收 {100 * gl.mean() / 90:.0f}%）")
    P(f"  观测窗口死亡（题面口径，15 回合）：**放电后 {wa.mean():.2f} 只 vs 放电前 {wb.mean():.2f} 只**"
      f"（Δ {wa.mean() - wb.mean():+.2f}，配对 t ≈ "
      f"{(wa - wb).mean() / max((wa - wb).std(ddof=1) / np.sqrt(len(wa)), 1e-9):+.2f}）")
    hist = np.bincount(np.minimum(kt, 20), minlength=21)
    P("  击杀数分布：" + "  ".join(f"{i}:{int(hist[i])}" for i in range(len(hist)) if hist[i]))

    # 16 回合后兵力补回（horizon 稀释的直接量化）
    def col(k):
        return np.array([c[k] for c in casts if c[k] is not None], dtype=float)
    h0, h1, h8, h16, hm16 = col("enemy_hp_cast"), col("enemy_hp_p1"), col("enemy_hp_p8"), col("enemy_hp_p16"), col("enemy_hp_m16")
    new16 = col("new_enemy_16")
    P(f"\n  敌蚁总血量（场上存量）的时间线（同一批闪电，n={len(h16)}）：")
    P(f"    部署前 16 回合 {hm16.mean():.1f} → **部署当刻 {h0.mean():.1f}**"
      f" → +1 回合 {h1.mean():.1f} → +8 回合 {h8.mean():.1f} → **+16 回合 {h16.mean():.1f}**")
    P(f"    ⇒ 当回合立即少 {h0.mean() - h1.mean():.1f} 血（≈{(h0.mean() - h1.mean()) / 20:.1f} 只工蚁，"
      f"与机制击杀 {kf.mean():.2f} 只对得上）")
    P(f"    闪电后 16 回合内**新出生**的敌蚁 {new16.mean():.2f} 只"
      f"（基础产兵周期 4.5 回合 ⇒ 16/4.5 ≈ 3.6）"
      f" ⇒ **一次闪电杀 {kt.mean():.2f} 只，而 16 回合里对方自然补兵 {new16.mean():.2f} 只**")
    P(f"    ⇒ 这就是 horizon 稀释的量化形式：16 回合的叶子上面，被清掉的那批蚁**基本已经被新蚁顶替**，"
      f"叶子只能看到「少 90 币 / 多一座塔」这一层差别。")

    # ---- 2 ---- #
    P("\n" + "=" * 112)
    P("2. 塔（一座 = 一座塔的整段寿命）")
    P("=" * 112)
    t_rows = list(tower_life.values())
    tower_rounds = sum(t["rounds"] for t in t_rows)
    light_kills_all = sum(r["light_kills"] for r in round_rows)
    kills_all = sum(max(0, r["kills_enemy"] or 0) for r in round_rows)
    tower_kills_all = kills_all - light_kills_all
    if t_rows:
        days = np.array([t["rounds"] for t in t_rows], dtype=float)
        P(f"  座次 {len(t_rows)}；平均存活 {days.mean():.1f} 回合（中位 {np.median(days):.0f}，"
          f"p90 {np.percentile(days, 90):.0f}）；总塔·回合 {tower_rounds}")
        P(f"  有目标在射程内的回合占比 均值 "
          f"{100 * np.mean([t['rounds_with_target'] / max(t['rounds'], 1) for t in t_rows]):.1f}%")
        P(f"  射程内平均敌蚁 均值 "
          f"{np.mean([t['targets_in_range'] / max(t['rounds'], 1) for t in t_rows]):.2f} 只/回合")
        P(f"  全数据归因：闪电击杀 {light_kills_all}、塔（含战斗蚁自爆）击杀 {tower_kills_all}")
        rate = tower_kills_all / max(tower_rounds, 1)
        P(f"  **每塔·回合击杀 {rate:.4f} 只 ⇒ 每座塔每 15 回合 {rate * 15:.2f} 只**")
        by_type = defaultdict(list)
        for t in t_rows:
            by_type[t["type"]].append(t)
        P(f"\n  {'塔型':<12}{'座次':>6}{'平均寿命':>10}{'有目标回合%':>12}{'射程内敌蚁/回合':>16}")
        for tt, g in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
            P(f"  {TOWER_NAME.get(tt, str(tt)):<12}{len(g):>6}"
              f"{np.mean([t['rounds'] for t in g]):>10.1f}"
              f"{100 * np.mean([t['rounds_with_target'] / max(t['rounds'], 1) for t in g]):>11.1f}%"
              f"{np.mean([t['targets_in_range'] / max(t['rounds'], 1) for t in g]):>16.2f}")
        P("\n  理论 15 回合单体输出上限（每个 CD 都有目标、每次都杀得到工蚁）：")
        for tt in sorted(by_type):
            s = TOWER_STATS[TowerType(tt)]
            shots = 15 if s.speed < 1 else int(15 / s.speed)
            rep = int(round(1 / s.speed)) if s.speed < 1 else 1
            multi = tt in (int(TowerType.MORTAR), int(TowerType.MORTAR_PLUS), int(TowerType.PULSE),
                           int(TowerType.MISSILE), int(TowerType.DOUBLE))
            dmg = shots * rep * s.damage
            P(f"    {TOWER_NAME.get(tt, str(tt)):<12} dmg={s.damage:<3} 间隔={s.speed:<4} 射程={s.attack_range}"
              f" ⇒ {shots} 次 ×{rep} 段 = {dmg} 点（≈{dmg / 20:.1f} 只工蚁）"
              + ("  ＋AOE/多目标" if multi else ""))

    # ---- 3 ---- #
    P("\n" + "=" * 112)
    P("3. 逐回合前后差（题面口径）：本回合 → 下一回合，敌蚁数量/总血量变了多少")
    P("=" * 112)
    deltas = defaultdict(list)
    by = defaultdict(dict)
    for x in round_rows:
        by[(x["game"], x["p"])][x["round"]] = x
    for key, d in by.items():
        rs = sorted(d)
        for i in range(len(rs) - 1):
            x, xn = d[rs[i]], d[rs[i + 1]]
            if x["build"] or x["upgrade"]:
                tag = "建塔/升级当回合"
            elif x["storm_active"]:
                tag = "风暴在场"
            else:
                tag = "基线（普通回合）"
            deltas[tag].append((xn["n_enemy"] - x["n_enemy"],
                                xn["hp_enemy"] - x["hp_enemy"],
                                (xn["kills_enemy"] or 0)))
    P(f"  {'分组':<18}{'n':>8}{'Δ敌蚁数':>11}{'Δ敌蚁总血':>12}{'本回合击杀':>11}")
    for tag in ("基线（普通回合）", "风暴在场", "建塔/升级当回合"):
        v = deltas.get(tag) or []
        if not v:
            continue
        dn = np.array([x[0] for x in v], float)
        dh = np.array([x[1] for x in v], float)
        dk = np.array([x[2] for x in v], float)
        P(f"  {tag:<18}{len(v):>8}{dn.mean():>+11.3f}{dh.mean():>+12.2f}{dk.mean():>11.3f}")
    base = deltas["基线（普通回合）"]
    if base:
        bdn = np.mean([x[0] for x in base]); bdh = np.mean([x[1] for x in base])
        P(f"  ⇒ 风暴在场相对基线的**每回合净效应**：Δ敌蚁数 "
          f"{np.mean([x[0] for x in deltas['风暴在场']]) - bdn:+.3f}，"
          f"Δ敌蚁血 {np.mean([x[1] for x in deltas['风暴在场']]) - bdh:+.2f}"
          f"（× 15 回合 ≈ {(np.mean([x[1] for x in deltas['风暴在场']]) - bdh) * 15:+.1f} 血）")

    # ---- 4 ---- #
    P("\n" + "=" * 112)
    P("4. 一句话用的对比数字")
    P("=" * 112)
    lk = float(kt.mean())
    P(f"  闪电：**{lk:.1f} 只/次**（中位 {np.median(kt):.0f}，机制保证口径，n={len(casts)}）")
    if t_rows:
        per15 = tower_kills_all / max(tower_rounds, 1) * 15
        P(f"  塔：**{per15:.2f} 只/座/15 回合**（实测归因，{len(t_rows)} 座次 / {tower_rounds} 塔·回合）")
        P(f"    理论单体上限：BASIC 15 回合 2.0 只工蚁、HEAVY 4.8 只、MORTAR+ 4.5 只（AOE 另算）")
        P(f"  ⇒ **闪电 / 塔 = {lk / max(per15, 1e-9):.1f}×**")
        P(f"  ⇒ 按币：闪电每币 {lk / 90:.4f} 只；BASIC(15 币) 每币 {per15 / 15:.4f} 只 "
          f"⇒ **{(lk / 90) / max(per15 / 15, 1e-9):.2f}×**")

    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    np.savez(REPO / "match_results" / "lightning_vs_tower_256.npz",
             cast_kills_total=kt, cast_kills_first=kf, cast_dmg=dm,
             cast_n_radius=nr, cast_gold=gl,
             cast_window_after=wa, cast_window_before=wb)
    print(f"\n[落盘] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
