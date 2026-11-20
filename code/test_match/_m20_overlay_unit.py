"""`AZAI_PPO_OVERLAY` 的**纯单进程**单测（不跑对局、不加载 ckpt）。

覆盖五件事：

1. **子开关解析**（`off` / `sniper` / `midfield` / `midfield,sniper` / `diag` / 未知 ⇒ 报错）；
2. **sniper 的四分支**判定与优先级（真对局里 ②③ 几乎触发不到：闪电 90 币、SNIPER 200 币，
   而 M20 里我们全场金币中位只有 48-86 ⇒ 只能靠假 facade 钉住）；
3. **midfield 的深度口径与剔除格数**（2026-11-19 **修正为 x 轴**）：`P0: dist=x−2` /
   `P1: dist=16−x` ⇒ 可建深度只有 **2..6 / 2..7**（旧版按 y 算 1..17 是**口径错误**）。
   `MAX_DIST=13`（旧默认）现在是**纯 no-op**；`MAX_DIST=5` 时 P0 剔掉 x=7,8（深度 5,6），
   即高地 x∈{4..8} 里的 **14** 格（每列 17 格 ⇒ 2×17=34 但 x=8 只有部分？—— 见下面真实计数）。
4. `diag` / `midfield` 单独打开时 **sniper 规则一条都不生效**（否则 O2a 的读数会被 sniper 污染）；
5. **M24 逐塔 HP 轨迹**（`_trace_towers` / `_sale_record` / `tower_records`）：建造回合反查、
   结束方式三分、引擎退款公式、以及 `tower_records` 必须是**纯函数**（不能把 alive 钉死）。

用法：`$P code/test_match/_m20_overlay_unit.py`（退出码 0 = 全过）
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load_bridge():
    spec = importlib.util.spec_from_file_location("ppo_bridge_for_unit", _HERE / "ppo_bridge_ai.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)          # 注意：import 时它会把 stdout 指到 stderr（协议流保护）
    return mod


BR = _load_bridge()


def CFG(*modes, max_dist=13):
    return {"modes": list(modes), "mode": ",".join(modes) or "off",
            "midfield": "midfield" in modes, "sniper": "sniper" in modes,
            "max_dist": int(max_dist), "quick_min": 60.0, "sniper_min": 200.0,
            "light_max": 200.0, "log_dir": ""}


class _Tower:
    """最小塔桩：`tower_type`（`level` 故意不给 ⇒ 走 `_tower_level` 的兜底推导）+ `tower_id`（寿命统计用）。"""

    _next = [0]

    def __init__(self, tower_type: int, tower_id: int | None = None) -> None:
        if tower_id is None:
            _Tower._next[0] += 1
            tower_id = _Tower._next[0]
        self.tower_type = int(tower_type)
        self.tower_id = int(tower_id)


class _State:
    def __init__(self, coins, towers=None, their_towers=0, round_index=0) -> None:
        self.coins = [int(coins), 0]
        self._towers = list(towers or [])
        self._their = int(their_towers)
        self.round_index = int(round_index)

    def towers_of(self, player: int):
        return self._towers if int(player) == 0 else [_Tower(0)] * self._their


class _Decider:
    def __init__(self) -> None:
        self.player, self.seed = 0, 7
        self.macro = tuple(range(24))


# ── M24：逐塔轨迹用的桩（`_TTower` 带 x/y/hp/max_hp；`_TState` 带 `ants_of`）──────────────
class _TTower:
    def __init__(self, tid: int, x: int, y: int, tt: int, hp: int, mx: int, level: int) -> None:
        self.tower_id = int(tid)
        self.x, self.y = int(x), int(y)
        self.tower_type = int(tt)
        self.hp, self.max_hp = int(hp), int(mx)
        self.level = int(level)


class _Ant:
    def __init__(self, x: int, y: int) -> None:
        self.x, self.y = int(x), int(y)


class _Op:
    """最小 op 桩：`op_type` + `arg0/arg1`（DOWNGRADE 的 arg0 = tower_id、BUILD 的 arg0/1 = x/y）。"""

    def __init__(self, op_type: int, arg0: int, arg1: int = 0) -> None:
        self.op_type, self.arg0, self.arg1 = int(op_type), int(arg0), int(arg1)


class _TState:
    def __init__(self, round_index: int, towers=None, enemies: int = 0) -> None:
        self.round_index = int(round_index)
        self.coins = [100, 100]
        self._towers = list(towers or [])
        #: `enemies` = 离第一座塔 `hex_distance ≤ 2` 的敌蚁数（用固定几个近格，保证 ≤2）
        _NEAR = [(6, 9), (7, 9), (6, 8), (5, 9), (7, 8), (6, 10)]
        self._ants = [_Ant(*_NEAR[i % len(_NEAR)]) for i in range(int(enemies))]

    def towers_of(self, player: int):
        return self._towers if int(player) == 0 else []

    def ants_of(self, player: int):
        return self._ants if int(player) == 1 else []


FAILED: list[str] = []
N_CHECK = [0]


def check(name: str, cond: bool, detail: str = "") -> None:
    N_CHECK[0] += 1
    print(("  ✓ " if cond else "  ✗ ") + name + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def main() -> int:
    AV_ALL = [(i, i) for i in range(24)]

    print("[unit] 1) 子开关解析（`AZAI_PPO_OVERLAY` 是逗号列表）")
    for raw, want in (("off", []), ("", []), ("sniper", ["sniper"]),
                      ("midfield", ["midfield"]), ("midfield,sniper", ["midfield", "sniper"]),
                      ("Sniper", ["sniper"]), ("diag", ["diag"])):
        os.environ["AZAI_PPO_OVERLAY"] = raw
        got = BR._overlay_cfg()["modes"]
        check(f"{raw!r} ⇒ {want}", got == want, str(got))
    os.environ["AZAI_PPO_OVERLAY"] = "midfield,sniper"
    c = BR._overlay_cfg()
    check("midfield,sniper ⇒ 两个开关都开", c["midfield"] and c["sniper"], str(c))
    try:
        os.environ["AZAI_PPO_OVERLAY"] = "bogus"
        BR._overlay_cfg()
        check("未知子开关 ⇒ SystemExit", False)
    except SystemExit:
        check("未知子开关 ⇒ SystemExit", True)
    os.environ["AZAI_PPO_OVERLAY"] = "off"

    print("[unit] 2) 深度口径 `build_dist_map`（**x 轴**：P0: x−2 / P1: 16−x）+ 剔除格数")
    import numpy as np

    from SDK.utils.constants import HIGHLAND_CELLS

    d0, d1 = BR.build_dist_map(0), BR.build_dist_map(1)
    check("P0 dist[x,:]==x-2", all(int(d0[x, 5]) == x - 2 for x in range(19)))
    check("P1 dist[x,:]==16-x", all(int(d1[x, 5]) == 16 - x for x in range(19)))
    check("P0 深度与 y 无关", all(int(d0[6, y]) == 4 for y in range(19)))
    # ⚠️ 高地是**稀疏走廊**（33 格/方）：P0 x∈[4,8]×y∈[1,17]（5×17=85 格被地形筛成 33）、
    #    P1 x∈[9,14]（6 列）。
    for player, want_depths in ((0, (2, 6)), (1, (2, 7))):
        mask = np.zeros((19, 19), dtype=bool)
        for (x, y) in HIGHLAND_CELLS[player]:
            mask[int(x), int(y)] = True
        dm = BR.build_dist_map(player)
        ds = sorted({int(dm[x, y]) for (x, y) in HIGHLAND_CELLS[player]})
        check(f"P{player} 可建深度 = {list(want_depths)}", (ds[0], ds[-1]) == want_depths, str(ds))
        # 旧默认 13 ⇒ 一格都剔不掉（**纯 no-op**，这是修正后必须显式记录的事实）
        blocked13 = int(mask.sum()) - int((mask & (dm < 13)).sum())
        check(f"P{player} + MAX_DIST=13 ⇒ 剔掉 0 格（旧默认已成 no-op）", blocked13 == 0, str(blocked13))
        for maxd in (5, 6):
            keep = mask & (dm < maxd)
            blocked = int(mask.sum()) - int(keep.sum())
            check(f"P{player} + MAX_DIST={maxd} ⇒ 只留 dist<{maxd}（剔 {blocked} 格，"
                  f"剩 {int(keep.sum())}/33）", blocked > 0 and bool(np.all(dm[keep] < maxd)))
        check(f"P{player} 被剔的格 dist 都 >= 5", bool(np.all(dm[mask & (dm >= 5)] >= 5)))

    print("[unit] 3) sniper 四分支（只在 sniper 打开时生效）")

    def ov(*m):
        return BR._SniperOverlay(_Decider(), CFG(*m))

    o = ov("sniper")
    o.begin_decision(_State(250, [_Tower(2)]), AV_ALL)
    check("③ coins=250 + 类8合法 ⇒ force 8",
          o.plan == {"branch": "sniper", "force": 8, "ban": ()}, str(o.plan))
    o = ov("sniper")
    o.begin_decision(_State(70, [_Tower(0)]), AV_ALL)
    check("① coins=70 + 只有 BASIC ⇒ force 5",
          o.plan == {"branch": "quick", "force": 5, "ban": ()}, str(o.plan))
    o = ov("sniper")
    o.begin_decision(_State(100, [_Tower(1)]), AV_ALL)
    check("② 有塔 + coins=100 ⇒ ban 17",
          o.plan == {"branch": "ban_light", "force": None, "ban": (17,)}, str(o.plan))
    check("② filter_av 真的剔掉 17", len(o.filter_av(AV_ALL)) == 23)
    o = ov("sniper")
    o.begin_decision(_State(70, []), [(23, 23)])
    check("① 门槛到但无目标 ⇒ policy + blocked.quick_no_target=1",
          o.plan["branch"] == "policy" and o.blocked["quick_no_target"] == 1, str(o.blocked))

    print("[unit] 4) `diag` / `midfield` 单独打开 ⇒ sniper 规则一条都不生效")
    for mode in ("diag", "midfield"):
        o = ov(mode)
        o.begin_decision(_State(250, [_Tower(2)]), AV_ALL)      # ③ 条件满足也不该动
        check(f"{mode}: 条件满足也不强制", o.plan == {"branch": "policy", "force": None, "ban": ()},
              str(o.plan))
        o = ov(mode)
        o.begin_decision(_State(100, [_Tower(1)]), AV_ALL)      # ② 条件满足也不该 ban
        check(f"{mode}: 不 ban 闪电", o.plan["ban"] == () and len(o.filter_av(AV_ALL)) == 24,
              str(o.plan))

    print("[unit] 5) 强制/委托 + 建塔距离直方图")
    o = ov("sniper")
    o.begin_decision(_State(70, [_Tower(0)]), AV_ALL)
    sentinel = 999

    def orig_pick(_logp, _mask):
        return sentinel

    check("force 时 _pick 返回该类槽位", o.pick(orig_pick, None, None) == 5)
    o2 = ov("diag")
    o2.begin_decision(_State(10, []), [(23, 23)])
    check("不 force 时 _pick 委托原函数", o2.pick(orig_pick, None, None) == sentinel)
    o3 = ov("midfield")
    o3._record_build_dist(6)           # P0：x=6 ⇒ 深度 4
    o3._record_build_dist(4)           # P0：x=4 ⇒ 深度 2
    check("P0 建塔深度直方图（x=6 ⇒ 4、x=4 ⇒ 2）", o3.build_dist_hist == {"4": 1, "2": 1},
          str(o3.build_dist_hist))
    o4 = ov("midfield")
    o4.player = 1                      # 换座位：深度 = 16 − x
    o4._record_build_dist(14)          # ⇒ 2
    check("P1 建塔深度直方图（x=14 ⇒ 2）", o4.build_dist_hist == {"2": 1}, str(o4.build_dist_hist))

    print("[unit] 6) M24 逐塔 HP 轨迹（建造回合反查 / 结束方式 / 引擎退款 / 纯函数）")
    from SDK.utils.constants import OperationType as OT

    _BUILD, _DOWN = int(OT.BUILD_TOWER), int(OT.DOWNGRADE_TOWER)
    o = ov("diag")
    # 第 1 个决策：还没有塔
    s0 = _TState(round_index=1, towers=[])
    o.begin_decision(s0, AV_ALL)
    o.after_decision(s0, [_Op(_BUILD, 6, 9)])     # BUILD(x=6,y=9) 在回合 1 发出
    # 第 2 个决策：塔出现了（满血 10/10）
    t = _TTower(tid=1, x=6, y=9, tt=0, hp=10, mx=10, level=0)
    s2 = _TState(round_index=2, towers=[t], enemies=3)
    o.begin_decision(s2, AV_ALL)
    rec = o._tw[1]
    check("BUILD op 反查建造回合 ⇒ 1（build_round_src=op）",
          rec["build_round"] == 1 and rec["build_round_src"] == "op", str(rec)[:120])
    check("深度 = x−2 = 4、横向 = 9", rec["depth"] == 4 and rec["lat"] == 9, f"{rec['depth']}/{rec['lat']}")
    check("敌蚁代理 near_sum 记到了", rec["near_sum"] == 3, str(rec["near_sum"]))
    # 第 3 个决策：掉血到 8/10
    t.hp = 8
    s3 = _TState(round_index=3, towers=[t], enemies=0)
    o.begin_decision(s3, AV_ALL)
    # 第 3 个决策里我们把它拆了（Basic ⇒ 塔消失）⇒ 退款 = floor(9·15·8/(10·10)) = 10
    o.after_decision(s3, [_Op(_DOWN, 1)])
    sale = o._tw[1]["sale"]
    check("退款走引擎公式 floor(9·price·hp/(10·max_hp))", sale["refund"] == 10, str(sale))
    check("卖出残值率 = 0.8", abs(sale["frac"] - 0.8) < 1e-9, str(sale))
    # 第 4 个决策：塔没了 ⇒ end=self_downgrade
    o.begin_decision(_TState(round_index=4, towers=[]), AV_ALL)
    rows = o.tower_records()
    check("结束方式 = self_downgrade、存活 3 回合",
          bool(rows) and rows[0]["end"] == "self_downgrade" and rows[0]["life"] == 3,
          str(rows)[:160])
    check("掉血速率 = (1.0−0.8)/3", abs(rows[0]["drop_per_round"] - 0.2 / 3) < 1e-3,
          str(rows[0]["drop_per_round"]))
    check("tower_records 纯函数（连调两次结果一致、不把 alive 钉成 alive_end）",
          o.tower_records() == rows, "第二次调用变了")
    # 被敌方打死的塔
    o2b = ov("diag")
    t2 = _TTower(tid=7, x=5, y=3, tt=0, hp=10, mx=10, level=0)
    o2b.begin_decision(_TState(round_index=5, towers=[t2]), AV_ALL)
    o2b.begin_decision(_TState(round_index=6, towers=[]), AV_ALL)
    r2 = o2b.tower_records()[0]
    check("消失但没拆 ⇒ end=killed", r2["end"] == "killed", str(r2["end"]))
    # 升级不换 id ⇒ 同一座塔的 max_hp 会从 10 变 15
    o3b = ov("diag")
    t3 = _TTower(tid=9, x=7, y=5, tt=0, hp=10, mx=10, level=0)
    o3b.begin_decision(_TState(round_index=2, towers=[t3]), AV_ALL)
    t3.tower_type, t3.max_hp, t3.hp, t3.level = 2, 15, 15, 1
    o3b.begin_decision(_TState(round_index=3, towers=[t3]), AV_ALL)
    r3 = o3b.tower_records()[0]
    check("升级后同一 tid 的 btype/etype 与 max_hp 都变了",
          r3["btype"] == 0 and r3["etype"] == 2 and r3["btrace"][-1][2] == 15,
          str(r3["btrace"]))

    print("[unit] 7) `posdiag` 平局探针（`_pos_tie_stats`：纯函数 + 与现役 argmax **逐位相同**）")
    import random as _rnd

    # ① 全平局（s1hp 的 Δhp 全 0 是最常见的情形）
    sc = {(4, 1): 0.0, (4, 9): 0.0, (5, 3): 0.0, (6, 7): 0.0}
    st = BR._pos_tie_stats(sc, [(6, 8)], 0)
    check("全 0 ⇒ n_tie = 候选数、n_pos=0、chosen = x 最小再 y 最小（4,1）",
          st["n_tie"] == 4 and st["n_pos"] == 0 and st["chosen"] == [4, 1], str(st))
    check("全 0 ⇒ is_minx_all=True（= 永远贴最左列）", st["is_minx_all"] is True)
    check("mid_tied：平局格里中间带（x∈5-7）离带中心最近的 = (6,7)",
          st["mid_tied"] == [6, 7], str(st["mid_tied"]))
    check("band_best：候选先限中间带再 argmax = (5,3)（平局取最小 x）",
          st["band_best"] == [5, 3], str(st["band_best"]))
    check("maxcov/nearant：平局格里离敌蚁最近/最多的 = (6,7)",
          st["maxcov"] == [6, 7] and st["nearant"] == [6, 7],
          f"{st['maxcov']}/{st['nearant']}")
    # ② 唯一最大分
    st2 = BR._pos_tie_stats({(4, 1): 0.0, (4, 9): 1.5}, [(4, 1)], 0)
    check("唯一最大 ⇒ n_tie=1、chosen=它", st2["n_tie"] == 1 and st2["chosen"] == [4, 9], str(st2))
    # ③ 空
    st3 = BR._pos_tie_stats({}, [], 0)
    check("空 scores ⇒ chosen=None", st3["n_cand"] == 0 and st3["chosen"] is None)
    # ④ **关键不变量**：chosen 必须与 `ppo_v3_pos._pos_build` 的 max 键逐位相同（含大量平局）
    _rnd.seed(0)
    bad = 0
    for _ in range(200):
        cells = {}
        for _i in range(_rnd.randint(1, 8)):
            x, y = _rnd.randint(1, 18), _rnd.randint(1, 17)
            cells[(x, y)] = float(_rnd.choice([0.0, 0.0, 0.0, 1.0, 1.5, 2.0]))
        want = max(cells.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
        got = BR._pos_tie_stats(cells, [], 0)["chosen"]
        if [int(want[0]), int(want[1])] != got:
            bad += 1
    check("200 组随机 scores：chosen == 现役 max((v,−x,−y)) 的格（含平局）", bad == 0, f"{bad} 组不一致")
    # ⑤ 座位镜像的中间带
    check("MID_BAND 互为镜像（P0 5-7 / P1 11-13）",
          BR.MID_BAND[0] == (5, 7) and BR.MID_BAND[1] == (11, 13), str(BR.MID_BAND))
    os.environ["AZAI_PPO_OVERLAY"] = "posdiag"
    _c = BR._overlay_cfg()
    check("`posdiag` 能解析且不误开其它开关",
          _c["posdiag"] and not _c["midfield"] and not _c["sniper"], str(_c))
    os.environ["AZAI_PPO_OVERLAY"] = "off"
    os.environ["AZAI_PPO_POS_TIEBREAK"] = "mid"
    _c2 = BR._overlay_cfg()
    check("`AZAI_PPO_POS_TIEBREAK=mid` ⇒ 隐式装 tiebreak（不用再写 AZAI_PPO_OVERLAY）",
          _c2["tiebreak"] == "mid" and _c2["tiebreak_on"] and "tiebreak" in _c2["modes"], str(_c2))
    os.environ["AZAI_PPO_POS_TIEBREAK"] = "minx"
    _c3 = BR._overlay_cfg()
    check("`AZAI_PPO_POS_TIEBREAK=minx`（默认）⇒ 不装任何东西（逐位不变）",
          (not _c3["tiebreak_on"]) and not _c3["modes"], str(_c3))
    os.environ.pop("AZAI_PPO_POS_TIEBREAK", None)
    check("默认值 = minx", BR.pos_tiebreak() == "minx", BR.pos_tiebreak())

    print("")
    if FAILED:
        print(f"[unit] ❌ {len(FAILED)} 项失败：{FAILED}")
        return 1
    print(f"[unit] ✅ 全过（{N_CHECK[0]} 项：子开关解析 / 距离口径 / sniper 四分支 / diag 不生效 / "
          f"委托 / 直方图 / 逐塔轨迹 / posdiag 平局）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
