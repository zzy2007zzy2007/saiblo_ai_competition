"""`AZAI_PPO_OVERLAY` 的**纯单进程**单测（不跑对局、不加载 ckpt）。

覆盖四件事：

1. **子开关解析**（`off` / `sniper` / `midfield` / `midfield,sniper` / `diag` / 未知 ⇒ 报错）；
2. **sniper 的四分支**判定与优先级（真对局里 ②③ 几乎触发不到：闪电 90 币、SNIPER 200 币，
   而 M20 里我们全场金币中位只有 48-86 ⇒ 只能靠假 facade 钉住）；
3. **midfield 的距离口径与剔除格数**：`P0: dist=y` / `P1: dist=17−y`，`MAX_DIST=13` 时
   P0 应剔掉 **25** 个高地格（y∈13..17 × x∈4..8）、P1 应剔掉 **24** 个（y∈1..4 × x∈9..14）
   —— 这些数字直接对应父任务那张"13+ = 深入敌境 30.1%"的表；
4. `diag` / `midfield` 单独打开时 **sniper 规则一条都不生效**（否则 O2a 的读数会被 sniper 污染）。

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

    print("[unit] 2) 距离口径 `build_dist_map`（P0: y / P1: 17−y）+ 剔除格数")
    import numpy as np

    from SDK.utils.constants import HIGHLAND_CELLS

    d0, d1 = BR.build_dist_map(0), BR.build_dist_map(1)
    check("P0 dist[:,y]==y", all(int(d0[5, y]) == y for y in range(19)))
    check("P1 dist[:,y]==17-y", all(int(d1[5, y]) == 17 - y for y in range(19)))
    # ⚠️ 实测发现：高地是**稀疏走廊**（33 格/方），不是整行整列 ⇒ `dist>=13` 的格子只有
    #    P0 **10** 个 / P1 **9** 个（我第一版按"整行 5×5=25"估错了）。
    #    10/33 = **30.3%**，与父任务实测"我们 30.1% 的塔建在 13+"几乎一模一样 ⇒ 说明
    #    **我们的建塔位置基本是"在所有可建格里均匀铺开"**，那个"两极化"主要是**地形属性**，
    #    不是策略偏好（这条要写进报告）。
    for player, maxd, want_blocked in ((0, 13, 10), (1, 13, 9)):
        mask = np.zeros((19, 19), dtype=bool)
        for (x, y) in HIGHLAND_CELLS[player]:
            mask[int(x), int(y)] = True
        dm = BR.build_dist_map(player)
        blocked = int(mask.sum()) - int((mask & (dm < maxd)).sum())
        check(f"P{player} + MAX_DIST={maxd} ⇒ 剔掉 {want_blocked} 格（实测 {blocked}，"
              f"占可建格 {100.0 * blocked / max(1, int(mask.sum())):.1f}%）",
              blocked == want_blocked, f"{blocked} != {want_blocked}")
        check(f"P{player} 被剔的格 dist 都 >= {maxd}", bool(np.all(dm[mask & (dm >= maxd)] >= maxd)))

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
    o3._record_build_dist(14)          # P0：y=14 ⇒ dist 14
    o3._record_build_dist(3)
    check("P0 建塔距离直方图（y=14 ⇒ 14、y=3 ⇒ 3）", o3.build_dist_hist == {"14": 1, "3": 1},
          str(o3.build_dist_hist))
    o4 = ov("midfield")
    o4.player = 1                      # 换座位：dist = 17 − y
    o4._record_build_dist(14)
    check("P1 建塔距离直方图（y=14 ⇒ 3）", o4.build_dist_hist == {"3": 1}, str(o4.build_dist_hist))

    print("")
    if FAILED:
        print(f"[unit] ❌ {len(FAILED)} 项失败：{FAILED}")
        return 1
    print(f"[unit] ✅ 全过（{N_CHECK[0]} 项：子开关解析 / 距离口径 / sniper 四分支 / diag 不生效 / 委托 / 直方图）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
