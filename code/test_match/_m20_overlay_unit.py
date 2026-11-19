"""`AZAI_PPO_OVERLAY=sniper` 的**纯单进程**单测（不跑对局、不加载 ckpt）：四个分支的判定与优先级。

为什么要有它：真对局里 ②（抑制闪电）和 ③（升 SNIPER）**很难自然触发**——闪电要 90 金币、
SNIPER 要 200 金币，而 M20 里我们全场金币中位只有 48-86（`docs/ppo_v3_m20_vs_runnerup_20261119.md` §6）。
靠"跑一局看看"根本覆盖不到那两条分支 ⇒ 用**假 facade**（只实现 `coins` / `towers_of` / `round_index`）
把判定逻辑逐条钉住。

用法：`$P code/test_match/_m20_overlay_unit.py`（退出码 0 = 全过）
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load_bridge():
    spec = importlib.util.spec_from_file_location("ppo_bridge_for_unit", _HERE / "ppo_bridge_ai.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)          # 注意：import 时它会把 stdout 指到 stderr（协议流保护）
    return mod


BR = _load_bridge()
CFG = {"mode": "sniper", "quick_min": 60.0, "sniper_min": 200.0, "light_max": 200.0, "log_dir": ""}


class _Tower:
    """最小塔桩：只给 overlay 用到的 `tower_type`（`level` 故意不给 ⇒ 走 `_tower_level` 的兜底推导）。"""

    def __init__(self, tower_type: int) -> None:
        self.tower_type = tower_type


class _State:
    def __init__(self, coins, towers=None, their_towers=0, round_index=0) -> None:
        self.coins = [int(coins), 0]
        self._towers = list(towers or [])
        self._their = int(their_towers)
        self.round_index = int(round_index)

    def towers_of(self, player: int):
        return self._towers if int(player) == 0 else [_Tower(0)] * self._their


class _Decider:
    """最小 decider 桩（overlay 只读 `player`/`seed`/`macro`）。"""

    def __init__(self) -> None:
        self.player, self.seed = 0, 7
        self.macro = tuple(range(24))


def _ov():
    return BR._SniperOverlay(_Decider(), CFG)


def _branches(state, av) -> dict:
    ov = _ov()
    ov.begin_decision(state, av)
    return {"plan": dict(ov.plan), "av_filtered": ov.filter_av(av),
            "branches": dict(ov.branches), "forced": dict(ov.forced),
            "light_removed": int(ov.light_removed), "blocked": dict(ov.blocked)}


FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  ✓ " if cond else "  ✗ ") + name + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def main() -> int:
    AV_ALL = [(i, i) for i in range(24)]
    print("[unit] overlay=sniper 四分支判定")
    # ③ SNIPER：coins ≥ 200 且有类 8
    r = _branches(_State(250, [_Tower(2)]), AV_ALL)
    check("③ coins=250 + 类8合法 ⇒ force 8", r["plan"] == {"branch": "sniper", "force": 8, "ban": ()}, str(r["plan"]))
    # ① QUICK：coins ≥ 60、没有 level≥1 的塔、类 5 合法
    r = _branches(_State(70, [_Tower(0)]), AV_ALL)
    check("① coins=70 + 只有 BASIC ⇒ force 5", r["plan"] == {"branch": "quick", "force": 5, "ban": ()}, str(r["plan"]))
    # ① 不满足：coins 不够
    r = _branches(_State(59, [_Tower(0)]), AV_ALL)
    check("① coins=59 ⇒ 不触发（回 ④）", r["plan"]["branch"] == "policy", str(r["plan"]))
    # ① 不满足：已经有 level≥1 的塔
    r = _branches(_State(70, [_Tower(2)]), AV_ALL)
    check("① 已有 QUICK(level=1) ⇒ 不触发", r["plan"]["branch"] != "quick", str(r["plan"]))
    # ② 抑制闪电：有 level≥1 的塔 + coins < 200
    r = _branches(_State(100, [_Tower(1)]), AV_ALL)
    check("② 有塔 + coins=100 ⇒ ban 17", r["plan"] == {"branch": "ban_light", "force": None, "ban": (17,)}, str(r["plan"]))
    check("② filter_av 真的剔掉了 17", all(int(c) != 17 for _m, c in r["av_filtered"]) and len(r["av_filtered"]) == 23,
          f"剩 {len(r['av_filtered'])} 类")
    check("② light_removed 计数 +1", r["light_removed"] == 1, str(r["light_removed"]))
    # ② 不满足：coins ≥ 200（该攒钱了，别抑制闪电）
    # ⚠️ 这里必须用一个**不含类 8** 的可用集：否则 coins≥200 + 类 8 合法 ⇒ 会走 ③（sniper），
    #    测的就不是 ② 了（第一版测试就写错了这一条）。
    AV_NO8 = [(m, c) for (m, c) in AV_ALL if int(c) != 8]
    r = _branches(_State(200, [_Tower(1)]), AV_NO8)
    check("② coins=200 ⇒ 不抑制（③ 也够不着，因为类 8 不在可用集）",
          r["plan"]["branch"] == "policy", str(r["plan"]))
    # ④ 其它：什么都没有
    r = _branches(_State(10, []), [(23, 23)])
    check("④ coins=10 无塔 ⇒ policy", r["plan"] == {"branch": "policy", "force": None, "ban": ()}, str(r["plan"]))
    check("④ av 原样返回", r["av_filtered"] == [(23, 23)], str(r["av_filtered"]))
    # 优先级：③ 压过 ①（coins=250 + 场上有 BASIC + 类 5 和 8 都合法）
    r = _branches(_State(250, [_Tower(0)]), AV_ALL)
    check("优先级 ③ > ①", r["plan"]["branch"] == "sniper", str(r["plan"]))
    # 门槛到了但没目标 ⇒ 记 blocked，分支仍是 ④
    r = _branches(_State(70, []), [(23, 23)])          # 没塔 ⇒ 类 5 不合法
    check("① 门槛到但无目标 ⇒ policy + blocked.quick_no_target=1",
          r["plan"]["branch"] == "policy" and r["blocked"]["quick_no_target"] == 1,
          str(r["blocked"]))
    r = _branches(_State(250, []), [(23, 23)])         # 没 QUICK 塔 ⇒ 类 8 不合法
    check("③ 门槛到但无目标 ⇒ blocked.sniper_no_target=1", r["blocked"]["sniper_no_target"] == 1,
          str(r["blocked"]))

    print("[unit] 强制 / 委托（`_pick` 钩子）")
    ov = _ov()
    ov.begin_decision(_State(70, [_Tower(0)]), AV_ALL)
    sentinel = 999

    def orig_pick(_logp, _mask):        # 策略原动作的替身
        return sentinel

    m_id = ov.pick(orig_pick, None, None)
    check("force 时 _pick 返回该类槽位（不是策略的选择）", m_id == 5, str(m_id))
    ov2 = _ov()
    ov2.begin_decision(_State(10, []), [(23, 23)])     # ④ policy
    m_id = ov2.pick(orig_pick, None, None)
    check("不 force 时 _pick 一律委托原函数", m_id == sentinel, str(m_id))

    print("[unit] 分支计数是**互斥划分**（每个决策只记一个）")
    ov3 = _ov()
    seq = [(_State(250, [_Tower(2)]), AV_ALL),            # ③
           (_State(70, [_Tower(0)]), AV_ALL),             # ①
           (_State(100, [_Tower(1)]), AV_ALL),            # ②
           (_State(10, []), [(23, 23)])]                  # ④
    for st, av in seq:
        ov3.begin_decision(st, av)
    total = sum(ov3.branches.values())
    check("four branches 之和 == 决策数", total == 4 and ov3.branches == {"sniper": 1, "quick": 1, "ban_light": 1, "policy": 1},
          str(ov3.branches))

    print("")
    if FAILED:
        print(f"[unit] ❌ {len(FAILED)} 项失败：{FAILED}")
        return 1
    print("[unit] ✅ 全过（13 项；overlay 四分支 + 优先级 + blocked 诊断 + 强制/委托）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
