#!/usr/bin/env python3
"""`replay_state_fp.py` —— 局面"指纹"（probe 采集与 replay_min 校验**共用同一份**实现）。

为什么单独一个文件：`replay_min_probe.py`（采集端，用实时对局）与 `replay_min.py`（校验端，
用引擎重放）必须用**逐字节相同**的口径算指纹，否则"逐位相同"无从谈起。

指纹内容 = 引擎里所有会影响后续演化的状态：
  回合 / 终局 / winner / 双方金币 / 双方基地(hp, 生成等级, 蚁等级) / 所有塔(含 id/位置/类型/hp) /
  所有蚂蚁(含 id/位置/hp/等级/年龄/状态/行为/种类) / 超武冷却 / 超武使用次数 / 存活效果 / 击杀与老死计数

比任务要求的"hp/coins/tower 数"更严格（那些字段也都单独带在记录里，方便直接看差异）。
"""
from __future__ import annotations

import hashlib


def state_record(state) -> tuple[dict, str]:
    """→ (便于人读的记录, 全状态 sha1)。**排序**后哈希 ⇒ 与引擎内部容器顺序无关。"""
    towers = sorted(
        (int(t.tower_id), int(t.player), int(t.x), int(t.y), int(t.tower_type), int(t.hp))
        for t in state.towers
    )
    ants = sorted(
        (int(a.ant_id), int(a.player), int(a.x), int(a.y), int(a.hp), int(a.level),
         int(a.age), int(a.status), int(a.behavior), int(a.kind))
        for a in state.ants
    )
    bases = [[int(b.hp), int(b.generation_level), int(b.ant_level)] for b in state.bases]
    coins = [int(c) for c in state.coins]
    try:
        cd = [[int(state.weapon_cooldowns[p, w]) for w in range(5)] for p in (0, 1)]
    except Exception:  # noqa: BLE001
        cd = [[0] * 5, [0] * 5]
    try:
        effects = sorted((int(e.weapon_type), int(e.player), int(e.x), int(e.y),
                          int(e.remaining_turns)) for e in state.active_effects)
    except Exception:  # noqa: BLE001
        effects = []
    try:
        usage = [int(state.super_weapon_usage[p]) for p in (0, 1)]
    except Exception:  # noqa: BLE001
        usage = [0, 0]
    try:
        die = [int(state.die_count[p]) for p in (0, 1)]
        old = [int(state.old_count[p]) for p in (0, 1)]
    except Exception:  # noqa: BLE001
        die, old = [0, 0], [0, 0]

    rec = {
        "round": int(getattr(state, "round_index", 0)),
        "terminal": bool(getattr(state, "terminal", False)),
        "winner": int(getattr(state, "winner", -1) or -1),
        "coins": coins,
        "hp": [b[0] for b in bases],
        "bases": bases,
        "towers": towers,
        "ants": ants,
        "effects": effects,
        "cd": cd,
        "usage": usage,
        "die": die,
        "old": old,
        "n_towers": [sum(1 for t in towers if t[1] == p) for p in (0, 1)],
        "n_ants": [sum(1 for a in ants if a[1] == p) for p in (0, 1)],
    }
    blob = repr((rec["round"], rec["terminal"], rec["winner"], coins, bases, towers, ants,
                 effects, cd, usage, die, old)).encode()
    return rec, hashlib.sha1(blob).hexdigest()
