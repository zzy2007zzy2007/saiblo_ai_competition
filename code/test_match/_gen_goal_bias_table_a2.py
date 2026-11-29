# -*- coding: utf-8 -*-
"""生成 **a2 版** 目标条件探索权重表（`goal_bias_table_a2.json`；**a1 保留不动**）。

用户 2026-11-26 指出 a1 的**逻辑错误**：
    a1 把 `HOLD(23)` / `DOWNGRADE(16)` / `LIGHTNING(17)` 一律设 −0.7（当"竞争动作"压），
    但 **L2 的门票是 200 币，而攒钱的唯一方式就是 HOLD** ⇒ 一边要它攒钱、一边不许它攒钱。
    反证：E11b 的偏置局 `HOLD = 94.2%`（none 组 39.4%）⇒ 它自己在高剂量下学会了 HOLD，尽管我们给负权重。

a2 的权重（按"该做什么"重写）：
    +1.0 目标类自己
    +0.6 前置类（依赖链，与 full24 同一套推导）
    **+0.4 HOLD(23)**        ← 从 −0.7 改成**正**（攒钱）
    **+0.3 BUILD_BASIC(0)**  ← 从 0 改成**正**（没有塔就没有升级）
    −0.7 DOWNGRADE(16)       ← 不变（拆自己的塔 = 破坏前置）
    **−0.3 LIGHTNING(17)**   ← 从 −0.7 **减半**（花 90 币削弱攒钱，但它本身 +4.10 HP，不宜全压）
     0   其余

可验证指纹（写进文档）：**若 HOLD 改成正权重 ⇒ 偏置局的 `coins_p90` 应该上升**
（a1 的 E22b′ 是 128→56 崩）。

用法：
    P -u code/test_match/_gen_goal_bias_table_a2.py            # 生成 + 打印每列 +/− 项
    P -u code/test_match/_gen_goal_bias_table_a2.py --check     # 只自检不写盘
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _gen_goal_bias_table_full24 import eta_of  # noqa: E402  （eta 规则与 full24/a1 一致）

OUT = REPO / "code" / "test_match" / "goal_bias_table_a2.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    from my_ai.az_intent.ppo_v3_pos import (CLASS_SHORT, NUM_CLASSES, direct_child_types,
                                            tower_type_to_class)
    from SDK.utils.constants import TOWER_UPGRADE_TREE, TowerType
    from my_ai.decoder import CHANNEL_TO_TOWER_TYPE

    t2c = tower_type_to_class()
    cls2type = {int(c): int(t) for c, t in CHANNEL_TO_TOWER_TYPE.items()}
    parent_of_type: dict[int, int] = {}
    for p, kids in TOWER_UPGRADE_TREE.items():
        for k in kids:
            parent_of_type.setdefault(int(k), int(p))

    def predecessor(cls: int) -> int | None:
        t = cls2type.get(int(cls))
        if t is None:
            return None
        p = parent_of_type.get(int(t))
        if p is None:
            return None
        c = t2c.get(int(p))
        return int(c) if c is not None else None

    HOLD, BUILD, DOWN, LIGHT = 23, 0, 16, 17
    table: dict[str, object] = {
        "_source": "code/test_match/_gen_goal_bias_table_a2.py（a1 的逻辑修正版；24 列）",
        "_diff_vs_a1": "HOLD(23) −0.7 → **+0.4**；BUILD_BASIC(0) 0 → **+0.3**；"
                       "LIGHTNING(17) −0.7 → **−0.3**；DOWNGRADE(16) 保持 −0.7；其余同 a1/full24",
        "_why": "L2 的门票是 200 币，而攒钱只能靠 HOLD ⇒ 压 HOLD 等于一边要它攒钱一边不许它攒钱。"
                "反证：E11b 偏置局 HOLD 94.2%（none 39.4%）⇒ 高剂量下它自己学会了 HOLD。",
        "_usage": "class_logits += eta * w / ||w||（w = weights，含负权重）",
        "_eta_rule": "与 a1/full24 一致（0/16/23 沿用 10.8）",
        "_fingerprint": "若 HOLD 改成正权重 ⇒ 偏置局 `coins_p90` 应上升（a1 的 E22b′ 是 128→56 崩）",
    }
    chain = []
    for cls in range(NUM_CLASSES):
        name = CLASS_SHORT[cls]
        w: dict[str, float] = {str(cls): 1.0}
        pre = predecessor(cls)
        if pre is not None and pre != cls:
            w[str(pre)] = w.get(str(pre), 0.0) + 0.6
        # a2 的固定项（自项已被目标覆盖时仍叠加 ⇒ 目标=HOLD 时 HOLD 拿 +1.0 而不是 +1.4）
        fixed = {str(HOLD): 0.4, str(BUILD): 0.3, str(DOWN): -0.7, str(LIGHT): -0.3}
        for k, v in fixed.items():
            if int(k) == cls:
                continue                       # 目标类自己已经是 +1.0，不再叠加固定项
            w[k] = w.get(k, 0.0) + v
        w = {k: v for k, v in sorted(w.items(), key=lambda kv: int(kv[0])) if v != 0.0}
        table[name] = {"eta": eta_of(cls), "weights": w}
        chain.append((cls, pre))

    # ─── 打印（重点三列 + 全部列的 +/− 项）─────────────────────────────────
    print("# a2 表：每列的 +/− 项（★ = 用户点名要核对的 8 / 5 / 9 三列）")
    print()
    print("| 目标类 | 名称 | eta | weights |")
    print("|---|---|---|---|")
    for cls in range(NUM_CLASSES):
        nm = CLASS_SHORT[cls]
        w = table[nm]["weights"]
        star = "★ " if cls in (8, 5, 9) else ""
        txt = "、".join("%s(%d)%+.1f" % (CLASS_SHORT[int(k)], int(k), v)
                        for k, v in sorted(w.items(), key=lambda kv: -kv[1]))
        print("| %s%d | %s | %.1f | %s |" % (star, cls, nm, table[nm]["eta"], txt))
    print()
    print("## 与 a1 的差异（逐项）")
    print()
    print("| 类 | a1 | a2 | 理由 |")
    print("|---|---|---|---|")
    print("| 23 HOLD | −0.7 | **+0.4** | 攒钱的唯一方式是 HOLD；压它等于禁止攒钱 |")
    print("| 0 BUILD_BASIC | 0 | **+0.3** | 没有塔就没有升级（L2 需要场上 QUICK 塔） |")
    print("| 17 LIGHTNING | −0.7 | **−0.3** | 它花 90 币（削弱攒钱），但本身 +4.10 HP，不宜全压 |")
    print("| 16 DOWNGRADE | −0.7 | −0.7（不变） | 拆自己的塔 = 破坏前置 |")
    print("| 其余 | — | 与 a1/full24 一致（+1.0 自项、+0.6 前置） | — |")

    # ─── 自检 ─────────────────────────────────────────────────────────────
    bad: list[str] = []
    cols = [k for k in table if not k.startswith("_")]
    if len(cols) != NUM_CLASSES:
        bad.append("列数 %d != 24" % len(cols))
    for c in range(NUM_CLASSES):
        w = table[CLASS_SHORT[c]]["weights"]
        if abs(float(w.get(str(c), 0.0)) - 1.0) > 1e-12:
            bad.append("目标 %d 的自项不是 +1.0" % c)
    # 关键三列的符号必须对
    for c, must_pos in ((HOLD, True), (BUILD, True), (LIGHT, False), (DOWN, False)):
        vals = [float(table[CLASS_SHORT[t]]["weights"].get(str(c), 0.0))
                for t in range(NUM_CLASSES) if t != c]
        if must_pos and not all(v > 0 for v in vals):
            bad.append("类 %d 在别的列里不是全正" % c)
        if (not must_pos) and not all(v < 0 for v in vals):
            bad.append("类 %d 在别的列里不是全负" % c)
    # 前置链
    for cls, pre in chain:
        if pre is None:
            continue
        t, pt = cls2type.get(cls), cls2type.get(pre)
        if t is None or pt is None:
            bad.append("类 %d 前置推不出塔型" % cls)
            continue
        _p = parent_of_type.get(int(t))
        if _p is not None and int(_p) == 4:
            continue                      # PRODUCER 线例外（同 full24）
        if int(t) not in [int(k) for k in direct_child_types(TowerType(int(pt)))]:
            bad.append("类 %d(%d) 不是 类 %d(%d) 的直接子类型" % (cls, t, pre, pt))
    print()
    print("## 自检")
    print()
    print("- 列数 = 24 %s" % ("✅" if len(cols) == NUM_CLASSES else "❌"))
    print("- 每列自项 +1.0 %s" % ("✅" if not any("自项" in b for b in bad) else "❌"))
    print("- HOLD/BUILD 全列为正、DOWN/LIGHT 全列为负 %s"
          % ("✅" if not any("全正" in b or "全负" in b for b in bad) else "❌"))
    print("- 前置依赖链一致 %s" % ("✅" if not any("直接子类型" in b for b in bad) else "❌"))
    if bad:
        print("- ❌ %s" % bad)
        print("\n❌ 自检失败 ⇒ 不写盘")
        return 1
    if not args.check:
        OUT.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("\n[table] → %s（24 列）" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
