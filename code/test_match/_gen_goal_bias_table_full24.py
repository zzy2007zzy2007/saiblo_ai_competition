# -*- coding: utf-8 -*-
"""生成 **24 类 × 24 目标** 的目标条件探索权重表（`goal_bias_table_full24.json`）。

为什么需要它：`--goal-bias-pool` 本身能收任意类号（代码不用改），但**表**是手写的
（`goal_bias_table_a1.json` 只有 13 个目标）⇒ 扩池到 24 类时缺 11 列。**手写 24 列容易错**，
所以用**动作空间定义**程序化生成：

规则（按"依赖链"自动推，不是拍脑袋）：
* **+1.0** 目标类自己；
* **+0.6** 它的**前置类**（= 把塔升到目标塔型的那一步，例：目标 8 `UP_SNIPER`(塔型 23) 的前置是
  `UP_QUICK`(类 5)，因为 `TOWER_UPGRADE_TREE[QUICK] ∋ SNIPER`）；
* **−0.7** `DOWNGRADE(16)` / `LIGHTNING(17)`（沿用 a1 表的负权重 —— **a1 里 `HOLD(23)` 是 +0.6 不是 −0.7**，
  本表沿用 a1 的真实值，理由：HOLD 是回合兜底动作，压制它会让长回合无处可停）；
* **0** 其余。

`eta` 沿用 a1 的 `_eta_rule`：L1(1/5/9)=10.8、L2(2/6/8/10 等)=13.2、LIGHTNING(17)=10.0、
18/19/20=10.8、21/22=10.4、**0/16/23 表里没有 ⇒ 默认 10.8**（并在 `_meta` 里写明）。

用法：
    P -u code/test_match/_gen_goal_bias_table_full24.py            # 生成 + 打印 24×24
    P -u code/test_match/_gen_goal_bias_table_full24.py --check    # 只自检不写盘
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

OUT = REPO / "code" / "test_match" / "goal_bias_table_full24.json"

#: `eta` 规则（沿用 a1 的 `_eta_rule`；0/16/23 不在原规则里 ⇒ 10.8）
def eta_of(cls: int) -> float:
    if cls in (1, 5, 9):
        return 10.8
    if cls == 17:
        return 10.0
    if cls in (18, 19, 20):
        return 10.8
    if cls in (21, 22):
        return 10.4
    if cls == 16 or cls == 0 or cls == 23:
        return 10.8
    return 13.2          # L2 及其余升级类


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只自检，不写盘")
    args = ap.parse_args(argv)

    from my_ai.az_intent.ppo_v3_pos import (CLASS_SHORT, NUM_CLASSES, direct_child_types,
                                            tower_type_to_class)
    from SDK.utils.constants import TOWER_UPGRADE_TREE, TowerType

    t2c = tower_type_to_class()
    #: 类 → 目标塔型（只对"升级类" 1..15 有意义）
    from my_ai.decoder import CHANNEL_TO_TOWER_TYPE
    cls2type = {int(c): int(t) for c, t in CHANNEL_TO_TOWER_TYPE.items()}
    #: 塔型 → 父塔型（`TOWER_UPGRADE_TREE[父] ∋ 子`）
    parent_of_type: dict[int, int] = {}
    for p, kids in TOWER_UPGRADE_TREE.items():
        for k in kids:
            parent_of_type.setdefault(int(k), int(p))

    def predecessor(cls: int) -> int | None:
        """目标类 `cls` 的**前置类**：把塔升到它的那一步所用的类（建塔链的上一级）。"""
        t = cls2type.get(int(cls))
        if t is None:
            return None                    # 0/16/17-20/21/22/23 没有"升级前置"
        p = parent_of_type.get(int(t))
        if p is None:
            return None
        c = t2c.get(int(p))
        return int(c) if c is not None else None

    table: dict[str, object] = {
        "_source": "code/test_match/_gen_goal_bias_table_full24.py（程序化生成，"
                   "24 类 x 24 目标；不是手写）",
        "_usage": "class_logits += eta * w / ||w||（w = weights，含负权重）",
        "_eta_rule": "沿用 goal_bias_table_a1.json：L1(1/5/9)=10.8、L2 及其余升级=13.2、"
                     "LIGHTNING(17)=10.0、18/19/20=10.8、21/22=10.4；0/16/23 原表没有 ⇒ 10.8",
        "_weight_rule": "+1.0 目标类自己；+0.6 它的**前置类**（把塔升到目标塔型的那一步）；"
                        "−0.7 DOWNGRADE(16)/LIGHTNING(17)（沿用 a1）；0 其余。"
                        "⚠️ 与用户 2026-11-26 口头描述的一处偏差：a1 表里 **HOLD(23) 是 +0.6 不是 −0.7**，"
                        "本表沿用 a1 的真实值（HOLD 是回合兜底动作）",
        "_parent_rule": "前置关系由 TOWER_UPGRADE_TREE + CHANNEL_TO_TOWER_TYPE 自动推，见脚本打印的依赖链",
    }
    chain: list[tuple[int, int | None]] = []
    for cls in range(NUM_CLASSES):
        name = CLASS_SHORT[cls]
        w: dict[str, float] = {str(cls): 1.0}
        pre = predecessor(cls)
        if pre is not None and pre != cls:
            w[str(pre)] = w.get(str(pre), 0.0) + 0.6
        for neg in (16, 17):
            if neg == cls:
                continue                    # 目标=闪电那一列的自项仍 +1.0（a1 的做法）
            w[str(neg)] = -0.7
        if cls != 23:
            w["23"] = 0.6                   # HOLD 兜底（a1 的做法；目标=HOLD 时自项 +1.0）
        w = {k: v for k, v in sorted(w.items(), key=lambda kv: int(kv[0])) if v != 0.0}
        table[name] = {"eta": eta_of(cls), "weights": w}
        chain.append((cls, pre))

    # ─── 打印 ───────────────────────────────────────────────────────────────
    print("# 24×24 目标条件探索权重表（行 = 类，列 = 目标）")
    print()
    heads = [CLASS_SHORT[c] for c in range(NUM_CLASSES)]
    print("| 类＼目标 | " + " | ".join("%d" % c for c in range(NUM_CLASSES)) + " |")
    print("|---|" + "---|" * NUM_CLASSES)
    for r in range(NUM_CLASSES):
        row = []
        for c in range(NUM_CLASSES):
            v = float(table[CLASS_SHORT[c]]["weights"].get(str(r), 0.0))   # type: ignore[index]
            row.append("" if v == 0 else ("%+.1f" % v).replace("+1.0", "**+1**").replace("+0.6", "+.6"))
        print("| %d %s | %s |" % (r, CLASS_SHORT[r], " | ".join(row)))
    print()
    print("## 依赖链（目标类 ← 前置类）")
    print()
    print("| 目标类 | 名称 | 目标塔型 | 前置类 | 前置名称 | 依据 |")
    print("|---|---|---|---|---|---|")
    for cls, pre in chain:
        t = cls2type.get(cls)
        p = parent_of_type.get(int(t)) if t is not None else None
        print("| %d | %s | %s | %s | %s | %s |"
              % (cls, CLASS_SHORT[cls], ("%d" % t) if t is not None else "—",
                 ("%d" % pre) if pre is not None else "—",
                 CLASS_SHORT[pre] if pre is not None else "—",
                 ("`TOWER_UPGRADE_TREE[%d] ∋ %d`" % (p, t)) if (p is not None and t is not None)
                 else "（无升级前置）"))

    # ─── 自检 ───────────────────────────────────────────────────────────────
    print()
    print("## 自检")
    print()
    bad: list[str] = []
    cols = [k for k in table if not k.startswith("_")]
    if len(cols) != NUM_CLASSES:
        bad.append("列数 %d != %d" % (len(cols), NUM_CLASSES))
    for c in range(NUM_CLASSES):
        w = table[CLASS_SHORT[c]]["weights"]
        if abs(float(w.get(str(c), 0.0)) - 1.0) > 1e-12:
            bad.append("目标 %d 的自项不是 +1.0" % c)
    # 前置关系复核：每个升级类的"目标塔型"必须是它前置类目标塔型的**直接子类型**
    # ⚠️ 例外：**PRODUCER 线（塔型 4）没有独立类号**（`tower_type_to_class()` 把 PRODUCER 并进 13）
    #    ⇒ 类 13/14/15 的"前置类"就是 **13 自己**（13 既能建 PRODUCER 又能修它）⇒ 跳过这条检查并记一笔。
    producer_self = []
    for cls, pre in chain:
        if pre is None:
            continue
        t = cls2type.get(cls)
        pt = cls2type.get(pre)
        if t is None or pt is None:
            bad.append("类 %d 的前置 %d 推不出塔型" % (cls, pre))
            continue
        _p = parent_of_type.get(int(t))
        if _p is not None and int(_p) == 4:   # PRODUCER 线：父子同属类 13
            producer_self.append((cls, pre, t, pt))
            continue
        if int(t) not in [int(k) for k in direct_child_types(TowerType(int(pt)))]:
            bad.append("类 %d(%d) 不是 类 %d(%d) 的直接子类型" % (cls, t, pre, pt))
    print("- 列数 = **%d** %s" % (len(cols), "✅" if len(cols) == NUM_CLASSES else "❌"))
    print("- 每列自项 = +1.0 %s" % ("✅" if not any("自项" in b for b in bad) else "❌"))
    print("- 前置依赖链与 `TowerType` 的父子关系一致 %s"
          % ("✅" if not any("直接子类型" in b for b in bad) else "❌"))
    if producer_self:
        print("- ⚠️ **PRODUCER 线例外**（%d 条）：%s —— 因为 PRODUCER(塔型 4) **没有独立类号**"
              "（`tower_type_to_class()` 把它并进类 13）⇒ 这三个类的「前置类」就是 13 自己（13 双关）"
              % (len(producer_self),
                 "、".join("%d←%d" % (c, p) for c, p, _t, _pt in producer_self)))
    if bad:
        print("- ❌ 其它问题：%s" % bad)
    for k in ("_source", "_eta_rule", "_weight_rule"):
        print("- `%s` 已写进表头 ✅" % k)

    if not args.check and not bad:
        OUT.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("\n[table] → %s（%d 列）" % (OUT, len(cols)))
    elif bad:
        print("\n❌ 有 %d 处自检失败 ⇒ **不写盘**" % len(bad))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
