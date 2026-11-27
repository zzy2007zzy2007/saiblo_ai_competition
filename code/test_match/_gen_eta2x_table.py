# -*- coding: utf-8 -*-
"""**生成 η 加倍的表**（E34 用）：把 `goal_bias_table_a1.json` 每个目标的 `eta` 乘 2，其余**一字不动**。

为什么不做成 CLI 开关：表里 `eta` 是**每类各自的**（`_eta_rule`：L1=10.8、L2=13.2、LIGHTNING=10.0…），
一个全局乘子要么改算式（可能碰到 `eta==1.0` 的"不乘"快路径 ⇒ 破坏逐位不变），要么要动 `GoalBiasController`
的构造签名。**生成一张新表**是零风险、可核对、可复现的做法。

用法：
    P -u code/test_match/_gen_eta2x_table.py            # 写 goal_bias_table_a1_eta2x.json + 打印对照
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "code" / "test_match" / "goal_bias_table_a1.json"
DST = REPO / "code" / "test_match" / "goal_bias_table_a1_eta2x.json"
SCALE = 2.0


def find_eta_nodes(obj, path=""):
    """递归找出所有 `eta` 数值节点，返回 [(path, value)]。"""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "eta" and isinstance(v, (int, float)):
                out.append((f"{path}.{k}", float(v)))
            else:
                out += find_eta_nodes(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += find_eta_nodes(v, f"{path}[{i}]")
    return out


def scale_all(obj):
    if isinstance(obj, dict):
        return {k: (float(v) * SCALE if (k == "eta" and isinstance(v, (int, float))) else scale_all(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [scale_all(v) for v in obj]
    return obj


def main():
    src = json.loads(SRC.read_text(encoding="utf-8"))
    nodes = find_eta_nodes(src)
    dst = scale_all(copy.deepcopy(src))
    dst["_eta_rule_original"] = src.get("_eta_rule", "")
    dst["_eta_rule"] = (f"**η 全部 ×{SCALE:g}**（E34，2026-11-27）：原 "
                        f"{src.get('_eta_rule', '')} ⇒ L1=21.6、L2=26.4、LIGHTNING=20.0")
    dst["_source"] = ("**由 `_gen_eta2x_table.py` 从 `goal_bias_table_a1.json` 生成**："
                      f"每个 `eta` ×{SCALE:g}，其余**一字不动**（weights/parent/name 全同）。"
                      "目的：E34 检验\"更强偏置\"能否提高 SNIPER 的执行率。")
    DST.write_text(json.dumps(dst, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("源：%s" % SRC.name)
    print("目标：%s" % DST.name)
    print("\n共 %d 个 `eta` 节点：\n" % len(nodes))
    print("| # | 路径 | 原始 | ×%.0f |" % SCALE)
    print("|---|---|---|---|")
    for i, (p, v) in enumerate(nodes, 1):
        print("| %d | `%s` | %.2f | **%.2f** |" % (i, p, v, v * SCALE))
    print("\n权威口径（`_eta_rule` 里的三类）：L1(1/5/9) 10.8 → **21.6**；"
          "L2(8/2/6/10) 13.2 → **26.4**；LIGHTNING(17) 10.0 → **20.0**")
    print("⇒ 目标 8 的 `lg_target` 应从 **+7.2227** 变成约 **+14.4454**（= 2×）")


if __name__ == "__main__":
    main()
