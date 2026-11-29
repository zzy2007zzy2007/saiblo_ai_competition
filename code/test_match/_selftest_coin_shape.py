# -*- coding: utf-8 -*-
"""**coin shaping** 的自检（`--coin-shape-beta`，默认 0 ⇒ 逐位不变）。

① 纯函数四个边界：`coins=0 ⇒ 0`、`coins=199 ⇒ β·0.995`、`coins≥200 ⇒ β`、**无塔 ⇒ 0（哪怕钱很多）**
② `β_c = 0 ⇒ 任何输入恒 0`（默认关 ⇒ 逐位不变的前提）
③ 单调性：coins 增 ⇒ r 不降；β 增 ⇒ r 线性增

用法：`P -u code/test_match/_selftest_coin_shape.py`
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_collect import coin_shape_reward, coin_shape_params  # noqa: E402

FAIL = []


def chk(name, ok, detail=""):
    print(("  OK   " if ok else "  FAIL ") + name + ((": " + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def main():
    B, T = 0.3, 200.0
    print("1) 四个边界（beta=%.2f, target=%.0f）" % (B, T))
    chk("coins=0, 有塔 ⇒ 0", coin_shape_reward(0, 3, beta=B, target=T) == 0.0)
    chk("coins=199, 有塔 ⇒ β·0.995", abs(coin_shape_reward(199, 3, beta=B, target=T) - B * 199 / T) < 1e-12,
        "%.6f" % coin_shape_reward(199, 3, beta=B, target=T))
    chk("coins=200, 有塔 ⇒ β", abs(coin_shape_reward(200, 3, beta=B, target=T) - B) < 1e-12,
        "%.6f" % coin_shape_reward(200, 3, beta=B, target=T))
    chk("coins=500, 有塔 ⇒ β（saturate）", abs(coin_shape_reward(500, 3, beta=B, target=T) - B) < 1e-12)
    chk("coins=500, **无塔** ⇒ 0", coin_shape_reward(500, 0, beta=B, target=T) == 0.0)
    chk("coins=-5 ⇒ 0", coin_shape_reward(-5, 3, beta=B, target=T) == 0.0)

    print("\n2) β_c = 0 ⇒ 任何输入恒 0（默认关）")
    vals = [coin_shape_reward(c, t, beta=0.0, target=T) for c in (0, 100, 200, 1000) for t in (0, 1, 5)]
    chk("全为 0", all(v == 0.0 for v in vals), "%d 个样本" % len(vals))

    print("\n3) 单调性")
    seq = [coin_shape_reward(c, 2, beta=B, target=T) for c in range(0, 401, 20)]
    chk("coins 增 ⇒ r 不降", all(seq[i] <= seq[i + 1] + 1e-15 for i in range(len(seq) - 1)),
        "%.3f → %.3f" % (seq[0], seq[-1]))
    chk("β 线性", abs(coin_shape_reward(100, 2, beta=0.4, target=T)
                      - 2 * coin_shape_reward(100, 2, beta=0.2, target=T)) < 1e-12)

    print("\n4) `coin_shape_params()` 从 env 读（默认 0/200/1）")
    b, t, lv = coin_shape_params()
    chk("默认 beta=0", b == 0.0, "beta=%g target=%g minlvl=%d" % (b, t, lv))
    chk("默认 target=200", t == 200.0)
    chk("默认 min_level=1", lv == 1)

    print()
    if FAIL:
        print("RESULT: FAIL (%d)" % len(FAIL))
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
