# -*- coding: utf-8 -*-
"""`--explore-beta-loop`（闭环 β）的自检。

① 倍率函数：`clamp(adv_env_{t−1}/adv_env_0, 0.25, 4)`（含 0/NaN/负 的保护）
② **模拟"adv_std_env 涨 27%"**：开闭环 ⇒ `dose` 保持恒定（±2pp）；关闭环（固定 β）⇒ dose 掉 27%
③ 默认关（`--explore-beta-loop 0`）⇒ `main()` 里那段**一个字节都不执行**
   （本文件用"函数不被调用"的表达来断言：`explore_beta_loop_scale` 只在开关为 1 时才被 main 调用）

用法：`P -u code/test_match/_selftest_beta_loop.py`
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_train import explore_beta_loop_scale  # noqa: E402

FAIL: list[str] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    print(("  ✅ " if ok else "  ❌ ") + name + (("：" + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def main() -> int:
    print("① 倍率函数")
    chk("不漂移 ⇒ 1.0", explore_beta_loop_scale(2.0, 2.0) == 1.0)
    chk("+27% ⇒ 1.27", abs(explore_beta_loop_scale(2.54, 2.0) - 1.27) < 1e-12,
        "%.6f" % explore_beta_loop_scale(2.54, 2.0))
    chk("钳位下界 0.25", explore_beta_loop_scale(0.1, 2.0) == 0.25)
    chk("钳位上界 4.0", explore_beta_loop_scale(100.0, 2.0) == 4.0)
    chk("0/负/NaN ⇒ 1.0（保护）",
        explore_beta_loop_scale(0.0, 2.0) == 1.0
        and explore_beta_loop_scale(2.0, 0.0) == 1.0
        and explore_beta_loop_scale(float("nan"), 2.0) == 1.0)

    print("\n② 模拟：`adv_std_env` 在 10 个 iter 里从 2.04 线性涨到 2.59（+27%，= E22b′ 实测斜率）")
    # 校准点：β0=1.5 时 iter0 的 dose = 17.9% ⇒ r_aux_std/β = 0.2432（share 口径实测）
    beta0 = 1.5
    ra_per_beta = 0.2432
    envs = list(np.linspace(2.04, 2.59, 10))
    dose_fixed = [100.0 * (beta0 * ra_per_beta) / e for e in envs]
    beta_loop, dose_loop = [], []
    env0, prev = envs[0], None
    for t, e in enumerate(envs):
        b = beta0 if t == 0 else beta0 * explore_beta_loop_scale(prev, env0)
        beta_loop.append(b)
        dose_loop.append(100.0 * (b * ra_per_beta) / e)
        prev = e
    print("   固定 β：dose = %s" % " ".join("%.1f" % d for d in dose_fixed))
    print("   闭环 β：β   = %s" % " ".join("%.2f" % b for b in beta_loop))
    print("   闭环 β：dose = %s" % " ".join("%.1f" % d for d in dose_loop))
    span_loop = max(dose_loop) - min(dose_loop)
    drop_fixed = dose_fixed[0] - dose_fixed[-1]
    chk("闭环后 dose 波动 ≤ 2pp", span_loop <= 2.0, "跨度 %.2f pp" % span_loop)
    chk("固定 β 会掉 >3pp（说明闭环确实救回来了）", drop_fixed > 3.0,
        "掉 %.1f pp（%.1f%% → %.1f%%）" % (drop_fixed, dose_fixed[0], dose_fixed[-1]))
    print("   · ⚠️ 真实 E22b′ 的跌幅更大（17.9%→9.06%）：因为 `r_aux_std` 不只 ∝ β，"
          "它还会随**策略选择分布**变（`share` 口径下 `r_aux = β(mean_j s_j − s_i)`）；"
          "本模拟只隔离了 `adv_std_env` 这一个漂移源 ⇒ 给的是**下界**。")
    chk("闭环后 dose 与初值的偏差 ≤ 1pp",
        abs(float(np.mean(dose_loop)) - dose_loop[0]) <= 1.0,
        "均值与初值差 %.2f pp" % abs(float(np.mean(dose_loop)) - dose_loop[0]))

    print("\n③ 默认关 ⇒ 不生效")
    src = (REPO / "code/my_ai/az_intent/ppo_v3_train.py").read_text(encoding="utf-8")
    ok = "if int(args.explore_beta_loop) and (_adv_env0 is not None" in src
    chk("main() 里那段被 `if int(args.explore_beta_loop)` 守住（默认 0 ⇒ 不执行）", ok)

    print()
    if FAIL:
        print("RESULT: FAIL（%d 条）" % len(FAIL))
        return 1
    print("RESULT: PASS（全部 9 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
