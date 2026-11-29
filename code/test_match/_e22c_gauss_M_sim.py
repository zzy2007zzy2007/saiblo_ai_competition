# -*- coding: utf-8 -*-
"""`--explore-f gauss` 的 **M 标定模拟**（纯读盘 + 解析，不训练）。

用 **E19 的真实 `class_hist` 轨迹**（40 iter、每 iter ~2.4 万决策）当输入，模拟三种 `f` 口径下
每类的 `f_i` 与每步 `r_aux`，回答用户 2026-11-26 给的四条判据：

  ① `f_8` 全程 ≈ 1            （SNIPER 的奖不被稀释）
  ② `f_5 / f_9 ≥ 0.4`         （前置类仍有奖，"铺垫"被认可）
  ③ `f_0/16/17/23 ≈ 0`        （热门类已退火）
  ④ 剂量中位（`r_aux_std/adv_std_env`）落 10-25%

模型（**近似，已写进输出**）：
* 每步的**选择分布** = 该 iter 的 `class_hist / Σ`（真实经验分布）。
* 每步的**可用集** 近似成 `{HOLD, chosen}`（真实可用集通常是 2-3 类：HOLD + 选中类 + 偶尔 BUILD/DOWN）
  ⇒ `r_aux = β·(f_i − (f_i + f_HOLD)/2) = β·(f_i − f_HOLD)/2`。
* `adv_std_env ≈ 2.04`（E22b iter0 实测）、`Σ|r_true| ≈ 4690`/iter（E22b 实测 4594-4768）。
* `N_i` = **累计**执行次数（与真实 counter 同口径，跨 iter 累加）。

用法：`P -u code/test_match/_e22c_gauss_M_sim.py`
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TRAJ = REPO / "training_history/ppo_v3_e19_gateeta_noban/train.jsonl"
M_LIST = (200.0, 500.0, 1000.0, 2000.0)
ADV_STD_ENV = 2.0372          # E22b iter0 实测（纯环境奖励的 adv std）
R_TRUE_ABS = 4690.0           # E22b 实测（每 iter Σ|r_true|）
BETA_REF = 1.0                # 下面所有量都按 β=1 算，剂量 ∝ β


def load_hist() -> list[np.ndarray]:
    rows = [json.loads(l) for l in TRAJ.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        ch = r.get("class_hist") or []
        v = np.zeros(24, dtype=np.int64)
        if isinstance(ch, dict):
            for k, x in ch.items():
                v[int(k)] = int(x)
        else:
            for i, x in enumerate(ch):
                v[i] = int(x)
        out.append(v)
    return out


def simulate(hist: list[np.ndarray], fname: str, *, m_scale: float = 1.0e4,
             eps: float = 0.2) -> dict:
    """按真实 class_hist 走一遍，返回逐 iter 的指标。"""
    n_cls = 24
    cum = np.zeros(n_cls, dtype=np.float64)
    per_iter = []
    for h in hist:
        n = int(h.sum())
        if n <= 0:
            continue
        # 本 iter 开始时的 `f`（用**累计**计数，与真实 counter 同口径）
        if fname == "gauss":
            f = np.exp(-((cum / m_scale) ** 2))
        elif fname == "share":
            tot = float(cum.sum())
            f = (-cum / tot) if tot > 0 else np.zeros(n_cls)
        else:                                       # inv（K=50）
            f = 1.0 / (np.maximum(0.0, cum - 50.0) + eps)
        p = h.astype(np.float64) / n                 # 选择分布
        # `r_aux/β` 每步 = (f_i − f_HOLD)/2（可用集 ≈ {HOLD, i}）
        r = (f - f[23]) / 2.0
        mean_abs = float((p * np.abs(r)).sum())
        # std：把"每步 r"按选择分布加权（HOLD 自己的步也在内：选 HOLD 时 r=0）
        m1 = float((p * r).sum())
        var = float((p * (r - m1) ** 2).sum())
        per_iter.append({"n": n, "f": f.copy(), "mean_abs": mean_abs,
                         "std": float(np.sqrt(max(var, 0.0))),
                         "f8": float(f[8]), "f5": float(f[5]), "f9": float(f[9]),
                         "f0": float(f[0]), "f16": float(f[16]),
                         "f17": float(f[17]), "f23": float(f[23])})
        cum += h.astype(np.float64)
    return {"per_iter": per_iter}


def main() -> int:
    hist = load_hist()
    print("# `gauss` 的 M 标定（用 **E19 的 40 iter 真实 class_hist** 模拟；β=1 归一）")
    print()
    print("· 模型近似：可用集 ≈ `{HOLD, chosen}` ⇒ `r_aux/β = (f_i − f_HOLD)/2`；")
    print("  `adv_std_env=%.4f`（E22b 实测）、`Σ|r_true|=%.0f`/iter（E22b 实测）。" % (ADV_STD_ENV, R_TRUE_ABS))
    print()
    hdr = ("| 口径 | 检查点 | f_8 | f_5 | f_9 | f_0 | f_16 | f_17 | f_23 | "
           "mean\\|r_aux\\|/β | **dose_std_env @β=%g** |")
    rows = []
    for M in M_LIST:
        sim = simulate(hist, "gauss", m_scale=M)
        for tag, idx in (("iter0", 0), ("iter19", len(sim["per_iter"]) // 2),
                         ("iter39", len(sim["per_iter"]) - 1)):
            r = sim["per_iter"][idx]
            rows.append(("gauss M=%g" % M, tag, r))
    for tag, idx in (("iter0", 0), ("iter19", 20), ("iter39", 39)):
        sim = simulate(hist, "share")
        rows.append(("share", tag, sim["per_iter"][idx]))
    print(hdr)
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, tag, r in rows:
        print("| %s | %s | **%.3f** | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.4f | — |"
              % (name, tag, r["f8"], r["f5"], r["f9"], r["f0"], r["f16"], r["f17"], r["f23"],
                 r["mean_abs"]))
    print()
    print("## 剂量（β=1 的 `r_aux_std` → 换算到 10-25% 带所需的 β）")
    print()
    print("| 口径 | `r_aux_std`（中位，β=1） | `dose_std_env` = r_aux_std/%.2f | **命中 10-25%% 的 β** |"
          % ADV_STD_ENV)
    print("|---|---|---|---|")
    for name, fn in [("gauss M=1e4", ("gauss", 1e4)), ("gauss M=3e4", ("gauss", 3e4)),
                     ("gauss M=1e5", ("gauss", 1e5)), ("share", ("share", 0))]:
        sim = simulate(hist, fn[0], m_scale=fn[1]) if fn[0] == "gauss" else simulate(hist, "share")
        stds = sorted(x["std"] for x in sim["per_iter"])
        med = stds[len(stds) // 2]
        print("| %s | %.4f | %.2f%% | **%.2f ~ %.2f** |"
              % (name, med, 100 * med / ADV_STD_ENV,
                 0.10 * ADV_STD_ENV / med if med else float("nan"),
                 0.25 * ADV_STD_ENV / med if med else float("nan")))
    print()
    print("## 判据检查（gauss；**① f_8 最重要**、② 热门类退火、③ 剂量可落带内；"
          "④ f_5/f_9 **不要求**——用户 2026-11-26 用 E8b 的 `upg_trans_hist` 纠正："
          "L1 升级每 iter 300-400 次、一点不缺）")
    print()
    print("| M | ① f_8 全程≈1 | ② f_0/16/17/23 ≈0（末 iter） | f_5 / f_9（末 iter，仅参考） | "
          "③ 命中 10-25% 的 β |")
    print("|---|---|---|---|---|")
    for M in M_LIST:
        sim = simulate(hist, "gauss", m_scale=M)
        f8s = [x["f8"] for x in sim["per_iter"]]
        last = sim["per_iter"][-1]
        stds = sorted(x["std"] for x in sim["per_iter"])
        med = stds[len(stds) // 2]
        ok1 = min(f8s) >= 0.9
        ok2 = max(last["f0"], last["f16"], last["f17"], last["f23"]) <= 0.02
        b_lo = 0.10 * ADV_STD_ENV / med if med else float("nan")
        b_hi = 0.25 * ADV_STD_ENV / med if med else float("nan")
        print("| %g | %s（min f_8=%.3f） | %s（%.3f/%.3f/%.3f/%.3f） | %.3f / %.3f | "
              "**%.1f ~ %.1f** |"
              % (M, "✅" if ok1 else "❌", min(f8s), "✅" if ok2 else "❌",
                 last["f0"], last["f16"], last["f17"], last["f23"],
                 last["f5"], last["f9"], b_lo, b_hi))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
