# -*- coding: utf-8 -*-
"""**跨臂回归**：类 8（SNIPER）的**中心化 logit** vs 三个"出现/暴露"候选（纯读盘 + 已有读数）。

用户 2026-11-26 的猜想："SNIPER 没拉上来会不会只是因为它出现的次数太少"。

因变量 `y`：各臂在**同一批 110 点**（M48 对手座位「QUICK 塔 + 200 币」）上的
**类 8 中心化 logit p50**（减 `mean_{k∈available}`，与 E8b/E11b/E14/E15/E16 的锚点同口径）。
* 一次回放、**所有臂同时前向**（`build_corpus_a(models, ...)` 的 `models` 是 dict）⇒ 点集逐位相同。

自变量（每个臂从自己的 `train.jsonl` / `goal_bias_games.csv` 现算）：
  ① `Σ class_hist[8]`（类 8 **累计被执行**的次数）
  ② `Σ_t p_eff(t)·η_eff(t)`（**偏置累计剂量** = 强度×时间）
  ③ `Σ goal_bias_group_cnt['8']`（target=8 的**偏置局数**）

输出：散点表（每臂一行）+ 三个自变量的 Pearson/Spearman + 单变量线性拟合 R²。

用法：`P -u code/test_match/_l2_vs_occurrence.py [--md out.md]`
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

ARMS: tuple[tuple[str, str, str], ...] = (
    # (名字, 运行目录, ckpt 文件名)
    ("E8b", "ppo_v3_e8b_scratch_control", "iter0040.pt"),
    ("E11b", "ppo_v3_e11b_goal_both_sides", "iter0040.pt"),
    ("E14", "ppo_v3_e14_g099_goal_anneal", "iter0040.pt"),
    ("E15", "ppo_v3_e15_g098_goal_anneal", "iter0040.pt"),
    ("E16", "ppo_v3_e16_hitgate_k50", "iter0040.pt"),
    ("E18", "ppo_v3_e18_ban17_goal", "iter0040.pt"),
    ("E19", "ppo_v3_e19_gateeta_noban", "iter0040.pt"),
    ("E20", "ppo_v3_e20_lowfreq_reward", "iter0040.pt"),
    ("E21", "ppo_v3_e21_both_long_stopped", "iter0020.pt"),
    ("E22b", "ppo_v3_e22b_fshare", "iter0020.pt"),
)


def load_rows(rel: str) -> list[dict]:
    f = REPO / "training_history" / rel / "train.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def predictors(rel: str) -> dict:
    rows = load_rows(rel)
    if not rows:
        return {}
    n8 = 0
    for r in rows:
        ch = r.get("class_hist") or []
        n8 += int(ch[8]) if isinstance(ch, list) and len(ch) > 8 else int(ch.get("8", 0))
    dose = 0.0
    for r in rows:
        dose += float(r.get("goal_bias_p_eff") or 0.0) * float(r.get("goal_bias_eta_scale") or 1.0)
    g8 = 0
    for r in rows:
        g = r.get("goal_bias_group_cnt") or {}
        g8 += int(g.get("8", 0) if isinstance(g, dict) else 0)
    return {"iters": len(rows), "n8": n8, "dose": dose, "g8": g8}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="")
    args = ap.parse_args(argv)

    # ① 一次回放，所有臂同时前向 ⇒ 同一个 110 点点集
    from _measure_l2_logits_e11b import (DEFAULT_TAG, SNIPER_CLS, arm_stats, build_corpus_a,
                                         build_model)
    names = [a for a, _, _ in ARMS]
    models = {}
    for nm, rel, ck in ARMS:
        p = REPO / "training_history" / rel / ck
        if p.exists():
            models[nm] = build_model(str(p), nm)
        else:
            print("[skip] %s：没有 ckpt %s" % (nm, p), flush=True)
    corp = build_corpus_a(models, DEFAULT_TAG, 1)
    rows = corp["rows"]
    print("语料 A：n=%d 点 / %d 局（一次回放、所有臂同前向）" % (len(rows), corp["n_games"]),
          flush=True)

    out: list[str] = []
    out.append("## 散点表（因变量 = 类 8 中心化 logit p50，同一批 %d 点）" % len(rows))
    out.append("")
    out.append("| 臂 | ckpt | 中心化 logit p50 | 原始 logit p50 | 24 类排名 p50 | argmax | "
               "① `class_hist[8]` Σ | ② 偏置剂量 Σ p·η | ③ target8 局数 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    data = []
    for nm, rel, ck in ARMS:
        if nm not in models:
            continue
        st = arm_stats(rows, nm, SNIPER_CLS)
        pr = predictors(rel)
        if not pr:
            continue
        data.append({"arm": nm, "ckpt": ck, "y": float(st["cen_p50"]),
                     "raw": float(st["logit_p50"]), "rank": float(st["rank_all_p50"]),
                     "argmax": int(st["n_argmax"]), "n": int(st["n"]), **pr})
        out.append("| **%s** | `%s` | **%+.4f** | %+.4f | %.1f | %d/%d | %d | %.3f | %d |"
                   % (nm, ck, st["cen_p50"], st["logit_p50"], st["rank_all_p50"],
                      st["n_argmax"], st["n"], pr["n8"], pr["dose"], pr["g8"]))
    out.append("")

    # ② 相关 / 单变量线性拟合
    import numpy as np

    y = np.array([d["y"] for d in data], dtype=float)
    out.append("## 三个自变量 vs `y`（n = %d 个臂）" % len(data))
    out.append("")
    out.append("| 自变量 | Pearson r | p | Spearman ρ | p | 单变量线性拟合 R² | 斜率 | 截距 |")
    out.append("|---|---|---|---|---|---|---|---|")
    try:
        from scipy import stats as sps

        def pval(fn, a, b):
            r = fn(a, b)
            return r[0], r[1]
    except Exception:                                  # noqa: BLE001 —— 没 scipy 就退化为 nan
        sps = None

        def pval(fn, a, b):
            return fn(a, b), float("nan")

    def pear(a, b):
        if len(a) < 3:
            return float("nan"), float("nan")
        r = float(np.corrcoef(a, b)[0, 1])
        if sps is not None:
            return r, float(sps.pearsonr(a, b)[1])
        return r, float("nan")

    def spear(a, b):
        if len(a) < 3:
            return float("nan"), float("nan")
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        r = float(np.corrcoef(ra, rb)[0, 1])
        if sps is not None:
            return float(sps.spearmanr(a, b)[0]), float(sps.spearmanr(a, b)[1])
        return r, float("nan")

    best = None
    for key, label in (("n8", "① 类 8 累计被执行次数"),
                       ("dose", "② 偏置累计剂量 Σ p_eff·η"),
                       ("g8", "③ target=8 的偏置局数")):
        x = np.array([d[key] for d in data], dtype=float)
        r, pr_ = pear(x, y)
        rho, ps_ = spear(x, y)
        if len(data) >= 2 and float(np.std(x)) > 0:
            k, b = np.polyfit(x, y, 1)
            yhat = k * x + b
            ss_res = float(((y - yhat) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        else:
            k = b = r2 = float("nan")
        out.append("| %s | %+.3f | %.3g | %+.3f | %.3g | **%.3f** | %+.3e | %+.3f |"
                   % (label, r, pr_, rho, ps_, r2, k, b))
        if best is None or (r2 == r2 and r2 > best[1]):
            best = (label, r2, r, rho)
    out.append("")
    if best:
        out.append("· **R² 最高的是：%s**（R² = %.3f、Pearson r = %+.3f、Spearman ρ = %+.3f）"
                   % (best[0], best[1], best[2], best[3]))
    out.append("")

    # ③ 离群点诊断（E22b）
    out.append("## 离群点诊断")
    out.append("")
    for key, label in (("n8", "① 次数"), ("dose", "② 剂量"), ("g8", "③ 局数")):
        x = np.array([d[key] for d in data], dtype=float)
        if len(data) >= 3 and float(np.std(x)) > 0:
            k, b = np.polyfit(x, y, 1)
            out.append("· 按 **%s** 拟合的残差（预测 − 实测，负 = 实测比预期高）：%s"
                       % (label, "、".join("%s %+.2f" % (d["arm"], (k * d[key] + b) - d["y"])
                                           for d in data)))
    out.append("")
    text = "\n".join(out)
    print()
    print(text)
    if args.md:
        p = Path(args.md)
        p = p if p.is_absolute() else (REPO / p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print("\n[md] -> %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
