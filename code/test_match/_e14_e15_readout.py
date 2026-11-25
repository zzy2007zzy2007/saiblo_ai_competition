# -*- coding: utf-8 -*-
"""E14/E15 判据 ①②④ 的读数（**只读** `train.jsonl` + `goal_bias_games.csv`，不训练、不跑对局）。

用法：
    P=D:/anaconda3/envs/pytorch-gpu/python.exe
    $P -u code/test_match/_e14_e15_readout.py                  # 默认 late 窗口 = iter 25-39
    $P -u code/test_match/_e14_e15_readout.py --late-lo 30 --late-hi 39
    $P -u code/test_match/_e14_e15_readout.py --md _tmp/e14_e15_readout.md

口径（与 `docs/e14_e15_gamma_contrast_20261123.md` 一致）：
* **① 主判据** = iter `--late-lo`..`--late-hi` 里 **none 组**（`biased == 0`，即那一局没抽到目标
  ⇒ 完全无偏置）的 `upg_l2 > 0` / `upg_sniper > 0`；对照组 E11b 的同窗口（n=198，全 0）。
  `upg_*` 来自 `goal_bias_games.csv`（**每局一行**），不是 jsonl 的 buffer 合计。
* **①'' 剂量-反应** = 按每 iter 的 `goal_bias_p_eff` 分桶，看"每个有偏局平均拿到几次 L2"
  （比单一切窗口稳：窗口挪到 30-39 或 36-39 也翻不了结论）。
* **② 金币** = `train.jsonl` 的 `coins_p50/p90/coins_ge90_pct`（每 iter 一行、**全决策点、无偏**）。
  ⚠️ "有塔时金币峰值" 不在这些文件里 —— 那要把自对弈 trace 落盘再回放，见文档 §11 局限 4。
* **④ 稳定性** = `ratio_p99 / entropy / clip_frac / approx_kl` 的 min/mean/max + 退火的单调性。
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: 臂 → 目录（顺序 = 报表顺序）
ARMS: tuple[tuple[str, str], ...] = (
    ("E14", "training_history/ppo_v3_e14_g099_goal_anneal"),
    ("E15", "training_history/ppo_v3_e15_g098_goal_anneal"),
    ("E16", "training_history/ppo_v3_e16_hitgate_k50"),        # 若还没跑完 ⇒ 自动跳过 / 标未测
    ("E18", "training_history/ppo_v3_e18_ban17_goal"),          # E16 + --ban-classes 17（禁闪电）
    ("E19", "training_history/ppo_v3_e19_gateeta_noban"),       # E16 + --goal-bias-gate-eta 1（不禁闪电）
    ("E20", "training_history/ppo_v3_e20_lowfreq_reward"),      # E8b + 低频动作奖励（无 goal-bias）
    ("E11b", "training_history/ppo_v3_e11b_goal_both_sides"),   # 对照：固定 p=0.6、无退火
    ("E12", "training_history/ppo_v3_e12_gamma099_retry"),      # 对照：无偏置 γ0.99
)
BUCKETS: tuple[tuple[float, float, str], ...] = (
    (0.4, 1.01, ">0.4"), (0.3, 0.4, "0.3-0.4"), (0.2, 0.3, "0.2-0.3"),
    (0.1, 0.2, "0.1-0.2"), (-0.01, 0.1, "<0.1"),
)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _argv_key(r: dict) -> str:
    """`goal_bias_group_cnt` 的键在 json 里是字符串 ⇒ 取 'none'/'5'/'9'/'8' 时统一成 str。"""
    return ""


def arm_rows(name: str, d: Path) -> list[dict] | None:
    f = d / "train.jsonl"
    if not f.exists():
        return None
    return load_jsonl(f)


def iter_table(rows: list[dict], arm: str, out: list) -> None:
    out.append("### %s：逐 iter 退火 + 稳定性 + 行为（只取关键列）" % arm)
    out.append("")
    out.append("| iter | p_eff | η_scale | none% | 5 | 9 | 8 | upg_l1 | upg_l2 | coins_p50 "
               "| coins_p90 | ge90% | ratio_p99 | entropy | clip | approx_kl | wall_s |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        g = r.get("goal_bias_group_cnt") or {}
        out.append("| %d | %.4f | %.4f | %.1f | %s | %s | %s | %s | %s | %.1f | %.1f | %.1f "
                   "| %.4f | %.4f | %.4f | %.4f | %.0f |"
                   % (r["iter"], r.get("goal_bias_p_eff", float("nan")),
                      r.get("goal_bias_eta_scale", float("nan")),
                      r.get("goal_bias_none_pct", float("nan")),
                      g.get("5", 0), g.get("9", 0), g.get("8", 0),
                      r.get("upg_l1", 0), r.get("upg_l2", 0),
                      r.get("coins_p50", float("nan")), r.get("coins_p90", float("nan")),
                      r.get("coins_ge90_pct", float("nan")),
                      r["ratio_p99"], r["entropy"], r["clip_frac"], r.get("approx_kl", float("nan")),
                      r.get("wall_iter_s", float("nan"))))
    out.append("")
    ps = [r.get("goal_bias_p_eff") for r in rows if r.get("goal_bias_p_eff") is not None]
    es = [r.get("goal_bias_eta_scale") for r in rows if r.get("goal_bias_eta_scale") is not None]
    if ps:
        bad = [rows[i]["iter"] for i in range(1, len(ps)) if ps[i] > ps[i - 1] + 1e-12]
        out.append("· **p_eff 单调不增**：%s（%0.4f → %0.4f）"
                   % ("✅" if not bad else "❌ 在 iter %s 回升" % bad[:5], ps[0], ps[-1]))
    if es:
        bad = [rows[i]["iter"] for i in range(1, len(es)) if es[i] > es[i - 1] + 1e-12]
        out.append("· **η_scale 单调不增**：%s（%0.4f → %0.4f）"
                   % ("✅" if not bad else "❌ 在 iter %s 回升" % bad[:5], es[0], es[-1]))
    if rows and rows[0].get("goal_bias_gate_min_hit") is not None:
        mh = [(r["iter"], r.get("goal_bias_gate_min_hit")) for r in rows]
        out.append("· **门控 min_j N_j(hit)**：iter 0-39 = %s（K=%s）"
                   % ([v for _i, v in mh][:6] + ["…"] + [mh[-1][1]], rows[-1].get("goal_bias_min_count")))
    out.append("")


def group_table(csv: Path, lo: int, hi: int, arm: str) -> "pd.DataFrame | None":
    import pandas as pd

    if not csv.exists():
        return None
    d = pd.read_csv(csv)
    p = d[(d.iter >= lo) & (d.iter <= hi)]
    if not len(p):
        return None
    p = p.assign(grp=p.apply(lambda r: "none" if not int(r.biased) else str(r.goal_name), axis=1))
    agg = p.groupby("grp").agg(
        n=("upg_l2", "size"),
        l2_pos=("upg_l2", lambda s: int((s > 0).sum())), l2_max=("upg_l2", "max"),
        l2_sum=("upg_l2", "sum"),
        snp_pos=("upg_sniper", lambda s: int((s > 0).sum())), snp_max=("upg_sniper", "max"),
        snp_sum=("upg_sniper", "sum"),
        win_seat0=("winner", lambda s: float((s == 0).mean())), raw=("hp_diff", "mean"))
    agg.insert(0, "arm", arm)
    return agg


def dose_table(rows: list[dict], csv: Path, arm: str, out: list) -> None:
    import pandas as pd

    if not csv.exists():
        out.append("（%s 没有 goal_bias_games.csv ⇒ 剂量表未测）" % arm)
        out.append("")
        return
    d = pd.read_csv(csv)
    out.append("### %s：剂量-反应（按 p_eff 分桶；**每有偏局**平均拿到几次 L2）" % arm)
    out.append("")
    out.append("| p_eff 桶 | iters | 局数 | 有偏局 | upg_l2 | **L2/有偏局** | upg_sniper | 有偏局里 l2>0 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for lo, hi, name in BUCKETS:
        it = [r["iter"] for r in rows if lo < r["goal_bias_p_eff"] <= hi]
        if not it:
            continue
        sub = d[d.iter.isin(it)]
        bz = sub[sub.biased == 1]
        l2 = sum(r["upg_l2"] for r in rows if r["iter"] in it)
        out.append("| %s | %d-%d（%d iter） | %d | %d | %d | **%.2f** | %d | %d/%d |"
                   % (name, min(it), max(it), len(it), len(sub), len(bz), l2,
                      (l2 / len(bz)) if len(bz) else float("nan"),
                      int(bz.upg_sniper.sum()), int((bz.upg_l2 > 0).sum()), len(bz)))
    out.append("")


def coin_block(arms_rows: dict, out: list) -> None:
    out.append("### ② 金币（每 iter 一行、**全决策点、无偏**）")
    out.append("")
    out.append("| 臂 | n_iter | coins_p50 均值 | coins_p90 均值 | ge90% 均值 | upg_l2/iter |")
    out.append("|---|---|---|---|---|---|")
    for arm, rows in arms_rows.items():
        if not rows:
            out.append("| %s | 未测 | — | — | — | — |" % arm)
            continue
        out.append("| **%s** | %d | %.1f | %.1f | %.2f | %.2f |"
                   % (arm, len(rows), st.mean([r["coins_p50"] for r in rows]),
                      st.mean([r["coins_p90"] for r in rows]),
                      st.mean([r.get("coins_ge90_pct", 0.0) for r in rows]),
                      st.mean([r.get("upg_l2", 0) for r in rows])))
    out.append("")
    out.append("· ⚠️ 这些是**全部决策点**的硬币分布，不是「有塔时」；L2 门票 = 200 币。")
    out.append("")


def stab_block(arms_rows: dict, out: list) -> None:
    out.append("### ④ 稳定性（min / mean / max）")
    out.append("")
    out.append("| 臂 | ratio_p99 | entropy | clip_frac | approx_kl |")
    out.append("|---|---|---|---|---|")
    for arm, rows in arms_rows.items():
        if not rows:
            continue
        cells = []
        for k in ("ratio_p99", "entropy", "clip_frac", "approx_kl"):
            v = [r[k] for r in rows if r.get(k) is not None]
            cells.append("%.4f / %.4f / %.4f" % (min(v), st.mean(v), max(v)) if v else "—")
        out.append("| **%s** | %s |" % (arm, " | ".join(cells)))
    out.append("")


def draw_hit_block(arms_rows: dict, out: list) -> None:
    """SNIPER（类 8）的 draw（抽中的局数）vs hit（执行次数）—— 判据①' 的改写依据。"""
    out.append("### ①' SNIPER(类 8) 的 draw vs hit（新语义 `N_j = hit` 的依据）")
    out.append("")
    out.append("| 臂 | draw（抽中 cls8 的局数） | hit（cls8 执行次数） | hit/draw | draw 累计达 50 的 iter "
               "| 那一刻 hit 累计 |")
    out.append("|---|---|---|---|---|---|")
    for arm, rows in arms_rows.items():
        if not rows or "goal_bias_goal_cnt" not in rows[0]:
            continue
        draw = sum(r["goal_bias_goal_cnt"][8] for r in rows)
        hit = sum(r["goal_bias_n_chosen"][8] for r in rows)
        cum = 0
        t50, hit50 = None, None
        for r in rows:
            cum += r["goal_bias_goal_cnt"][8]
            if t50 is None and cum >= 50:
                t50 = r["iter"]
                hit50 = sum(x["goal_bias_n_chosen"][8] for x in rows if x["iter"] <= t50)
        out.append("| **%s** | %d | %d | %.2f | %s | %s |"
                   % (arm, draw, hit, (hit / draw) if draw else float("nan"),
                      t50 if t50 is not None else "未达 50", hit50 if hit50 is not None else "—"))
    out.append("")


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description="E14/E15（及对照臂）判据 ①②④ 的只读读数")
    ap.add_argument("--late-lo", type=int, default=25)
    ap.add_argument("--late-hi", type=int, default=39)
    ap.add_argument("--md", default="", help="另存 markdown")
    args = ap.parse_args(argv)

    arms_rows: dict = {}
    for arm, rel in ARMS:
        arms_rows[arm] = arm_rows(arm, REPO / rel)

    out: list = []
    out.append("# E14/E15 判据 ①②④ 读数（只读 jsonl + csv；`code/test_match/_e14_e15_readout.py`）")
    out.append("")
    out.append("窗口：iter **%d-%d**。" % (args.late_lo, args.late_hi))
    out.append("")
    for arm, _rel in ARMS:
        rows = arms_rows[arm]
        if not rows:
            out.append("## %s：**未测**（没有 train.jsonl）" % arm)
            out.append("")
            continue
        out.append("## %s（%d iter）" % (arm, len(rows)))
        out.append("")
        iter_table(rows, arm, out)

    out.append("## ① 主判据：none 组（iter %d-%d）" % (args.late_lo, args.late_hi))
    out.append("")
    tabs = []
    for arm, rel in ARMS:
        t = group_table(REPO / rel / "goal_bias_games.csv", args.late_lo, args.late_hi, arm)
        if t is not None:
            tabs.append(t)
    if tabs:
        import pandas as pd
        out.append("```")
        out.append(pd.concat(tabs).to_string())
        out.append("```")
        out.append("")
        out.append("· `l2_pos / snp_pos` = `upg_l2>0` / `upg_sniper>0` 的**局数**；`l2_max/snp_max` = 单局最大；"
                   "`win_seat0` = seat0 胜率（**训练自对弈尾段多为 512 回合超时比血，不能当强度读**）；"
                   "`raw` = hp0−hp1 均值。")
        out.append("")
    out.append("## ①'' 剂量-反应（每个有偏局拿到几次 L2）")
    out.append("")
    for arm, rel in ARMS:
        rows = arms_rows[arm]
        if rows:
            dose_table(rows, REPO / rel / "goal_bias_games.csv", arm, out)

    draw_hit_block(arms_rows, out)
    coin_block(arms_rows, out)
    stab_block(arms_rows, out)

    text = "\n".join(out)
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
