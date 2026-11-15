#!/usr/bin/env python
"""qmlp 叶子项 `leaf_v += λ × ΣQ_mlp` 的 **U 形胜率** 机制分析（2026-11-15，纯读已有数据）。

只读 `match_results/qmlp_leaf_ab_20261115/{lam005,lam01,lam02,lam03,lam05}/res/`，
**不跑对局、单进程**。回答两个假设：

  · 假设 1（负向分布位移）：λ 小时叶子值被一个**负偏置**系统性压低 ⇒ 搜索悲观 ⇒ λ=0.05 输？
  · 假设 2（HOLD 偏高）：λ 大时 HOLD 候选被顶到最高分 ⇒「什么都不做」⇒ λ=0.5 崩？

三个读数（各 λ 档，A 臂 = 挑战臂 `qmlp_leaf_k=λ`，B 臂 = 现役 `qmlp_leaf_k=0`）：

  读数 1（叶子值位移）`dump_a` 的 `tree.leaves[].info`：
      `q_sum`（= 路径动作 Q 之和 = 叶子被加的量 / λ）、`v_raw`（加动作项**之前**的值网叶子）、
      `leaf_v`（加之后）、`q_applied`（终局叶子不加）、`q_path`（逐动作类 Q）。
      位移 = `mean(leaf_v − v_raw) = λ × mean(q_sum)`。
      B 臂 λ=0 时 `q_sum`/`v_raw` 这几列**根本不写**，所以它的 `leaf_v` 就等于原值网叶子。

  读数 2（动作比例随 λ）：每局 `seed*_p*.log`（`--trace-ops`），口径**逐列复用**
      `analyze_value_ab_behavior.py` 的 `parse_log` / `per_arm`（HOLD% / 建塔 / 拆塔 / 升级 / 闪电 /100 回合）。

  读数 3（HOLD 候选的 Q 排名）`dump_*/cands`：per-decision 形态下**每个决策的全部候选**都会落
      `bundle`/`classes`/`score`/`n_visits`，树本体只挂在被选中的那个候选上。
      `bundle == []` 的候选 = HOLD。统计 HOLD 的 `score`（= 根 W/N = 搜索 Q）在**本决策所有有限 score
      的候选**里的名次（1 = 最高）随 λ 怎么变，并分「chosen 是 HOLD / chosen 非 HOLD」两种决策。

⚠️ **统计单位**：一个 dump 文件 = 一个 bridge 进程 = 一局的一个座位 ⇒ 同一局的叶子之间高度相关，
   所以**一切跨 λ 比较都按「文件（局）」当聚类**给 t-CI（`n_files` 个独立单元），**不**用叶子数当 n
   （否则 CI 会被假缩小一个量级）。池化均值也给，但只作描述。

用法（单进程、只读）：
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_qmlp_leaf_ucshape.py ^
        --root match_results/qmlp_leaf_ab_20261115 --md-out docs/_ucshape_tables.md

⚠️ 口径提醒：`dump_a` 只有**被选中的那个候选**的树 ⇒ 叶子级 `q_sum` 是「选中候选树上的叶子」这个
   子样本，不是全部候选。读数 3 用 `cands[].score`（全部候选都有）不受这个限制。
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402

import analyze_value_ab_behavior as beh  # noqa: E402  （HOLD%/建塔/拆塔/升级/闪电 的**同一口径**）

ROUND_BUCKETS = ((0, 60), (60, 150), (150, 260), (260, 10 ** 9))
RB_KEYS = [f"{lo}~{'' if hi >= 10 ** 8 else hi}" for lo, hi in ROUND_BUCKETS]
CLS_NAME = {0: "建塔", 16: "降级", 17: "闪电", 18: "EMP", 19: "偏转", 20: "急避",
            21: "基地产速", 22: "基地产蚁", 23: "HOLD"}


def _ci(xs: list[float]) -> tuple[float, float, float, int]:
    """(mean, lo95, hi95, n)；n<2 时 CI = nan。"""
    ys = [x for x in xs if x == x]
    m, _se, lo, hi = beh.t_ci(ys)
    return m, lo, hi, len(ys)


def dir_lambda(d: Path) -> float | None:
    """目录名 → λ。**以 dump header 的 `cfg.qmlp_leaf_k` 为准**（目录名有歧义）。

    `_qmlp_leaf_ab.sh` 用 `printf 'lam%s' "$(echo "$LAM" | tr -d '.')"` 造目录名
    ⇒ λ=0.05 → `lam005`，λ=0.5 → `lam05`（`lam005` 的 tag 是 "005"，不能按
    「最后一位是小数位」去拆，否则 `lam005` 会被当成 0.5）。
    """
    for f in sorted(glob.glob(str(d / "res" / "dump_a" / "*.jsonl")))[:3]:
        try:
            with open(f, encoding="utf-8") as fh:
                h = json.loads(fh.readline())
            v = (h.get("cfg") or {}).get("qmlp_leaf_k")
            if v is not None:
                return float(v)
        except Exception:                                  # noqa: BLE001
            continue
    tag = d.name[3:]
    try:
        return int(tag) / 10 ** (len(tag) - 1)            # "005"→0.05, "01"→0.1, "05"→0.5
    except ValueError:
        return None


def scan_dump(arm_dir: Path, lam: float, max_files: int = 0) -> dict:
    """扫一个臂的 dump：叶子级 `q_sum`/`v_raw`/`leaf_v` + 决策级 HOLD 候选排名。

    返回 `files` = 每个 dump 文件（= 一局的一个座位）一行的**聚类级**读数，
    上层用它算 t-CI；`pooled` 是叶子级池化描述量。
    """
    paths = sorted(glob.glob(str(arm_dir / "*.jsonl")))
    if max_files:
        paths = paths[:max_files]
    per_file: list[dict] = []
    q_all: list[float] = []
    qn_hist: collections.Counter = collections.Counter()
    q_by_round: dict[str, list[float]] = collections.defaultdict(list)
    per_cls: dict[int, list[float]] = collections.defaultdict(list)
    leaf_v_all: list[float] = []          # 所有叶子（A/B 都有）
    vr_all: list[float] = []              # 只有 A 臂有
    n_dec_tot = 0
    for f in paths:
        try:
            fh = open(f, encoding="utf-8")
        except OSError:
            continue
        fq: list[float] = []
        fvr: list[float] = []
        flv: list[float] = []
        fdisp: list[float] = []
        n_dec = 0
        decs: list[dict] = []
        with fh:
            fh.readline()
            for ln in fh:
                try:
                    rec = json.loads(ln)
                except Exception:                      # noqa: BLE001
                    continue
                if rec.get("kind") != "decision":
                    continue
                n_dec += 1
                n_dec_tot += 1
                rnd = int(rec.get("round") or 0)
                cands = rec.get("cands") or []
                # ── 读数 1：叶子 ─────────────────────────────────────
                for c in cands:
                    tr = c.get("tree") or {}
                    for lf in (tr.get("leaves") or []):
                        lv = lf.get("leaf_v")
                        if lv is not None:
                            flv.append(float(lv))
                            leaf_v_all.append(float(lv))
                        info = lf.get("info") or {}
                        s = info.get("q_sum")
                        if s is None:
                            continue                        # B 臂 / λ=0：没有这几列
                        s = float(s)
                        fq.append(s)
                        q_all.append(s)
                        qn_hist[int(info.get("q_n") or 0)] += 1
                        for k, (lo, hi) in zip(RB_KEYS, ROUND_BUCKETS):
                            if lo <= rnd < hi:
                                q_by_round[k].append(s)
                                break
                        for cq in (info.get("q_path") or []):
                            cls = int(cq[0])
                            if 0 <= cls < 24:
                                per_cls[cls].append(float(cq[1]))
                        v = info.get("v_raw")
                        if v is not None:
                            fvr.append(float(v))
                            vr_all.append(float(v))
                            if bool(info.get("q_applied")):
                                fdisp.append(lam * s)
                # ── 读数 3：HOLD 候选的 score 名次 ────────────────────
                sc = [(int(c.get("cand_index", 0)), float(c["score"]),
                       len(c.get("bundle") or []) == 0)
                      for c in cands if c.get("score") is not None]
                if len(sc) < 3:
                    continue
                holds = [x for x in sc if x[2]]
                if not holds:
                    continue
                hb = max(holds, key=lambda x: x[1])
                others = [x[1] for x in sc if not x[2]]
                ci = int(rec.get("chosen_index", -1))
                ch = [x for x in sc if x[0] == ci]
                decs.append(dict(n_fin=len(sc), hold_score=hb[1],
                                 rank=1 + sum(1 for x in sc if x[1] > hb[1]),
                                 gap=hb[1] - (max(others) if others else float("nan")),
                                 chosen_is_hold=bool(any(x[2] and x[0] == ci for x in sc)),
                                 best=(ch[0][1] if ch else float("nan"))))
        fa = np.asarray(fq, dtype=np.float64)
        per_file.append(dict(
            name=Path(f).name, n_dec=n_dec, n_leaf=len(fq), n_leaf_all=len(flv),
            q_mean=float(fa.mean()) if len(fa) else float("nan"),
            q_std=float(fa.std()) if len(fa) else float("nan"),
            q_frac_neg=float((fa < 0).mean()) if len(fa) else float("nan"),
            disp_mean=float(np.mean(fdisp)) if fdisp else float("nan"),
            v_raw_mean=float(np.mean(fvr)) if fvr else float("nan"),
            leaf_v_mean=float(np.mean(flv)) if flv else float("nan"),
            n_dec3=len(decs),
            hold_top1=(float(np.mean([d["rank"] == 1 for d in decs])) if decs else float("nan")),
            hold_rank_pct=(float(np.mean([d["rank"] / max(1, d["n_fin"]) for d in decs]))
                           if decs else float("nan")),
            hold_gap=(float(np.mean([d["gap"] for d in decs if d["gap"] == d["gap"]]))
                      if decs else float("nan")),
            hold_score=(float(np.mean([d["hold_score"] for d in decs])) if decs else float("nan")),
            best_score=(float(np.mean([d["best"] for d in decs if d["best"] == d["best"]]))
                        if decs else float("nan")),
            chosen_hold=(float(np.mean([d["chosen_is_hold"] for d in decs])) if decs else float("nan")),
        ))
    qa = np.asarray(q_all, dtype=np.float64)
    lva = np.asarray(leaf_v_all, dtype=np.float64)
    vra = np.asarray(vr_all, dtype=np.float64)
    return dict(
        lam=lam, n_files=len(paths), n_dec=n_dec_tot,
        n_leaf=len(qa), n_leaf_all=len(lva),
        q_mean=float(qa.mean()) if len(qa) else float("nan"),
        q_std=float(qa.std()) if len(qa) else float("nan"),
        q_p10=float(np.percentile(qa, 10)) if len(qa) else float("nan"),
        q_p50=float(np.percentile(qa, 50)) if len(qa) else float("nan"),
        q_p90=float(np.percentile(qa, 90)) if len(qa) else float("nan"),
        q_frac_neg=float((qa < 0).mean()) if len(qa) else float("nan"),
        v_raw_mean=float(vra.mean()) if len(vra) else float("nan"),
        leaf_v_mean_leafq=float(lva.mean()) if len(lva) else float("nan"),
        qn_hist=dict(sorted(qn_hist.items())),
        per_round={k: (len(v), float(np.mean(v))) for k, v in q_by_round.items() if v},
        per_cls={c: (len(v), float(np.mean(v))) for c, v in per_cls.items() if v},
        per_file=per_file,
    )


def scan_behavior(lam_dir: Path, seeds: list[int]) -> dict:
    """读数 2：每局日志 → A/B 两臂的行为读数（口径 = analyze_value_ab_behavior）。"""
    agg = {"A": [], "B": []}
    n = wins = 0
    dhp: list[float] = []
    awon_list: list[bool] = []
    by_seed: dict[int, dict] = {}
    for seed in seeds:
        for side in (0, 1):
            log = lam_dir / f"seed{seed}_p{side}.log"
            if not log.is_file() or log.stat().st_size == 0:
                continue
            g = beh.parse_log(log)
            res = g["result"]
            if not res or res["verdict"] != beh.VALID_VERDICT:
                continue
            n += 1
            a_seat = side
            awon = bool(res["winner_side"] == f"p{a_seat}")
            wins += int(awon)
            awon_list.append(awon)
            hp = res["hp"]
            d = hp[a_seat] - hp[1 - a_seat]
            dhp.append(d)
            a_arm = beh.per_arm(g, a_seat)
            b_arm = beh.per_arm(g, 1 - a_seat)
            agg["A"].append(a_arm)
            agg["B"].append(b_arm)
            s = by_seed.setdefault(seed, dict(games=0, wins=0, dhp=[],
                                              A_hold=[], B_hold=[], A_build=[], B_build=[]))
            s["games"] += 1
            s["wins"] += int(awon)
            s["dhp"].append(d)
            s["A_hold"].append(a_arm["hold_pct"])
            s["B_hold"].append(b_arm["hold_pct"])
            s["A_build"].append(a_arm["build_p100"])
            s["B_build"].append(b_arm["build_p100"])

    lo, hi = beh.wilson(wins, n)
    # 种子级（= 镜像配对）读数的分布：一对两局高度相关 ⇒ 用 seed 当聚类算 CI / 配对 t
    seed_dhp = [float(np.mean(v["dhp"])) for v in by_seed.values() if v["dhp"]]
    seed_rate = [v["wins"] / v["games"] for v in by_seed.values() if v["games"]]
    out = dict(dir=str(lam_dir), n=n, wins=wins,
               rate=(wins / n if n else float("nan")), wilson=[lo, hi],
               dhp_mean=float(np.mean(dhp)) if dhp else float("nan"))
    m, l, h, nn = _ci(seed_dhp)
    out["seed_dhp_mean"], out["seed_dhp_ci"], out["n_seeds"] = m, [l, h], nn
    # 种子级 bootstrap（重采样 seed，每对贡献 2 局）⇒ 聚类稳健的胜率 CI
    if by_seed:
        rng = np.random.default_rng(12345)
        ks = np.array([v["wins"] for v in by_seed.values()], dtype=float)
        gs = np.array([v["games"] for v in by_seed.values()], dtype=float)
        bs = []
        for _ in range(4000):
            idx = rng.integers(0, len(ks), len(ks))
            tot = gs[idx].sum()
            if tot > 0:
                bs.append((ks[idx].sum() + 0.5) / (tot + 1.0))
        out["rate_cluster_ci"] = [float(np.percentile(bs, 2.5)),
                                  float(np.percentile(bs, 97.5))] if bs else [float("nan")] * 2
        out["n_seed_pairs"] = len(ks)
    # 精确二项检验（n=32 对 50%）
    try:
        from math import comb
        k = wins
        tail = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n if n else float("nan")
        out["binom_p2"] = min(1.0, 2 * tail)
    except Exception:                                      # noqa: BLE001
        out["binom_p2"] = float("nan")
    for k in ("hold_pct", "build_p100", "downgrade_p100", "upgrade_p100",
              "lightning_p100", "towers_mean", "kills", "hp_final", "rounds"):
        for arm in ("A", "B"):
            xs = [x[k] for x in agg[arm] if x[k] == x[k]]
            m, l, h, _nn = _ci(xs)
            out[f"{arm}_{k}"] = m
            out[f"{arm}_{k}_ci"] = [l, h]
    out["A_hold_list"] = [x["hold_pct"] for x in agg["A"] if x["hold_pct"] == x["hold_pct"]]
    out["B_hold_list"] = [x["hold_pct"] for x in agg["B"] if x["hold_pct"] == x["hold_pct"]]
    out["A_build_list"] = [x["build_p100"] for x in agg["A"] if x["build_p100"] == x["build_p100"]]
    out["B_build_list"] = [x["build_p100"] for x in agg["B"] if x["build_p100"] == x["build_p100"]]
    out["A_hold_a_won"] = [h for h, w in zip(out["A_hold_list"], awon_list) if w]
    out["A_hold_a_lost"] = [h for h, w in zip(out["A_hold_list"], awon_list) if not w]
    out["A_build_a_won"] = [h for h, w in zip(out["A_build_list"], awon_list) if w]
    out["A_build_a_lost"] = [h for h, w in zip(out["A_build_list"], awon_list) if not w]
    out["seed_rate"] = seed_rate
    return out



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="match_results/qmlp_leaf_ab_20261115")
    ap.add_argument("--seeds", default="100-115")
    ap.add_argument("--max-files", type=int, default=0, help="每臂最多扫几个 dump 文件（0=全部）")
    ap.add_argument("--skip-dump", action="store_true",
                    help="只读日志（读数 0/2），不扫 dump（读数 1/3 会缺席）；几秒出结果")
    ap.add_argument("--lams", default="", help="逗号分隔的 λ（默认自动扫 lam* 子目录）")
    ap.add_argument("--md-out", default="")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    root = Path(a.root)
    root = root if root.is_absolute() else REPO / root
    seeds = beh.parse_seeds(a.seeds)
    dirs: list[tuple[float, Path]] = []
    if a.lams:
        for s in a.lams.replace(" ", ",").split(","):
            if s.strip():
                dirs.append((float(s), root / ("lam" + s.strip().replace(".", ""))))
    else:
        for d in sorted(root.glob("lam*")):
            lam = dir_lambda(d)
            if lam is None:
                continue
            dirs.append((lam, d))
    dirs.sort()
    if not dirs:
        print(f"[uc] !! {root} 下没有 lam*", file=sys.stderr)
        return 2

    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    R: list[dict] = []
    for lam, d in dirs:
        res = d / "res"
        if not res.is_dir():
            continue
        print(f"[uc] lam={lam:g} 读日志...", flush=True)
        base = scan_behavior(res, seeds)
        print(f"[uc] lam={lam:g} 扫 dump_a / dump_b（max_files={a.max_files}）...", flush=True)
        da = (scan_dump(res / "dump_a", lam, a.max_files)
              if (not a.skip_dump and (res / "dump_a").is_dir()) else None)
        db = (scan_dump(res / "dump_b", 0.0, a.max_files)
              if (not a.skip_dump and (res / "dump_b").is_dir()) else None)
        R.append(dict(lam=lam, dir=str(d), beh=base, A=da, B=db))

    def F(d: dict, key: str) -> list[float]:
        return [f[key] for f in d["per_file"] if f[key] == f[key]]

    say("# qmlp 叶子项 `λ × ΣQ_mlp` 的 U 形胜率：三读数（2026-11-15）")
    say("")
    say("A = 挑战臂（`AZAI_QMLP_LEAF_K=λ`），B = 现役（**同一条代码、λ=0**，其余 env 逐字相同，"
        "每档各跑一遍 32 局镜像）⇒「A 胜率」= λ 相对 λ=0 的净效应。"
        "**B 臂 5 批之间的差异 = 这批数据的噪声下限**（同一配置重复跑也会差这么多）。")
    say("")
    say("## 0. 胜率（口径 `verdict=engine`；seeds 100-115 × 2 座位 = 32 局/档）")
    say("")
    say("| λ | n | A 胜 | A 胜率 | Wilson95 | **种子聚类 bootstrap 95%** | 二项 p(对 50%) | "
        "Δhp(A−B) | 配对 Δhp（按 seed）t95 | A 回合数 |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for r in R:
        b = r["beh"]
        say(f"| **{r['lam']:g}** | {b['n']} | {b['wins']} | {b['rate'] * 100:.1f}% | "
            f"[{b['wilson'][0] * 100:.1f}, {b['wilson'][1] * 100:.1f}] | "
            f"[{b['rate_cluster_ci'][0] * 100:.1f}, {b['rate_cluster_ci'][1] * 100:.1f}] | "
            f"{b['binom_p2']:.3f} | {b['dhp_mean']:+.1f} | "
            f"{b['seed_dhp_mean']:+.1f} [{b['seed_dhp_ci'][0]:+.1f}, {b['seed_dhp_ci'][1]:+.1f}] | "
            f"{b['A_rounds']:.0f} |")
    say("")
    say("⚠️ 镜像配对 ⇒ 每个 seed 的 2 局高度相关，**有效样本更接近 16 而不是 32**，"
        "所以 `种子聚类 bootstrap` 那列才是可信的区间（它重采样 seed，不重采样单局）。")
    say("")

    say("## 1. 读数 1 — 叶子值位移（A 臂 dump 的 `tree.leaves[].info`）")
    say("")
    say("`q_sum` = 路径动作 Q 之和（**未乘 λ** =「叶子被加的量 / λ」）；`v_raw` = 加动作项**之前**的"
        "值网叶子值；位移 = `λ × mean(q_sum)`（只统计 `q_applied=true` 的非终局叶子，终局叶子不叠）。"
        "B 臂 λ=0 时 `q_sum`/`v_raw` 根本不写 ⇒ 它的 `leaf_v` 就是原值网叶子。")
    say("")
    say("「局级 mean±CI」的 n = dump 文件数（一个文件 = 一局的一个座位 = 独立单元），"
        "**不是**叶子数 —— 同一局叶子高度相关，用叶子数当 n 会把 CI 假缩小一个量级。")
    say("")
    say("| λ | 文件 | 叶子数 | 池化 `q_sum` 均值 | 池化 std | p10 / p50 / p90 | q_sum<0 占比 | "
        "**局级 `q_sum` 均值±95%CI** | **位移 λ×(局级均值)** | v_raw 池化均值 | leaf_v 池化均值 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R:
        A = r["A"]
        if not A:
            continue
        m, lo, hi, nn = _ci(F(A, "q_mean"))
        say(f"| **{r['lam']:g}** | {A['n_files']} | {A['n_leaf']} | {A['q_mean']:+.4f} | "
            f"{A['q_std']:.4f} | {A['q_p10']:+.2f} / {A['q_p50']:+.2f} / {A['q_p90']:+.2f} | "
            f"{A['q_frac_neg'] * 100:.1f}% | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
            f"**{r['lam'] * m:+.4f}** | {A['v_raw_mean']:+.4f} | {A['leaf_v_mean_leafq']:+.4f} |")
    say("")
    # 合并所有 λ 的局级均值（最好的"真实对局 ΣQ 平均"估计）
    allq = []
    for r in R:
        if r["A"]:
            allq += F(r["A"], "q_mean")
    m, lo, hi, nn = _ci(allq)
    say(f"**五档全并**（{nn} 个文件当独立单元）：局级 `q_sum` 均值 **{m:+.4f}**，"
        f"95%CI [{lo:+.4f}, {hi:+.4f}]；文件间 std = "
        f"{float(np.std(allq, ddof=1)):.3f}。")
    say("")
    say("**逐文件（= 逐局）的 `q_sum` 均值**，看「同一档内不同局之间差多少」（这才是噪声量级）：")
    say("")
    for r in R:
        A = r["A"]
        if not A:
            continue
        xs = [f["q_mean"] for f in A["per_file"] if f["q_mean"] == f["q_mean"]]
        if not xs:
            continue
        s = " ".join(f"{x:+.2f}" for x in sorted(xs))
        say(f"* λ={r['lam']:g}（{len(xs)} 局，升序）：{s}")
    say("")
    say("**`q_sum` 按回合段**（池化；检验「ΣQ 均值 −0.137 是早盘伪影」这个说法）：")
    say("")
    say("| λ | " + " | ".join(RB_KEYS) + " |")
    say("|---|" + "---|" * len(RB_KEYS))
    for r in R:
        A = r["A"]
        if not A:
            continue
        cells = " | ".join(f"{A['per_round'][k][1]:+.3f} (n={A['per_round'][k][0]})"
                           if k in A["per_round"] else "—" for k in RB_KEYS)
        say(f"| **{r['lam']:g}** | {cells} |")
    say("")
    say("`q_n`（路径上我方动作数）直方图 & `q_path` 逐动作类 Q 均值：")
    say("")
    for r in R:
        A = r["A"]
        if not A:
            continue
        shape = " / ".join(f"{CLS_NAME.get(c, str(c))} {A['per_cls'][c][1]:+.3f}"
                           for c in (17, 0, 16, 23, 21, 22) if c in A["per_cls"])
        upg = [v for c, v in A["per_cls"].items() if 1 <= c <= 15]
        if upg:
            shape += f" / 升级 {float(np.mean([v[1] for v in upg])):+.3f}"
        say(f"* λ={r['lam']:g}：q_n {json.dumps(A['qn_hist'])}；类 Q：{shape}")
    say("")

    say("## 2. 读数 2 — 动作比例随 λ（口径 = `analyze_value_ab_behavior.py`，每 100 回合）")
    say("")
    say("| λ | HOLD% A | HOLD% B | 建塔/100 A | 建塔/100 B | 拆塔/100 A | 拆塔/100 B | "
        "升级/100 A | 升级/100 B | 闪电/100 A | 闪电/100 B | 塔数 A | 塔数 B |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R:
        b = r["beh"]
        say(f"| **{r['lam']:g}** | {b['A_hold_pct']:.1f} | {b['B_hold_pct']:.1f} | "
            f"{b['A_build_p100']:.2f} | {b['B_build_p100']:.2f} | "
            f"{b['A_downgrade_p100']:.2f} | {b['B_downgrade_p100']:.2f} | "
            f"{b['A_upgrade_p100']:.2f} | {b['B_upgrade_p100']:.2f} | "
            f"{b['A_lightning_p100']:.2f} | {b['B_lightning_p100']:.2f} | "
            f"{b['A_towers_mean']:.2f} | {b['B_towers_mean']:.2f} |")
    say("")
    allb = [r["beh"]["B_hold_pct"] for r in R]
    allbb = [r["beh"]["B_build_p100"] for r in R]
    say("| λ | ΔHOLD%(A−B) | Δ建塔 | Δ拆塔 | Δ升级 | Δ闪电 | 该档 A 的 HOLD% 逐局 CI | "
        "噪声参考（**本次跑到的各档** B 臂，同一个 λ=0 配置） |")
    say("|---|---|---|---|---|---|---|---|")
    for r in R:
        b = r["beh"]
        _m, lo, hi, _n = _ci(b["A_hold_list"])
        say(f"| **{r['lam']:g}** | {b['A_hold_pct'] - b['B_hold_pct']:+.1f} | "
            f"{b['A_build_p100'] - b['B_build_p100']:+.2f} | "
            f"{b['A_downgrade_p100'] - b['B_downgrade_p100']:+.2f} | "
            f"{b['A_upgrade_p100'] - b['B_upgrade_p100']:+.2f} | "
            f"{b['A_lightning_p100'] - b['B_lightning_p100']:+.2f} | "
            f"{b['A_hold_pct']:.1f} [{lo:.1f}, {hi:.1f}] | "
            f"HOLD% {min(allb):.1f}~{max(allb):.1f} / 建塔 {min(allbb):.2f}~{max(allbb):.2f} |")
    say("")
    say("**A 臂「赢的局」vs「输的局」的行为**（同档内比较，看「HOLD 多的局是不是输的那批」；"
        "⚠️ 反向因果也成立——输的局自然更闲，所以只作描述不作因果）：")
    say("")
    say("| λ | A 赢的局 HOLD% | A 输的局 HOLD% | 差 | A 赢的局 建塔/100 | A 输的局 建塔/100 | 差 |")
    say("|---|---|---|---|---|---|---|")
    for r in R:
        b = r["beh"]
        m1, l1, h1, _ = _ci(b["A_hold_a_won"])
        m2, l2, h2, _ = _ci(b["A_hold_a_lost"])
        m3, l3, h3, _ = _ci(b["A_build_a_won"])
        m4, l4, h4, _ = _ci(b["A_build_a_lost"])
        say(f"| **{r['lam']:g}** | {m1:.1f} [{l1:.1f}, {h1:.1f}] | {m2:.1f} [{l2:.1f}, {h2:.1f}] | "
            f"{m1 - m2:+.1f} | {m3:.2f} | {m4:.2f} | {m3 - m4:+.2f} |")
    say("")

    say("## 3. 读数 3 — HOLD 候选的 `score`（= 根 W/N = 搜索 Q）名次随 λ")
    say("")
    say("`cands` 在 per-decision 形态下**每个决策的全部候选**都有 `bundle`/`score`（`score=null` = 没被访问）；"
        "`bundle=[]` 的候选 = HOLD。名次 = 在本决策所有有限 `score` 的候选里降序排第几（1 = 最高）；"
        "`名次%` = 名次 / 候选数（越小越靠前）。只统计候选数 ≥3 且含 HOLD 的决策。"
        "⚠️ 最终选择就是 `score` 的 argmax（`flat_rollout_greedy.py` 里 `nanargmax(_selection)`），"
        "所以「HOLD 是最高分」≡「HOLD 被选中」，两列必然相等。")
    say("")
    say("| λ | 臂 | 文件 | 决策数 | 候选数均值 | **HOLD 是最高分的比例（局级±CI）** | "
        "HOLD 名次均值 | HOLD 名次%（局级均值±CI） | HOLD 分 − 最高非HOLD 分（局级±CI） | "
        "HOLD score 均值 | 选中候选 score 均值 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R:
        for arm in ("A", "B"):
            d = r[arm]
            if not d:
                continue
            m1, l1, h1, _ = _ci(F(d, "hold_top1"))
            m2, l2, h2, _ = _ci(F(d, "hold_rank_pct"))
            m3, l3, h3, _ = _ci(F(d, "hold_gap"))
            m4, l4, h4, _ = _ci(F(d, "hold_score"))
            m5, l5, h5, _ = _ci(F(d, "best_score"))
            say(f"| **{r['lam']:g}** | {arm} | {d['n_files']} | {d['n_dec']} | — | "
                f"{m1 * 100:.1f}% [{l1 * 100:.1f}, {h1 * 100:.1f}] | "
                f"{m2:.3f} | {m2:.3f} [{l2:.3f}, {h2:.3f}] | "
                f"{m3:+.4f} [{l3:+.4f}, {h3:+.4f}] | "
                f"{m4:+.4f} [{l4:+.4f}, {h4:+.4f}] | {m5:+.4f} [{l5:+.4f}, {h5:+.4f}] |")
    say("")
    say("各臂 HOLD「是最高分」比例的**逐局分布**（看 5 档之间是不是比局间波动还小）：")
    say("")
    for r in R:
        for arm in ("A", "B"):
            d = r[arm]
            if not d:
                continue
            xs = sorted(x for x in F(d, "hold_top1"))
            if not xs:
                continue
            say(f"* λ={r['lam']:g} {arm}（{len(xs)} 局）：" + " ".join(f"{x * 100:.0f}%" for x in xs))
    say("")

    if a.json_out:
        p = Path(a.json_out)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        slim = []
        for r in R:
            d: dict = dict(lam=r["lam"], beh=r["beh"])
            for arm in ("A", "B"):
                if r[arm]:
                    d[arm] = {k: v for k, v in r[arm].items()}
            slim.append(d)
        p.write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[uc] json -> {p}")
    if a.md_out:
        p = Path(a.md_out)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[uc] md -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
