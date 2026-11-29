#!/usr/bin/env python3
"""第三臂读数：**E15（γ=0.98 + 目标条件探索 + 双退火）有没有把 SNIPER（类 8）的 logit 抬起来？**

要回答的唯一问题
----------------
要回答的是：**E15 训完之后，策略**自己**对 SNIPER（类 8 `UP_SNIPER`）的偏好
（中心化 logit / 排名 / argmax）比 E11b、E8b 高了吗？** —— 也就是「偏置从
**固定剂量、两边都加**（E11b）变成 **双退火后几乎无偏置**（E15）以后，
策略自己把 SNIPER 学成什么样了」。

这条读数是 E15 的判据③：**后期 p_eff<0.05、几乎不加偏置时，SNIPER 的中心化 logit
如果仍然明显高于 E11b 的水平**，说明「发现 → 留住」成立（不是拐杖）；
如果掉回 E8b 的水平，说明 E11b 的抬升只是拐杖。

三个臂（全部 `iter0040.pt`、全部 `arch=small`）：

| 臂 | ckpt | 是什么 |
|---|---|---|
| **E8b** | `training_history/ppo_v3_e8b_scratch_control/iter0040.pt` | λ=0 干净基线，**从未见过 L2 可用** |
| **E11b** | `training_history/ppo_v3_e11b_goal_both_sides/iter0040.pt` | **固定剂量**两边都加（`p=0.6`）+ `CTRL` 伪目标，pool 5/9/8/CTRL，γ=0.98 |
| **E15** | `training_history/ppo_v3_e15_g098_goal_anneal/iter0040.pt` | E11b 配方 + **γ=0.98** + **双退火**（`c0=0.06 grow=8 ε=50` ⇒ p_eff 0.5→~0.02；`eta_end=0.2` ⇒ η_eff 1.0→0.2；pool 去掉 CTRL） |

**同一个测量点集**（**必须复用**，换点集就不能与 §10 / §10.1 的读数比）：

* **语料 A**（= `docs/e11_goal_bias_20261123.md` §10 的口径，**n=110**）：
  `match_results/ladder_logs/M48_E3TOP1_VS_RUNNERUP/*.log` 里**对手座位**上
  「有 QUICK 塔 **且** 金币 ≥ 200」的决策点 ⇒ 这正是「类 8 可用」的唯一点集，
  也是 §10 里 SNIPER 唯一的读数来源。
* **语料 B**（= 同文件 §10.1 §⑤ 的口径，**n=216**）：
  `match_results/e11_selfplay_trace` 里「**有 QUICK 塔但买不起**（类 8 不在 `avail`）」的决策点
  ⇒ 与「能不能买」解耦，只问「先验给这一类打多少分」。

口径（与 §10 / §10.1 **逐条相同**，一个字都不改）
-----------------------------------------------
* **载入只走 `ppo_v3_train.load_ckpt`**（`Policy(ckpt_path=...)` 对 `arch=small` 会**静默忽略**
  骨干权重 ⇒ 量出来全是随机噪声，本仓已经踩过三次）。
* **logits = 原始输出**：`pol({"board","stats"})`，**不加** `masked_log_softmax`、
  **不加** goal bias、**不加** press。`prob` / 排名才用 `avail_mask`。
* **决策点** = 正要 `apply_operation_list` 本座位这一回合 op 的那一刻
  （p0 先落、p1 后落）；`available_classes(state, seat)` 用**默认 24 类全开**。
* **保真门**：回放终局 `base_hp` 必须**逐位等于**日志里的 `RESULT ... base_hp=` / `hp=`，
  否则整局丢弃并计数。
* **单进程、单线程**（`torch.set_num_threads(1)`）：训练在跑时也不抢资源；不跑对局、不训练。
* 每个统计带 `n`；`n < --min-n`（默认 20）标「⚠️样本不足」。
* **两套语料分别报，绝不混**（它们的局面分布不同：A 是「有塔有钱」、B 是「有塔没钱」）。

三个必须分开的概念（本文件的主心骨）
----------------------------------
1. **原始 logit** `L_j`：策略给类 j 的原始分。**跨臂**不可直接比 —— E11b↔E8b 的
   全类漂移 `|Δ| p50 = 4.36`（§10 已记录），E15↔E11b 同样会漂。
2. **中心化 logit** `L_j − mean_{k∈avail} L_k`：argmax / masked-softmax 对「所有类一起平移」
   **不敏感** ⇒ **只有这个量决定选不选它**。本文件所有"有没有抬起来"的结论都只用它。
   * **基准 = 该决策点的全部「合法（available）类」，不是全部 24 类**（用户 2026-11-24 明确：
     不可用的类被 `avail_mask` 掩掉、**不该进基准**）。本文件**以它为唯一判定口径**；
     `centered24()`（全 24 类均值）只作为**并列的第二列**给出，方便与旧读法对照 ——
     两列在可用类数少时差别很大（语料 B 的可用类数 p50 = 2）。
   * 定义与 §10 的 `delta_block` 一致：**均值取 `avail` 全集**（语料 A 里类 8 本身也在 `avail`
     ⇒ 均值包含它自己，会把它自己拉低 `1/n_avail` 倍；语料 B 里类 8 不在 `avail` ⇒ 均值不含它）。
3. **与同父类兄弟的差距** `L_6 − L_8`、`L_7 − L_8`（6 `UP_QUICK_PLUS`、7 `UP_DOUBLE`，
   和 8 `UP_SNIPER` 同父 = `QUICK`）：**两个类的差本身就与平移无关** ⇒ 这是
   「想不想升」**最干净**的指标，**完全免疫整体漂移**，可以直接跨臂比。

复用（**不另写一套**）
--------------------
```python
from _measure_l2_logits import (build_model, l2_classes, l2_parents, point_stats, quant,
                                parse_m48_log, our_seats_of, replay_game, ...)
from _measure_l2_logits_selfplay import collect_traces, replay_one
```
* 语料 A 直接用 `_measure_l2_logits.replay_game(log, models, …)` —— 它本来就支持
  **一次回放 × 多模型前向**（`models` 是 dict），把三臂塞进去就是**同一批决策点**。
* 语料 B 用 `_measure_l2_logits_selfplay.replay_one(log, model, …)` —— 它只吃**一个**模型
  ⇒ 三臂各跑一遍回放，然后**逐点校验三遍的决策点集逐位相同**（`seat/round/coins/towers/avail`）
  再把三份 `lg` 合到一个点上。校验不通过就 raise（宁可崩，不要拼错点）。

用法
----
    P=D:/anaconda3/envs/pytorch-gpu/python.exe
    $P -u code/test_match/_measure_l2_logits_e15.py --corpus both \\
        --md _tmp/l2_e15.md --json _tmp/l2_e15.json
    $P -u code/test_match/_measure_l2_logits_e15.py \\
        --append-doc docs/e14_e15_gamma_contrast_20261123.md   # 追加一节，不覆盖
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
try:
    os.add_dll_directory(r"C:/mingw64/bin")
except (AttributeError, FileNotFoundError, OSError):
    pass

# ─── 复用 §10 / §10.1 的**同一份实现**（L2 定义 / 载入 / 原始 logits / 逐点读数）───
from _measure_l2_logits import (                                   # noqa: E402
    E8B_CKPT, build_model, cshort, l2_classes, l2_parents,
    l2_target_types, our_seats_of, parse_m48_log, point_stats, quant, rank_bucket,
    replay_game,
)
from _measure_l2_logits_selfplay import collect_traces, replay_one   # noqa: E402

# ─── 三臂（顺序 = 报表顺序；E8b 基线 / E11b 中间臂 / **E15 待判臂**）────────────
E11B_CKPT = "training_history/ppo_v3_e11b_goal_both_sides/iter0040.pt"
E15_CKPT = "training_history/ppo_v3_e15_g098_goal_anneal/iter0040.pt"
ARMS: tuple[tuple[str, str], ...] = (
    ("E8b", E8B_CKPT),
    ("E11b", E11B_CKPT),
    ("E15", E15_CKPT),
)
#: 被问的那一类（**类号 8 = `UP_SNIPER`**，目标塔型是 23；两个 23 必须分开写）
SNIPER_CLS, SNIPER_TOWER = 8, 23
#: 同父类（`QUICK`）的两个兄弟：6 `UP_QUICK_PLUS`、7 `UP_DOUBLE`
SIBLINGS = (6, 7)
DEFAULT_TAG = "M48_E3TOP1_VS_RUNNERUP"
DEFAULT_TRACE = "match_results/e11_selfplay_trace"
#: 语料 B 的 48 个流水里只有 24 局逐位不同（`--rng-mode actor`，A=B 时同 seed 两局是同一条轨迹）
B_DUP_NOTE = 2.0

#: **口径复核**用的既有读数（`docs/e11_goal_bias_20261123.md` §10 / §10.1 §⑤ 里印出来的数）。
#: 它们只在「点集与统计口径**完全**相同」时才该被逐位复现 ⇒ 是本文件的**回归测试**。
DOC_A = {"where": "§②（桶 `m48/opp`，n=110）", "n": 110, "n_scanned": 8125,
         "E11b": {"logit_p50": 11.1521, "logit_p90": 18.7082, "margin_p50": 3.7175,
                  "rank_av_p50": 2.0},
         "sib": {}}
DOC_B = {"where": "§①'（补充读数，n=216）", "n": 216,
         "E11b": {"logit_p50": 5.1209, "logit_p90": 6.1972, "rank_all_p50": 3.0,
                  "margin_p50": -3.6668}}
GATE_TOL = 1e-3


# ─── 统计小工具（都建在 §10 的 `point_stats` 之上，不重算 margin/排名）──────────
def centered(L: Any, av: Sequence[int], j: int) -> float:
    """**中心化 logit**：`L_j − mean_{k∈avail} L_k`（均值取 `avail` 全集，与 §10 同口径）。

    为什么必须报这个：`argmax` 与 masked-softmax 对「所有类一起平移」**不敏感** ⇒
    原始 logit 的跨臂差里混着整体漂移（§10 记的 4.36），只有中心化值才是「相对同点竞争者
    把这一类往前推了多少」。⚠️ 语料 A 里类 8 本身可用 ⇒ 均值**包含它自己**；
    语料 B 里类 8 不可用 ⇒ 均值不含它。两套语料的中心化值因此**不能互相加减**。
    """
    import numpy as np

    av = sorted(int(c) for c in av)
    if not av:
        return float("nan")
    L = np.asarray(L, dtype=np.float64)
    return float(L[int(j)] - float(np.mean([L[c] for c in av])))


def centered24(L: Any, j: int) -> float:
    """**全 24 类基准**的中心化 logit：`L_j − mean_{k=0..23} L_k`。

    ⚠️ 这**不是**主口径（用户 2026-11-24 明确）：不可用的类被 `avail_mask` 掩掉、
    **不该进基准** ⇒ 主口径一律是 `centered()`（均值取 `available_classes`）。
    这里只作为**并列的第二列**报出来，方便与「按 24 类均值」的旧读法对照；
    两列在可用类数少时（语料 B 的 p50 = 2）差别会很大。
    """
    import numpy as np

    L = np.asarray(L, dtype=np.float64)
    return float(L[int(j)] - float(np.mean(L)))


def max_avail(L: Any, av: Sequence[int]) -> float:
    import numpy as np

    av = [int(c) for c in av]
    if not av:
        return float("nan")
    return float(np.max(np.asarray(L, dtype=np.float64)[av]))


def arm_stats(rows: Sequence[dict], arm: str, j: int) -> dict:
    """一个臂在**一批点**上对类 `j` 的全部读数（原始 / 中心化 / margin / 排名 / prob / argmax）。"""
    st = [point_stats(r["lg"][arm], r["avail"], int(j)) for r in rows]
    cen = [centered(r["lg"][arm], r["avail"], int(j)) for r in rows]
    n = len(st)
    if n == 0:
        return {"n": 0}
    has_j = sum(1 for r in rows if int(j) in [int(c) for c in r["avail"]])
    #: 类 `j` **不在** `avail` 里时，`is_argmax` 结构上恒 False ⇒ 另给一个
    #: 「若把它塞进 avail 会不会赢」的计数（只在语料 B 有意义）
    would = sum(1 for r in rows
                if float(r["lg"][arm][int(j)]) > max_avail(r["lg"][arm], r["avail"]) + 1e-12)
    return {
        "n": n, "n_avail_has_j": has_j,
        "logit_p50": quant([s["logit"] for s in st], 0.50),
        "logit_p90": quant([s["logit"] for s in st], 0.90),
        "cen_p50": quant(cen, 0.50), "cen_p90": quant(cen, 0.90),
        "cen_mean": float(sum(cen) / n),
        "cen24_p50": quant([centered24(r["lg"][arm], int(j)) for r in rows], 0.50),
        "margin_p50": quant([s["margin"] for s in st], 0.50),
        "margin_p90": quant([s["margin"] for s in st], 0.90),
        "rank_all_p50": quant([s["rank_all"] for s in st], 0.50),
        "rank_all_p90": quant([s["rank_all"] for s in st], 0.90),
        "rank_av_p50": quant([s["rank_av"] for s in st], 0.50),
        "prob_p50": quant([s["prob"] for s in st], 0.50),
        "n_argmax": int(sum(1 for s in st if s["is_argmax"])),
        "n_would_win": int(would),
        "n_avail_p50": int(quant([s["n_avail"] for s in st], 0.50)),
        "cen": cen,
        "rank_all_hist": dict(Counter(rank_bucket(int(s["rank_all"])) for s in st)),
    }


def sib_stats(rows: Sequence[dict], arm: str, j: int) -> dict:
    """类 `j`（6/7/8）的原始 + 中心化 logit，以及与 SNIPER 的**差**（差与平移无关）。"""
    raw = [float(r["lg"][arm][int(j)]) for r in rows]
    cen = [centered(r["lg"][arm], r["avail"], int(j)) for r in rows]
    gap = [float(r["lg"][arm][int(j)]) - float(r["lg"][arm][SNIPER_CLS]) for r in rows]
    n = len(rows)
    return {"n": n,
            "raw_p50": quant(raw, 0.50) if n else float("nan"),
            "cen_p50": quant(cen, 0.50) if n else float("nan"),
            "gap_p50": quant(gap, 0.50) if n else float("nan"),
            "gap_mean": (sum(gap) / n) if n else float("nan"),
            "cen": cen, "gap": gap}


def pair_delta(rows: Sequence[dict], a: str, b: str, j: int) -> dict:
    """**同一批点**上 `b − a` 的逐点差：原始 / 中心化 / 排名 / argmax / 与兄弟的差距。"""
    import numpy as np

    n = len(rows)
    if n == 0:
        return {"n": 0}
    d_raw, d_cen, d_rk24, d_rkav, d_gap = [], [], [], [], {c: [] for c in SIBLINGS}
    n_argmax_b = 0
    for r in rows:
        sa = point_stats(r["lg"][a], r["avail"], int(j))
        sb = point_stats(r["lg"][b], r["avail"], int(j))
        d_raw.append(sb["logit"] - sa["logit"])
        d_cen.append(centered(r["lg"][b], r["avail"], int(j))
                     - centered(r["lg"][a], r["avail"], int(j)))
        d_rk24.append(sb["rank_all"] - sa["rank_all"])
        d_rkav.append(sb["rank_av"] - sa["rank_av"])
        n_argmax_b += int(sb["is_argmax"])
        for c in SIBLINGS:
            #: 差距的差 = `(L_c − L_8)` 在 b 与 a 上的差 ⇒ **缩了多少**（>0 = 差距缩小）
            gb = float(r["lg"][b][c]) - float(r["lg"][b][SNIPER_CLS])
            ga = float(r["lg"][a][c]) - float(r["lg"][a][SNIPER_CLS])
            d_gap[c].append(gb - ga)
    #: 全 24 类的整体漂移（判「原始 logit 的差能不能读」的那把尺，与 §10 同一算法）
    La = np.stack([np.asarray(r["lg"][a], dtype=np.float64) for r in rows])
    Lb = np.stack([np.asarray(r["lg"][b], dtype=np.float64) for r in rows])
    d = Lb - La
    per_cls = d.mean(axis=0)
    #: **竞争者那一半**：`Δ中心化 = Δ原始 − mean_{k∈avail} Δ_k` ⇒ 这个差就是「同点竞争者平均挪了多少」。
    #: 它把「SNIPER 自己涨了」和「别的类被压下去了」拆开 —— 抬升来源必须交代清楚。
    d_rest = [float(x) - float(y) for x, y in zip(d_raw, d_cen)]
    return {"n": n,
            "d_raw_p50": quant(d_raw, 0.50), "d_raw_mean": float(np.mean(d_raw)),
            "d_cen_p50": quant(d_cen, 0.50), "d_cen_p90": quant(d_cen, 0.90),
            "d_cen_mean": float(np.mean(d_cen)),
            "d_rest_p50": quant(d_rest, 0.50), "d_rest_mean": float(np.mean(d_rest)),
            "frac_cen_pos": float(np.mean(np.asarray(d_cen) > 0)),
            "d_rank24_p50": quant(d_rk24, 0.50),
            "d_rankav_p50": quant(d_rkav, 0.50),
            "n_argmax_b": n_argmax_b,
            "d_gap": {int(c): {"p50": quant(v, 0.50), "mean": float(np.mean(v)),
                               "frac_pos": float(np.mean(np.asarray(v) > 0))}
                      for c, v in d_gap.items()},
            #: 整体漂移：所有（点 × 24 类）的 |Δ| 中位数 + 最被推动的类
            "drift_abs_p50": float(np.median(np.abs(d))),
            "drift_top_cls": int(np.argmax(np.abs(per_cls))),
            "drift_top_val": float(per_cls[int(np.argmax(np.abs(per_cls)))])}


# ─── 语料 A：M48 对手座位的 L2-可用点（三臂**一次回放**）──────────────────────
def build_corpus_a(models: dict, tag: str, stride: int = 1) -> dict:
    """`_measure_l2_logits.replay_game` 一次回放 ⇒ 三臂在同一批点上的 `lg`（§10 口径）。

    `replay_game(log, models, seats, stride, src, own_seats=…)` 的 `models` 本来就是 dict
    ⇒ 天然「同一个决策点、三臂各前向一次」，**不存在三遍回放不同步的风险**。
    只保留 `kind == "opp"`（对手座位）且 **类 8 可用** 的点 ⇒ 与 §10 的 110 点是同一批。
    """
    d = REPO / "match_results" / "ladder_logs" / tag
    logs = [p for p in sorted(d.glob("*.log")) if not p.name.startswith("_")]
    ok, bad, rows, n_scanned = 0, [], [], 0
    for p in logs:
        log = parse_m48_log(p)
        own = our_seats_of(log) or [0, 1]
        try:
            g = replay_game(log, models, [0, 1], int(stride), "m48", own_seats=own)
        except Exception as exc:                       # noqa: BLE001
            print("[skip] m48/%s：%s: %s" % (p.name, type(exc).__name__, exc), flush=True)
            bad.append({"token": p.stem, "reason": "%s: %s" % (type(exc).__name__, exc)})
            continue
        if not g["faithful"]:
            print("[skip] m48/%s：保真失败 回放=%s != RESULT=%s"
                  % (g["token"], g["hp_replay"], g["hp_result"]), flush=True)
            bad.append({"token": g["token"],
                        "reason": "base_hp 回放=%s != RESULT=%s"
                                  % (g["hp_replay"], g["hp_result"])})
            continue
        ok += 1
        n_scanned += int(g["n_scanned"].get("opp", 0))
        rows.extend([r for r in g["rows"]
                     if r["kind"] == "opp" and SNIPER_CLS in [int(c) for c in r["l2av"]]])
        print("[m48] %s seed=%d 扫码(opp)=%d L2-可用点(opp)=%d hp=%s"
              % (g["token"], g["seed"], int(g["n_scanned"].get("opp", 0)),
                 len([r for r in g["rows"] if r["kind"] == "opp"]), g["hp_replay"]),
              flush=True)
    return {"name": "A", "rows": rows, "n_games": ok, "n_games_all": len(logs),
            "n_scanned": n_scanned, "bad": bad, "tag": tag}


# ─── 语料 B：E11b 自对弈里「有 QUICK 塔但买不起」的点（三臂**各回放一遍 + 逐点校验**）──
def build_corpus_b(models: dict, trace_dir: str, stride: int = 1) -> dict:
    """`_measure_l2_logits_selfplay.replay_one` 只吃**一个**模型 ⇒ 三臂各回放一遍。

    代价是三遍回放（48 局 / 4.6 万决策点，单进程约 3×10 s），换来的好处是**不魔改任何
    现有函数**。三遍的决策点集必须**逐位相同**（`(seat, round, coins, towers, avail)`），
    否则 raise —— 这条校验同时证明回放是确定性的、三臂量的是**同一批点**。
    """
    d = Path(trace_dir)
    d = d if d.is_absolute() else (REPO / d)
    games = collect_traces(d)
    if not games:
        raise FileNotFoundError("没有 `seed*_seata*.log`：" + str(d))
    ok, bad = 0, []
    per_arm: dict = {nm: [] for nm in models}          # 每局一条 "extra" 列表
    for path, log in games:
        faithful = True
        for nm, m in models.items():
            try:
                g = replay_one(log, m, stride=int(stride), extra_quick=True)
            except Exception as exc:                   # noqa: BLE001
                print("[skip] %s[%s]：%s: %s" % (path.name, nm, type(exc).__name__, exc),
                      flush=True)
                bad.append({"token": path.stem, "arm": nm,
                            "reason": "%s: %s" % (type(exc).__name__, exc)})
                faithful = False
                break
            if not g["faithful"]:
                print("[skip] %s[%s]：保真失败 回放=%s != RESULT=%s"
                      % (path.name, nm, g["hp_replay"], g["hp_result"]), flush=True)
                bad.append({"token": path.stem, "arm": nm,
                            "reason": "base_hp 回放=%s != RESULT=%s"
                                      % (g["hp_replay"], g["hp_result"])})
                faithful = False
                break
            per_arm[nm].append(g["extra"])
        if faithful:
            ok += 1
    # ── 逐点校验 + 合并三份 `lg` ─────────────────────────────────────────────
    def meta(e: dict) -> tuple:
        return (int(e["seat"]), int(e["round"]), int(e["coins"]),
                tuple(int(t) for t in e["towers"]), tuple(sorted(int(c) for c in e["avail"])))

    rows: list = []
    names = list(models)
    n_game = len(per_arm[names[0]])
    for gi in range(n_game):
        base = per_arm[names[0]][gi]
        for nm in names[1:]:
            other = per_arm[nm][gi]
            if len(other) != len(base):
                raise RuntimeError("第 %d 局：%s 的补充点数 %d != %s 的 %d（回放不同步）"
                                   % (gi, nm, len(other), names[0], len(base)))
            for i, (e0, e1) in enumerate(zip(base, other)):
                if meta(e0) != meta(e1):
                    raise RuntimeError("第 %d 局第 %d 点：%s 与 %s 的决策点不一致"
                                       "（%s vs %s）" % (gi, i, names[0], nm, meta(e0), meta(e1)))
        for i, e0 in enumerate(base):
            rows.append({"seat": int(e0["seat"]), "round": int(e0["round"]),
                         "coins": int(e0["coins"]),
                         "towers": tuple(int(t) for t in e0["towers"]),
                         "avail": [int(c) for c in e0["avail"]],
                         "lg": {nm: per_arm[nm][gi][i]["lg"] for nm in names}})
    return {"name": "B", "rows": rows, "n_games": ok, "n_games_all": len(games),
            "n_scanned": 0, "bad": bad, "trace": str(d.relative_to(REPO).as_posix()
                                                     if d.is_relative_to(REPO) else d)}


# ─── 报告 ──────────────────────────────────────────────────────────────────
def gate_block(corp: dict, out: list) -> dict:
    """**口径复核**：把本文件量到的 **E11b** 那一列与
    `docs/e11b_goal_both_readout_20261123.md` §② / §①' 印出来的数逐项比。

    为什么这一步必须放进报表：本节的全部结论都是「三臂之间的**差**」，而**差只有在
    点集与统计口径完全相同**时才与历史读数可比。如果这里的 E11b 那一列复现不出 E11b 文档的数，
    就说明本文件换了一个点集 ⇒ 三臂的内部对比仍然有效，但**不能**与 §10 / §10.1 的
    绝对读数相减。
    """
    gate = DOC_A if corp["name"] == "A" else DOC_B
    rows = corp["rows"]
    st = arm_stats(rows, "E11b", SNIPER_CLS)
    out.append("**口径复核（回归测试）**：本文件量到的 **E11b** 那一列 vs "
               "`docs/e11b_goal_both_readout_20261123.md` %s 里印出来的数。" % gate["where"])
    out.append("")
    out.append("| 项 | 文档值 | 本次实测 | 判定 |")
    out.append("|---|---|---|---|")
    checks = [("n（点数）", gate["n"], st["n"], 0.0)]
    for k, v in gate["E11b"].items():
        checks.append((k, v, st[k], GATE_TOL))
    if corp["name"] == "A":
        checks.append(("扫码决策点(opp)", gate["n_scanned"], corp["n_scanned"], 0.0))
        for c, v in gate["sib"].items():
            s = sib_stats(rows, "E11b", c)["raw_p50"]
            checks.append(("兄弟 %d 原始 logit p50" % c, v, s, GATE_TOL))
    all_ok = True
    detail = {}
    for name, want, got, tol in checks:
        if got is None or (isinstance(got, float) and got != got):
            ok, fmt = False, "—"
        else:
            ok = abs(float(got) - float(want)) <= max(tol, 1e-9)
            fmt = ("%+.4f" if isinstance(want, float) and abs(want) < 1e6 and name.endswith(
                ("p50", "p90", "mean")) else "%+.4f") % float(got)
            if name.startswith("n") or name.startswith("扫码"):
                fmt = "%d" % int(round(float(got)))
        all_ok = all_ok and ok
        detail[name] = {"want": want, "got": got, "ok": bool(ok)}
        out.append("| %s | %s | %s | %s |"
                   % (name, ("%d" % want) if isinstance(want, int) else ("%+.4f" % want),
                      fmt, "✅" if ok else "❌"))
    out.append("")
    out.append("⇒ %s" % ("✅ **全部复现**：本文件的点集/口径与文档**完全一致**，"
                         "下面的三臂差值与 §10/§10.1 的读数可以直接串起来读。"
                         if all_ok else
                         "❌ **有项没复现**：本文件的点集或口径与文档不同 ⇒ 三臂内部对比仍成立，"
                         "但**不要**把这里的绝对值与 §10 的绝对值相减。"))
    out.append("")
    return {"ok": bool(all_ok), "detail": detail}


def corpus_table(corp: dict, min_n: int, out: list, title: str) -> dict:
    """① 每套语料 × 每个臂：SNIPER(8) 的原始 / 中心化 logit、margin、24 类排名、argmax。"""
    rows = corp["rows"]
    out.append("### " + title)
    out.append("")
    if not rows:
        out.append("（**本语料没有任何可用的测量点** ⇒ 未测）")
        out.append("")
        return {}
    st = {nm: arm_stats(rows, nm, SNIPER_CLS) for nm, _p in ARMS}
    out.append("| 臂 | **n** | 原始 logit p50 | 原始 logit p90 | **中心化 logit p50** "
               "| 中心化 logit p90 | 中心化(全24类基准) p50 | margin p50 | **排名(24 类) p50** "
               "| 排名(avail) p50 | prob p50 | **argmax 次数** | 可用类数 p50 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, _p in ARMS:
        d = st[nm]
        flag = " ⚠️样本不足" if d["n"] < min_n else ""
        out.append("| **%s** | **%d**%s | %+.4f | %+.4f | **%+.4f** | %+.4f | %+.4f | %.4f "
                   "| **%.1f** | %.1f | %.5f | **%d/%d = %.1f%%** | %d |"
                   % (nm, d["n"], flag, d["logit_p50"], d["logit_p90"], d["cen_p50"],
                      d["cen_p90"], d["cen24_p50"], d["margin_p50"], d["rank_all_p50"],
                      d["rank_av_p50"], d["prob_p50"], d["n_argmax"], d["n"],
                      100.0 * d["n_argmax"] / d["n"], d["n_avail_p50"]))
    out.append("")
    out.append("· `n` = 测量点数（三臂**完全相同**的一批点）。")
    out.append("· **中心化 logit** = `L_8 − mean_{k∈avail} L_k`（**基准 = 全部合法类**，"
               "与用户口径一致；语料 A 里类 8 在 `avail` 内 ⇒ 均值含它自己；"
               "语料 B 里不在 ⇒ 不含）。**「有没有抬起来」只看这一列**，不要看原始列。")
    out.append("· `中心化(全24类基准)` = `L_8 − mean_{k=0..23} L_k`，**只作对照**"
               "（不可用的类被 mask 了、不该进基准 ⇒ 这一列**不是**判定口径）。")
    out.append("· `排名(24 类)` = 在全部 24 类里按原始 logits 排第几（**数字越小越靠前**；"
               "因为 logit 的绝对值随漂移变，这个排名也会跟着漂 ⇒ 它也不免疫整体漂移，"
               "真正免疫漂移的是下面的「与兄弟的差距」）。")
    if corp["name"] == "B":
        out.append("· ⚠️ 语料 B 里**类 8 不在 `avail`** ⇒ `argmax` 结构上恒为 0（`0/%d` 不是读数）；"
                   "「若把类 8 塞进 `avail` 会不会赢」的次数：%s。"
                   % (st["E15"]["n"],
                      "、".join("%s **%d/%d**" % (nm, st[nm]["n_would_win"], st[nm]["n"])
                               for nm, _p in ARMS)))
        out.append("· ⚠️ 语料 B 的 `margin` / `排名(avail)` **不能**与语料 A 比：B 的可用集只有 "
                   "p50 = %d 个类（金币达不到 200 ⇒ 只剩 HOLD/BUILD 这类选项），"
                   "A 的竞争者是 QUICK_PLUS/DOUBLE 那两个 +11 的兄弟。"
                   % st["E15"]["n_avail_p50"])
    out.append("")
    return st


def _class_rows(rows: Sequence[dict], arm: str, mode: str) -> list:
    """逐类算一遍中心化 logit / 24 类排名 / argmax。

    `mode="avail"` = **只取该类可用的点**（用户口径：行 = 该类"可用"的那些决策点，分母逐类不同）；
    `mode="all"` = **取全部点**（每类分母相同 ⇒ 可以横向排位，也能给「此刻不可用」的类一个
    「若它可用会给多少分」的数；语料 B 的 SNIPER 只能靠这一档才有位次）。
    """
    per: list = []
    for j in range(24):
        pts = list(rows) if mode == "all" else \
            [r for r in rows if int(j) in [int(c) for c in r["avail"]]]
        if not pts:
            per.append({"cls": int(j), "n": 0})
            continue
        st = [point_stats(r["lg"][arm], r["avail"], int(j)) for r in pts]
        cen = [centered(r["lg"][arm], r["avail"], int(j)) for r in pts]
        per.append({"cls": int(j), "n": len(pts),
                    "cen_p50": quant(cen, 0.50), "cen_p90": quant(cen, 0.90),
                    "cen24_p50": quant([centered24(r["lg"][arm], int(j)) for r in pts], 0.50),
                    "rank_all_p50": quant([s["rank_all"] for s in st], 0.50),
                    "n_argmax": int(sum(1 for s in st if s["is_argmax"]))})
    return per


def _sorted_pos(per: Sequence[dict], cls: int = SNIPER_CLS) -> tuple:
    """按中心化 p50 **降序**排 + 给出 `cls` 的顺位（1 = 最被偏好）。"""
    have = sorted([d for d in per if d["n"]], key=lambda d: (-d["cen_p50"], d["cls"]))
    pos = next((i for i, d in enumerate(have, 1) if d["cls"] == cls), None)
    return have, pos


def per_class_table(corp: dict, arm: str, min_n: int, out: list, title: str) -> dict:
    """② **逐类全表**：**所有 24 类**各算一遍中心化 logit，按 p50 **降序**排 ⇒
    「SNIPER 在所有合法类里排第几、与相邻类差多少」直接可读，不用再去猜「和兄弟比」。

    给**两档**：
      * **(a)** 行 = 该类**可用**的决策点（用户口径；分母逐类不同）——主表；
      * **(b)** 行 = 类，分母 = **全部 n 点**（统一分母）——这样「此刻不可用」的类也有位次，
        语料 B 的 SNIPER 只能靠这一档（它在 B 里 `n_可用 = 0`）。
    `n = 0` 的类照样列出（标「该语料 n=0」），否则读者会以为被漏掉了。
    """
    rows = corp["rows"]
    out.append("### " + title)
    out.append("")
    per_av = _class_rows(rows, arm, "avail")
    per_all = _class_rows(rows, arm, "all")
    have, pos_av = _sorted_pos(per_av)
    none = [d for d in per_av if not d["n"]]

    out.append("**(a) 「该类可用」的决策点**（用户口径：行 = 该类可用的点，分母逐类不同）")
    out.append("")
    out.append("| 顺位 | 类号 | 类名 | **n_可用** | **中心化 p50** | p90 "
               "| 中心化(全24类基准) p50 | 24 类排名 p50 | argmax 次数 | 占比 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for i, d in enumerate(have, 1):
        nm_txt = "**%d**" % d["cls"] if d["cls"] == SNIPER_CLS else "%d" % d["cls"]
        flag = " ⚠️" if d["n"] < min_n else ""
        out.append("| %d | %s | %s%s | %d%s | **%+.4f** | %+.4f | %+.4f | %.1f | %d | %.1f%% |"
                   % (i, nm_txt, cshort(d["cls"]),
                      " ← **SNIPER**" if d["cls"] == SNIPER_CLS else "", d["n"], flag,
                      d["cen_p50"], d["cen_p90"], d["cen24_p50"], d["rank_all_p50"],
                      d["n_argmax"], 100.0 * d["n_argmax"] / d["n"]))
    for d in none:
        out.append("| — | %d | %s | **0** | — | — | — | — | — | **该语料 n_可用=0** |"
                   % (d["cls"], cshort(d["cls"])))
    out.append("")
    out.append("· 顺位 = 按**中心化 logit p50 降序**（1 = 该类最被偏好）；"
               + ("**SNIPER(8) 在 %d 个「有可用点」的类里排第 %d 位**。"
                  % (len(have), pos_av) if pos_av else
                  "⚠️ **本语料里类 8 一次都不可用** ⇒ 它在 (a) 里没有顺位，看 (b)"
                  "（本语料只有 %d 个类有可用点）." % len(have)))
    out.append("· 分母 `n_可用` 逐类不同（一个决策点上可能同时有 1~4 个 L2 类 + "
               "HOLD/BUILD/LIGHTNING）⇒ 这是「**该类可选时**策略给它打多少分」，"
               "不是「所有点上的打分」。")
    out.append("")
    have_all, pos_all = _sorted_pos(per_all)
    out.append("**(b) 统一分母（**全部 %d 个点**，每类都算一遍）**：即使该类此刻不可用，"
               "也给出「若它可用，策略会给多少分」 —— 语料 B 的 SNIPER 只能看这一档。"
               % len(rows))
    out.append("")
    out.append("| 顺位 | 类号 | 类名 | **n_点** | **中心化 p50** | p90 | 可用点数 | 24 类排名 p50 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for i, d in enumerate(have_all, 1):
        n_avail_of = next((x["n"] for x in per_av if x["cls"] == d["cls"]), 0)
        nm_txt = "**%d**" % d["cls"] if d["cls"] == SNIPER_CLS else "%d" % d["cls"]
        out.append("| %d | %s | %s%s | %d | **%+.4f** | %+.4f | %d | %.1f |"
                   % (i, nm_txt, cshort(d["cls"]),
                      " ← **SNIPER**" if d["cls"] == SNIPER_CLS else "", d["n"],
                      d["cen_p50"], d["cen_p90"], n_avail_of, d["rank_all_p50"]))
    out.append("")
    out.append("· **SNIPER(8) 在 (b) 的 24 类里排第 %s 位**（这一档的分母对每个类都一样 "
               "⇒ 才是「相对**所有**合法类的位置」）。" % (pos_all if pos_all else "—"))
    out.append("")
    return {"avail": per_av, "all": per_all, "pos_avail": pos_av, "pos_all": pos_all,
            "n_classes_avail": len(have), "n_classes_all": len(have_all)}


def per_class_summary(corp: dict, out: list) -> dict:
    """三臂在**同一张逐类表**上的 SNIPER 顺位并排（②的收口行）。"""
    per_arm = {}
    for nm, _p in ARMS:
        per_arm[nm] = per_class_table(
            corp, nm, 0, out, "②%s 逐类全表（**%s**）：所有合法类的中心化 logit，按 p50 降序"
            % ("" if corp["name"] == "A" else "'", nm))
    out.append("**三臂的 SNIPER(8) 顺位并排**（同一张逐类表的收口行）：")
    out.append("")
    out.append("| 臂 | **SNIPER 中心化 p50** | **顺位 (a) 可用点** | **顺位 (b) 全点统一** "
               "| 24 类排名 p50 | argmax | n |")
    out.append("|---|---|---|---|---|---|---|")
    res = {}
    for nm, _p in ARMS:
        r = per_arm[nm]
        d8 = next((x for x in r["all"] if x["cls"] == SNIPER_CLS), {})
        res[nm] = {"cen_p50": d8.get("cen_p50"), "pos_avail": r["pos_avail"],
                   "pos_all": r["pos_all"], "n_classes_avail": r["n_classes_avail"],
                   "n_classes_all": r["n_classes_all"],
                   "rank_all_p50": d8.get("rank_all_p50"),
                   "n_argmax": d8.get("n_argmax"), "n": d8.get("n")}
        out.append("| %s | **%+.4f** | %s | **第 %s 位 / %d 类** | %.1f | %d/%d | %d |"
                   % (nm, res[nm]["cen_p50"],
                      ("第 %d 位" % r["pos_avail"]) if r["pos_avail"] else "—",
                      res[nm]["pos_all"] if res[nm]["pos_all"] else "—",
                      res[nm]["n_classes_all"], res[nm]["rank_all_p50"],
                      res[nm]["n_argmax"], res[nm]["n"], res[nm]["n"]))
    out.append("")
    return res


def summary_block(corpora: Sequence[dict], tables: dict) -> list:
    """**汇总**：三臂 × 两套语料的 SNIPER 中心化 logit / 顺位 / 排名 / argmax + E15−E11b 的差。

    用户点名「这是最想看的一行」⇒ 放在文件最前面，且**只用中心化（avail 基准）**这一列下判断。
    """
    out: list = []
    out.append("### ⓿ 汇总（三臂并排；判定口径 = **中心化 logit，基准 = 该点的全部合法类**）")
    out.append("")
    out.append("| 语料 | 臂 | n | **SNIPER 中心化 logit p50** | 中心化(全24类基准) p50 "
               "| **SNIPER 顺位 (b) 全点统一** | 顺位 (a) 可用点 | 排名(24 类) p50 "
               "| 排名(avail) p50 | argmax |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for corp in corpora:
        t = tables[corp["name"]]
        for nm, _p in ARMS:
            d = t["st"][nm]
            p = t["per_class"].get(nm) or {}
            out.append("| **%s** | **%s** | %d | **%+.4f** | %+.4f | **第 %s 位 / 24 类** "
                       "| %s | %.1f | %.1f | %d/%d |"
                       % (corp["name"], nm, d["n"], d["cen_p50"], d["cen24_p50"],
                          p.get("pos_all") if p.get("pos_all") else "—",
                          ("第 %d 位" % p["pos_avail"]) if p.get("pos_avail") else "—",
                          d["rank_all_p50"], d["rank_av_p50"], d["n_argmax"], d["n"]))
    out.append("")
    out.append("· 顺位 (b) 的分母对每类相同（全部点）⇒ 是「相对**所有**合法类的位置」，"
               "语料 B 里类 8 一次都不可用，只能看这一档；顺位 (a) 是用户口径"
               "（行 = 该类可用的点），语料 A 里两档都成立。")
    out.append("")
    out.append("**E15 − E11b（逐点配对，p50）**：")
    out.append("")
    out.append("```")
    for corp in corpora:
        d = (tables[corp["name"]]["delta"] or {}).get("E11b->E15") or {}
        if not d.get("n"):
            out.append("语料 %s：未测" % corp["name"])
            continue
        out.append("语料 %s（n=%d）：Δ中心化 = **%+.4f**（均值 %+.4f、%.0f%% 的点为正）；"
                   "Δ排名(24 类) = **%+.1f 名**；Δ排名(avail) = %+.1f。"
                   % (corp["name"], d["n"], d["d_cen_p50"], d["d_cen_mean"],
                      100.0 * d["frac_cen_pos"], d["d_rank24_p50"], d["d_rankav_p50"]))
        out.append("        拆开看：SNIPER 自己的原始 logit 挪了 **%+.4f**，同点竞争者平均只挪了 "
                   "**%+.4f** ⇒ 抬升/下压 **%s SNIPER 自己**，不是别的类被平移出来的。"
                   % (d["d_raw_p50"], d["d_rest_p50"],
                      "来自" if abs(d["d_cen_p50"]) >= abs(d["d_rest_p50"]) else "部分来自"))
        out.append("        与兄弟 6/7 的差距（**兄弟 − SNIPER**）：%+.4f / %+.4f ⇒ %s。"
                   % (d["d_gap"][6]["p50"], d["d_gap"][7]["p50"],
                      "差距**缩小**（SNIPER 追上来了）"
                      if (d["d_gap"][6]["p50"] + d["d_gap"][7]["p50"]) < 0
                      else "差距**拉大**（兄弟相对更靠前）"))
    out.append("")
    verdicts = [(c["name"], (tables[c["name"]]["verdict"] or {}).get("verdict"))
                for c in corpora]
    txt = {"up": "抬起来了", "down": "压下去了", "flat": "没实质变化"}
    out.append("一句话：" + "；".join("语料 %s → **E15 %s**" % (nm, txt.get(v, "未测"))
                                    for nm, v in verdicts) + "。")
    out.append("")
    out.append("⚠️ **归因边界（必须一起读）**：`E15 − E11b` 同时改了 **3 个训练开关**"
               "（`pool 5,9,8,CTRL→5,9,8`、`p 固定 0.6 → c0 计数退火`、"
               "`η 固定 → 时间退火 1.0→0.2`；**γ=0.98 与 E11b 相同**，见 `docs/experiment_log.md`）"
               "⇒ 本表回答的是「**E15 这个整体配方**有没有抬高 SNIPER」，**不能**把差值单独归因给"
               "某一个开关。（细节见 §⑧ 局限 1）")
    out.append("```")
    out.append("")
    out.append("· **为什么只认中心化值**：E8b→E11b 的原始 logit 全类漂移 `|Δ| p50 = 1.87`"
               "（`docs/e11b_goal_both_readout_20261123.md` §④' 已记录；§10 里 E8b→E11 更大，4.36），"
               "E15↔E11b 同样有同量级漂移（见 §④ 的漂移诊断）⇒ "
               "原始 logit 的跨臂差里漂移占了大头，**只有中心化值反映「相对同点竞争者」的偏好**。")
    out.append("· **基准**：均值取 `available_classes(该决策点)` 全集（用户指定口径），"
               "**不是**全部 24 类；全 24 类基准那一列只作对照。")
    out.append("")
    return out


def sibling_table(corp: dict, min_n: int, out: list, title: str) -> dict:
    """③ 同父类兄弟（6 QUICK_PLUS / 7 DOUBLE）的中心化 logit 与**与 SNIPER 的差距**。

    差距 `L_c − L_8` **本身与整体平移无关** ⇒ 这是「想不想升 SNIPER」**最干净**的指标，
    比中心化 logit 还干净（中心化里仍然含 `mean_{k∈avail}` 这个会漂的项）。
    """
    rows = corp["rows"]
    out.append("### " + title)
    out.append("")
    if not rows:
        out.append("（未测）")
        out.append("")
        return {}
    per: dict = {}
    for nm, _p in ARMS:
        per[nm] = {"8": sib_stats(rows, nm, SNIPER_CLS)}
        for c in SIBLINGS:
            per[nm][str(c)] = sib_stats(rows, nm, c)
    out.append("| 臂 | n | **8 SNIPER** 中心化 p50 | 6 QUICK_PLUS 中心化 p50 "
               "| 7 DOUBLE 中心化 p50 | **差距 6−8 p50** | **差距 7−8 p50** | 兄弟均值−8 p50 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for nm, _p in ARMS:
        d = per[nm]
        n = d["8"]["n"]
        flag = " ⚠️样本不足" if n < min_n else ""
        avg_gap = (d["6"]["gap_p50"] + d["7"]["gap_p50"]) / 2.0
        out.append("| **%s** | %d%s | **%+.4f** | %+.4f | %+.4f | **%+.4f** | **%+.4f** | %+.4f |"
                   % (nm, n, flag, d["8"]["cen_p50"], d["6"]["cen_p50"], d["7"]["cen_p50"],
                      d["6"]["gap_p50"], d["7"]["gap_p50"], avg_gap))
    out.append("")
    out.append("· 差距 = `L_兄弟 − L_8` 的逐点差再取 p50 ⇒ **>0 = 兄弟比 SNIPER 高**；"
               "这个量与「所有类一起平移」**完全无关** ⇒ **可以直接跨臂比**，"
               "是「SNIPER 相对兄弟的位置有没有改善」的唯一免疫漂移的读数。")
    if corp["name"] == "B":
        out.append("· ⚠️ 语料 B 里 6/7/8 **三者都不在 `avail`**（金币 < 200）⇒ 这里量的是**纯先验**"
                   "（完全没有可选项时的打分），兄弟差距仍然可比，但它不等于「有钱时」的差距。")
    out.append("")
    return per


def delta_table(corp: dict, min_n: int, out: list, title: str) -> dict:
    """② 三臂两两差（**逐点配对**）：E11b−E8b、**E15−E11b**、E15−E8b。"""
    import numpy as np

    rows = corp["rows"]
    out.append("### " + title)
    out.append("")
    if not rows:
        out.append("（未测）")
        out.append("")
        return {}
    pairs = (("E8b", "E11b"), ("E11b", "E15"), ("E8b", "E15"))
    res: dict = {}
    out.append("| 对比 | n | Δ原始 p50 | **Δ中心化 p50** | Δ中心化 p90 | Δ中心化 均值 "
               "| **Δ中心化>0 的比例** | Δ排名(24) p50 | Δ排名(avail) p50 "
               "| **Δ(6−8) p50** | **Δ(7−8) p50** |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for a, b in pairs:
        d = pair_delta(rows, a, b, SNIPER_CLS)
        res["%s->%s" % (a, b)] = d
        flag = " ⚠️样本不足" if d["n"] < min_n else ""
        out.append("| **%s → %s** | %d%s | %+.4f | **%+.4f** | %+.4f | %+.4f | **%.0f%%** "
                   "| %+.1f | %+.1f | **%+.4f** | **%+.4f** |"
                   % (a, b, d["n"], flag, d["d_raw_p50"], d["d_cen_p50"], d["d_cen_p90"],
                      d["d_cen_mean"], 100.0 * d["frac_cen_pos"], d["d_rank24_p50"],
                      d["d_rankav_p50"], d["d_gap"][6]["p50"], d["d_gap"][7]["p50"]))
    out.append("")
    out.append("· `Δ排名(24) p50 < 0` = **排名前进**（数字变小）；`> 0` = 后退。")
    out.append("· 差距 = `L_兄弟 − L_8`（>0 = 兄弟更高）⇒ `Δ(6−8) p50 < 0` = **差距缩小**"
               "（SNIPER 追上来了）；`> 0` = 差距拉大。")
    out.append("· 每个 Δ 都是**逐点配对**再取 p50 ⇒ 不是在比两个 p50 相减，不受两边分布不同影响。")
    out.append("")
    # 漂移诊断
    out.append("**漂移诊断（为什么必须看中心化列）**：")
    out.append("")
    out.append("| 对比 | 全 24 类 **|Δ| p50**（点×类，中位数） | 均值最大 |Δ| 的类 | 该类的 Δ 均值 |")
    out.append("|---|---|---|---|")
    for a, b in pairs:
        d = res["%s->%s" % (a, b)]
        out.append("| %s → %s | **%.4f** | %d `%s` | %+.4f |"
                   % (a, b, d["drift_abs_p50"], d["drift_top_cls"],
                      cshort(d["drift_top_cls"]), d["drift_top_val"]))
    out.append("")
    out.append("· 这一行就是「原始 logit 的差不能直接读」的证据：两个独立训练的 CNN 在同一局面上"
               "**整体漂移**是几个 logit 量级（§10 记的 E11b↔E8b 是 **4.36**），而"
               "「SNIPER 有没有被抬起来」的真信号只有 **0.x ~ 1.x** 量级 ⇒ 只看原始列会被漂移淹没。")
    out.append("")
    return res


# ─── ⑥ 金币（判据②）──────────────────────────────────────────────────────
def coin_block(corp: dict, out: list) -> dict:
    """⑥ **金币普查**：`coins ≥ 200` 是 L2 升级的硬门槛 ⇒ 分「全部点」与「**至少 1 座塔**」两档。

    ⚠️ 语料 A 的点是「对手座位 **且** 类 8 可用（⇒ 金币本来就 ≥ 200 左右）」、语料 B 的点是
    「**有 QUICK 塔但买不起**类 8」⇒ 这两块金币都是**条件于本语料点集**的分布，
    **不能**当成全局金币分布读；跨语料也不能相减。每个统计都带 `n`。
    """
    rows = corp["rows"]
    out.append("### ⑥%s 金币（条件于本语料点集，**不是**全局分布）"
               % ("" if corp["name"] == "A" else "'"))
    out.append("")
    if not rows:
        out.append("（**本语料没有任何可用的测量点** ⇒ 未测）")
        out.append("")
        return {}
    out.append("| 臂 | n（全部点） | coins p50 | p90 | max "
               "| n（≥1 座塔） | 有塔时 p50 | p90 | max | 有塔且 coins≥200 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    det: dict = {}
    for nm, _p in ARMS:
        cn = [float(r["coins"]) for r in rows]
        cw = [float(r["coins"]) for r in rows if len(r.get("towers") or ()) > 0]
        n200 = sum(1 for v in cw if v >= 200.0)
        out.append("| **%s** | %d | %.1f | %.1f | %.0f | %d | %s | %s | %s | %d (%.1f%%) |"
                   % (nm, len(cn), quant(cn, 0.50), quant(cn, 0.90),
                      max(cn) if cn else float("nan"), len(cw),
                      ("%.1f" % quant(cw, 0.50)) if cw else "—",
                      ("%.1f" % quant(cw, 0.90)) if cw else "—",
                      ("%.0f" % max(cw)) if cw else "—",
                      n200, (100.0 * n200 / len(cw)) if cw else float("nan")))
        det[nm] = {"n": len(cn), "p50": quant(cn, 0.50), "p90": quant(cn, 0.90),
                   "max": (max(cn) if cn else None), "n_tower": len(cw),
                   "tower_p50": (quant(cw, 0.50) if cw else None),
                   "tower_p90": (quant(cw, 0.90) if cw else None),
                   "tower_max": (max(cw) if cw else None),
                   "n_tower_coins_ge200": n200}
    out.append("")
    out.append("· **为什么分两档**：「有钱」与「有钱**且**有塔」是两件事；"
               "有塔时金币峰值越接近 200（L2 门票），说明「攒钱花不出去 / 有钱时没塔」"
               "这个失效模式越轻。**这一列只在本语料内部跨臂可比**。")
    out.append("")
    return det


def verdict_block(corp: dict, st: dict, sinc: dict, dlt: dict, out: list,
                  num: str = "⑤") -> dict:
    """⑤ 一句话：**E15 有没有把 SNIPER 的偏好抬起来**（抬了多少 logit、排名前进几名）。

    判据**先写死再看数**：抬起来 = Δ中心化 p50 ≥ +0.50 **且** Δ>0 的点 ≥ 60%；
    压下去 = 对称的负向；其余算「没实质变化」。
    """
    d = dlt.get("E11b->E15") or {}
    if not d or not d.get("n"):
        out.append("（未测）")
        out.append("")
        return {}
    lift = d["d_cen_p50"]
    lift_mean = d["d_cen_mean"]
    drk = d["d_rank24_p50"]
    dgap6 = d["d_gap"][6]["p50"]
    dgap7 = d["d_gap"][7]["p50"]
    frac = d["frac_cen_pos"]
    n = d["n"]
    TH, FRAC = 0.50, 0.60
    up = (lift >= TH and frac >= FRAC)
    down = (lift <= -TH and (1.0 - frac) >= FRAC)
    g11_6 = ((sinc.get("E11b") or {}).get("6") or {}).get("gap_p50", float("nan"))
    g11_7 = ((sinc.get("E11b") or {}).get("7") or {}).get("gap_p50", float("nan"))
    gb_6 = ((sinc.get("E15") or {}).get("6") or {}).get("gap_p50", float("nan"))
    gb_7 = ((sinc.get("E15") or {}).get("7") or {}).get("gap_p50", float("nan"))
    out.append("### %s 一句话判定" % num)
    out.append("")
    out.append("```")
    out.append("语料 %s（n=%d）：E15 相对 E11b 把 SNIPER(8) 的**中心化 logit** 挪了 "
               "**%+.4f**（逐点 p50；均值 %+.4f），**%.0f%%** 的点上是正方向；"
               "24 类排名 %s **%.1f** 名（p50）。"
               % (corp["name"], n, lift, lift_mean, 100.0 * frac,
                  "前进" if drk < 0 else ("后退" if drk > 0 else "不动"), abs(drk)))
    out.append("        抬升来源拆开：SNIPER 自己的原始 logit %+.4f、同点竞争者平均 %+.4f "
               "⇒ %s SNIPER 自己涨（不是把别的类压下去换来的）。"
               % (d["d_raw_p50"], d["d_rest_p50"],
                  "是" if abs(lift) >= abs(d["d_rest_p50"]) else "部分不是"))
    out.append("        与兄弟的差距（**兄弟 − SNIPER**，>0 = 兄弟更高）：6 QUICK_PLUS "
               "**%+.4f → %+.4f**、7 DOUBLE **%+.4f → %+.4f** ⇒ %s。"
               % (g11_6, gb_6, g11_7, gb_7,
                  "SNIPER 从落后变成**反超**" if (gb_6 < 0 and gb_7 < 0 and g11_6 > 0 and g11_7 > 0)
                  else ("差距缩小" if (dgap6 + dgap7) < 0
                        else ("差距拉大" if (dgap6 + dgap7) > 0 else "没动"))))
    out.append("%s" % ("**判定：E15 把 SNIPER 抬起来了**（中心化 ≥ %+.2f 且多数点为正）。" % TH
                       if up else
                       ("**判定：E15 反而把 SNIPER 压下去了**（中心化 ≤ %+.2f 且多数点为负）。" % -TH
                        if down else
                        "**判定：E15 没有实质抬高 SNIPER**（中心化变化 %+.4f，落在 ±%.2f 的"
                        "「基本没动」区间内 ⇒ 两边施加偏置这一步，没有把「想不想升 SNIPER」改掉）。"
                        % (lift, TH))))
    out.append("判据（先写死）：抬起来 = Δ中心化 p50 ≥ +0.50 **且** Δ>0 的点 ≥ 60%；"
               "压下去 = 对称的负向；其余一律算「没实质变化」。")
    out.append("```")
    out.append("")
    return {"lift_p50": lift, "lift_mean": lift_mean, "d_rank24_p50": drk,
            "d_gap6_p50": dgap6, "d_gap7_p50": dgap7, "frac_pos": frac,
            "verdict": "up" if up else ("down" if down else "flat")}


def arm_headline(corp: dict, st: dict, out: list) -> None:
    """两套语料并排的一张总表（**不合并**）：SNIPER 的中心化 logit / 排名 / argmax。"""
    out.append("| 语料 | 臂 | n | 中心化 logit p50 | 排名(24) p50 | 排名(avail) p50 | argmax |")
    out.append("|---|---|---|---|---|---|---|")
    for nm, _p in ARMS:
        d = st[nm]
        out.append("| **%s** | %s | %d | **%+.4f** | %.1f | %.1f | %d/%d |"
                   % (corp["name"], nm, d["n"], d["cen_p50"], d["rank_all_p50"],
                      d["rank_av_p50"], d["n_argmax"], d["n"]))
    out.append("")


# ─── main ──────────────────────────────────────────────────────────────────
def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="三臂（E8b / E11b / **E15**）在 §10 与 §10.1 两套语料上的 SNIPER(8) 读数")
    ap.add_argument("--corpus", choices=("a", "b", "both"), default="both")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="语料 A：ladder_logs 的 tag")
    ap.add_argument("--trace-dir", default=DEFAULT_TRACE, help="语料 B：自对弈 op 流水目录")
    ap.add_argument("--stride", type=int, default=1, help="每 N 回合扫一次（1 = 每回合）")
    ap.add_argument("--min-n", type=int, default=20, help="n 低于此值 ⇒ 标「样本不足」")
    ap.add_argument("--md", default="", help="把报告另存为 markdown")
    ap.add_argument("--json", default="", help="把统计另存为 JSON")
    ap.add_argument("--append-doc", default="", help="把报告作为新节**追加**到指定 md（不覆盖）")
    ap.add_argument("--doc-anchor", default="## SNIPER logit 三臂对比",
                    help="追加时判重用的节标题（已存在 ⇒ 拒绝重复追加）")
    args = ap.parse_args(argv)
    t0 = time.monotonic()

    l2 = l2_classes()
    parents = l2_parents()
    ttmap = l2_target_types()
    print("[L2] %d 个类（目标塔型 ≥ 10）：%s"
          % (len(l2), "、".join("%d:%s(tower=%d,父=%s)"
                                % (c, cshort(c), ttmap[c], parents.get(c, "—")) for c in l2)),
          flush=True)

    models = {nm: build_model(ck, nm) for nm, ck in ARMS}
    for nm, m in models.items():
        print("[%s] %s arch=%s head_mlp=%s critic=%s n_params=%s macro=%s"
              % (nm, m["path"], m["meta"]["arch"], m["meta"]["head_mlp"],
                 m["meta"]["critic"], m["meta"]["n_params"],
                 "恒等 0..23" if list(m["macro"]) == list(range(len(m["macro"])))
                 else str(list(m["macro"]))), flush=True)
    # ── 三臂必须共用同一套 feat / stats_dim / macro，否则「同一批点」这句话不成立 ──
    ref = models["E8b"]
    for nm, m in models.items():
        if int(m["stats_dim"]) != int(ref["stats_dim"]):
            raise RuntimeError("%s 的 stats_dim=%d 与 E8b 的 %d 不同"
                               % (nm, m["stats_dim"], ref["stats_dim"]))
        if list(m["macro"]) != list(ref["macro"]):
            raise RuntimeError("%s 的 macro 与 E8b 不同 ⇒ 可用集不同，不能同点集比" % nm)

    corpora: list = []
    if args.corpus in ("a", "both"):
        print("\n=== 语料 A：M48 对手座位（L2-可用点，§10 口径） ===", flush=True)
        ca = build_corpus_a(models, args.tag, int(args.stride))
        print("[A] 通过 %d/%d 局、扫码(opp)=%d、**SNIPER 可用点 %d**"
              % (ca["n_games"], ca["n_games_all"], ca["n_scanned"], len(ca["rows"])), flush=True)
        corpora.append(ca)
    if args.corpus in ("b", "both"):
        print("\n=== 语料 B：E11b 自对弈「有 QUICK 塔但买不起」（§10.1 §⑤ 口径） ===",
              flush=True)
        cb = build_corpus_b(models, args.trace_dir, int(args.stride))
        print("[B] 通过 %d/%d 局、**补充点 %d**（三臂逐点校验通过）"
              % (cb["n_games"], cb["n_games_all"], len(cb["rows"])), flush=True)
        corpora.append(cb)

    if not corpora or not any(c["rows"] for c in corpora):
        print("!! 两套语料都没有测量点", file=sys.stderr)
        return 2

    # ── 报表：先渲正文（渲染过程中算出全部数），再把「一眼可读的汇总」插到最前面 ────
    out: list = []
    tables: dict = {}
    for corp in corpora:
        st = corpus_table(corp, int(args.min_n), out,
                          ("①" if corp["name"] == "A" else "①'") +
                          " 语料 %s 的三臂并排：SNIPER(8) 的原始 / 中心化 logit、排名、argmax"
                          % corp["name"])
        pcs = per_class_summary(corp, out)
        sinc = sibling_table(corp, int(args.min_n), out,
                             "③%s 同父类兄弟（6 QUICK_PLUS / 7 DOUBLE）：中心化 logit 与"
                             "**与 SNIPER 的差距**" % ("" if corp["name"] == "A" else "'"))
        coin = coin_block(corp, out)
        dlt = delta_table(corp, int(args.min_n), out,
                          "④%s 三臂逐点配对差（**重点是 E15 − E11b**）"
                          % ("" if corp["name"] == "A" else "'"))
        vd = verdict_block(corp, st, sinc, dlt, out,
                           num=("⑤" if corp["name"] == "A" else "⑤'"))
        tables[corp["name"]] = {"st": st, "sib": sinc, "delta": dlt, "verdict": vd,
                                "per_class": pcs, "coin": coin,
                                "n": len(corp["rows"]), "n_games": corp["n_games"],
                                "n_scanned": corp["n_scanned"], "bad": corp["bad"]}
    body = out

    # ── 口径复核 + 复现命令（尾部）──────────────────────────────────────────
    tail: list = []
    tail.append("### ⑧ 口径复核 + 局限")
    tail.append("")
    gates = {}
    for corp in corpora:
        gates[corp["name"]] = gate_block(corp, tail)

    # ── 局限与边界（必须和结论一起读；全部是**已知事实**，不是估计）──────────
    tail.append("**局限与边界（必须和结论一起读）**：")
    tail.append("")
    tail.append("1. 🔴 **`E15 − E11b` 不是单变量对比**：两臂的训练命令同时改了 **3 个开关**"
                "（`docs/experiment_log.md` 的 `e11b_goal_both` / `e15_g098_goal_anneal` 两条）：")
    tail.append("   * E11b：`--goal-bias-p 0.6 --goal-bias-seat -1 --goal-bias-pool 5,9,8,CTRL "
                "--gamma 0.98`（**固定剂量**、η 恒 = 表值）")
    tail.append("   * E15：`--gamma 0.98 --goal-bias-c0 0.06 --goal-bias-c-grow 8 "
                "--goal-bias-eta-end 0.2 --goal-bias-avail-weight 0 --explore-eps 50 "
                "--goal-bias-pool 5,9,8`（**双退火**：p_eff 0.5→~0.02、η_eff 1.0→0.2）")
    tail.append("   ⇒ 本次读数回答「**E15 这个整体配方**（相对 E11b 的固定剂量）有没有把 SNIPER "
                "的偏好抬起来」，但**不能**把差值归因到「γ=0.98」或「退火」单个开关上。"
                "⚠️ 反过来说：**E15 后期（p_eff<0.05）的读数本来就不靠偏置**，"
                "所以「后期还高」这件事不需要拆变量就能读。")
    tail.append("2. **语料 A 的点全在对手座位**（我方座位「QUICK 塔 + 200 币」= 0 个，§10.2）"
                "⇒ 它问的是「策略处在那个人位置上会给 SNIPER 打多少分」，"
                "**不是**「E15 自己连续 512 回合里的打分」。")
    tail.append("3. **语料 B 的 n 被放大了 2 倍**：48 个流水里只有 24 局逐位不同"
                "（`--rng-mode actor`，A=B 时同 seed 两局是同一条轨迹）⇒ **有效独立样本 ≈ 108**。")
    tail.append("4. **这里量的是「偏好」不是「行为」**：全部读数都来自 `logits`。"
                "偏好抬高**不等于**部署会升 SNIPER —— 两级硬门槛（场上有 QUICK 塔 **且** 金币 ≥ 200）"
                "不在这份偏置的作用范围内（§10.2 / §10.1 ①：自对弈里这个交集 = 0）。"
                "行为侧（训练时的 `upg_sniper` / `upg_l2`，按 none 组切）见 "
                "`docs/e14_e15_gamma_contrast_20261123.md` 的读数节。")
    tail.append("5. **三臂同为 `iter0040`、同 init（`checkpoints/posnet_A_k5_m32.pt`）、"
                "同 `arch=small/head_mlp=64/critic=vsep/n_params=93953`、macro 恒等 0..23** "
                "⇒ 「同一批点」这句话成立（脚本里对 `stats_dim`/`macro` 做了硬校验）。")
    tail.append("")
    tail.append("### ⑨ 复现命令")
    tail.append("")
    tail.append("```bash")
    tail.append("P=D:/anaconda3/envs/pytorch-gpu/python.exe")
    tail.append("# 两套语料 + 三臂（单进程单线程，不训练、不跑对局）")
    tail.append("$P -u code/test_match/_measure_l2_logits_e15.py --corpus both \\")
    tail.append("    --md _tmp/l2_e15.md --json _tmp/l2_e15.json")
    tail.append("# 追加到本文件（不覆盖）")
    tail.append("$P -u code/test_match/_measure_l2_logits_e15.py \\")
    tail.append("    --append-doc docs/e14_e15_gamma_contrast_20261123.md")
    tail.append("```")
    tail.append("")
    tail.append("· 本次耗时 **%.1f s**（语料 A %d 局 / 语料 B %d 局；三臂 × 2 套点集）。"
                % (time.monotonic() - t0,
                   tables.get("A", {}).get("n_games", 0),
                   tables.get("B", {}).get("n_games", 0)))
    bad_all = [b for c in corpora for b in c["bad"]]
    if bad_all:
        tail.append("· ⚠️ 丢弃 %d 局：" % len(bad_all))
        for b in bad_all:
            tail.append("  * `%s`：%s" % (b.get("token"), b.get("reason")))
    tail.append("")

    # ── 头：标题 + 汇总（用户最想看的那几行）────────────────────────────────
    head: list = []
    head.append("## SNIPER logit 三臂对比：E8b / E11b / **E15**"
                "（纯离线前向，`code/test_match/_measure_l2_logits_e15.py`）")
    head.append("")
    head.append("> 本节全部数字由 `code/test_match/_measure_l2_logits_e15.py` **单进程、单线程**"
                "跑出来（不训练、不跑对局、只回放已有日志/流水 + 前向），且与 "
                "`docs/e11_goal_bias_20261123.md` §10 / §10.1 **共用同一份实现**"
                "（`_measure_l2_logits.replay_game/point_stats`、"
                "`_measure_l2_logits_selfplay.replay_one`）⇒ 点集与口径天然一致。")
    head.append("")
    head.append("**要回答的唯一问题**：E15（γ=0.98 + 目标条件探索 p_eff 0.5→~0.02 + "
                "η 1.0→0.2 双退火）训完之后，**SNIPER（类 8 `UP_SNIPER`）的 logit 相比 "
                "E11b（固定剂量 p=0.6）和 E8b（λ=0 基线）有没有上升？**")
    head.append("")
    head.extend(summary_block(corpora, tables))
    out = head + body + tail

    text = "\n".join(out)
    print()
    print(text)

    if args.md:
        mp = Path(args.md)
        mp = mp if mp.is_absolute() else (REPO / mp)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(text + "\n", encoding="utf-8")
        print("\n[md] -> %s" % mp)

    if args.json:
        jp = Path(args.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        jp.parent.mkdir(parents=True, exist_ok=True)
        blob = {"arms": {nm: models[nm]["path"] for nm, _p in ARMS},
                "l2_classes": list(l2),
                "l2_parents": {str(k): v for k, v in parents.items()},
                "sniper_cls": SNIPER_CLS, "sniper_tower": SNIPER_TOWER,
                "siblings": list(SIBLINGS),
                "corpora": {c["name"]: {"n_points": len(c["rows"]),
                                        "n_games": c["n_games"],
                                        "n_scanned": c["n_scanned"],
                                        "bad": c["bad"]} for c in corpora},
                "tables": {k: {"st": {nm: {kk: vv for kk, vv in d.items() if kk != "cen"}
                                      for nm, d in v["st"].items()},
                               "sib": {nm: {c: {kk: vv for kk, vv in s.items()
                                                if kk not in ("cen", "gap")}
                                            for c, s in d.items()}
                                       for nm, d in v["sib"].items()},
                               "delta": {p: {kk: vv for kk, vv in d.items()}
                                         for p, d in v["delta"].items()},
                               "per_class": v["per_class"], "verdict": v["verdict"], "n": v["n"]}
                           for k, v in tables.items()},
                "gate": gates}
        jp.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[json] -> %s" % jp)

    if args.append_doc:
        dp = Path(args.append_doc)
        dp = dp if dp.is_absolute() else (REPO / dp)
        old = dp.read_text(encoding="utf-8")
        if args.doc_anchor.strip() and args.doc_anchor.strip() in old:
            print("!! %s 里已经有 `%s` ⇒ 拒绝重复追加（换 --doc-anchor 或手动处理）"
                  % (dp.name, args.doc_anchor), file=sys.stderr)
            return 3
        with dp.open("a", encoding="utf-8") as fh:
            fh.write("\n---\n\n" + text + "\n")
        print("[doc] appended -> %s" % dp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
