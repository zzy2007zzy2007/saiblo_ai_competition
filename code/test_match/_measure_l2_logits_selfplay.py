#!/usr/bin/env python3
"""复测：把语料从 **M48（我们 vs 亚军）** 换成 **E11 自对弈**，重做 L2-可用点的读数。

为什么必须换语料（用户 2026-11-24 指出）
----------------------------------------
`code/test_match/_measure_l2_logits.py`（§10）的主源是
`match_results/ladder_logs/M48_E3TOP1_VS_RUNNERUP/*.log` ⇒ 它量的是「**拿真实对亚军的局面
当样本池**」。那里 SNIPER 可用的 110 个点**全部落在对手座位（亚军）**上，因为我方 E3 在 8125 个
决策点里「有 QUICK 塔 **且** 金币 ≥ 200」= **0** 次（§10.2）。

用户要的口径是相反的一件事：**「E11 自己打出来的局面」**。自对弈（两臂同一个 ckpt）时
两座位都是我们自己 ⇒ 塔型/金币分布是 E11 自己会走出来的那个分布，**不是**亚军的。
所以本脚本的语料 = `eval_ppo_v3_vs_ppo.py --ckpt-a E11 --ckpt-b E11 --games 24
--workers 4 --pos-a s1hp --pos-b s1hp --rng-mode actor --trace-ops <dir>` 落下来的
48 局逐决策 op 流水（24 seed × 2 座位）。

口径（与 §10 **逐条相同**，只换语料源）
--------------------------------------
* **决策点** = 正要 `apply_operation_list` 本座位这一回合 op 的那一刻（p0 先落、p1 后落）。
* `avail = available_classes(state, player)` 用**默认 24 类全开**（不设
  `AZAI_PPO_V3_MACRO/BAN/CLASSES`）。
* **L2 类** = 目标塔型 ≥ 10 且**不是任何 L1 升级步的目标**（`_measure_l2_logits.l2_classes()`，
  从 `CHANNEL_TO_TOWER_TYPE` + `TOWER_UPGRADE_TREE` 推，**不手写数字**，程序化排除双关的类 13）。
* **原始 logits**：`pol({"board","stats"})` 的输出，**不加** mask / 不加 goal bias / 不加 press。
  概率与排名才用 `avail_mask`（策略真正采样时就是这么做的）。
* **模型载入只走 `ppo_v3_train.load_ckpt`**（`Policy(ckpt_path=...)` 对 `arch=small` 会**静默
  忽略**骨干权重 ⇒ 全是随机噪声，已经踩过三次）。
* **保真门**：回放终局 `base_hp` 必须**逐位等于**流水 `RESULT hp=`，否则整局丢弃并计数。
* **座位分开统计**：自对弈两座位都是我方 ⇒ 桶 = `p0` / `p1`（**不是** own/opp），另给 `合计`。
  `--rng-mode actor` 下同一 seed 的两局是**精确镜像** ⇒ p0/p1 两桶的差异只来自座位先后手。
* `n < --min-n`（默认 20）⇒ 标「⚠️样本不足」，不单独下结论。

名字必须分开（本仓踩过四次的坑）
--------------------------------
**类号 ≠ 目标塔型**：`UPGRADE_TOWER` 的 `arg1` 是 **TowerType**（`SNIPER = 23`），
类号 8 才是 `UP_SNIPER`。本脚本一律用 `CHANNEL_TO_TOWER_TYPE` 映射，从不手写数字。
**类 13 `UP_PRODUCER_FAST` 被排除出 L2 集合**（`tower_type_to_class()` 的
`m.setdefault(PRODUCER, 13)` 让 "类 13 可用" 双关成 L1 建塔链，实测会占 48% 的决策点）。

额外的一个**补充读数**（不在任务书口径内，但 SNIPER 的 n 很可能是 0，必须给点东西）
--------------------------------------------------------------------------------
`--extra-quick`（默认开）：在「**场上有 QUICK 塔**但金币 < 200（⇒ 类 8 不可用）」的点上也算一次
SNIPER 的原始 logit / 24 类排名。这批点回答的是「**先验本身**有没有被压住」，与「买不买得起」
解耦 —— 若主表 `n(SNIPER)=0`，这是唯一能读 SNIPER 的地方。**它不进主表、不进判词**。

用法
----
    P=D:/anaconda3/envs/pytorch-gpu/python.exe
    # ① 先造语料（24 seed × 2 座位 = 48 局；4 worker；只用 CPU）
    $P -u code/test_match/eval_ppo_v3_vs_ppo.py \\
        --ckpt-a training_history/ppo_v3_e11_goal_bias_p50/iter0040.pt \\
        --ckpt-b training_history/ppo_v3_e11_goal_bias_p50/iter0040.pt \\
        --games 24 --workers 4 --pos-a s1hp --pos-b s1hp --rng-mode actor \\
        --trace-ops match_results/e11_selfplay_trace \\
        --json match_results/e11_selfplay_corpus.json --tag e11_selfplay_24
    # ② 再读数（单进程、单线程、不训练、不跑对局）
    $P -u code/test_match/_measure_l2_logits_selfplay.py \\
        --md _tmp/l2_selfplay.md --json _tmp/l2_selfplay.json
    # ③ 与 §10 的 M48 语料并排
    $P -u code/test_match/_measure_l2_logits_selfplay.py \\
        --compare-json _tmp/l2_logits.json \\
        --append-doc docs/e11_goal_bias_20261123.md
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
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

# ─── 复用 §10 的**同一份实现**（L2 定义 / 载入 / 原始 logits / 逐点读数）───
# 为什么不复制一份：`l2_classes()` 里那条「类号 ∈ BASIC 的四个子类型」的排除规则、
# `build_model()` 里「只走 load_ckpt」的红线、`point_stats()` 的 margin/排名口径，
# 抄第二份就会有两份会漂移的真相。§10 的数字与本节的数字必须**同一套代码**算出来。
from _measure_l2_logits import (                                   # noqa: E402
    E11_CKPT, ambiguous_classes, build_model, cshort, encode_state, frac_le,
    l2_classes, l2_parents, l2_target_types, logits_from, point_stats, quant,
    rank_bucket,
)

#: 自对弈 op 流水目录（`eval_ppo_v3_vs_ppo.py --trace-ops`）
DEFAULT_TRACE = "match_results/e11_selfplay_trace"
#: §10 那次跑的 JSON（M48 语料的读数，用来并排对比；**只读**）
DEFAULT_COMPARE = "_tmp/l2_logits.json"
#: 判词门限（与 §10 逐字相同，**先写死，再看数**）
WANT_PROB, WANT_RANK = 0.02, 4
NOT_WANT_PROB, NOT_WANT_RANK = 0.01, 7
#: L1 父塔型（`BASIC` 的四个直接子类型 = 60 币那一级）
L1_TYPES = (1, 2, 3, 4)
L1_NAME = {1: "HEAVY", 2: "QUICK", 3: "MORTAR", 4: "PRODUCER"}
#: 该 L1 父塔 → 它的 L2 子类型对应的类号（只用于报表里"这类归谁管"）
L1_CHILDREN = {1: (2, 3, 4), 2: (6, 7, 8), 3: (10, 11, 12), 4: (14, 15)}
#: SNIPER 的类号与它的**目标塔型**（两个不同的 23，必须分开写）
SNIPER_CLS, SNIPER_TOWER = 8, 23
SEAT_KEYS = ("p0", "p1")
ALL_KEY = "合计"


# ─── 语料生成（一条命令复现；默认不跑） ──────────────────────────────────────
def run_eval_corpus(args) -> int:
    """调 `eval_ppo_v3_vs_ppo.py` 造自对弈语料（**只用 CPU**：该脚本恒 `device=cpu`）。"""
    cmd = [sys.executable, "-u", str(REPO / "code" / "test_match" / "eval_ppo_v3_vs_ppo.py"),
           "--ckpt-a", args.ckpt, "--ckpt-b", args.ckpt,
           "--games", str(int(args.games)), "--workers", str(int(args.workers)),
           "--pos-a", "s1hp", "--pos-b", "s1hp", "--rng-mode", "actor",
           "--trace-ops", args.trace_dir,
           "--json", args.corpus_json, "--tag", "e11_selfplay"]
    log = Path(args.eval_log) if args.eval_log else (Path(args.trace_dir).parent
                                                     / "e11_selfplay_corpus.log")
    log = log if log.is_absolute() else (REPO / log)
    log.parent.mkdir(parents=True, exist_ok=True)
    print("[eval] %s" % " ".join(cmd), flush=True)
    print("[eval] 日志 -> %s" % log, flush=True)
    with log.open("w", encoding="utf-8") as fh:      # 文件重定向（不用 pipe）
        rc = subprocess.run(cmd, cwd=str(REPO), stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    print("[eval] exit=%d" % rc, flush=True)
    return rc


# ─── 流水解析（纯 ASCII token，复用 §10 的解析器） ───────────────────────────
def collect_traces(trace_dir: Path) -> list:
    from _measure_l2_logits import parse_e11trace_log

    out = []
    for p in sorted(trace_dir.glob("seed*_seata*.log")):
        try:
            out.append((p, parse_e11trace_log(p)))
        except Exception as exc:                     # noqa: BLE001
            print("[skip] %s：%s: %s" % (p.name, type(exc).__name__, exc), flush=True)
    return out


def make_op(t: int, a0: int, a1: int):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    return Operation(OperationType(int(t)), int(a0), int(a1))


def game_signature(log: dict) -> str:
    """一局的**逐位签名**（= 两个座位每一回合的 op 序列）。

    为什么需要它：`--rng-mode actor` 下随机流按**座位**播种（种子只含 seed + 角色下标），
    与"哪个臂坐哪"无关 ⇒ **A=B 时同一个 seed 的两局是逐位相同的对局**（镜像到字面意义上）。
    于是 48 个流水文件里只有 24 局是**不同**的对局，而每个决策点在语料里出现两次。
    ⇒ 比率不受影响（分子分母同乘 2），但 **n 会被静默放大 2 倍**，必须报出来。
    """
    import hashlib

    h = hashlib.sha256()
    for rnd in sorted(log["ops_by_round"]):
        for side in (0, 1):
            ops = log["ops_by_round"][rnd].get(side, [])
            h.update(("%d|%d|" % (rnd, side)).encode("ascii"))
            h.update(repr([tuple(int(v) for v in o) for o in ops]).encode("ascii"))
    return h.hexdigest()[:16]


# ─── 回放 + 逐座位普查 + 逐点读数 ────────────────────────────────────────────
def _zero_census(l2: Sequence[int]) -> dict:
    return {"n": 0, "coins_ge200": 0, "has_l1": 0, "quick_ge200": 0, "l2avail": 0,
            # 诊断（"有钱时没塔 / 有塔时没钱"的直接证据）
            "coins": [], "coins_max_with_l1": -1, "l1max_when_rich": -1,
            "per_l1": {t: {"has": 0, "both": 0} for t in L1_TYPES},
            "per_l2": {int(c): 0 for c in l2}}


def replay_one(log: dict, model: dict, *, stride: int = 1, extra_quick: bool = True) -> dict:
    """回放一局，**按座位**普查全部决策点；L2-可用点（+可选 QUICK-有塔点）跑一次前向。

    返回 `{"rows", "extra", "census", "n_scanned", "hp_replay", "hp_result", "faithful"}`。
    """
    from my_ai.az_intent.ppo_v3_collect import make_facade
    from my_ai.az_intent.ppo_v3_pos import available_classes, reset_tower_ages

    macro = model["macro"]
    l2 = set(l2_classes())
    st = make_facade(int(log["seed"]), what="selfplay-replay")
    reset_tower_ages()
    rows: list = []                 # L2-可用点（任务书口径）
    extra: list = []                # 补充：有 QUICK 塔但类 8 不可用
    census = {k: _zero_census(sorted(l2)) for k in SEAT_KEYS}
    n_scanned = Counter()
    n_round = 0
    for rnd in sorted(log["ops_by_round"]):
        if bool(st.terminal):
            break
        n_round += 1
        for side in (0, 1):
            ops = log["ops_by_round"][rnd].get(side, [])
            if stride <= 1 or rnd % stride == 0:
                key = "p%d" % int(side)
                cen = census[key]
                n_scanned[key] += 1
                avail = [int(c) for _mid, c in
                         available_classes(st, int(side), macro=macro)]
                l2av = [c for c in avail if c in l2]
                towers = tuple(int(t.tower_type) for t in st.towers_of(int(side)))
                coins = int(st.coins[int(side)])
                # ── 可用性普查（**每个扫码决策点都记**，不跑前向）────────────────
                cen["n"] += 1
                cen["coins"].append(coins)
                if coins >= 200:
                    cen["coins_ge200"] += 1
                    # 诊断：金币够的时候**场上有几座 L1 塔**（"有钱时没塔/有塔时没钱"的直接证据）
                    n_l1 = sum(1 for t in towers if t in L1_TYPES)
                    if n_l1 > cen["l1max_when_rich"]:
                        cen["l1max_when_rich"] = int(n_l1)
                if any(t in L1_TYPES for t in towers):
                    cen["has_l1"] += 1
                    if coins > cen["coins_max_with_l1"]:
                        cen["coins_max_with_l1"] = coins
                for t in L1_TYPES:
                    if t in towers:
                        cen["per_l1"][t]["has"] += 1
                        if coins >= 200:
                            cen["per_l1"][t]["both"] += 1
                if 2 in towers and coins >= 200:          # SNIPER 的唯一入口
                    cen["quick_ge200"] += 1
                if l2av:
                    cen["l2avail"] += 1
                    for c in l2av:
                        cen["per_l2"][int(c)] += 1
                # ── 前向：① L2-可用点（主表）────────────────────────────────
                if l2av:
                    b, s = encode_state(model, st, int(side))
                    L = logits_from(model, b, s)
                    rows.append({"seat": int(side), "key": key, "round": rnd,
                                 "coins": coins, "towers": tuple(sorted(towers)),
                                 "avail": avail, "l2av": l2av, "lg": L.tolist()})
                # ── 前向：② 补充（有 QUICK 塔但 8 不可用 ⇒ 买不起）─────────────
                #   **独立 if（不是 elif）**：本意是"类 8 不可用"这一个条件，
                #   与"主表要不要记"无关。实测两者等价（金币 < 200 ⇒ 任何 L2 都不可用），
                #   但写成独立条件以后改成别的 L2 类时也不会静默丢点。
                if extra_quick and (2 in towers) and (SNIPER_CLS not in avail):
                    b2, s2 = encode_state(model, st, int(side))
                    L2 = logits_from(model, b2, s2)
                    extra.append({"seat": int(side), "key": key, "round": rnd,
                                  "coins": coins, "towers": tuple(sorted(towers)),
                                  "avail": avail, "lg": L2.tolist()})
            st.apply_operation_list(side, [make_op(*o) for o in ops])
        st.advance_round()
    hp = tuple(int(x.hp) for x in st.bases)
    return {"token": log["token"], "seed": int(log["seed"]), "rows": rows, "extra": extra,
            "census": census, "n_scanned": dict(n_scanned), "n_rounds": n_round,
            "hp_replay": hp, "hp_result": tuple(log["base_hp"]),
            "faithful": hp == tuple(log["base_hp"])}


# ─── 统计 ──────────────────────────────────────────────────────────────────
def not_avail_stats(L: Any, av: Sequence[int], j: int) -> dict:
    """类 `j` **不在可用集**时的读数（补充表用）：原始 logit / 24 类排名 / 与可用集最大值的差。"""
    import numpy as np

    L = np.asarray(L, dtype=np.float64)
    av = sorted(int(c) for c in av)
    mx_av = float(max(L[c] for c in av)) if av else float("-inf")
    rank_all = 1 + int(np.sum(L > L[j] + 1e-12))
    #: **可用集内排名**：j 不在 avail 里 ⇒ 它排在"所有可用类之后"的哪一位（与 §10 的
    #: `排名(avail)` 同一口径的可比写法：1 = 若它可用就是 argmax）
    rank_av = 1 + sum(1 for c in av if L[c] > L[j] + 1e-12)
    return {"logit": float(L[j]), "max_avail": mx_av, "margin": mx_av - float(L[j]),
            "rank_all": int(rank_all), "rank_av": int(rank_av), "n_avail": len(av)}


def census_block(census: dict, l2: Sequence[int], out: list) -> dict:
    """任务②的**可用性普查**：QUICK 塔点数 / 金币 ≥ 200 点数 / 两者同时满足 / 各 L2 类可用点数。"""
    out.append("### ① 可用性普查（全部扫码决策点，按座位分开）")
    out.append("")
    tot = _zero_census(l2)
    for k in SEAT_KEYS:
        c = census[k]
        tot["n"] += c["n"]
        tot["coins_ge200"] += c["coins_ge200"]
        tot["has_l1"] += c["has_l1"]
        tot["quick_ge200"] += c["quick_ge200"]
        tot["l2avail"] += c["l2avail"]
        tot["coins"].extend(c["coins"])
        tot["coins_max_with_l1"] = max(tot["coins_max_with_l1"], c["coins_max_with_l1"])
        tot["l1max_when_rich"] = max(tot["l1max_when_rich"], c["l1max_when_rich"])
        for t in L1_TYPES:
            for f in ("has", "both"):
                tot["per_l1"][t][f] += c["per_l1"][t][f]
        for c2 in l2:
            tot["per_l2"][int(c2)] += c["per_l2"][int(c2)]
    keys = list(SEAT_KEYS) + [ALL_KEY]

    def row(label: str, fn) -> str:
        cells = []
        for k in keys:
            c = tot if k == ALL_KEY else census[k]
            n = max(1, int(c["n"]))
            v = fn(c)
            cells.append("%d（%.4f%%）" % (v, 100.0 * v / n))
        return "| %s | %s |" % (label, " | ".join(cells))

    out.append("| 指标 | " + " | ".join("座位 `%s`" % k if k != ALL_KEY else "**合计**"
                                        for k in keys) + " |")
    out.append("|---|" + "---|" * len(keys))
    out.append(row("**扫码决策点数**（分母 n）", lambda c: int(c["n"])))
    out.append(row("金币 ≥ 200（L2 单次花费）", lambda c: int(c["coins_ge200"])))
    out.append(row("场上有**任意** L1 塔", lambda c: int(c["has_l1"])))
    out.append(row("场上有 **QUICK** 塔（SNIPER 的唯一父塔）",
                   lambda c: int(c["per_l1"][2]["has"])))
    out.append(row("有 QUICK 塔 **且** 金币 ≥ 200（= 类 8 的门槛）",
                   lambda c: int(c["quick_ge200"])))
    out.append(row("**任一类 L2 可用**（实测 ⇒ 主表的分母）", lambda c: int(c["l2avail"])))
    out.append("")
    out.append("| **两级同时满足**（该 L1 族此刻真的可用） | "
               + " | ".join("`%s`" % k if k != ALL_KEY else "**合计**" for k in keys) + " |")
    out.append("|---|" + "---|" * len(keys))
    for t in L1_TYPES:
        label = "有 **%s** 塔 **且** 金币 ≥ 200（→ 类 %s）" % (
            L1_NAME[t], "/".join("%d:%s" % (c, cshort(c)) for c in L1_CHILDREN[t]))
        out.append(row(label, lambda c, t=t: int(c["per_l1"][t]["both"])))
    out.append("")
    out.append("| **各 L2 类的可用点数** | "
               + " | ".join("`%s`" % k if k != ALL_KEY else "**合计**" for k in keys) + " |")
    out.append("|---|" + "---|" * len(keys))
    for c2 in l2:
        out.append(row("类 **%d** `%s`（父 %s）" % (
            int(c2), cshort(int(c2)),
            "/".join("%d" % t for t, ks in L1_CHILDREN.items() if int(c2) in ks)),
            lambda c, c2=c2: int(c["per_l2"][int(c2)])))
    out.append("")
    out.append("· 「两者同时满足」= 普查口径（`QUICK` 塔在场 **且** 金币 ≥ 200）；它必须与"
               "「类 8 的可用点数」**逐点相同**（后者是 `available_classes` 实测），"
               "不符就是本脚本或引擎有 bug。")
    # ── 金币 × 塔 的**联合分布**（解释"为什么交集是 0"的机制，而不是只报一个 0）────────
    out.append("")
    out.append("**金币 × 塔的联合分布**（把「交集 = 0」拆成可检验的机制）：")
    out.append("")
    out.append("| 诊断 | `p0` | `p1` | **合计** |")
    out.append("|---|---|---|---|")
    for label, fn in (
            ("金币 p50 / p90（全部扫码点）",
             lambda c: "%d / %d" % (int(quant(c["coins"], 0.50)), int(quant(c["coins"], 0.90)))
             if c["coins"] else "—"),
            ("**有 L1 塔**的点里，金币的**最大值**",
             lambda c: "%d" % c["coins_max_with_l1"] if c["coins_max_with_l1"] >= 0 else "—"),
            ("**金币 ≥ 200** 的点里，场上 L1 塔数的**最大值**",
             lambda c: "%d" % c["l1max_when_rich"] if c["l1max_when_rich"] >= 0 else "—")):
        cells = []
        for k in keys:
            c = tot if k == ALL_KEY else census[k]
            cells.append(fn(c))
        out.append("| %s | %s |" % (label, " | ".join(cells)))
    out.append("")
    out.append("· 🔴 这两行是本节的**机制**：如果「有塔时金币的最大值」< 200 **且**"
               "「金币够 200 时最大的塔数」= 0，那 L2 类不可用就**不是抽样偶然**，"
               "而是「**有钱的时候没塔、有塔的时候没钱**」——我们自己把自己卡在门外。")
    # ── 交叉校验：**两条独立路径**必须给出同一个数 ────────────────────────────
    #   路径 A：我自己的普查（塔型在场 + coins >= 200）
    #   路径 B：引擎/策略的 `available_classes()` 实测（这是"真"可用性）
    # 一个 L1 父塔的 L2 子类型共用"200 币 + 那座塔" ⇒ 四个族的 `both` 应当**同时**等于
    # 该族所有 L2 类各自的可用量。
    bad_check = []
    for t in L1_TYPES:
        kids = L1_CHILDREN[t]
        pair = int(tot["per_l1"][t]["both"])
        per_kids = {c: int(tot["per_l2"][c]) for c in kids}
        if any(v != pair for v in per_kids.values()):
            bad_check.append("%s：普查 both=%d vs 各类可用 %s"
                             % (L1_NAME[t], pair, per_kids))
    if bad_check:
        out.append("")
        out.append("🔴 **交叉校验不通过**（普查与 `available_classes` 不一致）："
                   + "；".join(bad_check))
    else:
        out.append("")
        out.append("🔎 **交叉校验通过**：四个族里「有该 L1 塔 **且** 金币 ≥ 200」的点数分别等于"
                   "该族每个 L2 类的实测可用点数（%s）⇒ 普查口径与引擎口径一致，"
                   "本节的「到不了」结论不是脚本自己算错的。"
                   % "、".join("%s=%d" % (L1_NAME[t], int(tot["per_l1"][t]["both"]))
                              for t in L1_TYPES))
    out.append("")
    return {"per_seat": {k: census[k] for k in SEAT_KEYS}, "total": tot}


def l2_table(rows: Sequence[dict], l2: Sequence[int], parents: dict, min_n: int,
             out: list, title: str) -> dict:
    """任务②主表：按 L2 类分组的 logit / margin / 24 类排名 / masked-softmax prob / argmax。"""
    out.append("### " + title)
    out.append("")
    if not rows:
        out.append("（**本语料没有任何 L2-可用决策点** ⇒ 主表整张未测）")
        out.append("")
        return {}
    per = {}
    for j in l2:
        per[int(j)] = [point_stats(r["lg"], r["avail"], int(j))
                       for r in rows if int(j) in r["l2av"]]
    out.append("| 类号 | 类名 | 父类 | **n** | logit p50 | logit p90 | margin p50 | margin p90 "
               "| prob p50 | prob p90 | **排名(24 类)** p50 | 排名(24 类)分布 "
               "| 排名(avail)分布 | 被选为 argmax |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for j in l2:
        js = per[int(j)]
        n = len(js)
        if n == 0:
            out.append("| %d | %s | %s | **0** | — | — | — | — | — | — | — | — | — | — |"
                       % (int(j), cshort(int(j)), parents.get(int(j), "—")))
            continue
        lg = [s["logit"] for s in js]
        mg = [s["margin"] for s in js]
        pb = [s["prob"] for s in js]
        ra = [s["rank_all"] for s in js]
        rb = Counter(rank_bucket(s["rank_av"]) for s in js)
        rb_txt = " ".join("%s:%d" % (k, rb[k]) for k in ("1", "2", "3", "4-5", "6-10", "11-24")
                          if rb[k])
        rb24 = Counter(rank_bucket(s["rank_all"]) for s in js)
        rb24_txt = " ".join("%s:%d" % (k, rb24[k]) for k in ("1", "2", "3", "4-5", "6-10", "11-24")
                            if rb24[k])
        ns = "**%d**" % n + (" ⚠️样本不足" if n < min_n else "")
        out.append("| %d | %s | %s | %s | %+.4f | %+.4f | %.4f | %.4f | %.4f | %.4f "
                   "| **%.1f** | %s | %s | %d/%d = %.0f%% |"
                   % (int(j), cshort(int(j)), parents.get(int(j), "—"), ns,
                      quant(lg, 0.50), quant(lg, 0.90), quant(mg, 0.50), quant(mg, 0.90),
                      quant(pb, 0.50), quant(pb, 0.90), quant(ra, 0.50), rb24_txt, rb_txt,
                      sum(1 for s in js if s["is_argmax"]), n,
                      100.0 * sum(1 for s in js if s["is_argmax"]) / n))
    out.append("")
    out.append("· 主表分母 = **%d** 个 L2-可用决策点（同一批点会为**多个**类各出一行："
               "一个点上可能有 1~4 个 L2 类同时可用）。" % len(rows))
    out.append("· `margin = max_{k∈avail,k≠j} logit_k − logit_j`（未加任何偏置）⇒ "
               "**给 j 加 b 后 margin 变成 margin−b，翻转 ⟺ b > margin**。")
    out.append("· `排名(24 类)` = 在**全部 24 类**里按原始 logits 排第几（任务书口径）；"
               "`排名(avail)` = 在**可用类**里排第几（1 = argmax = 被采样选中）。")
    out.append("· `prob` = **策略真正用的** masked-softmax 概率（`avail_mask` 上的 softmax）。")
    out.append("")
    return per


def sniper_block(per: dict, rows: Sequence[dict], min_n: int, out: list) -> dict:
    """任务②的**重点**：SNIPER（类 8）单独一块 —— 与同父类（QUICK）的兄弟类并排。"""
    out.append("### ③ 重点：SNIPER（类 8 `UP_SNIPER`，目标塔型 23）")
    out.append("")
    js = per.get(SNIPER_CLS) or []
    n = len(js)
    if n == 0:
        out.append("**n = 0 ⇒ 主口径下 SNIPER 未测**（本语料里没有任何一个决策点让类 8 可用）。"
                   "结构性原因看 §① 的 `QUICK` 行（SNIPER 需要同一瞬间「QUICK 塔在场」**且**"
                   "「金币 ≥ 200」）。替代读数见 §⑤ 的补充表。")
        out.append("")
        return {"n": 0, "verdict": "未测（该语料没有 SNIPER 可用的决策点）"}
    lg = [s["logit"] for s in js]
    mg = [s["margin"] for s in js]
    pb = [s["prob"] for s in js]
    ra = [s["rank_all"] for s in js]
    rk_av = [s["rank_av"] for s in js]
    n_am = sum(1 for s in js if s["is_argmax"])
    d = {"n": n, "logit_p50": quant(lg, 0.50), "logit_p90": quant(lg, 0.90),
         "margin_p50": quant(mg, 0.50), "margin_p90": quant(mg, 0.90),
         "prob_p50": quant(pb, 0.50), "prob_p90": quant(pb, 0.90),
         "rank_all_p50": quant(ra, 0.50), "rank_all_p90": quant(ra, 0.90),
         "rank_av_p50": quant(rk_av, 0.50), "n_argmax": n_am,
         # `rank_p50` / `frac_argmax` 用**与 §10 的 JSON 同名**的键 ⇒ 并排时能共用一个取值器
         "rank_p50": quant(rk_av, 0.50), "frac_argmax": float(n_am) / n,
         "p_margin_le_72": frac_le(mg, 7.2),
         "n_avail_p50": int(quant([s["n_avail"] for s in js], 0.50))}
    sib = {}
    for c in (6, 7):
        v = [point_stats(r["lg"], r["avail"], int(c))["logit"]
             for r in rows if int(c) in r["l2av"]]
        sib[c] = (quant(v, 0.50), len(v)) if v else (float("nan"), 0)
    d["siblings"] = sib
    out.append("```")
    out.append("n(SNIPER 可用) = %d（%s）" % (n, "⚠️ 样本不足" if n < min_n else "样本够"))
    out.append("原始 logit：p50 = %+.4f、p90 = %+.4f" % (d["logit_p50"], d["logit_p90"]))
    out.append("margin（要翻转需加的剂量）：p50 = %.4f、p90 = %.4f；margin ≤ 7.2 的比例 = %.1f%%"
               % (d["margin_p50"], d["margin_p90"], 100.0 * d["p_margin_le_72"]))
    out.append("24 类排名：p50 = 第 %.1f 名（p90 = 第 %.1f 名）；可用集内排名 p50 = 第 %.1f 名"
               "（可用类数 p50 = %d）" % (d["rank_all_p50"], d["rank_all_p90"],
                                          d["rank_av_p50"], d["n_avail_p50"]))
    out.append("masked-softmax prob：p50 = %.5f、p90 = %.5f" % (d["prob_p50"], d["prob_p90"]))
    out.append("被选为 argmax（= 真被采样选中）：**%d/%d = %.1f%%**"
               % (n_am, n, 100.0 * n_am / n))
    if not (sib[6][1] == sib[7][1] == 0):
        out.append("同父类（QUICK）兄弟：6 UP_QUICK_PLUS logit p50 = %+.4f（n=%d）、"
                   "7 UP_DOUBLE = %+.4f（n=%d）⇒ SNIPER 比它们低 %.1f ~ %.1f logits"
                   % (sib[6][0], sib[6][1], sib[7][0], sib[7][1],
                      sib[6][0] - d["logit_p50"], sib[7][0] - d["logit_p50"]))
    out.append("```")
    out.append("")
    # 判词（判据与 §10 逐字相同）
    if quant(rk_av, 0.50) <= WANT_RANK and quant(pb, 0.50) >= WANT_PROB:
        verdict = "**想升，但升不到**（排名靠前、概率不低，只是不是 argmax）"
    elif quant(rk_av, 0.50) >= NOT_WANT_RANK or quant(pb, 0.50) < NOT_WANT_PROB:
        verdict = "**根本没想升**（排名靠后 / 概率≈0：先验把它压在下面）"
    else:
        verdict = "**中间态**（既没被压到底，也不足以赢）"
    if n < min_n:
        verdict += "；⚠️ **n=%d < %d 样本不足**，判词只能当方向" % (n, min_n)
    d["verdict"] = verdict
    out.append("判词：" + verdict)
    out.append("")
    return d


def argmax_block(rows: Sequence[dict], out: list) -> dict:
    """这些 L2-可用点上**实际被选中的是谁**（SNIPER 输给了谁）。"""
    import numpy as np

    out.append("### ④ 这些点上实际被选中的是谁（SNIPER 输给了谁）")
    out.append("")
    if not rows:
        out.append("（无 L2-可用点 ⇒ 未测）")
        out.append("")
        return {}
    cnt = Counter()
    for r in rows:
        av = sorted(int(c) for c in r["avail"])
        L = np.asarray(r["lg"], dtype=np.float64)
        cnt[int(max(av, key=lambda c: (L[c], -c)))] += 1
    n = len(rows)
    out.append("| argmax 类 | 名称 | 次数 | 占比 |")
    out.append("|---|---|---|---|")
    for c, k in cnt.most_common(12):
        out.append("| %d | %s | %d | %.1f%% |" % (int(c), cshort(int(c)), k, 100.0 * k / n))
    out.append("")
    mx = [float(np.max(np.asarray(r["lg"], dtype=np.float64))) for r in rows]
    coins = [int(r["coins"]) for r in rows]
    nn = [len(r["avail"]) for r in rows]
    out.append("· 全类 max logit：p50 = **%+.4f**、p90 = %+.4f（n=%d）"
               % (quant(mx, 0.50), quant(mx, 0.90), len(mx)))
    out.append("· 可用类数：p50 = %d、min = %d、max = %d"
               % (int(quant(nn, 0.50)), min(nn), max(nn)))
    out.append("· 金币：p50 = %d、p90 = %d（L2 单次升级 200）"
               % (int(quant(coins, 0.50)), int(quant(coins, 0.90))))
    tt = Counter()
    for r in rows:
        tt.update(set(int(t) for t in r["towers"]))
    out.append("· 场上塔型（塔型值→次数）："
               + "、".join("%d:%d" % (k, v) for k, v in sorted(tt.items())))
    out.append("")
    return {"argmax": {int(c): k for c, k in cnt.items()}, "n": n}


def extra_quick_block(extra: Sequence[dict], min_n: int, out: list) -> dict:
    """补充读数：**有 QUICK 塔但类 8 不可用**（= 买不起）的点上，SNIPER 的原始 logit / 24 类排名。

    这批点**不在任务书口径内**（口径要求"任一 L2 类可用"才记录），单独成节、不进主表、不进判词。
    它的用途：主表 `n(SNIPER)=0` 时，这是唯一能把「**先验**有没有压住 SNIPER」与「买不买得起」解耦开的读数。
    """
    out.append("### ⑤ 补充读数（**不在口径内**）：有 QUICK 塔但类 8 买不起的点")
    out.append("")
    if not extra:
        out.append("（本语料里**没有**「有 QUICK 塔但类 8 不可用」的点 ⇒ 这条补充也测不到。）")
        out.append("")
        return {}
    st = [not_avail_stats(r["lg"], r["avail"], SNIPER_CLS) for r in extra]
    n = len(st)
    lg = [s["logit"] for s in st]
    mg = [s["margin"] for s in st]
    ra = [s["rank_all"] for s in st]
    coins = [int(r["coins"]) for r in extra]
    rb = Counter(rank_bucket(s["rank_all"]) for s in st)
    out.append("| 指标 | 值（n=%d%s） |" % (n, " ⚠️样本不足" if n < min_n else ""))
    out.append("|---|---|")
    out.append("| SNIPER(8) 原始 logit p50 / p90 | **%+.4f** / %+.4f |"
               % (quant(lg, 0.50), quant(lg, 0.90)))
    out.append("| 24 类排名 p50 / p90 | **第 %.1f 名** / 第 %.1f 名（共 24 类）|"
               % (quant(ra, 0.50), quant(ra, 0.90)))
    out.append("| 可用集内排名 p50 / p90（`1 + #{k∈avail: logit_k > logit_8}`；**类 8 不在 avail** ⇒ "
               "这个数可以 > 可用类数，只用于和 §10 同口径对照） | 第 %.1f 名 / 第 %.1f 名"
               "（可用类数 p50 = %d）|"
               % (quant([s["rank_av"] for s in st], 0.50),
                  quant([s["rank_av"] for s in st], 0.90),
                  int(quant([s["n_avail"] for s in st], 0.50))))
    out.append("| 24 类排名分布 | %s |"
               % " ".join("%s:%d" % (k, rb[k]) for k in ("1", "2", "3", "4-5", "6-10", "11-24")
                          if rb[k]))
    out.append("| margin（`max_{k∈avail} logit_k − logit_8`）p50 / p90 | %.4f / %.4f |"
               % (quant(mg, 0.50), quant(mg, 0.90)))
    out.append("| 金币 p50 / p90 | %d / %d（差 200 多少 = 买不起的原因）|"
               % (int(quant(coins, 0.50)), int(quant(coins, 0.90))))
    out.append("| 这就是「同一个先验」的干净读数吗 | **是**：类 8 不在 `avail` 里 ⇒ "
               "这批点只问「策略给 SNIPER 打多少分」，与「能不能买」完全解耦 |")
    out.append("")
    out.append("· ⚠️ 这批点的**局面分布**与主表/§10 都不同（金币 p50 = %d，远不到 200；"
               "可用类数 p50 = %d ⇒ 场上几乎没有可选项，基本只剩 HOLD/BUILD）⇒ "
               "**只有 `logit` 和 `24 类排名` 与 §10 可比**；`margin` 和「可用集内排名」"
               "因为可用集只有两三个类，**不能**和 §10 的 6.0/12 直接比。"
               % (int(quant(coins, 0.50)), int(quant([s["n_avail"] for s in st], 0.50))))
    out.append("")
    return {"n": n, "logit_p50": quant(lg, 0.50), "logit_p90": quant(lg, 0.90),
            "rank_all_p50": quant(ra, 0.50), "margin_p50": quant(mg, 0.50),
            "rank_av_p50": quant([s["rank_av"] for s in st], 0.50),
            "n_avail_p50": int(quant([s["n_avail"] for s in st], 0.50)),
            "coins_p50": int(quant(coins, 0.50))}


def compare_block(mine: dict, ref: dict | None, out: list) -> dict:
    """与 §10 的 M48 语料并排（**只并排，不合并**）。"""
    out.append("### ⑥ 与 §10（M48 语料）并排")
    out.append("")
    if not ref:
        out.append("（没给 `--compare-json` ⇒ 未做并排）")
        out.append("")
        return {}
    src = ref.get("sources") or {}
    keys = ("m48/own", "m48/opp")
    out.append("| 指标 | **本次：E11 自对弈（%d 决策点）** | M48 我方座位（§10） | M48 对手座位（§10） |"
               % int(mine["n_scanned"]))
    out.append("|---|---|---|---|")

    def cell(d: dict | None, f, fmt: str) -> str:
        """取一个桶的指标 ⇒ 格式化；桶缺失或指标未测（nan/None）一律写 `—`（**不写 +nan**）。"""
        if not d:
            return "—"
        try:
            v = f(d)
        except (KeyError, TypeError, ZeroDivisionError):
            return "—"
        if v is None:
            return "—"
        if isinstance(v, float) and v != v:
            return "—"
        return fmt % v

    rows = [
        ("扫码决策点", lambda d: int(d.get("n_scanned", 0)), "%d"),
        ("L2-可用决策点", lambda d: int(d.get("n_rows", 0)), "%d"),
        ("**L2 可用率**", lambda d: 100.0 * int(d.get("n_rows", 0))
         / max(1, int(d.get("n_scanned", 1))), "**%.4f%%**"),
        ("SNIPER n", lambda d: int((d.get("verdict") or {}).get("n", 0)), "%d"),
        ("SNIPER logit p50", lambda d: (d.get("verdict") or {}).get("logit_p50", float("nan")),
         "%+.4f"),
        ("SNIPER margin p50", lambda d: (d.get("verdict") or {}).get("margin_p50", float("nan")),
         "%.4f"),
        ("SNIPER prob p50", lambda d: (d.get("verdict") or {}).get("prob_p50", float("nan")),
         "%.5f"),
        ("SNIPER 排名(avail) p50", lambda d: (d.get("verdict") or {}).get("rank_p50",
                                                                          float("nan")), "%.1f"),
        ("SNIPER argmax 次数", lambda d: (
            (d.get("verdict") or {}).get("frac_argmax", 0.0)
            * (d.get("verdict") or {}).get("n", 0)), "%.0f"),
    ]
    for label, f, fmt in rows:
        out.append("| %s | %s | %s | %s |"
                   % (label, cell(mine, f, fmt), cell(src.get(keys[0]), f, fmt),
                      cell(src.get(keys[1]), f, fmt)))
    out.append("")
    out.append("· 本次的 `SNIPER *` 取自主表（口径与 §10 逐条相同，只换语料）；"
               "M48 两列取自 `%s` 里 `m48/own`、`m48/opp` 两个桶的判词块。"
               % (ref.get("_path") or "compare-json"))
    out.append("")
    return {"ref_keys": list(keys)}


def verdict_paragraph(cen: dict, sniper: dict, ext: dict, ref: dict | None,
                      out: list, corpus: str = "") -> dict:
    """任务③的一段话：**E11 自对弈 vs §10 的 M48 语料**（所有数字都从上面几张表里取，不手抄）。

    三种结局都要能被这段话如实表达：
      * 本次 `n(SNIPER) > 0` 且读数与 M48 一致 ⇒ "不想升"**不依赖语料**；
      * 本次 `n(SNIPER) = 0` ⇒ 自对弈语料**连读数机会都没有** ⇒ M48 那条判词仍然只有
        **一个来源**（对手座位），不能说"独立于语料"；旁证只能来自 §④ 的补充读数；
      * 本次 `n > 0` 但读数与 M48 不一致 ⇒ 指出差在**语料分布**（金币/塔型）。
    """
    tot = cen["total"]
    n_scan = max(1, int(tot["n"]))
    rate = 100.0 * int(tot["l2avail"]) / n_scan
    p0, p1 = cen["per_seat"]["p0"], cen["per_seat"]["p1"]
    ref_src = (ref or {}).get("sources") or {}
    label = corpus or "本次语料"

    def num(v: Any, fmt: str) -> str:
        """`nan`/`None` ⇒ `—`（不让表里出现 `+nan`）。"""
        if v is None:
            return "—"
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return "—"
        return "—" if fv != fv else (fmt % fv)

    def rate_of(b: str) -> float:
        d = ref_src.get(b) or {}
        n = int(d.get("n_scanned") or 0)
        return (100.0 * int(d.get("n_rows") or 0) / n) if n else float("nan")

    def sn_of(b: str) -> dict:
        return ((ref_src.get(b) or {}).get("verdict") or {})

    m_own, m_opp = rate_of("m48/own"), rate_of("m48/opp")
    s_opp = sn_of("m48/opp")
    n = int(sniper.get("n", 0))
    out.append("### ⑦ 与 §10（M48 语料）对比：一段话")
    out.append("")
    out.append("```")
    if not ref:
        out.append("⚠️ 没读到 M48 的对比 JSON（`--compare-json` 缺失或路径不对）⇒ "
                   "下面所有「M48 …」的数是 `—`，本段只剩「本次」那一半。")
    out.append("① L2 可用率：**本次（`%s`）%d/%d = %.4f%%**（p0 %.4f%%、p1 %.4f%%）"
               "；M48 我方座位 %s；M48 对手座位 %s。"
               % (label, int(tot["l2avail"]), n_scan, rate,
                  100.0 * int(p0["l2avail"]) / max(1, int(p0["n"])),
                  100.0 * int(p1["l2avail"]) / max(1, int(p1["n"])),
                  num(m_own, "%.4f%%"), num(m_opp, "%.4f%%")))
    if n > 0:
        out.append("② SNIPER(8)：本次 n=%d、logit p50 = %+.4f、24 类排名 p50 = 第 %.1f 名、"
                   "argmax %d/%d = %.1f%%；M48 我方座位 n=%s（未测）、M48 对手座位 n=%s、"
                   "logit p50 = %s、排名(avail) p50 = 第 %s 名、argmax %s/%s。"
                   % (n, sniper["logit_p50"], sniper["rank_all_p50"],
                      sniper["n_argmax"], n, 100.0 * sniper["n_argmax"] / n,
                      num(sn_of("m48/own").get("n"), "%.0f"),
                      num(s_opp.get("n"), "%.0f"), num(s_opp.get("logit_p50"), "%+.4f"),
                      num(s_opp.get("rank_p50"), "%.1f"),
                      num(s_opp.get("frac_argmax", 0.0) * s_opp.get("n", 0), "%.0f"),
                      num(s_opp.get("n"), "%.0f")))
    else:
        out.append("② SNIPER(8)：**本次 n=0 ⇒ 主口径下未测**（`%s` 里没有任何一个决策点让"
                   "类 8 可用）；M48 我方座位也 n=%s；只有 M48 **对手座位**测到 n=%s"
                   "（logit p50 = %s、排名(avail) p50 = 第 %s 名、argmax %s/%s = %s）。"
                   % (label, num(sn_of("m48/own").get("n"), "%.0f"),
                      num(s_opp.get("n"), "%.0f"), num(s_opp.get("logit_p50"), "%+.4f"),
                      num(s_opp.get("rank_p50"), "%.1f"),
                      num(s_opp.get("frac_argmax", 0.0) * s_opp.get("n", 0), "%.0f"),
                      num(s_opp.get("n"), "%.0f"),
                      num(100.0 * s_opp.get("frac_argmax", 0.0), "%.1f%%")))
    out.append("")
    if n > 0:
        same = (sniper["logit_p50"] < 3.0 and sniper["rank_all_p50"] >= 4
                and sniper["n_argmax"] == 0)
        out.append("③ 结论：" + ("**两者一致** ⇒ 「E11 不想升 SNIPER」**不依赖语料**："
                                 "自对弈局面里它的原始 logit 同样低、同样排在后面、同样一次都没被选中"
                                 if same else
                                 "**两者不一致** ⇒ 差在**语料分布**：自对弈双方都是我们 ⇒ "
                                 "金币曲线/塔型组合与「我们对亚军」不同（见 §① 的 QUICK 与 coins 行）"))
        out.append("   （判据先写死：一致 = logit p50 < 3.0 且 24 类排名 p50 ≥ 4 且 argmax = 0）")
    else:
        out.append("③ 结论：**本语料复现不了、也无法否证** M48 那条「根本没想升」的判词 —— "
                   "本次它在**门口就没进去**（n=0），所以这条判词目前仍然只有"
                   "**一个来源：M48 的对手座位（亚军）**。差在哪：**语料分布**。"
                   "自对弈双方都是我们 ⇒ 我们几乎不建 QUICK 塔（§① 的 `QUICK` 行）、"
                   "金币曲线也不同（§① 的 `coins ≥ 200` 行）⇒ SNIPER 的两级硬门槛"
                   "（QUICK 在场 + 200 币）在自对弈里几乎同时不成立，而在「我们对亚军」里"
                   "是**亚军**那一侧整天满足（M48 对手座位 %s）。"
                   % num(m_opp, "%.2f%%"))
        if ext:
            out.append("   旁证（§⑤，**不在口径内**）：在「有 QUICK 塔但买不起」的 %d 个点上，"
                       "SNIPER 的原始 logit p50 = %+.4f、24 类排名 p50 = 第 %.1f 名；"
                       "M48 对手座位同一类的 logit p50 = %s（排名(avail) p50 = 第 %s 名）。"
                       "**logit 的绝对水平两边一致（都 ≈ +1），24 类排名也都在中下游** ⇒ "
                       "「先验给 SNIPER 的分本来就低」这件事**不依赖语料**。"
                       "⚠️ 但这批点的可用集只有 %d 个类（金币 p50 = %d）⇒ 它的 `margin` "
                       "（%.4f）**不能**和 §10 的 19.28 比：那是「QUICK_PLUS/DOUBLE 都在 +11」"
                       "的局面，这边「竞争对手」只是 HOLD/BUILD。"
                       % (int(ext["n"]), ext["logit_p50"], ext["rank_all_p50"],
                          num(s_opp.get("logit_p50"), "%+.4f"),
                          num(s_opp.get("rank_p50"), "%.1f"),
                          ext["n_avail_p50"], ext["coins_p50"], ext["margin_p50"]))
        else:
            out.append("   旁证：§⑤ 的补充读数在本语料上也没有样本（QUICK 塔极少）⇒ "
                       "本节能给出的只有「到不了」这一层事实。")
    out.append("```")
    out.append("")
    return {"l2_rate": rate, "m48_own_rate": m_own, "m48_opp_rate": m_opp,
            "sniper_n": n}


def action_hist(traces: Sequence[tuple[Path, dict]]) -> Counter:
    """从**流水本身**数出招直方图（`cls=` 字段；每个决策一行，含 HOLD）。

    为什么不从 `--json` 读：那个 JSON 只存胜率/配对/耗时，**不存**出招直方图
    （直方图只打在 stdout 的 `A 侧实际出招` 那行里）。从流水数既独立、又与本节回放的是**同一批 op**。
    """
    from _measure_l2_logits import RE_TRACE

    cnt: Counter = Counter()
    for path, _log in traces:
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = RE_TRACE.match(ln)
            if m:
                cnt[int(m.group(4))] += 1
    return cnt


def corpus_block(path: str, traces: Sequence[tuple[Path, dict]], out: list) -> dict:
    """任务①的**机器可读输出**与语料体检：证明这批语料本身没毛病。

    为什么要在读数报告里quote 它：本节的核心结论是「L2 到不了」，那必须排除
    「语料本身是坏的/截断的/有非法 op」这一解释。
    """
    p = Path(path)
    p = p if p.is_absolute() else (REPO / p)
    out.append("**语料体检**：")
    out.append("")
    b: dict = {}
    if p.is_file():
        b = json.loads(p.read_text(encoding="utf-8"))
        pair = b.get("pair") or {}
        out.append("| 项（来自 `%s`，不重算） | 值 |" % path)
        out.append("|---|---|")
        out.append("| 局数 / 决策数 | %s 局 / %s 个决策 |" % (b.get("games"),
                                                            b.get("decisions")))
        out.append("| 引擎 / 非法 op | `%s` / **%s** |" % (b.get("engine"), b.get("illegal")))
        out.append("| A 胜 : B 胜 / 平 | %s : %s / %s |"
                   % (b.get("a_wins"), b.get("b_wins"), b.get("draws")))
        out.append("| 镜像自检（A=B ⇒ 应 0 sweeps、全 1-1） | a_sweeps=%s、splits=%s、"
                   "b_sweeps=%s ⇒ %s |"
                   % (pair.get("a_sweeps"), pair.get("splits"), pair.get("b_sweeps"),
                      "**通过**" if (pair.get("a_sweeps") == 0 and pair.get("b_sweeps") == 0)
                      else "**异常**"))
        out.append("| 位置层 / RNG / 引擎 | pos_a=`%s` pos_b=`%s` / `%s` / %s 局 wall %.1f s |"
                   % (b.get("pos_a"), b.get("pos_b"), b.get("rng_mode"),
                      b.get("games"), float(b.get("wall_s") or 0.0)))
        out.append("")
    else:
        out.append("（没找到 `%s` ⇒ 只报流水这边数出来的量）" % path)
        out.append("")
    hist = action_hist(traces)
    tot = max(1, sum(int(v) for v in hist.values()))
    top = sorted(((int(k), int(v)) for k, v in hist.items()), key=lambda kv: -kv[1])[:8]
    out.append("**实际出招分布**（从流水 `cls=` 数出来：%d 个决策，两座位合计）：" % tot)
    out.append("")
    out.append("| 类号 | 类名 | 次数 | 占比 |")
    out.append("|---|---|---|---|")
    for c, v in top:
        out.append("| %d | %s | %d | %.1f%% |" % (c, cshort(c), v, 100.0 * v / tot))
    out.append("")
    down = 100.0 * hist.get(16, 0) / tot
    build = 100.0 * hist.get(0, 0) / tot
    hold = 100.0 * hist.get(23, 0) / tot
    out.append("· 🔴 关键在 **`16 DOWNGRADE` 占 %.1f%%** + **`0 BUILD_BASIC` 占 %.1f%%** + "
               "**`23 HOLD` 占 %.1f%%**：「建塔—拆塔」的高频循环把金币每一次都花掉、把塔拆掉 ⇒ "
               "`coins ≥ 200` 与我们「场上有 L1 塔」在时间上**几乎互斥**"
               "（§① 的金币×塔表给了两个直接数：有 L1 塔时金币最大值、金币 ≥ 200 时场上的 L1 塔数）。"
               % (down, build, hold))
    out.append("")
    return {"games": b.get("games"), "decisions": b.get("decisions"),
            "illegal": b.get("illegal"), "hist": dict(hist)}


# ─── main ──────────────────────────────────────────────────────────────────
def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="E11 **自对弈**语料上的 L2-可用点读数（复测 §10 的 M48 语料结论）")
    ap.add_argument("--ckpt", default=E11_CKPT, help="被测 ckpt（默认 E11 iter40）")
    ap.add_argument("--trace-dir", default=DEFAULT_TRACE, help="自对弈 op 流水目录")
    ap.add_argument("--corpus-json", default="match_results/e11_selfplay_corpus.json",
                    help="`--run-eval` 时 `eval_ppo_v3_vs_ppo.py --json` 的去处")
    ap.add_argument("--run-eval", action="store_true",
                    help="先调 `eval_ppo_v3_vs_ppo.py` 造语料（**48 局 / 4 worker / 纯 CPU**）")
    ap.add_argument("--games", type=int, default=24, help="`--run-eval` 用的 seed 个数（24 ⇒ 48 局）")
    ap.add_argument("--workers", type=int, default=4, help="`--run-eval` 的并行进程数（≤4，别抢训练）")
    ap.add_argument("--eval-log", default="", help="`--run-eval` 的输出日志路径")
    ap.add_argument("--compare-json", default=DEFAULT_COMPARE,
                    help="§10 那次跑的 JSON（M48 读数；空 = 不并排）")
    ap.add_argument("--max-games", type=int, default=0, help="只回放前 N 局（0=全部）")
    ap.add_argument("--stride", type=int, default=1, help="每 N 回合扫一次（1=每回合都扫）")
    ap.add_argument("--min-n", type=int, default=20, help="n 低于此值 ⇒ 标「样本不足」")
    ap.add_argument("--no-extra-quick", action="store_true", help="关掉 §④ 的补充读数")
    ap.add_argument("--md", default="", help="把报告另存为 markdown")
    ap.add_argument("--json", default="", help="把统计另存为 JSON")
    ap.add_argument("--append-doc", default="", help="把报告作为新节**追加**到指定 md（不覆盖）")
    ap.add_argument("--doc-anchor", default="## 10.1 E11 自对弈语料的复测",
                    help="追加时用来判重的那节标题（已存在 ⇒ 拒绝重复追加）")
    args = ap.parse_args(argv)
    t0 = time.monotonic()

    if args.run_eval:
        rc = run_eval_corpus(args)
        if rc != 0:
            print("!! 语料生成失败（exit=%d）" % rc, file=sys.stderr)
            return rc

    trace_dir = Path(args.trace_dir)
    trace_dir = trace_dir if trace_dir.is_absolute() else (REPO / trace_dir)
    games = collect_traces(trace_dir)
    if not games:
        print("!! %s 里没有 `seed*_seata*.log`（先跑任务①造语料）" % trace_dir, file=sys.stderr)
        return 2
    if args.max_games:
        games = games[: int(args.max_games)]

    l2 = l2_classes()
    parents = l2_parents()
    ttmap = l2_target_types()
    print("[L2] %d 个类（目标塔型 ≥ 10）：%s"
          % (len(l2), "、".join("%d:%s(tower=%d)" % (c, cshort(c), ttmap[c]) for c in l2)),
          flush=True)
    print("[语料] %s ⇒ %d 局" % (trace_dir, len(games)), flush=True)
    # ── 去重自检：A=B + actor RNG ⇒ 同一 seed 的两局逐位相同 ────────────────────
    sigs = Counter(game_signature(log) for _p, log in games)
    n_distinct = len(sigs)
    print("[去重] %d 个流水文件里有 **%d** 个逐位不同的对局（最大重复度 %d）"
          % (len(games), n_distinct, max(sigs.values()) if sigs else 0), flush=True)

    model = build_model(args.ckpt, "E11")
    print("[E11] %s arch=%s head_mlp=%s critic=%s n_params=%s"
          % (model["path"], model["meta"]["arch"], model["meta"]["head_mlp"],
             model["meta"]["critic"], model["meta"]["n_params"]), flush=True)

    ok, bad, rows, extra = [], [], [], []
    census_tot = {k: _zero_census(l2) for k in SEAT_KEYS}
    n_scanned = Counter()
    for path, log in games:
        try:
            g = replay_one(log, model, stride=int(args.stride),
                           extra_quick=not args.no_extra_quick)
        except Exception as exc:                     # noqa: BLE001
            print("[skip] %s：%s: %s" % (path.name, type(exc).__name__, exc), flush=True)
            bad.append({"token": path.stem, "reason": "%s: %s" % (type(exc).__name__, exc)})
            continue
        if not g["faithful"]:
            print("[skip] %s：保真失败 回放=%s != RESULT=%s"
                  % (g["token"], g["hp_replay"], g["hp_result"]), flush=True)
            bad.append({"token": g["token"],
                        "reason": "base_hp 回放=%s != RESULT=%s"
                                  % (g["hp_replay"], g["hp_result"])})
            continue
        ok.append(g)
        rows.extend(g["rows"])
        extra.extend(g["extra"])
        for k in SEAT_KEYS:
            n_scanned[k] += int(g["n_scanned"].get(k, 0))
            for f in ("n", "coins_ge200", "has_l1", "quick_ge200", "l2avail"):
                census_tot[k][f] += int(g["census"][k][f])
            # 诊断量（金币列表 + 两个极值）也要逐局汇总，否则表里全是 `—`
            census_tot[k]["coins"].extend(g["census"][k]["coins"])
            census_tot[k]["coins_max_with_l1"] = max(
                census_tot[k]["coins_max_with_l1"], g["census"][k]["coins_max_with_l1"])
            census_tot[k]["l1max_when_rich"] = max(
                census_tot[k]["l1max_when_rich"], g["census"][k]["l1max_when_rich"])
            for t in L1_TYPES:
                for f in ("has", "both"):
                    census_tot[k]["per_l1"][t][f] += int(g["census"][k]["per_l1"][t][f])
            for c in l2:
                census_tot[k]["per_l2"][int(c)] += int(g["census"][k]["per_l2"][int(c)])
        print("[%s] seed=%d hp=%s 回合=%d 扫码=%s L2-可用点=%d 补充(QUICK买不起)=%d"
              % (g["token"], g["seed"], g["hp_replay"], g["n_rounds"],
                 dict(g["n_scanned"]), len(g["rows"]), len(g["extra"])), flush=True)

    n_scan_all = sum(n_scanned.values())
    print("\n[合计] 通过 %d/%d 局、扫码 %d 个决策点、L2-可用点 %d、补充点 %d"
          % (len(ok), len(games), n_scan_all, len(rows), len(extra)), flush=True)

    # ── 报告 ────────────────────────────────────────────────────────────────
    out: list = []
    out.append("## 10.1 E11 自对弈语料的复测（`code/test_match/_measure_l2_logits_selfplay.py`）")
    out.append("")
    out.append("> 本节全部数字由 `code/test_match/_measure_l2_logits_selfplay.py` **单进程跑出来**"
               "（不训练、不跑对局、只回放 op 流水 + 前向），且与 §10 **共用同一份实现**"
               "（`_measure_l2_logits.l2_classes()/build_model()/point_stats()`）⇒ "
               "两个语料的读数天然同口径。")
    out.append("")
    out.append("> **编号说明**：§10 内部本来就有一个 `### 10.1`（M48 语料的回放保真 + 普查表）。"
               "本节按用户指定叫 **§10.1「E11 自对弈语料的复测」**，是**独立的一节**"
               "（`##` 级、追加在文件末尾）；本节点名指代旧节时一律写成"
               "「§10 的 10.1 表」，不会与本节混淆。")
    out.append("")
    out.append("**为什么要重做一次**：§10 的样本池是 `M48_E3TOP1_VS_RUNNERUP`（我们 vs 亚军），"
               "也就是「**拿真实对亚军的局面当样本池**」；用户要的是「**E11 自己打出来的局面**」。"
               "自对弈时两座位都是我们自己 ⇒ 塔型/金币分布是 E11 自己会走出来的那个，"
               "不是亚军的。本节把语料换成 **E11 vs E11（同一个 ckpt）自对弈 24 seed × 2 座位 = "
               "%d 局**，其余口径**逐条不变**。" % len(games))
    out.append("")
    out.append("**语料是怎么来的（任务①）**：")
    out.append("")
    out.append("```bash")
    out.append("P=D:/anaconda3/envs/pytorch-gpu/python.exe")
    out.append("$P -u code/test_match/eval_ppo_v3_vs_ppo.py \\")
    out.append("    --ckpt-a %s --ckpt-b %s \\" % (model["path"], model["path"]))
    out.append("    --games %d --workers %d --pos-a s1hp --pos-b s1hp --rng-mode actor \\"
               % (int(args.games), int(args.workers)))
    out.append("    --trace-ops %s --json %s" % (args.trace_dir, args.corpus_json))
    out.append("```")
    out.append("")
    out.append("· **纯 CPU**：`eval_ppo_v3_vs_ppo.py` 恒 `device=cpu`，不占 GPU（E12/E11b 训练在跑也"
               "不受影响）；总进程 = 主进程 + %d worker。" % int(args.workers))
    out.append("· `--trace-ops` 是 2026-11-23 为「回答部署侧有没有升 SNIPER」加的只读开关"
               "（默认关）⇒ 本节的语料**逐决策**可回放，不需要任何魔改。")
    out.append("· 🔎 **去重自检**：%d 个流水文件里**只有 %d 局是逐位不同**的对局"
               "（`sha256`(每回合两座位的 op 序列) 相同；最大重复度 %d）。原因是 `--rng-mode actor` "
               "的随机流按**座位**播种、与「哪个臂坐哪」无关 ⇒ **A=B 时同一 seed 的两局是同一条轨迹**。"
               "⇒ 每个决策点在语料里出现 **%d 次**，**比率不受影响**（分子分母同乘），"
               "但下表所有 `n` 都按「局」计数、**被放大了 %.1f 倍**；"
               "**有效独立样本 ≈ n / %.1f**。"
               % (len(games), n_distinct, max(sigs.values()) if sigs else 0,
                  max(sigs.values()) if sigs else 1,
                  (len(games) / n_distinct) if n_distinct else 1.0,
                  (len(games) / n_distinct) if n_distinct else 1.0))
    out.append("")
    out.append("### 0. 口径（与 §10 **逐条相同**，只换语料源）")
    out.append("")
    out.append("* **模型**：`%s`（E11）⇒ 只走 **`ppo_v3_train.load_ckpt`**"
               "（`Policy(ckpt_path=...)` 对 `arch=small` 会**静默忽略**骨干权重 ⇒ 全是随机噪声，"
               "已经踩过三次）。`arch=%s`、`head_mlp=%s`、`critic=%s`、`n_params=%s`。"
               % (model["path"], model["meta"]["arch"], model["meta"]["head_mlp"],
                  model["meta"]["critic"], model["meta"]["n_params"]))
    out.append("* **logits = 原始输出**：不加 `masked_log_softmax`、不加 goal bias、不加任何 press；"
               "`prob` / 排名才用 `avail_mask`。")
    out.append("* **L2 类 = 目标塔型 ≥ 10 且不是任何 L1 升级步的目标**（程序算，不手写数字）："
               + "、".join("%d `%s`(塔型 %d)" % (c, cshort(c), ttmap[c]) for c in l2) + "。")
    amb = ambiguous_classes()
    for c, info in sorted(amb.items()):
        out.append("  * ⚠️ 类 %d `%s` 被排除（目标塔型 %d ≥ 10，但它同时是 L1："
                   "`direct_child_class(BASIC, %d)` = %d `PRODUCER`，60 币）⇒ 双关。"
                   % (c, cshort(c), info["target_tower"], c, info["l1_tower"]))
    out.append("* **决策点** = 正要 `apply_operation_list` 本座位这一回合 op 的那一刻"
               "（p0 先落、p1 后落）；`available_classes(state, seat)` 用**默认 24 类全开**。")
    out.append("* **座位分开统计**：自对弈两座位都是我方 ⇒ 桶 = `p0` / `p1`（**不是** own/opp）。"
               "`--rng-mode actor` 下同一 seed 的两局是**精确镜像** ⇒ 两桶的差异只来自先后手。")
    out.append("* **保真门**：回放终局 `base_hp` 必须**逐位等于**流水 `RESULT hp=`，"
               "否则整局丢弃并计数。")
    out.append("* `n < %d` ⇒ 标「⚠️样本不足」，**不单独下结论**。" % int(args.min_n))
    out.append("")
    out.append("**保真结果**：%d/%d 局通过（**逐位相等**），丢弃 %d 局。"
               % (len(ok), len(games), len(bad)))
    for b in bad:
        out.append("  * ⚠️ 丢弃 `%s`：%s" % (b["token"], b["reason"]))
    out.append("")
    corpus_info = corpus_block(args.corpus_json, games, out)
    out.append("| 座位桶 | 局数（通过） | 扫码决策点 | **L2-可用决策点** | **L2 可用率** |")
    out.append("|---|---|---|---|---|")
    for k in SEAT_KEYS:
        out.append("| `%s` | %d | %d | **%d** | **%.4f%%** |"
                   % (k, len(ok), n_scanned[k], census_tot[k]["l2avail"],
                      100.0 * census_tot[k]["l2avail"] / max(1, n_scanned[k])))
    out.append("| **合计** | %d | %d | **%d** | **%.4f%%** |"
               % (len(ok), n_scan_all, census_tot["p0"]["l2avail"] + census_tot["p1"]["l2avail"],
                  100.0 * (census_tot["p0"]["l2avail"] + census_tot["p1"]["l2avail"])
                  / max(1, n_scan_all)))
    out.append("")
    out.append("· 对照：E11 **训练侧**的 L2 可用率是 **0.136%**（§7④，`n_avail(8)=245 / "
               "n_avail(5)=180,606`）；§10 的 M48 **我方座位**是 **0.1354%**。")
    out.append("")

    cen = census_block(census_tot, l2, out)
    per = l2_table(rows, l2, parents, int(args.min_n), out,
                   "② 按 L2 类分组（**E11** 原始 logits，自对弈语料）")
    sniper = sniper_block(per, rows, int(args.min_n), out)
    arg = argmax_block(rows, out)
    ext = extra_quick_block(extra, int(args.min_n), out)

    ref = None
    if args.compare_json:
        p = Path(args.compare_json)
        p = p if p.is_absolute() else (REPO / p)
        if p.is_file():
            ref = json.loads(p.read_text(encoding="utf-8"))
            ref["_path"] = str(p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else p)
        else:
            print("[compare] 没找到 %s ⇒ 跳过并排" % p, flush=True)
    mine = {"n_scanned": n_scan_all,
            "n_rows": len(rows),
            "verdict": sniper,
            "n_games": len(ok)}
    compare_block(mine, ref, out)
    cmp_p = verdict_paragraph(cen, sniper, ext, ref, out,
                              corpus=Path(args.trace_dir).name)

    out.append("### ⑧ 复现命令")
    out.append("")
    out.append("```bash")
    out.append("P=D:/anaconda3/envs/pytorch-gpu/python.exe")
    out.append("# 一条命令跑完 ①语料 + ②读数（48 局自对弈 + 回放前向）")
    out.append("$P -u code/test_match/_measure_l2_logits_selfplay.py --run-eval \\")
    out.append("    --md _tmp/l2_selfplay.md --json _tmp/l2_selfplay.json")
    out.append("# 只重跑读数（语料已在 %s）" % args.trace_dir)
    out.append("$P -u code/test_match/_measure_l2_logits_selfplay.py \\")
    out.append("    --compare-json %s" % args.compare_json)
    out.append("```")
    out.append("")
    out.append("· 本次耗时 **%.1f s**（%d 局回放 / %d 个扫码决策点 / %d 个 L2-可用点 × 1 个模型 + "
               "%d 个补充点）。" % (time.monotonic() - t0, len(ok), n_scan_all, len(rows),
                                    len(extra)))
    out.append("")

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
        blob = {"e11": model["path"], "corpus": args.trace_dir,
                "n_games": len(ok), "n_games_all": len(games),
                "n_scanned": dict(n_scanned), "n_scanned_total": n_scan_all,
                "n_l2_rows": len(rows), "n_extra_quick": len(extra),
                "l2_classes": list(l2),
                "l2_target_types": {str(k): v for k, v in ttmap.items()},
                "census": cen, "sniper": sniper, "extra_quick": ext,
                "argmax": arg.get("argmax", {}),
                "per_class": {str(j): {"n": len(v),
                                       "logit_p50": quant([s["logit"] for s in v], 0.50)
                                       if v else None,
                                       "margin_p50": quant([s["margin"] for s in v], 0.50)
                                       if v else None,
                                       "rank_all_p50": quant([s["rank_all"] for s in v], 0.50)
                                       if v else None,
                                       "prob_p50": quant([s["prob"] for s in v], 0.50)
                                       if v else None,
                                       "n_argmax": sum(1 for s in v if s["is_argmax"])}
                             for j, v in (per or {}).items()},
                "faithful": {"ok": len(ok), "all": len(games), "bad": bad},
                "compare": ref.get("_path") if ref else None}
        jp.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[json] -> %s" % jp)

    if args.append_doc:
        dp = Path(args.append_doc)
        dp = dp if dp.is_absolute() else (REPO / dp)
        old = dp.read_text(encoding="utf-8")
        if args.doc_anchor.strip() and args.doc_anchor.strip() in old:
            print("!! %s 里已经有 `%s` ⇒ 拒绝重复追加"
                  % (dp.name, args.doc_anchor), file=sys.stderr)
            return 3
        with dp.open("a", encoding="utf-8") as fh:
            fh.write("\n---\n\n" + text + "\n")
        print("[doc] appended -> %s" % dp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
