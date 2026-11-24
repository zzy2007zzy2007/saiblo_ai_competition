#!/usr/bin/env python3
"""测量：「要加多少 logits 才能让 argmax 真的翻转」+「类头先验的实测标定」（纯离线）。

回答 E11（手工前置偏置，见 `docs/plan_goal_conditioned_exploration_20261123.md`）的三件事：

① 现役先验本身偏好哪些类：读类头最后一层的 bias 向量（24 维），外加在真实决策点上实测的
   logits 均值/分位数（bias 只是一部分，先验偏好 = bias + W·x 的平均效果）。
② 每个目标类要 +多少 logits 才能让 argmax 翻转：在真实对局的真实决策点上，对目标类 j 只取
   它在 available_classes 里的那些点，量
       margin_j(s) = max_{k in av, k != j} (logits_k + press_k) - logits_j
   => margin 的 p50/p90/p99 就是「要 +多少才能翻转 50%/90%/99% 的可做决策」
   （给 j 加 b 后 margin 变成 margin-b，翻转 <=> b > margin，所以分位数直接就是所需 b）。
   另报 P(margin <= 0) = 现役本来就选它（不需要加）。
③ 给文档 §2.5 的全类手工表定归一化：1.0 权重单位 = U logits，U 由实测 margin 的分位数给出。

口径与纪律
----------
* 纯离线：只读日志/回放 + 前向，不训练、不跑对局、不写仓库内任何既有文件；
* 单进程、单线程（torch.set_num_threads(1)）—— CPU 上可能有训练在跑；
* 保真：一局回放的终局 base_hp 必须 == 日志/回放里的终局 hp，不过就整局丢弃并计数，
  绝不拿「差不多」的局面凑样本（宁可 n 小，不要脏数据）；
* 每类 n 都报；n < --min-n（默认 30）=> 标「样本不足，不结论」，且不参与归一化单位 U 的估计；
* available_classes 用默认 24 类全开（不设 AZAI_PPO_V3_MACRO/BAN/CLASSES）：问的是「若这类可用，
  要加多少才翻」，所以可用性取最宽口径。

为什么必须用 load_ckpt 而不是 Policy(ckpt_path=...)
--------------------------------------------------
Policy(ckpt_path=...) 对 arch="small" 会静默忽略 ckpt 里的骨干权重（只热启类头 bias，见
ppo_v3.Policy.__init__ 里那句「arch=small 从零训 => 忽略 ckpt_path 的骨干权重」）。E8b/E9 都是
arch=small 的从零训练臂 => 那样载入会得到随机骨干，量出来的 logits 全是噪声。本脚本只走
ppo_v3_train.load_ckpt（按 spec 重建 + strict=True 读权重）。

日志编码（本仓已知坑）
----------------------
match_results/ladder_logs/M48_*/*.log 里的中文是双重编码（按 UTF-8 读出来是乱码而不是「原文」）
=> 本脚本的解析完全不依赖中文字面量：只认 ASCII 的 [round N] pX(、OperationType.X: n、
RESULT seed=... 这些 token。（_diag_ppo_argmax_vs_exec.py 那种「原文=」正则会在这批日志上一条都
匹配不到，所以没有直接复用它。）

用法
----
    python code/test_match/_measure_goal_bias_margin.py                    # 默认：M48 的 16 局
    python code/test_match/_measure_goal_bias_margin.py --max-games 2      # 冒烟
    python code/test_match/_measure_goal_bias_margin.py --source replay    # 换数据源（自对弈回放）
    python code/test_match/_measure_goal_bias_margin.py --seats both       # 加宽口径（两座位都测）
    python code/test_match/_measure_goal_bias_margin.py --md x.md --json x.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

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

#: λ=0 干净基线（现役先验）
DEFAULT_CKPT = "training_history/ppo_v3_e8b_scratch_control/iter0040.pt"
#: 偏置版（任务 ① 的对照）
DEFAULT_REF_CKPT = "training_history/ppo_v3_e9_scratch_share25/iter0040.pt"
DEFAULT_TAG = "M48_E3TOP1_VS_RUNNERUP"
DEFAULT_REPLAYS = "training_history/collect_ent_1024/replays"
#: 任务 ② 点名的 13 个目标类（1/5/9 = L1 层，同时是 8/2/6/10 的父类）
DEFAULT_TARGETS = "1,5,9,8,2,6,10,17,18,19,20,21,22"
#: 「最大竞争者」：压这几个（其余不动）时目标类还需多少
DEFAULT_PRESS = "0,16,17"
DEFAULT_PRESS_VAL = -2.0
#: 手工表里 LIGHTNING 给 -0.4~0.6 => 这里再给一行「按 U 的 0.4 倍压」的对照
PRESS_U_FRAC = 0.4
OUR_LABEL_HINTS = ("az_bridge_ai_ppo_e3", "ppo_e3")
OUTSIDE_HINTS = ("runnerup", "lure", "rule", "random")

HOLD_CLS, BUILD_CLS, DOWN_CLS, LIGHT_CLS = 23, 0, 16, 17
SUPER = (17, 18, 19, 20)
#: L2 升级 -> 其父类（塔型树：BASIC->HEAVY/QUICK/MORTAR/PRODUCER；QUICK->QUICK_PLUS/DOUBLE/SNIPER）
L2_PARENT = {8: 5, 2: 1, 6: 5, 10: 9}
L1_CLS = (1, 5, 9, 13)
L23_CLS = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
BASE_UP = (21, 22)
SLUG = {1: "UP_HEAVY", 5: "UP_QUICK", 9: "UP_MORTAR", 8: "UP_SNIPER", 2: "UP_HEAVY_PLUS",
        6: "UP_QUICK_PLUS", 10: "UP_MORTAR_PLUS", 17: "LIGHTNING", 18: "EMP",
        19: "DEFLECTOR", 20: "EVASION", 21: "UP_BASE_SPEED", 22: "UP_BASE_ANT"}

# ─── 日志解析（只用 ASCII token，见模块 docstring 的编码坑） ──────────────────
RE_HEAD = re.compile(r"^\s*\[round (\d+)\] p([01])\(")
RE_OP = re.compile(r"op_type=<OperationType\.([A-Z_]+): (\d+)>, arg0=(-?\d+), arg1=(-?\d+)")


def parse_result_line(line: str) -> dict:
    out: dict = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def parse_m48_log(path: Path) -> dict:
    """一份 match_via_sdk 对局日志 => {seed, base_hp, labels, ops_by_round}。"""
    txt = path.read_text(encoding="utf-8", errors="replace")
    res: dict | None = None
    by_round: dict = defaultdict(lambda: {0: [], 1: []})
    for ln in txt.splitlines():
        if ln.strip().startswith("RESULT "):
            res = parse_result_line(ln)
            continue
        m = RE_HEAD.match(ln)
        if not m:
            continue
        rnd, seat = int(m.group(1)), int(m.group(2))
        by_round[rnd][seat] = [(int(t), int(a0), int(a1)) for _n, t, a0, a1 in RE_OP.findall(ln)]
    if res is None:
        raise ValueError("没有 RESULT 行")
    return {"token": path.stem, "seed": int(res["seed"]),
            "base_hp": tuple(int(x) for x in res["base_hp"].split(",")),
            "labels": (str(res.get("p0", "")), str(res.get("p1", ""))),
            "winner": str(res.get("winner", "?")),
            "ops_by_round": {r: v for r, v in by_round.items()}}


def parse_replay_json(path: Path) -> dict:
    """collect_ent_frames_selfplay 的 replay => 与日志同一种「局」结构。"""
    blob = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    by_round: dict = defaultdict(lambda: {0: [], 1: []})
    for st in blob.get("steps", []):
        rnd = int(st["round"])
        by_round[rnd][0] = [tuple(int(v) for v in o) for o in (st.get("op0") or [])]
        by_round[rnd][1] = [tuple(int(v) for v in o) for o in (st.get("op1") or [])]
    r = blob.get("result") or {}
    return {"token": path.stem, "seed": int(blob["seed"]),
            "base_hp": tuple(int(x) for x in r.get("hp", (-1, -1))),
            "labels": ("selfplay_a", "selfplay_b"),      # 自对弈：两个座位都是我方策略
            "winner": str(r.get("winner", "?")),
            "ops_by_round": {k: v for k, v in by_round.items()}}


def our_seats_of(log: dict) -> list:
    """RESULT p0=<label> p1=<label> 判「我方」座位；自对弈（两侧都不是外部 AI）=> 两座位都算。"""
    hits = [s for s in (0, 1) if any(h in log["labels"][s] for h in OUR_LABEL_HINTS)]
    if hits:
        return hits
    if all(not any(h in lab.lower() for h in OUTSIDE_HINTS) for lab in log["labels"]):
        return [0, 1]
    return []


def make_op(t: int, a0: int, a1: int):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    return Operation(OperationType(int(t)), int(a0), int(a1))


# ─── 策略载入 / 前向 ───────────────────────────────────────────────────────
def build_policy(ckpt: str) -> dict:
    """load_ckpt 唯一入口（绝不用 Policy(ckpt_path=...)，见模块 docstring）。"""
    import numpy as np
    import torch

    from my_ai.az_intent.ppo_v3_collect import default_feat, policy_spec, policy_stats_dim
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    torch.set_num_threads(1)
    path = Path(ckpt)
    path = path if path.is_absolute() else (REPO / path)
    if not path.is_file():
        raise FileNotFoundError("ckpt 不存在：" + str(path))
    pol, meta = load_ckpt(path, device="cpu")
    pol.eval()
    spec = policy_spec(pol, ckpt_path=None)
    macro = tuple(int(c) for c in spec["macro"])
    try:
        rel = path.relative_to(REPO).as_posix()
    except ValueError:
        rel = str(path)
    return {"path": rel, "pol": pol, "meta": meta, "feat": default_feat(), "macro": macro,
            "stats_dim": int(policy_stats_dim(pol)), "torch": torch, "np": np}


def logits_of(pk: dict, state: Any, player: int) -> Any:
    """(M,) float32 logits —— 不加 mask（margin 要的就是原始 logits 的差）。"""
    np, torch = pk["np"], pk["torch"]
    obs = pk["feat"].encode_observation(state, int(player), np.zeros(96))
    b = np.asarray(obs["board"], dtype=np.float32)
    s = np.asarray(obs["stats"], dtype=np.float32)
    if s.shape[0] != pk["stats_dim"]:
        raise RuntimeError("obs stats 维度 %d 与策略期望的 %d 不符" % (s.shape[0], pk["stats_dim"]))
    with torch.no_grad():
        lg = pk["pol"]({"board": torch.from_numpy(b).unsqueeze(0),
                        "stats": torch.from_numpy(s).unsqueeze(0)})
    return lg.view(-1).detach().cpu().numpy().astype(np.float32)


# ─── 任务 ①：类头最后一层 bias ─────────────────────────────────────────────
def head_bias_report(pk: dict) -> dict:
    """最后一层的 bias：class_head.bias（线性项）+ class_head_mlp.fc2.bias（残差支路输出层）。"""
    np = pk["np"]
    pol = pk["pol"]
    b_lin = np.asarray(pol.class_head.bias.detach().cpu().numpy(), dtype=np.float64)
    b_res = None
    if getattr(pol, "class_head_mlp", None) is not None:
        b_res = np.asarray(pol.class_head_mlp.fc2.bias.detach().cpu().numpy(), dtype=np.float64)
    eff = b_lin.copy() if b_res is None else (b_lin + b_res)
    w = np.asarray(pol.class_head.weight.detach().cpu().numpy(), dtype=np.float64)
    return {"b_lin": b_lin, "b_res": b_res, "b_eff": eff,
            "w_row_norm": np.linalg.norm(w, axis=1),
            "n_zero_bias": int(np.sum(eff == 0.0)),
            "head_mlp": int(getattr(pol, "head_mlp", 0) or 0),
            "b_lin_eq_b_res": (None if b_res is None else bool(np.array_equal(b_lin, b_res)))}


# ─── 回放（保真门） ────────────────────────────────────────────────────────
def replay_game(log: dict, pk: dict, measure_seats: Sequence[int], stride: int) -> dict:
    """回放一局，在每个测量座位的每个决策点记 (av 的类号, logits, coins, 塔型)。

    * 决策点 = 正要 apply 本座位这一回合的 op 的那一刻（与 match_via_sdk 同序：
      p0 先落、p1 后落 => p1 的决策点在 p0 的 op 之后）；
    * av 用该 ckpt 的 macro 判定（默认 24 类恒等）。
    """
    from my_ai.az_intent.ppo_v3_collect import make_facade
    from my_ai.az_intent.ppo_v3_pos import available_classes, reset_tower_ages

    macro = pk["macro"]
    st = make_facade(int(log["seed"]), what="replay")
    reset_tower_ages()
    seats = set(int(s) for s in measure_seats)

    rows: list = []
    n_round = 0
    for rnd in sorted(log["ops_by_round"]):
        if bool(st.terminal):
            break
        n_round += 1
        for side in (0, 1):
            ops = log["ops_by_round"][rnd].get(side, [])
            if side in seats and (stride <= 1 or rnd % stride == 0):
                av = [int(c) for _m, c in available_classes(st, int(side), macro=macro)]
                if av:
                    rows.append({"round": rnd, "seat": int(side), "av": av,
                                 "coins": int(st.coins[int(side)]),
                                 "tower_types": tuple(sorted(int(t.tower_type)
                                                             for t in st.towers_of(int(side)))),
                                 "logits": logits_of(pk, st, int(side))})
            st.apply_operation_list(side, [make_op(*o) for o in ops])
        st.advance_round()

    hp = tuple(int(b.hp) for b in st.bases)
    return {"token": log["token"], "seed": int(log["seed"]), "hp_replay": hp,
            "hp_result": tuple(log["base_hp"]), "faithful": hp == tuple(log["base_hp"]),
            "n_rounds": n_round, "rows": rows}


# ─── 统计 ──────────────────────────────────────────────────────────────────
def quant(x: Any, q: float) -> float:
    """线性插值分位数（numpy 口径）；空数组 => nan。"""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    return float(np.quantile(x, q)) if x.size else float("nan")


def frac_le(x: Any, b: float) -> float:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    return float(np.mean(x <= b)) if x.size else float("nan")


def press_vec(n: int, press_cls: Iterable[int], val: float) -> Any:
    import numpy as np

    p = np.zeros(n, dtype=np.float32)
    for c in press_cls:
        if 0 <= int(c) < n:
            p[int(c)] = float(val)
    return p


def margins_for(L: Any, M: Any, j: int, press: Any) -> tuple:
    """(margin_j 向量, 每点的最大竞争者类号)；只在 j 可用的点上返回。

    定义：margin_j = max_{k in av, k != j}(logits_k + press_k) - logits_j；
    press[j] 由调用方置 0（目标是「被抬」的那类，不参与压）。
    """
    import numpy as np

    A = L + press[None, :]
    Am = np.where(M, A, -np.inf)
    i1 = Am.argmax(axis=1)
    n = Am.shape[0]
    ar = np.arange(n)
    v1 = Am[ar, i1]
    A2 = Am.copy()
    A2[ar, i1] = -np.inf
    v2 = A2.max(axis=1)
    vmax = np.where(i1 == int(j), v2, v1)          # 除 j 之外的最大竞争者
    sel = M[:, int(j)]
    return vmax[sel] - A[sel, int(j)], i1[sel]


def build_arrays(rows: Sequence[dict]) -> tuple:
    """逐决策记录 => (n, M) 的 logits 矩阵 + (n, M) 可用 mask。"""
    import numpy as np

    L = np.stack([r["logits"] for r in rows]).astype(np.float32)
    M = np.zeros(L.shape, dtype=bool)
    for i, r in enumerate(rows):
        for c in r["av"]:
            M[i, int(c)] = True
    return L, M


# ─── 报告片段 ──────────────────────────────────────────────────────────────
def cshort(c: int) -> str:
    from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT

    return CLASS_SHORT.get(int(c), "?")


def clsname(c: int) -> str:
    return "%d:%s" % (int(c), cshort(c))


def bias_table(pk: dict, rep: dict, out: list, title: str) -> None:
    np, macro = pk["np"], pk["macro"]
    eff = rep["b_eff"]
    order = sorted(range(len(eff)), key=lambda i: -eff[i])
    macro_id = {int(c): i for i, c in enumerate(macro)}
    out.append("### " + title)
    out.append("")
    out.append("· ckpt = `%s`；`arch=%s`、`head_mlp=%d`、`critic=%s`、`n_params=%s`、macro = %s"
               % (pk["path"], pk["meta"]["arch"], rep["head_mlp"], pk["meta"]["critic"],
                  pk["meta"]["n_params"],
                  "恒等 0..23" if list(macro) == list(range(len(macro))) else str(list(macro))))
    if rep["b_res"] is not None:
        eq = "**逐位相同**" if rep["b_lin_eq_b_res"] else "**不同**"
        out.append("· 最后一层有**两条并联路径**：`class_head.bias`（线性项）+ "
                   "`class_head_mlp.fc2.bias`（残差支路输出层）=> 静态偏置 = 两者之和；实测两者 %s"
                   % eq)
        if rep["b_lin_eq_b_res"]:
            out.append("  * 为什么相等：`logits = W_lin·x + b_lin + W2·relu(W1·x+b1) + b2` => "
                       "`dL/db_lin` 与 `dL/db2` **逐位相同**，初值又都是 0 => Adam 永远给同样的更新 "
                       "=> 实测果然逐位相等（=> 静态偏置 = 2×b_lin）")
    out.append("· bias **恰好 = 0.0 的类：%d/24**（= 该类在训练里**从没进过 `available_classes`** "
               "=> 它那一整行的梯度精确为 0，bias 停在初值 0、W_lin 行停在 `N(0,0.01)` 的随机初值）"
               % rep["n_zero_bias"])
    out.append("")
    out.append("| 类号 | 类名 | b_lin | b_res | **静态 bias = b_lin+b_res** | ‖W_lin 行‖ |")
    out.append("|---|---|---|---|---|---|")
    for i, c in enumerate(macro):
        c = int(c)
        bres = "—" if rep["b_res"] is None else ("%+.6f" % rep["b_res"][i])
        out.append("| %d | %s | %+.6f | %s | **%+.6f** | %.4f |"
                   % (c, cshort(c), rep["b_lin"][i], bres, eff[i], rep["w_row_norm"][i]))
    out.append("")
    out.append("· **top-3 最大**：" + "、".join("%s %+.4f" % (clsname(macro[i]), eff[i])
                                             for i in order[:3]))
    out.append("· **top-3 最小**：" + "、".join("%s %+.4f" % (clsname(macro[i]), eff[i])
                                             for i in order[-3:][::-1]))
    out.append("")
    groups = [("HOLD(23)", [HOLD_CLS]), ("BUILD(0)", [BUILD_CLS]), ("DOWNGRADE(16)", [DOWN_CLS]),
              ("L1 升级(1,5,9,13)", list(L1_CLS)),
              ("L2/L3 升级(2,3,4,6,7,8,10,11,12,14,15)", list(L23_CLS)),
              ("超武(17,18,19,20)", list(SUPER)), ("基地升级(21,22)", list(BASE_UP))]
    out.append("| 语义分组 | 类数 | 静态 bias 均值 | 备注 |")
    out.append("|---|---|---|---|")
    for g, cs in groups:
        vals = [eff[macro_id[c]] for c in cs if c in macro_id]
        note = "全 0.0 => 这一整组在训练里**从未可用**" if all(v == 0.0 for v in vals) else ""
        out.append("| %s | %d | %+.6f | %s |" % (g, len(vals), float(np.mean(vals)), note))
    out.append("")


def measured_prior_table(L: Any, M: Any, macro: Sequence[int], out: list, title: str,
                         n_ours: int) -> None:
    """真实决策点上的 logits 实测分布（bias 之外的先验偏好全貌）。"""
    import numpy as np

    n = L.shape[0]
    avail = M.sum(axis=0)
    Am = np.where(M, L, -np.inf)
    i1 = Am.argmax(axis=1)
    argmax_cnt = Counter(int(c) for c in i1)
    out.append("### " + title)
    out.append("")
    out.append("n = **%d** 个真实决策点（其中被测座位 %d 个）。`可用率` = 该类在这些点里进 "
               "`available_classes` 的比例；`logits 均值` 在**全部点**上取（不过滤可用性 => "
               "才是「先验给的分」）" % (n, n_ours))
    out.append("")
    out.append("| 类号 | 类名 | 可用率 | logits 均值 | p10 | p90 | 当 argmax 的比例 |")
    out.append("|---|---|---|---|---|---|---|")
    order = sorted(range(len(macro)), key=lambda i: -float(np.mean(L[:, i])))
    for i in order:
        c = int(macro[i])
        out.append("| %d | %s | %6.1f%% | %+.4f | %+.4f | %+.4f | %6.1f%% |"
                   % (c, cshort(c), 100.0 * avail[i] / max(1, n), float(np.mean(L[:, i])),
                      quant(L[:, i], 0.10), quant(L[:, i], 0.90),
                      100.0 * argmax_cnt.get(c, 0) / max(1, n)))
    out.append("")
    allv = L[M] if bool(M.any()) else L
    out.append("· 合法类 logits 的整体量级：mean=%+.4f、std=%.4f、p1=%+.4f、p99=%+.4f、极差=%.4f"
               % (float(np.mean(allv)), float(np.std(allv)), quant(allv, 0.01),
                  quant(allv, 0.99), float(np.max(allv) - np.min(allv))))
    out.append("")


def funds_table(rows: Sequence[dict], sel_mask: Any, out: list) -> dict:
    """「钱墙」：L2/L3 升级要 200 币 => 「目标类可不可用」首先是「有钱 + 有 L1 塔」。"""
    import numpy as np

    coins = np.array([int(r.get("coins", -1)) for r in rows], dtype=np.int64)
    sel = np.asarray(sel_mask, dtype=bool) & (coins >= 0)
    c = coins[sel]
    out.append("### 「钱墙」：决策点的金币分布（L2/L3 升级的硬门槛）")
    out.append("")
    if not c.size:
        out.append("（没有金币记录 => 未测）")
        out.append("")
        return {}
    out.append("· 金币分位数：p10=%d、p50=%d、p90=%d、p99=%d、max=%d"
               % (quant(c, 0.10), quant(c, 0.50), quant(c, 0.90), quant(c, 0.99), int(c.max())))
    out.append("· 单次花费门槛：coins >= 90（闪电一次）= %d（%.2f%%）；coins >= 200（L2/L3 升级）"
               "= %d（%.2f%%）" % (int((c >= 90).sum()), 100.0 * float((c >= 90).mean()),
                                  int((c >= 200).sum()), 100.0 * float((c >= 200).mean())))
    #: L2/L3 升级要求场上**已经有** L1 塔（HEAVY=1 / QUICK=2 / MORTAR=3 的 tower_type）
    has_l1 = np.array([any(int(t) in (1, 2, 3) for t in r.get("tower_types", ())) for r in rows],
                      dtype=bool)[sel]
    both = has_l1 & (c >= 200)
    out.append("")
    out.append("| 门槛 | 决策数 | 占比 | 含义 |")
    out.append("|---|---|---|---|")
    out.append("| 场上已有 L1 塔（HEAVY/QUICK/MORTAR） | %d | %.2f%% | L2 的**第一级**门槛"
               "（要先花一次把 BASIC 升成 L1） |"
               % (int(has_l1.sum()), 100.0 * float(has_l1.mean())))
    out.append("| coins >= 200 | %d | %.2f%% | L2 的**第二级**门槛 |"
               % (int((c >= 200).sum()), 100.0 * float((c >= 200).mean())))
    out.append("| **两级同时满足** | **%d** | **%.2f%%** | = 2/6/8/10 「可做」的真实上界 |"
               % (int(both.sum()), 100.0 * float(both.mean())))
    out.append("")
    return {"n": int(c.size), "ge90": int((c >= 90).sum()), "ge200": int((c >= 200).sum()),
            "has_l1": int(has_l1.sum()), "ge200_and_l1": int(both.sum())}


def margin_table(L: Any, M: Any, macro: Sequence[int], targets: Sequence[int], min_n: int,
                 press_cls: Sequence[int], press_val: float, seat_mask: Any,
                 out: list) -> tuple:
    """任务 ②：每目标类的 margin 分位数 + 翻转所需偏置（三种压法）。返回 (res, U, ok)。"""
    import numpy as np

    n_cls = len(macro)
    macro_id = {int(c): i for i, c in enumerate(macro)}
    zero = press_vec(n_cls, (), 0.0)

    # ── 第一遍：无压 margin（U 也要用它算，所以先全算出来） ──────────────────
    m0s: dict = {}
    blocks: dict = {}
    tset = set(int(j) for j in targets)
    #: HOLD / DOWNGRADE / LIGHTNING 不在「目标」里，但手工表要靠它们的实测 hit 定权重
    #: => 一起量（不单独成行）
    for j in list(tset) + [c for c in (HOLD_CLS, DOWN_CLS, LIGHT_CLS) if c not in tset]:
        j = int(j)
        if j not in macro_id:
            continue
        m0s[j], blocks[j] = margins_for(L, M, j, zero)
    ok = [j for j in m0s if j in tset and m0s[j].size >= int(min_n)]
    U = float(np.median([quant(m0s[j], 0.90) for j in ok])) if ok else None
    #: 用 U 的 PRESS_U_FRAC 倍去压 0/16/17（手工表里 LIGHTNING -0.4~0.6 => 取 0.4 做对照）
    press_u = (-PRESS_U_FRAC * U) if (U is not None and U > 0) else 0.0
    scen = [("无压", zero, "none"),
            ("压 %s 各 %+.1f logits" % ("/".join(str(c) for c in press_cls), press_val),
             press_vec(n_cls, press_cls, press_val), "press2"),
            ("压 %s 各 %+.2f logits（= -%.1f·U）"
             % ("/".join(str(c) for c in press_cls), press_u, PRESS_U_FRAC),
             press_vec(n_cls, press_cls, press_u), "pressU")]
    res: dict = {"n_points": int(L.shape[0]), "scenarios": [s[0] for s in scen],
                 "per_class": {}, "_margins": {}}

    out.append("## §3 任务 ②：翻转所需偏置（逐目标类）")
    out.append("")
    out.append("在 **%d** 个真实决策点上量 `margin_j = max_{k in av, k != j}(logits_k+press_k) - "
               "logits_j`。给 j 加 b => margin 变成 margin-b => **翻转 <=> b > margin**，所以下面的 "
               "p50/p90/p99 **就是**让 50%%/90%%/99%% 的可做决策翻转所需的 +b（logits 单位）。"
               % L.shape[0])
    out.append("")
    out.append("| 目标类 | n（可用决策） | n（被测座位） | P(margin≤0) 现役已选它 | margin p50 "
               "| p90 | p99 | max | 需 +b 翻 50% | 90% | 99% | 最大竞争者（占比） |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    row_txt: dict = {}
    for j in sorted(m0s):
        ij = macro_id[j]
        m0, block = m0s[j], blocks[j]
        n_seat = int(np.sum(M[:, ij] & seat_mask))
        bc = Counter(int(c) for c in block)
        blocky = "、".join("%s×%d" % (cshort(c), k) for c, k in bc.most_common(3)) or "—"
        d = {"n": int(m0.size), "n_seat": n_seat,
             "quant": {"p50": quant(m0, 0.50), "p90": quant(m0, 0.90), "p99": quant(m0, 0.99),
                       "max": (float(np.max(m0)) if m0.size else float("nan")),
                       "min": (float(np.min(m0)) if m0.size else float("nan")),
                       "mean": (float(np.mean(m0)) if m0.size else float("nan")),
                       "le0": (float(np.mean(m0 <= 0.0)) if m0.size else float("nan"))},
             "blockers": [(int(c), int(k)) for c, k in bc.most_common(5)],
             "insufficient": bool(m0.size < int(min_n))}
        for _nm, pv, key in scen[1:]:
            pv2 = pv.copy()
            pv2[ij] = 0.0                       # 目标类自己不被压（j=17 时尤其重要）
            mq, _ = margins_for(L, M, j, pv2)
            d[key] = {"p50": quant(mq, 0.50), "p90": quant(mq, 0.90), "p99": quant(mq, 0.99),
                      "le0": (float(np.mean(mq <= 0.0)) if mq.size else float("nan")),
                      "n": int(mq.size)}
        res["per_class"][str(j)] = d
        res["_margins"][str(j)] = m0
        if j in tset:                            # HOLD/DOWN/LIGHT 只用来定权重，不单独成行
            flag = "" if not d["insufficient"] else " ⚠️样本不足"
            row_txt[j] = ("| **%s** | %d%s | %d | %.4f | %.3f | %.3f | %.3f | %.3f | **%.2f** "
                          "| **%.2f** | %.2f | %s |"
                          % (clsname(j), d["n"], flag, n_seat, d["quant"]["le0"],
                             d["quant"]["p50"], d["quant"]["p90"], d["quant"]["p99"],
                             d["quant"]["max"], d["quant"]["p50"], d["quant"]["p90"],
                             d["quant"]["p99"], blocky))
    for j in targets:
        if int(j) in row_txt:
            out.append(row_txt[int(j)])
    out.append("")
    out.append("### 再加一行：把「最大竞争者」压下去之后，目标类还需要多少 +logits")
    out.append("")
    hdr = "| 目标类 | n | 无压 p50 / p90 | 无压翻 90% |"
    sep = "|---|---|---|---|"
    for nm, _pv, _k in scen[1:]:
        hdr += " %s：p50 / p90 |" % nm
        sep += "---|---|"
    out.append(hdr)
    out.append(sep)
    for j in targets:
        j = int(j)
        per = res["per_class"].get(str(j))
        if per is None:
            continue
        line = ("| **%s** | %d | %.2f / %.2f | %.2f |"
                % (clsname(j), per["n"], per["quant"]["p50"], per["quant"]["p90"],
                   per["quant"]["p90"]))
        for _nm, _pv, key in scen[1:]:
            dd = per.get(key, {})
            line += " %.2f / %.2f |" % (dd.get("p50", float("nan")),
                                        dd.get("p90", float("nan")))
        out.append(line)
    out.append("")
    return res, U, ok


def normalized_unit(res: dict, U, ok: Sequence[int], min_n: int, out: list) -> dict:
    """§4：U = 结论级目标的 margin_p90 中位数 => 1.0 权重单位 = U logits。"""
    per = res["per_class"]
    out.append("## §4 归一化：1.0 权重单位 = 多少 logits")
    out.append("")
    if U is None or not ok:
        out.append("· 没有 n >= %d 的目标类 => 无法定归一化单位 U，本节**未测**" % min_n)
        out.append("")
        return {"U": None, "targets_ok": [], "p90": {}}
    p90 = [per[str(j)]["quant"]["p90"] for j in ok]
    out.append("· **U = median over 结论级目标（n>=%d）的 margin_p90 = %.3f logits**" % (min_n, U))
    out.append("  * => 手工表里「目标类 +1.0」= 给目标类加 **%.3f logits**（≈ 让该目标类 90%% 的可做"
               "决策都翻到它）" % U)
    out.append("· `margin_p90` 的逐类范围 [%.3f, %.3f]、中位 %.3f" % (min(p90), max(p90), U))
    out.append("")
    out.append("对照计划 §2.2 里写的「目标类与前置类 +2~+4 logits」，实测能翻多少：")
    out.append("")
    out.append("| 目标类 | n | margin p90 | +2 logits 能翻 | +4 logits 能翻 | p90/U |")
    out.append("|---|---|---|---|---|---|")
    for j in ok:
        d = per[str(j)]
        mg = res["_margins"][str(j)]
        out.append("| **%s** | %d | %.3f | %.1f%% | %.1f%% | %.2f |"
                   % (clsname(j), d["n"], d["quant"]["p90"],
                      100.0 * frac_le(mg, 2.0), 100.0 * frac_le(mg, 4.0),
                      d["quant"]["p90"] / U))
    out.append("")
    for j in sorted(int(x) for x in per if int(x) not in ok):
        d = per[str(j)]
        if d["n"] >= int(min_n):
            continue                     # HOLD/DOWN 这类「辅助测点」不参与结论，也不报警
        out.append("· ⚠️ %s：n = %d < %d => **样本不足，不结论**（p90 记 %.3f 仅供参考）"
                   % (clsname(j), d["n"], min_n, d["quant"]["p90"]))
    out.append("")
    return {"U": U, "targets_ok": list(ok),
            "p90": {str(j): per[str(j)]["quant"]["p90"] for j in ok}}


def manual_table(res: dict, U: float, targets: Sequence[int], min_n: int, out: list) -> dict:
    """§2.5 全类手工表：每目标一列权重，幅度由实测 margin 归一化。

    规则（全部可复算，不看人的感觉）：
      * 目标 = +1.0（= +U logits）；
      * 父类 = 0.8 + 0.2·(1 - hit_parent)，hit_parent = P(margin_parent <= 0)
        => 现役**本来就常选父类**（hit 高）就少给，很少选就顶到 1.0（得先把它做出来）；
      * HOLD = 0.8 - 0.3·hit_hold（HOLD 本来就常赢 => 再推只会「干等」，计划 §5 风险 ③）；
      * DOWN(16) = -(0.6 + 0.2·block16)，block16 = 该目标决策点上 16 当 argmax 的占比；
      * LIGHTNING(17) = -(0.4 + 0.2·block17)（目标本身是 17 时改成 +1.0）；
      * 其余 = 0。
    n = 0（该类一次都不可用 => margin 未测）时，DOWN/LIGHT 的权重借用**父类**的实测 block 占比。
    """
    per = res["per_class"]

    def bp(j: int):
        d = per.get(str(int(j)))
        return d if (d and d["n"] > 0) else None

    def block_frac(j: int, c: int) -> float:
        d = per.get(str(int(j)))
        if not d or not d["n"]:
            return 0.0
        for cc, k in d.get("blockers", []):
            if int(cc) == int(c):
                return k / d["n"]
        return 0.0

    holds = bp(HOLD_CLS)
    hit_hold = holds["quant"]["le0"] if holds else float("nan")
    if hit_hold != hit_hold:
        hit_hold = 0.5
    w_hold = round(min(0.8, max(0.5, 0.8 - 0.3 * hit_hold)), 1)

    out.append("## §5 全类手工表（§2.5 的权重列，按实测归一化）")
    out.append("")
    out.append("**1.0 单位 = U = %.3f logits**（= 结论级目标 margin_p90 的中位数，见 §4）。"
               "`HOLD(23)` 的实测 hit = P(margin<=0) = %.4f => HOLD 权重 = 0.8 - 0.3·hit = **%+.1f**。"
               % (U, hit_hold, w_hold))
    out.append("")
    out.append("| 目标 | 层 | 目标类 | 父类 | HOLD | DOWN(16) | LIGHTNING(17) | 其余 | n "
               "| 该目标 p90/U | 建议 η（= U·‖w‖） | 依据（实测） |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    tbl: dict = {}
    for j in targets:
        j = int(j)
        d = per.get(str(j))
        if d is None:
            continue
        layer = ("L2" if j in L2_PARENT else "L1" if j in L1_CLS else "超武" if j in SUPER
                 else "基地升级" if j in BASE_UP else "其他")
        w = {c: 0.0 for c in range(24)}
        w[j] = 1.0
        notes = []
        p = L2_PARENT.get(j)
        wp = 0.0
        if p is not None:
            dp = bp(p)
            hp = dp["quant"]["le0"] if dp else 0.5
            if hp != hp:
                hp = 0.5
            wp = round(min(1.0, max(0.8, 0.8 + 0.2 * (1.0 - hp))), 1)
            w[p] = wp
            notes.append("父类%d hit=%.3f" % (p, hp))
        w[HOLD_CLS] = w_hold
        if d["n"] == 0:
            b16 = block_frac(p, DOWN_CLS) if p is not None else 0.0
            b17 = block_frac(p, LIGHT_CLS) if p is not None else 0.0
            scale = float("nan")
            notes.append("n=0 **未测**（该类的 DOWN/LIGHT 权重借用父类%s的实测）"
                         % ("—" if p is None else str(p)))
        else:
            b16 = block_frac(j, DOWN_CLS)
            b17 = block_frac(j, LIGHT_CLS)
            scale = (d["quant"]["p90"] / U) if U else float("nan")
        if j == DOWN_CLS:
            w[DOWN_CLS] = 0.0
            w[LIGHT_CLS] = -round(min(0.6, max(0.4, 0.4 + 0.2 * b17)), 1)
        elif j == LIGHT_CLS:
            w[LIGHT_CLS] = 1.0
            w[DOWN_CLS] = -round(min(0.8, max(0.6, 0.6 + 0.2 * b16)), 1)
        else:
            w[DOWN_CLS] = -round(min(0.8, max(0.6, 0.6 + 0.2 * b16)), 1)
            w[LIGHT_CLS] = -round(min(0.6, max(0.4, 0.4 + 0.2 * b17)), 1)
        notes.append("block16=%.2f block17=%.2f" % (b16, b17))
        if d["n"] > 0 and d["insufficient"]:
            notes.append("⚠️n=%d<%d 样本不足，不结论" % (d["n"], min_n))
        #: 计划 §3② 的用法是 `class_logits += η·v̂`（v̂ = w/‖w‖）=> 目标类实际拿到 η/‖w‖ 分
        #: => 要目标类拿到 +U 分，η = U·‖w‖
        wnorm = math.sqrt(sum(float(v) ** 2 for v in w.values()))
        tbl[str(j)] = {"w": w, "n": d["n"], "insufficient": bool(d["insufficient"]),
                       "p90": d["quant"]["p90"], "scale": float(scale),
                       "wnorm": wnorm, "eta": (U * wnorm) if U else float("nan")}
        out.append("| **%s** | %s | +1.0 | %s | %+.1f | %+.1f | %+.1f | 0 | %d | %s | %.1f | %s |"
                   % (clsname(j), layer, ("—" if p is None else "%+.1f" % wp), w[HOLD_CLS],
                      w[DOWN_CLS], w[LIGHT_CLS], d["n"],
                      ("未测" if scale != scale else "%.2f" % scale),
                      tbl[str(j)]["eta"], "；".join(notes)))
    out.append("")
    out.append("· `建议 η` = **U·‖w‖**：按计划 §3② 的用法 `class_logits += η·v̂`（`v̂ = w/‖w‖`），"
               "目标类实际只拿到 `η/‖w‖` 分 => 要它拿到 +U 分就得 `η = U·‖w‖`。"
               "**这就是 E11 该设的 η 量级，而不是计划 §2.2 写的 +2~+4。**")
    out.append("")
    out.append("· `该目标 p90/U` = 把这一类 **90%** 的可做决策都翻过来，需要把整列权重乘多少倍"
               "（1.0 = 刚好；1.9 = 还差一倍）。**这是列与列之间不可比的地方**：L1 升级的 margin 小"
               "（先验本来就贴得近），超武的 margin 大（先验把它压得很低）。")
    out.append("")
    out.append("可直接喂 `--goal-bias-table` 的 JSON（只列非 0 项；权重是**相对值**，"
               "实现里必须再 `v/‖v‖` 后乘 η，见 §3②）：")
    out.append("")
    js = {}
    for j, d in tbl.items():
        js[SLUG.get(int(j), str(j))] = {str(c): round(float(v), 3)
                                        for c, v in d["w"].items() if float(v) != 0.0}
    out.append("```json")
    out.append(json.dumps(js, ensure_ascii=False, indent=2))
    out.append("```")
    out.append("")
    return {"U": U, "tables": {k: {"n": d["n"], "insufficient": d["insufficient"],
                                   "p90": d["p90"], "scale": d["scale"],
                                   "wnorm": d["wnorm"], "eta": d["eta"],
                                   "w": {str(c): v for c, v in d["w"].items() if v != 0.0}}
                               for k, d in tbl.items()}}


# ─── main ──────────────────────────────────────────────────────────────────
def collect_games(args) -> list:
    if args.source == "replay":
        d = REPO / args.replays
        files = sorted(d.glob("*.replay.json"))
        return [(p, parse_replay_json(p)) for p in files]
    d = REPO / "match_results" / "ladder_logs" / args.tag
    files = sorted(p for p in d.glob("*.log") if not p.name.startswith("_"))
    return [(p, parse_m48_log(p)) for p in files]


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description="测量「翻转 argmax 需要多少 logits」+ 类头 bias")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="被测 ckpt（默认 λ=0 干净基线 E8b iter40）")
    ap.add_argument("--ref-ckpt", default=DEFAULT_REF_CKPT,
                    help="对照 ckpt（只读 bias 表；默认 E9 share25 iter40）")
    ap.add_argument("--source", choices=("m48", "replay"), default="m48")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--replays", default=DEFAULT_REPLAYS)
    ap.add_argument("--max-games", type=int, default=0, help="只跑前 N 局（0=全部）")
    ap.add_argument("--stride", type=int, default=1, help="每 N 个回合测一次（1=每回合都测）")
    ap.add_argument("--targets", default=DEFAULT_TARGETS)
    ap.add_argument("--min-n", type=int, default=30, help="n 低于此值 => 「样本不足，不结论」")
    ap.add_argument("--press", default=DEFAULT_PRESS, help="「最大竞争者」类号（默认 0,16,17）")
    ap.add_argument("--press-val", type=float, default=DEFAULT_PRESS_VAL)
    ap.add_argument("--seats", choices=("auto", "both"), default="auto",
                    help="auto = 只测日志里判出来的我方座位；both = 两个座位都测")
    ap.add_argument("--md", default="", help="把报告另存为 markdown")
    ap.add_argument("--json", default="", help="把统计另存为 JSON")
    args = ap.parse_args(argv)

    targets = [int(x) for x in str(args.targets).replace(";", ",").split(",") if x.strip()]
    press_cls = [int(x) for x in str(args.press).replace(";", ",").split(",") if x.strip()]
    t0 = time.monotonic()

    out: list = ["<!-- 由 code/test_match/_measure_goal_bias_margin.py 生成；数字可复现 -->", ""]
    pk = build_policy(args.ckpt)
    refp = None
    if args.ref_ckpt:
        try:
            refp = build_policy(args.ref_ckpt)
        except FileNotFoundError as exc:
            print("[warn] 对照 ckpt 读不到：%s" % exc, file=sys.stderr)

    out.append("# 实测标定：翻转 argmax 需要多少 logits（E11 前置）")
    out.append("")
    out.append("* 被测 ckpt = `%s`（**load_ckpt** 载入：`arch=%s`、`head_mlp=%d`、`critic=%s`、"
               "`n_params=%s`）" % (pk["path"], pk["meta"]["arch"], pk["meta"]["head_mlp"],
                                    pk["meta"]["critic"], pk["meta"]["n_params"]))
    out.append("* 数据源 = `%s`（`--source %s`、`--stride %d`、`--seats %s`）"
               % (args.tag if args.source == "m48" else args.replays, args.source,
                  args.stride, args.seats))
    out.append("")

    # ── §1 任务 ① ────────────────────────────────────────────────────────────
    out.append("## §1 任务 ①：类头最后一层的 bias（现役先验给了各类多少分）")
    out.append("")
    rep1 = head_bias_report(pk)
    bias_table(pk, rep1, out, "被测 ckpt（%s）" % args.ckpt)
    rep2 = None
    if refp is not None:
        rep2 = head_bias_report(refp)
        bias_table(refp, rep2, out, "对照 ckpt（%s）" % args.ref_ckpt)
        import numpy as np

        r1, r2 = rep1["b_eff"], rep2["b_eff"]
        out.append("### 两者对比（静态 bias 的差 = 偏置训练把先验挪了多少）")
        out.append("")
        out.append("| 类号 | 类名 | 被测 | 对照 | 差（对照-被测） |")
        out.append("|---|---|---|---|---|")
        for i, c in enumerate(pk["macro"]):
            out.append("| %d | %s | %+.6f | %+.6f | %+.6f |"
                       % (int(c), cshort(int(c)), r1[i], r2[i], r2[i] - r1[i]))
        out.append("")
        out.append("· 两者差的最大绝对值 = %.6f（逐类对比见上表）"
                   % float(np.max(np.abs(r2 - r1))))
        out.append("")

    # ── §2 回放与保真 ───────────────────────────────────────────────────────
    games = collect_games(args)
    if args.max_games:
        games = games[: args.max_games]
    if not games:
        print("!! 没找到可回放的日志/回放", file=sys.stderr)
        return 2
    out.append("## §2 回放与保真（终局 base_hp 必须 == RESULT，否则整局丢弃）")
    out.append("")
    rows_all: list = []
    seats_used: set = set()
    ok_games, bad_games = [], []
    for path, log in games:
        try:
            seats = our_seats_of(log) if args.seats == "auto" else [0, 1]
            if not seats:
                seats = [0, 1]
                print("[warn] %s：判不出我方座位 => 两座位都测" % path.name, file=sys.stderr)
            g = replay_game(log, pk, seats, int(args.stride))
        except Exception as exc:                      # noqa: BLE001
            print("[skip] %s：%s: %s" % (path.name, type(exc).__name__, exc), file=sys.stderr)
            bad_games.append({"token": path.stem,
                              "reason": "%s: %s" % (type(exc).__name__, exc)})
            continue
        g["seats"] = list(seats)
        if not g["faithful"]:
            bad_games.append({"token": g["token"], "reason": "base_hp 回放=%s != RESULT=%s"
                              % (g["hp_replay"], g["hp_result"])})
            print("[skip] %s：保真失败 %s != %s" % (g["token"], g["hp_replay"], g["hp_result"]),
                  flush=True)
            continue
        ok_games.append(g)
        rows_all.extend(g["rows"])
        seats_used.update(int(s) for s in seats)
        print("[%s] seed=%d seats=%s rounds=%d 决策点=%d hp=%s"
              % (g["token"], g["seed"], g["seats"], g["n_rounds"], len(g["rows"]),
                 g["hp_replay"]), flush=True)
    out.append("· 日志/回放 **%d** 份：**通过 %d**、**丢弃 %d**"
               % (len(games), len(ok_games), len(bad_games)))
    for b in bad_games:
        out.append("  * ⚠️ 丢弃 `%s`：%s" % (b["token"], b["reason"]))
    if not rows_all:
        print("!! 没有一局通过保真 => 不出任何结论", file=sys.stderr)
        return 2
    import numpy as np

    L, M = build_arrays(rows_all)
    seat_mask = np.array([bool(int(r["seat"]) in seats_used) for r in rows_all])
    out.append("· 累计 **%d** 个决策点（被测座位 %d 个 / 全部座位 %d 个；`--seats %s`）"
               % (len(rows_all), int(np.sum(seat_mask)), len(rows_all), args.seats))
    out.append("· 回放 + 前向耗时 %.1fs（单进程单线程，%.2f ms/决策点）"
               % (time.monotonic() - t0,
                  1000.0 * (time.monotonic() - t0) / max(1, len(rows_all))))
    out.append("")

    measured_prior_table(L, M, pk["macro"], out,
                         "实测的「现役先验」：每一类的 logits 与可用率", int(np.sum(seat_mask)))
    funds = funds_table(rows_all, seat_mask, out)

    # ── §3/§4/§5 任务 ②③ ───────────────────────────────────────────────────
    res, U, ok_targets = margin_table(L, M, pk["macro"], targets, int(args.min_n), press_cls,
                                      float(args.press_val), seat_mask, out)
    uni = normalized_unit(res, U, ok_targets, int(args.min_n), out)
    mt = (manual_table(res, U, targets, int(args.min_n), out) if U is not None
          else {"U": None, "tables": {}})

    out.append("## §6 汇总一行")
    out.append("")
    okn = [j for j in targets if str(j) in res["per_class"]
           and not res["per_class"][str(j)]["insufficient"]]
    out.append("| 决策点 | 局数(通过/全部) | 结论级目标 | U（logits/单位） | 目标类 P90 的范围 |")
    out.append("|---|---|---|---|---|")
    qs = [res["per_class"][str(j)]["quant"]["p90"] for j in okn]
    out.append("| %d | %d/%d | %d/%d | %s | %s |"
               % (len(rows_all), len(ok_games), len(games), len(okn), len(targets),
                  ("未测" if not uni["U"] else "%.3f" % uni["U"]),
                  ("未测" if not qs else "%.2f ~ %.2f" % (min(qs), max(qs)))))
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
        payload = {"ckpt": pk["path"], "ref_ckpt": (refp["path"] if refp else None),
                   "source": args.source, "n_games_ok": len(ok_games),
                   "n_games": len(games), "n_points": len(rows_all),
                   "bias": {pk["path"]: [float(x) for x in rep1["b_eff"]]},
                   "per_class": {k: {kk: vv for kk, vv in v.items() if kk != "blockers"}
                                 for k, v in res["per_class"].items()},
                   "blockers": {k: v["blockers"] for k, v in res["per_class"].items()},
                   "U": uni["U"], "targets_ok": uni["targets_ok"], "funds": funds,
                   "manual_table": mt}
        if rep2 is not None:
            payload["bias"][refp["path"]] = [float(x) for x in rep2["b_eff"]]
        jp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[json] -> %s" % jp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
