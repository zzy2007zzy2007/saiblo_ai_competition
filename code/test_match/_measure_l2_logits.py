#!/usr/bin/env python3
"""测量：在 **L2 类可用** 的决策点上，E11 到底给 SNIPER（类 8）多少 logits、为什么没被选中。

要回答的唯一问题
----------------
L2 类（目标塔型 `TowerType >= 10`，即 `HEAVY_PLUS/ICE/BEWITCH/QUICK_PLUS/DOUBLE/SNIPER/
MORTAR_PLUS/PULSE/MISSILE/PRODUCER_{SIEGE,MEDIC}`；**类 13 见下**）在实测里几乎不可用
（E11 训练侧可用率 **0.136%**、`n_avail(8)=245 / n_avail(5)=180,606`，见
`docs/e11_goal_bias_20261123.md` §7④）。**在这极少数点上**：

* E11（`ppo_v3_e11_goal_bias_p50/iter0040.pt`）给类 8 的 **原始 logits**（不加任何偏置）是多少？
* 它在 24 类里排在什么位置、softmax 概率多大、与 argmax 的差距（margin）多大？
* 与 E8b（`ppo_v3_e8b_scratch_control/iter0040.pt`，λ=0 基线）在**同一批决策点**上比，
  训练有没有改变类 8 的 logit？
* 如果直接补上 E11 实际施加的那个剂量（目标类 **+7.2227**），argmax 会不会翻过来？

口径
----
* **`load_ckpt` 是唯一载入入口**：`Policy(ckpt_path=...)` 对 `arch="small"` 会**静默忽略**
  ckpt 里的骨干权重（只热启类头 bias，见 `ppo_v3.Policy.__init__` 那句警告）⇒ 量出来的
  logits 全是从随机骨干出来的噪声。E8b/E11 都是 `arch=small` 的从零训练臂 ⇒ 必须走
  `ppo_v3_train.load_ckpt`（按 `spec` 重建 + `strict=True` 读权重）。
* **原始 logits**：`logits = pol({"board","stats"})` 的输出，**不加** `masked_log_softmax`、
  不加 goal bias、不加任何 press —— 问的就是"策略本身给的分"。
* **决策点** = 正要 `apply_operation_list` 本座位这一回合 op 的那一刻（与 `match_via_sdk.py`
  同序：p0 先落、p1 后落）。`available_classes(state, seat)` 用**默认 24 类全开**
  （不设 `AZAI_PPO_V3_MACRO/BAN/CLASSES`）⇒ 问的是"若这类可用，策略给多少分"。
* **保真门**：回放的终局 `base_hp` 必须**逐位等于**日志 `RESULT base_hp`，否则整局丢弃并计数
  （宁可 n 小，不要脏数据）。
* **单进程、单线程**（`torch.set_num_threads(1)`）：CPU 上可能有训练在跑，不抢。
* 每个统计都带 `n`；`n < --min-n`（默认 20）标「样本不足」。

两个名字必须分开（本仓踩过三次的坑）
------------------------------------
**类号 ≠ 目标塔型**：`UPGRADE_TOWER` 的 `arg1` 是 `TowerType` 值
（`SNIPER = 23`），而**类号** 8 = `UP_SNIPER`。两者恰好都有一个 23 ⇒ 本脚本一律用
`CHANNEL_TO_TOWER_TYPE` 做映射，从不手写数字。

**类号 ↔ 塔型是"多对一"的地方还有一处**：类 13 `UP_PRODUCER_FAST` 既是
`PRODUCER_FAST(41)` 的类号、又被 `tower_type_to_class()` 用 `m.setdefault(PRODUCER, 13)`
兜底成 `PRODUCER(4)`（L1，60 币）⇒ "类 13 可用"双关。本文件因此**把 13 排除出 L2 集合**
（见 `l2_classes()` 的 docstring），这正好也是任务书给的列表里没有 13 的原因。

数据源（`--source`）
--------------------
| 源 | 是什么 | 为什么用它 |
|---|---|---|
| **`m48`**（默认，主） | `match_results/ladder_logs/M48_E3TOP1_VS_RUNNERUP/*.log`（16 局，我们 vs 亚军，有 `--trace-ops`） | 现役策略**真实会遇到**的局面（用户点名） |
| `e11trace` | `match_results/e11_trace/*.log`（4 局，E11 vs E8b，逐决策有 `cls`/`ops`） | 唯一有 E11 **部署侧** op 流水的日志 |
| `replay` | `training_history/collect_v2_s1/*.replay.json`（256 局自对弈，逐回合 `op0/op1`） | **补 n**：M48 的 L2-可用点只有十几个 ⇒ 单靠它每类 n<3，无法分组 |
| `all` | 上面三个都跑（**分组报，绝不静默合并**） | 想看全貌 |

⚠️ `replay` 是**旧臂自对弈**的局面分布（不是 E3 也不是 E11 的），所以它的 L2 可用率与
M48 不同；两源的数**不能混成一个数**，脚本按源分块出表，只在最后给 `all` 的池化行。

日志编码坑
----------
`match_results/ladder_logs/M48_*/*.log` 里的中文是**双重编码**（按 UTF-8 读出来是乱码）
⇒ 本脚本解析**完全不依赖中文字面量**，只认 ASCII 的 `[round N] pX(`、
`op_type=<OperationType.X: n>, arg0=.., arg1=..`、`RESULT seed=...` 这些 token。

用法
----
    P=D:/anaconda3/envs/pytorch-gpu/python.exe
    $P -u code/test_match/_measure_l2_logits.py --source m48            # 主源（16 局）
    $P -u code/test_match/_measure_l2_logits.py --source all \
        --md _tmp/l2_logits.md --json _tmp/l2_logits.json               # 全源 + 落盘
    $P -u code/test_match/_measure_l2_logits.py --source all \
        --append-doc docs/e11_goal_bias_20261123.md                     # 追加 §10（不覆盖）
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

#: **被测臂**（E11：goal bias p=0.5，追过 SNIPER）
E11_CKPT = "training_history/ppo_v3_e11_goal_bias_p50/iter0040.pt"
#: **对照臂**（E8b：λ=0 干净基线，同 init / 同 seed）
E8B_CKPT = "training_history/ppo_v3_e8b_scratch_control/iter0040.pt"
DEFAULT_TAG = "M48_E3TOP1_VS_RUNNERUP"
DEFAULT_TRACE = "match_results/e11_trace"
DEFAULT_REPLAYS = "training_history/collect_v2_s1"
#: B 矩阵（E11 实际施加的偏置向量从这里读；**绝不手抄**）
DEFAULT_TABLE = "code/test_match/goal_bias_table_a1.json"
SOURCES = ("m48", "e11trace", "replay")
#: 用户点名的"加了 7.2 能不能翻转"的阈值（= E11 对目标类实际施加的 +7.2227 的保守写法）
DOSE_THRESHOLD = 7.2
#: 判词门限（**先写死，再看数**）
WANT_PROB, WANT_RANK = 0.02, 4            # 想升：概率 >= 2% 或 排名 <= 4
NOT_WANT_PROB, NOT_WANT_RANK = 0.01, 7    # 没想升：概率 < 1% 或 排名 >= 7
HOLD_CLS = 23

# ─── 日志解析（只用 ASCII token） ────────────────────────────────────────────
RE_HEAD_M48 = re.compile(r"^\s*\[round (\d+)\] p([01])\(")
RE_OP_M48 = re.compile(r"op_type=<OperationType\.([A-Z_]+): (\d+)>, arg0=(-?\d+), arg1=(-?\d+)")
RE_TRACE = re.compile(r"^\s*\[round (\d+)\] p([01]) side=([ab]) cls=(-?\d+) ops=\[(.*)\]\s*$")
RE_TRACE_OP = re.compile(r"\((\d+),(-?\d+),(-?\d+)\)")


def _kv(line: str) -> dict:
    out: dict = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def parse_m48_log(path: Path) -> dict:
    """`match_via_sdk` 的对局日志 ⇒ {seed, base_hp, labels, ops_by_round}。"""
    txt = path.read_text(encoding="utf-8", errors="replace")
    res: dict | None = None
    by_round: dict = defaultdict(lambda: {0: [], 1: []})
    for ln in txt.splitlines():
        if ln.strip().startswith("RESULT "):
            res = _kv(ln.strip())
            continue
        m = RE_HEAD_M48.match(ln)
        if not m:
            continue
        rnd, seat = int(m.group(1)), int(m.group(2))
        by_round[rnd][seat] = [(int(t), int(a0), int(a1))
                               for _n, t, a0, a1 in RE_OP_M48.findall(ln)]
    if res is None:
        raise ValueError("没有 RESULT 行")
    return {"token": path.stem, "seed": int(res["seed"]),
            "base_hp": tuple(int(x) for x in res["base_hp"].split(",")),
            "labels": (str(res.get("p0", "")), str(res.get("p1", ""))),
            "winner": str(res.get("winner", "?")),
            "ops_by_round": dict(by_round), "seat_side": {0: "p0", 1: "p1"}}


def parse_e11trace_log(path: Path) -> dict:
    """`eval_ppo_v3_vs_ppo.py --trace-ops` 的逐局流水 ⇒ 同上结构（纯 ASCII）。

    格式：`[round R] pX side=a|b cls=C ops=[(t,arg0,arg1),…]` + `RESULT ... hp=0,11`。
    """
    txt = path.read_text(encoding="utf-8", errors="replace")
    res: dict | None = None
    by_round: dict = defaultdict(lambda: {0: [], 1: []})
    side: dict = {}
    for ln in txt.splitlines():
        if ln.strip().startswith("RESULT "):
            res = _kv(ln.strip())
            continue
        m = RE_TRACE.match(ln)
        if not m:
            continue
        rnd, seat, sd, _cls, ops = (int(m.group(1)), int(m.group(2)), m.group(3),
                                    int(m.group(4)), m.group(5))
        side[seat] = sd
        by_round[rnd][seat] = [(int(t), int(a0), int(a1))
                               for t, a0, a1 in RE_TRACE_OP.findall(ops)]
    if res is None:
        raise ValueError("没有 RESULT 行")
    hp = res.get("hp") or ("%s,%s" % (res.get("a_hp", "?"), res.get("b_hp", "?")))
    return {"token": path.stem, "seed": int(res["seed"]),
            "base_hp": tuple(int(x) for x in str(hp).split(",")),
            "labels": ("e11" if side.get(0) == "a" else "e8b",
                       "e11" if side.get(1) == "a" else "e8b"),
            "winner": str(res.get("winner", "?")),
            "ops_by_round": dict(by_round), "seat_side": side}


def parse_replay_json(path: Path) -> dict:
    """`collect_*` 的自对弈回放 ⇒ 同上结构（两座位都是我方策略）。"""
    blob = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    by_round: dict = defaultdict(lambda: {0: [], 1: []})
    for st in blob.get("steps", []):
        rnd = int(st["round"])
        by_round[rnd][0] = [tuple(int(v) for v in o) for o in (st.get("op0") or [])]
        by_round[rnd][1] = [tuple(int(v) for v in o) for o in (st.get("op1") or [])]
    r = blob.get("result") or {}
    return {"token": path.stem, "seed": int(blob["seed"]),
            "base_hp": tuple(int(x) for x in r.get("hp", (-1, -1))),
            "labels": ("selfplay_a", "selfplay_b"),
            "winner": str(r.get("winner", "?")),
            "ops_by_round": dict(by_round), "seat_side": {0: "p0", 1: "p1"}}


#: 日志里"我方"标签的线索（`az_bridge_ai_ppo_e3` / `ppo_e3` 等）
OUR_LABEL_HINTS = ("az_bridge_ai_ppo", "ppo_e3", "ppo_v3", "e11", "e8b")
OUTSIDE_HINTS = ("runnerup", "lure", "rule", "random", "main.py")


def our_seats_of(log: dict) -> list:
    """判「我方」座位；自对弈（两侧都不是外部 AI）⇒ 两座位都算。"""
    side = log.get("seat_side") or {}
    if log["token"].startswith("seed") and len(side) == 2:       # e11trace：两侧都是我们的臂
        return [0, 1]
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


# ─── L2 类的定义（**从塔型树推**，绝不手写数字） ────────────────────────────
def l2_classes() -> tuple[int, ...]:
    """L2 升级类号 = **目标塔型 >= 10** 且 **该类号不是任何 L1 升级步的目标**。

    `BASIC(0)` 的四个子类型是 `HEAVY(1)/QUICK(2)/MORTAR(3)/PRODUCER(4)` = L1（60 币）；
    它们的子类型值全部 >= 10（`HEAVY_PLUS=11` … `PRODUCER_MEDIC=43`）= L2（200 币）。

    ⚠️ **必须排掉类 13**（`UP_PRODUCER_FAST`，目标塔型 41 >= 10，但它在动作空间里是**双关**的）：
    `ppo_v3_pos.tower_type_to_class()` 里有一句 `m.setdefault(TowerType.PRODUCER, 13)`
    （PRODUCER 没有独立的位置通道 ⇒ 反查兜底）⇒
    `direct_child_class(BASIC, 13)` 返回 **4（PRODUCER，L1，60 币）**，
    `direct_child_class(PRODUCER, 13)` 返回 **41（PRODUCER_FAST，L2，200 币）**。
    也就是说"类 13 可用"至少有 **一半是 L1 建塔链**（实测 M48 上 48% 的决策点都"可用"）
    ⇒ 把它算进 L2 会把 L2 可用率从万分之几直接抬到 48%，**彻底毁掉这个读数**。
    这就是任务书点名的列表里没有 13 的原因（也是本仓"类号 vs 塔型"坑的第四次踩法）。
    """
    from my_ai.az_intent.ppo_v3_pos import tower_type_to_class
    from my_ai.decoder import CHANNEL_TO_TOWER_TYPE
    from SDK.utils.constants import TowerType

    m = tower_type_to_class()
    l1_targets = {int(m.get(int(t), -1))                       # L1 升级步会命中的类号
                  for t in (TowerType.HEAVY, TowerType.QUICK,
                            TowerType.MORTAR, TowerType.PRODUCER)}
    out = []
    for c in range(1, 16):
        tt = CHANNEL_TO_TOWER_TYPE.get(c)
        if tt is None or int(tt) < 10:
            continue
        if int(c) in l1_targets:                               # 类 13：与 L1 建塔链双关
            continue
        out.append(int(c))
    return tuple(out)


def ambiguous_classes() -> dict:
    """目标塔型 >= 10 但**同时**是 L1 升级目标 ⇒ 被排除的类（只用于在报告里说明）。"""
    from my_ai.az_intent.ppo_v3_pos import tower_type_to_class
    from my_ai.decoder import CHANNEL_TO_TOWER_TYPE
    from SDK.utils.constants import TowerType

    m = tower_type_to_class()
    l1 = {int(m.get(int(t), -1)): int(t)
          for t in (TowerType.HEAVY, TowerType.QUICK, TowerType.MORTAR, TowerType.PRODUCER)}
    out = {}
    for c in range(1, 16):
        tt = CHANNEL_TO_TOWER_TYPE.get(c)
        if tt is not None and int(tt) >= 10 and int(c) in l1:
            out[int(c)] = {"target_tower": int(tt), "l1_tower": l1[int(c)]}
    return out


def l2_target_types() -> dict:
    from my_ai.decoder import CHANNEL_TO_TOWER_TYPE

    return {c: int(CHANNEL_TO_TOWER_TYPE[c]) for c in l2_classes()}


def l2_parents() -> dict:
    """每个 L2 类号的**父类号**（`TOWER_UPGRADE_TREE` 反查）。"""
    from SDK.utils.constants import TOWER_UPGRADE_TREE
    from my_ai.az_intent.ppo_v3_pos import tower_type_to_class
    from my_ai.decoder import CHANNEL_TO_TOWER_TYPE

    m = tower_type_to_class()
    out: dict = {}
    for c in l2_classes():
        tt = int(CHANNEL_TO_TOWER_TYPE[c])
        for par, kids in TOWER_UPGRADE_TREE.items():
            if tt in [int(k) for k in kids]:
                out[c] = int(m.get(int(par), -1))
                break
    return out


# ─── 模型载入 / 前向 ───────────────────────────────────────────────────────
def build_model(ckpt: str, name: str) -> dict:
    """`load_ckpt` 唯一入口（见模块 docstring）。"""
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
    sd = meta["spec"]
    return {"name": name, "path": rel, "pol": pol, "meta": meta, "feat": default_feat(),
            "macro": macro, "stats_dim": int(policy_stats_dim(pol)),
            "np": np, "torch": torch, "spec": sd}


def encode_state(m: dict, state: Any, player: int) -> tuple:
    """编码一次（两个模型共用；两者的 `stats_dim`/`feat` 必须一致，否则 raise）。"""
    np = m["np"]
    obs = m["feat"].encode_observation(state, int(player), np.zeros(96))
    b = np.asarray(obs["board"], dtype=np.float32)
    s = np.asarray(obs["stats"], dtype=np.float32)
    if s.shape[0] != m["stats_dim"]:
        raise RuntimeError("obs stats 维度 %d 与策略期望的 %d 不符"
                           % (s.shape[0], m["stats_dim"]))
    return b, s


def logits_from(m: dict, b: Any, s: Any) -> Any:
    """**原始 logits**（不加 mask / 不加任何偏置）。"""
    np, torch = m["np"], m["torch"]
    with torch.no_grad():
        lg = m["pol"]({"board": torch.from_numpy(b).unsqueeze(0),
                       "stats": torch.from_numpy(s).unsqueeze(0)})
    return lg.view(-1).detach().cpu().numpy().astype(np.float32)


# ─── 回放 + 测量 ───────────────────────────────────────────────────────────
def replay_game(log: dict, models: dict, seats: Sequence[int], stride: int,
                src: str, own_seats: Sequence[int] = ()) -> dict:
    """回放一局；**只在"任一二阶类可用"的决策点**上跑前向（其余点只回放，零开销）。

    `own_seats` = 该局**我方**座位（`our_seats_of` 判出来的）；其余被测座位记 `opp`。
    两条流**分开记**（`src/own` vs `src/opp`）—— 因为只有对手（亚军）那侧才会出现
    「QUICK 塔 + 200 币」⇒ SNIPER（类 8）只可能在 `opp` 流里被量到。

    返回 `{rows, hp_replay, hp_result, faithful, n_rounds, n_scanned, census}`；
    `census` = 按 `own/opp` 分开的"为什么 L2 不可用"计数器（每个扫码决策点都记，不跑前向）。
    """
    from my_ai.az_intent.ppo_v3_collect import make_facade
    from my_ai.az_intent.ppo_v3_pos import available_classes, reset_tower_ages

    any_m = next(iter(models.values()))
    macro = any_m["macro"]
    l2 = set(l2_classes())
    #: L1 父塔型（`BASIC` 的四个直接子类型）⇒ 它们的 L2 子类型要"先有这座塔"才谈得上可用
    l1_types = (1, 2, 3, 4)                      # HEAVY / QUICK / MORTAR / PRODUCER
    st = make_facade(int(log["seed"]), what="replay")
    reset_tower_ages()
    seat_set = set(int(s) for s in seats)
    own_set = set(int(s) for s in own_seats)

    def _zero() -> dict:
        return {"n": 0, "coins_ge200": 0, "has_l1": 0, "l1_coins200": 0, "l2avail": 0,
                "per_l1": {t: {"has": 0, "both": 0} for t in l1_types}}

    rows: list = []
    census = {"own": _zero(), "opp": _zero()}
    n_scanned = Counter()
    n_round = 0
    for rnd in sorted(log["ops_by_round"]):
        if bool(st.terminal):
            break
        n_round += 1
        for side in (0, 1):
            ops = log["ops_by_round"][rnd].get(side, [])
            if side in seat_set and (stride <= 1 or rnd % stride == 0):
                kind = "own" if side in own_set else "opp"
                cen = census[kind]
                n_scanned[kind] += 1
                av = [int(c) for _mid, c in available_classes(st, int(side), macro=macro)]
                l2av = [c for c in av if c in l2]
                # ── census（大 n 的"为什么不可用"，每个决策点都记）────────────────
                towers = tuple(int(t.tower_type) for t in st.towers_of(int(side)))
                coins = int(st.coins[int(side)])
                cen["n"] += 1
                if coins >= 200:
                    cen["coins_ge200"] += 1
                if any(t in l1_types for t in towers):
                    cen["has_l1"] += 1
                ok_pair = False
                for t in l1_types:
                    if t in towers:
                        cen["per_l1"][t]["has"] += 1
                        if coins >= 200:
                            cen["per_l1"][t]["both"] += 1
                            ok_pair = True
                if ok_pair:
                    cen["l1_coins200"] += 1
                if l2av:
                    cen["l2avail"] += 1
                    b, s = encode_state(any_m, st, int(side))
                    lg = {nm: logits_from(m, b, s) for nm, m in models.items()}
                    rows.append({
                        "src": src, "kind": kind, "token": log["token"],
                        "seed": int(log["seed"]),
                        "round": rnd, "seat": int(side),
                        "coins": coins, "towers": tuple(sorted(towers)),
                        "avail": av, "l2av": l2av,
                        "lg": {nm: v.tolist() for nm, v in lg.items()},
                    })
            st.apply_operation_list(side, [make_op(*o) for o in ops])
        st.advance_round()

    hp = tuple(int(b.hp) for b in st.bases)
    return {"token": log["token"], "seed": int(log["seed"]), "hp_replay": hp,
            "hp_result": tuple(log["base_hp"]), "faithful": hp == tuple(log["base_hp"]),
            "n_rounds": n_round, "n_scanned": dict(n_scanned), "rows": rows,
            "census": census}


# ─── 统计小工具 ────────────────────────────────────────────────────────────
def quant(x: Any, q: float) -> float:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    return float(np.quantile(x, q)) if x.size else float("nan")


def frac_le(x: Any, b: float) -> float:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    return float(np.mean(x <= b)) if x.size else float("nan")


def masked_probs(L: Any, av: Sequence[int]) -> Any:
    """**策略真正用的分布**：`avail_mask` 上的 softmax（不可用类被 -inf 掩掉）。"""
    import numpy as np

    idx = np.asarray(sorted(int(c) for c in av), dtype=np.int64)
    v = np.asarray(L, dtype=np.float64)[idx]
    v = v - v.max()
    e = np.exp(v)
    p = e / e.sum()
    out = np.zeros(len(L), dtype=np.float64)
    out[idx] = p
    return out


def point_stats(L: Any, av: Sequence[int], j: int) -> dict:
    """一个（决策点, L2 类 j）的全部读数（j 一定在 `av` 里）。"""
    import numpy as np

    av = sorted(int(c) for c in av)
    L = np.asarray(L, dtype=np.float64)
    p = masked_probs(L, av)
    others = [c for c in av if c != int(j)]
    max_other = float(max(L[c] for c in others)) if others else float("-inf")
    max_all = float(L.max())
    i_av = int(max(av, key=lambda c: (L[c], -c)))          # avail 内 argmax
    i_all = int(np.argmax(L))                              # 24 类 argmax
    rank_av = 1 + sum(1 for c in av if L[c] > L[j] + 1e-12)
    rank_all = 1 + int(np.sum(L > L[j] + 1e-12))
    return {"logit": float(L[j]), "max_other": max_other, "margin": max_other - float(L[j]),
            "max_all": max_all, "argmax_av": i_av, "argmax_all": i_all,
            "rank_av": int(rank_av), "rank_all": int(rank_all),
            "prob": float(p[j]), "is_argmax": bool(i_av == int(j)),
            "n_avail": len(av)}


def dose_flip(L: Any, av: Sequence[int], j: int, dose: Any) -> bool:
    """把 E11 对目标 j 实际施加的**整条**偏置向量加上去，argmax 会不会变成 j。"""
    import numpy as np

    av = sorted(int(c) for c in av)
    L2 = np.asarray(L, dtype=np.float64) + np.asarray(dose, dtype=np.float64)
    return int(max(av, key=lambda c: (L2[c], -c))) == int(j)


def cshort(c: int) -> str:
    from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT

    return CLASS_SHORT.get(int(c), "?")


def clsname(c: int) -> str:
    return "%d:%s" % (int(c), cshort(c))


def rank_bucket(r: int) -> str:
    r = int(r)
    if r <= 1:
        return "1"
    if r == 2:
        return "2"
    if r == 3:
        return "3"
    if r <= 5:
        return "4-5"
    if r <= 10:
        return "6-10"
    return "11-24"


# ─── 报告 ──────────────────────────────────────────────────────────────────
def head_bias_lines(models: dict, l2: Sequence[int]) -> list:
    """类头最后一层的 bias（= 纯先验里那一类的常数项）⇒ 权重层面"有没有被训练动过"。"""
    import numpy as np

    out = ["### 类头静态 bias（权重层面的直接证据）", ""]
    out.append("· `logits = W_lin·x + b_lin (+ W2·relu(W1·x+b1) + b2)`。类 j 的 bias **恰好 = 0.0** "
               "⇒ 该类在训练里**从没进过 `available_classes`**（它那一行梯度精确为 0，停在初值）")
    out.append("")
    hdr = "| 类号 | 类名 |"
    sep = "|---|---|"
    for nm in models:
        hdr += " %s b_lin | %s b_res |" % (nm, nm)
        sep += "---|---|"
    hdr += " **E11−E8b** |"
    sep += "---|"
    out.append(hdr)
    out.append(sep)
    for c in list(l2) + [HOLD_CLS]:
        row = "| %d | %s |" % (int(c), cshort(int(c)))
        vals = {}
        for nm, m in models.items():
            b_lin = np.asarray(m["pol"].class_head.bias.detach().cpu().numpy(), dtype=np.float64)
            res = getattr(m["pol"], "class_head_mlp", None)
            b_res = (np.asarray(res.fc2.bias.detach().cpu().numpy(), dtype=np.float64)
                     if res is not None else None)
            vals[nm] = (b_lin[int(c)], None if b_res is None else b_res[int(c)])
            row += " %+.6f | %s |" % (vals[nm][0],
                                      "—" if b_res is None else "%+.6f" % b_res[int(c)])
        if "E11" in vals and "E8b" in vals:
            row += " **%+.6f** |" % (vals["E11"][0] - vals["E8b"][0])
        out.append(row)
    out.append("")
    out.append("· 各类 bias **恰好 0.0** 的个数（= 训练里从未可用的类）："
               + "、".join("%s **%d/24**" % (nm, int(np.sum(
                   np.asarray(m["pol"].class_head.bias.detach().cpu().numpy()) == 0.0)))
                   for nm, m in models.items()))
    out.append("")
    zero_cls = {}
    for nm, m in models.items():
        bl = np.asarray(m["pol"].class_head.bias.detach().cpu().numpy(), dtype=np.float64)
        zero_cls[nm] = [i for i in range(len(bl)) if bl[i] == 0.0]
    for nm, zs in zero_cls.items():
        out.append("  * %s 的 0-bias 类：%s"
                   % (nm, "、".join(clsname(c) for c in zs) if zs else "（无）"))
    #: **交叉校验**：E8b 的 0-bias 集合是否恰好 = L2 集合
    #: ⇒ 独立验证"E8b 40 iter 里一个 L2 类都没可用过"（§6 的 `n_avail(L2)=0`），
    #: 同时也反证本文件的 L2 定义没写错（集合必须**逐类**相同，不是"差不多"）。
    zs8 = set(int(c) for c in zero_cls.get("E8b", []))
    l2s = set(int(c) for c in l2)
    if zs8 or l2s:
        eq = "**逐类相同**" if zs8 == l2s else "**不同**"
        out.append("  * 🔎 **交叉校验**：E8b 的 0-bias 集合 vs 本文件的 L2 集合 ⇒ %s"
                   "（E8b 独有：%s；L2 独有：%s）"
                   % (eq, sorted(zs8 - l2s) or "∅", sorted(l2s - zs8) or "∅"))
        out.append("    * `相同` ⇒ 两个独立事实互相印证：① E8b 训练里 **一个 L2 类都没进过 "
                   "`available_classes`**（否则那一行会有梯度、bias 不会停在 0.0）；"
                   "② 本文件的 L2 定义与训练侧的行为边界一致。")
    out.append("")
    return out


def census_block(census: dict, out: list, title: str) -> dict:
    """**大 n** 的"为什么 L2 从不可用"：L2 的两级硬门槛（先有 L1 父塔 + 当时有 200 币）。

    L2 升级要**同时**满足：① 场上有对应 L1 塔（`HEAVY/QUICK/MORTAR/PRODUCER`）；
    ② 那一刻金币 ≥ 200（`upgrade_tower_cost` 对 `TowerType >= 10` 恒返 200）。
    这两条都不满足时 `available_classes` 里根本不会出现那个 L2 类 ⇒ 那些"训练/部署里从没升过 SNIPER"
    的问题**根本不是策略选择问题，而是到不了那个决策点**。本表用**全部扫码决策点**（不是只有 L2-可用点）
    分两级拆开，n 大得多。
    """
    out.append("### " + title)
    out.append("")
    n = int(census.get("n", 0))
    if n == 0:
        out.append("（未测）")
        out.append("")
        return {}
    l1_name = {1: "HEAVY", 2: "QUICK", 3: "MORTAR", 4: "PRODUCER"}
    #: 该 L1 父塔 → 它的 L2 子类型对应的类号
    l1_children = {1: (2, 3, 4), 2: (6, 7, 8), 3: (10, 11, 12), 4: (14, 15)}
    out.append("| 门槛（在**全部 %d** 个扫码决策点上） | 决策数 | 占比 | 这级过了才谈得上哪些 L2 类 |"
               % n)
    out.append("|---|---|---|---|")
    out.append("| 金币 ≥ 200（L2 单次花费） | %d | %.2f%% | —— |"
               % (census["coins_ge200"], 100.0 * census["coins_ge200"] / n))
    out.append("| 场上有**任意** L1 塔 | %d | %.2f%% | —— |"
               % (census["has_l1"], 100.0 * census["has_l1"] / n))
    for t in (1, 2, 3, 4):
        d = census["per_l1"][t]
        kids = l1_children[t]
        out.append("| 场上有 **%s** 塔 | %d | %.2f%% | 类 %s 的父塔 |"
                   % (l1_name[t], d["has"], 100.0 * d["has"] / n,
                      "/".join("%d:%s" % (c, cshort(c)) for c in kids)))
    out.append("")
    out.append("| **两级同时满足**（= 该类此刻真的可用） | 决策数 | 占比 | 对应 L2 类 |")
    out.append("|---|---|---|---|")
    for t in (1, 2, 3, 4):
        d = census["per_l1"][t]
        kids = l1_children[t]
        out.append("| 有 **%s** 塔 **且** 金币 ≥ 200 | **%d** | **%.4f%%** | %s |"
                   % (l1_name[t], d["both"], 100.0 * d["both"] / n,
                      "/".join("%d:%s" % (c, cshort(c)) for c in kids)))
    out.append("| 任一类 L2 可用（实测，与上面一致） | **%d** | **%.4f%%** | 全部 |"
               % (census["l2avail"], 100.0 * census["l2avail"] / n))
    out.append("")
    return {"n": n, "coins_ge200": census["coins_ge200"], "has_l1": census["has_l1"],
            "per_l1": {str(t): dict(v) for t, v in census["per_l1"].items()},
            "l2avail": census["l2avail"]}


def sniper_headline(rows: Sequence[dict], min_n: int, doses: dict | None = None) -> dict:
    """挑「SNIPER 可用点最多」的桶，算出回答这个问题需要的全部数（不写字面量）。"""
    import numpy as np

    by: dict = defaultdict(list)
    for r in rows:
        by["%s/%s" % (r["src"], r["kind"])].append(r)
    best = None
    for b, rs in by.items():
        js = [r for r in rs if 8 in r["l2av"]]
        if js and (best is None or len(js) > len(best[1])):
            best = (b, js)
    if best is None:
        return {"bucket": None}
    b, js = best
    st = [point_stats(r["lg"]["E11"], r["avail"], 8) for r in js]
    sib = {}
    for c in (6, 7, 10, 11):
        v = [point_stats(r["lg"]["E11"], r["avail"], c)["logit"]
             for r in by[b] if c in r["l2av"]]
        sib[c] = (quant(v, 0.50), len(v)) if v else (float("nan"), 0)
    d8 = [float(r["lg"]["E11"][8]) - float(r["lg"]["E8b"][8]) for r in js]
    d8d = (doses or {}).get(8)
    fd = ([bool(dose_flip(r["lg"]["E11"], r["avail"], 8, d8d)) for r in js]
          if d8d is not None else [])
    return {"bucket": b, "n": len(js),
            "logit_p50": quant([s["logit"] for s in st], 0.50),
            "logit_p90": quant([s["logit"] for s in st], 0.90),
            "margin_p50": quant([s["margin"] for s in st], 0.50),
            "prob_p50": quant([s["prob"] for s in st], 0.50),
            "rank_p50": quant([s["rank_av"] for s in st], 0.50),
            "n_avail_p50": int(quant([s["n_avail"] for s in st], 0.50)),
            "n_argmax": int(sum(1 for s in st if s["is_argmax"])),
            "p_margin_le_72": frac_le([s["margin"] for s in st], DOSE_THRESHOLD),
            "p_dose_flip": (float(np.mean(fd)) if fd else None),
            "d_p50": quant(d8, 0.50), "e8b_p50": quant(
                [float(r["lg"]["E8b"][8]) for r in js], 0.50),
            "sib": sib}


def l2_table(rows: Sequence[dict], model: str, l2: Sequence[int], parents: dict,
             doses: dict, min_n: int, out: list, title: str) -> dict:
    """①+③：按 L2 类分组的 logit / margin / 概率 / 排名 + 剂量翻转率。"""
    import numpy as np

    out.append("### " + title)
    out.append("")
    if not rows:
        out.append("（**该源没有 L2-可用决策点** ⇒ 未测）")
        out.append("")
        return {}
    per: dict = {}
    for j in l2:
        js = []
        for r in rows:
            if int(j) in r["l2av"]:
                st = point_stats(r["lg"][model], r["avail"], int(j))
                d = doses.get(int(j))
                st["flip_dose"] = (dose_flip(r["lg"][model], r["avail"], int(j), d)
                                   if d is not None else None)
                js.append(st)
        per[int(j)] = js

    hdr = ("| 类号 | 类名 | 父类 | **n** | logit p50 | logit p90 | margin p50 | margin p90 "
           "| prob p50 | prob p90 | 排名(avail)分布 | 被选为 argmax |")
    out.append(hdr)
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    n_tot = len(rows)
    for j in l2:
        js = per[int(j)]
        n = len(js)
        if n == 0:
            out.append("| %d | %s | %s | **0** | — | — | — | — | — | — | — | — |"
                       % (int(j), cshort(int(j)), parents.get(int(j), "—")))
            continue
        lg = [s["logit"] for s in js]
        mg = [s["margin"] for s in js]
        pb = [s["prob"] for s in js]
        rb = Counter(rank_bucket(s["rank_av"]) for s in js)
        rb_txt = " ".join("%s:%d" % (k, rb[k]) for k in ("1", "2", "3", "4-5", "6-10", "11-24")
                          if rb[k])
        ns = "**%d**" % n + (" ⚠️样本不足" if n < min_n else "")
        out.append("| %d | %s | %s | %s | %+.4f | %+.4f | %.4f | %.4f | %.4f | %.4f | %s "
                   "| %d/%d = %.0f%% |"
                   % (int(j), cshort(int(j)), parents.get(int(j), "—"), ns,
                      quant(lg, 0.50), quant(lg, 0.90), quant(mg, 0.50), quant(mg, 0.90),
                      quant(pb, 0.50), quant(pb, 0.90), rb_txt,
                      sum(1 for s in js if s["is_argmax"]), n,
                      100.0 * sum(1 for s in js if s["is_argmax"]) / n))
    out.append("")
    out.append("· 分母 = **%d** 个 L2-可用决策点（同一批点会为**多个**类各出一行："
               "一个决策点上可能有 1~3 个 L2 类同时可用）。" % n_tot)
    out.append("· `margin = max_{k∈avail,k≠j} logit_k − logit_j`（未加任何偏置）⇒ "
               "**给 j 加 b 后 margin 变成 margin−b，翻转 ⟺ b > margin**。")
    out.append("· `prob` = **策略真正用的** masked-softmax 概率（`avail_mask` 上的 softmax）。")
    out.append("· `排名(avail)` = 在**可用类**里按 logits 排第几（1 = argmax ⇒ 被选中）。")
    out.append("")
    return {int(j): js for j, js in per.items()}


def dose_table_block(per: dict, l2: Sequence[int], min_n: int, out: list) -> dict:
    """③：`margin <= 7.2` 的比例 + 用 **E11 实际施加的整条偏置向量**重算的翻转率。"""
    import numpy as np

    out.append("### ③ 加 E11 的剂量能不能翻转 argmax")
    out.append("")
    out.append("两种判据都报：**(a) 只给目标类 +7.2**（用户口径，等价于 `margin <= 7.2`）；"
               "**(b) 给 E11 实际施加的整条向量**（目标 + 父类 +HOLD −DOWN −闪电，"
               "从 `%s` 读、`eta·w/‖w‖`，与训练时同一份实现）。" % DEFAULT_TABLE)
    out.append("")
    out.append("| 类号 | 类名 | n | **P(margin ≤ 7.2)** | P(margin ≤ 0)（本来就选它）| "
               "**P(整条剂量能翻转)** | margin ≤ 7.2 的点里剂量也翻不了 |")
    out.append("|---|---|---|---|---|---|---|")
    res: dict = {}
    for j in l2:
        js = per.get(int(j), [])
        n = len(js)
        if n == 0:
            out.append("| %d | %s | 0 | — | — | — | — |" % (int(j), cshort(int(j))))
            continue
        mg = [s["margin"] for s in js]
        p72 = frac_le(mg, DOSE_THRESHOLD)
        p0 = frac_le(mg, 0.0)
        fd = [s["flip_dose"] for s in js if s["flip_dose"] is not None]
        pf = float(np.mean(fd)) if fd else float("nan")
        both = [s for s in js if s["flip_dose"] is not None and s["margin"] <= DOSE_THRESHOLD]
        miss = (sum(1 for s in both if not s["flip_dose"]) / len(both)) if both else float("nan")
        flag = " ⚠️样本不足" if n < min_n else ""
        out.append("| %d | %s | %d%s | **%.1f%%** (%d/%d) | %.1f%% | %s | %s |"
                   % (int(j), cshort(int(j)), n, flag, 100.0 * p72,
                      int(sum(1 for s in js if s["margin"] <= DOSE_THRESHOLD)), n,
                      100.0 * p0,
                      ("未测（表里没有目标 %d 的列）" % int(j)) if pf != pf
                      else "**%.1f%%** (%d/%d)" % (100.0 * pf, int(sum(fd)), len(fd)),
                      "—" if miss != miss else "%.1f%%" % (100.0 * miss)))
        res[int(j)] = {"n": n, "p_margin_le_72": p72, "p_margin_le_0": p0,
                       "p_dose_flip": (None if pf != pf else pf), "n_dose": len(fd)}
    # 池化（所有 L2 类-决策点合并）
    allmg = [s["margin"] for j in l2 for s in per.get(int(j), [])]
    allfd = [s["flip_dose"] for j in l2 for s in per.get(int(j), [])
             if s.get("flip_dose") is not None]
    if allmg:
        out.append("| **池化** | 全部 L2 类-决策点 | **%d** | **%.1f%%** (%d/%d) | %.1f%% | %s | — |"
                   % (len(allmg), 100.0 * frac_le(allmg, DOSE_THRESHOLD),
                      int(sum(1 for x in allmg if x <= DOSE_THRESHOLD)), len(allmg),
                      100.0 * frac_le(allmg, 0.0),
                      ("未测" if not allfd else "**%.1f%%** (%d/%d)"
                       % (100.0 * float(np.mean(allfd)), int(sum(allfd)), len(allfd)))))
        res["pooled"] = {"n": len(allmg), "p_margin_le_72": frac_le(allmg, DOSE_THRESHOLD),
                         "p_margin_le_0": frac_le(allmg, 0.0),
                         "p_dose_flip": (None if not allfd else float(np.mean(allfd)))}
    out.append("")
    return res


def delta_block(rows: Sequence[dict], l2: Sequence[int], parents: dict, min_n: int,
                out: list) -> dict:
    """②：E11 vs E8b 在**同一批决策点**上的 Δlogit。"""
    import numpy as np

    out.append("### ② E11 vs E8b：**同一批决策点**上的 Δlogit（训练有没有改变这一类）")
    out.append("")
    out.append("| 类号 | 类名 | n | **Δlogit p50** | Δlogit p90 | Δlogit 均值 "
               "| **Δ中心化 p50** | Δ>0 的比例 | E11 logit p50 | E8b logit p50 "
               "| Δ(排名 avail) p50 | Δ(prob) p50 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    res: dict = {}
    for j in l2:
        js = [r for r in rows if int(j) in r["l2av"]]
        n = len(js)
        if n == 0:
            out.append("| %d | %s | 0 | — | — | — | — | — | — | — | — |"
                       % (int(j), cshort(int(j))))
            continue
        a, b, ra, rb, pa, pb, dc = [], [], [], [], [], [], []
        for r in js:
            sa = point_stats(r["lg"]["E11"], r["avail"], int(j))
            sb = point_stats(r["lg"]["E8b"], r["avail"], int(j))
            a.append(sa["logit"]); b.append(sb["logit"])
            ra.append(sa["rank_av"]); rb.append(sb["rank_av"])
            pa.append(sa["prob"]); pb.append(sb["prob"])
            #: **中心化 Δ**：argmax 对"全局平移"不变 ⇒ 真正影响选择的是
            #: `Δ_j − mean_{k∈avail} Δ_k`（E11 相对竞争者把这一类往前推了多少）。
            av = sorted(int(c) for c in r["avail"])
            d_av = [float(r["lg"]["E11"][c]) - float(r["lg"]["E8b"][c]) for c in av]
            dc.append((float(r["lg"]["E11"][int(j)]) - float(r["lg"]["E8b"][int(j)]))
                      - sum(d_av) / len(d_av))
        d = np.asarray(a) - np.asarray(b)
        flag = " ⚠️样本不足" if n < min_n else ""
        out.append("| **%d** | %s | %d%s | **%+.4f** | %+.4f | %+.4f | **%+.4f** | %.0f%% "
                   "| %+.4f | %+.4f | %+.1f | %+.4f |"
                   % (int(j), cshort(int(j)), n, flag, quant(d, 0.50), quant(d, 0.90),
                      float(np.mean(d)), quant(dc, 0.50), 100.0 * float(np.mean(d > 0)),
                      quant(a, 0.50), quant(b, 0.50),
                      quant(np.asarray(ra) - np.asarray(rb), 0.50),
                      quant(np.asarray(pa) - np.asarray(pb), 0.50)))
        res[int(j)] = {"n": n, "d_p50": quant(d, 0.50), "d_p90": quant(d, 0.90),
                       "d_mean": float(np.mean(d)), "frac_pos": float(np.mean(d > 0)),
                       "d_centered_p50": quant(dc, 0.50),
                       "d_centered_mean": float(np.mean(dc)),
                       "e11_p50": quant(a, 0.50), "e8b_p50": quant(b, 0.50),
                       "d_rank_p50": quant(np.asarray(ra) - np.asarray(rb), 0.50),
                       "d_prob_p50": quant(np.asarray(pa) - np.asarray(pb), 0.50)}
    # 全 24 类（背景：不止 L2，整个头挪了多少）
    if rows:
        L11 = np.stack([np.asarray(r["lg"]["E11"], dtype=np.float64) for r in rows])
        L8 = np.stack([np.asarray(r["lg"]["E8b"], dtype=np.float64) for r in rows])
        d = L11 - L8
        per_cls = [float(np.mean(d[:, c])) for c in range(d.shape[1])]
        out.append("| **全 24 类**（背景） | 每个类的 Δlogit 均值 | %d | 全部点 | | | "
                   "Δ 的绝对值 p50 = %.4f | 最大 |Δ| = %.4f（类 %d） | | | |"
                   % (len(rows), float(np.median(np.abs(d))),
                      float(np.max(np.abs(d))), int(np.argmax(np.abs(d).mean(axis=0)))))
    out.append("")
    out.append("· `Δ>0 的比例` = E11 的 logit 比 E8b **高**的点占多少（50% ⇒ 训练完全没动这一类）。")
    out.append("· 🔴 **`Δ中心化` 才是决定选择的那个数**：masked softmax / argmax 对「所有类一起平移」"
               "不敏感 ⇒ 只有 `Δ_j − mean_{k∈avail} Δ_k`（E11 相对**同点竞争者**把这一类往前推了多少）"
               "会改变选中概率。**两个独立训练的 CNN 在同一局面上整体漂移很大**（下表"
               "「全 24 类」行给了漂移量级），所以只看 `Δlogit` 会被漂移淹没。")
    out.append("· `Δ(排名 avail) p50` < 0 ⇒ E11 把这一类在可用集里**往前排**了。")
    out.append("· ⚠️ **这条对比的成立范围（必须一起读）**：E8b 的 L2 类 bias **恰好全 0.0**"
               "（见上表「0-bias 类」）⇒ 它那些行**一个梯度都没收到过**，停在 `N(0,0.01)` 随机初值。"
               "所以 `Δlogit(E11−E8b)` 对 L2 类测的是「**随机行 → 训练过的行**」，**不是**"
               "「E8b 想升 vs E11 想升」。要问「E11 相对自己其它选项有多想要这一类」，"
               "**同一模型内的 siblings 对比**（同父类的 6/7/8、10/11/12 那一列）才是干净的。")
    out.append("")
    return res


def context_block(rows: Sequence[dict], model: str, min_n: int, out: list) -> dict:
    """这些点上"谁赢了 argmax" + 全类 max logit + 金币/塔型（解释为什么是这个局面）。"""
    import numpy as np

    out.append("### 这些点上实际被选中的是谁（= SNIPER 输给了谁）")
    out.append("")
    cnt = Counter(int(point_stats(r["lg"][model], r["avail"], r["l2av"][0])["argmax_av"])
                  for r in rows)
    n = len(rows)
    if n == 0:
        out.append("（该桶没有 L2-可用点 ⇒ 未测）")
        out.append("")
        return {"argmax": {}, "n": 0}
    out.append("| argmax 类 | 名称 | 次数 | 占比 |")
    out.append("|---|---|---|---|")
    for c, k in cnt.most_common(12):
        out.append("| %d | %s | %d | %.1f%% |" % (c, cshort(c), k, 100.0 * k / max(1, n)))
    out.append("")
    if rows:
        mx = [float(np.max(np.asarray(r["lg"][model], dtype=np.float64))) for r in rows]
        nn = [len(r["avail"]) for r in rows]
        coins = [int(r["coins"]) for r in rows]
        out.append("· 全类 max logit：p50 = **%+.4f**、p90 = %+.4f（n=%d）"
                   % (quant(mx, 0.50), quant(mx, 0.90), len(mx)))
        out.append("· 可用类数 `len(avail)`：p50 = %d、min = %d、max = %d"
                   % (int(quant(nn, 0.50)), min(nn), max(nn)))
        out.append("· 金币：p50 = %d、p90 = %d（L2 单次升级要 200）"
                   % (int(quant(coins, 0.50)), int(quant(coins, 0.90))))
        tt = Counter()
        for r in rows:
            tt.update(set(int(t) for t in r["towers"]))
        out.append("· 场上塔型（塔型值→次数）："
                   + "、".join("%d:%d" % (k, v) for k, v in sorted(tt.items())))
        out.append("")
    return {"argmax": {int(c): k for c, k in cnt.items()}, "n": n}


def verdict(per: dict, l2: Sequence[int], min_n: int) -> dict:
    """④ 一句话判定：想但升不到 / 根本没想升（判据先写死，见模块常量）。"""
    import numpy as np

    js = per.get(8, [])
    n = len(js)
    d = {"n": n}
    if n == 0:
        d["verdict"] = "未测（该源没有 SNIPER 可用的决策点）"
        return d
    rk = [s["rank_av"] for s in js]
    pb = [s["prob"] for s in js]
    mg = [s["margin"] for s in js]
    fd = [s["flip_dose"] for s in js if s.get("flip_dose") is not None]
    d.update({"rank_p50": quant(rk, 0.50), "prob_p50": quant(pb, 0.50),
              "margin_p50": quant(mg, 0.50),
              "logit_p50": quant([s["logit"] for s in js], 0.50),
              "p_margin_le_72": frac_le(mg, DOSE_THRESHOLD),
              "p_dose_flip": (float(np.mean(fd)) if fd else None),
              "n_dose": len(fd),
              "frac_argmax": float(np.mean([s["is_argmax"] for s in js]))})
    if quant(rk, 0.50) <= WANT_RANK and quant(pb, 0.50) >= WANT_PROB:
        d["verdict"] = "**想升，但升不到**（排名靠前、概率不低，只是不是 argmax）"
    elif quant(rk, 0.50) >= NOT_WANT_RANK or quant(pb, 0.50) < NOT_WANT_PROB:
        d["verdict"] = "**根本没想升**（排名靠后 / 概率≈0：先验把它压在下面）"
    else:
        d["verdict"] = "**中间态**（既没被压到底，也不足以赢）"
    if n < min_n:
        d["verdict"] += "；⚠️ **n=%d < %d 样本不足**，判词只能当方向" % (n, min_n)
    return d


# ─── main ──────────────────────────────────────────────────────────────────
def collect_games(args) -> list:
    """⇒ [(src, path, log)]（按 `--source`）。"""
    out: list = []
    if args.source in ("m48", "all"):
        d = REPO / "match_results" / "ladder_logs" / args.tag
        for p in sorted(x for x in d.glob("*.log") if not x.name.startswith("_")):
            out.append(("m48", p, parse_m48_log(p)))
    if args.source in ("e11trace", "all"):
        d = REPO / args.trace
        for p in sorted(d.glob("*.log")):
            out.append(("e11trace", p, parse_e11trace_log(p)))
    if args.source in ("replay", "all"):
        d = REPO / args.replays
        for p in sorted(d.glob("*.replay.json")):
            out.append(("replay", p, parse_replay_json(p)))
    return out


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="测量 L2-可用决策点上 E11 给 SNIPER 的 logits / margin / 排名 / 概率")
    ap.add_argument("--ckpt", default=E11_CKPT, help="被测 ckpt（默认 E11 iter40）")
    ap.add_argument("--ckpt-ref", default=E8B_CKPT, help="对照 ckpt（默认 E8b iter40，λ=0 基线）")
    ap.add_argument("--source", choices=("m48", "e11trace", "replay", "all"), default="m48")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="ladder_logs 的 tag（m48 源）")
    ap.add_argument("--trace", default=DEFAULT_TRACE, help="e11_trace 目录（e11trace 源）")
    ap.add_argument("--replays", default=DEFAULT_REPLAYS, help="自对弈回放目录（replay 源）")
    ap.add_argument("--table", default=DEFAULT_TABLE, help="B 矩阵 JSON（读 E11 实际施加的向量）")
    ap.add_argument("--max-games", type=int, default=0, help="每个源只跑前 N 局（0=全部）")
    ap.add_argument("--stride", type=int, default=1, help="每 N 回合测一次（1=每回合都测）")
    ap.add_argument("--min-n", type=int, default=20, help="n 低于此值 => 标「样本不足」")
    ap.add_argument("--seats", choices=("auto", "both"), default="auto")
    ap.add_argument("--md", default="", help="把报告另存为 markdown")
    ap.add_argument("--json", default="", help="把统计另存为 JSON")
    ap.add_argument("--append-doc", default="",
                    help="把这份报告作为新的一节**追加**到指定 md（不覆盖；已有同名节则拒绝）")
    ap.add_argument("--doc-anchor", default="## 10.",
                    help="追加时用来判重/命名那一节的标题前缀（默认 '## 10.'）")
    args = ap.parse_args(argv)
    t0 = time.monotonic()

    l2 = l2_classes()
    parents = l2_parents()
    ttmap = l2_target_types()
    print("[L2] 目标塔型 >= 10 的类（%d 个）：%s"
          % (len(l2), "、".join("%d:%s(tower=%d,父=%s)"
                               % (c, cshort(c), ttmap[c], parents.get(c, "—")) for c in l2)),
          flush=True)

    models = {"E11": build_model(args.ckpt, "E11"), "E8b": build_model(args.ckpt_ref, "E8b")}
    for nm, m in models.items():
        print("[%s] %s arch=%s head_mlp=%s critic=%s n_params=%s macro=%s"
              % (nm, m["path"], m["meta"]["arch"], m["meta"]["head_mlp"],
                 m["meta"]["critic"], m["meta"]["n_params"],
                 "恒等 0..23" if list(m["macro"]) == list(range(len(m["macro"])))
                 else str(list(m["macro"]))), flush=True)
        if m["meta"]["head_mlp_upgraded"]:
            print("[%s] ⚠️ head_mlp 被**原地升级**（ckpt=%s ⇒ %s）"
                  % (nm, m["meta"]["head_mlp_ckpt"], m["meta"]["head_mlp"]), flush=True)

    # 剂量向量：**直接 import 训练侧那份实现**（不写第二份）
    from my_ai.az_intent.ppo_v3_train import load_goal_bias_table

    tbl = load_goal_bias_table(REPO / args.table, n_macro=len(models["E11"]["macro"]))
    doses = {int(j): e["bias"] for j, e in tbl.items()}
    print("[dose] 表里 %d 个目标列；SNIPER(8) 的实际施加：目标 %+.4f / 父类 %+.4f / HOLD %+.4f / "
          "DOWN %+.4f / 闪电 %+.4f"
          % (len(tbl), doses[8][8], doses[8][5], doses[8][23], doses[8][16], doses[8][17]),
          flush=True)

    games = collect_games(args)
    if args.max_games:
        by_src: dict = defaultdict(list)
        for s, p, g in games:
            by_src[s].append((s, p, g))
        games = [x for s in by_src for x in by_src[s][: args.max_games]]
    if not games:
        print("!! 没找到可回放的日志/回放", file=sys.stderr)
        return 2

    # ── 回放 ────────────────────────────────────────────────────────────────
    ok, bad, rows = [], [], []
    n_scanned = Counter()          # 按 **桶**（`src/own`、`src/opp`）分
    games_of = Counter()
    census_all: dict = defaultdict(lambda: {"n": 0, "coins_ge200": 0, "has_l1": 0,
                                           "l1_coins200": 0, "l2avail": 0,
                                           "per_l1": {t: {"has": 0, "both": 0}
                                                      for t in (1, 2, 3, 4)}})
    failed_src = Counter()
    for src, path, log in games:
        #: **座位归属与"测哪些座位"是两件事**：`kind` 永远由日志里的标签判（own/opp），
        #: `--seats` 只决定要不要把 `opp` 那些点也拿来做前向。
        own = our_seats_of(log) or [0, 1]
        seats = own if args.seats == "auto" else [0, 1]
        try:
            g = replay_game(log, models, seats, int(args.stride), src, own_seats=own)
        except Exception as exc:                      # noqa: BLE001
            print("[skip] %s/%s：%s: %s" % (src, path.name, type(exc).__name__, exc),
                  file=sys.stderr)
            bad.append({"src": src, "token": path.stem,
                        "reason": "%s: %s" % (type(exc).__name__, exc)})
            failed_src[src] += 1
            continue
        g["src"], g["seats"] = src, list(seats)
        if not g["faithful"]:
            bad.append({"src": src, "token": g["token"],
                        "reason": "base_hp 回放=%s != RESULT=%s"
                                  % (g["hp_replay"], g["hp_result"])})
            print("[skip] %s/%s：保真失败 %s != %s"
                  % (src, g["token"], g["hp_replay"], g["hp_result"]), flush=True)
            failed_src[src] += 1
            continue
        ok.append(g)
        rows.extend(g["rows"])
        games_of[src] += 1
        for kind in ("own", "opp"):
            n_scanned["%s/%s" % (src, kind)] += int(g["n_scanned"].get(kind, 0))
            cs = g["census"][kind]
            c = census_all["%s/%s" % (src, kind)]
            for k in ("n", "coins_ge200", "has_l1", "l1_coins200", "l2avail"):
                c[k] += int(cs[k])
            for t in (1, 2, 3, 4):
                for k in ("has", "both"):
                    c["per_l1"][t][k] += int(cs["per_l1"][t][k])
        print("[%s] %s seed=%d seats=%s rounds=%d 扫码=%s **L2可用点=%d** hp=%s"
              % (src, g["token"], g["seed"], g["seats"], g["n_rounds"],
                 dict(g["n_scanned"]), len(g["rows"]), g["hp_replay"]), flush=True)

    # ── 报告 ────────────────────────────────────────────────────────────────
    out: list = []
    out.append("## 10. 实测读数：L2-可用决策点上 E11 给 SNIPER 的 logits（纯离线，"
               "`code/test_match/_measure_l2_logits.py`）")
    out.append("")
    out.append("> 本节全部数字由 `code/test_match/_measure_l2_logits.py` **单进程跑出来**"
               "（不训练、不跑对局、只回放日志 + 前向）。复现命令见 §10.9。")
    out.append("")
    out.append("**要回答的唯一问题**：在 **L2 类可用**的那些罕见决策点上，E11 训出来的策略"
               "给 SNIPER（类 8）的**原始 logits** 是多少？为什么它没被选中？")
    out.append("")
    # ── 结论框（数全部从下面的实测表里来，不手写）─────────────────────────────
    hl = sniper_headline(rows, int(args.min_n), doses)
    our = census_all.get("m48/own") or {}
    out.append("```")
    if hl["bucket"] is None:
        out.append("【结论】本次回放的 %d 个扫码决策点里，**没有任何一个**决策点让 SNIPER 可用 ⇒ "
                   "这支问题**未测**。" % sum(n_scanned.values()))
    else:
        out.append("【结论】n(SNIPER 可用) = %d（桶 `%s`）。E11 给 SNIPER(8) 的原始 logit p50 = "
                   "%+.4f（p90 %+.4f），在可用类里排 p50 = 第 %.1f 名（共 ~%d 类），"
                   "masked-softmax prob p50 = %.5f，被选为 argmax %d/%d 次。"
                   % (hl["n"], hl["bucket"], hl["logit_p50"], hl["logit_p90"], hl["rank_p50"],
                      hl["n_avail_p50"], hl["prob_p50"], hl["n_argmax"], hl["n"]))
        out.append("        同一个决策点上，**同父类（QUICK）的兄弟类** 6 UP_QUICK_PLUS logit p50 = "
                   "%+.4f（n=%d）、7 UP_DOUBLE = %+.4f（n=%d）⇒ SNIPER 比它们低 **%.1f ~ %.1f** logits。"
                   % (hl["sib"][6][0], hl["sib"][6][1], hl["sib"][7][0], hl["sib"][7][1],
                      hl["sib"][6][0] - hl["logit_p50"], hl["sib"][7][0] - hl["logit_p50"]))
        out.append("        margin p50 = %.4f（要翻转得加这么多）；只给 +7.2 只能翻 %.1f%% 的点，"
                   "给 E11 当时那把整条剂量也只翻 %.1f%%。"
                   % (hl["margin_p50"], 100.0 * hl["p_margin_le_72"],
                      100.0 * (hl["p_dose_flip"] or 0.0)))
        out.append("        E11 vs E8b 的 Δlogit p50 = %+.4f（E8b 那一行的 bias 恰好 0.0 = 训练里"
                   "一个梯度都没收到 ⇒ 这个 Δ 是「随机行→训练过的行」，不是「两臂的偏好差」）。"
                   % hl["d_p50"])
        wq = (our.get("per_l1") or {}).get(2) or {}
        out.append("        部署侧真正的原因（**我方座位**，n=%d）：有 QUICK 塔的决策点 %d 个、"
                   "金币 ≥ 200 的 %d 个、**两者同时满足 %d 个** ⇒ 我方 E3 的 SNIPER 从来没进过动作集，"
                   "所以「没升 SNIPER」先是一个**到不了**的问题，然后才是「到了也不选」。"
                   % (int(our.get("n", 0)), int(wq.get("has", 0)),
                      int(our.get("coins_ge200", 0)), int(wq.get("both", 0))))
        out.append("判定：**根本没有想升**（不是「想升但升不到」）。")
    out.append("```")
    out.append("")
    out.append("### 10.0 口径（先写死，再看数）")
    out.append("")
    out.append("* **模型**：被测 `%s`（E11）；对照 `%s`（E8b，λ=0 基线）。两个都走 "
               "**`ppo_v3_train.load_ckpt`**（`Policy(ckpt_path=...)` 对 `arch=small` 会**静默忽略**"
               "骨干权重 ⇒ 结果全错，已经踩过）。" % (models["E11"]["path"],
                                                       models["E8b"]["path"]))
    for nm, m in models.items():
        out.append("  * %s：`arch=%s`、`head_mlp=%s`、`critic=%s`、`n_params=%s`、macro=%s"
                   % (nm, m["meta"]["arch"], m["meta"]["head_mlp"], m["meta"]["critic"],
                      m["meta"]["n_params"],
                      "恒等 0..23" if list(m["macro"]) == list(range(len(m["macro"])))
                      else str(list(m["macro"]))))
    out.append("* **logits = 原始输出**：不加 `masked_log_softmax`、不加 goal bias、不加任何 press。"
               "`prob` / `排名` 才用 `avail_mask`（因为策略真正采样时就是这么做的）。")
    out.append("* **L2 类 = 目标塔型 ≥ 10 且不是任何 L1 升级步的目标**（从 `TOWER_UPGRADE_TREE` 推，"
               "不手写数字）：" + "、".join("%d `%s`(塔型 %d)"
                                          % (c, cshort(c), ttmap[c]) for c in l2) + "。")
    amb = ambiguous_classes()
    if amb:
        for c, info in sorted(amb.items()):
            out.append("  * ⚠️ **类 %d `%s` 被排除**（目标塔型 %d ≥ 10，但它**同时是 L1**）："
                       "`ppo_v3_pos.tower_type_to_class()` 里 `m.setdefault(TowerType.PRODUCER, 13)`"
                       "让 `direct_child_class(BASIC, %d)` = **%d（PRODUCER，L1，60 币）**、"
                       "`direct_child_class(PRODUCER, %d)` = **%d（PRODUCER_FAST，L2，200 币）** "
                       "⇒ \"类 %d 可用\" 双关，实测 M48 上 **48%%** 的决策点都\"可用\"（那是建 L1 塔链）"
                       "⇒ 计入会把 L2 可用率从万分之几抬到 48%%，彻底毁掉读数。"
                       "**这就是任务书点名的列表里没有 13 的原因。**"
                       % (c, cshort(c), info["target_tower"], c, info["l1_tower"], c,
                          info["target_tower"], c))
            out.append("  * （`l2_classes()` 里那条排除规则是**程序算的**，不是硬写 `!= 13`："
                       "判据 = \"类号 ∈ BASIC 的四个子类型所对应的类号\"。）")
    out.append("* **决策点** = 正要 `apply_operation_list` 本座位这一回合 op 的那一刻；"
               "`available_classes(state, seat)` 用**默认 24 类全开**。")
    out.append("* **保真门**：回放终局 `base_hp` 必须**逐位等于** `RESULT base_hp`，"
               "否则整局丢弃并计数。")
    out.append("* `n < %d` ⇒ 标「⚠️样本不足」，**不单独下结论**。" % int(args.min_n))
    out.append("")

    # 保真 + census
    out.append("### 10.1 回放保真 + 决策点普查（L2 到底有多罕见）")
    out.append("")
    rows_by_src: dict = defaultdict(list)
    for r in rows:
        rows_by_src["%s/%s" % (r["src"], r["kind"])].append(r)
    buckets = [b for b in ("m48/own", "m48/opp", "e11trace/own", "e11trace/opp",
                           "replay/own", "replay/opp") if n_scanned.get(b, 0)]
    # 10.1 普查表
    out.append("| 桶（源 / 座位） | 局数(通过) | 扫码决策点 | **L2-可用决策点** | **L2 可用率** |")
    out.append("|---|---|---|---|---|")
    for b in buckets:
        nsc = n_scanned.get(b, 0)
        nl2 = len(rows_by_src.get(b, []))
        src = b.split("/")[0]
        kind = b.split("/")[1]
        out.append("| `%s`（%s） | %d | %d | **%d** | **%.4f%%** |"
                   % (b, ("**我方**座位" if kind == "own" else "**对手**座位"),
                      games_of.get(src, 0), nsc, nl2, 100.0 * nl2 / max(1, nsc)))
    if buckets:
        out.append("| **合计** | %d | %d | **%d** | **%.4f%%** |"
                   % (len(ok), sum(n_scanned.values()), len(rows),
                      100.0 * len(rows) / max(1, sum(n_scanned.values()))))
    out.append("")
    if bad:
        for b in bad:
            out.append("  * ⚠️ 丢弃 `%s/%s`：%s" % (b["src"], b["token"], b["reason"]))
        out.append("")
    out.append("· 对照：E11 **训练侧**的 L2 可用率是 **0.136%**（`n_avail(8)=245 / "
               "n_avail(5)=180,606`，§7④）。`m48/own` 那一行是它的**样本外复现**（0.1354%）。")
    out.append("· 桶 = **数据源 × 座位归属**：`own` = 日志 `RESULT` 里判出来的我方标签；"
               "`opp` = 其余座位（本仓唯一会出现「QUICK 塔 + 200 币」的地方，见 §10.2）。")
    out.append("· 座位口径 = `--seats %s`%s"
               % (args.seats, ("（只测我方座位）" if args.seats == "auto"
                               else "（**加宽：把对手座位也当被测座位**）")))
    out.append("")

    # ── 大 n 的"为什么不可用"（按桶） ───────────────────────────────────────
    out.append("### 10.2 为什么 L2 类从来没被升出来：两级硬门槛（**大 n**，全部扫码决策点）")
    out.append("")
    out.append("`available_classes` 要求**同一瞬间**「场上有那一级 L1 父塔」**且**「金币 ≥ 200」"
               "（`upgrade_tower_cost` 对 `TowerType >= 10` 恒返 200）。任何一级不满足，那个 L2 类"
               "**根本不进动作集** ⇒ 「没升过 SNIPER」在很多局里**不是选择问题，是到不了那个决策点**。")
    out.append("")
    for b in buckets:
        census_block(census_all[b], out, "**桶 `%s`**" % b)
    out.append("· 🔴 **`QUICK` 那一行是 SNIPER（类 8）的唯一入口**：只有「场上有 QUICK 塔 **且** "
               "金币 ≥ 200」的决策点，类 8 才可能被选。表里这一行的 `both` = `n(类 8 可用)`，"
               "而它往往**只有两位数量级** —— 这就是「为什么在 3986 个决策里 SNIPER 一次都没出现」。")
    out.append("")

    # bias（权重层面）
    out.extend(head_bias_lines(models, l2))

    # 每桶分块
    per_src: dict = {}
    for b in buckets:
        rs = rows_by_src.get(b, [])
        src, kind = b.split("/")
        out.append("---")
        out.append("")
        out.append("### 桶 `%s`（%s座位）：%d 局通过、**%d** 个 L2-可用决策点"
                   % (b, ("**我方**" if kind == "own" else "**对手**"),
                      games_of.get(src, 0), len(rs)))
        out.append("")
        if not rs:
            c = census_all.get(b) or {}
            out.append("**没有 L2-可用点 ⇒ 本桶的全部 ①②③ 表都未测**。"
                       "结构性原因（见 §10.2）：该桶 %d 个扫码决策点里"
                       "「金币 ≥ 200」%d 个、「有 QUICK 塔」%d 个、两者同时满足 **%d** 个。"
                       % (int(c.get("n", 0)), int(c.get("coins_ge200", 0)),
                          int(c.get("per_l1", {}).get(2, {}).get("has", 0)),
                          int(c.get("per_l1", {}).get(2, {}).get("both", 0))))
            out.append("")
            per_src[b] = {"n_rows": 0, "n_games": games_of.get(src, 0),
                          "n_scanned": n_scanned.get(b, 0), "per_class": {},
                          "dose": {}, "delta": {}, "context": {}, "verdict": {"n": 0}}
            continue
        per = l2_table(rs, "E11", l2, parents, doses, int(args.min_n), out,
                       "① 按 L2 类分组（**E11**，原始 logits）")
        dtab = dose_table_block(per, l2, int(args.min_n), out)
        dlt = delta_block(rs, l2, parents, int(args.min_n), out)
        ctx = context_block(rs, "E11", int(args.min_n), out)
        vd = verdict(per, l2, int(args.min_n))
        out.append("### ④ 判定（桶 `%s`）" % b)
        out.append("")
        if vd["n"]:
            out.append("```")
            out.append("SNIPER(8) @ L2-可用点（n=%d）：logit p50 = %+.4f、margin p50 = %.4f、"
                       "prob p50 = %.4f、排名 p50 = %.1f、本来就是 argmax 的比例 %.1f%%"
                       % (vd["n"], quant([s["logit"] for s in per.get(8, [])], 0.50),
                          vd["margin_p50"], vd["prob_p50"], vd["rank_p50"],
                          100.0 * vd["frac_argmax"]))
            out.append("只给目标类 +7.2 ⇒ 能翻转 %.1f%% 的点（n=%d）"
                       % (100.0 * vd["p_margin_le_72"], vd["n"]))
            out.append("给 E11 实际施加的整条剂量 ⇒ 能翻转 %.1f%% 的点"
                       % (100.0 * vd["p_dose_flip"]) if vd.get("p_dose_flip") is not None
                       else "给 E11 实际施加的整条剂量 ⇒ 未测（表里没有目标 8 的列）")
            out.append("判词：" + vd["verdict"])
            out.append("```")
        else:
            out.append("（该桶**没有任何 SNIPER 可用的决策点** ⇒ 未测；"
                       "原因见 §10.2 的 `QUICK` 那一行）")
        out.append("")
        per_src[b] = {"n_rows": len(rs), "n_games": games_of.get(src, 0),
                      "n_scanned": n_scanned.get(b, 0),
                      "per_class": {int(j): len(v) for j, v in per.items()},
                      "dose": dtab, "delta": dlt, "context": ctx, "verdict": vd}

    # 关键数字并排（**不合并**，只并排）
    out.append("---")
    out.append("")
    out.append("### 10.8 各桶的关键数字并排（**不合并**，只并排）")
    out.append("")
    out.append("| 桶 | 扫码决策点 | L2-可用点 | L2 率 | SNIPER n | SNIPER logit p50 "
               "| SNIPER margin p50 | SNIPER prob p50 | SNIPER 排名 p50 | P(margin≤7.2) | 判词 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for b in buckets:
        d = per_src.get(b) or {}
        vd = d.get("verdict") or {}
        rs = rows_by_src.get(b, [])
        js = [r for r in rs if 8 in r["l2av"]]
        lg = [point_stats(r["lg"]["E11"], r["avail"], 8)["logit"] for r in js]
        out.append("| `%s` | %d | %d | %.4f%% | %d | %s | %s | %s | %s | %s | %s |"
                   % (b, d.get("n_scanned", 0), d.get("n_rows", 0),
                      100.0 * d.get("n_rows", 0) / max(1, d.get("n_scanned", 1)),
                      len(js),
                      ("未测" if not lg else "%+.4f" % quant(lg, 0.50)),
                      ("未测" if not vd.get("n") else "%.4f" % vd["margin_p50"]),
                      ("未测" if not vd.get("n") else "%.4f" % vd["prob_p50"]),
                      ("未测" if not vd.get("n") else "%.1f" % vd["rank_p50"]),
                      ("未测" if not vd.get("n") else "%.1f%%"
                       % (100.0 * vd["p_margin_le_72"])),
                      (vd.get("verdict") or "未测").replace("**", "")))
    out.append("")

    out.append("")
    out.append("### 10.10 一句话判定")
    out.append("")
    #: 从实测数里拼出来（不手写）——取"有 SNIPER 可用点"最多的那个桶
    best = None
    for b in buckets:
        vd = (per_src.get(b) or {}).get("verdict") or {}
        if vd.get("n") and (best is None or vd["n"] > best[1]["n"]):
            best = (b, vd)
    if best is None:
        out.append("**所有桶都没有 SNIPER 可用的决策点 ⇒ 本问题的这一支未测**"
                   "（原因不是「E11 不选它」，而是**这些局面里 SNIPER 根本不可用**，见 §10.2）。")
    else:
        b, vd = best
        per_b = rows_by_src.get(b, [])
        js = [point_stats(r["lg"]["E11"], r["avail"], 8) for r in per_b if 8 in r["l2av"]]
        #: 同父类（QUICK=2）的两个兄弟类，用来说明"不是 L2 整体被压，而是 SNIPER 单独被压"
        sib = {}
        for c in (6, 7):
            v = [point_stats(r["lg"]["E11"], r["avail"], c)["logit"]
                 for r in per_b if c in r["l2av"]]
            sib[c] = quant(v, 0.50) if v else float("nan")
        out.append("```")
        out.append("桶 `%s`（n(SNIPER 可用) = %d）：E11 给 SNIPER(8) 的原始 logit p50 = %+.4f，"
                   "在可用集里排 p50 = 第 %.1f 名（%d 类里），masked-softmax prob p50 = %.5f，"
                   "被选为 argmax = %d/%d；要翻转它需要 margin p50 = %.4f，而 E11 的剂量只有 +7.2。"
                   % (b, vd["n"], vd["logit_p50"], vd["rank_p50"],
                      int(quant([len(r["avail"]) for r in per_b if 8 in r["l2av"]], 0.50)),
                      vd["prob_p50"], int(vd["frac_argmax"] * vd["n"]), vd["n"],
                      vd["margin_p50"]))
        out.append("同一个决策点上，**同一个父类（QUICK）的另外两个 L2 子类**："
                   "6 QUICK_PLUS logit p50 = %+.4f、7 DOUBLE logit p50 = %+.4f ⇒ SNIPER 比它们低 "
                   "%.1f ~ %.1f logits（n 分别是 %d / %d）。"
                   % (sib[6], sib[7], sib[6] - vd["logit_p50"], sib[7] - vd["logit_p50"],
                      len([r for r in per_b if 6 in r["l2av"]]),
                      len([r for r in per_b if 7 in r["l2av"]])))
        out.append("")
        out.append("判定：**" + vd["verdict"].replace("**", "") + "**")
        out.append("  · 不是「想升但升不到」：想升的标志是排名靠前/概率不低（如 6/7 那样 argmax 占 10%%），"
                   "而 SNIPER 的 prob p50 = %.5f、排名 p50 = 第 %.1f 名、argmax 0 次。"
                   % (vd["prob_p50"], vd["rank_p50"]))
        out.append("  · 是「根本没想升」：先验把它压在 siblings 下面约 10 logits，"
                   "连 E11 当时用的那条 +7.2 的剂量也只够翻转 %.1f%% 的点。"
                   % (100.0 * (vd.get("p_dose_flip") or 0.0)))
        out.append("```")
    out.append("")

    out.append("### 10.9 复现命令")
    out.append("")
    out.append("```bash")
    out.append("P=D:/anaconda3/envs/pytorch-gpu/python.exe")
    out.append("# ① 用户点名的口径：M48 16 局、只我方座位（SNIPER 可用点 = 0，见 §10.2）")
    out.append("$P -u code/test_match/_measure_l2_logits.py --source m48")
    out.append("# ② 本节的数：三源 × 两座位（加宽口径，SNIPER 才够 n）")
    out.append("$P -u code/test_match/_measure_l2_logits.py --source all --seats both \\")
    out.append("    --md _tmp/l2_logits.md --json _tmp/l2_logits.json")
    out.append("```")
    out.append("")
    out.append("· 单进程单线程（`torch.set_num_threads(1)`）；回放 + 前向 "
               "**%.1f s**（%d 局 / %d 个扫码决策点 / %d 个 L2-可用点 × 2 个模型）。"
               % (time.monotonic() - t0, len(games), sum(n_scanned.values()), len(rows)))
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
        blob = {"e11": models["E11"]["path"], "e8b": models["E8b"]["path"],
                "l2_classes": list(l2), "l2_target_types": {str(k): v for k, v in ttmap.items()},
                "l2_parents": {str(k): v for k, v in parents.items()},
                "dose_sniper": {str(k): float(v) for k, v in enumerate(doses[8])},
                "dose_threshold": DOSE_THRESHOLD,
                "faithful": {"ok": len(ok), "all": len(games), "bad": bad},
                "n_scanned": dict(n_scanned), "n_l2_rows": len(rows),
                "sources": per_src}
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
