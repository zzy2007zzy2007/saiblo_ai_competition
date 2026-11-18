"""PPO v3 · M0 —— 最小训练骨架：24 类 + 直接子类型升级 + 分层定位 + aux reward + MC-PPO。

设计 `docs/ppo_design_20261117.md`：
* **§3.3.1 关意图解码（两部分）**：① 升级 = "升到 `TOWER_UPGRADE_TREE[current]` 里的**直接子类型**"
  （不再"朝目标塔型走一步"，所以类 2 与类 1 不再塌成同一个 op）；② 超武必须**当场买得起**
  （金币进 mask，`intent_decoding=False` 语义），**不自动拆塔凑钱** ⇒ **24 槽位与 op 一一对应，无需去重**；
* **§3.3.2 分层定位**：建塔(0)/闪电(17) 用 `light_s1hp` 现算 Δhp（H=32）；升级(1-15)/降级(16)/
  EMP(18)/偏转(19)/闪避(20) 用官方 `ActionCatalog` 的打分 argmax（只 import，不改 submodule）；21/22 无位置；
* **§3.5 方案 B**：动作空间默认**全部 24 类**（收缩版 7 项只作 M2 对照臂，env 可切）；
* **§5.4 aux reward 默认开启**：`aux_t = λ·(Q(s_t,a_t) − mean_{合法类} Q(s_t,·))`，进 `r` 而不是 V-shaping。

与老管线（`code/my_ai/ppo_train.py`，**未修改**）的三条结构性差异：
* **B1（致命）**：`logp_old` 是 buffer 的**一列**（rollout 时算好、与下标绑定）；update 里唯一
  的下标来源是 `perm`/`mb` ⇒ `board[mb]` 与 `logp_old[mb]` 同源 ⇒ epoch0 的 ratio 恒 1；
* **B2（重）**：`masked_log_softmax()` 是**唯一** logπ 入口，mask 在 softmax **之前**；
* **B3（重）**：单动作/回合；动作集 = "类合法 ∧ 直接子类型存在 ∧ `can_apply` 通过"，
  24 槽位与 op **一一对应**（空地上 1-15 因"无塔可升"被过滤）⇒ 采到的动作必然可执行，
  每回合只有**被执行的那一个**进 buffer。

⚠️ **性能纪律**：位置层很贵（建塔 s1hp ≈169 ms、闪电 70-118 ms）⇒ **只给"被采到的那个类"算位置**
（`decode_action`），**绝不对 24 个类全算**（`available_classes` 是便宜且**精确**的可用性判定）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ─── 常量 ───────────────────────────────────────────────────────────────────
NUM_CLASSES = 24                      # 0-22 动作类 + 23 = HOLD（= decoder.NUM_CLASSES）
HOLD_CLS, BUILD_CLS, DOWNGRADE_CLS = 23, 0, 16
SUPER_WEAPON_CLASSES = (17, 18, 19, 20)
TUPGRADE_CLASSES = tuple(range(1, 16))
BASE_UPGRADE_CLASSES = (21, 22)
MACRO_ENV, CLASSES_ENV = "AZAI_PPO_V3_MACRO", "AZAI_PPO_V3_CLASSES"
AUX_ENV = "AZAI_PPO_V3_AUX_LAMBDA"
AUX_LAMBDA_DEFAULT = 0.1
AUX_CKPT = _REPO_ROOT / "checkpoints" / "qmlp_leaf_stats42_search.pt"
DEFAULT_MACRO_CLASSES = tuple(range(NUM_CLASSES))          # §3.5 方案 B：全部 24 类
CONSERVATIVE_MACRO_CLASSES = (HOLD_CLS, BUILD_CLS, 17, 18, 19, 20, 1)   # M2 对照臂
DEFAULT_CKPT = _REPO_ROOT / "checkpoints" / "posnet_A_k5_m32.pt"
BOARD_SHAPE = (28, 19, 19)
#: s1hp 的视界（设计 §3.3.2 = H32）。**测试可以把这个模块属性调小**（每格成本 ∝ H）。
S1HP_H = int(os.environ.get("AZAI_PPO_V3_S1HP_H",
                            os.environ.get("AZAI_S1HP_H", "32")))
CLASS_SHORT: dict[int, str] = {        # 24 类短名（语义全表见交付文档 §1）
    0: "BUILD_BASIC", 1: "UP_HEAVY", 2: "UP_HEAVY_PLUS", 3: "UP_ICE", 4: "UP_BEWITCH",
    5: "UP_QUICK", 6: "UP_QUICK_PLUS", 7: "UP_DOUBLE", 8: "UP_SNIPER", 9: "UP_MORTAR",
    10: "UP_MORTAR_PLUS", 11: "UP_PULSE", 12: "UP_MISSILE", 13: "UP_PRODUCER_FAST",
    14: "UP_PRODUCER_SIEGE", 15: "UP_PRODUCER_MEDIC", 16: "DOWNGRADE", 17: "LIGHTNING",
    18: "EMP", 19: "DEFLECTOR", 20: "EVASION", 21: "UP_BASE_SPEED", 22: "UP_BASE_ANT",
    23: "HOLD"}
REQUIRED_LOG_FIELDS: tuple[str, ...] = (   # `update()` 必须返回的字段（dry-run 逐项核对）
    "ratio_p50", "ratio_p99", "ratio_dev_max", "clip_frac", "approx_kl", "entropy", "loss_pi",
    "grad_norm", "adv_mean", "adv_std", "adv_mean_seat0", "adv_mean_seat1", "adv_std_seat0",
    "adv_std_seat1", "n_seat0", "n_seat1", "seat_imbalance", "adv_mean_after_norm",
    "aux_lambda", "aux_abs_sum", "r_abs_sum", "aux_over_r", "head_stats",
    "n", "epochs", "n_minibatch", "applied")

# ─── 1. 动作空间开关（默认全部 24 类） ──────────────────────────────────────
def class_semantics(cls: int) -> str:
    if not 0 <= int(cls) < NUM_CLASSES:
        raise ValueError(f"类号越界：{cls}（合法 0..{NUM_CLASSES - 1}）")
    return CLASS_SHORT[int(cls)]

def _parse_class_list(raw: str, env: str) -> tuple[int, ...]:
    """`"23,0,17"` → `(23,0,17)`；越界/重复/缺 HOLD 全部崩（不静默降级成默认集）。"""
    parts = [p.strip() for p in str(raw).replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{env} 是空串；不设置即为默认")
    out: list[int] = []
    for p in parts:
        try:
            c = int(p)
        except ValueError as exc:
            raise ValueError(f"{env}: 无法解析类号 {p!r}（要逗号分隔整数）") from exc
        if not 0 <= c < NUM_CLASSES:
            raise ValueError(f"{env}: 类号 {c} 越界（要 0..{NUM_CLASSES - 1}）")
        if c in out:
            raise ValueError(f"{env}: 类号 {c} 重复（{out}）")
        class_semantics(c)
        out.append(c)
    if HOLD_CLS not in out:
        raise ValueError(f"{env}: 必须含 HOLD({HOLD_CLS})，否则回合无兜底动作")
    return tuple(out)

def macro_classes() -> tuple[int, ...]:
    """logits 的**槽位序**（默认全部 24 类；`AZAI_PPO_V3_MACRO` 可切收缩版做对照）。"""
    raw = os.environ.get(MACRO_ENV, "").strip()
    return _parse_class_list(raw, MACRO_ENV) if raw else tuple(DEFAULT_MACRO_CLASSES)

def allowed_classes() -> frozenset[int]:
    """允许进入动作集的类（`AZAI_PPO_V3_CLASSES`，默认全 24）。"""
    raw = os.environ.get(CLASSES_ENV, "").strip()
    return frozenset(_parse_class_list(raw, CLASSES_ENV)) if raw else frozenset(range(NUM_CLASSES))

def aux_lambda() -> float:
    """aux reward 的 λ（`AZAI_PPO_V3_AUX_LAMBDA`，默认 0.1；0 = 关）。"""
    raw = os.environ.get(AUX_ENV, "").strip()
    if not raw:
        return float(AUX_LAMBDA_DEFAULT)
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{AUX_ENV}: 无法解析 {raw!r}（要浮点数）") from exc

# ─── 2. 塔型 ↔ 类号（直接子类型用；PRODUCER 没有通道 ⇒ 归 13，与 qnet_action 同口径） ──
_TOWER_TYPE_TO_CLASS: dict[int, int] | None = None

def tower_type_to_class() -> dict[int, int]:
    """`TowerType` 值 → 类号。与 `qnet_action._tower_type_to_class` **同口径**
    （`CHANNEL_TO_TOWER_TYPE` 的逆 + `PRODUCER(4) → 13` 的回落）。"""
    global _TOWER_TYPE_TO_CLASS
    if _TOWER_TYPE_TO_CLASS is None:
        from SDK.utils.constants import TowerType
        from my_ai.decoder import CHANNEL_TO_TOWER_TYPE

        m = {int(t): int(c) for c, t in CHANNEL_TO_TOWER_TYPE.items()}
        m.setdefault(int(TowerType.PRODUCER), 13)   # PRODUCER 无位置网通道 ⇒ 归到 13（官方同口径）
        _TOWER_TYPE_TO_CLASS = m
    return _TOWER_TYPE_TO_CLASS

def direct_child_types(tower_type: Any) -> tuple[int, ...]:
    """`TOWER_UPGRADE_TREE[current]` 的**直接子类型**（这就是"关掉意图解码"的关键）。"""
    from SDK.utils.constants import TOWER_UPGRADE_TREE

    return tuple(int(t) for t in TOWER_UPGRADE_TREE.get(tower_type, ()))

def direct_child_class(tower_type: Any, cls: int) -> int | None:
    """若 `cls` 是 `tower_type` 的直接子类型所对应的类 ⇒ 返回该子类型值，否则 `None`。"""
    m = tower_type_to_class()
    for child in direct_child_types(tower_type):
        if m.get(child) == int(cls):
            return int(child)
    return None

# ─── 3. 位置层（§3.3.2：0/17 用 s1hp；其余用官方候选生成器的**朴素打分**；可注入） ──
POS_SOURCE_ENV, POS_RERANK_ENV = "AZAI_PPO_V3_POS_SOURCE", "AZAI_PPO_V3_POS_RERANK"
_CATALOG: Any = None

def _catalog() -> Any:
    """官方 `ActionCatalog`（只读 import；懒加载 + 缓存）。**只用它的候选生成器**，不调 `build()`。"""
    global _CATALOG
    if _CATALOG is None:
        from SDK.utils.actions import ActionCatalog

        _CATALOG = ActionCatalog(max_actions=96)
    return _CATALOG

def pos_source() -> str:
    """`AZAI_PPO_V3_POS_SOURCE`：`s1hp`（默认，0/17 走现算 Δhp）| `catalog`（全部走官方案例打分）。"""
    raw = os.environ.get(POS_SOURCE_ENV, "s1hp").strip().lower()
    if raw not in ("s1hp", "catalog"):
        raise ValueError(f"{POS_SOURCE_ENV} 只能是 s1hp/catalog，收到 {raw!r}")
    return raw

def pos_rerank() -> bool:
    """`AZAI_PPO_V3_POS_RERANK=1`：走 `build(rerank=True)` 的"一步推演重排"（**对照臂，默认关**）。

    ⚠️ 它把成本从"亚毫秒/类"抬到"候选数 × (敌方候选生成 + clone + evaluate)"（平方级，
    `SDK/utils/actions.py:234-262`），**只在做 A/B 时开**。默认 0 = 朴素打分。
    """
    return os.environ.get(POS_RERANK_ENV, "0").strip().lower() in ("1", "on", "true", "yes")

def _position_mask(state: Any, player: int) -> np.ndarray:
    from my_ai.decoder import make_position_masks

    return make_position_masks(state, int(player))

def _pos_build(state: Any, player: int, cls: int = 0) -> tuple[int, int, int] | None:
    """建塔落点：`s1hp`（决策时现算 Δhp，H=32）——**证据**：真对局 83.6% vs 战略序。"""
    from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp
    from SDK.utils.constants import OperationType

    cells = _position_mask(state, player)[BUILD_CLS]
    scores = score_cells_s1hp(state, player, cells, horizon=S1HP_H,
                              make_op=make_build_op, prescreen=False)
    if not scores:
        return None
    (x, y), _v = max(scores.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
    return (int(OperationType.BUILD_TOWER), int(x), int(y))     # op=11，不是通道 0

def _pos_lightning(state: Any, player: int, cls: int = 17) -> tuple[int, int, int] | None:
    """闪电落点：`s1hp`（H=32，预筛 top-K=24）——**证据**：真对局 75.0% vs 敌蚁最多。"""
    from my_ai.az_intent.light_s1hp import score_cells_s1hp
    from SDK.utils.constants import OperationType

    scores = score_cells_s1hp(state, player, _position_mask(state, player)[17], horizon=S1HP_H)
    if not scores:
        return None
    (x, y), _v = max(scores.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
    return (int(OperationType.USE_LIGHTNING_STORM), int(x), int(y))

def _op_to_pos(op: Any) -> tuple[int, int, int]:
    """`Operation` → `(op_type, arg0, arg1)`（超武/建塔的 arg 就是格；升级是 id+子类型）。"""
    return (int(op.op_type), int(op.arg0), int(op.arg1))

def _op_class(op: Any) -> int | None:
    """`Operation` → 它对应**哪个类**（把官方案例反投影回 24 类，与 `qnet_action.encode_ops` 同口径）。"""
    from SDK.utils.constants import OperationType

    t = int(op.op_type)
    if t == int(OperationType.BUILD_TOWER):
        return BUILD_CLS
    if t == int(OperationType.UPGRADE_TOWER):
        return tower_type_to_class().get(int(op.arg1))
    if t == int(OperationType.DOWNGRADE_TOWER):
        return DOWNGRADE_CLS
    m = {int(OperationType.USE_LIGHTNING_STORM): 17, int(OperationType.USE_EMP_BLASTER): 18,
         int(OperationType.USE_DEFLECTOR): 19, int(OperationType.USE_EMERGENCY_EVASION): 20,
         int(OperationType.UPGRADE_GENERATION_SPEED): 21,
         int(OperationType.UPGRADE_GENERATED_ANT): 22}
    return m.get(t)

def _pos_super_fallback(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """18-20 的兜底：官方候选生成器带**启发式门槛**（`_storm_value>1.5` 等）⇒ 门槛没过时它不给
    bundle。那是"值不值得"不是"合不合法"，所以这里用同一批 `_*_value` 直接 argmax（无门槛）。"""
    from SDK.utils.constants import OperationType

    cat = _catalog()
    if int(cls) == 18:
        cells = [(int(t.x), int(t.y)) for t in state.towers_of(1 - int(player))]
        score, op_type = cat._emp_value, OperationType.USE_EMP_BLASTER
    else:
        cells = [(int(a.x), int(a.y)) for a in state.ants_of(int(player))]
        score = cat._deflector_value if int(cls) == 19 else cat._evasion_value
        op_type = (OperationType.USE_DEFLECTOR if int(cls) == 19
                   else OperationType.USE_EMERGENCY_EVASION)
    if not cells:
        return None
    x, y = max(sorted(cells), key=lambda xy: score(state, int(player), xy[0], xy[1]))
    return (int(op_type), int(x), int(y))

def _bundles_for_class(state: Any, player: int, cls: int) -> list[Any]:
    """**直接调对应的候选生成器**（都返回朴素打分、无 rerank）：不碰 `build()` 的组合候选/去重/重排。"""
    cat = _catalog()
    if cls == BUILD_CLS:
        return cat._build_candidates(state, int(player))
    if cls in TUPGRADE_CLASSES:
        return cat._upgrade_candidates(state, int(player))
    if cls == DOWNGRADE_CLS:
        return cat._downgrade_candidates(state, int(player))
    if cls in SUPER_WEAPON_CLASSES:
        return cat._superweapon_candidates(state, int(player))   # 每武器已内置"格 argmax"
    return []

def _pos_legal_fallback(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """官方候选生成器**没给候选**时的兜底：取"第一个 `can_apply` 通过的合法实例"。

    为什么需要：`_downgrade_candidates` 有 `pressure > 1.5` 的门、`_superweapon_candidates` 有
    `_*_value > 阈值` 的门 —— 那是**启发式偏好**（"值不值得"），不是**合法性**。若因此返回 None，
    就会出现"可用集说可选、decode 却说 None" ⇒ rollout 采到不可执行动作（违反 B3）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    cls, player = int(cls), int(player)
    if cls == BUILD_CLS:
        for (x, y) in HIGHLAND_CELLS[player]:
            op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
            if state.can_apply_operation(player, op):
                return _op_to_pos(op)
        return None
    if cls in TUPGRADE_CLASSES:                     # 直接子类型（关闭意图解码）
        for t in state.towers_of(player):
            child = direct_child_class(t.tower_type, cls)
            if child is None:
                continue
            op = Operation(OperationType.UPGRADE_TOWER, int(t.tower_id), int(child))
            if state.can_apply_operation(player, op):
                return _op_to_pos(op)
        return None
    if cls == DOWNGRADE_CLS:
        for t in state.towers_of(player):
            op = Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id))
            if state.can_apply_operation(player, op):
                return _op_to_pos(op)
        return None
    if cls in SUPER_WEAPON_CLASSES:
        return _pos_super_fallback(state, player, cls)
    return None

def _pos_catalog(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """官方朴素打分 argmax（默认路径）；`pos_rerank()` 时改走 `build(rerank=True)`（对照臂）。"""
    if pos_rerank():
        bundles = _catalog().build(state, int(player), rerank=True)
    else:
        bundles = _bundles_for_class(state, player, cls)
    best: tuple[float, Any] | None = None
    for bundle in bundles:
        if not bundle.operations:            # uild() 的 hold bundle 是空的（rerank 臂会碰到）
            continue
        op = bundle.operations[0]
        if _op_class(op) != int(cls):
            continue
        if best is None or bundle.score > best[0]:
            best = (float(bundle.score), op)
    return _op_to_pos(best[1]) if best is not None else _pos_legal_fallback(state, player, cls)

#: 可注入的位置层（默认空 = 按 `pos_source()`/`POS_RERANK` 分派）。测试按类塞 stub 用。
POS_FN: dict[int, Callable[..., Any]] = {}

def rule_position(state: Any, player: int, cls: int,
                  pos_fn: Callable[..., Any] | None = None) -> tuple[int, int, int] | None:
    """类 → `(op_type, arg0, arg1)`（**确定性**；HOLD/21/22 或无落点 ⇒ `None`）。

    分层（设计 §3.3.2）：**0 建塔 / 17 闪电** = `light_s1hp` 现算 Δhp（H=32，真对局 83.6% / 75.0%）；
    **1-15 升级 / 16 降级 / 18-20 超武** = 官方候选生成器的**朴素打分** argmax
    （`_upgrade_candidates` / `_downgrade_candidates` / `_superweapon_candidates`，
    **不调 `build()`**：它的 `_paired_candidates` + `_rerank_with_one_step_rollout` 是平方级的浪费）；
    **21/22 无位置**。

    `pos_fn` / `POS_FN[cls]`：**可注入**（单测塞 stub ⇒ 不跑 s1hp，整套测试秒级）。

    ⚠️ 返回**引擎 op 口径**（建塔 op=11 而位置网通道=0）；`arg0/arg1` 随 op 变：建塔/超武 =
    `(x,y)`；升级 = `(tower_id, **直接子类型**)`；降级 = `(tower_id,-1)`；基地升级 = `(-1,-1)`。
    ⚠️ **贵**（建塔 s1hp H=32 ≈ 3.8 s/Python 引擎、102 ms/C++ facade；闪电 ≈ 2.3 s / ~60 ms）
    ⇒ **只给"被采到的类"调一次**（`decode_action`），**绝不对 24 类全算**。
    """
    cls, player = int(cls), int(player)
    if cls == HOLD_CLS:
        return None
    if cls in BASE_UPGRADE_CLASSES:
        from SDK.utils.constants import OperationType

        op = (OperationType.UPGRADE_GENERATION_SPEED if cls == 21
              else OperationType.UPGRADE_GENERATED_ANT)
        return (int(op), -1, -1)
    fn = pos_fn if pos_fn is not None else POS_FN.get(cls)
    if fn is not None:
        return fn(state, player, cls)
    if pos_source() == "s1hp" and cls == BUILD_CLS:
        return _pos_build(state, player, cls)
    if pos_source() == "s1hp" and cls == 17:
        return _pos_lightning(state, player, cls)
    return _pos_catalog(state, player, cls)

def _pos_to_operation(pos: tuple[int, int, int] | None) -> Any:
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    if pos is None:
        return None
    op_type, a0, a1 = pos
    if op_type in (int(OperationType.DOWNGRADE_TOWER),
                   int(OperationType.UPGRADE_GENERATION_SPEED),
                   int(OperationType.UPGRADE_GENERATED_ANT)):
        return Operation(OperationType(op_type), a0)     # 无第二参数
    return Operation(OperationType(op_type), a0, a1)     # 建塔/超武 =(x,y)；升级 =(id, 子类型)

def decode_action(state: Any, player: int, cls: int,
                  pos_fn: Callable[..., Any] | None = None) -> Any:
    """**只给一个类**算位置并解码成 `Operation`（rollout 里只对"被采到的类"调一次）。

    合法性（§3.3.1）：① 升级必须是**直接子类型**；② 超武必须**当场买得起**（`can_apply` 查金币，
    `intent_decoding=False` 语义，**不拆塔凑钱**）。返回 `None` = 该类此刻没有可执行实例
    （rollout 应记 fallback=HOLD 并计数）。
    """
    op = _pos_to_operation(rule_position(state, player, cls, pos_fn=pos_fn))
    if op is None:
        return None
    return op if state.can_apply_operation(int(player), op) else None

# ─── 4. 可用动作集（**精确且便宜**：不跑 s1hp/ActionCatalog） ───────────────
def available_classes(state: Any, player: int, *, macro: Sequence[int] | None = None,
                      allowed: frozenset[int] | None = None) -> list[tuple[int, int]]:
    """`[(macro_id, cls)]`：**只列此刻真有可执行实例的类**（HOLD 恒在）。

    判定**不用位置层**（否则每决策 24 次 s1hp = 几秒）：逐类做等价的廉价检查
    （建塔：有空高地格且买得起；升级：有己方塔的**直接子类型**类号吻合且 `can_apply`；
    降级/基地升级：`can_apply`；超武：cd==0 且金币够）⇒ **与 `decode_action` 的成功条件一致**。
    """
    from SDK.utils.constants import (HIGHLAND_CELLS, STRATEGIC_BUILD_ORDER, SUPER_WEAPON_STATS,
                                     OperationType, SuperWeaponType)
    from SDK.backend.model import Operation

    player = int(player)
    cls_list = tuple(macro or macro_classes())
    allow = allowed_classes() if allowed is None else frozenset(int(c) for c in allowed)
    towers = list(state.towers_of(player))
    coins = int(state.coins[player])
    out: list[tuple[int, int]] = []
    for macro_id, cls in enumerate(cls_list):
        cls = int(cls)
        if cls not in allow:
            continue
        if cls == HOLD_CLS:
            out.append((int(macro_id), cls))
            continue
        if cls == BUILD_CLS:                                     # 有空格 + 买得起 + 能落子
            if coins < int(state.build_tower_cost(state.tower_count(player))):
                continue
            if any(state.can_apply_operation(player, Operation(OperationType.BUILD_TOWER, x, y))
                   for (x, y) in HIGHLAND_CELLS[player]):
                out.append((int(macro_id), cls))
            continue
        if cls in TUPGRADE_CLASSES:                               # 直接子类型（**关意图解码**）
            if any(direct_child_class(t.tower_type, cls) is not None
                   and state.can_apply_operation(
                       player, Operation(OperationType.UPGRADE_TOWER, int(t.tower_id),
                                         int(direct_child_class(t.tower_type, cls))))
                   for t in towers):
                out.append((int(macro_id), cls))
            continue
        if cls == DOWNGRADE_CLS:
            if any(state.can_apply_operation(
                    player, Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id)))
                   for t in towers):
                out.append((int(macro_id), cls))
            continue
        if cls in SUPER_WEAPON_CLASSES:              # 冷却 + **当场买得起** + 得有候选落点
            sw = SuperWeaponType(cls - 16)
            # 闪电只需要"冷却好 + 买得起"（s1hp 在任意非 VOID 格都能放）；18-20 还要有候选目标
            targets = (state.towers_of(1 - player) if cls == 18
                       else (state.ants_of(player) if cls in (19, 20) else [True]))
            if (bool(targets) and int(state.weapon_cooldowns[player, sw]) == 0
                    and coins >= int(SUPER_WEAPON_STATS[sw].cost)):
                out.append((int(macro_id), cls))
            continue
        if cls in BASE_UPGRADE_CLASSES:                           # 引擎判级+金币
            op_type = (OperationType.UPGRADE_GENERATION_SPEED if cls == 21
                       else OperationType.UPGRADE_GENERATED_ANT)
            if state.can_apply_operation(player, Operation(op_type)):
                out.append((int(macro_id), cls))
            continue
        raise ValueError(f"类号 {cls} 没有可用性规则（不该发生）")
    return out

def macro_action_list(class_mask: Any = None, player: int = 0, state: Any = None,
                      macro_classes_: Sequence[int] | None = None) -> list[tuple[int, int]]:
    """规格兼容的入口（`class_mask` 参数保留但不使用：可用性由 `available_classes` 精确判定）。"""
    return available_classes(state, player, macro=macro_classes_)

# ─── 5. mask 后 logπ / 熵（B2 的正解） ─────────────────────────────────────
def masked_log_softmax(logits: torch.Tensor, avail_mask: torch.Tensor) -> torch.Tensor:
    """`masked_fill(~mask, -inf)` → `log_softmax`（**mask 在 softmax 之前**；全 mask 断崩）。"""
    logits = torch.as_tensor(logits)
    mask = torch.as_tensor(avail_mask).to(logits.device).bool()
    if mask.shape != logits.shape:
        raise ValueError(f"avail_mask {tuple(mask.shape)} 与 logits {tuple(logits.shape)} 不匹配")
    if not bool(mask.any(dim=-1).all()):
        raise AssertionError("有一行 avail_mask 全是 False（至少要有 HOLD）")
    return F.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)

def masked_entropy(logp: torch.Tensor, avail_mask: torch.Tensor) -> torch.Tensor:
    mask = torch.as_tensor(avail_mask).to(logp.device).bool()
    s = torch.where(mask, logp, torch.zeros_like(logp))     # 非法项换 0，避免 0·(-inf)=NaN
    return torch.where(mask, -torch.exp(s) * s, torch.zeros_like(logp)).sum(dim=-1)

def logprobs_by_macro(policy: "Policy", board: torch.Tensor, stats: torch.Tensor,
                      avail_mask: torch.Tensor, macro_id: torch.Tensor,
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    logp = masked_log_softmax(policy({"board": board, "stats": stats}), avail_mask)
    return logp, logp.gather(1, macro_id.view(-1, 1).long()).squeeze(1)

# ─── 6. aux reward（§5.4：**默认开启**，决策内中心化；Q 只需要类号） ──────
class AuxReward:
    """`aux_t = λ·(Q(s_t,a_t) − mean_{合法类} Q(s_t,·))`。

    * Q 来自 `checkpoints/qmlp_leaf_stats42_search.pt`（`QMlpLeafNet`：`[zstats42, action24] → 1`）；
    * **Q 只需要类号**：`qnet_action.encode_ops` 把 op 映射成 24 维多重集（BUILD→0、UPGRADE→目标塔型的
      类号、DOWNGRADE→16、超武→17-20、基地→21/22、空→23=HOLD）⇒ 类 c 的 Q = 在 c 位放 1 的 one-hot
      （**不需要位置**）⇒ 中心化能对全部合法类算（≤24 次前向，批量后 ~1 ms/决策）；
    * ⚠️ **近似**：Q 是在**部署语义**（`intent_decoding=False` 的"类"）上训练的，v3 把类重定义为
      "直接子类型" ⇒ 语义略有偏移（尤其 PRODUCER 这类跨层目标），读数要按"近似"解释；
    * 加载失败/不匹配 ⇒ `aux = 0` + **warning**（绝不静默崩）。
    """
    def __init__(self, ckpt: str | os.PathLike = AUX_CKPT, lam: float | None = None):
        self.lam = float(aux_lambda() if lam is None else lam)
        self.net = None
        try:
            from my_ai.az_intent.qmlp_leaf import load_qmlp_net

            self.net = load_qmlp_net(str(ckpt))
            self.note = f"Q = {Path(ckpt).name}"
        except Exception as exc:                       # noqa: BLE001 —— 任何失败都退化到 0
            self.note = (f"⚠️ aux=0：Q 网加载失败（{type(exc).__name__}: {exc}）")
            print(f"[ppo_v3][aux] {self.note}", file=sys.stderr, flush=True)
    @torch.no_grad()
    def q_classes(self, stats: torch.Tensor) -> torch.Tensor:
        """`(n,42) → (n,24)`：每个类各算一次 Q（类号 one-hot，不需要位置）。"""
        n = int(stats.shape[0])
        acts = torch.eye(NUM_CLASSES, dtype=torch.float32).repeat(n, 1)
        return self.net(stats.float().repeat_interleave(NUM_CLASSES, dim=0), acts).view(n, NUM_CLASSES)

def aux_for_buffer(reward: torch.Tensor, stats: torch.Tensor, avail_mask: torch.Tensor,
                   macro_id: torch.Tensor, lam: float | None = None,
                   aux: AuxReward | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """把 aux 加到 `reward` 上（**进 return，不是 V-shaping**），返回 `(r', 统计)`。

    中心化是**在合法类集合内**做的（`avail_mask` 就是"当时的合法类"）⇒ `Σ_{a∈legal}(Q−mean)=0`。
    """
    lam_ = float(aux_lambda() if lam is None else lam)
    stats_d: dict[str, float] = {"aux_lambda": lam_, "aux_abs_sum": 0.0, "r_abs_sum": 0.0,
                                 "aux_over_r": 0.0}
    if lam_ == 0.0:
        return reward, stats_d
    aux = aux if aux is not None else AuxReward()
    if aux.net is None:                                # 加载失败 ⇒ 不加，但如实记账
        stats_d["r_abs_sum"] = float(reward.abs().sum())
        return reward, stats_d
    q = aux.q_classes(stats).double()                  # (n, 24)；float64 算中心化（Σ 残差 ~1e-16）
    m = avail_mask.double()
    mean_q = (q * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    a = lam_ * (q - mean_q.unsqueeze(1))
    picked = a.gather(1, macro_id.view(-1, 1).long()).squeeze(1).double()
    stats_d["aux_abs_sum"] = float(picked.abs().sum())
    stats_d["r_abs_sum"] = float(reward.abs().sum())
    stats_d["aux_over_r"] = stats_d["aux_abs_sum"] / max(stats_d["r_abs_sum"], 1e-9)
    return reward + picked, stats_d

# ─── 7. 网络（热启 class_state + 新初始化线性头） ───────────────────────────
class _TinyBackbone(nn.Module):
    """单测用的廉价编码器（不热启；只为把 buffer/PPO 数学跑快）。"""
    def __init__(self, stats_dim: int = 42, latent: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(28, latent, kernel_size=5, stride=4, padding=2)
        self.stats_mlp = nn.Sequential(nn.Linear(stats_dim, latent), nn.ReLU())
    def encode_parts(self, board: torch.Tensor, stats: torch.Tensor):
        return self.conv(board).mean(dim=[2, 3]), self.stats_mlp(stats)

class Policy(nn.Module):
    """策略：热启的 `class_state` 编码器 + **新初始化**的线性头（M 路，默认 M=24）。

    * `backend="full"`：`AntWarNetwork`（`my_ai/network.py`）前半段，键名与
      `checkpoints/posnet_A_k5_m32.pt['class_state']` 完全对齐 ⇒ `strict=True` 逐位热启；骨干默认
      `requires_grad=False`（D4：只训头，头 = 128·M+M 参数）；`backend="tiny"` = 单测用的廉价编码器；
    * **不用 `policy_dropout`(p=0.5)**：直接调 `policy_base` ⇒ 结构上没有 rollout/update 分布不一致
      的入口（B6 类问题）；
    * `head_stats=True`（**默认**）：头输入 `[board_emb(64), stats_emb(64)]`。老类头只看 `board_emb`
      （`network.py:302`）⇒ **看不见金币/fireable**，而"放不放闪电"本质由金币决定。该取值写进每次
      `update()` 的日志（`head_stats` 列）；M2 留 `head_stats=False` 对照臂。
    """
    def __init__(self, macro_classes_: Sequence[int] | None = None, *,
                 ckpt_path: str | os.PathLike | None = None, warm_start: bool | None = None,
                 backbone_trainable: bool = False, head_stats: bool = True,
                 backend: str = "full", stats_dim: int = 42,
                 device: str = "cpu", seed: int = 0):
        super().__init__()
        self.macro_classes = tuple(int(c) for c in (macro_classes_ or macro_classes()))
        self.n_macro = len(self.macro_classes)
        self.head_stats, self.backend = bool(head_stats), str(backend)
        if self.backend not in ("full", "tiny"):
            raise ValueError(f"backend 只能是 full/tiny，收到 {backend!r}")
        warm = (self.backend == "full") if warm_start is None else bool(warm_start)
        if warm and self.backend == "tiny":
            raise ValueError("tiny backend 不支持热启（单测不需要）")
        self.device = torch.device(device)
        if self.backend == "tiny":
            self.hidden, self.enc = 16, _TinyBackbone(stats_dim=stats_dim, latent=16)
        else:
            self.enc = self._build_full_backbone(ckpt_path if warm else None, stats_dim)
            self.hidden = int(getattr(self.enc, "LATENT_DIM"))
        if not backbone_trainable:
            for p in self.enc.parameters():
                p.requires_grad_(False)
        self.class_head = nn.Linear(self.hidden * (2 if self.head_stats else 1), self.n_macro)
        g = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():                    # 近均匀起步（PPO 初值不该有强先验）
            self.class_head.weight.normal_(0.0, 0.01, generator=g)
            self.class_head.bias.zero_()
        self.to(self.device)
    @staticmethod
    def _ckpt_metadata(ckpt: dict) -> dict:
        """从 `class_state` 的形状/元数据反推架构（**不吃 env 开关**）。"""
        sd = ckpt["class_state"]
        nres = len([k for k in sd if k.startswith("resblocks.") and k.endswith("conv1.weight")])
        return {"stats_dim": int(sd["stats_mlp.0.weight"].shape[1]), "num_resblocks": nres,
                "latent_dim": int(sd["initial_conv.0.weight"].shape[0]),
                "num_heads": int(ckpt.get("num_heads", 3)), "gn_groups": int(ckpt.get("gn_groups", 8)),
                "no_bn": bool(ckpt.get("no_bn", False)), "gn": bool(ckpt.get("gn", False))}
    def _build_full_backbone(self, ckpt_path: str | os.PathLike | None, stats_dim: int):
        from my_ai.network import AntWarNetwork

        if ckpt_path is None:
            return AntWarNetwork(num_resblocks=6, num_heads=1, latent_dim=64, stats_dim=stats_dim)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if "class_state" not in ckpt:
            raise ValueError(f"{ckpt_path} 里没有 class_state（不是三网部署格式 ckpt）")
        meta = self._ckpt_metadata(ckpt)
        net = AntWarNetwork(num_resblocks=meta["num_resblocks"], num_heads=meta["num_heads"],
                            latent_dim=meta["latent_dim"], no_bn=meta["no_bn"], gn=meta["gn"],
                            gn_groups=meta["gn_groups"], stats_dim=meta["stats_dim"])
        net.load_state_dict(ckpt["class_state"], strict=True)   # 键名对齐 ⇒ 逐位热启
        return net
    def encode_parts(self, board: torch.Tensor, stats: torch.Tensor):   # (board_emb, stats_emb)
        if self.backend == "tiny":
            return self.enc.encode_parts(board, stats)
        x = self.enc.initial_conv(board)
        for blk in self.enc.resblocks:
            x = blk(x)
        return x.mean(dim=[2, 3]), self.enc.stats_mlp(stats)
    def forward(self, obs: Any) -> torch.Tensor:
        """`obs` = `{"board": (B,28,19,19), "stats": (B,S)}` ⇒ logits `(B, M)`；单样本 ⇒ `(M,)`。"""
        board, stats = (obs["board"], obs["stats"]) if isinstance(obs, dict) else (obs[0], obs[1])
        board = torch.as_tensor(board, dtype=torch.float32)
        stats = torch.as_tensor(stats, dtype=torch.float32)
        single = board.dim() == 3
        if single:
            board, stats = board.unsqueeze(0), stats.unsqueeze(0)
        board_emb, stats_emb = self.encode_parts(board, stats)
        logits = self.class_head(torch.cat([board_emb, stats_emb], dim=-1)
                                 if self.head_stats else board_emb)
        return logits.squeeze(0) if single else logits
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]
    def param_counts(self) -> dict[str, int]:   # 骨干大、头小（冻结骨干 ⇒ 只训 ~3k 参数）
        return {"backbone": int(sum(p.numel() for p in self.enc.parameters())),
                "trainable": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
                "n_macro": int(self.n_macro)}

# ─── 8. buffer（按列存；只有被执行的动作进 buffer） ─────────────────────────
class RolloutBuffer:
    """按列存的 rollout 表（**一行 = 一个被执行过的决策**，B3 的正解）；列：`board, stats, player,
    seat, macro_id, avail_mask, logp_old, reward, round, game_id`。`logp_old` 是**一列**（B1 的正解：
    绝不在训练时按顺序重建）。
    """

    COLUMNS = ("board", "stats", "player", "seat", "macro_id", "avail_mask",
               "logp_old", "reward", "round", "game_id")
    DTYPES = {"board": torch.float32, "stats": torch.float32, "player": torch.int64,
              "seat": torch.int64, "macro_id": torch.int64, "avail_mask": torch.bool,
              "logp_old": torch.float32, "reward": torch.float64, "round": torch.int64,
              "game_id": torch.int64}
    def __init__(self, n_macro: int):
        self.n_macro = int(n_macro)
        self._cols: dict[str, list[torch.Tensor]] = {k: [] for k in self.COLUMNS}
        self._cache: dict[str, torch.Tensor] | None = None
    def add(self, *, board: Any, stats: Any, player: int, seat: int, macro_id: int,
            avail_mask: Any, logp_old: float, reward: float, round: int, game_id: int) -> None:
        row = {"board": board, "stats": stats, "player": player, "seat": seat,
               "macro_id": macro_id, "avail_mask": avail_mask, "logp_old": logp_old,
               "reward": reward, "round": round, "game_id": game_id}
        for k, v in row.items():
            self._cols[k].append(torch.as_tensor(v).to(self.DTYPES[k]).clone())
        self._cache = None
    @classmethod
    def from_arrays(cls, columns: dict[str, Any]) -> "RolloutBuffer":   # 列式数组 ⇒ buffer
        buf = cls(n_macro=int(torch.as_tensor(columns["avail_mask"]).shape[-1]))
        for i in range(int(torch.as_tensor(columns["reward"]).shape[0])):
            buf.add(**{k: columns[k][i] for k in cls.COLUMNS})
        return buf
    def __len__(self) -> int:
        return len(self._cols["reward"])
    def tensors(self) -> dict[str, torch.Tensor]:
        if self._cache is None:
            if len(self) == 0:
                raise ValueError("空 buffer")
            self._cache = {k: torch.stack(self._cols[k]).to(self.DTYPES[k]) for k in self.COLUMNS}
        return self._cache
    def __getattr__(self, name: str) -> torch.Tensor:
        if name in RolloutBuffer.COLUMNS:            # `buf.logp_old` 直接取列
            return self.tensors()[name]
        raise AttributeError(name)

# ─── 9. 回报（γ=1, λ=1 ⇒ 纯 MC；按 game_id+seat 分轨迹） ───────────────────
def compute_returns(buf: "RolloutBuffer | dict[str, Any]", gamma: float = 1.0,
                    lam: float = 1.0) -> torch.Tensor:
    """`G_t`（**float64**）：`b≡0` ⇒ `A_t = G_t`；γ=1 即纯 MC `Σ_{k≥t} r_k`。按 `(game_id, seat)` 分轨迹
    ⇒ **跨局不串**；`λ<1` 需要 `V` 做 bootstrap ⇒ v3 直接拒绝（设计 §5.3.1 闸门未过）。
    """
    if abs(float(lam) - 1.0) > 1e-12:
        raise AssertionError(f"lam={lam} 需要 critic（v3 不训 critic）⇒ 只允许 lam==1.0")
    cols = buf.tensors() if isinstance(buf, RolloutBuffer) else dict(buf)
    rewards = [float(x) for x in torch.as_tensor(cols["reward"]).tolist()]
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (gid, seat) in enumerate(zip(torch.as_tensor(cols["game_id"]).tolist(),
                                        torch.as_tensor(cols["seat"]).tolist())):
        groups.setdefault((int(gid), int(seat)), []).append(i)   # 跨局/跨座位绝不串
    out = torch.zeros(len(rewards), dtype=torch.float64)
    for idxs in groups.values():
        g = 0.0
        for i in reversed(idxs):
            g = rewards[i] + float(gamma) * g
            out[i] = g
    return out

# ─── 10. PPO 更新（B1 的正解写法） ─────────────────────────────────────────
class PPOTrainer:
    """`A = G`（`b≡0`）→ batch 级归一化 → 每 epoch 打乱一次 → 同下标取 `logp_old`。"""
    def __init__(self, policy: Policy, *, lr_head: float = 3e-4,
                 betas: tuple[float, float] = (0.9, 0.95), max_grad_norm: float = 0.5,
                 device: str | None = None, seed: int = 1234):
        self.policy = policy
        self.device = torch.device(device or getattr(policy, "device", "cpu"))
        self.params = policy.trainable_parameters()
        if not self.params:
            raise ValueError("policy 没有可训练参数（骨干全冻结且头也冻结？）")
        self.opt = torch.optim.Adam(self.params, lr=float(lr_head), betas=betas)
        self.max_grad_norm, self.seed = float(max_grad_norm), int(seed)
        self.policy.to(self.device)
    def update(self, buf: RolloutBuffer, epochs: int = 4, minibatch: int = 2048,
               clip: float = 0.2, ent_coef: float = 0.01, lr_head: float = 3e-4,
               apply: bool = True, gamma: float = 1.0, lam: float = 1.0,
               aux: AuxReward | None = None, aux_lam: float | None = None) -> dict[str, Any]:
        """跑 `epochs` 个 epoch 返回日志 dict（字段见 `REQUIRED_LOG_FIELDS`）；`apply=False` 不 step。

        **aux reward 默认开启**（§5.4）：`r' = r + λ·(Q(s,a) − mean_{合法类}Q)`，进 return。
        `aux=None` ⇒ 用默认 ckpt（`AuxReward`，失败即 λ 生效为 0 并 warning）。
        """
        for group in self.opt.param_groups:
            group["lr"] = float(lr_head)
        cols = {k: v.to(self.device) for k, v in buf.tensors().items()}
        n = int(cols["reward"].shape[0])
        if n == 0:
            raise ValueError("空 buffer")
        assert int(cols["avail_mask"].shape[-1]) == self.policy.n_macro, "buffer/policy 的 M 不一致"

        # ① aux 加到**环境奖励**上（进 return，不是 V-shaping）；同时保留 r_env 做座位诊断
        r_env = cols["reward"].double()
        r_eff, aux_stat = aux_for_buffer(r_env, cols["stats"], cols["avail_mask"],
                                         cols["macro_id"], lam=aux_lam, aux=aux)
        adv_raw = compute_returns({**cols, "reward": r_eff}, gamma=gamma, lam=lam)
        # ② **归一化之前**的分座位诊断 —— 用**环境**回报（aux 不是反对称的，会破坏 §7.2.2 的符号检查）
        g_env = compute_returns({**cols, "reward": r_env}, gamma=gamma, lam=lam)
        seat = cols["seat"]
        m0, m1 = seat == 0, seat == 1
        n0, n1 = int(m0.sum()), int(m1.sum())
        log: dict[str, Any] = {
            "n": n, "epochs": int(epochs), "n_minibatch": int(minibatch), "applied": bool(apply),
            "head_stats": bool(getattr(self.policy, "head_stats", False)), **aux_stat,
            "adv_mean": float(adv_raw.mean()), "adv_std": float(adv_raw.std(unbiased=False)),
            "adv_mean_seat0": float(g_env[m0].mean()) if n0 else float("nan"),
            "adv_mean_seat1": float(g_env[m1].mean()) if n1 else float("nan"),
            "adv_std_seat0": float(g_env[m0].std(unbiased=False)) if n0 > 1 else float("nan"),
            "adv_std_seat1": float(g_env[m1].std(unbiased=False)) if n1 > 1 else float("nan"),
            "n_seat0": n0, "n_seat1": n1, "seat_imbalance": abs(n0 - n1) / float(n)}
        if n0 and n1:                       # 两座 A_mean 必须符号相反（核对 diff 符号约定）
            log["seat_sign_opposite"] = bool(np.sign(log["adv_mean_seat0"])
                                             * np.sign(log["adv_mean_seat1"]) < 0)
        # ③ batch 级归一化（去共模 + 统一尺度；**不按座位**，那会改两座相对权重）
        adv = ((adv_raw - adv_raw.mean()) / (adv_raw.std(unbiased=False) + 1e-8)).float()
        log["adv_mean_after_norm"] = float(adv.mean())

        # ④ 每 epoch 打乱一次；minibatch 用**同一批下标**取状态与 logp_old（B1）
        self.policy.eval()
        gen = torch.Generator().manual_seed(self.seed)
        mb_size = max(1, min(int(minibatch), n))
        ratios, kls, ents, losses, grads = [], [], [], [], []
        for _epoch in range(int(epochs)):
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, mb_size):
                mb = perm[start:start + mb_size]
                logp, logp_taken = logprobs_by_macro(
                    self.policy, cols["board"][mb], cols["stats"][mb],
                    cols["avail_mask"][mb], cols["macro_id"][mb])
                log_ratio = logp_taken - cols["logp_old"][mb]
                ratio = torch.exp(log_ratio)
                a = adv[mb]
                l_pi = -torch.min(ratio * a,
                                  torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a).mean()
                ent = masked_entropy(logp, cols["avail_mask"][mb]).mean()
                loss = l_pi - float(ent_coef) * ent
                if apply:
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grads.append(float(torch.nn.utils.clip_grad_norm_(self.params,
                                                                      self.max_grad_norm)))
                    self.opt.step()
                ratios.append(ratio.detach())
                kls.append(float(((ratio.detach() - 1.0) - log_ratio.detach()).mean()))
                ents.append(float(ent.detach()))
                losses.append(float(l_pi.detach()))

        all_ratio = torch.cat(ratios).double()
        dev = (all_ratio - 1.0).abs()
        log.update({"ratio_p50": float(torch.quantile(all_ratio, 0.50)),
                    "ratio_p99": float(torch.quantile(all_ratio, 0.99)),
                    "ratio_dev_max": float(dev.max()),
                    "clip_frac": float((dev > clip).double().mean()),
                    "approx_kl": float(np.mean(kls)),      # k3 估计量（非负）
                    "entropy": float(np.mean(ents)), "loss_pi": float(np.mean(losses)),
                    "grad_norm": float(np.mean(grads)) if grads else None})
        return log

# ─── 11. 合成 buffer / 自检 / dry-run ─────────────────────────────────────
def make_synthetic_buffer(policy: Policy, n_samples: int, *, seed: int = 0, game_len: int = 8,
                          stats_dim: int = 42,
                          board_shape: tuple[int, int, int] = BOARD_SHAPE) -> RolloutBuffer:
    """合成 buffer（**不碰引擎**）：`logp_old` 由当前 policy 现算；座位每局内交替；奖励取 [-3,3]
    整数 ⇒ T4 的望远镜恒等式可逐位精确。
    """
    g = torch.Generator().manual_seed(int(seed))
    n, m = int(n_samples), int(policy.n_macro)
    hold_slot = policy.macro_classes.index(HOLD_CLS)
    boards = torch.randn((n,) + tuple(board_shape), generator=g)
    stats = torch.randn(n, int(stats_dim), generator=g)
    avail = torch.rand(n, m, generator=g) < 0.5
    avail[:, hold_slot] = True                    # HOLD 恒在
    few = avail.sum(dim=1) < 2
    if bool(few.any()):                           # 至少两个可选，logits 才有意义
        avail[few, (hold_slot + 1) % m] = True
    macro_id = torch.multinomial(avail.float() / avail.float().sum(dim=1, keepdim=True),
                                 1, generator=g).squeeze(1)
    with torch.no_grad():
        _logp, taken = logprobs_by_macro(policy, boards, stats, avail, macro_id)
    pos = torch.arange(n) % max(1, int(game_len))
    return RolloutBuffer.from_arrays(
        {"board": boards, "stats": stats, "player": pos % 2, "seat": pos % 2,
         "macro_id": macro_id, "avail_mask": avail, "logp_old": taken.double(),
         "reward": torch.randint(-3, 4, (n,), generator=g).double(),
         "round": pos, "game_id": torch.arange(n) // max(1, int(game_len))})

def _run_selftest(argv: Sequence[str] | None = None) -> int:
    path = _REPO_ROOT / "code" / "test_match" / "test_ppo_v3.py"
    spec = importlib.util.spec_from_file_location("_ppo_v3_selftest", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载单测：{path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(list(argv or [])))

def dry_run(args: argparse.Namespace) -> int:
    """合成 buffer 跑 `iters` 个 iter：核对日志字段、热启逐位、`ratio@epoch0=1`、aux 统计。"""
    t0, ckpt = time.time(), Path(args.ckpt)
    if args.tiny or not ckpt.exists():
        if not args.tiny:
            print(f"[dry-run] ⚠️ 找不到 {ckpt} ⇒ 退回 tiny backend（不热启）", flush=True)
        pol = Policy(backend="tiny", seed=0)
    else:
        cs = torch.load(str(ckpt), map_location="cpu", weights_only=False)["class_state"]
        pol = Policy(ckpt_path=ckpt, warm_start=True, seed=0)
        last = len(pol.enc.resblocks) - 1
        pairs = {"initial_conv.0.weight": pol.enc.initial_conv[0].weight,
                 "resblocks.0.conv1.weight": pol.enc.resblocks[0].conv1.weight,
                 f"resblocks.{last}.conv2.weight": pol.enc.resblocks[-1].conv2.weight,
                 "stats_mlp.0.weight": pol.enc.stats_mlp[0].weight,
                 "policy_base.0.weight": pol.enc.policy_base[0].weight}
        parity = {k: bool(torch.equal(v.detach().cpu(), cs[k].cpu())) for k, v in pairs.items()}
        print(f"[dry-run] 热启逐位相同 = {parity}；head_stats = {pol.head_stats}；骨干全冻结 = "
              f"{all(not p.requires_grad for p in pol.enc.parameters())}", flush=True)
    print(f"[dry-run] macro = {len(pol.macro_classes)} 类 = {pol.macro_classes}；allowed = "
          f"{len(allowed_classes())} 类；M = {pol.n_macro}；head_stats = {pol.head_stats}；"
          f"参数 = {pol.param_counts()}；aux λ = {aux_lambda()}", flush=True)
    aux = AuxReward()
    print(f"[dry-run] {aux.note}", flush=True)
    trainer, logs = PPOTrainer(pol, seed=7), []
    for it in range(int(args.iters)):
        buf = make_synthetic_buffer(pol, int(args.batch), seed=1000 + it)
        log = trainer.update(buf, epochs=int(args.epochs), minibatch=int(args.batch),
                             apply=not args.no_step, aux=aux)
        missing = [k for k in REQUIRED_LOG_FIELDS if k not in log]
        if missing:
            raise AssertionError(f"iter{it}: 日志缺字段 {missing}")
        logs.append(log)
        print(f"[dry-run] iter{it} " + json.dumps(
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in log.items()},
            ensure_ascii=False), flush=True)
    print(f"\n[dry-run] 日志字段（{len(REQUIRED_LOG_FIELDS)} 个，全部存在）："
          f"{', '.join(REQUIRED_LOG_FIELDS)}", flush=True)
    devs = [round(l["ratio_dev_max"], 8) for l in logs]
    seat_means = [(round(l["adv_mean_seat0"], 3), round(l["adv_mean_seat1"], 3)) for l in logs]
    print(f"[dry-run] ratio_dev_max = {devs}；分座位 pre-norm A_mean(环境回报) = {seat_means}；"
          f"aux/|r| = {[round(l['aux_over_r'], 4) for l in logs]}", flush=True)
    if args.log:
        with open(args.log, "w", encoding="utf-8") as fh:
            for it, log in enumerate(logs):
                fh.write(json.dumps({"iter": it, **log}, ensure_ascii=False) + "\n")
        print(f"[dry-run] 日志已写 {args.log}", flush=True)
    print(f"[dry-run] done in {time.time() - t0:.1f}s；warm_start={not args.tiny}", flush=True)
    return 0

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="PPO v3 · M0 骨架（24 类 + 直接子类型 + 分层定位 + aux reward + MC-PPO）")
    ap.add_argument("--selftest", action="store_true", help="跑 code/test_match/test_ppo_v3.py")
    ap.add_argument("--dry-run", action="store_true", help="合成 buffer 跑几个 iter，核对日志字段")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--tiny", action="store_true", help="用廉价编码器（不热启）")
    ap.add_argument("--no-step", action="store_true", help="不 apply（不 backward/step）")
    ap.add_argument("--no-aux", action="store_true", help=f"关掉 aux reward（等价 {AUX_ENV}=0）")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--log", default="", help="把 dry-run 的日志写成 JSONL")
    args, rest = ap.parse_known_args(argv)
    torch.set_num_threads(1)          # 纪律：单线程（不需要 GPU）
    for _s in (sys.stdout, sys.stderr):      # 控制台默认 GBK ⇒ ✓/−/⇒ 会 UnicodeEncodeError
        try: _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass               # noqa: BLE001 —— 不是 TextIOWrapper 就跳过
    if args.no_aux:
        os.environ[AUX_ENV] = "0"
    if args.selftest:
        return _run_selftest(rest)
    if args.dry_run:
        return dry_run(args)
    ap.print_help()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
