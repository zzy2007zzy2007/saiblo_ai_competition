"""PPO v3 · **位置层 + 可用动作集**（M1 的采集器 `collect_game_policy` 直接 import 本模块）。

从 `ppo_v3.py` 拆出来的（设计 §3.3.1/§3.3.2 + 性能硬约束）；`ppo_v3.py` 只留训练器/aux/日志。

## 这份模块负责两件事

1. **可用动作集**（`available_classes`）：**精确且便宜**地判定"此刻哪些类真的有可执行实例"
   —— 只做等价于 `can_apply` 的检查，**完全不碰位置层**（位置层很贵，见下）。HOLD 恒在。
2. **类 → op**（`rule_position` / `decode_action`）：分层给落点，**只给被采到的那一个类算**
   （绝不 24 类全算）。

## 位置分层（设计 §3.3.2）

| 类 | 位置来源 | 代码 |
|---|---|---|
| **0 建塔 / 17 闪电** | `light_s1hp` 决策时**现算 Δhp**（H=32；真对局建塔 83.6% / 闪电 75.0%） | `_pos_build` / `_pos_lightning` |
| 1-15 升级 / 16 降级 / 18-20 超武 | 官方 `ActionCatalog` 的**候选生成器朴素打分** argmax（**不 build、不 rerank**） | `_pos_catalog` |
| 21/22 | 无位置 | — |

## M26：`random` 位置层 + 闪电独立开关

| 开关 | 取值 | 作用 |
|---|---|---|
| `AZAI_PPO_V3_POS_SOURCE` | `s1hp`（默认）/ `catalog` / **`random`** | `random` = **合法候选里均匀采样**（`_pos_random`）＝"位置根本没用"的**真零假设**臂 |
| `AZAI_PPO_V3_POS_SOURCE_LIGHT` | 不设 / `follow`（默认，跟随上面的值）/ `s1hp` / `catalog` / `random` | **只**管闪电（类 17）⇒ 三臂 A/B 里 `random` 可以不把闪电一起随机化 |
| `AZAI_PPO_V3_POS_RANDOM_SEED` | 默认 `20261120` | `random` 的固定种子基 |
| `AZAI_PPO_V3_POS_RANDOM_GAME_SEED` / `set_random_game_seed()` | 默认 0 | 本局 seed；与种子基**组合**成 `_random_rng` 的键 ⇒ 同 seed 对局可复现 |

`random` 的均匀性做法：候选集合取**均匀随机排列**，再取"第一个 `can_apply` 通过的"
⇒ 等价于在**合法子集**上均匀（典型成本 1 次 `can_apply`）。随机流是
`f(种子, 本局 seed, 玩家, 类, 回合, 局面指纹)` 的**纯函数** ⇒ **与调用次数/顺序无关**，
同 seed 对局只要轨迹一致就逐位复现。

⚠️ **`POS_SOURCE` 默认 `s1hp`，但"catalog vs s1hp"从未直接比过**（我们只比过 s1hp vs 战略序 /
vs 敌蚁最多）⇒ **这是未验证的默认值**；`AZAI_PPO_V3_POS_SOURCE=catalog` 是 M2 的对照臂之一。

## 引擎硬约束（**不许静默降级**）

`s1hp` 的成本随引擎差 **37×**（实测：建塔/闪电 H=32 = **C++ facade 107/67 ms** vs **Python 引擎
3812/2278 ms**）⇒ 走 s1hp 时**只接受 C++ 引擎**（`GameStateFacade`）。检测到 Python 引擎 ⇒
`assert_fast_engine` **直接 raise**（`AZAI_PPO_V3_ALLOW_PY_ENGINE=1` 仅供单测/小调试，会打 warning）。
M1 的采集器必须用 `GameStateFacade`。

## 合法性 vs 排序（重要口径）

**合法性只看 `can_apply`**。官方候选生成器里的门槛（`_downgrade_candidates` 的 `pressure > 1.5`、
`_superweapon_candidates` 的 `_*_value > 阈值`、闪电要求 `enemy_ants or enemy_towers`）是
**ranking 过滤器，不是 legality** ⇒ 门槛把位置全筛掉时，`_pos_legal_fallback` 回退到"第一个
`can_apply` 通过的合法实例"（否则"可用集说可选、decode 说 None"会让 rollout 采到不可执行动作）。

## 注入点（单测用）

* `rule_position(..., pos_fn=...)` / 模块级 `POS_FN[cls] = fn`：按类替换位置层；
* 模块级 `S1HP_H`：s1hp 的视界（单测调到 2 以省时间；生产 32）。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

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
POS_SOURCE_ENV, POS_RERANK_ENV = "AZAI_PPO_V3_POS_SOURCE", "AZAI_PPO_V3_POS_RERANK"
#: **M26**：闪电（类 17）的落点可以**独立**配置；不设（或 `follow`）= 跟随 `POS_SOURCE`（⇒ 现役逐位不变）。
POS_SOURCE_LIGHT_ENV = "AZAI_PPO_V3_POS_SOURCE_LIGHT"
#: **M26b**：建塔（类 0）的落点也可以**独立**配置（分解"建塔格 vs 拆/升哪座塔"）；不设 = 跟随 `POS_SOURCE`。
POS_SOURCE_BUILD_ENV = "AZAI_PPO_V3_POS_SOURCE_BUILD"
#: **M27**：拆塔（类 16）/ 升级（类 1-15）的**候选塔**打分，各自独立开关。
#: 不设 ⇒ **`catalog`**（不是 follow！）—— 这三类在 M26 之前都走 `_pos_catalog`，
#: 所以 `POS_SOURCE=s1hp` 的现役配置必须保持 catalog 才逐位不变。
POS_SOURCE_DOWNGRADE_ENV = "AZAI_PPO_V3_POS_SOURCE_DOWNGRADE"
POS_SOURCE_UPGRADE_ENV = "AZAI_PPO_V3_POS_SOURCE_UPGRADE"
#: **M27**：s1hp 打分里"金币返还"折成 hp 的系数（默认 **0** = 纯 Δhp，看不见拆塔返还的金币）。
S1HP_REFUND_LAMBDA_ENV = "AZAI_PPO_V3_S1HP_REFUND_LAMBDA"
#: **M28**：`_pos_catalog` 的**平局键**：`first`（默认 = 现状逐位不变，取枚举顺序第一个）| `random`（同分里均匀随机）。
CATALOG_TIEBREAK_ENV = "AZAI_PPO_V3_CATALOG_TIEBREAK"
CATALOG_TIEBREAKS = ("first", "random")
#: **M29**：抑制"刚建就拆"——`R > 0` 时，**建塔后 R 回合内**的塔不进拆塔候选（默认 **0 = off**）。
BAN_DOWNGRADE_BUILDING_ENV = "AZAI_PPO_V3_BAN_DOWNGRADE_BUILDING"
#: **M26**：`random` 位置层的种子（固定默认值 + 本局 seed 组合 ⇒ 同 seed 对局可复现）。
POS_RANDOM_SEED_ENV = "AZAI_PPO_V3_POS_RANDOM_SEED"
POS_RANDOM_GAME_SEED_ENV = "AZAI_PPO_V3_POS_RANDOM_GAME_SEED"
#: 位置来源的全部合法取值（`random` = M26 的**真零假设**臂：合法候选里均匀采样；
#: `rollout` = **追加 A（M34）**：每个候选做 M 次"N 回合双方按策略下"的 rollout 取 mean Δhp）
POS_SOURCES = ("s1hp", "catalog", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget")
#: **M34 终版**：`flatroll` = **搜索阶段 2 的 flat rollout 口径**当选位置器：
#: N=`AZAI_FLAT_ROLLOUTS`(64) 次 rollout × H=`AZAI_FLAT_HORIZON`(16) 回合，
#: 对手按 `AZAI_FLAT_ROLLOUT_MODE=random` + `FLAT_RANDOM_SIDE=opponent` 随机 churn，
#: 叶子 = 叶值网 V（tanh，复用 `_leaf_values_with`）⇒ **候选 = 该类的全部合法位置**（不许截断）。
FLATROLLOUT_CLASSES_ENV = "AZAI_PPO_V3_FLATROLL_CLASSES"   # 默认 "0,17"
#: **M34 修正**：`vleaf` = **真搜索口径**的位置层：`clone → 落 op → 双方按策略推进 H=16 回合 →
#: **叶值网 V(leaf)**（根视角、tanh）` 取 argmax。与 `rollout`（原始 HP + 短视界）**不是同一个东西**。
VLEAF_POLICY_ENV = "AZAI_PPO_V3_POS_VLEAF_POLICY"     # 自对弈策略 ckpt（**应与被测臂一致**）
VLEAF_VALUE_ENV = "AZAI_PPO_V3_POS_VLEAF_CKPT"        # 叶值网 ckpt（默认 posnet_A_k5_m32 的 value_state）
VLEAF_H_ENV = "AZAI_PPO_V3_POS_VLEAF_H"               # rollout 回合数（默认 16，对齐 README BASE）
VLEAF_K_ENV = "AZAI_PPO_V3_POS_VLEAF_K"               # 候选数（默认 8）
VLEAF_CLASSES_ENV = "AZAI_PPO_V3_POS_VLEAF_CLASSES"   # 默认 "0,17"（与 s1hp 覆盖面一致）
#: **M34 插队**：`posnet` = 用已训好的 0.23 MB 小位置网
#: （`checkpoints/posnet_rng_smallgeo_20261117.pt`，58,584 参数）给合法格打分取 argmax。
POSNET_CKPT_ENV = "AZAI_PPO_V3_POSNET_CKPT"
POSNET_CLASSES_ENV = "AZAI_PPO_V3_POSNET_CLASSES"   # 默认 "0,17"（与 s1hp 覆盖面一致，便于 A/B）
#: 追加 A 的旋钮（都只在 `POS_SOURCE=rollout` 时读）
POS_ROLLOUT_N_ENV = "AZAI_PPO_V3_POS_ROLLOUT_N"          # 每次 rollout 的回合数（默认 8）
POS_ROLLOUT_M_ENV = "AZAI_PPO_V3_POS_ROLLOUT_M"          # 每个候选做几次（默认 1）
POS_ROLLOUT_K_ENV = "AZAI_PPO_V3_POS_ROLLOUT_K"          # 只评前 K 个候选（默认 8）
POS_ROLLOUT_CKPT_ENV = "AZAI_PPO_V3_POS_ROLLOUT_CKPT"    # 用哪个策略下（默认 m5_long/iter0200）
POS_ROLLOUT_CLASSES_ENV = "AZAI_PPO_V3_POS_ROLLOUT_CLASSES"  # 只对哪些类启用（默认 "0,17"）
#: 第三道防线：单次位置层耗时超过这个数就 raise（facade H=32 实测 107/67 ms；Python 引擎 3812 ms）
POS_MAX_MS = float(os.environ.get("AZAI_PPO_V3_POS_MAX_MS", "500"))
DEFAULT_MACRO_CLASSES = tuple(range(NUM_CLASSES))          # 设计 §3.5 方案 B：全部 24 类
CONSERVATIVE_MACRO_CLASSES = (HOLD_CLS, BUILD_CLS, 17, 18, 19, 20, 1)   # M2 对照臂
#: s1hp 的视界（设计 §3.3.2 = H32）。**单测可把本模块属性调小**（每格成本 ∝ H）。
S1HP_H = int(os.environ.get("AZAI_PPO_V3_S1HP_H", os.environ.get("AZAI_S1HP_H", "32")))
CLASS_SHORT: dict[int, str] = {        # 24 类短名（语义全表见交付文档 §1）
    0: "BUILD_BASIC", 1: "UP_HEAVY", 2: "UP_HEAVY_PLUS", 3: "UP_ICE", 4: "UP_BEWITCH",
    5: "UP_QUICK", 6: "UP_QUICK_PLUS", 7: "UP_DOUBLE", 8: "UP_SNIPER", 9: "UP_MORTAR",
    10: "UP_MORTAR_PLUS", 11: "UP_PULSE", 12: "UP_MISSILE", 13: "UP_PRODUCER_FAST",
    14: "UP_PRODUCER_SIEGE", 15: "UP_PRODUCER_MEDIC", 16: "DOWNGRADE", 17: "LIGHTNING",
    18: "EMP", 19: "DEFLECTOR", 20: "EVASION", 21: "UP_BASE_SPEED", 22: "UP_BASE_ANT",
    23: "HOLD"}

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

# ─── **M17**：`--ban-classes`（永久 mask 某些类，**动作空间仍是 24 维**） ────
BAN_ENV = "AZAI_PPO_V3_BAN_CLASSES"

def banned_classes() -> frozenset[int]:
    """**永不进入可用集**的类（`AZAI_PPO_V3_BAN_CLASSES="16,17"`；默认空 = 逐位不变）。

    为什么不复用 `AZAI_PPO_V3_CLASSES`：那个是"**允许**哪些类"的白名单（`_parse_class_list` 要求
    必须含 HOLD），语义上是"换一个动作空间"；而 ban 的用途是"**动作空间不变、只是这一类永远不可用**"
    —— 这样从 `m5_long/iter0200` **resume** 时 logits 的 24 个槽位、类号、ckpt 全对得上，
    `logp_old` 也天然自洽（mask 在 rollout/update 两侧走的是**同一个** `available_classes`）。
    `HOLD(23)` 不许被 ban（回合没有兜底动作 ⇒ 直接 raise，不静默降级）。
    """
    raw = os.environ.get(BAN_ENV, "").strip()
    if not raw:
        return frozenset()
    out: set[int] = set()
    for p in str(raw).replace(";", ",").split(","):
        p = p.strip()
        if not p:
            continue
        try:
            c = int(p)
        except ValueError as exc:
            raise ValueError(f"{BAN_ENV}: 无法解析类号 {p!r}") from exc
        if not 0 <= c < NUM_CLASSES:
            raise ValueError(f"{BAN_ENV}: 类号 {c} 越界（要 0..{NUM_CLASSES - 1}）")
        if c == HOLD_CLS:
            raise ValueError(f"{BAN_ENV}: 不许 ban HOLD({HOLD_CLS})（回合需要兜底动作）")
        out.add(c)
    return frozenset(out)

# ─── 2. 塔型 ↔ 类号（直接子类型用；PRODUCER 没有通道 ⇒ 归 13，与 qnet_action 同口径） ──
_TOWER_TYPE_TO_CLASS: dict[int, int] | None = None

def tower_type_to_class() -> dict[int, int]:
    """`TowerType` 值 → 类号。与 `qnet_action._tower_type_to_class` **同口径**。"""
    global _TOWER_TYPE_TO_CLASS
    if _TOWER_TYPE_TO_CLASS is None:
        from SDK.utils.constants import TowerType
        from my_ai.decoder import CHANNEL_TO_TOWER_TYPE

        m = {int(t): int(c) for c, t in CHANNEL_TO_TOWER_TYPE.items()}
        m.setdefault(int(TowerType.PRODUCER), 13)   # PRODUCER 无位置网通道 ⇒ 归 13（官方同口径）
        _TOWER_TYPE_TO_CLASS = m
    return _TOWER_TYPE_TO_CLASS

def direct_child_types(tower_type: Any) -> tuple[int, ...]:
    """`TOWER_UPGRADE_TREE[current]` 的**直接子类型**（"关掉意图解码"的关键）。"""
    from SDK.utils.constants import TOWER_UPGRADE_TREE

    return tuple(int(t) for t in TOWER_UPGRADE_TREE.get(tower_type, ()))

def direct_child_class(tower_type: Any, cls: int) -> int | None:
    """若 `cls` 是 `tower_type` 的直接子类型所对应的类 ⇒ 返回该子类型值，否则 `None`。"""
    m = tower_type_to_class()
    for child in direct_child_types(tower_type):
        if m.get(child) == int(cls):
            return int(child)
    return None

# ─── 3. 位置层（0/17 用 s1hp；其余用官方候选生成器的**朴素打分**；可注入） ──
_CATALOG: Any = None

def _catalog() -> Any:
    """官方 `ActionCatalog`（只读 import；懒加载 + 缓存）。**只用它的候选生成器**，不调 `build()`。"""
    global _CATALOG
    if _CATALOG is None:
        from SDK.utils.actions import ActionCatalog

        _CATALOG = ActionCatalog(max_actions=96)
    return _CATALOG

def _validate_source(raw: Any, where: str) -> str:
    """`where` 里的取值只许 `POS_SOURCES`（`follow` 由调用方先处理成"跟随"）。"""
    s = str(raw).strip().lower()
    if s not in POS_SOURCES:
        raise ValueError(f"{where} 只能是 {'/'.join(POS_SOURCES)}，收到 {s!r}")
    return s

#: **M26**：进程内按"臂"覆盖位置来源（`eval_ppo_v3_vs_ppo.py` 的两臂在**同一个进程**里
#: 互相对打 ⇒ 光靠 env 无法让 A、B 用不同位置层）。`None` = 回到 env（训练/单臂路径逐位不变）。
_OVERRIDE: dict[str, str | None] = {"pos": None, "light": None, "build": None,
                                    "downgrade": None, "upgrade": None, "cat_tie": None,
                                    "ban_down_build": None}

def _validate_tiebreak(raw: Any, where: str) -> str:
    s = str(raw).strip().lower()
    if s not in CATALOG_TIEBREAKS:
        raise ValueError(f"{where} 只能是 {'/'.join(CATALOG_TIEBREAKS)}，收到 {s!r}")
    return s

def set_pos_source_override(pos: Any = None, light: Any = None, build: Any = None,
                            downgrade: Any = None, upgrade: Any = None,
                            catalog_tiebreak: Any = None,
                            ban_downgrade_build: Any = None,
                            posnet_ckpt: Any = None, *,
                            reset: bool = False) -> None:
    """按臂覆盖 7 路位置设置（整体/建塔/闪电/拆塔/升级/catalog 平局键/拆塔保护期）；`None` = 回 env。

    ⚠️ 用途只有一个：镜像 A/B 里 A、B 要在**同一个 worker 进程**里用**不同**的位置层
    （零和配对要求同一进程内交替决策）。训练/单臂评测**不设** ⇒ 读 env，
    行为与 M26 之前**逐位相同**。
    """
    if reset:
        for k in _OVERRIDE:
            _OVERRIDE[k] = None
        _POSNET_CKPT_OVR["ckpt"] = None
        return
    _OVERRIDE["pos"] = None if pos is None else _validate_source(pos, "pos 覆盖")
    _OVERRIDE["light"] = None if light is None else _validate_source(light, "light 覆盖")
    _OVERRIDE["build"] = None if build is None else _validate_source(build, "build 覆盖")
    _OVERRIDE["downgrade"] = (None if downgrade is None
                              else _validate_source(downgrade, "downgrade 覆盖"))
    _OVERRIDE["upgrade"] = None if upgrade is None else _validate_source(upgrade, "upgrade 覆盖")
    _OVERRIDE["cat_tie"] = (None if catalog_tiebreak is None
                            else _validate_tiebreak(catalog_tiebreak, "catalog 平局键覆盖"))
    _POSNET_CKPT_OVR["ckpt"] = None if posnet_ckpt is None else str(posnet_ckpt)
    _OVERRIDE["ban_down_build"] = (None if ban_downgrade_build is None
                                   else str(_validate_ban_rounds(ban_downgrade_build)))

def _validate_ban_rounds(raw: Any) -> int:
    try:
        r = int(str(raw).strip() or 0)
    except ValueError as exc:
        raise ValueError(f"{BAN_DOWNGRADE_BUILDING_ENV}: 无法解析整数 {raw!r}") from exc
    if r < 0:
        raise ValueError(f"{BAN_DOWNGRADE_BUILDING_ENV}: 必须 ≥ 0，收到 {r}")
    return r

def ban_downgrade_building() -> int:
    """**M29**：`AZAI_PPO_V3_BAN_DOWNGRADE_BUILDING=R`（默认 **0 = off**）。

    `R > 0` ⇒ **建塔后 R 回合内**的塔**不进拆塔候选** ⇒ 把"塔租赁"周期从 ~4 回合拉长到 ≥R。
    为什么需要：实测平均每侧每回合只有 **0.25 座塔**（75% 时间场上没塔）、寿命 ~4 回合、
    92.7% 满血拆 ⇒ 我们的策略在"租路障"。**临时路障的位置当然不重要**，这可能是
    "建塔格指标 ≈ 0"（M26 的 A1b）的真正原因。这个开关是最便宜的单变量干预：
    只改"什么时候允许拆"，其余一律不动。
    """
    raw = _OVERRIDE["ban_down_build"]
    if raw is None:
        raw = os.environ.get(BAN_DOWNGRADE_BUILDING_ENV, "").strip()
    if not raw:
        return 0
    return _validate_ban_rounds(raw)

#: `(player, tower_id) → 第一次被观测到的回合`（= 出生回合的近似；**每局必须 `reset_tower_ages()`**）。
_TOWER_BORN: dict[tuple[int, int], int] = {}
#: M29 体检读数：被保护期拦掉的候选数 / "全被拦 ⇒ 回退原候选"的次数 / 调用次数。
DOWNGRADE_BLOCK_STATS: dict[str, int] = {"calls": 0, "blocked": 0, "fallback_all": 0}

def reset_tower_ages() -> None:
    """**每局开始**清空"塔出生回合"表（`ban_downgrade_building() == 0` 时无副作用）。"""
    _TOWER_BORN.clear()
    for k in DOWNGRADE_BLOCK_STATS:
        DOWNGRADE_BLOCK_STATS[k] = 0

def tower_age(state: Any, player: int, tower_id: int) -> int:
    """塔龄（回合）：`round_index − 出生回合`（出生回合 = 第一次被**观测**到的回合）。

    ⚠️ 必须靠 `observe_towers()` 在**每个决策点**登记，否则"第一次问它的年龄"那一刻
    才登记 ⇒ 永远是 0（这个坑在 M29 冒烟里暴露过）。
    """
    key = (int(player), int(tower_id))
    r = int(getattr(state, "round_index", 0))
    born = _TOWER_BORN.setdefault(key, r)
    return r - born

def observe_towers(state: Any, player: int) -> None:
    """**M29**：登记本回合本方所有塔的出生回合（`R == 0` 时零开销、零副作用）。"""
    if ban_downgrade_building() <= 0:
        return
    r = int(getattr(state, "round_index", 0))
    for t in state.towers_of(int(player)):
        _TOWER_BORN.setdefault((int(player), int(t.tower_id)), r)

def _filter_downgrade_ops(state: Any, player: int, ops: list[Any]) -> list[Any]:
    """**M29**：拆塔候选里滤掉 `age < R` 的塔；**全被滤掉 ⇒ 回退原候选**（保证 B3 不破）。

    ⚠️ 光靠本函数**不够**：实测"全被滤掉"占 96%（见 `docs/ppo_v3_tower_rental_20261120.md` §1），
    因为我们的策略是"建一座、下一两回合就拆"，场上的塔几乎总是刚建的 ⇒ 回退把干预架空。
    所以 `available_classes` 里**同时**把类 16 的可用性按同一个 `age >= R` 判据过滤
    （"没有够老的塔 ⇒ 这一类此刻不可用"）⇒ 回退路径平时不会触发。
    """
    r = ban_downgrade_building()
    if r <= 0 or not ops:
        return ops
    DOWNGRADE_BLOCK_STATS["calls"] += 1
    keep = [op for op in ops if tower_age(state, player, int(op.arg0)) >= r]
    if not keep:
        # 全被拦住 ⇒ 仍给原候选：否则"available_classes 说可选、decode 说 None"会炸 B3。
        DOWNGRADE_BLOCK_STATS["fallback_all"] += 1
        return ops
    DOWNGRADE_BLOCK_STATS["blocked"] += len(ops) - len(keep)
    return keep

def _filter_downgrade_bundles(state: Any, player: int, bundles: list[Any]) -> list[Any]:
    """同 `_filter_downgrade_ops`，但作用在 catalog 的 bundle 上（按 `bundle.operations[0].arg0`）。"""
    r = ban_downgrade_building()
    if r <= 0 or not bundles:
        return bundles
    ops = [b.operations[0] for b in bundles if b.operations]
    kept = _filter_downgrade_ops(state, player, ops)
    if kept is ops:                      # 没滤 / 全被滤 ⇒ 原样返回（顺序、对象都不动）
        return bundles
    ids = {int(op.arg0) for op in kept}
    return [b for b in bundles if b.operations and int(b.operations[0].arg0) in ids]

def catalog_tiebreak() -> str:
    """**M28**：`_pos_catalog` 的平局键（`AZAI_PPO_V3_CATALOG_TIEBREAK`，默认 **`first`**）。

    为什么需要这个开关：官方候选生成器的打分很粗 ⇒ **大量同分**；原来是 `>` 严格比较，
    等价于"永远取**枚举顺序第一个**"⇒ `_pos_catalog` 的行为其实由**平局**决定，
    不是由"打分多好"决定（M26 实测：518 次建塔只落在 43 个不同格，p0 有 55% 在 (6,9)）。
    `random` = 同分里**均匀随机**（用与 `random` 位置层同一套纯函数随机流 ⇒ 同 seed 可复现）。
    """
    if _OVERRIDE["cat_tie"] is not None:
        return str(_OVERRIDE["cat_tie"])
    raw = os.environ.get(CATALOG_TIEBREAK_ENV, "first").strip().lower() or "first"
    return _validate_tiebreak(raw, CATALOG_TIEBREAK_ENV)

def pos_source() -> str:
    """`AZAI_PPO_V3_POS_SOURCE`：`s1hp`（默认）| `catalog` | `random`（M26 零假设臂）。

    ⚠️ **`catalog` vs `s1hp` 从未直接比过**（只比过 s1hp vs 战略序 / vs 敌蚁最多）⇒ s1hp 作为默认
    是**未验证的选择**，M2 要把它当一个对照臂（`AZAI_PPO_V3_POS_SOURCE=catalog`）。

    **M26** 加 `random`：在**合法候选**里均匀采样 —— 用来测"位置层到底重不重要"：
    若 `random` 与 `catalog` 打起来没差别，位置（非闪电）就**彻底不重要**。
    """
    if _OVERRIDE["pos"] is not None:
        return str(_OVERRIDE["pos"])
    return _validate_source(os.environ.get(POS_SOURCE_ENV, "s1hp").strip().lower(), POS_SOURCE_ENV)

def pos_source_light() -> str:
    """**M26**：闪电（类 17）的落点来源；`AZAI_PPO_V3_POS_SOURCE_LIGHT`。

    未设 / 空串 / `follow` ⇒ **跟随 `pos_source()`** ⇒ 现役配置（`POS_SOURCE=s1hp` 且本变量不设）
    的落点逐位不变。这个开关的意义：三臂里 **A1 = random + light=catalog**，
    这样"随机位置"与"catalog 闪电"分得开，闪电不被混进随机化。
    """
    if _OVERRIDE["light"] is not None:
        return str(_OVERRIDE["light"])
    raw = os.environ.get(POS_SOURCE_LIGHT_ENV, "").strip().lower()
    if not raw or raw == "follow":
        return pos_source()
    return _validate_source(raw, POS_SOURCE_LIGHT_ENV)

#: 本局训练/对局 seed（`random` 位置层的种子 = 它 ⨯ `random_seed_base()`）。
#: `None` = 未告知（单测/探针）⇒ 用 env 值或 0；对局评测在每个 worker 内按 seed 设一次。
RANDOM_GAME_SEED: int | None = None

def random_seed_base() -> int:
    """`AZAI_PPO_V3_POS_RANDOM_SEED`（默认 **20261120**）：`random` 位置层的固定种子基。"""
    raw = os.environ.get(POS_RANDOM_SEED_ENV, "").strip()
    if not raw:
        return 20261120
    try:
        return int(raw, 0)
    except ValueError as exc:
        raise ValueError(f"{POS_RANDOM_SEED_ENV}: 无法解析整数 {raw!r}") from exc

def set_random_game_seed(seed: Any) -> None:
    """告知"本局"的 seed（`random` 位置层复现用；`None` = 撤销）。"""
    global RANDOM_GAME_SEED
    RANDOM_GAME_SEED = None if seed is None else int(seed)

def random_game_seed() -> int:
    if RANDOM_GAME_SEED is not None:
        return int(RANDOM_GAME_SEED)
    raw = os.environ.get(POS_RANDOM_GAME_SEED_ENV, "").strip()
    if raw:
        try:
            return int(raw, 0)
        except ValueError as exc:
            raise ValueError(f"{POS_RANDOM_GAME_SEED_ENV}: 无法解析整数 {raw!r}") from exc
    return 0

def _random_rng(state: Any, player: int, cls: int) -> np.random.Generator:
    """`random` 位置层的随机流：**纯函数** = f(种子, 玩家, 类, 回合, 局面指纹)。

    为什么不用"计数器/全局流"：那会让随机结果依赖**调用次数**（多调一次、换个顺序就全变），
    同 seed 对局只要轨迹一致就必须给出**同一条**随机流。这里每一决策独立派生 ⇒
    **同 seed 对局逐位可复现**，且与调用顺序无关（rollout 里只会对"被采到的类"调一次）。
    """
    import hashlib

    player, cls = int(player), int(cls)
    key = "|".join((
        f"seed={random_seed_base()}", f"game={random_game_seed()}",
        f"player={player}", f"cls={cls}",
        f"round={int(getattr(state, 'round_index', -1))}",
        f"coins={int(np.asarray(state.coins)[player])}",
        f"ntower={len(state.towers_of(player))}",
        f"nant={len(state.ants_of(player))}/{len(state.ants_of(1 - player))}",
    ))
    h = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    return np.random.default_rng(h)

def pos_source_build() -> str:
    """**M26b**：建塔（类 0）的落点来源；`AZAI_PPO_V3_POS_SOURCE_BUILD`。

    未设 / 空串 / `follow` ⇒ **跟随 `pos_source()`** ⇒ 与 M26 之前逐位相同。
    分开这个开关是为了**归因**：`random` 整臂同时改了"建塔格"和"拆/升哪座塔"，
    用 `POS_SOURCE_BUILD=random` + 其余 `catalog` 就能把功劳/责任分给建塔格。
    """
    if _OVERRIDE["build"] is not None:
        return str(_OVERRIDE["build"])
    raw = os.environ.get(POS_SOURCE_BUILD_ENV, "").strip().lower()
    if not raw or raw == "follow":
        return pos_source()
    return _validate_source(raw, POS_SOURCE_BUILD_ENV)

def _resolve_tower_source(key: str, env: str) -> str:
    """**M27**：拆塔/升级的候选塔来源。**不设 ⇒ `catalog`**（现役逐位不变的关键）。

    * 覆盖（镜像 A/B 的按臂设置）优先；
    * env 不设/空 ⇒ `catalog`（M26 之前这三类就是 catalog）；
    * env = `follow` ⇒ 跟随 `pos_source()`（想整臂同源时用）。
    """
    if _OVERRIDE[key] is not None:
        return str(_OVERRIDE[key])
    raw = os.environ.get(env, "").strip().lower()
    if not raw:
        return "catalog"
    if raw == "follow":
        return pos_source()
    return _validate_source(raw, env)

def pos_source_downgrade() -> str:
    """**M27**：拆塔（类 16）的候选塔来源；`AZAI_PPO_V3_POS_SOURCE_DOWNGRADE`（默认 `catalog`）。"""
    return _resolve_tower_source("downgrade", POS_SOURCE_DOWNGRADE_ENV)

def pos_source_upgrade() -> str:
    """**M27**：升级（类 1-15）的候选塔来源；`AZAI_PPO_V3_POS_SOURCE_UPGRADE`（默认 `catalog`）。"""
    return _resolve_tower_source("upgrade", POS_SOURCE_UPGRADE_ENV)

def s1hp_refund_lambda() -> float:
    """**M27**：`Δhp + λ·金币净变化` 里的 λ（`AZAI_PPO_V3_S1HP_REFUND_LAMBDA`，默认 **0**）。

    λ=0 ⇒ 纯 Δhp（口径与建塔/闪电完全一致）；λ>0 ⇒ 把"拆塔返还的金币 / 升级花掉的金币"
    也折成 hp 计入分数。为什么需要它：H=32 的静默 rollout **看不见金币**，
    所以纯 Δhp 对所有"拆哪座塔"几乎都打 0 分（平局）⇒ 打分器退化成 tie-break。
    """
    raw = os.environ.get(S1HP_REFUND_LAMBDA_ENV, "").strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{S1HP_REFUND_LAMBDA_ENV}: 无法解析浮点 {raw!r}") from exc

def pos_rerank() -> bool:
    """`AZAI_PPO_V3_POS_RERANK=1`：走 `build(rerank=True)` 的"一步推演重排"（**对照臂，默认关**）。

    它把成本从"亚毫秒/类"抬到平方级（`SDK/utils/actions.py:234-262`；实测 24 类 = 4079 ms vs 1 ms）。
    """
    return os.environ.get(POS_RERANK_ENV, "0").strip().lower() in ("1", "on", "true", "yes")

def engine_tag(state: Any) -> str:
    """引擎标签（与 `replay.json` 的 `"engine"` 字段同口径）：`cpp_native` | `python_sdk`。"""
    return "cpp_native" if type(state).__name__ == "GameStateFacade" else "python_sdk"

def assert_cpp_engine(state: Any, *, what: str = "rollout") -> None:
    """**正确性红线（硬 raise，无逃生口）**：只允许 C++ 引擎（`GameStateFacade` / `cpp_native`）。

    为什么是"正确性"而不是"性能"：`CLAUDE.md` 明确 *官方 python 引擎实现的有些问题、c++ 引擎是对的、
    以官方 c++ 引擎源码为准* ⇒ **Python 引擎产出的 rollout 不可信**（不只是慢）。
    （附带读数：H=32 建塔/闪电 = C++ 107/67 ms vs Python 3812/2278 ms ⇒ 37×/34×，所以"慢"也是它的症状。）

    ⚠️ **地雷**：`code/my_ai/az_intent/az_selfplay.py` 的 `native_engine` **默认 False**
    （`make_initial_state:281` / `collect_game:499` / `_collect_and_save:758` / `collect_games_parallel:1060`）
    ⇒ 任何人忘传参数就静默用了 Python 引擎。所以 M1 的采集器：**别依赖 `collect_game` 的默认值**，
    直接构造 `GameStateFacade`，并在入口调本函数。
    """
    if engine_tag(state) == "cpp_native":
        return
    raise RuntimeError(
        f"{what} 必须用 C++ 引擎（GameStateFacade）—— 检测到 {type(state).__name__}。"
        f"官方 Python 引擎有已知实现问题（CLAUDE.md），它的 rollout 不可信；"
        f"另：H=32 的 s1hp 在 Python 引擎上 3812/2278 ms vs C++ 107/67 ms（37×）。"
        f"修法：`GameStateFacade.initial(...)`，或 `make_initial_state(..., native_engine=True)`。")

def _position_mask(state: Any, player: int) -> np.ndarray:
    from my_ai.decoder import make_position_masks

    return make_position_masks(state, int(player))

def _check_slow(t0: float, what: str) -> None:
    """第三道防线：单次位置层 > `POS_MAX_MS` ⇒ raise（facade H=32 实测 107/67 ms，Python 引擎 3812 ms）。

    这是"引擎选错了 / H 设太大"的早期警报，避免带着不可信/极慢的配置跑完整 rollout。
    """
    ms = (time.perf_counter() - t0) * 1000.0
    if ms > POS_MAX_MS:
        raise RuntimeError(
            f"{what} 单次耗时 {ms:.0f} ms > {POS_MAX_MS:.0f} ms ⇒ 几乎肯定是引擎选错（应为 C++ facade）"
            f"或 s1hp 视界太大（当前 S1HP_H={S1HP_H}）。实测参考：facade H=32 = 107/67 ms。")

def _pos_build(state: Any, player: int, cls: int = 0) -> tuple[int, int, int] | None:
    """建塔落点：`s1hp`（决策时现算 Δhp，H=32）——**证据**：真对局 83.6% vs 战略序。

    **M51**：平局键由 `light_s1hp.s1hp_tiebreak()`（`AZAI_S1HP_TIEBREAK`）决定 ——
    `x`（默认）= 原 `(Δhp, −x, −y)` 取最大，**逐位不变**；`random` = 分数完全相等的格均匀随机。
    """
    from my_ai.az_intent.light_s1hp import (make_build_op, order_cells_s1hp, record_choice,
                                            s1hp_tiebreak, score_cells_s1hp)
    from SDK.utils.constants import OperationType

    assert_cpp_engine(state, what="建塔 s1hp")
    t0 = time.perf_counter()
    cells = _position_mask(state, player)[BUILD_CLS]
    scores = score_cells_s1hp(state, player, cells, horizon=S1HP_H,
                              make_op=make_build_op, prescreen=False)
    _check_slow(t0, "建塔 s1hp")
    if not scores:
        return None
    if s1hp_tiebreak() == "random":
        (x, y), _v = order_cells_s1hp(scores, state=state, player=player, cls=BUILD_CLS)[0]
    else:
        (x, y), _v = max(scores.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
    record_choice(scores, (x, y), player, BUILD_CLS)      # **E26**：默认关（`AZAI_S1HP_TIE_REC`）
    return (int(OperationType.BUILD_TOWER), int(x), int(y))     # op=11，不是通道 0

def _pos_lightning(state: Any, player: int, cls: int = 17) -> tuple[int, int, int] | None:
    """闪电落点：`s1hp`（H=32，预筛 top-K=24）——**证据**：真对局 75.0% vs 敌蚁最多。

    **M51**：平局键同 `_pos_build`（`AZAI_S1HP_TIEBREAK`，默认 `x` = 逐位不变）。
    """
    from my_ai.az_intent.light_s1hp import (order_cells_s1hp, record_choice, s1hp_tiebreak,
                                            score_cells_s1hp)
    from SDK.utils.constants import OperationType

    assert_cpp_engine(state, what="闪电 s1hp")
    t0 = time.perf_counter()
    scores = score_cells_s1hp(state, player, _position_mask(state, player)[17], horizon=S1HP_H)
    _check_slow(t0, "闪电 s1hp")
    if not scores:
        return None
    if s1hp_tiebreak() == "random":
        (x, y), _v = order_cells_s1hp(scores, state=state, player=player, cls=17)[0]
    else:
        (x, y), _v = max(scores.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
    record_choice(scores, (x, y), player, 17)             # **E26**：默认关（`AZAI_S1HP_TIE_REC`）
    return (int(OperationType.USE_LIGHTNING_STORM), int(x), int(y))

def _op_to_pos(op: Any) -> tuple[int, int, int]:
    """`Operation` → `(op_type, arg0, arg1)`（超武/建塔的 arg 就是格；升级是 id+子类型）。"""
    return (int(op.op_type), int(op.arg0), int(op.arg1))

def _op_class(op: Any) -> int | None:
    """`Operation` → 它对应**哪个类**（把官方候选反投影回 24 类，与 `qnet_action.encode_ops` 同口径）。"""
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

#: 超武类 → (官方打分函数名, 引擎 op 类型)。**17 必须在这里有一条**：
#: 2026-11-18 修 bug —— 旧实现只写了 18/19/20，类 17 掉进 `else` 分支算出"闪避"的 op
#: （或没有己方蚂蚁时返回 None）⇒ `decode_action` 发现 op 类 ≠ 请求类 ⇒ None
#: ⇒ 与 `available_classes` 矛盾 ⇒ B3 守卫在 M2b iter31（round 254、场上无塔、各 4 只蚂蚁）抛异常。
_SUPER_SCORE = {
    17: ("_storm_value", "USE_LIGHTNING_STORM"),
    18: ("_emp_value", "USE_EMP_BLASTER"),
    19: ("_deflector_value", "USE_DEFLECTOR"),
    20: ("_evasion_value", "USE_EMERGENCY_EVASION"),
}

def _pos_super_fallback(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """17-20 的兜底：官方候选生成器带**启发式门槛**（`_*_value > 阈值` / "要有敌人"）⇒
    门槛没过时它不给 bundle。那是"值不值得"不是"合不合法"。

    **不变式**：只要 `make_position_masks[cls]` 说这个类合法，本函数就一定能解出一个可执行的 op
    （合法 ⇒ 可解码）。所以：合法格全集（非 VOID，cd/金币已由 masks 查过）→ 官方打分 argmax
    （**不设阈值**，阈值只该管排序）→ 逐个 `can_apply` 校验，返回第一个通过的。
    """
    from SDK.backend.model import Operation

    cls, player = int(cls), int(player)
    spec = _SUPER_SCORE.get(cls)
    if spec is None:
        return None
    score_name, op_name = spec
    cat = _catalog()
    score = getattr(cat, score_name, None)
    from SDK.utils.constants import OperationType

    op_type = getattr(OperationType, op_name)
    legal = np.asarray(_position_mask(state, player)[cls], dtype=bool)      # (19,19)
    xs, ys = np.nonzero(legal)
    if xs.size == 0:
        return None                                                        # 真不合法
    cell_scores = [(float(score(state, player, int(x), int(y))) if score else 0.0,
                    int(x), int(y)) for x, y in zip(xs, ys)]
    # 分高优先；同分用 (x,y) 字典序（确定性）
    cell_scores.sort(key=lambda t: (-t[0], t[1], t[2]))
    for _s, x, y in cell_scores:
        op = Operation(op_type, x, y)
        try:
            if state.can_apply_operation(player, op):
                return (int(op_type), int(x), int(y))
        except Exception:                                                  # noqa: BLE001
            continue
    return None

def _bundles_for_class(state: Any, player: int, cls: int) -> list[Any]:
    """**直接调对应类的候选生成器**（朴素打分、无 rerank）：不碰 `build()` 的组合候选/去重/重排。"""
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
    `_*_value > 阈值` 的门 —— 那是**ranking 过滤器**（"值不值得"），**不是 legality**。若因此返回 None，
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
        legal = [op for t in state.towers_of(player)
                 for op in (Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id)),)
                 if state.can_apply_operation(player, op)]
        # **M29**：抑制"刚建就拆"（默认 R=0 ⇒ `_filter_downgrade_ops` 原样返回）
        kept = _filter_downgrade_ops(state, player, legal)
        return _op_to_pos(kept[0]) if kept else None
    if cls in SUPER_WEAPON_CLASSES:
        return _pos_super_fallback(state, player, cls)
    return None

def _pos_catalog(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """官方朴素打分 argmax（默认路径）；`pos_rerank()` 时改走 `build(rerank=True)`（对照臂）。

    **M28**：平局由 `catalog_tiebreak()` 决定 —— `first`（默认）= 原样（`>` 严格比较 ⇒ 枚举顺序
    第一个）；`random` = **同分里均匀随机**（官方打分很粗 ⇒ 大量同分 ⇒ 平局键才是真正决定行为的变量）。
    """
    if pos_rerank():
        bundles = _catalog().build(state, int(player), rerank=True)
    else:
        bundles = _bundles_for_class(state, player, cls)
    if int(cls) == DOWNGRADE_CLS:            # **M29**：抑制"刚建就拆"（默认 R=0 ⇒ 原样返回）
        bundles = _filter_downgrade_bundles(state, player, list(bundles))
    best: tuple[float, Any] | None = None
    ties: list[Any] = []                     # 与 best 同分的 op（顺序 = 枚举顺序）
    for bundle in bundles:
        if not bundle.operations:            # `build()` 的 hold bundle 是空的（rerank 臂会碰到）
            continue
        op = bundle.operations[0]
        if _op_class(op) != int(cls):
            continue
        score = float(bundle.score)
        if best is None or score > best[0]:
            best, ties = (score, op), [op]
        elif score == best[0]:
            ties.append(op)
    if best is None:
        return _pos_legal_fallback(state, player, cls)
    if len(ties) > 1 and catalog_tiebreak() == "random":
        rng = _random_rng(state, player, cls)     # 与 `random` 位置层同一套纯函数随机流
        return _op_to_pos(ties[int(rng.integers(len(ties)))])
    return _op_to_pos(ties[0])               # = 原 `best[1]`（第一个极大）

# ─── **M26**：`random` 位置层（真零假设：合法候选里均匀采样） ──────────────
def _random_candidate_ops(state: Any, player: int, cls: int) -> list[Any]:
    """该类的**候选 op**（未逐条校验；顺序确定 ⇒ 采样可复现）。抽样器负责 `can_apply` 过滤。

    | 类 | 候选 |
    |---|---|
    | 0 建塔 | `HIGHLAND_CELLS[player]`（= 能建的格，`_pos_legal_fallback` 同口径） |
    | 1-15 升级 | 己方塔 × **直接子类型**（关意图解码，与 `_pos_legal_fallback` 同口径） |
    | 16 降级 | 己方塔（按 `tower_id` 升序） |
    | 17-20 超武 | `make_position_masks[cls]` 的合法格（与 `_pos_lightning`/`_pos_super_fallback` 同口径） |
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    player, cls = int(player), int(cls)
    out: list[Any] = []
    if cls == BUILD_CLS:
        for (x, y) in HIGHLAND_CELLS[player]:
            out.append(Operation(OperationType.BUILD_TOWER, int(x), int(y)))
        return out
    if cls in TUPGRADE_CLASSES:
        for t in sorted(state.towers_of(player), key=lambda t: int(t.tower_id)):
            child = direct_child_class(t.tower_type, cls)
            if child is not None:
                out.append(Operation(OperationType.UPGRADE_TOWER, int(t.tower_id), int(child)))
        return out
    if cls == DOWNGRADE_CLS:
        for t in sorted(state.towers_of(player), key=lambda t: int(t.tower_id)):
            out.append(Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id)))
        return _filter_downgrade_ops(state, player, out)      # **M29**（默认 R=0 ⇒ 原样）
    if cls in _SUPER_SCORE:
        op_type = getattr(OperationType, _SUPER_SCORE[cls][1])
        legal = np.asarray(_position_mask(state, player)[cls], dtype=bool)
        xs, ys = np.nonzero(legal)                 # row-major ⇒ 顺序确定
        for x, y in zip(xs, ys):
            out.append(Operation(op_type, int(x), int(y)))
    return out

def _pos_random(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """**合法候选里均匀采样**（M26 的零假设臂）。

    均匀性：先对**候选集合取均匀随机排列**，再取"第一个 `can_apply` 通过的"。
    这等价于在**合法子集**上均匀采样（每个合法候选成为首个合法元素的概率相同），
    而典型成本只有 1 次 `can_apply`（贵的是 s1hp，不是这个）。

    ⚠️ **合法性口径**与 `available_classes` 严格一致：返回的 op 必过 `can_apply`
    ⇒ `decode_action` 不会因位置层给出 None（B3 守卫）。候选全不合法 ⇒ `None`，
    由 `rule_position` 回退 `_pos_legal_fallback`。
    """
    cands = _random_candidate_ops(state, player, cls)
    if not cands:
        return None
    rng = _random_rng(state, player, cls)
    order = rng.permutation(len(cands))
    for i in order:
        op = cands[int(i)]
        try:
            if state.can_apply_operation(int(player), op):
                return _op_to_pos(op)
        except Exception:                                                  # noqa: BLE001
            continue
    return None

# ─── **M27**：把 s1hp 的 Δhp 口径推广到"拆/升**哪座塔**"（类 16 / 1-15） ──────
def _s1hp_tower_candidates(state: Any, player: int, cls: int) -> list[Any]:
    """类 16 / 1-15 的**候选 op**（与 `_pos_legal_fallback` / catalog 的候选集同口径）。

    * 16 拆塔：己方每座塔 → `DOWNGRADE_TOWER(id)`；
    * 1-15 升级：己方每座塔 × **直接子类型**（关意图解码）→ `UPGRADE_TOWER(id, child)`。

    只保留 `can_apply` 通过的（候选本来就少：塔通常 1-3 座 ⇒ ≤12 个）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    out: list[Any] = []
    for t in sorted(state.towers_of(int(player)), key=lambda t: int(t.tower_id)):
        if int(cls) == DOWNGRADE_CLS:
            ops = [Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id))]
        else:
            child = direct_child_class(t.tower_type, int(cls))
            ops = ([] if child is None else
                   [Operation(OperationType.UPGRADE_TOWER, int(t.tower_id), int(child))])
        for op in ops:
            if state.can_apply_operation(int(player), op):
                out.append(op)
    if int(cls) == DOWNGRADE_CLS:                 # **M29**（默认 R=0 ⇒ 原样返回）
        out = _filter_downgrade_ops(state, player, out)
    return out

def _pos_s1hp_tower(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """**M27**：拆塔/升级的 `s1hp` —— 对每个候选 op 做一次"落子 + 静默 H 回合"的 Δhp。

    口径**与建塔/闪电完全一致**（复用 `light_s1hp` 的 rollout，不另写）：
    `clone → apply([op]) → 双方 HOLD 推进 H=32 → hp_us(after) − hp_us(HOLD)`。

    * 候选天然 CRN 配对：HOLD 基线与每个候选都从**同一个** clone 起点出发；
    * **金币**：H=32 的静默 rollout 看不见金币 ⇒ 纯 Δhp 对"拆哪座塔"常常全是 0（平局）。
      `s1hp_refund_lambda() > 0` 时把 `λ · operation_income(op)`（拆塔为正=返还、升级为负=花钱）
      加进分数；默认 λ=0 ⇒ 纯 Δhp。
    * 平局用 `(tower_id, 子类型)` 字典序破（**确定性**）。

    成本：候选 ≤12（塔通常 1-3 座）⇒ 比建塔的 33 格便宜一个量级。
    """
    from my_ai.az_intent.light_s1hp import rollout_hp_us, rollout_hp_us_after

    assert_cpp_engine(state, what="拆/升 s1hp")
    t0 = time.perf_counter()
    cands = _s1hp_tower_candidates(state, player, cls)
    if not cands:
        return None
    horizon = int(S1HP_H)
    lam = s1hp_refund_lambda()
    hold = rollout_hp_us(state, player, horizon)          # HOLD 基线（CRN 起点）
    best_key: tuple[float, int, int] | None = None
    best_op = None
    for op in cands:
        s2 = state.clone()
        s2.apply_operation_list(int(player), [op])
        score = float(rollout_hp_us_after(s2, player, horizon) - hold)
        if lam:
            score += lam * float(state.operation_income(int(player), op))   # 拆>0 返还 / 升<0 花费
        key = (-score, int(op.arg0), int(op.arg1))
        if best_key is None or key < best_key:
            best_key, best_op = key, op
    _check_slow(t0, f"{class_semantics(cls)} s1hp（{len(cands)} 个候选）")
    return _op_to_pos(best_op)

# ─── **M34 插队**：`posnet` 位置层（已训好的小位置网，单次前向 ~ms）─────────────
_POSNET: dict = {"cache": {}, "feat": None, "stats": {"calls": 0, "ms": []},
                 "ckpt": "checkpoints/posnet_rng_smallgeo_20261117.pt"}
#: 按臂覆盖的 posnet ckpt（`eval_ppo_v3_vs_ppo.py --posnet-a/b`；None = 用 env/默认）
_POSNET_CKPT_OVR: dict = {"ckpt": None}


class _PosNetOld:
    """**老 posnet**（`posnet_A_k5_m32.pt`，三网 ckpt 的 `pos_model` 支路）的推理 wrapper。

    接口与新网一致：`action_map_state(state, player, feat) -> (24,19,19)`。
    走 `load_three_models` 拿 `pos_model`，前向是 `pos_model(board, stats)["action_map"]`
    （`train_pos_rng.py:200` 同一个调用）。
    """

    def __init__(self, path: str, device: str = "cpu"):
        import torch

        from my_ai.az_intent.az_selfplay import load_three_models

        self.torch = torch
        self.path = str(path)
        self.device = device
        _cls, _val, pos = load_three_models(str(path))
        pos.eval()
        pos.to(device)
        for q in pos.parameters():
            q.requires_grad_(False)
        self.pos = pos

    def action_map_state(self, state, player, feat, zeros96=None):
        import numpy as np

        obs = feat.encode_observation(state, int(player), np.zeros(96, dtype=np.float32))
        b = np.asarray(obs["board"], dtype=np.float32)
        st = np.asarray(obs["stats"], dtype=np.float32)
        with self.torch.no_grad():
            am = self.pos(self.torch.from_numpy(b).unsqueeze(0),
                          self.torch.from_numpy(st).unsqueeze(0))["action_map"]
        return am[0].cpu().numpy()


class _PPOIndependentPosition:
    """Inference adapter for the independently trained, board-only position CNN."""

    def __init__(self, path: str):
        import torch
        from my_ai.az_intent.train_pos_rng import make_small_posnet

        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("format") != "ppo_independent_position/1":
            raise ValueError(f"unsupported position checkpoint: {path}")
        self.model = make_small_posnet(dropout=0.0)
        self.model.load_state_dict(blob["model_state"], strict=True)
        self.model.eval().requires_grad_(False)
        self.temperature = float(blob["config"]["temperature"])

    def action_map_state(self, state, player, feat, zeros96=None):
        import torch

        obs = feat.encode_observation(state, int(player), np.zeros(96, dtype=np.float32))
        board = np.asarray(obs["board"], dtype=np.float16).astype(np.float32)
        with torch.no_grad():
            am = self.model(torch.from_numpy(board)[None])["action_map"][0]
        return am.numpy()


def posnet_classes() -> frozenset[int]:
    """`AZAI_PPO_V3_POSNET_CLASSES`（默认 `0,17`）—— 只对这两类启用，其余回落 catalog。"""
    raw = (os.environ.get(POSNET_CLASSES_ENV, "") or "").strip()
    if not raw:
        return frozenset({BUILD_CLS, 17})
    return frozenset(int(x) for x in raw.replace(";", ",").split(",") if x.strip())


def _posnet_ctx():
    """懒加载位置网（**按 ckpt 路径缓存**，支持两臂用不同 ckpt）+ 特征编码器。

    三种 ckpt 都支持：
    * **独立 PPO 位置网**（`format=ppo_independent_position/1`）= board-only 小 CNN；
    * **新网**（`small_net`/`arch`/`geo_spec` 键）= 0.23 MB 小 CNN ⇒ `pos_small.load_pos_small`；
    * **老网**（三网 ckpt，`posnet_A_k5_m32.pt`）⇒ `_PosNetOld`（`pos_model(board, stats)["action_map"]`）。
    """
    from my_ai.az_intent.ppo_v3_collect import default_feat

    ck = (_POSNET_CKPT_OVR["ckpt"] or (os.environ.get(POSNET_CKPT_ENV, "") or "").strip()
          or _POSNET["ckpt"])
    pth = Path(ck)
    if not pth.is_absolute():
        pth = _REPO_ROOT / pth
    key = str(pth)
    if key not in _POSNET["cache"]:
        import torch

        blob = torch.load(key, map_location="cpu")
        if isinstance(blob, dict) and blob.get("format") == "ppo_independent_position/1":
            _POSNET["cache"][key] = _PPOIndependentPosition(key)
        elif isinstance(blob, dict) and "small_net" in blob:
            from my_ai.az_intent.pos_small import load_pos_small
            _POSNET["cache"][key] = load_pos_small(key)
        else:
            _POSNET["cache"][key] = _PosNetOld(key)     # 老网（三网 ckpt 的 pos_model 支路）
    if _POSNET["feat"] is None:
        _POSNET["feat"] = default_feat()
    return _POSNET["cache"][key], _POSNET["feat"]


def _pos_posnet(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """位置网 `action_map[cls]` 在合法格上取 argmax（与 s1hp 同一接口）。

    * 独立 PPO 新格式处理 0–20；旧格式只处理格子型类 0 / 17–20；
    * 逐个 `can_apply` 校验（同分取 `(x,y)` 字典序，与 s1hp 的 `-x` 破平一致）；
    * 旧格式的非格子型（1–16）返回 None，由调用方回落到 catalog。
    """
    import time as _time

    t0 = _time.perf_counter()
    ps, feat = _posnet_ctx()
    if isinstance(ps, _PPOIndependentPosition):
        from my_ai.az_intent.ppo_position_train import legal_position_ops

        candidates = legal_position_ops(state, int(player), int(cls))
        if not candidates:
            return None
        scores = np.asarray(ps.action_map_state(state, int(player), feat), dtype=np.float32)[int(cls)]
        xy = min(candidates, key=lambda cell: (-float(scores[cell]), cell[0], cell[1]))
        _POSNET["stats"]["calls"] += 1
        _POSNET["stats"]["ms"].append((_time.perf_counter() - t0) * 1000.0)
        return _op_to_pos(candidates[xy])
    if int(cls) not in _SUPER_SCORE and int(cls) != BUILD_CLS:
        return None
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    am = np.asarray(ps.action_map_state(state, int(player), feat), dtype=np.float32)
    legal = np.asarray(_position_mask(state, int(player))[int(cls)], dtype=bool)
    xs, ys = np.nonzero(legal)                       # row-major ⇒ (x,y) 字典序
    if xs.size == 0:
        return None
    scores = am[int(cls)][xs, ys]
    order = np.lexsort((ys, xs, -scores))            # 主键 -score、次 x、再 y（与 s1hp 同序）
    op_type = (OperationType.BUILD_TOWER if int(cls) == BUILD_CLS
               else getattr(OperationType, _SUPER_SCORE[int(cls)][1]))
    for i in order:
        x, y = int(xs[i]), int(ys[i])
        op = Operation(op_type, x, y)
        try:
            if state.can_apply_operation(int(player), op):
                _POSNET["stats"]["calls"] += 1
                _POSNET["stats"]["ms"].append((_time.perf_counter() - t0) * 1000.0)
                return (int(op_type), x, y)
        except Exception:                                      # noqa: BLE001
            continue
    _POSNET["stats"]["calls"] += 1
    _POSNET["stats"]["ms"].append((_time.perf_counter() - t0) * 1000.0)
    return None


# ─── **M34 终版**：`flatroll` 位置层（复现搜索阶段 2 的 flat rollout 口径）─────────
def flatroll_classes() -> frozenset[int]:
    raw = (os.environ.get(FLATROLLOUT_CLASSES_ENV, "") or "").strip()
    if not raw:
        return frozenset({BUILD_CLS, 17})
    return frozenset(int(x) for x in raw.replace(";", ",").split(",") if x.strip())


def _flatroll_prob(round_idx: int) -> float:
    """与 `FlatRolloutGreedy._prob_for_round` **同一条公式**（BASE 用 `decay(1.0,3.0)`）。"""
    if _flatroll_env("AZAI_FLAT_PROB_MODE", "decay") == "const":
        return float(_flatroll_env("AZAI_FLAT_ACT_PROB", "0.6"))
    c = float(_flatroll_env("AZAI_FLAT_DECAY_C", "1.0"))
    k = float(_flatroll_env("AZAI_FLAT_DECAY_K", "3.0"))
    return float(c * np.exp(-round_idx / max(k, 1e-9)))


def _flatroll_env(name: str, default: str) -> str:
    return (os.environ.get(name, "") or "").strip() or default


def _flatroll_opp_action(sim: Any, opp: int, rng: Any, p: float, cells: list) -> Any:
    """对手随机动作（`_decide_actions` 的 `random` + `random_side=opponent` 分支，逐条照搬）。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    if float(rng.random()) >= p:
        return None
    build_ratio = float(_flatroll_env("AZAI_FLAT_BUILD_RATIO", "0.7"))
    if float(rng.random()) < build_ratio:
        try:
            cost = int(sim.build_tower_cost(sim.tower_count(opp)))
            coins = int(sim.coins[opp])
        except Exception:                                          # noqa: BLE001
            cost, coins = -1, -1
        if cost >= 0 and coins >= cost:
            occ = {(t.x, t.y) for t in sim.towers_of(opp)}
            cand = [c for c in cells[opp] if c not in occ]
            if cand:
                x, y = cand[int(rng.integers(len(cand)))]
                return Operation(OperationType.BUILD_TOWER, int(x), int(y))
    tws = list(sim.towers_of(opp))
    if tws:
        tw = tws[int(rng.integers(len(tws)))]
        return Operation(OperationType.DOWNGRADE_TOWER, int(tw.tower_id), -1)
    return None


_FLATROLL: dict = {"stats": {"calls": 0, "cands": 0, "ms": []}, "on": False}


def _pos_flatroll(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """**搜索阶段 2 口径**的选位置：候选=全部合法位置；每个候选 N 次 rollout（对手随机、我方 idle）。

    叶子打分用**叶值网 V**（tanh，复用 `_leaf_values_with`）⇒ 取 `mean(V)` 最大的位置。
    成本 ≈ `#候选 × N × H` 次 `advance_round`（建塔 33×64×16 ≈ 3.4 万次）⇒ **只用于评测**。
    """
    import time as _time

    from SDK.utils.constants import HIGHLAND_CELLS

    t0 = _time.perf_counter()
    ctx = _vleaf_ctx()                       # 叶值网 + `_leaf_values_with` 空壳（复用）
    torch = ctx["torch"]
    vm, feat, leaf = ctx["vm"], ctx["feat"], ctx["leaf"]
    N = max(1, int(_flatroll_env("AZAI_FLAT_ROLLOUTS", "64")))
    H = max(1, int(_flatroll_env("AZAI_FLAT_HORIZON", "16")))
    pl = int(player)
    rng = np.random.default_rng(
        (int(getattr(state, "round_index", 0)) * 1000003 + pl * 97 + int(cls)) & 0x7FFFFFFF)
    cells = {0: list(HIGHLAND_CELLS[0]), 1: list(HIGHLAND_CELLS[1])}

    # 候选 = **该类的全部合法位置**（不截断）
    cands = []
    for op in _random_candidate_ops(state, pl, int(cls)):
        try:
            if state.can_apply_operation(pl, op):
                cands.append(op)
        except Exception:                                          # noqa: BLE001
            continue
    if not cands:
        return None

    opp = 1 - pl
    scores = np.zeros(len(cands), dtype=np.float64)
    for ci, op in enumerate(cands):
        base = state.clone()
        try:
            base.apply_operation_list(pl, [op])
        except Exception:                                          # noqa: BLE001
            scores[ci] = -1e9
            continue
        leaves = []
        for _n in range(N):
            sim = base.clone()
            for r in range(H):
                if sim.terminal:
                    break
                a = _flatroll_opp_action(sim, opp, rng, _flatroll_prob(r), cells)
                if a is not None:
                    try:
                        sim.apply_operation_list(opp, [a])
                    except Exception:                              # noqa: BLE001
                        pass
                sim.advance_round()
            leaves.append(sim)
        vals = leaf._leaf_values_with(vm, feat, leaves, pl)
        scores[ci] = float(np.mean(vals))

    best = int(np.lexsort((np.array([int(o.arg1) for o in cands]),
                           np.array([int(o.arg0) for o in cands]),
                           -scores))[0])
    _FLATROLL["stats"]["calls"] += 1
    _FLATROLL["stats"]["cands"] += len(cands)
    _FLATROLL["stats"]["ms"].append((_time.perf_counter() - t0) * 1000.0)
    if os.environ.get("AZAI_PPO_V3_FLATROLL_TRACE", "") == "1":
        print(f"[flatroll] p{pl} round={int(getattr(state, 'round_index', -1))} cls={int(cls)} "
              f"n_cand={len(cands)} 选中={(int(cands[best].arg0), int(cands[best].arg1))} "
              f"score={scores[best]:+.4f} 次优={np.sort(scores)[-2]:+.4f} "
              f"n_cand_eff={len(cands)}", file=sys.stderr, flush=True)
    return _op_to_pos(cands[best])


# ─── **M34 修正**：`vleaf` 位置层（**真搜索口径**：16 回合策略 rollout + **叶值网 V**）──
_VLEAF: dict = {"pol": None, "feat": None, "macro": None, "vm": None, "leaf": None,
                "torch": None, "on": False, "stats": {"calls": 0, "cands": 0, "ms": []}}


def vleaf_classes() -> frozenset[int]:
    raw = (os.environ.get(VLEAF_CLASSES_ENV, "") or "").strip()
    if not raw:
        return frozenset({BUILD_CLS, 17})
    return frozenset(int(x) for x in raw.replace(";", ",").split(",") if x.strip())


def _vleaf_ctx():
    """懒加载：自对弈策略（`AZAI_PPO_V3_POS_VLEAF_POLICY`）+ 叶值网（`..._CKPT`）。"""
    if _VLEAF["pol"] is not None:
        return _VLEAF
    import torch

    from my_ai.az_intent.ppo_v3_collect import default_feat, policy_spec
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    def _abs(p: str) -> str:
        q = Path(p)
        return str(q if q.is_absolute() else (_REPO_ROOT / q))

    pol_ck = (os.environ.get(VLEAF_POLICY_ENV, "") or "").strip() \
        or "training_history/ppo_v3_m5_long/iter0200.pt"
    pol, _m = load_ckpt(_abs(pol_ck), device="cpu")
    pol.eval()
    _VLEAF["pol"] = pol
    _VLEAF["feat"] = default_feat()
    _VLEAF["macro"] = tuple(int(c) for c in policy_spec(pol, ckpt_path=None)["macro"])
    # 叶值网：直接取三网 ckpt 的 `value_state`（**与部署搜索同一张叶子值网**）
    val_ck = (os.environ.get(VLEAF_VALUE_ENV, "") or "").strip() \
        or "checkpoints/posnet_A_k5_m32.pt"
    blob = torch.load(_abs(val_ck), map_location="cpu")
    if isinstance(blob, dict) and "value_state" in blob:
        from my_ai.az_intent.az_selfplay import load_three_models
        _cls, _pos, vm = load_three_models(_abs(val_ck))
        vm.eval()
        _VLEAF["vm"] = vm
    else:
        from my_ai.az_intent.value_net import ValueNetwork   # 独立 `ValueNetwork`（AZAI_VALUE_CKPT 口径）
        vm = ValueNetwork()
        vm.load_state_dict(blob.get("state_dict", blob))
        vm.eval()
        _VLEAF["vm"] = vm
    # 叶子后处理**复用**现役实现（tanh / terminal ±1 / 金币项）：借一个空壳对象调它的方法
    _VLEAF["torch"] = torch
    from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy
    leaf = FlatRolloutGreedy.__new__(FlatRolloutGreedy)
    leaf.critic_leaf = None
    leaf.value_tanh = True
    leaf.value_batch = 64
    leaf.eval_mode = "net"
    leaf.leaf_coin_alpha = 0.0
    leaf.leaf_coin_mode = "hinge90"
    leaf.leaf_ant_k = 0.0
    leaf.leaf_hp_k = 0.0
    _VLEAF["leaf"] = leaf
    return _VLEAF


def _vleaf_policy_op(state: Any, player: int, *, gen: Any) -> Any:
    """自对弈策略给一方出一手（位置层走 catalog：靠 `_VLEAF['on']` 防递归）。"""
    import numpy as np

    from my_ai.az_intent.ppo_v3 import masked_log_softmax

    ctx = _vleaf_ctx()
    pol, feat, macro = ctx["pol"], ctx["feat"], ctx["macro"]
    torch = ctx.get("torch") or __import__("torch")
    ctx["torch"] = torch
    av = available_classes(state, int(player), macro=macro)
    obs = feat.encode_observation(state, int(player), np.zeros(96))
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _c in av:
        mask[int(m_id)] = True
    if not mask.any():
        return None
    with torch.no_grad():
        logits = pol({"board": torch.from_numpy(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0),
                      "stats": torch.from_numpy(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)})
        logp = masked_log_softmax(logits.view(1, -1),
                                  torch.from_numpy(mask).view(1, -1))[0]
    probs = logp.exp()
    probs = probs / probs.sum().clamp(min=1e-12)
    m_id = int(torch.multinomial(probs, 1, generator=gen).item())
    return decode_action(state, int(player), int(macro[m_id]))


def _pos_vleaf(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """**真搜索口径**：候选逐个 `clone → 落 op → 双方策略推进 H=16 → V(leaf)`（根视角、tanh）取 argmax。

    与 `rollout` 的差别（**上次口径错在这里**）：叶子打分用**叶值网 V**，不是原始基地 HP；
    视界 16（README 的 BASE 口径）；候选 K=8；每个候选 1 次。
    成本预期 300-800 ms/次 ⇒ **只用于评测，不进训练循环**。
    """
    import time as _time

    from my_ai.az_intent import ppo_v3_pos as _self   # 防递归标记在 `_VLEAF["on"]`

    t0 = _time.perf_counter()
    H = _rollout_env_int(VLEAF_H_ENV, 16)
    K = max(1, _rollout_env_int(VLEAF_K_ENV, 8))
    ctx = _vleaf_ctx()
    torch = ctx["torch"]
    gen = torch.Generator().manual_seed(
        (int(getattr(state, "round_index", 0)) * 1000003 + int(player) * 97 + int(cls)) & 0x7FFFFFFF)

    cands = []
    for _op in _random_candidate_ops(state, int(player), int(cls)):
        try:
            if state.can_apply_operation(int(player), _op):
                cands.append(_op)
        except Exception:                                          # noqa: BLE001
            continue
        if len(cands) >= K:
            break
    if not cands:
        return None

    leaves = []
    for op in cands:
        s2 = state.clone()
        try:
            s2.apply_operation_list(int(player), [op])
        except Exception:                                          # noqa: BLE001
            leaves.append(None)
            continue
        for _r in range(H):
            if s2.terminal:
                break
            for pl in (0, 1):
                o = _vleaf_policy_op(s2, pl, gen=gen)
                if o is not None:
                    try:
                        s2.apply_operation_list(pl, [o])
                    except Exception:                              # noqa: BLE001
                        pass
            if not s2.terminal:
                s2.advance_round()
        leaves.append(s2)

    idx = [i for i, st in enumerate(leaves) if st is not None]
    if not idx:
        return None
    vals = ctx["leaf"]._leaf_values_with(ctx["vm"], ctx["feat"],
                                         [leaves[i] for i in idx], int(player))
    best_i, best_v = None, -1e9
    for rank, i in enumerate(idx):
        v = float(vals[rank])
        op = cands[i]
        key = (-v, int(op.arg0), int(op.arg1))
        if best_i is None or key < best_i[0]:
            best_i = (key, op)
            best_v = v
    _VLEAF["stats"]["calls"] += 1
    _VLEAF["stats"]["cands"] += len(cands)
    _VLEAF["stats"]["ms"].append((_time.perf_counter() - t0) * 1000.0)
    return None if best_i is None else _op_to_pos(best_i[1])


# ─── **追加 A（M34）**：`rollout` 位置层 —— 候选逐个做"**双方按策略下**"的 M×N rollout ──
_ROLLOUT: dict = {"on": False, "pol": None, "feat": None, "macro": None, "sd": None,
                  "stats": {"calls": 0, "cands": 0, "ms": []}}


# ─── **M39 早升级**（`AZAI_PPO_FORCE_UPGRADE_*`，默认全 off ⇒ 逐位不变）───────
#   动机（`docs/runnerup_economy_20261122.md`）：亚军**第 32 回合**就升级、目标 HEAVY/SNIPER；
#   我们**第 362 回合**才升、而且升 PRODUCER ⇒ 差 330 回合（全程 79%）+ 升错类型。
#   ⇒ 本开关把"round ≥ R 且 coins ≥ C 且该升级类可执行"时**强制选那个类**（位置仍走位置层）。
FORCE_UPG_R_ENV = "AZAI_PPO_FORCE_UPGRADE_R"          # 默认 0 = off
FORCE_UPG_COINS_ENV = "AZAI_PPO_FORCE_UPGRADE_COINS"  # 默认 60
FORCE_UPG_TARGETS_ENV = "AZAI_PPO_FORCE_UPGRADE_TARGETS"  # 默认 "1,23"（HEAVY, SNIPER）
FORCE_UPG_EVERY_ENV = "AZAI_PPO_FORCE_UPGRADE_EVERY"      # 冷却：每 N 回合最多强制一次（默认 1）
FORCE_UPG_STATS: dict = {"taken": 0, "checked": 0, "by_target": {}}


def force_upgrade_op(state: Any, player: int) -> Any:
    """**M39 早升级**：满足条件就直接构造 `UPGRADE_TOWER(tower_id, target_type)`，否则 None。

    ⚠️ **必须绕过 `available_classes`**：实测它要求 `direct_child_class(t.tower_type, cls)` 非空，
    而 **BASIC 塔（type 0）在类表里查不到子类型** ⇒ 升级类永远不进可用集
    （与 M33「有塔时菜单 100% 无升级候选」同源）。
    这里直接遍历 `TOWER_UPGRADE_TREE[t.tower_type]`（引擎口径），与 `bundle_mcts` 的 `MENU_EXTRA=upgrade` 修法一致。

    环境变量：
    * `AZAI_PPO_FORCE_UPGRADE_R`（默认 0 = **off**）——`round_index >= R` 才强制；
    * `AZAI_PPO_FORCE_UPGRADE_COINS`（默认 60）；
    * `AZAI_PPO_FORCE_UPGRADE_TARGETS`（默认 `"1,23"` = **HEAVY, SNIPER**，与亚军一致；按顺序取第一个可执行）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import TOWER_UPGRADE_TREE, OperationType

    _raw_r = (os.environ.get(FORCE_UPG_R_ENV, "") or "").strip()
    r = int(_raw_r) if _raw_r else 0
    if r <= 0:
        return None
    FORCE_UPG_STATS["checked"] += 1
    _rnd = int(getattr(state, "round_index", 0))
    if _rnd < r:
        return None
    # **冷却**（2026-11-22 修）：第一版没有冷却 ⇒ 一旦 round≥R 且 coins≥60 就**每回合都强制升级**
    #   ⇒ 建塔/拆塔/闪电全停 ⇒ 实测 vs rv4 **0/16、Δhp −24**（不是假设错，是实现太粗暴）。
    _raw_e = (os.environ.get(FORCE_UPG_EVERY_ENV, "") or "").strip()
    _every = int(_raw_e) if _raw_e else 1
    if _every > 1 and (_rnd - int(FORCE_UPG_STATS.get("last_round", -10**9))) < _every:
        return None
    # ⚠️ 不能写 (... or "60").strip() or 60：`"0"` 是 falsy ⇒ 会被吞成 60（刚踩过）
    _raw_c = (os.environ.get(FORCE_UPG_COINS_ENV, "") or "").strip()
    c_need = int(_raw_c) if _raw_c else 60
    try:
        if int(state.coins[int(player)]) < c_need:
            return None
    except Exception:                                          # noqa: BLE001
        return None
    raw = (os.environ.get(FORCE_UPG_TARGETS_ENV, "") or "1,23").strip()
    targets = [int(x) for x in raw.replace(";", ",").split(",") if x.strip()]
    try:
        towers = sorted(state.towers_of(int(player)), key=lambda t: int(t.tower_id))
    except Exception:                                          # noqa: BLE001
        return None
    for t in towers:
        kids = [int(k) for k in TOWER_UPGRADE_TREE.get(int(t.tower_type), ())]
        if not kids:
            continue
        for tg in targets:
            if kids and tg not in kids:
                continue
            op = Operation(OperationType.UPGRADE_TOWER, int(t.tower_id), int(tg))
            try:
                if not state.can_apply_operation(int(player), op):
                    continue
            except Exception:                                  # noqa: BLE001
                continue
            FORCE_UPG_STATS["taken"] += 1
            FORCE_UPG_STATS["last_round"] = _rnd
            FORCE_UPG_STATS["by_target"][int(tg)] = FORCE_UPG_STATS["by_target"].get(int(tg), 0) + 1
            return op
    return None


def force_upgrade_summary() -> str:
    s = FORCE_UPG_STATS
    if int(s.get("calls_summary_marker", 0)) == 0:
        s["calls_summary_marker"] = 1
    return (f"[force_upg] taken={s['taken']} checked={s['checked']} "
            f"by_target={s['by_target']}")


def pos_rollout_classes() -> frozenset[int]:
    """`AZAI_PPO_V3_POS_ROLLOUT_CLASSES`（默认 `0,17` = 建塔 + 闪电）—— R_cheap 口径。"""
    raw = (os.environ.get(POS_ROLLOUT_CLASSES_ENV, "") or "").strip()
    if not raw:
        return frozenset({BUILD_CLS, 17})
    return frozenset(int(x) for x in raw.replace(";", ",").split(",") if x.strip())


def _rollout_env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name, "") or "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}: 无法解析整数 {raw!r}") from exc


def _rollout_ctx():
    """懒加载"用来自我对弈的策略"（默认 `training_history/ppo_v3_m5_long/iter0200.pt`）。"""
    if _ROLLOUT["pol"] is not None:
        return _ROLLOUT["pol"], _ROLLOUT["feat"], _ROLLOUT["macro"]
    import torch

    from my_ai.az_intent.ppo_v3_collect import default_feat, policy_spec, policy_stats_dim
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    ck = os.environ.get(POS_ROLLOUT_CKPT_ENV, "").strip() \
        or "training_history/ppo_v3_m5_long/iter0200.pt"
    pth = Path(ck)
    if not pth.is_absolute():
        pth = _REPO_ROOT / pth
    pol, _meta = load_ckpt(str(pth), device="cpu")
    pol.eval()
    spec = policy_spec(pol, ckpt_path=None)
    _ROLLOUT["pol"] = pol
    _ROLLOUT["feat"] = default_feat()
    _ROLLOUT["macro"] = tuple(int(c) for c in spec["macro"])
    _ROLLOUT["sd"] = int(policy_stats_dim(pol))
    _ROLLOUT["torch"] = torch
    return _ROLLOUT["pol"], _ROLLOUT["feat"], _ROLLOUT["macro"]


def _policy_op(state: Any, player: int, *, sample: bool, gen: Any = None):
    """用策略给一方出一手（**位置层走 catalog**：靠 `_ROLLOUT["on"]` 防递归）。"""
    import numpy as np

    from my_ai.az_intent.ppo_v3 import masked_log_softmax

    pol, feat, macro = _rollout_ctx()
    torch = _ROLLOUT["torch"]
    av = available_classes(state, int(player), macro=macro)
    obs = feat.encode_observation(state, int(player), np.zeros(96))
    board = np.asarray(obs["board"], dtype=np.float32)
    stats = np.asarray(obs["stats"], dtype=np.float32)
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _c in av:
        mask[int(m_id)] = True
    if not mask.any():
        return None
    with torch.no_grad():
        logits = pol({"board": torch.from_numpy(board).unsqueeze(0),
                      "stats": torch.from_numpy(stats).unsqueeze(0)})
        logp = masked_log_softmax(logits.view(1, -1),
                                  torch.from_numpy(mask).view(1, -1))[0]
    if sample:
        probs = logp.exp()
        probs = probs / probs.sum().clamp(min=1e-12)
        m_id = int(torch.multinomial(probs, 1, generator=gen).item())
    else:
        m_id = int(torch.argmax(logp).item())
    cls = int(macro[m_id])
    return decode_action(state, int(player), cls)


def _pos_rollout(state: Any, player: int, cls: int) -> tuple[int, int, int] | None:
    """**追加 A**：候选逐个 clone → 落 op → **双方按策略**推进 N 回合 → mean Δhp 最大者。

    * 与 `s1hp` 的唯一差别：rollout 里**双方都按策略出招**（s1hp 是双方 HOLD）；
    * **防递归**：rollout 期间 `_ROLLOUT["on"]=True` ⇒ `rule_position` 对 `rollout` 源回落到
      `catalog`（否则每个内层决策又会再跑一遍 rollout，指数爆炸）；
    * 成本：`#候选(≤K) × M × N × 2` 次策略前向；**必须实测**（默认 N=8/M=1/K=8）。
    """
    import time as _time

    from my_ai.az_intent.light_s1hp import rollout_hp_us

    t0 = _time.perf_counter()
    K = max(1, _rollout_env_int(POS_ROLLOUT_K_ENV, 4))
    N = max(1, _rollout_env_int(POS_ROLLOUT_N_ENV, 8))
    M = max(1, _rollout_env_int(POS_ROLLOUT_M_ENV, 1))
    sample = (os.environ.get("AZAI_PPO_V3_POS_ROLLOUT_MODE", "sample").strip().lower()
              != "argmax")
    # ⚠️ 必须先过 can_apply 再截 top-K：否则前 K 个候选可能全是占位/不合法格
    #   ⇒ 全部 rollout 都拿到 -1e9 ⇒ 返回不可执行的 op（冒烟实测 18/20 次）。
    _all = _random_candidate_ops(state, int(player), int(cls))
    cands = []
    for _op in _all:
        try:
            if state.can_apply_operation(int(player), _op):
                cands.append(_op)
        except Exception:                                      # noqa: BLE001
            continue
        if len(cands) >= K:
            break
    if not cands:
        return None
    _rollout_ctx()
    torch = _ROLLOUT["torch"]
    gen = torch.Generator().manual_seed(
        hash((int(getattr(state, "round_index", 0)), int(player), int(cls))) & 0x7FFFFFFF)
    hold = rollout_hp_us(state, int(player), N)          # HOLD 基线（同 s1hp 口径）
    best: tuple[float, int, int] | None = None
    best_op = None
    _ROLLOUT["on"] = True
    try:
        for op in cands:
            tot = 0.0
            for _m in range(M):
                s2 = state.clone()
                try:
                    s2.apply_operation_list(int(player), [op])
                except Exception:                                  # noqa: BLE001
                    tot = -1e9
                    break
                for _r in range(N):
                    if s2.terminal:
                        break
                    for pl in (0, 1):
                        o = _policy_op(s2, pl, sample=sample, gen=gen)
                        if o is not None:
                            try:
                                s2.apply_operation_list(pl, [o])
                            except Exception:                      # noqa: BLE001
                                pass
                    if not s2.terminal:
                        s2.advance_round()
                tot += float(int(s2.bases[int(player)].hp) - hold)
            score = tot / float(M)
            key = (-score, int(op.arg0), int(op.arg1))
            if best is None or key < best:
                best, best_op = key, op
    finally:
        _ROLLOUT["on"] = False
    _ROLLOUT["stats"]["calls"] += 1
    _ROLLOUT["stats"]["cands"] += len(cands)
    _ROLLOUT["stats"]["ms"].append((_time.perf_counter() - t0) * 1000.0)
    if os.environ.get("AZAI_PPO_V3_POS_MAX_MS", ""):
        _check_slow(t0, f"rollout 位置层（{len(cands)} 候选 × M={M} × N={N}）")
    return None if best_op is None else _op_to_pos(best_op)


#: 可注入的位置层（默认空 = 按 `pos_source()`/`POS_RERANK` 分派）。测试按类塞 stub 用。
POS_FN: dict[int, Callable[..., Any]] = {}

def _pos_adaptive_family(state: Any, player: int, cls: int, mode: str) -> tuple[int, int, int] | None:
    from my_ai.az_intent.adaptive_flat_pos import _position_prior, select

    candidates = [op for op in _random_candidate_ops(state, player, cls)
                  if state.can_apply_operation(player, op)]
    if not candidates:
        return _pos_legal_fallback(state, player, cls)
    prior = (_position_prior(state, player, cls, candidates)
             if mode == "adaptive_flat" else None)
    chosen = select(state, player, cls, game_seed=random_game_seed(),
                    candidates=candidates, uniform_flat=mode == "uniform_flat",
                    uniform_budget=mode == "uniform_budget", prior_scores=prior)
    return _op_to_pos(chosen)

def rule_position(state: Any, player: int, cls: int,
                  pos_fn: Callable[..., Any] | None = None) -> tuple[int, int, int] | None:
    """类 → `(op_type, arg0, arg1)`（**确定性**；HOLD/21/22 或无落点 ⇒ `None`）。

    分层见模块 docstring。`pos_fn` / `POS_FN[cls]`：**可注入**（单测塞 stub ⇒ 不跑 s1hp，秒级）。

    ⚠️ 返回**引擎 op 口径**（建塔 op=11 而位置网通道=0）；`arg0/arg1` 随 op 变：建塔/超武 =
    `(x,y)`；升级 = `(tower_id, **直接子类型**)`；降级 = `(tower_id,-1)`；基地升级 = `(-1,-1)`。
    ⚠️ **贵**（s1hp 建塔/闪电 H=32：C++ 107/67 ms、Python 3812/2278 ms）⇒ **只给"被采到的类"调一次**。
    """
    cls, player = int(cls), int(player)
    observe_towers(state, player)          # **M29**：登记塔龄（R=0 时零开销）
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
    # This mode covers every location-bearing class.  Historical per-class
    # source defaults otherwise route tower upgrades/downgrades to catalog.
    if pos_source() in ("adaptive_flat", "uniform_flat", "uniform_budget"):
        return _pos_adaptive_family(state, player, cls, pos_source())
    # **M26/M27**：5 路独立开关；不设时
    #   建塔/闪电 ⇒ 跟随 `POS_SOURCE`（M26 之前就是这样）；
    #   拆塔/升级 ⇒ **catalog**（M26 之前它们也走 `_pos_catalog`）⇒ 现役配置逐位不变。
    if cls == BUILD_CLS:
        src = pos_source_build()
    elif cls == 17:
        src = pos_source_light()
    elif cls == DOWNGRADE_CLS:
        src = pos_source_downgrade()
    elif cls in TUPGRADE_CLASSES:
        src = pos_source_upgrade()
    else:
        src = pos_source()
    if src in ("adaptive_flat", "uniform_flat", "uniform_budget"):
        return _pos_adaptive_family(state, player, cls, src)
    # s1hp 臂也可能返回 None（预筛把格筛空 / 无可打分格 / 候选全不合法）⇒ 同样要兜底，否则
    # "available_classes 说可选、decode 说 None" 的 B3 违例会出现在 s1hp 训练里。
    if src == "s1hp" and cls == BUILD_CLS:
        return _pos_build(state, player, cls) or _pos_legal_fallback(state, player, cls)
    if src == "s1hp" and cls == 17:
        return _pos_lightning(state, player, cls) or _pos_legal_fallback(state, player, cls)
    if src == "s1hp" and (cls == DOWNGRADE_CLS or cls in TUPGRADE_CLASSES):
        return _pos_s1hp_tower(state, player, cls) or _pos_legal_fallback(state, player, cls)
    if src == "flatroll" and not _FLATROLL["on"]:
        if int(cls) in flatroll_classes():
            _FLATROLL["on"] = True
            try:
                return _pos_flatroll(state, player, cls) or _pos_legal_fallback(state, player, cls)
            finally:
                _FLATROLL["on"] = False
        return _pos_catalog(state, player, cls)
    if src == "flatroll":
        src = "catalog"          # 内层防递归
    if src == "vleaf" and _VLEAF["on"]:
        src = "catalog"          # 内层（rollout 里）一律走 catalog，防递归
    if src == "vleaf" and not _VLEAF["on"]:
        if int(cls) in vleaf_classes():
            _VLEAF["on"] = True
            try:
                return _pos_vleaf(state, player, cls) or _pos_legal_fallback(state, player, cls)
            finally:
                _VLEAF["on"] = False
        return _pos_catalog(state, player, cls)
    if src == "posnet":
        if int(cls) in posnet_classes():
            return _pos_posnet(state, player, cls) or _pos_legal_fallback(state, player, cls)
        return _pos_catalog(state, player, cls)
    if src == "rollout" and not _ROLLOUT["on"]:
        # **R_cheap 口径**：只对 `AZAI_PPO_V3_POS_ROLLOUT_CLASSES`（默认 0,17）启用；
        # 其余类回落到 catalog（类 16 / 1-15 本来就走 catalog，见 M27 的默认值）。
        if int(cls) in pos_rollout_classes():
            return _pos_rollout(state, player, cls) or _pos_legal_fallback(state, player, cls)
        return _pos_catalog(state, player, cls)
    if src == "random":
        return _pos_random(state, player, cls) or _pos_legal_fallback(state, player, cls)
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
    （rollout 应走 `step_decision`，它会直接炸而不是静默计数）。
    """
    op = _pos_to_operation(rule_position(state, player, cls, pos_fn=pos_fn))
    if op is None:
        return None
    return op if state.can_apply_operation(int(player), op) else None

# ─── 4. 可用动作集（**精确且便宜**：不跑 s1hp/不碰 catalog） ────────────────
def available_classes(state: Any, player: int, *, macro: Sequence[int] | None = None,
                      allowed: frozenset[int] | None = None) -> list[tuple[int, int]]:
    """`[(macro_id, cls)]`：**只列此刻真有可执行实例的类**（HOLD 恒在）。

    判定**不用位置层、也不碰官方候选生成器**（否则每决策 24 次 s1hp = 几秒）：逐类做等价的廉价检查
    （建塔：有空高地格且买得起；升级：有己方塔的**直接子类型**类号吻合且 `can_apply`；
    降级/基地升级：`can_apply`；超武：cd==0 + 金币够 + 有候选目标）⇒ **与 `decode_action` 的成功条件一致**
    （`step_decision` 在生产代码里守着这条）。
    """
    from SDK.utils.constants import (HIGHLAND_CELLS, SUPER_WEAPON_STATS, OperationType,
                                     SuperWeaponType)
    from SDK.backend.model import Operation

    player = int(player)
    observe_towers(state, player)           # **M29**：塔龄表要在可用性判定前是新鲜的（R=0 零开销）
    cls_list = tuple(macro or macro_classes())
    allow = allowed_classes() if allowed is None else frozenset(int(c) for c in allowed)
    ban = banned_classes()          # **M17**：`--ban-classes`（默认空 ⇒ 一个分支都不进）
    towers = list(state.towers_of(player))
    coins = int(state.coins[player])
    out: list[tuple[int, int]] = []
    for macro_id, cls in enumerate(cls_list):
        cls = int(cls)
        if cls in ban:                                   # 永不进入可用集（动作空间仍是 24 维）
            continue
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
            # **M29**：`R > 0` 时"建塔后 R 回合内的塔"不算合法拆塔目标 ⇒ 没有够老的塔时
            # 这一类**直接不可用**（与 `_pos_catalog` 的过滤同一判据 ⇒ B3 不破）。`R=0` 逐位不变。
            r_ban = ban_downgrade_building()
            op16 = [Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id)) for t in towers]
            ok16 = [op for op in op16 if state.can_apply_operation(player, op)]
            if r_ban > 0:
                ok16 = [op for op in ok16 if tower_age(state, player, int(op.arg0)) >= r_ban]
            if ok16:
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

# ─── 5. rollout 单步 + B3 守卫（生产代码里的断言，不只在单测） ──────────────
class DecodeMismatchError(RuntimeError):
    """采样到的类在 `available_classes` 里、却 `decode_action` 解不出来 —— B3 的守卫。"""

def dp_snapshot(state: Any, player: int, cls: int, av: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """决策点快照（只读、便宜）：给异常/日志用，不放进 buffer。"""
    player = int(player)
    snap: dict[str, Any] = {"player": player, "cls": int(cls),
                            "avail": [int(c) for _m, c in av],
                            "engine": engine_tag(state),          # 与 replay.json 的 "engine" 同口径
                            "round": getattr(state, "round_index", -1)}
    try:
        snap["coins"] = [int(c) for c in state.coins]
        snap["towers"] = [(int(t.tower_id), t.tower_type.name, int(t.x), int(t.y))
                          for t in state.towers_of(player)]
        snap["n_ants"] = [len(state.ants_of(0)), len(state.ants_of(1))]
        snap["cd"] = [int(x) for x in np.asarray(state.weapon_cooldowns[player]).ravel()]
    except Exception as exc:                    # noqa: BLE001 —— 快照失败不能掩盖原错误
        snap["snapshot_error"] = f"{type(exc).__name__}: {exc}"
    return snap

def step_decision(state: Any, player: int, cls: int, *, av: Sequence[tuple[int, int]] | None = None,
                  macro: Sequence[int] | None = None, allowed: frozenset[int] | None = None,
                  pos_fn: Callable[..., Any] | None = None) -> tuple[Any, dict[str, Any]]:
    """**rollout 的单步**（M1 的采集器就用这个）：`(op, dp 快照)`；不合法 ⇒ 抛异常 + 快照。

    B3 的守卫（生产代码，不只是单测）：采样到的类必须 **①** 在 `available_classes` 里、
    **②** `decode_action` 能给出 `can_apply` 通过的 op。任一不满足 ⇒ `DecodeMismatchError`，
    **宁可在采集时炸，也不要把不可执行的动作算进 logπ**。

    ⚠️ **不增加成本**：`av`/`decode` 本来就是 rollout 的必需品 ⇒ 这里只多一次 `in` 判断（实测 ≈0）；
    传入 `av` 可避免重算一遍可用集。
    """
    assert_cpp_engine(state, what="rollout（step_decision）")   # 正确性红线：只许 cpp_native
    av = list(av) if av is not None else available_classes(state, player, macro=macro, allowed=allowed)
    cls_set = {int(c) for _m, c in av}
    snap = dp_snapshot(state, player, cls, av)
    if int(cls) not in cls_set:
        raise DecodeMismatchError(
            f"类 {cls}（{class_semantics(cls)}）不在可用集 {sorted(cls_set)} 里 ⇒ 采样到了非法动作；"
            f"dp 快照 = {snap}")
    op = decode_action(state, player, int(cls), pos_fn=pos_fn)
    if op is None and int(cls) != HOLD_CLS:
        raise DecodeMismatchError(
            f"类 {cls}（{class_semantics(cls)}）在可用集里，但 decode_action 返回 None ⇒ "
            f"可用性与位置层不一致（B3）；dp 快照 = {snap}")
    return op, snap
