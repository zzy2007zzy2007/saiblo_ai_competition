#!/usr/bin/env python3
"""诊断：**把一座塔升级到二级（L2，200 币）**的因果值是多少 HP？（纯离线，单进程 CPU，**不加载任何网络/不碰 GPU**）

要回答的**唯一**问题
--------------------
`L1→L2`（花 **200** 币 = `LEVEL3_TOWER_UPGRADE_COST`）的**因果值**是多少 HP？
已知两个锚点（`docs/counterfactual_probe_20261112.md` / `docs/diag_upgrade_value_20261122.md`）：
  * 闪电（90 币）**+4.10 HP**（n=250，t≈19）；
  * `BASIC→L1`（60 币）**+0.34 HP @档1a（双方 HOLD）/ +0.05 HP @档1b（机会成本）**。
用户判据：`L2 > 2 HP` ⇒ 值得用辅助奖励把金币导向升级；`L2 ≈ 0` ⇒ 逼它升级是在优化错目标。

口径（**照抄** `counterfactual_probe` / `_diag_upgrade_value.py` §C，不自己发明）
--------------------------------------------------------------------------
`Γ(s,x)` = 从决策点 `s` 施加 `x` 之后推到终局的**己方视角终局血差** `hp_我 − hp_敌`；
`Δ = Γ(s, 升级L2) − Γ(s, HOLD)`。**直接 import 复用**
`counterfactual_probe.rollout_to_end / scripted_policy`，**没有重写 rollout**。
  * **档 1a**：`rollout_to_end(..., policy=None)` ⇒ 施加动作后**双方 HOLD** 到终局。
    这一档里钱**再也花不出去** ⇒ 测的是"**塔变强本身**"= **上界**（不含机会成本）。
  * **档 1b**：双方按 `scripted_policy`（买得起就先建塔、否则升最便宜的塔）继续出招 ⇒
    200 币**真的和塔竞争** ⇒ 测的是"**净**经济价值"。**两档都报**：1a 对任何经济动作都没有
    分辨力（L1 探针实证：1a 里连"建一座塔"都只有 +0.26 HP）。
  * **配对**：同一个 `s` 上 A=升级 / B=HOLD；`Γ(s,HOLD)` 一次算出，被该 dp 的所有候选共享。
  * **刻度尺**（同 dp、同口径、配对，**必须报**，否则读数会被读错）：`Δ_建塔` = 建一座 BASIC；
    `Δ_L1` = 把 BASIC 升到 L1（最便宜子类型）—— 后者就是 +0.34 锚点的同口径重算。

L2 的构造（关键，**别搞错**）
----------------------------
引擎里 `Tower.level` 是 `tower_type` 的**纯函数**（`Ant-Game/SDK/backend/model.py:297-302`：
`BASIC=0 / value<10 → 1 / 否则 → 2`）⇒ **"同类型 L1→L2"在本引擎根本不存在**。
所以 L2 的唯一合法形态 = **已有 L1 塔 → 它 `TOWER_UPGRADE_TREE` 里的直接子类型（值 ≥ 10）**：
```
BASIC(0)    → HEAVY(1) / QUICK(2) / MORTAR(3) / PRODUCER(4)          # 60 币，= 用户的 "L1"
HEAVY(1)    → HEAVY_PLUS(11) / ICE(12) / BEWITCH(13)                 # 200 币，= 用户的 "L2"
QUICK(2)    → QUICK_PLUS(21) / DOUBLE(22) / SNIPER(23)
MORTAR(3)   → MORTAR_PLUS(31) / PULSE(32) / MISSILE(33)
PRODUCER(4) → PRODUCER_FAST(41) / PRODUCER_SIEGE(42) / PRODUCER_MEDIC(43)
```
候选 = 我方每座 `level==1` 的塔 × 每个 `value>=10` 的直接子类型，且 `can_apply_operation` 为真
（**就等价于金币 ≥ 200**：`upgrade_tower_cost` 对 `value>=10` 恒返 200，脚本逐条断言过），
且施加后**实测真的生效**（C++ 对非法 op 静默丢弃 ⇒ 必须验 `apply_ops` 的签名变化）。

分组（**必须分组**：SNIPER 和 PRODUCER_FAST 完全不是一回事）
----------------------------------------------------------
`prod` = PRODUCER_FAST/SIEGE/MEDIC；`sniper` = SNIPER **单独一组**（怀疑它是唯一有价值的）；
`combat` = 其余 8 种（QUICK_PLUS/DOUBLE/HEAVY_PLUS/ICE/BEWITCH/MORTAR_PLUS/PULSE/MISSILE）。
**n<30 的组标"样本不足，不做结论"。**

局面来源（两套，都报；`--source`）
----------------------------------
* **`m48`**：`match_results/ladder_logs/M48_E3TOP1_VS_RUNNERUP/*.log`（我们 vs 亚军，16 局）
  逐回合回放 —— **现役策略真实会遇到的局面**。
* **`selfplay`**：`training_history/collect_v2_s1` 的 `az_selfplay_seed*.replay.json`（256 局自对弈）
  —— **与"闪电 +4.10 HP"锚点完全同一个population/同一套 replay 语义**
  （`counterfactual_probe.Replayer`），这样两个读数可以直接并列。
  ⚠️ M48 里"有 L1 塔 **且** 金币 ≥ 200"的决策点只有 **11 个**（终局硬币总是被立刻花掉）
  ⇒ 单靠 M48 **不可能**给出 n≥30 的分组结论，所以必须补 selfplay。

回放保真：终局 `base_hp` 必须等于记录值（M48 = `RESULT base_hp`；selfplay = `result.hp`），
否则**整局剔除并计数**（不编数字）。

用法
----
    # 0) 只数局面（不跑 rollout，秒~分钟级）
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/_diag_l2_upgrade_value.py --part census --source m48
    ... --part census --source selfplay
    # 1) 冒烟：只测 5 个候选点，确认"施动作后能推到终局、血差读得出"
    ... --part probe --source m48 --limit-c 5
    # 2) 全量
    ... --part probe --source selfplay --max-games 96
    # 3) 一步到位（census + probe + 报告）
    ... --part all --source m48 --raw _tmp/l2_m48.md

⚠️ 只读日志/回放（**单进程**，**不 import torch**），不跑对局、不改既有文件。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "test_match"))
sys.path.insert(0, str(REPO / "Ant-Game"))
os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
try:
    os.add_dll_directory(r"C:/mingw64/bin")
except (AttributeError, FileNotFoundError, OSError):
    pass

#: 与既有 L1 探针**逐位相同**的参照脚本（日志解析 / 座位判定 / op 构造全部复用它，不重写）
import _diag_ppo_argmax_vs_exec as REF  # noqa: E402

DEFAULT_TAG = "M48_E3TOP1_VS_RUNNERUP"
SELFPLAY_DIR = "training_history/collect_v2_s1"
L2_MIN_TYPE_VALUE = 10          # 用户的 "L2" = `Tower.level == 2` ⇔ `tower_type.value >= 10`
L2_COST = 200                   # `LEVEL3_TOWER_UPGRADE_COST`
MIN_N = 30                      # n<30 的组标"样本不足，不做结论"

#: 已知锚点（同口径，来自既有文档；本脚本**不重算**，只在报告里并列）
ANCHORS = dict(lightning_1a=4.100, l1_1a=0.335, l1_1a_cluster=0.295, l1_1b=0.047)


# ═══════════════════════════════════════════════════════════════════════════
# 1. 塔型 / 分组 / 合法性
# ═══════════════════════════════════════════════════════════════════════════
def _tt():
    from SDK.utils.constants import TowerType

    return TowerType


def l1_types() -> tuple:
    T = _tt()
    return (T.HEAVY, T.QUICK, T.MORTAR, T.PRODUCER)


def group_of_target(target_name: str) -> str:
    """给因果值分组用。**SNIPER 单独一组**（怀疑它是唯一有价值的）。"""
    if target_name == "SNIPER":
        return "sniper"
    if target_name.startswith("PRODUCER"):
        return "prod"
    return "combat"


GROUP_CN = {"combat": "战斗类", "prod": "生产类", "sniper": "SNIPER（单独）", "ALL": "全样本"}


def make_op(t: int, a0: int, a1: int):
    return REF.make_op(int(t), int(a0), int(a1))


def _upgrade_op(tower_id: int, target_type: int):
    from SDK.utils.constants import OperationType

    return make_op(int(OperationType.UPGRADE_TOWER), int(tower_id), int(target_type))


def _build_op(x: int, y: int):
    from SDK.utils.constants import OperationType

    return make_op(int(OperationType.BUILD_TOWER), int(x), int(y))


def apply_ops(st, player: int, ops) -> bool:
    """施加 op 并**验证真的生效**（C++ `apply_operation_list` 对非法 op 静默丢弃、不抛异常）。"""
    def sig(s):
        return (len(s.towers),
                tuple((int(t.tower_id), int(t.tower_type), int(t.hp)) for t in sorted(
                    s.towers, key=lambda t: int(t.tower_id))),
                tuple(int(c) for c in s.coins),
                int(s.super_weapon_usage[player]))

    before = sig(st)
    st.apply_operation_list(player, list(ops))
    return before != sig(st)


def free_highland_cells(st, player: int) -> list[tuple[int, int]]:
    """我方第一个"能建塔"的战略格（刻度尺 `Δ_建塔` 用；与 L1 探针**同一选法**）。"""
    from SDK.utils.constants import HIGHLAND_CELLS, STRATEGIC_BUILD_ORDER

    occ = {(int(t.x), int(t.y)) for t in st.towers}
    order: list[tuple[int, int]] = []
    seen = set()
    for cell in list(STRATEGIC_BUILD_ORDER[player]) + list(HIGHLAND_CELLS[player]):
        c = (int(cell[0]), int(cell[1]))
        if c in seen or c in occ:
            continue
        seen.add(c)
        order.append(c)
    for (x, y) in order:
        if st.can_apply_operation(player, _build_op(x, y)):
            return [(x, y)]
    return []


def l2_candidates(st, seat: int) -> list[dict]:
    """我方**所有**"L1 塔 → L2 直接子类型"的合法升级（金币 ≥ 200 由 `can_apply_operation` 保证）。"""
    from my_ai.az_intent.ppo_v3_pos import direct_child_types

    T = _tt()
    out: list[dict] = []
    for tw in sorted(st.towers_of(seat), key=lambda t: int(t.tower_id)):
        if int(tw.level) != 1:
            continue
        if tw.tower_type not in l1_types():
            continue                                   # 防御：level==1 必须就是这四种
        for child in direct_child_types(tw.tower_type):
            if int(child) < L2_MIN_TYPE_VALUE:
                continue                               # 只收 L2（value>=10）
            op = _upgrade_op(int(tw.tower_id), int(child))
            if not st.can_apply_operation(seat, op):
                continue
            cost = int(st.upgrade_tower_cost(T(int(child))))
            assert cost == L2_COST, f"L2 升级费应为 {L2_COST}，实得 {cost}"
            out.append(dict(tower_id=int(tw.tower_id), parent=tw.tower_type.name,
                            target=T(int(child)).name, target_value=int(child),
                            cost=cost, op=op))
    return out


def l1_candidate(st, seat: int):
    """刻度尺 `Δ_L1`：把我方**第一座 BASIC**（tower_id 最小）升到**最便宜**合法子类型（60 币）。"""
    from my_ai.az_intent.ppo_v3_pos import direct_child_types

    T = _tt()
    for tw in sorted(st.towers_of(seat), key=lambda t: int(t.tower_id)):
        if int(tw.level) != 0:
            continue
        best = None
        for child in direct_child_types(tw.tower_type):
            if int(child) >= L2_MIN_TYPE_VALUE:
                continue
            op = _upgrade_op(int(tw.tower_id), int(child))
            if not st.can_apply_operation(seat, op):
                continue
            cost = int(st.upgrade_tower_cost(T(int(child))))
            if best is None or cost < best["cost"]:
                best = dict(tower_id=int(tw.tower_id), target=T(int(child)).name,
                            cost=cost, op=op)
        if best is not None:
            return best
    return None


# ═══════════════════════════════════════════════════════════════════════════
# 2. 数据容器
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class Cand:
    """一个 L2 干预（= 一个配对样本）。"""
    token: str
    game_i: int
    seed: int
    seat: int
    dp_i: int
    rnd: int
    coins_before: int
    tower_id: int
    parent: str
    target: str
    group: str
    cost: int
    exec_l2: bool                       # 该回合我方**实际**操作里就有一次 L2（描述性，不进 Δ）
    role: str = "our"                   # our / opp / sp（自对弈）—— 该决策点属于谁
    g_up: int = 0                       # Γ(s, 升级 L2)        档 1a
    g_hold: int = 0                     # Γ(s, HOLD)           档 1a（同 dp 共享）
    g_build: int | None = None          # 刻度尺：建一座 BASIC   档 1a
    g_l1: int | None = None             # 刻度尺：BASIC→L1       档 1a
    end_round: int = 0
    gb_up: int | None = None            # 档 1b 同样三支
    gb_hold: int | None = None
    gb_build: int | None = None
    gb_l1: int | None = None

    @property
    def d1a(self) -> float:
        return float(self.g_up - self.g_hold)

    @property
    def d1b(self) -> float | None:
        if self.gb_up is None or self.gb_hold is None:
            return None
        return float(self.gb_up - self.gb_hold)

    @property
    def d_build(self) -> float | None:
        return None if self.g_build is None else float(self.g_build - self.g_hold)

    @property
    def d_l1(self) -> float | None:
        return None if self.g_l1 is None else float(self.g_l1 - self.g_hold)


@dataclass
class GameRow:
    token: str
    game_i: int
    seed: int
    seat: int                          # 我方座位（selfplay 里"我方"= 被测量的那一方）
    n_rounds_log: int
    base_hp_replay: tuple = ()
    base_hp_result: tuple = ()
    faithful: bool = False
    reason: str = ""
    n_dp_total: int = 0                # 扫描到的决策点总数（两个座位都算，selfplay）
    n_dp_l1: int = 0                   # 至少有一座 L1 塔的决策点
    n_dp_cand: int = 0                 # 至少有一个合法 L2 候选的决策点
    n_cand: int = 0
    n_dp_measured: int = 0
    n_cand_measured: int = 0
    #: 可达性事实（**这是本诊断的关键背景**：200 币的 L2 在行为数据里几乎不可达）
    coins_max: dict = field(default_factory=lambda: defaultdict(int))   # role -> 最大金币
    dp_coins200: dict = field(default_factory=lambda: defaultdict(int))  # role -> 金币≥200 的 dp
    dp_l1: dict = field(default_factory=lambda: defaultdict(int))        # role -> 有 L1 塔的 dp
    dp_l2: dict = field(default_factory=lambda: defaultdict(int))        # role -> 有合法 L2 候选的 dp
    l2_seen: Counter = field(default_factory=Counter)    # 实战里出现过的 level-2 塔型
    n_dp_l1_prod: int = 0              # 有 PRODUCER(生产类) L1 塔的 dp
    max_coins_l1_prod: int = 0         # 那种 dp 上看到过的最大金币
    ms: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# 3. 局面源：M48 日志 / selfplay replay（两套语义一致：逐回合、逐座位的决策点）
# ═══════════════════════════════════════════════════════════════════════════
class M48Game:
    """一份 ladder 日志：`dps()` 逐回合产出 (round, seat, 决策点状态, 该座位本回合原始 op)。

    `seats=(0,1)` ⇒ **两个座位都当决策点**（`Δ` 一律是**施动方视角**）。
    为什么需要对手座位：**我方座位只有 11 个"L1 塔 + 金币≥200"的决策点**
    （现役策略的硬币峰值只有 191，见 §1），而亚军（`rule_v4`）会攒钱 ⇒ 它的座位上有几百个。
    """

    def __init__(self, path: Path, seats: tuple[int, ...] = (0, 1)):
        self.path = path
        self.log = REF.parse_log(path)
        self.token = str(self.log["token"])
        self.seed = int(self.log["seed"])
        self.seat = int(REF.our_seat_of(self.log["res"]))
        self.seats = tuple(seats)
        self.result_hp = tuple(int(x) for x in self.log["base_hp"])
        self.final_hp: tuple | None = None

    def role_of(self, seat: int) -> str:
        return "our" if int(seat) == self.seat else "opp"

    def dps(self):
        from my_ai.az_intent.ppo_v3_collect import make_facade

        st = make_facade(self.seed, what="l2probe")
        for rnd in sorted(self.log["ops_by_round"]):
            if bool(st.terminal):
                break
            for side in (0, 1):
                ops = self.log["ops_by_round"][rnd].get(side, [])
                if side in self.seats:
                    yield int(rnd), side, st, ops
                st.apply_operation_list(side, [make_op(*o) for o in ops])
            st.advance_round()
        self.final_hp = tuple(int(b.hp) for b in st.bases)


class SelfPlayGame:
    """一份自对弈 replay：**语义与 `counterfactual_probe.Replayer` 逐位相同**
    （同一 `GameStateFacade.initial` + 记录 op 逐回合回放）。两个座位都是决策点。"""

    def __init__(self, path: Path):
        from my_ai.az_intent.ppo_v3_collect import make_facade

        self.path = path
        j = json.loads(path.read_text(encoding="utf-8"))
        self.seed = int(j["seed"])
        self.by_round = {int(s["round"]): s for s in j["steps"]}
        self.max_round = max(self.by_round) if self.by_round else 0
        res = j.get("result") or {}
        self.result_hp = tuple(int(x) for x in res.get("hp", ()))
        self.token = f"sp{self.seed % 100000:05d}"
        self.seat = 0
        self.final_hp: tuple | None = None
        self._make_facade = make_facade

    def role_of(self, seat: int) -> str:
        return "sp"                                    # 自对弈：两座位同一 population

    def dps(self):
        st = self._make_facade(self.seed, what="l2probe")
        for r in range(0, self.max_round + 1):
            rec = self.by_round.get(r)
            if rec is None or st.terminal:
                break
            # p0 决策点
            yield int(r), 0, st, rec.get("op0") or []
            if rec.get("op0"):
                st.apply_operation_list(0, [make_op(*o) for o in rec["op0"]])
            if st.terminal:
                break
            # p1 决策点
            yield int(r), 1, st, rec.get("op1") or []
            if rec.get("op1"):
                st.apply_operation_list(1, [make_op(*o) for o in rec["op1"]])
            if not st.terminal:
                st.advance_round()
        self.final_hp = tuple(int(b.hp) for b in st.bases)


def build_games(source: str, logs: list[Path] | None, tag: str, max_games: int,
                seats: str = "both") -> list:
    if source == "m48":
        if logs:
            paths = [Path(p) if Path(p).is_absolute() else (REPO / p) for p in logs]
        else:
            d = REPO / "match_results" / "ladder_logs" / tag
            if not d.is_dir():
                raise SystemExit(f"!! 日志目录不存在: {d}")
            paths = sorted(p for p in d.glob("*.log") if not p.name.startswith("_"))
        out = []
        for p in (paths[:max_games] if max_games else paths):
            g = M48Game(p)
            g.seats = (0, 1) if seats == "both" else (g.seat,)
            out.append(g)
        return out
    d = REPO / SELFPLAY_DIR
    paths = sorted(d.glob("az_selfplay_seed*.replay.json"))
    if not paths:
        raise SystemExit(f"!! 自对弈回放不存在: {d}/az_selfplay_seed*.replay.json")
    return [SelfPlayGame(p) for p in (paths[:max_games] if max_games else paths)]


# ═══════════════════════════════════════════════════════════════════════════
# 4. 回放 + 测量
# ═══════════════════════════════════════════════════════════════════════════
def replay(games: list, do_probe: bool, tier_1b: bool, dp_stride: int,
           limit_c: int, verbose: bool = True):
    """逐局回放；`do_probe=False` ⇒ 只数局面（census，不跑 rollout）。"""
    import counterfactual_probe as CF                  # 档 1a/1b 的 rollout 与脚本策略

    env_o = CF._engine() if (do_probe and tier_1b) else None
    p_1b = (lambda s_, pl_: CF.scripted_policy(s_, pl_, env_o)) if tier_1b else None

    def roll(s_, seat_: int, pol=None):
        """Γ(s',·) + 终局回合；**直接复用 `CF.rollout_to_end`**（1a: pol=None / 1b: 脚本策略）。"""
        g, er, _tm = CF.rollout_to_end(s_.clone(), int(seat_), pol)
        return int(g), int(er)

    rows: list[GameRow] = []
    cands: list[Cand] = []
    t0 = time.monotonic()
    n_c_done = 0
    for gi, gm in enumerate(games):
        t_g = time.monotonic()
        row = GameRow(token=gm.token, game_i=gi, seed=gm.seed, seat=gm.seat,
                      n_rounds_log=gm.max_round if isinstance(gm, SelfPlayGame)
                      else len(gm.log["ops_by_round"]),
                      base_hp_result=gm.result_hp)
        dp_i = 0
        for rnd, seat, st, ops in gm.dps():
            row.n_dp_total += 1
            c_now = int(st.coins[seat])
            role = gm.role_of(seat)
            n_l1 = any(int(t.level) == 1 for t in st.towers_of(seat))
            row.coins_max[role] = max(row.coins_max[role], c_now)
            row.dp_coins200[role] += int(c_now >= L2_COST)
            row.dp_l1[role] += int(n_l1)
            for t in st.towers_of(seat):
                if int(t.level) == 2:
                    row.l2_seen[t.tower_type.name] += 1
                if int(t.level) == 1 and t.tower_type.name == "PRODUCER":
                    row.n_dp_l1_prod += 1
                    row.max_coins_l1_prod = max(row.max_coins_l1_prod, c_now)
            if n_l1:
                row.n_dp_l1 += 1
            cs = l2_candidates(st, seat)
            if cs:
                row.n_dp_cand += 1
                row.dp_l2[role] += 1
                row.n_cand += len(cs)
                # 该回合该玩家**实际**操作里有没有一次 L2 升级（描述性，不进 Δ）
                actual_l2 = any(int(t) == 12 and int(a1) >= L2_MIN_TYPE_VALUE
                                for (t, _a0, a1) in ops)
                stopped = bool(limit_c > 0 and n_c_done >= limit_c)
                take = do_probe and not stopped and (dp_i % max(int(dp_stride), 1) == 0)
                if take:
                    row.n_dp_measured += 1
                    g_hold, end_round = roll(st, seat)
                    gb_hold = roll(st, seat, p_1b)[0] if tier_1b else None
                    # ── 刻度尺 ①：建一座 BASIC（与 L1 探针同一"空地"选法）
                    g_build = gb_build = None
                    cells = free_highland_cells(st, seat)
                    if cells:
                        sb = st.clone()
                        if apply_ops(sb, seat, [_build_op(*cells[0])]):
                            g_build = roll(sb, seat)[0]
                            gb_build = roll(sb, seat, p_1b)[0] if tier_1b else None
                    # ── 刻度尺 ②：BASIC→L1（60 币，= +0.34 锚点的同 dp 重算）
                    g_l1 = gb_l1 = None
                    l1c = l1_candidate(st, seat)
                    if l1c is not None:
                        sl = st.clone()
                        if apply_ops(sl, seat, [l1c["op"]]):
                            g_l1 = roll(sl, seat)[0]
                            gb_l1 = roll(sl, seat, p_1b)[0] if tier_1b else None
                    # ── 主支：每个候选（L1 塔 → 它的每个 L2 子类型）各一支
                    for c in cs:
                        su = st.clone()
                        if not apply_ops(su, seat, [c["op"]]):
                            continue        # 引擎静默丢弃 ⇒ 该点不成立，不编数字
                        cd = Cand(token=gm.token, game_i=gi, seed=gm.seed, seat=int(seat),
                                  dp_i=dp_i, rnd=int(rnd),
                                  coins_before=int(st.coins[seat]),
                                  tower_id=c["tower_id"], parent=c["parent"],
                                  target=c["target"], group=group_of_target(c["target"]),
                                  cost=int(c["cost"]), exec_l2=bool(actual_l2),
                                  role=gm.role_of(seat))
                        cd.g_hold, cd.end_round = g_hold, end_round
                        cd.g_up = roll(su, seat)[0]
                        cd.g_build, cd.g_l1 = g_build, g_l1
                        if tier_1b:
                            cd.gb_hold, cd.gb_build, cd.gb_l1 = gb_hold, gb_build, gb_l1
                            cd.gb_up = roll(su, seat, p_1b)[0]
                        cands.append(cd)
                        row.n_cand_measured += 1
                        n_c_done += 1
            dp_i += 1

        row.base_hp_replay = gm.final_hp or ()
        row.faithful = bool(gm.final_hp) and tuple(gm.final_hp) == tuple(gm.result_hp)
        if not row.faithful:
            row.reason = f"base_hp 回放={gm.final_hp} ≠ 记录={gm.result_hp}"
        row.ms = (time.monotonic() - t_g) * 1e3
        rows.append(row)
        if verbose:
            print(f"[{row.token:>7}] seed={gm.seed} dp={row.n_dp_total} l1dp={row.n_dp_l1} "
                  f"cand_dp={row.n_dp_cand} cand={row.n_cand} meas={row.n_cand_measured} "
                  f"faithful={row.faithful} {row.ms:.0f}ms", flush=True)

    dt = time.monotonic() - t0
    bad = {r.game_i for r in rows if not r.faithful}
    if bad:
        cands = [c for c in cands if c.game_i not in bad]   # 不保真的局整局剔除
    return rows, cands, dt


# ═══════════════════════════════════════════════════════════════════════════
# 5. 统计
# ═══════════════════════════════════════════════════════════════════════════
def _stat(vals) -> dict:
    v = np.asarray([float(x) for x in vals if x is not None], dtype=np.float64)
    n = int(v.size)
    if n == 0:
        return dict(n=0)
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    return dict(n=n, mean=float(v.mean()), std=sd, se=se,
                pos=float((v > 0).mean()), zero=float((v == 0).mean()),
                neg=float((v < 0).mean()), med=float(np.median(v)),
                mn=float(v.min()), mx=float(v.max()),
                t=(float(v.mean()) / se) if se > 0 else float("nan"))


def _cluster(cands: list[Cand], key: str) -> dict:
    """按**局**聚类稳健：逐局均值 → mean / se(=std/√G) / 正局比例。"""
    by: dict[int, list[float]] = defaultdict(list)
    for c in cands:
        v = c.d1a if key == "1a" else c.d1b
        if v is None:
            continue
        by[c.game_i].append(v)
    gm = np.asarray([float(np.mean(x)) for x in by.values()], dtype=np.float64)
    n = int(gm.size)
    if n == 0:
        return dict(n_games=0)
    sd = float(gm.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    return dict(n_games=n, mean=float(gm.mean()), se=se,
                pos=int((gm > 0).sum()), mn=float(gm.min()), mx=float(gm.max()))


def _fmt(s: dict, nd: int = 2) -> str:
    if s.get("n", 0) == 0:
        return "—"
    return f"{s['mean']:+.{nd}f} ± {s['se']:.{nd}f}"


def _insuff(s: dict) -> str:
    if s.get("n", 0) == 0:
        return "无候选"
    return "**样本不足，不做结论**" if s["n"] < MIN_N else ""


def _n_dp_role(cands: list[Cand], role: str) -> int:
    """该座位角色上"有 L2 候选的决策点"个数（去重）。"""
    return len({(c.token, c.dp_i) for c in cands if c.role == role})


def _paired(vals) -> dict:
    v = np.asarray([float(x) for x in vals if x is not None], dtype=np.float64)
    if v.size < 2:
        return dict(n=int(v.size))
    se = float(v.std(ddof=1)) / math.sqrt(v.size)
    return dict(n=int(v.size), mean=float(v.mean()), se=se,
                pos=float((v > 0).mean()),
                t=float(v.mean()) / se if se > 0 else float("nan"))


# ═══════════════════════════════════════════════════════════════════════════
# 6. 报告
# ═══════════════════════════════════════════════════════════════════════════
def report(rows: list[GameRow], cands: list[Cand], out: list[str], res: dict,
           do_probe: bool, tier_1b: bool, dt: float, source: str) -> None:
    def add(s: str = "") -> None:
        out.append(s)

    ok = [r for r in rows if r.faithful]
    bad = [r for r in rows if not r.faithful]

    add("## §0 回放保真（不过就整局剔除，绝不编数字）")
    add("")
    add(f"* 来源 **{source}**：{len(gm_desc(rows))} 局 / 用时 {dt:.0f}s ⇒ "
        f"**通过 {len(ok)}**，**剔除 {len(bad)}**")
    for r in bad:
        add(f"  * ⚠️ 剔除 `{r.token}`（seed={r.seed}）：{r.reason}")
    add("")
    n_show = 16
    add(f"（下表只列前 {n_show} 局与不合格局；全量数字在 §1 合计行）")
    add("")
    add("| 局 | seed | 座位 | 回合 | base_hp 回放 | base_hp 记录 | 保真 |")
    add("|---|---|---|---|---|---|---|")
    for r in (bad + ok[:n_show] if len(ok) > n_show else bad + ok):
        add(f"| `{r.token}` | {r.seed} | P{r.seat} | {r.n_rounds_log} | "
            f"{tuple(r.base_hp_replay)} | {tuple(r.base_hp_result)} | "
            f"{'✅' if r.faithful else '❌'} |")
    add("")

    add("## §1 局面来源与数量")
    add("")
    add("在我方**每个决策点**上枚举 `L1 塔(level==1) × value≥10 直接子类型`"
        "（`can_apply_operation` 为真 ⇔ 金币 ≥ 200；施加后实测生效才算）。")
    add("")
    add(f"* 决策点总数 **{sum(r.n_dp_total for r in rows)}**（含被剔除局）")
    add(f"* 有 L1 塔的决策点 **{sum(r.n_dp_l1 for r in rows)}**")
    add(f"* **有合法 L2 候选的决策点 {sum(r.n_dp_cand for r in rows)}**")
    add(f"* **L2 候选总数 {sum(r.n_cand for r in rows)}**；本次实测 **{len(cands)}** 个")
    add("")
    add("| 局 | 决策点 | 有 L1 塔的 dp | 有合法 L2 候选的 dp | L2 候选数 | 实测 |")
    add("|---|---|---|---|---|---|")
    for r in ok:
        if r.n_cand == 0 and len(ok) > 20:
            continue
        add(f"| `{r.token}` | {r.n_dp_total} | {r.n_dp_l1} | {r.n_dp_cand} | {r.n_cand} | "
            f"{r.n_cand_measured} |")
    add(f"| **合计** | **{sum(r.n_dp_total for r in ok)}** | **{sum(r.n_dp_l1 for r in ok)}** | "
        f"**{sum(r.n_dp_cand for r in ok)}** | **{sum(r.n_cand for r in ok)}** | "
        f"**{sum(r.n_cand_measured for r in ok)}** |")
    add("")
    add("### 1.1 可达性：**这个动作在我们的行为数据里几乎不存在**")
    add("")
    roles_present = [r for r in ("our", "opp", "sp") if any(r in rw.dp_l1 for rw in ok)]
    if "our" in roles_present:
        our_l1 = sum(r.dp_l1.get("our", 0) for r in ok)
        our_200 = sum(r.dp_coins200.get("our", 0) for r in ok)
        our_l2dp = sum(r.dp_l2.get("our", 0) for r in ok)
        our_th = sum(1 for c in cands if c.role == "our")
        peak_our = max((r.coins_max.get("our", 0) for r in ok), default=0)
        add(f"* **我方座位**：有 L1 塔的 dp **{our_l1}** 个，金币 ≥200 的 dp **{our_200}** 个，"
            f"**两者同时成立（= 买得起 L2）的 dp 只有 {our_l2dp} 个**（候选 {our_th} 个）。")
        add(f"  * ⇒ **现役策略基本不会进入「有 L1 塔且攒到 200 币」的状态**：钱一进来就被建塔/升级"
            f"花掉（硬币峰值 {peak_our}，而且到了高位通常已经没有 L1 塔）。")
        peak_opp = max((r.coins_max.get("opp", 0) for r in ok), default=0)
        n_opp_th = len(cands) - our_th
        add(f"* 因此**主读数取「两个座位都算」的真实局面**：候选 {len(cands)} 个里 {n_opp_th} 个来自"
            f"对手（亚军 `rule_v4`，硬币峰值 {peak_opp}）座位——它会攒钱。"
            f"因果效应 `Γ(s,动作)` 是 **`(局面, 动作)` 的性质、与产生局面的策略无关**，"
            f"但**局面分布**不同（这是本诊断唯一的分布外推，§2.2 分座位报）。")
    else:
        sp_l1 = sum(r.dp_l1.get("sp", 0) for r in ok)
        sp_200 = sum(r.dp_coins200.get("sp", 0) for r in ok)
        peak = max((r.coins_max.get("sp", 0) for r in ok), default=0)
        add(f"* **自对弈两个座位**（同一 population）：有 L1 塔的 dp **{sp_l1}** 个，"
            f"金币 ≥200 的 dp **{sp_200}** 个，**两者同时成立的 dp 只有 "
            f"{sum(r.dp_l2.get('sp', 0) for r in ok)} 个**（候选 {len(cands)} 个），硬币峰值 {peak}。")
        add("  * ⇒ 自对弈里钱几乎立刻被花掉 ⇒ **L2 在行为数据里近乎不可达**，严格构造的 n 太小。")
    prod_dp = sum(r.n_dp_l1_prod for r in ok)
    prod_maxc = max((r.max_coins_l1_prod for r in ok), default=0)
    add(f"* 有 `PRODUCER`（生产系 L1）塔的 dp **{prod_dp}** 个，其中金币峰值只有 **{prod_maxc}**"
        f" ⇒ **生产类的 L2 候选 n = {sum(1 for c in cands if c.group == 'prod')}**"
        f"（不是没测，是**真的一个都没有**）。")
    l2c: Counter = Counter()
    for r in ok:
        l2c.update(r.l2_seen)
    if l2c:
        add("* 实战里**已经存在**的 level-2 塔（dp 加权实例数）：" +
            "、".join(f"`{k}`={v}" for k, v in sorted(l2c.items(), key=lambda kv: -kv[1])) +
            " ⇒ **真实对局里唯一会被升到 L2 的塔型只有 SNIPER**（`QUICK→SNIPER`）；"
            "其余 11 种 L2 在本数据里**从未出现过**。")
    add("")
    res["reachability"] = dict(
        roles=roles_present,
        coins_max={r: max((x.coins_max.get(r, 0) for x in ok), default=0) for r in roles_present},
        dp_l1={r: sum(x.dp_l1.get(r, 0) for x in ok) for r in roles_present},
        dp_coins200={r: sum(x.dp_coins200.get(r, 0) for x in ok) for r in roles_present},
        dp_l2={r: sum(x.dp_l2.get(r, 0) for x in ok) for r in roles_present},
        prod_dp=prod_dp, prod_max_coins=prod_maxc, l2_seen=dict(l2c))
    by_t = Counter(c.target for c in cands)
    by_p = Counter(c.parent for c in cands)
    if cands:
        add("**按目标子类型**（实测 n）：" +
            "、".join(f"`{k}`={v}" for k, v in sorted(by_t.items(), key=lambda kv: -kv[1])))
        add("")
        add("**按父类型**：" + "、".join(f"`{k}`={v}" for k, v in
                                    sorted(by_p.items(), key=lambda kv: -kv[1])))
        add("")
        add(f"**我方当时实际做了什么**：这批 {len(cands)} 个点上，我方那一回合**真的**做了 L2 升级的"
            f"占 **{np.mean([c.exec_l2 for c in cands])*100:.1f}%**"
            f"（其余是 HOLD / 建塔 / 别的动作）。")
        add("")
    res["census"] = dict(source=source, n_games=len(rows), n_faithful=len(ok),
                         n_dp=sum(r.n_dp_total for r in rows),
                         n_dp_l1=sum(r.n_dp_l1 for r in rows),
                         n_dp_cand=sum(r.n_dp_cand for r in rows),
                         n_cand=sum(r.n_cand for r in rows), n_measured=len(cands),
                         by_target=dict(by_t), by_parent=dict(by_p))
    if not do_probe:
        add("> 本次只跑 `--part census`：**没有跑 rollout**。")
        return

    # ── §2 档 1a ─────────────────────────────────────────────────────────
    gh = _stat([float(c.g_hold) for c in cands])
    add("## §2 主读数：档 1a（施加动作后**双方 HOLD** 推到终局）")
    add("")
    add(f"`Γ(s,HOLD)` 均值 **{gh['mean']:+.2f} HP**，范围 [{gh['mn']:+.0f}, {gh['mx']:+.0f}]"
        f"，平均终局回合 **{np.mean([c.end_round for c in cands]):.0f}**。"
        "**同一 dp 的 HOLD 基线被该 dp 的所有候选共享**（配对）。")
    add("")
    add("### 2.1 分组（**n<30 标样本不足**）")
    add("")
    add("| 组 | n | 局数 | mean ± se (HP) | 按局聚类 mean ± se | 正值比例 | =0 | 中位 | t | 判读 |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    group_rows = []
    for g in ("ALL", "combat", "prod", "sniper"):
        sub = cands if g == "ALL" else [c for c in cands if c.group == g]
        s = _stat([c.d1a for c in sub])
        cl = _cluster(sub, "1a")
        if s.get("n", 0) == 0:
            add(f"| **{g}**（{GROUP_CN[g]}） | 0 | 0 | — | — | — | — | — | — | 无候选 |")
            continue
        add(f"| **{g}**（{GROUP_CN[g]}） | {s['n']} | {cl['n_games']} | **{_fmt(s)}** | "
            f"{cl['mean']:+.2f} ± {cl['se']:.2f} | {s['pos']*100:.1f}% | "
            f"{s['zero']*100:.1f}% | {s['med']:+.1f} | {s['t']:.2f} | {_insuff(s)} |")
        group_rows.append(dict(group=g, n=s["n"], n_games=cl["n_games"], stat=s, cluster=cl))
    add("")
    res["groups_1a"] = group_rows

    add("### 2.2 按座位（**`Δ` 一律是施动方视角**：正 = 对施动者更有利）")
    add("")
    our_n = sum(1 for c in cands if c.role == "our")
    if our_n or any(c.role == "opp" for c in cands):
        add(f"我方座位只有 **{sum(r.dp_l2.get('our', 0) for r in ok)} 个 dp / {our_n} 个候选**（见 §1.1），"
            f"所以主读数落在另一座位（亚军）的局面上。因果效应是 `(局面, 动作)` 的性质、"
            f"**与产生局面的策略无关**，但**局面分布**不同 ⇒ 两行分开报，别把它们的差当成噪声。")
    else:
        add("自对弈里两个座位是同一 population ⇒ 合并成一行报。")
    add("")
    add("| 座位 | n | 局数 | dp 数 | 档1a mean ± se (HP) | 正值比例 | 档1b mean ± se (HP) | 判读 |")
    add("|---|---|---|---|---|---|---|---|")
    role_rows = []
    for role, cn in (("our", "我方座位"), ("opp", "亚军座位"), ("sp", "自对弈（两座位）")):
        sub = [c for c in cands if c.role == role]
        if not sub:
            continue
        s = _stat([c.d1a for c in sub])
        cl = _cluster(sub, "1a")
        s1b = _stat([c.d1b for c in sub])
        add(f"| {cn} | {s['n']} | {cl['n_games']} | {len({(c.token, c.dp_i) for c in sub})} | "
            f"**{_fmt(s)}** | {s['pos']*100:.1f}% | {_fmt(s1b)} | {_insuff(s)} |")
        role_rows.append(dict(role=role, n=s["n"], n_games=cl["n_games"], stat=s, stat_1b=s1b))
    add("")
    res["roles_1a"] = role_rows

    add("### 2.3 按目标子类型（逐个报）")
    add("")
    add("| 目标 | 组 | n | 局数 | mean ± se (HP) | 按局聚类 | 正值比例 | 中位 | t | 判读 |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    sub_rows = []
    for tname in sorted({c.target for c in cands}):
        sub = [c for c in cands if c.target == tname]
        s = _stat([c.d1a for c in sub])
        cl = _cluster(sub, "1a")
        add(f"| `{tname}` | {group_of_target(tname)} | {s['n']} | {cl['n_games']} | "
            f"{_fmt(s)} | {cl['mean']:+.2f} ± {cl['se']:.2f} | {s['pos']*100:.1f}% | "
            f"{s['med']:+.1f} | {s['t']:.2f} | {_insuff(s)} |")
        sub_rows.append(dict(target=tname, group=group_of_target(tname), n=s["n"],
                             n_games=cl["n_games"], stat=s, cluster=cl))
    add("")
    res["subtypes_1a"] = sub_rows

    add("### 2.4 刻度尺与内部对照（**同 dp、同口径、配对**）")
    add("")
    add("| 动作 | 花费 | n | mean ± se (HP) | 正值比例 | t |")
    add("|---|---|---|---|---|---|")
    rulers = {}
    for name, vals, cost in (
            ("建一座 BASIC（刻度尺）", [c.d_build for c in cands], "30~60"),
            ("BASIC→L1（= +0.34 锚点重算）", [c.d_l1 for c in cands], "60"),
            ("**L1→L2（本任务）**", [c.d1a for c in cands], "**200**")):
        s = _stat(vals)
        rulers[name] = s
        if s.get("n", 0) == 0:
            add(f"| {name} | {cost} | 0 | — | — | — |")
            continue
        add(f"| {name} | {cost} | {s['n']} | **{_fmt(s)}** | {s['pos']*100:.1f}% | {s['t']:.2f} |")
    add("")
    pr = _paired([c.d1a - c.d_l1 for c in cands if c.d_l1 is not None])
    if pr.get("n", 0) >= 2:
        add(f"* **配对差（L2 − L1，同 dp）** = **{pr['mean']:+.3f} ± {pr['se']:.3f} HP**"
            f"（n={pr['n']}，t={pr['t']:.2f}，L2 更好的点 {pr['pos']*100:.1f}%）")
    pr2 = _paired([c.d1a - c.d_build for c in cands if c.d_build is not None])
    if pr2.get("n", 0) >= 2:
        add(f"* **配对差（L2 − 建塔，同 dp）** = **{pr2['mean']:+.3f} ± {pr2['se']:.3f} HP**"
            f"（n={pr2['n']}，t={pr2['t']:.2f}）")
    add("")
    res["rulers_1a"] = rulers

    # ── §3 档 1b ─────────────────────────────────────────────────────────
    if tier_1b:
        add("## §3 档 1b（**机会成本**：双方按 `scripted_policy` 继续出招）")
        add("")
        add("为什么必须补：档 1a 里双方都 HOLD ⇒ **200 币再也花不出去** ⇒ 花费的代价在终局里不存在，"
            "1a 只能当**上界**读（L1 探针的实证：1a 里连\"建一座塔\"都只有 +0.26 HP）。")
        add("")
        add("| 组 | n | 局数 | mean ± se (HP) | 按局聚类 | 正值比例 | =0 | t |")
        add("|---|---|---|---|---|---|---|---|")
        r1b = {}
        for g in ("ALL", "combat", "prod", "sniper"):
            sub = cands if g == "ALL" else [c for c in cands if c.group == g]
            s = _stat([c.d1b for c in sub])
            cl = _cluster(sub, "1b")
            if s.get("n", 0) == 0:
                add(f"| **{g}**（{GROUP_CN[g]}） | 0 | — | — | — | — | — | — |")
                continue
            add(f"| **{g}**（{GROUP_CN[g]}） | {s['n']} | {cl['n_games']} | **{_fmt(s)}** | "
                f"{cl['mean']:+.2f} ± {cl['se']:.2f} | {s['pos']*100:.1f}% | "
                f"{s['zero']*100:.1f}% | {s['t']:.2f} |")
            r1b[g] = dict(n=s["n"], stat=s, cluster=cl)
        add("")
        add("| 目标子类型（档 1b） | 组 | n | 局数 | mean ± se (HP) | 按局聚类 | 正值比例 | t | 判读 |")
        add("|---|---|---|---|---|---|---|---|---|")
        sub1b = []
        for tname in sorted({c.target for c in cands}):
            sub = [c for c in cands if c.target == tname]
            s = _stat([c.d1b for c in sub])
            cl = _cluster(sub, "1b")
            add(f"| `{tname}` | {group_of_target(tname)} | {s['n']} | {cl['n_games']} | "
                f"{_fmt(s)} | {cl['mean']:+.2f} ± {cl['se']:.2f} | {s['pos']*100:.1f}% | "
                f"{s['t']:.2f} | {_insuff(s)} |")
            sub1b.append(dict(target=tname, n=s["n"], stat=s, cluster=cl))
        add("")
        res["subtypes_1b"] = sub1b
        add("| 刻度尺（档 1b） | n | mean ± se (HP) | 正值比例 |")
        add("|---|---|---|---|")
        for name, vals in (
                ("建一座 BASIC", [None if (c.gb_build is None or c.gb_hold is None)
                                else c.gb_build - c.gb_hold for c in cands]),
                ("BASIC→L1", [None if (c.gb_l1 is None or c.gb_hold is None)
                              else c.gb_l1 - c.gb_hold for c in cands]),
                ("**L1→L2**", [c.d1b for c in cands])):
            s = _stat(vals)
            r1b[name] = s
            if s.get("n", 0) == 0:
                add(f"| {name} | 0 | — | — |")
                continue
            add(f"| {name} | {s['n']} | **{_fmt(s)}** | {s['pos']*100:.1f}% |")
        add("")
        res["groups_1b"] = r1b

    # ── §4 判定 ──────────────────────────────────────────────────────────
    add("## §4 判据")
    add("")
    add("用户判据：`L2 > 2 HP` ⇒ 值得用辅助奖励把金币导向升级；`L2 ≈ 0` ⇒ 逼它升级是在优化错目标。")
    add("")
    s_all = _stat([c.d1a for c in cands])
    cl_all = _cluster(cands, "1a")
    d1b_all = _stat([c.d1b for c in cands])
    for tag, s, cl in (("档 1a（上界，双方 HOLD）", s_all, cl_all),
                       ("档 1b（机会成本）", d1b_all, None)):
        if s.get("n", 0) == 0:
            continue
        v, se = s["mean"], s["se"]
        vd = ("**> 2 HP ⇒ 值得引导**" if v > 2 else
              "**≈0（<0.5 HP）⇒ 不值得引导**" if abs(v) < 0.5 else
              "0.5~2 HP ⇒ 不值得专门引导")
        add(f"* {tag}：**{v:+.3f} ± {se:.3f} HP**（n={s['n']}，t={s['t']:.2f}）⇒ {vd}")
        if cl is not None and cl.get("n_games", 0) > 1:
            add(f"  * 按局聚类：**{cl['mean']:+.3f} ± {cl['se']:.3f} HP**"
                f"（{cl['n_games']} 局，{cl['pos']}/{cl['n_games']} 局为正）")
    add("")
    res["verdict"] = dict(mean_1a=s_all.get("mean"), se_1a=s_all.get("se"),
                          cluster_1a=cl_all, mean_1b=d1b_all.get("mean"),
                          se_1b=d1b_all.get("se"))


def gm_desc(rows):
    return rows


# ═══════════════════════════════════════════════════════════════════════════
# 7. main
# ═══════════════════════════════════════════════════════════════════════════
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="L2 升级（200 币）的反事实因果值（离线，无网络）")
    ap.add_argument("--part", choices=("census", "probe", "all"), default="all")
    ap.add_argument("--source", choices=("m48", "selfplay"), default="m48")
    ap.add_argument("--seats", choices=("both", "ours"), default="both",
                    help="m48：两个座位都当决策点（默认）/ 只我方座位")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--logs", nargs="*", default=None)
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--dp-stride", type=int, default=1,
                    help="只测每 k 个有候选的 dp（1=全测）")
    ap.add_argument("--limit-c", type=int, default=0,
                    help="最多测多少个候选（冒烟用；0=不限）")
    ap.add_argument("--no-tier-1b", action="store_true", help="不跑机会成本档")
    ap.add_argument("--raw", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    games = build_games(a.source, a.logs, a.tag, a.max_games, seats=a.seats)
    print(f"来源={a.source} 局数={len(games)} seats={a.seats} part={a.part} "
          f"tier_1b={not a.no_tier_1b} dp_stride={a.dp_stride} limit_c={a.limit_c}", flush=True)

    out: list[str] = []
    res: dict = dict(source=a.source, part=a.part, n_games=len(games), seats=a.seats,
                     anchors=ANCHORS, tag=a.tag)
    do_probe = a.part in ("probe", "all")
    rows, cands, dt = replay(games, do_probe=do_probe, tier_1b=not a.no_tier_1b,
                             dp_stride=a.dp_stride, limit_c=a.limit_c)
    report(rows, cands, out, res, do_probe=do_probe, tier_1b=not a.no_tier_1b,
           dt=dt, source=a.source)
    txt = "\n".join(out)
    print("\n" + "=" * 78)
    print(txt)
    for key, path in (("raw", a.raw), ("json", a.json)):
        if not path:
            continue
        p = Path(path) if Path(path).is_absolute() else (REPO / path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if key == "raw":
            p.write_text(txt + "\n", encoding="utf-8")
        else:
            p.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                         encoding="utf-8")
        print(f">> {key} -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
