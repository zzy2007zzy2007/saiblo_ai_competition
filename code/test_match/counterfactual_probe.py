# -*- coding: utf-8 -*-
"""反事实差分成本探针（全动作类）—— 在 256 局 selfplay 数据上量「动作的因果贡献」与「信噪比」。

计划：`docs/plan_counterfactual_probe_20261112.md`；结论：`docs/counterfactual_probe_20261112.md`。

口径（与计划文档 §3 逐条对应）
----------------------------
对决策点 s（某玩家视角），动作 a（单 op，类号见 class_of）：

  Γ(s, x) = 从 s 施加 x 之后 rollout 到终局的**己方视角终局血差** hp_self − hp_opp
  Δ(x)    = Γ(s, x) − Γ(s, HOLD)          （正 = 做 x 比空过好）

三档 rollout：
  * `1a` 静默：施加 x 之后**双方 HOLD** 到 terminal 或 512 回合。`advance_round()` 对同一状态
    确定性 ⇒ Δ 无噪声（本文实测两次逐位一致）。⚠️ 双方都不花钱 ⇒ 金币无机会成本。
  * `1b` 机会成本：施加 x 之后**双方按同一个固定脚本策略**走到终局（先建塔、钱不够攒、
    否则升级最便宜的可升级塔）。两分支策略相同 ⇒ 唯一差别是 s 处的那个动作，但金币真的能和塔竞争。
  * `2`  带噪声：只对闪电，我方 HOLD、**对手按部署口径随机出招**（`rollout_mode=random`：
    p(r)=C·exp(−r/k)，C=1.0 k=3.0，建塔:降级=0.7:0.3，对手侧=1−root_player），每分支 K 次，
    同 k 的两分支共用 rng 种子（配对）。

动作类编码 = `my_ai.decoder` / `fireable_features` 的 **24 类空间**（不是 OperationType）：
  0=建塔  1..15=升级到 FIREABLE_CHANNEL_TO_TOWER[ch]  16=降级  17=闪电  18=EMP
  19=偏转  20=急避  21=基地升速  22=基地升蚁  23=HOLD

落点规则（确定性，可逐位复跑；详见计划 §4）：
  0 建塔 → STRATEGIC_BUILD_ORDER[p] 里第一个未占用且 can_apply 通过的格
  1..15 升级 → 合法升级类里最便宜的一个（并列取 ch 最小），tower_id 最小的可升级塔
  16 降级 → tower_id 最小的可降级己方塔
  17..20 超武 → 半径 3 内敌蚁数最多的合法格（并列取离我基地最近）
  21/22 基地升级 → 唯一

用法：
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/counterfactual_probe.py \
      --mode census  [--limit 4] [--jobs 10]
  ... --mode probe --n-per-class 250 --tiers 1a,1b,2 --k2 16 --out <run_dir>/rows.json
  ... --mode analyze --in <run_dir>/rows.json [--out <run_dir>/report.txt]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\2026智能体大赛_新2_distill")
for _p in [ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
           ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DATA = ROOT / "training_history" / "collect_v2_s1"
MAX_ROUNDS = 512
# 256 局 census 实测的"闪电合法决策点密度"（`--mode census`，见
# docs/counterfactual_probe_20261112.md §2）：3811 / 256 局 = 14.9
LIGHTNING_DP_PER_GAME = 14.9

# ── 类号 ────────────────────────────────────────────────────────────────
BUILD, DOWNGRADE, LIGHT, HOLD = 0, 16, 17, 23
UPG_CLASSES = list(range(1, 16))
ALL_CLASSES = [0] + UPG_CLASSES + [16, 17, 18, 19, 20, 21, 22]
GROUP = {0: "build", 16: "downgrade", 17: "lightning", 18: "emp",
         19: "deflector", 20: "evasion", 21: "base_gen", 22: "base_ant"}
for _c in UPG_CLASSES:
    GROUP[_c] = "upgrade"
GROUP_NAME = {"build": "建塔(op11)", "upgrade": "升级(op12)", "downgrade": "降级(op13)",
              "lightning": "闪电(op21)", "emp": "EMP(op22)", "deflector": "偏转(op23)",
              "evasion": "急避(op24)", "base_gen": "基地升速(op31)", "base_ant": "基地升蚁(op32)"}


# ── 引擎/常量（延迟 import，子进程里才加载）──────────────────────────────
def _engine():
    from SDK.utils.constants import (HIGHLAND_CELLS, MAP_PROPERTY, MAP_SIZE,  # noqa: F401
                                     STRATEGIC_BUILD_ORDER, SUPER_WEAPON_STATS,
                                     TOWER_UPGRADE_TREE, OperationType, SuperWeaponType,
                                     Terrain, TowerType)
    from my_ai.az_intent.game_state_facade import GameStateFacade
    from my_ai.az_intent.sparse_ucb import class_legal_mask
    cells_valid = [(x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE)
                   if int(MAP_PROPERTY[x][y]) != int(Terrain.VOID)]
    return dict(HIGHLAND_CELLS=HIGHLAND_CELLS, STRATEGIC_BUILD_ORDER=STRATEGIC_BUILD_ORDER,
                SUPER_WEAPON_STATS=SUPER_WEAPON_STATS, TOWER_UPGRADE_TREE=TOWER_UPGRADE_TREE,
                OperationType=OperationType, SuperWeaponType=SuperWeaponType,
                TowerType=TowerType, GameStateFacade=GameStateFacade,
                class_legal_mask=class_legal_mask, CELLS_VALID=cells_valid)


def _op(o, t, a0, a1):
    from SDK.backend.model import Operation
    return Operation(o["OperationType"](int(t)), int(a0), int(a1))


def _rec_ops(rec, pl):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return [Operation(OperationType(int(t)), int(a0), int(a1)) for (t, a0, a1) in rec[f"op{pl}"]]


# ── 重放 ────────────────────────────────────────────────────────────────
class Replayer:
    """一局的重放器：`states()` 逐回合产出 (round, 玩家0决策点状态, 玩家1决策点状态)。"""

    def __init__(self, seed: int, o: dict):
        self.seed = int(seed)
        self.o = o
        j = json.loads((DATA / f"az_selfplay_seed{seed}.replay.json").read_text(encoding="utf-8"))
        self.by_round = {int(s["round"]): s for s in j["steps"]}
        self.result = j.get("result") or {}
        self.max_round = max(self.by_round) if self.by_round else 0

    def initial(self):
        return self.o["GameStateFacade"].initial(seed=self.seed, cold_handle_rule_illegal=True)

    def states(self):
        """产出 (round, st_p0, st_p1)；两个 st 都是**决策点**（p0 未出招 / p0 已出招）。"""
        st = self.initial()
        for r in range(0, self.max_round + 1):
            rec = self.by_round.get(r)
            if rec is None or st.terminal:
                return
            yield r, st.clone(), "p0"
            if rec["op0"]:
                st.apply_operation_list(0, _rec_ops(rec, 0))
            if st.terminal:
                return
            yield r, st.clone(), "p1"
            if rec["op1"]:
                st.apply_operation_list(1, _rec_ops(rec, 1))
            if not st.terminal:
                st.advance_round()


# ── 结果与 rollout ──────────────────────────────────────────────────────
def hp_diff(st, player: int) -> int:
    return int(st.bases[player].hp - st.bases[1 - player].hp)


def env_of(st, player: int, o: dict) -> dict:
    me, opp = player, 1 - player
    return dict(round=int(st.round_index), hp_diff=hp_diff(st, player),
                hp_self=int(st.bases[me].hp), hp_opp=int(st.bases[opp].hp),
                coins=int(st.coins[me]), coins_opp=int(st.coins[opp]),
                cd_light=int(st.weapon_cooldowns[me, 1]),
                n_tow_self=len(st.towers_of(me)), n_tow_opp=len(st.towers_of(opp)),
                n_ant_self=len(st.ants_of(me)), n_ant_opp=len(st.ants_of(opp)))


def _policy_branch(st, player: int, o: dict):
    """档 1b 的策略 rollout = `rollout_to_end(..., policy=固定脚本策略)`（闭包带常量表）。"""
    return rollout_to_end(st, player, lambda s, pl: scripted_policy(s, pl, o))


def rollout_to_end(st, player: int, policy=None, max_rounds: int = MAX_ROUNDS):
    """从决策点 st 起 rollout 到终局；policy=None ⇒ 双方 HOLD。

    语义：`st` 是「本回合还没结算」的决策点（p0/p1 都一样）⇒ 施加本回合操作后
    `advance_round()` 一次 = 结算本回合；之后每回合 policy→advance。
    """
    s = st.clone()
    if policy is not None:
        policy(s, 1 - player)          # 对手本回合按策略（我方本回合 = 被干预的那一步）
    if not s.terminal:
        s.advance_round()
    guard = 0
    while not s.terminal and s.round_index < max_rounds and guard < max_rounds + 8:
        if policy is not None:
            policy(s, 0)
            policy(s, 1)
        s.advance_round()
        guard += 1
    return hp_diff(s, player), int(s.round_index), bool(s.terminal)


def scripted_policy(s, player: int, o: dict):
    """档 1b 的固定脚本策略（确定性，双方同一套）：**买得起就先建塔**（战略槽顺序），
    建不了（钱不够/格子非法）就**升级最便宜的可升级塔**，都不行就空过。

    ⚠️ 必须用 `can_apply_operation` 判合法性：C++ 引擎的 `apply_operation_list` 对非法 op
    是**静默丢弃**（不抛异常，2026-11-12 实测），所以 try/except 兜不住。
    """
    OT = o["OperationType"]
    try:
        tws = s.towers_of(player)
        coins = int(s.coins[player])
        occ = {(t.x, t.y) for t in s.towers}
        if coins >= int(s.build_tower_cost(len(tws))):
            for cell in o["STRATEGIC_BUILD_ORDER"][player]:
                if tuple(cell) in occ:
                    continue
                op = _op(o, OT.BUILD_TOWER, cell[0], cell[1])
                if s.can_apply_operation(player, op):
                    s.apply_operation_list(player, [op])
                    return
    except Exception:  # noqa: BLE001
        pass
    try:
        tws = s.towers_of(player)
        coins = int(s.coins[player])
        best = None
        for t in sorted(tws, key=lambda t: t.tower_id):
            for target in o["TOWER_UPGRADE_TREE"].get(t.tower_type, ()):
                c = int(s.upgrade_tower_cost(target))
                if coins >= c and (best is None or c < best[0]):
                    best = (c, t.tower_id, int(target.value))
        if best is not None:
            op = _op(o, OT.UPGRADE_TOWER, best[1], best[2])
            if s.can_apply_operation(player, op):
                s.apply_operation_list(player, [op])
    except Exception:  # noqa: BLE001
        pass


def _prob_for_round(r_idx: int, c: float = 1.0, k: float = 3.0) -> float:
    """部署口径 `rollout_prob_mode=decay`：p(r) = C·exp(−r/k)（`flat_rollout_greedy._prob_for_round`）。"""
    return float(c * math.exp(-max(0, r_idx) / k))


def random_opp_round(s, player: int, rng, r_idx: int, o: dict):
    """部署口径 `rollout_mode=random`（只对手侧）：建塔:降级 = 0.7:0.3，概率随回合衰减。"""
    if rng.random() >= _prob_for_round(r_idx):
        return
    try:
        if rng.random() < 0.7:
            cost = int(s.build_tower_cost(s.tower_count(player)))
            if int(s.coins[player]) >= cost:
                occ = {(t.x, t.y) for t in s.towers_of(player)}
                cand = [(int(x), int(y)) for (x, y) in o["HIGHLAND_CELLS"][player]
                        if (int(x), int(y)) not in occ]
                if cand:
                    x, y = cand[int(rng.integers(len(cand)))]
                    op = _op(o, o["OperationType"].BUILD_TOWER, x, y)
                    if s.can_apply_operation(player, op):
                        s.apply_operation_list(player, [op])
                        return
        tws = s.towers_of(player)
        if tws:
            tw = tws[int(rng.integers(len(tws)))]
            op = _op(o, o["OperationType"].DOWNGRADE_TOWER, tw.tower_id, -1)
            if s.can_apply_operation(player, op):
                s.apply_operation_list(player, [op])
    except Exception:  # noqa: BLE001
        pass


def rollout_random_opp(st, player: int, rng, o: dict, max_rounds: int = MAX_ROUNDS):
    """档 2：我方 HOLD、对手按 random 口径出招。"""
    s = st.clone()
    opp = 1 - player
    idx = 0
    random_opp_round(s, opp, rng, idx, o)
    if not s.terminal:
        s.advance_round()
    idx += 1
    guard = 0
    while not s.terminal and s.round_index < max_rounds and guard < max_rounds + 8:
        random_opp_round(s, opp, rng, idx, o)
        s.advance_round()
        idx += 1
        guard += 1
    return hp_diff(s, player), int(s.round_index), bool(s.terminal)


# ── 动作构造 ────────────────────────────────────────────────────────────
def _ant_hot_cell(st, player: int, o: dict, rng=None):
    """敌方蚂蚁最密集的合法落点（半径 3 内敌蚁数最多；并列取离我基地最近）。"""
    from SDK.utils.constants import PLAYER_BASES
    from SDK.utils.geometry import hex_distance

    enemies = [a for a in st.ants_of(1 - player) if a.is_alive()]
    bx, by = PLAYER_BASES[player]
    cells = [(int(x), int(y)) for p in (0, 1) for (x, y) in o["HIGHLAND_CELLS"][p]]
    scored = []
    for (x, y) in cells:
        n = sum(1 for a in enemies if hex_distance(x, y, a.x, a.y) <= 3)
        scored.append((-n, hex_distance(x, y, bx, by), x, y))
    scored.sort()
    order = [(x, y) for (_, _, x, y) in scored] if rng is None else \
        [cells[int(i)] for i in rng.permutation(len(cells))]
    for (x, y) in order:
        op = _op(o, o["OperationType"].USE_LIGHTNING_STORM, x, y)
        if st.can_apply_operation(player, op):
            n_hit = sum(1 for a in enemies if hex_distance(x, y, a.x, a.y) <= 3)
            return (int(o["OperationType"].USE_LIGHTNING_STORM), x, y), n_hit
    return None, 0


def pick_action(st, player: int, cls: int, o: dict, rng=None):
    """按计划 §4 的确定性规则构造该类的一个合法动作；返回 (op_tuple, info) 或 (None, info)。"""
    OT = o["OperationType"]
    if cls == BUILD:
        tws = st.towers_of(player)
        occ = {(t.x, t.y) for t in st.towers}
        seen = set()
        order = []
        for cell in list(o["STRATEGIC_BUILD_ORDER"][player]) + \
                list(o["HIGHLAND_CELLS"][player]):
            c = (int(cell[0]), int(cell[1]))
            if c in seen:
                continue
            seen.add(c)
            order.append(c)
        for cell in order:
            if cell in occ:
                continue
            op = _op(o, OT.BUILD_TOWER, cell[0], cell[1])
            if st.can_apply_operation(player, op):
                return (int(OT.BUILD_TOWER), cell[0], cell[1]), \
                    dict(cost=int(st.build_tower_cost(len(tws))))
        return None, {}
    if cls in UPG_CLASSES:
        from my_ai.fireable_features import FIREABLE_CHANNEL_TO_TOWER
        target = FIREABLE_CHANNEL_TO_TOWER[cls]
        best = None
        for t in sorted(st.towers_of(player), key=lambda t: t.tower_id):
            if target not in o["TOWER_UPGRADE_TREE"].get(t.tower_type, ()):
                continue
            op = _op(o, OT.UPGRADE_TOWER, t.tower_id, int(target.value))
            if st.can_apply_operation(player, op):
                c = int(st.upgrade_tower_cost(target))
                if best is None or c < best[0]:
                    best = (c, op, t.tower_id, int(target.value))
        if best is None:
            return None, {}
        return (int(OT.UPGRADE_TOWER), best[2], best[3]), dict(cost=best[0], ch=cls)
    if cls == DOWNGRADE:
        for t in sorted(st.towers_of(player), key=lambda t: t.tower_id):
            op = _op(o, OT.DOWNGRADE_TOWER, t.tower_id, -1)
            if st.can_apply_operation(player, op):
                return (int(OT.DOWNGRADE_TOWER), int(t.tower_id), -1), dict(tower_level=t.level)
        return None, {}
    if cls in (17, 18, 19, 20):
        OTy = {17: OT.USE_LIGHTNING_STORM, 18: OT.USE_EMP_BLASTER,
               19: OT.USE_DEFLECTOR, 20: OT.USE_EMERGENCY_EVASION}[cls]
        from SDK.utils.constants import PLAYER_BASES
        from SDK.utils.geometry import hex_distance
        enemies = [a for a in st.ants_of(1 - player) if a.is_alive()]
        bx, by = PLAYER_BASES[player]
        cells = o["CELLS_VALID"]
        if rng is None:
            scored = sorted(((sum(1 for a in enemies if hex_distance(x, y, a.x, a.y) <= 3),
                              hex_distance(x, y, bx, by), x, y) for (x, y) in cells),
                            key=lambda t: (-t[0], t[1]))
            order = [(x, y) for (_, _, x, y) in scored]
        else:
            order = [cells[int(i)] for i in rng.permutation(len(cells))]
        for (x, y) in order:
            op = _op(o, OTy, x, y)
            if st.can_apply_operation(player, op):
                n_hit = sum(1 for a in enemies if hex_distance(x, y, a.x, a.y) <= 3)
                return (int(OTy), x, y), dict(n_hit=n_hit)
        return None, {}
    if cls in (21, 22):
        OTy = OT.UPGRADE_GENERATION_SPEED if cls == 21 else OT.UPGRADE_GENERATED_ANT
        op = _op(o, OTy, -1, -1)
        if st.can_apply_operation(player, op):
            return (int(OTy), -1, -1), {}
        return None, {}
    raise ValueError(f"bad class {cls}")


def lightning_random_cell(st, player: int, o: dict, rng):
    """落点敏感性用：闪电的**随机合法格**（与"敌蚁最多格"对照）。"""
    OT = o["OperationType"]
    cells = o["CELLS_VALID"]
    for i in rng.permutation(len(cells)):
        x, y = cells[int(i)]
        op = _op(o, OT.USE_LIGHTNING_STORM, x, y)
        if st.can_apply_operation(player, op):
            from SDK.utils.constants import PLAYER_BASES
            from SDK.utils.geometry import hex_distance
            bx, by = PLAYER_BASES[player]
            n_hit = sum(1 for a in st.ants_of(1 - player)
                        if a.is_alive() and hex_distance(x, y, a.x, a.y) <= 3)
            return (int(OT.USE_LIGHTNING_STORM), x, y), n_hit
    return None, 0


def _apply_and_check(st, player: int, act, o: dict):
    """施加 act 并**验证真的生效**（C++ `apply_operation_list` 对非法 op 静默丢弃，不抛异常）。"""
    def sig(s):
        return (len(s.towers),
                tuple((int(t.tower_id), int(t.tower_type), int(t.level)) for t in s.towers),
                int(s.super_weapon_usage[player]),
                int(s.bases[player].generation_level), int(s.bases[player].ant_level),
                int(s.coins[player]))
    s = st.clone()
    before = sig(s)
    s.apply_operation_list(player, [_op(o, act[0], act[1], act[2])])
    return s, (before != sig(s))


# ── 单决策点探针 ────────────────────────────────────────────────────────
def probe_dp(st, player: int, cls: int, o: dict, tiers, k2: int, pos_variant: bool,
             rng_seed: int) -> dict:
    rng = np.random.default_rng(rng_seed)
    t0 = time.time()
    act, info = pick_action(st, player, cls, o, rng=None)
    if act is None:                       # 理论上不会（点是从"合法"里抽的）
        return {"ok": False, "cls": cls, "reason": "illegal_at_probe"}
    row = dict(ok=True, cls=int(cls), group=GROUP[cls], op=[int(x) for x in act],
               player=int(player), **env_of(st, player, o))
    row.update({f"act_{k}": v for k, v in info.items()})
    _, row["applied"] = _apply_and_check(st, player, act, o)

    def _branch(apply_act: bool, kind: str):
        s = st.clone()
        if apply_act:
            s.apply_operation_list(player, [_op(o, act[0], act[1], act[2])])
        if kind == "1a":
            return rollout_to_end(s, player, None)
        return _policy_branch(s, player, o)

    if "1a" in tiers:
        ga = _branch(True, "1a")
        gh = _branch(False, "1a")
        row["g1a_a"], row["g1a_h"] = ga[0], gh[0]
        row["d1a"] = int(ga[0] - gh[0])
        row["end1a_a"], row["end1a_h"] = ga[1], gh[1]
        row["term1a_a"], row["term1a_h"] = ga[2], gh[2]
    if "1b" in tiers:
        ga = _branch(True, "1b")
        gh = _branch(False, "1b")
        row["g1b_a"], row["g1b_h"] = ga[0], gh[0]
        row["d1b"] = int(ga[0] - gh[0])
        row["end1b_a"], row["end1b_h"] = ga[1], gh[1]
    if "2" in tiers and cls == LIGHT:
        base = (int(rng_seed) * 7919 + 13) % (2 ** 31 - 1)
        outs_a, outs_h = [], []
        for k in range(k2):
            # 配对：同一 k 的两分支用同一 rng 种子（公共随机数）
            ra = np.random.default_rng(base + k)
            rh = np.random.default_rng(base + k)
            sa = st.clone()
            sa.apply_operation_list(player, [_op(o, act[0], act[1], act[2])])
            outs_a.append(rollout_random_opp(sa, player, ra, o)[0])
            outs_h.append(rollout_random_opp(st, player, rh, o)[0])
        row["t2_a"] = [int(x) for x in outs_a]
        row["t2_h"] = [int(x) for x in outs_h]
    if pos_variant and cls == LIGHT:
        act2, n_hit2 = lightning_random_cell(st, player, o, rng)
        if act2 is not None:
            s = st.clone()
            s.apply_operation_list(player, [_op(o, act2[0], act2[1], act2[2])])
            ga = rollout_to_end(s, player, None)
            row["d1a_pos"] = int(ga[0] - row.get("g1a_h", hp_diff(st, player)))
            row["pos_n_hit"] = int(n_hit2)
            row["pos_op"] = [int(x) for x in act2]
    row["ms"] = round((time.time() - t0) * 1000.0, 2)
    row["n_roll"] = (2 * (("1a" in tiers) + ("1b" in tiers))
                     + (2 * k2 if ("2" in tiers and cls == LIGHT) else 0)
                     + (1 if ("d1a_pos" in row) else 0))
    return row


# ── 多进程 worker ───────────────────────────────────────────────────────
_O = None


def _init():
    global _O
    _O = _engine()


def _census_one(seed: int) -> dict:
    o = _O
    rp = Replayer(seed, o)
    cnt = Counter()
    dps = defaultdict(list)
    t0 = time.time()
    for r, st, who in rp.states():
        pl = 0 if who == "p0" else 1
        m = o["class_legal_mask"](st, pl, "fireable")
        for cls in ALL_CLASSES:
            if m[cls]:
                cnt[cls] += 1
                dps[cls].append((int(r), int(pl)))
    return dict(seed=int(seed), counts=dict(cnt), dps={int(k): v for k, v in dps.items()},
                n_rounds=int(rp.max_round), ms=round((time.time() - t0) * 1000.0, 1))


def _probe_one(args) -> list:
    seed, plan, tiers, k2, pos_variant = args
    o = _O
    rp = Replayer(seed, o)
    need = defaultdict(list)
    for cls, lst in plan.items():
        for (r, pl) in lst:
            need[(int(r), int(pl))].append(int(cls))
    rows = []
    for r, st, who in rp.states():
        pl = 0 if who == "p0" else 1
        cls_list = need.get((int(r), pl))
        if cls_list and not st.terminal:
            for cls in cls_list:
                rr = probe_dp(st, pl, cls, o, tiers, k2, pos_variant,
                              rng_seed=(seed % 100000) * 1000003 + r * 131 + pl * 7 + cls)
                rr.update(seed=int(seed), round=int(r))
                rows.append(rr)
    return rows


def _all_seeds(limit: int = 0) -> list:
    out = sorted(int(p.name[len("az_selfplay_seed"):-len(".replay.json")])
                 for p in DATA.glob("az_selfplay_seed*.replay.json"))
    return out[:limit] if limit else out


def _pool(jobs: int):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    return ctx.Pool(jobs, initializer=_init)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["census", "probe", "analyze"], default="census")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 局（冒烟用）")
    ap.add_argument("--n-per-class", type=int, default=250)
    ap.add_argument("--tiers", default="1a,1b,2")
    ap.add_argument("--k2", type=int, default=16)
    ap.add_argument("--no-pos-variant", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="抽样 rng")
    ap.add_argument("--out", default="", help="probe: rows.json / census: census.json")
    ap.add_argument("--in", dest="inp", default="", help="analyze: rows.json")
    ap.add_argument("--report", default="", help="analyze: 报告输出路径（默认 stdout）")
    args = ap.parse_args()
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    seeds = _all_seeds(args.limit)

    if args.mode == "census":
        t0 = time.time()
        with _pool(args.jobs) as pool:
            out = pool.map(_census_one, seeds)
        tot = Counter()
        per_game = []
        for rec in out:
            for k, v in rec["counts"].items():
                tot[int(k)] += int(v)
            per_game.append((rec["seed"], rec["n_rounds"], sum(rec["counts"].values())))
        print(f"[census] {len(seeds)} 局, {time.time() - t0:.1f}s")
        print(f"[census] 每局决策点总数（所有类求和）: mean={np.mean([x[2] for x in per_game]):.0f}")
        print(f"{'类':>4} {'组':<11} {'合法决策点数':>12} {'点/局':>8}")
        for cls in ALL_CLASSES:
            n = tot.get(cls, 0)
            print(f"{cls:>4} {GROUP[cls]:<11} {n:>12} {n / max(1, len(seeds)):>8.1f}")
        print(f"{'23':>4} {'hold':<11} {2 * sum(x[1] for x in per_game):>12} "
              f"{2 * sum(x[1] for x in per_game) / max(1, len(seeds)):>8.1f}")
        print(f"[census] 回合数: mean={np.mean([x[1] for x in per_game]):.0f} "
              f"min={min(x[1] for x in per_game)} max={max(x[1] for x in per_game)}")
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(
                dict(seeds=seeds, totals={int(k): int(v) for k, v in tot.items()},
                     per_game=[dict(seed=s, n_rounds=n, n_dp=t) for (s, n, t) in per_game]),
                ensure_ascii=False), encoding="utf-8")
            print(f"[census] -> {args.out}")
        return

    if args.mode == "probe":
        # ── 第 1 遍：每局每类的合法点清单（用于按比例分配 n_i 并共享抽点）──
        t0 = time.time()
        with _pool(args.jobs) as pool:
            cen = pool.map(_census_one, seeds)
        print(f"[probe] census {time.time() - t0:.1f}s", flush=True)
        tot = Counter()
        for rec in cen:
            for k, v in rec["counts"].items():
                tot[int(k)] += int(v)
        rng = np.random.default_rng(args.seed)
        plan = defaultdict(dict)   # seed -> cls -> [(round,player)]
        for cls in ALL_CLASSES:
            n_avail = tot.get(cls, 0)
            if n_avail == 0:
                continue
            n_want = min(args.n_per_class, n_avail)
            games = [(rec["seed"], len(rec["dps"].get(cls, []))) for rec in cen]
            games = [(s, k) for (s, k) in games if k > 0]
            alloc = {s: 0 for (s, _) in games}
            # 按各局合法点数比例分配（最大余数法），保证 Σ=n_want 且 n_i ≤ k_i
            if games:
                quotas = {s: n_want * k / n_avail for (s, k) in games}
                for s in quotas:
                    alloc[s] = int(math.floor(quotas[s]))
                rem = n_want - sum(alloc.values())
                order = sorted(quotas, key=lambda s: (-(quotas[s] - alloc[s]), s))
                i = 0
                while rem > 0 and order:
                    s = order[i % len(order)]
                    i += 1
                    k = dict(games)[s]
                    if alloc[s] < k:
                        alloc[s] += 1
                        rem -= 1
                    elif all(alloc[x] >= dict(games)[x] for x in order):
                        break
            for rec in cen:
                s = rec["seed"]
                k = alloc.get(s, 0)
                if k <= 0:
                    continue
                lst = rec["dps"].get(cls, [])
                idx = rng.choice(len(lst), size=min(k, len(lst)), replace=False)
                plan[s][cls] = [tuple(lst[int(i)]) for i in idx]
            print(f"[probe] 类 {cls:>2} {GROUP[cls]:<10} 合法 {n_avail:>7} → 抽 {n_want:>4}", flush=True)
        tasks = [(s, plan[s], tiers, args.k2, not args.no_pos_variant)
                 for s in sorted(plan)]
        print(f"[probe] {len(tasks)} 局有活; tiers={tiers} k2={args.k2}", flush=True)
        t1 = time.time()
        with _pool(args.jobs) as pool:
            chunks = pool.map(_probe_one, tasks)
        rows = [r for ch in chunks for r in ch]
        print(f"[probe] rollouts {time.time() - t1:.1f}s, rows={len(rows)}, "
              f"总 {time.time() - t0:.1f}s", flush=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            print(f"[probe] -> {args.out}")
        return

    # ── analyze ──
    rows = json.loads(Path(args.inp).read_text(encoding="utf-8"))
    lines = analyze(rows)
    txt = "\n".join(lines)
    if args.report:
        Path(args.report).write_text(txt + "\n", encoding="utf-8")
        print(f"[analyze] -> {args.report}")
    print(txt)


# ── 统计 ────────────────────────────────────────────────────────────────
def _t975(n: int) -> float:
    """t 分布双侧 95% 临界值（小表 + 1.96 大样本）。"""
    tab = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31,
           10: 2.26, 12: 2.20, 15: 2.14, 20: 2.09, 30: 2.04, 60: 2.00}
    for k in sorted(tab):
        if n <= k:
            return tab[k]
    return 1.96


def stat(vals):
    v = np.asarray([float(x) for x in vals if x is not None], dtype=np.float64)
    n = v.size
    if n == 0:
        return dict(n=0)
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t = _t975(n)
    return dict(n=int(n), mean=m, std=sd, se=se, ci_lo=m - t * se, ci_hi=m + t * se,
                pos=float((v > 0).mean()), neg=float((v < 0).mean()), zero=float((v == 0).mean()),
                med=float(np.median(v)), mn=float(v.min()), mx=float(v.max()))


def fmt_stat(s, name, width=12):
    if s.get("n", 0) == 0:
        return f"  {name:<14} n=0"
    return (f"  {name:<14} n={s['n']:>4}  mean={s['mean']:+8.3f}  std={s['std']:7.3f}  "
            f"95%CI=[{s['ci_lo']:+7.3f},{s['ci_hi']:+7.3f}]  正={s['pos'] * 100:5.1f}%  "
            f"零={s['zero'] * 100:5.1f}%  中位={s['med']:+7.3f}")


def analyze(rows):
    L = []
    ok = [r for r in rows if r.get("ok")]
    bad = [r for r in ok if not r.get("applied", True)]
    ok = [r for r in ok if r.get("applied", True)]
    L.append(f"# rows={len(rows)} ok={len(ok) + len(bad)}  生效={len(ok)}  "
             f"**未生效（被引擎静默丢弃）= {len(bad)}**")
    if bad:
        cc = Counter((r["group"], r["cls"]) for r in bad)
        L.append(f"# 未生效明细（组, 类）: {dict(cc)}")
    ms = [r["ms"] for r in ok]
    if ms:
        L.append(f"# 每个决策点的探针耗时: mean={np.mean(ms):.1f} ms  "
                 f"total={np.sum(ms) / 1000:.0f} s（单进程串行）")

    # ── 档 1a / 1b：分组表 ──
    for key, tag in (("d1a", "档1a 静默 rollout（双方 HOLD，金币无机会成本）"),
                     ("d1b", "档1b 机会成本对照（双方同一脚本策略）")):
        if not any(key in r for r in ok):
            continue
        L.append("")
        L.append("=" * 122)
        L.append(f"=== {tag} ===")
        L.append("=" * 122)
        L.append(f"{'组':<12}{'n':>6}{'mean':>10}{'std':>9}{'95%CI':>22}"
                 f"{'正比例':>8}{'负比例':>8}{'零比例':>8}{'中位':>9}")
        groups = ["build", "upgrade", "downgrade", "lightning", "emp", "deflector",
                  "evasion", "base_gen", "base_ant"]
        for g in groups:
            v = [r.get(key) for r in ok if r["group"] == g and key in r]
            s = stat(v)
            if s["n"] == 0:
                continue
            L.append(f"{GROUP_NAME[g]:<12}{s['n']:>6}{s['mean']:>+10.3f}{s['std']:>9.3f}"
                     f"   [{s['ci_lo']:>+7.3f},{s['ci_hi']:>+7.3f}]"
                     f"{s['pos'] * 100:>7.1f}%{s['neg'] * 100:>7.1f}%{s['zero'] * 100:>7.1f}%"
                     f"{s['med']:>+9.3f}")
        # ── 信噪比：达到 2σ 显著需要多少个决策点（n_req = (2σ/|Δ|)²）──
        L.append(f"  {'— 2σ 所需决策点数 n_req=(2σ/|Δ|)²（档 ' + key + '）—':<40}")
        for g in groups:
            v = [r.get(key) for r in ok if r["group"] == g and key in r]
            s = stat(v)
            if s["n"] == 0:
                continue
            if abs(s["mean"]) < 1e-9:
                L.append(f"  {GROUP_NAME[g]:<12} n_req=无穷（Δ≈0）")
                continue
            nreq = (2.0 * s["std"] / abs(s["mean"])) ** 2
            L.append(f"  {GROUP_NAME[g]:<12} σ={s['std']:6.2f}  |Δ|={abs(s['mean']):5.2f}  "
                     f"单点 SNR=|Δ|/σ={abs(s['mean']) / max(1e-9, s['std']):5.3f}  "
                     f"n_req={nreq:8.1f}")
        # 闪电细看
        lr = [r for r in ok if r["group"] == "lightning" and key in r]
        if lr:
            s = stat([r[key] for r in lr])
            t = s["mean"] / s["se"] if s["se"] > 0 else float("inf")
            L.append(f"  ⟶ 闪电：Δ={s['mean']:+.3f}±{1.96 * s['se']:.3f} HP（95%CI），"
                     f"t={t:+.2f}，n={s['n']}，|Δ|/SE={'inf' if not np.isfinite(t) else f'{abs(t):.2f}'}")
            # 分回合段
            for lo, hi, name in ((0, 100, "r<100"), (100, 200, "100≤r<200"),
                                 (200, 300, "200≤r<300"), (300, 999, "r≥300")):
                v = [r[key] for r in lr if lo <= r["round"] < hi]
                ss = stat(v)
                if ss["n"]:
                    L.append(f"    {name:<12} n={ss['n']:>4} mean={ss['mean']:+8.3f} "
                             f"std={ss['std']:7.3f} 正={ss['pos'] * 100:5.1f}%")
            # 按命中敌蚁数
            for lo, hi, name in ((0, 1, "命中0"), (1, 3, "命中1-2"), (3, 6, "命中3-5"),
                                 (6, 99, "命中≥6")):
                v = [r[key] for r in lr if lo <= int(r.get("act_n_hit", 0)) < hi]
                ss = stat(v)
                if ss["n"]:
                    L.append(f"    {name:<12} n={ss['n']:>4} mean={ss['mean']:+8.3f} "
                             f"std={ss['std']:7.3f} 正={ss['pos'] * 100:5.1f}%")
            # 按 coins 分档（花 90 的"贵不贵"）
            for lo, hi, name in ((90, 120, "coins90-119"), (120, 160, "coins120-159"),
                                 (160, 220, "coins160-219"), (220, 10 ** 9, "coins≥220")):
                v = [r[key] for r in lr if lo <= int(r["coins"]) < hi]
                ss = stat(v)
                if ss["n"]:
                    L.append(f"    {name:<13} n={ss['n']:>4} mean={ss['mean']:+8.3f} "
                             f"std={ss['std']:7.3f} 正={ss['pos'] * 100:5.1f}%")

    # ── 档1a vs 档1b：金币机会成本值多少血（同决策点配对）──
    both = [r for r in ok if "d1a" in r and "d1b" in r]
    if both:
        L.append("")
        L.append("=" * 122)
        L.append("=== 机会成本口径：Δ1a − Δ1b（= 把 90/15/60 金币真的当钱花掉值多少血；同决策点配对） ===")
        L.append("=" * 122)
        for g in ["build", "upgrade", "downgrade", "lightning", "emp", "deflector", "evasion"]:
            rs = [r for r in both if r["group"] == g]
            if len(rs) < 2:
                continue
            d = np.array([r["d1a"] - r["d1b"] for r in rs], dtype=float)
            se = d.std(ddof=1) / math.sqrt(d.size)
            corr = np.corrcoef([r["d1a"] for r in rs], [r["d1b"] for r in rs])[0, 1] \
                if len(rs) > 2 else float("nan")
            L.append(f"  {GROUP_NAME[g]:<12} n={d.size:>4}  Δ1a={np.mean([r['d1a'] for r in rs]):+7.3f}"
                     f"  Δ1b={np.mean([r['d1b'] for r in rs]):+7.3f}"
                     f"  差={d.mean():+7.3f}±{1.96 * se:.3f}  corr(1a,1b)={corr:+.3f}")
    # ── 终局形态 ──
    if any("end1a_h" in r for r in ok):
        L.append("")
        L.append("--- 静默 rollout 的终局形态（HOLD 分支）---")
        ends = np.array([r["end1a_h"] for r in ok if "end1a_h" in r], dtype=float)
        L.append(f"  终局回合数: mean={ends.mean():.0f} 中位={np.median(ends):.0f} "
                 f"min={ends.min():.0f} max={ends.max():.0f}；"
                 f"打到 512 上限的比例={float((ends >= 511).mean()) * 100:.1f}%")
        L.append(f"  决策点到终局的平均剩余回合 = {np.mean([512 - r['round'] for r in ok]):.0f}")

    # ── 胜负口径（比"血差"更好读）：分支法赢没赢 + 有没有翻盘 ──
    if any("g1a_a" in r for r in ok):
        L.append("")
        L.append("--- 胜负口径（终局血差 > 0 记赢）：做 a 那一支 vs HOLD 支 ---")
        for key, tag in (("g1a", "档1a"), ("g1b", "档1b")):
            if not any(f"{key}_a" in r for r in ok):
                continue
            L.append(f"  [{tag}]")
            for g in ["build", "upgrade", "downgrade", "lightning", "emp", "deflector",
                      "evasion"]:
                rs = [r for r in ok if r["group"] == g and f"{key}_a" in r]
                if len(rs) < 5:
                    continue
                wa = np.mean([r[f"{key}_a"] > 0 for r in rs])
                wh = np.mean([r[f"{key}_h"] > 0 for r in rs])
                flip_up = np.mean([(r[f"{key}_a"] > 0) and (r[f"{key}_h"] <= 0) for r in rs])
                flip_dn = np.mean([(r[f"{key}_a"] <= 0) and (r[f"{key}_h"] > 0) for r in rs])
                L.append(f"    {GROUP_NAME[g]:<12} n={len(rs):>4}  赢率(a)={wa * 100:5.1f}%  "
                         f"赢率(HOLD)={wh * 100:5.1f}%  输→赢={flip_up * 100:5.1f}%  "
                         f"赢→输={flip_dn * 100:5.1f}%")

    # 升级按 ch 细分
    if any(r["group"] == "upgrade" for r in ok):
        L.append("")
        L.append("--- 升级按目标类 ch 细分（档1a / 档1b mean）---")
        byc = defaultdict(list)
        for r in ok:
            if r["group"] == "upgrade":
                byc[r["cls"]].append(r)
        for cls in sorted(byc):
            rs = byc[cls]
            s1a = stat([r.get("d1a") for r in rs])
            s1b = stat([r.get("d1b") for r in rs])
            from my_ai.fireable_features import FIREABLE_CHANNEL_TO_TOWER
            nm = FIREABLE_CHANNEL_TO_TOWER[cls].name
            L.append(f"  ch={cls:>2} {nm:<15} n={len(rs):>4}  "
                     f"1a={s1a['mean']:+7.3f}±{1.96 * s1a['se']:.3f}  "
                     f"1b={s1b['mean']:+7.3f}±{1.96 * s1b['se']:.3f}")

    # ── 落点敏感性（闪电）──
    pv = [r for r in ok if "d1a_pos" in r]
    if pv:
        L.append("")
        L.append("=" * 122)
        L.append("=== 闪电落点敏感性：敌蚁最多格（主口径）vs 随机合法格（同决策点配对） ===")
        L.append("=" * 122)
        a = np.array([r["d1a"] for r in pv], dtype=float)
        b = np.array([r["d1a_pos"] for r in pv], dtype=float)
        d = a - b
        se = d.std(ddof=1) / math.sqrt(d.size) if d.size > 1 else 0.0
        L.append(f"  n={d.size}  主口径 mean={a.mean():+.3f}  随机格 mean={b.mean():+.3f}  "
                 f"差(主−随机)={d.mean():+.3f}±{1.96 * se:.3f}")
        L.append(f"  命中敌蚁数: 主口径 mean={np.mean([r.get('act_n_hit', 0) for r in pv]):.2f}  "
                 f"随机格 mean={np.mean([r.get('pos_n_hit', 0) for r in pv]):.2f}")
        L.append(f"  相关 corr(Δ, 命中数) = "
                 f"{np.corrcoef(a, [r.get('act_n_hit', 0) for r in pv])[0, 1]:+.3f}（主口径）")
        # 合并两支的"命中数 → Δ"（这才是落点价值的主效应）
        x = np.array([r.get("act_n_hit", 0) for r in pv] + [r.get("pos_n_hit", 0) for r in pv],
                     dtype=float)
        y = np.array([r["d1a"] for r in pv] + [r["d1a_pos"] for r in pv], dtype=float)
        L.append(f"  合并两支：corr(Δ, 命中敌蚁数) = {np.corrcoef(x, y)[0, 1]:+.3f}（n={x.size}）")
        # 闪电 Δ 与局面量的相关（回答"什么时候该放"）
        for name, key in (("回合", "round"), ("当前血差", "hp_diff"), ("我方金币", "coins"),
                          ("敌蚁数", "n_ant_opp"), ("敌塔数", "n_tow_opp")):
            L.append(f"  corr(Δ1a, {name}) = "
                     f"{np.corrcoef([r[key] for r in pv], a)[0, 1]:+.3f}   "
                     f"corr(Δ1b, 同一量) = "
                     f"{np.corrcoef([r[key] for r in pv], [r['d1b'] for r in pv])[0, 1]:+.3f}")

    # ── 档 2：噪声 / 信噪比 ──
    t2 = [r for r in ok if "t2_a" in r]
    if t2:
        L.append("")
        L.append("=" * 122)
        L.append("=== 档2：随机对手 rollout 的噪声与信噪比（闪电，K 次/分支，配对同种子） ===")
        L.append("=" * 122)
        K = len(t2[0]["t2_a"])
        sig_single_a, sig_single_h, sig_pair, dmean, dse, lvl = [], [], [], [], [], []
        for r in t2:
            oa = np.asarray(r["t2_a"], dtype=float)
            oh = np.asarray(r["t2_h"], dtype=float)
            sig_single_a.append(oa.std(ddof=1))
            sig_single_h.append(oh.std(ddof=1))
            kk = min(oa.size, oh.size)
            dd = oa[:kk] - oh[:kk]
            sig_pair.append(dd.std(ddof=1))
            dmean.append(dd.mean())
            dse.append(dd.std(ddof=1) / math.sqrt(kk))
            lvl.append(0.5 * (oa.mean() + oh.mean()))
        dmean = np.asarray(dmean)
        dse = np.asarray(dse)
        sig_single = float(np.mean(sig_single_a + sig_single_h))
        sig_pair_m = float(np.mean(sig_pair))
        sig_pair_med = float(np.median(sig_pair))
        s_mean = stat(list(dmean))
        L.append(f"  n(决策点)={len(t2)}  K={K}")
        L.append(f"  单次 rollout 噪声 σ_single（分支内 std，均值） = {sig_single:.3f} HP")
        L.append(f"  配对 Δ 的单次噪声 σ_Δ（同 k 配对后 std，均值）  = {sig_pair_m:.3f} HP"
                 f"（中位 {sig_pair_med:.3f}）")
        L.append(f"  终局血差水平 |Γ| 均值 = {np.mean(np.abs(lvl)):.2f} HP，"
                 f"std={np.std(lvl):.2f}")
        L.append(f"  Δ̂ 的分布（每决策点用 K={K} 次配对均值）: mean={s_mean['mean']:+.3f}"
                 f"±{1.96 * s_mean['se']:.3f}(95%CI)  std={s_mean['std']:.3f} "
                 f"正={s_mean['pos'] * 100:.1f}%  t={s_mean['mean'] / s_mean['se'] if s_mean['se'] > 0 else float('inf'):+.2f}")
        # 单决策点显著性需要多少次 rollout（信噪比口径；用 pooled σ_Δ 而不是逆方差加权，
        # 后者会被「K 次配对差完全相同（std=0）」的退化决策点带偏）
        snr1 = abs(float(s_mean["mean"]) / sig_pair_m) if sig_pair_m > 0 else float("inf")
        L.append(f"  单次配对 SNR = |mean(Δ)| / σ_Δ = {snr1:.4f}"
                 f"  （单次 rollout 对能不能分辨出闪电）")
        if sig_pair_m > 0 and abs(s_mean["mean"]) > 1e-9:
            need_k = (2.0 * sig_pair_m / abs(s_mean["mean"])) ** 2
            L.append(f"  使**单个决策点**的 Δ 达 2σ 显著需要 K ≥ (2σ_Δ/|Δ|)² = {need_k:.1f} 次/分支"
                     f"（本探针 K={K} 时 z={abs(s_mean['mean']) / (sig_pair_m / math.sqrt(K)):.2f}）")
            need_pairs = (2.0 * sig_pair_m / abs(s_mean["mean"])) ** 2
            L.append(f"  使**全局均值**达 2σ 显著需要 决策点×K ≥ {need_pairs:.1f} 个 rollout 对")
            per_game = 250 / max(1, len({r["seed"] for r in t2}))   # 本探针的抽样密度
            L.append(f"    本探针抽样密度 {per_game:.1f} 闪电决策点/局（可用密度 "
                     f"{LIGHTNING_DP_PER_GAME}/局，见 census）⇒ 需要 ≈ "
                     f"{need_pairs / LIGHTNING_DP_PER_GAME:.1f} 局（K=1）或 "
                     f"{need_pairs / (LIGHTNING_DP_PER_GAME * K):.2f} 局（K={K}）")
        L.append(f"  实测：每个决策点档2探针耗时 {np.mean([r['ms'] for r in t2]):.0f} ms（串行）")

    # ── 与档 1 的对照：档 1 的"噪声"其实是状态异质性 ──
    L.append("")
    L.append("=" * 122)
    L.append("=== 档1 是确定性的：Δ 的方差全部来自『状态异质性』，不是 rollout 噪声 ===")
    L.append("=" * 122)
    for g in ["build", "upgrade", "downgrade", "lightning"]:
        v = [r.get("d1a") for r in ok if r["group"] == g and "d1a" in r]
        if not v:
            continue
        s = stat(v)
        L.append(f"  {GROUP_NAME[g]:<12} std={s['std']:8.3f} HP  "
                 f"（若把 Δ 当回归目标，标签 std={s['std']:.2f}；"
                 f"零基线 MSE={s['mean'] ** 2 + s['std'] ** 2:.2f}）")
    # ── 成本（"成本探针"里的成本）──
    if any("n_roll" in r for r in ok):
        L.append("")
        L.append("=" * 122)
        L.append("=== 成本：生成一个反事实差分标签要多少 rollout / CPU 时间 ===")
        L.append("=" * 122)
        tot_roll = sum(r["n_roll"] for r in ok)
        tot_ms = sum(r["ms"] for r in ok)
        L.append(f"  本探针共 {tot_roll} 条 rollout（到终局），串行 CPU 时间 {tot_ms / 1000:.0f} s "
                 f"⇒ {tot_ms / max(1, tot_roll):.1f} ms/rollout")
        for g in ["build", "upgrade", "downgrade", "lightning", "emp", "deflector", "evasion"]:
            rs = [r for r in ok if r["group"] == g]
            if not rs:
                continue
            nr = sum(r["n_roll"] for r in rs)
            L.append(f"  {GROUP_NAME[g]:<12} n={len(rs):>4}  {nr / len(rs):5.1f} rollout/标签  "
                     f"{sum(r['ms'] for r in rs) / len(rs):7.1f} ms/标签（串行）")
        # 一条"单次 rollout 对"的标签成本（档 2 口径：K 次/分支）
        if any("n_roll" in r and "t2_a" in r for r in ok):
            rs = [r for r in ok if "t2_a" in r]
            k = len(rs[0]["t2_a"])
            L.append(f"  档2 口径的闪电标签（K={k} 次/分支，配对）: "
                     f"{np.mean([r['ms'] for r in rs]) / (2 * k):.1f} ms/rollout 对，"
                     f"每标签 {np.mean([r['ms'] for r in rs]):.0f} ms")
            L.append(f"  ⇒ 覆盖 1 万个 (s,a) 标签（K=1，单次配对）= "
                     f"1e4 × {np.mean([r['ms'] for r in ok if 't2_a' in r]) / (2 * k) / 1000:.2f} s "
                     f"≈ {1e4 * np.mean([r['ms'] for r in ok if 't2_a' in r]) / (2 * k) / 1000 / 3600:.1f} CPU-小时")

    return L


if __name__ == "__main__":
    main()
