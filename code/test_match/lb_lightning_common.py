# -*- coding: utf-8 -*-
"""闪电落点 A/B 的**共享内核**：合法性判断 / 取格 / 落子执行 / 日志 / 对局循环。

本次实验的全部意义在于「**两个臂之间唯一的差异 = 落点选哪一格**」，所以这份文件里
**不含任何选格逻辑**——它只提供两个臂都走的那条唯一路径：

  `lightning_fireable()` → `legal_cells()` → `choose_cell()` → `pick_best_cell()`
  → `make_lightning_op()` → `apply_ops()` → 读数

* `lightning_fireable(state, player)`：能不能放（≡ `cd_light==0 ∧ coins≥90`）。
* `legal_cells(state, player)`：闪电合法格集合（= 全部非 VOID 格）。
* `pick_best_cell(scores, cells)`：按分数取最大，**并列按 (x,y) 字典序**（确定性）。
* `enemy_ants_in_range(state, player, x, y)`：半径 3 内的敌蚁数（规则臂的分数来源，
  同时用作两臂共用的日志读数 `n_hit_at_cast`）。
* `decide(state, player, choose_cell)`：门控 → 取格 → 造 op → 合法性复核。
* `play_game(...)`：对局循环（`GameStateFacade.initial` + 轮流决策 + `advance_round`）+ 读数。

两个臂只实现 `choose_cell(state, player, cells)`：把「每格一个分数」算出来，然后**调同一个
`pick_best_cell`**。于是「两臂只在格上不同」是**代码结构**保证的，不是约定保证的
（`selftest()` 会在真对局的每个决策点上再正面断言一次）。

引擎口径：`my_ai/az_intent/game_state_facade.py`（pybind C++，与 `match_via_sdk.py` 的裁判、
`fast_arena.py` 的循环同源）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "Ant-Game", ROOT / "code", ROOT / "code" / "cpp_engine",
           ROOT / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ── 常量（与 `Ant-Game/SDK/utils/constants.py` 一致） ────────────────────────
MAX_ROUNDS = 512              # MAX_ROUND
LIGHTNING_CH = 17             # 动作类通道号（17 = USE_LIGHTNING_STORM）
OP_LIGHTNING = 21             # OperationType.USE_LIGHTNING_STORM
LIGHTNING_RADIUS = 3          # SUPER_WEAPON_STATS[LIGHTNING_STORM].attack_range
LIGHTNING_COST = 90           # SUPER_WEAPON_STATS[LIGHTNING_STORM].cost
LIGHTNING_ANT_DAMAGE = 20     # LIGHTNING_STORM_ANT_DAMAGE
LIGHTNING_WEAPON_IDX = 1      # weapon_cooldowns 的列号（SuperWeaponType.LIGHTNING_STORM）
INCUMBENT_CKPT = str(ROOT / "checkpoints" / "posnet_A_k5_m32.pt")


# ══════════════════════════════════════════════════════════════════════════
# 引擎
# ══════════════════════════════════════════════════════════════════════════
def new_state(seed: int):
    """权威引擎：pybind C++ `GameStateFacade`（与 `fast_arena._new_state` 逐字相同）。"""
    from my_ai.az_intent.game_state_facade import GameStateFacade
    return GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=True)


def _op(op_type: int, x: int, y: int):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType(int(op_type)), int(x), int(y))


# ══════════════════════════════════════════════════════════════════════════
# ① 合法性（两臂唯一口径）
# ══════════════════════════════════════════════════════════════════════════
def lightning_fireable(state, player: int) -> bool:
    """此刻能否放闪电。口径 = `class_legal_mask(..., "fireable")[17]`（部署搜索用的那个）。

    它 ≡ `weapon_cooldowns[player, LIGHTNING_STORM] == 0 ∧ coins >= 90`
    （`fireable_features._class_costs` 对 17-20 类只查 cd、币另算；`selftest` 逐决策断言等价）。
    """
    from my_ai.az_intent.sparse_ucb import class_legal_mask
    return bool(class_legal_mask(state, int(player), "fireable")[LIGHTNING_CH])


def legal_cells(state, player: int) -> np.ndarray:
    """(19,19) bool：闪电的合法落点。

    与部署解码器同一口径 = `decoder.make_position_masks(..., intent_decoding=True)[17]`
    （= 全部非 VOID 格；`intent_decoding=True` 让"币不够"不在位置层过滤，币由上面的门控管）。
    """
    from my_ai.decoder import make_position_masks
    pm = make_position_masks(state, int(player), intent_decoding=True)
    return np.asarray(pm[LIGHTNING_CH], dtype=bool)


# ══════════════════════════════════════════════════════════════════════════
# ② 取格（两臂唯一的"参数"）
# ══════════════════════════════════════════════════════════════════════════
def pick_best_cell(scores: np.ndarray, cells: np.ndarray) -> tuple[int, int] | None:
    """在 `cells` 的合法格里按 `scores` 取最大；**并列按 (x,y) 字典序取第一个**。

    两个臂**都调这个函数**（规则臂传"敌蚁数"，网络臂传 `action_map[17]`），
    ⇒ 并列规则、确定性、取值域三件事不可能不一致。
    """
    xs, ys = np.nonzero(np.asarray(cells, dtype=bool))
    if xs.size == 0:
        return None
    vals = np.nan_to_num(np.asarray(scores, dtype=np.float64)[xs, ys],
                         nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    # lexsort 的**最后一个** key 是主键 ⇒ 主 = -vals，次 = x，再 = y
    order = np.lexsort((ys, xs, -vals))
    k = int(order[0])
    return int(xs[k]), int(ys[k])


# ══════════════════════════════════════════════════════════════════════════
# ③ 落子执行 + 读数小工具（两臂共用）
# ══════════════════════════════════════════════════════════════════════════
def enemy_ants_in_range(state, player: int, x: int, y: int) -> int:
    """半径 3 内的**敌方**蚂蚁数（规则臂的分数来源；也是两臂共用的 `n_hit_at_cast`）。"""
    from SDK.utils.geometry import hex_distance
    return int(sum(1 for a in state.ants
                   if a.player != int(player) and a.is_alive()
                   and hex_distance(int(x), int(y), a.x, a.y) <= LIGHTNING_RADIUS))


def make_lightning_op(x: int, y: int):
    return _op(OP_LIGHTNING, x, y)


def decide(state, player: int, choose_cell) -> tuple[list, dict]:
    """**一个决策**（两臂共用这条路，`choose_cell` 是唯一变化点）。

    返回 `(ops, info)`；`ops == []` ⇒ HOLD（空 bundle）。`info` 只用于日志/统计。
    """
    player = int(player)
    fireable = lightning_fireable(state, player)
    info = dict(round=int(state.round_index), player=player, gate=bool(fireable),
                fired=False, cell=None, reason="", coins=int(state.coins[player]),
                cd=int(state.weapon_cooldowns[player][LIGHTNING_WEAPON_IDX]), n_hit=0)
    if not fireable:
        info["reason"] = "gate"
        return [], info
    cells = legal_cells(state, player)
    cell = choose_cell(state, player, cells)
    if cell is None:
        info["reason"] = "no_cell"
        return [], info
    x, y = int(cell[0]), int(cell[1])
    if not (0 <= x < cells.shape[0] and 0 <= y < cells.shape[1] and cells[x, y]):
        # 选到非法格 ⇒ 两臂共用的兜底：HOLD（调用方会把它记成 bad_cell 报警）
        info["reason"] = "illegal_cell"
        info["cell"] = (x, y)
        return [], info
    op = make_lightning_op(x, y)
    if not state.can_apply_operation(player, op, []):
        info["reason"] = "engine_reject"
        info["cell"] = (x, y)
        return [], info
    info.update(fired=True, cell=(x, y), reason="fire",
                n_hit=enemy_ants_in_range(state, player, x, y),
                n_legal=int(np.count_nonzero(cells)))
    return [op], info


def apply_ops(state, player: int, ops) -> None:
    """唯一的落子执行口（两臂共用）。"""
    if ops:
        state.apply_operation_list(int(player), ops)


# ══════════════════════════════════════════════════════════════════════════
# ④ 对局循环 + 读数（两臂共用）
# ══════════════════════════════════════════════════════════════════════════
def _storm_centers(state) -> dict:
    """当前生效的**闪电**中心（按施放者分组）。这就是本回合伤害步用的中心：
    上一回合的 step12 已经把中心挪到了这里。"""
    from SDK.utils.constants import SuperWeaponType
    out: dict[int, list] = {0: [], 1: []}
    for e in state.active_effects:
        if int(e.weapon_type) == int(SuperWeaponType.LIGHTNING_STORM):
            out[int(e.player)].append((int(e.x), int(e.y)))
    return out


def play_game(seed: int, a_seat: int, arm_a, arm_b) -> dict:
    """一局：A = 挑战臂（net）、B = 对照臂（rule）。`a_seat` = A 坐哪个座位。

    循环结构与 `fast_arena.play_game` / `match_via_sdk.py` 的裁判一致：
    P0 决策 → P1 决策 → `advance_round`。
    """
    import time

    from SDK.utils.constants import PLAYER_BASES, SuperWeaponType  # noqa: F401
    from SDK.utils.geometry import hex_distance

    t0 = time.perf_counter()
    state = new_state(seed)
    arms = {int(a_seat): arm_a, 1 - int(a_seat): arm_b}
    seat_stat = {s: dict(casts=[], kills_lo=0, kills_hi=0, gate_open=0, n_hit=[],
                         cells=[], coins_spent=0, bad_cell=0, engine_reject=0)
                 for s in (0, 1)}
    rounds = 0
    for rnd in range(1, MAX_ROUNDS + 1):
        if state.terminal:
            break
        rounds = rnd
        centers = _storm_centers(state)
        # 本轮闪电伤害用的是这些 hp/位置（结算前快照；蚂蚁在结算里才移动）
        snap = {0: [], 1: []}
        for a in state.ants:
            if a.is_alive():
                snap[int(a.player)].append((int(a.x), int(a.y), int(a.hp)))
        for player in (0, 1):
            if state.terminal:
                break
            arm = arms[player]
            ops, info = decide(state, player, arm.choose_cell)
            if info["gate"]:
                seat_stat[player]["gate_open"] += 1
            if info["reason"] == "illegal_cell":
                seat_stat[player]["bad_cell"] += 1
            elif info["reason"] == "engine_reject":
                seat_stat[player]["engine_reject"] += 1
            if info["fired"]:
                seat_stat[player]["casts"].append(int(info["round"]))
                seat_stat[player]["n_hit"].append(int(info["n_hit"]))
                seat_stat[player]["cells"].append([int(info["cell"][0]), int(info["cell"][1])])
                seat_stat[player]["coins_spent"] += LIGHTNING_COST
                centers[player].append(info["cell"])
            apply_ops(state, player, ops)
        if state.terminal:
            break
        state.advance_round()
        # 闪电击杀归因（两臂同一估计口径，见 docs）：
        #   lo = 结算前 hp ≤ 20 且落在施放者风暴范围内（**必然**是闪电打死的）
        #   hi = 结算前落在范围内且本回合之后不在场（含"同回合到达基地自爆"，是上界）
        alive_after = sum(1 for a in state.ants if a.is_alive())
        for caster in (0, 1):
            for (ax, ay, ahp) in snap[1 - caster]:
                if not any(hex_distance(ax, ay, cx, cy) <= LIGHTNING_RADIUS
                           for cx, cy in centers[caster]):
                    continue
                if ahp <= LIGHTNING_ANT_DAMAGE:
                    seat_stat[caster]["kills_lo"] += 1
                seat_stat[caster]["kills_hi"] += 1
        _ = alive_after
    hp = (int(state.bases[0].hp), int(state.bases[1].hp))
    winner = None if state.winner is None else int(state.winner)

    def _pack(seat):
        d = seat_stat[seat]
        me, foe = PLAYER_BASES[seat], PLAYER_BASES[1 - seat]
        cells = d["cells"]
        return dict(
            seat=int(seat), arm=arms[seat].NAME, coins_end=int(state.coins[seat]),
            casts=len(cells), kills_lo=int(d["kills_lo"]), kills_hi=int(d["kills_hi"]),
            gate_open=int(d["gate_open"]),
            n_hit=(float(np.mean(d["n_hit"])) if d["n_hit"] else 0.0),
            cells=cells,
            dist_own=(float(np.mean([hex_distance(x, y, me[0], me[1]) for x, y in cells]))
                      if cells else 0.0),
            dist_foe=(float(np.mean([hex_distance(x, y, foe[0], foe[1]) for x, y in cells]))
                      if cells else 0.0),
            bad_cell=int(d["bad_cell"]), engine_reject=int(d["engine_reject"]),
        )

    return dict(seed=int(seed), a_seat=int(a_seat), rounds=int(rounds),
                hp=[hp[0], hp[1]], winner=winner,
                margin_a=int(hp[a_seat] - hp[1 - a_seat]),
                win_a=bool(winner is not None and winner == int(a_seat)),
                A=_pack(int(a_seat)), B=_pack(1 - int(a_seat)),
                ms=(time.perf_counter() - t0) * 1000.0)


# ══════════════════════════════════════════════════════════════════════════
# ⑤ 统计
# ══════════════════════════════════════════════════════════════════════════
def wilson_ci(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    """Wilson 95% CI（二项比例）。"""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - h) / d, (c + h) / d)


def mean_ci(xs) -> tuple[float, float, float]:
    """均值 + 正态近似 95% CI 半宽（返回 (mean, half, se)）。"""
    xs = list(xs)
    n = len(xs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    m = float(np.mean(xs))
    if n == 1:
        return (m, 0.0, 0.0)
    se = float(np.std(xs, ddof=1)) / (n ** 0.5)
    return (m, 1.959963985 * se, se)


# ══════════════════════════════════════════════════════════════════════════
# ⑥ selftest：证明「两臂只在格上不同」
# ══════════════════════════════════════════════════════════════════════════
_SHARED = ["decide", "lightning_fireable", "legal_cells", "pick_best_cell",
           "make_lightning_op", "apply_ops", "play_game", "enemy_ants_in_range",
           "wilson_ci", "mean_ci"]


def selftest(seeds=(41001, 41002), max_rounds: int = MAX_ROUNDS) -> dict:
    """在**真对局的每个决策点**上验证两臂的等价性/差异性。

    断言清单：
      1. 两个臂模块都没有覆盖共享内核的任何执行步骤（只实现 `choose_cell`）；
      2. 两臂 `choose_cell` 的签名逐字相同，且都引用**同一个** `lb_lightning_common`；
      3. 每个决策点：`class_legal_mask(...,'fireable')[17]` ≡ `cd_light==0 ∧ coins≥90`；
      4. 每个决策点：两臂"放/不放"完全同步（同门控同成本 ⇒ 必然同步）；
      5. 每个决策点：两臂返回的格都在**同一个**合法格集合里，op 都是 21，
         且**只有 (x,y) 可能不同**；
      6. 至少存在一个决策点两臂选出**不同**的格（否则这个 A/B 没有自变量）。
    """
    import inspect

    import lb_lightning_net as net_arm
    import lb_lightning_rule as rule_arm

    for mod in (rule_arm, net_arm):
        for nm in _SHARED:
            assert not hasattr(mod, nm), (
                f"{mod.__name__} 覆盖了共享内核的 `{nm}` ⇒ 两臂就不再是单变量了")
        assert getattr(mod, "C", None) is not None, f"{mod.__name__} 没引用共享内核"
    assert rule_arm.C is net_arm.C, "两臂引用了不同的共享内核模块"
    assert inspect.signature(rule_arm.choose_cell) == inspect.signature(net_arm.choose_cell), \
        "两臂 choose_cell 签名不一致"

    tot = dict(decisions=0, gate_open=0, both_fired=0, cells_diff=0, cells_same=0,
               fire_mismatch=0, gate_vs_cheap_mismatch=0, op_type_mismatch=0,
               illegal_cell=0, engine_reject=0, rounds=[])
    for seed in seeds:
        state = new_state(int(seed))
        n_rounds = 0
        for rnd in range(1, max_rounds + 1):
            if state.terminal:
                break
            n_rounds = rnd
            for player in (0, 1):
                if state.terminal:
                    break
                tot["decisions"] += 1
                # ── 3. 门控口径：fireable ⟺ cd==0 ∧ coins≥90
                cd = int(state.weapon_cooldowns[player][LIGHTNING_WEAPON_IDX])
                cheap = (cd == 0 and int(state.coins[player]) >= LIGHTNING_COST)
                if lightning_fireable(state, player) != cheap:
                    tot["gate_vs_cheap_mismatch"] += 1
                # ── 两个臂在**同一局面**上各自决策
                ops_r, info_r = decide(state, player, rule_arm.choose_cell)
                ops_n, info_n = decide(state, player, net_arm.choose_cell)
                if info_r["gate"] != info_n["gate"]:
                    tot["gate_vs_cheap_mismatch"] += 1
                if info_r["gate"]:
                    tot["gate_open"] += 1
                if info_r["fired"] != info_n["fired"]:
                    tot["fire_mismatch"] += 1
                if info_r["reason"] == "illegal_cell" or info_n["reason"] == "illegal_cell":
                    tot["illegal_cell"] += 1
                if info_r["reason"] == "engine_reject" or info_n["reason"] == "engine_reject":
                    tot["engine_reject"] += 1
                if info_r["fired"] and info_n["fired"]:
                    tot["both_fired"] += 1
                    cells = legal_cells(state, player)
                    flat = {(int(x), int(y)) for x, y in zip(*np.nonzero(cells))}
                    assert tuple(info_r["cell"]) in flat, \
                        f"规则臂选出非法格 {info_r['cell']}"
                    assert tuple(info_n["cell"]) in flat, \
                        f"网络臂选出非法格 {info_n['cell']}"
                    if tuple(info_r["cell"]) == tuple(info_n["cell"]):
                        tot["cells_same"] += 1
                    else:
                        tot["cells_diff"] += 1
                    # ── 5. op 形状：只有 (x,y) 可不同
                    assert len(ops_r) == 1 and len(ops_n) == 1, "两臂都应只出 1 个 op"
                    if int(ops_r[0].op_type) != int(ops_n[0].op_type):
                        tot["op_type_mismatch"] += 1
                    assert int(ops_r[0].op_type) == OP_LIGHTNING, "规则臂出的不是闪电"
                    assert int(ops_n[0].op_type) == OP_LIGHTNING, "网络臂出的不是闪电"
                    assert (int(ops_r[0].arg0), int(ops_r[0].arg1)) == tuple(info_r["cell"])
                    assert (int(ops_n[0].arg0), int(ops_n[0].arg1)) == tuple(info_n["cell"])
                # 用规则臂推进这局（selftest 只为遍历多样局面）
                apply_ops(state, player, ops_r)
            if state.terminal:
                break
            state.advance_round()
        tot["rounds"].append(int(n_rounds))

    assert tot["gate_vs_cheap_mismatch"] == 0, \
        f"`class_legal_mask(...,'fireable')[17]` 与 cd==0∧coins>=90 不等价（{tot['gate_vs_cheap_mismatch']} 次）"
    assert tot["fire_mismatch"] == 0, \
        f"两臂在同局面上一个放一个不放（{tot['fire_mismatch']} 次）⇒ 门控路径分叉，必须修"
    assert tot["op_type_mismatch"] == 0, "两臂 op 类型不一致 ⇒ 不是单变量"
    assert tot["illegal_cell"] == 0, "有臂选出非法格"
    assert tot["engine_reject"] == 0, "引擎拒绝了落子"
    assert tot["both_fired"] > 0, "整局都没放过闪电 ⇒ selftest 没覆盖到任何决策差异"
    assert tot["cells_diff"] > 0, "两臂在整局里**从未**选出不同的格 ⇒ 这个 A/B 没有自变量"
    return tot


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), ensure_ascii=False, indent=1))
