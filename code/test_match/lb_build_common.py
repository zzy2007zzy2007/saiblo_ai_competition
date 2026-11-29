# -*- coding: utf-8 -*-
"""建塔落点 A/B 的**共享内核**：合法性判断 / 取格 / 落子执行 / 日志 / 对局循环。

范式与 `lb_lightning_common.py` **逐字同构**（那个 A/B 的结论见
`docs/lightning_landing_ab_20261117.md`）：本文件里**不含任何选格逻辑**——它只提供三个臂
都走的那条唯一路径：

  `build_fireable()` → `legal_cells()` → `choose_cell()` → `pick_best_cell()`
  → `make_build_op()` → `apply_ops()` → 读数

**唯一的自变量 = 落点选哪一格。** 三个臂各自只实现 `choose_cell(state, player, cells)`：
把「每格一个分数」算出来，然后**调同一个 `pick_best_cell`**（从 `lb_lightning_common`
**直接 import 复用**，不复制代码 ⇒ 并列规则/字典序/取值域不可能不一致）。

⚠️ **建塔类通道 = 0，不是 11**（见 `docs/plan_build_landing_ab_20261117.md` §2）：
位置网的 24 通道口径里类 0 = 「在空高地上建 BASIC」（`CLASS_BUILD`），类 11 = 「升级到塔型
`HEAVY_PLUS`」。E3 的训练语料只有类 0 有标签 ⇒ 训练过的通道是 0。**落子 op 仍是
`OperationType.BUILD_TOWER = 11`**（任务书里的「类 11」指的是 op 类型号）。

只允许：**建塔（op 11）+ HOLD**。不放闪电/EMP/偏转/闪避、不升级、不降级、不拆塔。

引擎口径：`my_ai/az_intent/game_state_facade.py`（pybind C++，与 `match_via_sdk.py` 的裁判、
`fast_arena.py` 的循环同源）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[1]
for _p in (ROOT / "Ant-Game", ROOT / "code", ROOT / "code" / "cpp_engine",
           ROOT / "Ant-Game" / "SDK", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 共享内核：只 import，不改 `lb_lightning_*` 的任何行为
import lb_lightning_common as _L                                   # noqa: E402

# ── 常量 ────────────────────────────────────────────────────────────────────
MAX_ROUNDS = _L.MAX_ROUNDS            # 512（= MAX_ROUND，同一个上限）
BUILD_CH = 0                          # 位置网类通道：0 = 建 BASIC 塔（CLASS_BUILD）
OP_BUILD = 11                         # OperationType.BUILD_TOWER
HOLD_CH = 23                          # 位置网 HOLD 通道（本实验从不选它，只做自检用）
INCUMBENT_CKPT = _L.INCUMBENT_CKPT    # checkpoints/posnet_A_k5_m32.pt
E3_CKPT = str(ROOT / "checkpoints" / "posnet_rng_smallgeo_20261117.pt")

# 取格/统计：**复用闪电那边同一份实现**（不是复制）
new_state = _L.new_state
apply_ops = _L.apply_ops
pick_best_cell = _L.pick_best_cell
wilson_ci = _L.wilson_ci
mean_ci = _L.mean_ci


# ══════════════════════════════════════════════════════════════════════════
# ① 门控（三臂唯一口径）
# ══════════════════════════════════════════════════════════════════════════
def build_fireable(state, player: int, ch: int = BUILD_CH) -> bool:
    """此刻能否建塔。口径 = `class_legal_mask(state, player, "fireable")[ch]`。

    对类 0 它 ≡ 「我方高地还有空格 ∧ 该空格不在敌方 EMP 区域 ∧ coins ≥ 下一座塔造价」，
    造价由 `my_ai.fireable_features._class_costs` 从引擎状态算（**不硬编码**）。
    """
    from my_ai.az_intent.sparse_ucb import class_legal_mask
    return bool(class_legal_mask(state, int(player), "fireable")[int(ch)])


def build_cost(state, player: int) -> int:
    """下一座塔的造价（引擎口径；只用于日志/`coins_spent`，**不参与门控**）。"""
    return int(state.build_tower_cost(state.tower_count(int(player))))


# ══════════════════════════════════════════════════════════════════════════
# ② 合法格（三臂唯一口径）
# ══════════════════════════════════════════════════════════════════════════
def legal_cells(state, player: int, ch: int = BUILD_CH) -> np.ndarray:
    """(19,19) bool：建塔的合法落点。

    与部署解码器同一口径 = `decoder.make_position_masks(..., intent_decoding=True)[ch]`
    （对塔类 0-15，位置掩码本身就含「空格 ∧ coins ≥ 造价」⇒ 与上面的门控自洽；
    `intent_decoding` 只影响超武通道 17-20，这里传 True 与任务书一致）。
    **再**去掉已占格并用引擎 dry-run 复核（C++ 对非法 op 是**静默丢弃**，
    与 `probe_rng_reseed.legal_cells` 同口径）⇒ `decide()` 里不可能出现 engine_reject。
    """
    from my_ai.decoder import make_position_masks
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    player = int(player)
    pm = make_position_masks(state, player, intent_decoding=True)
    mask = np.asarray(pm[int(ch)], dtype=bool).copy()
    if not mask.any():
        return mask
    op_t = OperationType.BUILD_TOWER
    for x, y in np.argwhere(mask):
        x, y = int(x), int(y)
        if state.tower_at(x, y) is not None:
            mask[x, y] = False
            continue
        if not state.can_apply_operation(player, Operation(op_t, x, y), []):
            mask[x, y] = False
    return mask


def legal_cells_list(state, player: int, ch: int = BUILD_CH) -> list:
    """合法格的有序列表（`np.argwhere` 的 (x,y) 字典序）——规则臂的顺序兜底与日志用。"""
    m = legal_cells(state, player, ch)
    return [(int(x), int(y)) for x, y in np.argwhere(m)]


# ══════════════════════════════════════════════════════════════════════════
# ③ 落子执行 + 读数小工具（三臂共用）
# ══════════════════════════════════════════════════════════════════════════
def make_build_op(x: int, y: int):
    return _L._op(OP_BUILD, int(x), int(y))


def decide(state, player: int, choose_cell, ch: int = BUILD_CH) -> tuple[list, dict]:
    """**一个决策**（三臂共用这条路，`choose_cell` 是唯一变化点）。

    返回 `(ops, info)`；`ops == []` ⇒ HOLD（空 bundle）。`info` 只用于日志/统计。
    """
    player = int(player)
    fireable = build_fireable(state, player, ch)
    info = dict(round=int(state.round_index), player=player, gate=bool(fireable),
                fired=False, cell=None, reason="", coins=int(state.coins[player]),
                cost=build_cost(state, player), n_towers=int(state.tower_count(player)),
                n_legal=0)
    if not fireable:
        info["reason"] = "gate"
        return [], info
    cells = legal_cells(state, player, ch)
    info["n_legal"] = int(np.count_nonzero(cells))
    if info["n_legal"] == 0:
        # 门控开但没有合法格（理论上不该发生：类 0 的 fireable 就要求有空格）
        info["reason"] = "no_cell"
        return [], info
    cell = choose_cell(state, player, cells)
    if cell is None:
        info["reason"] = "no_cell"
        return [], info
    x, y = int(cell[0]), int(cell[1])
    if not (0 <= x < cells.shape[0] and 0 <= y < cells.shape[1] and cells[x, y]):
        # 选到非法格 ⇒ 共用的兜底：HOLD（调用方会把它记成 bad_cell 报警）
        info["reason"] = "illegal_cell"
        info["cell"] = (x, y)
        return [], info
    op = make_build_op(x, y)
    if not state.can_apply_operation(player, op, []):
        info["reason"] = "engine_reject"
        info["cell"] = (x, y)
        return [], info
    info.update(fired=True, cell=(x, y), reason="build")
    return [op], info


# ══════════════════════════════════════════════════════════════════════════
# ④ 对局循环 + 读数（三臂共用）
# ══════════════════════════════════════════════════════════════════════════
def _seat_stat() -> dict:
    return dict(builds=[], cells=[], gate_open=0, coins_spent=0, bad_cell=0,
                engine_reject=0, no_cell=0, dec_ms=[], n_dec=0,
                shadow_n=0, shadow_cmp=0, shadow_same=0, shadow_cells=[], shadow_ms=[])


def play_game(seed: int, a_seat: int, arm_a, arm_b, shadow: bool = True,
              ch: int = BUILD_CH, arm_stats: bool = False) -> dict:
    """一局：A = 挑战臂，B = 对照臂。`a_seat` = A 坐哪个座位。

    循环结构与 `lb_lightning_common.play_game` / `fast_arena.play_game` /
    `match_via_sdk.py` 的裁判一致：P0 决策 → P1 决策 → `advance_round`。

    `shadow=True`（默认）：**每个决策点**额外算一次「对面那个臂此刻会选哪一格」但**不落子**。
    这是本实验最关键诊断（「两臂在做同一件事吗」）的取样方式：两臂在同**一批真对局状态**
    上配对比较选格，而不是各走各的轨迹。代价 = 每个决策点多 1 次 `choose_cell`。

    `arm_stats=False`（默认）：行内容**逐字节不变**；`True` 时把「有 `snapshot()` 的臂」
    的每局统计塞进 `A/B` 包（`runs/.../rows.jsonl` 的 `A.arm_stats`）。
    模块臂（`rule`/`e3`/`inc`）没有 `snapshot` ⇒ **即使打开也不改变它们的行**。
    """
    import time

    from SDK.utils.constants import PLAYER_BASES
    from SDK.utils.geometry import hex_distance

    t0 = time.perf_counter()
    state = new_state(int(seed))
    a_seat = int(a_seat)
    arms = {a_seat: arm_a, 1 - a_seat: arm_b}
    st: dict[int, dict] = {0: _seat_stat(), 1: _seat_stat()}
    rounds = 0
    for rnd in range(1, MAX_ROUNDS + 1):
        if state.terminal:
            break
        rounds = rnd
        for player in (0, 1):
            if state.terminal:
                break
            d = st[player]
            t1 = time.perf_counter()
            ops, info = decide(state, player, arms[player].choose_cell, ch)
            d["dec_ms"].append((time.perf_counter() - t1) * 1000.0)
            d["n_dec"] += 1
            if info["gate"]:
                d["gate_open"] += 1
            if info["reason"] == "illegal_cell":
                d["bad_cell"] += 1
            elif info["reason"] == "engine_reject":
                d["engine_reject"] += 1
            elif info["reason"] == "no_cell":
                d["no_cell"] += 1
            # ── 影子：**对面那个臂在同一座位、同一状态**上会选哪一格（不落子、不改状态）
            #    ⚠️ 记在**本决策点所属座位**的桶里（`st[player]`）：因为选格是从**本座位视角**
            #    算出来的 ⇒ 到基地距离 / 座位归一都必须按本座位算，否则坐标会错一半。
            if shadow and info["gate"] and info["n_legal"] > 0:
                other = arms[1 - player]
                cells = legal_cells(state, player, ch)
                t2 = time.perf_counter()
                # 影子用「专门给影子用的选格口」：臂可以给一个**统计独立**的实例
                # （`lb_build_s1hp` 的 `shadow_cell`），这样它的 `snapshot()` 只含真决策。
                # 模块臂没有这个属性 ⇒ 仍走 `choose_cell`，行为逐字不变。
                oc_fn = getattr(other, "shadow_cell", None) or other.choose_cell
                try:
                    oc = oc_fn(state, player, cells)
                except Exception:                       # noqa: BLE001 —— 影子绝不能影响对局
                    oc = None
                d["shadow_ms"].append((time.perf_counter() - t2) * 1000.0)
                d["shadow_arm"] = str(other.NAME)
                if oc is not None:
                    ox, oy = int(oc[0]), int(oc[1])
                    if 0 <= ox < 19 and 0 <= oy < 19 and cells[ox, oy]:
                        d["shadow_n"] += 1
                        d["shadow_cells"].append([ox, oy])
                        if info["fired"]:
                            # 双方都给出了一格 ⇒ 可以配对比较（重合率的分母）
                            d["shadow_cmp"] += 1
                            if (ox, oy) == (int(info["cell"][0]), int(info["cell"][1])):
                                d["shadow_same"] += 1
            if info["fired"]:
                d["builds"].append(int(info["round"]))
                d["cells"].append([int(info["cell"][0]), int(info["cell"][1])])
                d["coins_spent"] += int(info["cost"])
            apply_ops(state, player, ops)
        if state.terminal:
            break
        state.advance_round()
    hp = (int(state.bases[0].hp), int(state.bases[1].hp))
    winner = None if state.winner is None else int(state.winner)

    def _pack(seat):
        d = st[seat]
        me, foe = PLAYER_BASES[seat], PLAYER_BASES[1 - seat]
        cells = d["cells"]
        ms = np.asarray(d["dec_ms"], dtype=np.float64) if d["dec_ms"] else np.zeros(1)
        sms = np.asarray(d["shadow_ms"], dtype=np.float64) if d["shadow_ms"] else np.zeros(1)
        scar = d["shadow_cells"]
        pack = dict(
            seat=int(seat), arm=arms[seat].NAME, coins_end=int(state.coins[seat]),
            builds=len(cells), build_rounds=d["builds"], cells=cells,
            gate_open=int(d["gate_open"]), coins_spent=int(d["coins_spent"]),
            n_dec=int(d["n_dec"]),
            dec_ms_sum=float(ms.sum()), dec_ms_p50=float(np.percentile(ms, 50)),
            dec_ms_p95=float(np.percentile(ms, 95)),
            towers_end=int(state.tower_count(seat)),
            dist_own=(float(np.mean([hex_distance(x, y, me[0], me[1]) for x, y in cells]))
                      if cells else 0.0),
            dist_foe=(float(np.mean([hex_distance(x, y, foe[0], foe[1]) for x, y in cells]))
                      if cells else 0.0),
            # 影子（**对面那个臂**在本座位决策点上的选格；`shadow_arm` = 它是谁）
            shadow_arm=str(d.get("shadow_arm") or ""),
            shadow_n=int(d["shadow_n"]), shadow_cmp=int(d["shadow_cmp"]),
            shadow_same=int(d["shadow_same"]), shadow_cells=scar,
            shadow_dist_own=(float(np.mean([hex_distance(x, y, me[0], me[1])
                                            for x, y in scar])) if scar else 0.0),
            shadow_dist_foe=(float(np.mean([hex_distance(x, y, foe[0], foe[1])
                                            for x, y in scar])) if scar else 0.0),
            shadow_ms_sum=float(sms.sum()), shadow_ms_n=int(len(d["shadow_ms"])),
            bad_cell=int(d["bad_cell"]), engine_reject=int(d["engine_reject"]),
            no_cell=int(d["no_cell"]),
        )
        if arm_stats:
            snap = getattr(arms[seat], "snapshot", None)
            if callable(snap):
                try:
                    pack["arm_stats"] = snap()
                except Exception as exc:                    # noqa: BLE001 —— 统计绝不能影响对局
                    pack["arm_stats"] = {"error": f"{type(exc).__name__}: {exc}"}
        return pack

    return dict(seed=int(seed), a_seat=a_seat, rounds=int(rounds),
                hp=[hp[0], hp[1]], winner=winner,
                margin_a=int(hp[a_seat] - hp[1 - a_seat]),
                win_a=bool(winner is not None and winner == a_seat),
                A=_pack(a_seat), B=_pack(1 - a_seat),
                ch=int(ch), ms=(time.perf_counter() - t0) * 1000.0)


# ══════════════════════════════════════════════════════════════════════════
# ⑤ selftest：证明「三臂只在格上不同」
# ══════════════════════════════════════════════════════════════════════════
_SHARED = ["decide", "build_fireable", "legal_cells", "legal_cells_list",
           "pick_best_cell", "make_build_op", "apply_ops", "play_game",
           "build_cost", "wilson_ci", "mean_ci", "play_game"]


def selftest(seeds=(41001, 41002), max_rounds: int = MAX_ROUNDS, ch: int = BUILD_CH) -> dict:
    """在**真对局的每个决策点**上验证三个臂的等价性/差异性。

    断言清单：
      1. 三个臂模块都没有覆盖共享内核的任何执行步骤（只实现 `choose_cell`/`scores`）；
      2. 三臂 `choose_cell` 的签名逐字相同，且都引用**同一个** `lb_build_common`；
      3. 每个决策点：`class_legal_mask(...,'fireable')[ch]` ≡ 「有空格∧不在EMP∧coins≥造价」；
      4. 每个决策点：三臂"建/不建"完全同步（同门控同成本 ⇒ 必然同步）；
      5. 每个决策点：三臂返回的格都在**同一个**合法格集合里，op 都是 11，
         且**只有 (x,y) 可能不同**；
      6. 至少存在一个决策点有臂选出**不同**的格（否则这个 A/B 没有自变量）。
      7. 每个落点 `can_apply_operation` 通过（`illegal_cell` / `engine_reject` 恒 0）。
    """
    import inspect

    import lb_build_e3 as e3_arm
    import lb_build_inc as inc_arm
    import lb_build_rule as rule_arm

    arms = (rule_arm, e3_arm, inc_arm)
    for mod in arms:
        for nm in _SHARED:
            assert not hasattr(mod, nm), (
                f"{mod.__name__} 覆盖了共享内核的 `{nm}` ⇒ 三臂就不再是单变量了")
        assert getattr(mod, "C", None) is not None, f"{mod.__name__} 没引用共享内核"
    assert rule_arm.C is e3_arm.C is inc_arm.C, "三臂引用了不同的共享内核模块"
    for mod in arms[1:]:
        assert inspect.signature(mod.choose_cell) == inspect.signature(rule_arm.choose_cell), \
            f"{mod.__name__} 的 choose_cell 签名与 rule 不一致"

    tot = dict(decisions=0, gate_open=0, all_fired=0, cells_diff=0, cells_same=0,
               fire_mismatch=0, gate_vs_cheap_mismatch=0, op_type_mismatch=0,
               illegal_cell=0, engine_reject=0, no_cell=0, n_legal_max=0, rounds=[])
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
                # ── 3. 门控口径：fireable ⟺ 有合法格 ∧ 买得起
                cells = legal_cells(state, player, ch)
                tot["n_legal_max"] = max(tot["n_legal_max"], int(np.count_nonzero(cells)))
                cheap = bool(np.count_nonzero(cells) > 0)
                if build_fireable(state, player, ch) != cheap:
                    tot["gate_vs_cheap_mismatch"] += 1
                # ── 三个臂在**同一局面**上各自决策
                outs = [(mod, decide(state, player, mod.choose_cell, ch)) for mod in arms]
                gates = {m.NAME: i["gate"] for m, (_, i) in outs}
                if len(set(gates.values())) != 1:
                    tot["gate_vs_cheap_mismatch"] += 1
                if all(gates.values()):
                    tot["gate_open"] += 1
                fires = [i["fired"] for _, (_, i) in outs]
                if len(set(fires)) != 1:
                    tot["fire_mismatch"] += 1
                for _, (_, i) in outs:
                    if i["reason"] == "illegal_cell":
                        tot["illegal_cell"] += 1
                    if i["reason"] == "engine_reject":
                        tot["engine_reject"] += 1
                    if i["reason"] == "no_cell":
                        tot["no_cell"] += 1
                if all(fires):
                    tot["all_fired"] += 1
                    flat = {(int(x), int(y)) for x, y in zip(*np.nonzero(cells))}
                    chosen = set()
                    for mod, (ops, info) in outs:
                        c = tuple(info["cell"])
                        assert c in flat, f"{mod.NAME} 选出非法格 {c}"
                        assert len(ops) == 1, f"{mod.NAME} 应只出 1 个 op"
                        assert int(ops[0].op_type) == OP_BUILD, \
                            f"{mod.NAME} 出的不是建塔（{int(ops[0].op_type)}）"
                        assert (int(ops[0].arg0), int(ops[0].arg1)) == c
                        chosen.add(c)
                    if len(chosen) == 1:
                        tot["cells_same"] += 1
                    else:
                        tot["cells_diff"] += 1
                    tot["op_type_mismatch"] += 0
                # 用规则臂推进这局（selftest 只为遍历多样局面）
                apply_ops(state, player, outs[0][1][0])
            if state.terminal:
                break
            state.advance_round()
        tot["rounds"].append(int(n_rounds))

    assert tot["gate_vs_cheap_mismatch"] == 0, (
        f"`class_legal_mask(...,'fireable')[{ch}]` 与「合法格非空」不等价"
        f"（{tot['gate_vs_cheap_mismatch']} 次）")
    assert tot["fire_mismatch"] == 0, (
        f"三臂在同局面上一个建一个不建（{tot['fire_mismatch']} 次）⇒ 门控路径分叉，必须修")
    assert tot["illegal_cell"] == 0, "有臂选出非法格"
    assert tot["engine_reject"] == 0, "引擎拒收落子"
    assert tot["no_cell"] == 0, "门控开但没有合法格（门控与合法格口径不自洽）"
    assert tot["all_fired"] > 0, "整局都没建过塔 ⇒ selftest 没覆盖到任何决策差异"
    assert tot["cells_diff"] > 0, "三臂在整局里**从未**选出不同的格 ⇒ 这个 A/B 没有自变量"
    return tot


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), ensure_ascii=False, indent=1))
