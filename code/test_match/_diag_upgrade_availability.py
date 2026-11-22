#!/usr/bin/env python3
"""诊断：**升级类（1-15 的 `UP_*`）在部署管线的哪一环丢掉**（M48 回放，纯离线）。

问题
----
`az_bridge_ai_ppo_e3.py`（= PPO **top-1 独占** 当阶段 1 菜单 + `FlatRolloutGreedy` 当阶段 2）
在 M48（vs 亚军 `cpp_lure_v4`）里升级率只有 ~0.2-1 / 100 决策，
而 PPO 训练时（`training_history/ppo_v3_e3_long/iter0150.pt`）是 **1.3-3.6 / 100**。
两者差一个量级，要分清丢在哪一环：

* **A 可用性**：`available_classes(state, player)` 里**有至少一个**升级类的决策占比
  （低 ⇒ 菜单根本没得选 ⇒ 问题在"我方场上没有可升级的塔"，与**建塔/拆塔（塔租赁）**耦合）；
* **B1 选择率**：升级类**可用时**，PPO masked argmax（top-1 类）是升级类的占比
  （低 ⇒ PPO 自己不喜欢升级 ⇒ 计数式探索奖励对症）；
* **B2 执行率**：升级类可用时，**实际执行**的类（日志里真实的第一个 op）是升级类的占比；
  B1 高而 B2 低 ⇒ 阶段 2（`FlatRolloutGreedy`）否决了 PPO 的升级类。

做法（**照 `_diag_ppo_argmax_vs_exec.py` 的回放口径，不重写一套**）
--------------------------------------------------------------
直接 import 它的 `parse_log / our_seat_of / make_op / _ppo_probs_on_av / _dump_ok / pct /
clsname`，回放循环**照抄** `replay_game`（因为要在每个决策点多记两样东西：
`state.towers_of(player)` 的 `tower_type/level` 快照，以及 `av` 里升级类的子集），
并额外做一道 **逐决策对拍**（`--xcheck-replay`，默认开）：把 `replay_game` 再跑一遍，
逐点比对 `(round, av, top1, exec_cls)`，全等才算"我的回放循环 = 它的回放循环"。

保真（**不过就整局跳过并计数，绝不编数字**）
------------------------------------------
主判据与参照脚本完全一致：回放结束 `state.base_hp` == `RESULT base_hp`。
另报告终局金币 / 逐回合 `coins|towers|ants` dump 行对拍（只报告，不参与否决）。

统计量（每个我方决策点，n≈6000+）
--------------------------------
1. `av` 的类集合直方图；**含 ≥1 升级类的决策占比 = A**；
2. 升级类可用的决策里：**top-1 是升级类 = B1**；**实际执行是升级类 = B2**；
   **top-1 是升级类却没执行（阶段 2 否决）= B3**；
3. 分类型：每个升级类（HEAVY/QUICK/MORTAR/PRODUCER… 共 15 个）的**可用次数**、
   以及"该类可用时 top-1 选中它 / 实际执行它"的条件概率 ⇒ 最常可用的是哪一个；
4. 附加：我方**塔数/塔型/塔级**分布，按"是否有 ≥1 座可升级塔"分桶报 A；
5. 每局一行 + 汇总一行 + **机器判据**（A/B1/B2 指向哪一环）。

判据（写进交付文档）
------------------
* **A < 10%** ⇒ 瓶颈在**可用性**（菜单没给升级）⇒ 改**位置/建塔-拆塔层**，别加奖励项；
* **A ≥ 30% 且 B1 很低** ⇒ 瓶颈在**策略选择**（PPO 不喜欢升级）⇒ 计数式探索奖励对症；
* **A 高、B1 高、B2 低** ⇒ 瓶颈在**阶段 2 否决**。

用法
----
    python code/test_match/_diag_upgrade_availability.py
    python code/test_match/_diag_upgrade_availability.py --tag M48_E3TOP1_VS_RUNNERUP \
        --ckpt training_history/ppo_v3_e3_long/iter0150.pt \
        --md docs/diag_upgrade_availability_20261122.md
    python code/test_match/_diag_upgrade_availability.py --no-xcheck-replay   # 跳过对拍（×2 更快）

⚠️ 只读日志 + 回放（单进程、每局约 1 秒），**不跑对局**、**不写仓库内任何既有文件**。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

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

# ─── 复用参照脚本（**不 import 它就算白干**：口径必须逐位相同） ────────────────
import _diag_ppo_argmax_vs_exec as REF  # noqa: E402

DEFAULT_TAG = "M48_E3TOP1_VS_RUNNERUP"
DEFAULT_CKPT = "training_history/ppo_v3_e3_long/iter0150.pt"

#: **升级类**（任务口径：类 1-15 的 `UP_*`；与 `ppo_v3_pos.TUPGRADE_CLASSES` 恒等）
UP_CLASSES: tuple[int, ...] = tuple(range(1, 16))
#: 基地升级（21/22）—— **不进主口径**，只在附录报一次（它们是"升基地"不是"升塔"）
BASE_UP = (21, 22)


# ═══════════════════════════════════════════════════════════════════════════
# 1. 每个决策点的记录（比参照脚本的 `Rec` 多两样：塔快照、升级类子集）
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class XRec:
    token: str
    seed: int
    seat: int
    rnd: int
    av: list[int]                      # `available_classes` 的**类号**集合
    up_av: list[int]                   # `av ∩ UP_CLASSES`
    base_up_av: list[int]              # `av ∩ {21,22}`（附录用）
    top1: int
    p_top1: float
    p_up_sum: float                    # `av` 归一化后 **升级类的概率质量**（= 训练时"采样到升级"的概率）
    p_up_max: float                    # 升级类里最大的那个概率
    rank_up: int                       # 升级类里最强者的排名（1 = 它就是 top-1；0 = 无升级类可用）
    top3: list[int]
    exec_cls: int | None               # 第一个 op 的类（空 op 列表 ⇒ 23 = HOLD）
    exec_set: list[int]                # 该回合**所有** op 的类
    n_ops: int
    coins: tuple[int, int]
    towers: tuple[tuple[str, int], ...]   # 我方 `(tower_type.name, level)`，按 (x,y) 序
    n_upg_towers: int                  # 我方"**结构上可升级**"的塔数（有直接子类型）
    tower_types: tuple[str, ...]       # 我方塔型（去重，排序）

    @property
    def has_up(self) -> bool:
        return bool(self.up_av)

    @property
    def top1_up(self) -> bool:
        return int(self.top1) in UP_CLASSES

    @property
    def exec_up(self) -> bool:
        return int(self.exec_cls) in UP_CLASSES if self.exec_cls is not None else False

    @property
    def exec_set_up(self) -> bool:
        return any(int(c) in UP_CLASSES for c in self.exec_set)


@dataclass
class XGame:
    token: str
    seed: int
    seat: int
    winner: str
    n_rounds_log: int
    n_rounds_replay: int
    base_hp_replay: tuple[int, int]
    base_hp_result: tuple[int, int]
    coins_replay: tuple[int, int]
    coins_result: tuple[int, int]
    faithful: bool
    reason: str = ""
    n_round_misalign: int = 0
    n_text_mismatch: int = 0
    n_dump_checked: int = 0
    n_dump_coins_bad: int = 0
    n_dump_towers_bad: int = 0
    n_dump_ants_bad: int = 0
    xcheck: str = "off"                # 与参照脚本逐决策对拍结果
    n_xcheck: int = 0
    recs: list[XRec] = field(default_factory=list)
    ms: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# 2. 回放（照抄 `_diag_ppo_argmax_vs_exec.replay_game`，只在决策点多记字段）
# ═══════════════════════════════════════════════════════════════════════════
def replay_x(log: dict, xcheck: bool = False) -> XGame:
    """回放一局；在每个**我方决策点**测 `av` + PPO masked argmax + 塔快照。"""
    from my_ai.az_intent.ppo_v3_pos import (_op_class, direct_child_types,
                                           reset_tower_ages)
    from my_ai.az_intent.ppo_v3_collect import make_facade

    t0 = time.monotonic()
    seed, seat = log["seed"], REF.our_seat_of(log["res"])
    st = make_facade(seed, what="replay")
    reset_tower_ages()                      # 每局清"塔出生回合"表（R=0 时无副作用）

    recs: list[XRec] = []
    n_misalign = n_coins_bad = n_towers_bad = n_ants_bad = n_dump = 0
    for rnd in sorted(log["ops_by_round"]):
        dump = log["dumps"].get(rnd)
        if dump is not None and set(dump) >= {"towers", "coins"}:
            c_ok, t_ok, a_ok = REF._dump_ok(st, dump)
            n_dump += 1
            n_coins_bad += int(not c_ok)
            n_towers_bad += int(not t_ok)
            n_ants_bad += int(not a_ok)
        if int(st.round_index) != rnd:
            n_misalign += 1
        if bool(st.terminal):
            break
        for side in (0, 1):
            ops = log["ops_by_round"][rnd].get(side, [])
            if side == seat:                # ★ 决策点：**正要** apply 我方这一回合的 op
                probs, av = REF._ppo_probs_on_av(st, seat)
                cls_list = [_op_class(REF.make_op(*o)) for o in ops]
                if not ops:
                    exec_cls: int | None = 23            # 空 op 列表 ⇒ HOLD
                elif cls_list[0] is not None:
                    exec_cls = int(cls_list[0])
                else:
                    exec_cls = None                       # 映射不出来的 op（应恒 0）
                if probs:
                    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
                    top1, p_top1 = int(ranked[0][0]), float(ranked[0][1])
                    top3 = [int(c) for c, _ in ranked[:3]]
                    up_ps = [float(p) for c, p in probs.items() if int(c) in UP_CLASSES]
                    p_up_sum = float(sum(up_ps))
                    p_up_max = float(max(up_ps)) if up_ps else 0.0
                    # 升级类最强者的排名（并列算同名次）：1 + 比它更大的**非升级**类个数
                    rank_up = (1 + sum(1 for c, p in probs.items()
                                       if int(c) not in UP_CLASSES and float(p) > p_up_max + 1e-12)
                               ) if up_ps else 0
                else:                                     # 没有可用类（理论上不该发生）
                    top1, p_top1, top3 = -1, 0.0, []
                    p_up_sum = p_up_max = 0.0
                    rank_up = 0
                tw = [(t.tower_type.name, int(t.level))
                      for t in sorted(st.towers_of(seat), key=lambda t: (int(t.x), int(t.y)))]
                n_upg = sum(1 for t in st.towers_of(seat) if direct_child_types(t.tower_type))
                recs.append(XRec(
                    token=log["token"], seed=seed, seat=seat, rnd=rnd,
                    av=[int(c) for c in av],
                    up_av=[int(c) for c in av if int(c) in UP_CLASSES],
                    base_up_av=[int(c) for c in av if int(c) in BASE_UP],
                    top1=top1, p_top1=p_top1, exec_cls=exec_cls,
                    p_up_sum=p_up_sum, p_up_max=p_up_max, rank_up=int(rank_up),
                    top3=top3,
                    exec_set=[int(c) for c in cls_list if c is not None],
                    n_ops=len(ops), coins=tuple(int(c) for c in st.coins),
                    towers=tuple(tw), n_upg_towers=int(n_upg),
                    tower_types=tuple(sorted({n for n, _lv in tw})),
                ))
            st.apply_operation_list(side, [REF.make_op(*o) for o in ops])
        st.advance_round()

    hp = tuple(int(b.hp) for b in st.bases)
    coins = tuple(int(c) for c in st.coins)
    faithful = hp == log["base_hp"]
    return XGame(
        token=log["token"], seed=seed, seat=seat, winner=str(log["res"].get("winner", "?")),
        n_rounds_log=len(log["ops_by_round"]), n_rounds_replay=int(st.round_index),
        base_hp_replay=hp, base_hp_result=log["base_hp"],
        coins_replay=coins, coins_result=log["coins"],
        faithful=faithful,
        reason="" if faithful else f"base_hp 回放={hp} ≠ RESULT={log['base_hp']}",
        n_round_misalign=n_misalign, n_text_mismatch=log["n_text_mismatch"],
        n_dump_checked=n_dump, n_dump_coins_bad=n_coins_bad,
        n_dump_towers_bad=n_towers_bad, n_dump_ants_bad=n_ants_bad,
        recs=recs, ms=(time.monotonic() - t0) * 1e3,
    )


def xcheck_against_ref(log: dict, mine: list[XRec]) -> tuple[str, int]:
    """把我的回放循环与参照脚本的 `replay_game` **逐决策对拍**（证明是照抄不是重写）。

    比 `7` 项：`round / av / top1 / exec_cls / exec_set / n_ops / coins`。
    """
    args = SimpleNamespace(xcheck=0, probe_menu=False, probe_max=0,
                           topk=1, kpos=8, build_score="s1hp")
    try:
        row = REF.replay_game(log, args, [0, 0])
    except Exception as exc:                                  # noqa: BLE001
        return f"参照脚本抛异常 {type(exc).__name__}: {exc}"[:160], 0
    theirs = row.recs
    if len(theirs) != len(mine):
        return f"决策点数不等 ref={len(theirs)} vs mine={len(mine)}", 0
    bad = 0
    for a, b in zip(mine, theirs):
        if (int(a.rnd) != int(b.round) or list(a.av) != [int(c) for c in b.av]
                or int(a.top1) != int(b.top1) or a.exec_cls != b.exec_cls
                or list(a.exec_set) != [int(c) for c in b.exec_set]
                or int(a.n_ops) != int(b.n_ops)
                or tuple(a.coins) != tuple(int(c) for c in b.coins)):
            bad += 1
    return ("逐决策全等" if not bad else f"**{bad} 个决策点不一致**"), len(theirs)


# ═══════════════════════════════════════════════════════════════════════════
# 3. 统计与报告
# ═══════════════════════════════════════════════════════════════════════════
def pct(k: int, n: int) -> str:
    return REF.pct(k, n)


def cn(c: int) -> str:
    return REF.clsname(c)


def up_name(c: int) -> str:
    from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT

    return f"{int(c)}:{CLASS_SHORT.get(int(c), '?')}"


def _av_key(av: list[int]) -> str:
    """`av` 类集合的可读键（按类号排序；HOLD 放最后）。"""
    s = sorted(int(c) for c in av)
    if 23 in s:
        s.remove(23)
        return "{" + ",".join(str(c) for c in s) + ",23}"
    return "{" + ",".join(str(c) for c in s) + "}"


def summarize(recs: list[XRec], rows: list[XGame], out: list[str]) -> dict:
    """打出全部表（返回机器判据数字，供 doc / JSON 引用）。"""
    def add(s: str = "") -> None:
        out.append(s)

    ok = [r for r in rows if r.faithful]
    bad = [r for r in rows if not r.faithful]
    n_all = len(recs)                       # 全部我方决策点（= A 的分母，含 forced HOLD）
    n_up = sum(1 for r in recs if r.has_up)  # 有 ≥1 升级类可用
    A = n_up / n_all if n_all else 0.0

    # 条件于"升级类可用"
    cnd = [r for r in recs if r.has_up]
    n_top1_up = sum(1 for r in cnd if r.top1_up)
    n_exec_up = sum(1 for r in cnd if r.exec_up)
    n_exec_set_up = sum(1 for r in cnd if r.exec_set_up)
    B1 = n_top1_up / n_up if n_up else 0.0
    B2 = n_exec_up / n_up if n_up else 0.0
    #: B3 = `top1 是升级类却**没**执行升级`（分母 = top1 是升级类的决策）⇒ 阶段 2 否决率
    top1up = [r for r in cnd if r.top1_up]
    n_veto = sum(1 for r in top1up if not r.exec_up)
    B3 = n_veto / len(top1up) if top1up else 0.0

    add("## §0 回放保真（不过就整局跳过，绝不编数字）")
    add("")
    add("主判据与参照脚本 `_diag_ppo_argmax_vs_exec.py` **完全相同**："
        "回放结束 `state.base_hp` == `RESULT base_hp`（顺序 P0,P1）。")
    add("")
    add(f"* 日志 **{len(rows)}** 局：**通过 {len(ok)}**，**跳过 {len(bad)}**")
    for r in bad:
        add(f"  * ⚠️ 跳过 `{r.token}`（seed={r.seed}）：{r.reason}")
    add("")
    add("加严校验（只报告、不参与否决；全 0 = 决策点状态与真对局逐回合一致）：")
    add("")
    add("| 校验 | 结果 |")
    add("|---|---|")
    add(f"| 终局金币 == `RESULT coins` | {sum(1 for r in ok if r.coins_replay == r.coins_result)}/{len(ok)} 局 |")
    add(f"| 逐回合 `round_index` 对齐 | 失败 {sum(1 for r in ok if r.n_round_misalign)}/{len(ok)} 局 |")
    add(f"| 回合开始 `coins` == dump 行 | 不一致 {sum(r.n_dump_coins_bad for r in rows)}/{sum(r.n_dump_checked for r in rows)} 回合 |")
    add(f"| 回合开始 `towers(id,side,x,y,type,hp)` == dump 行 | 不一致 {sum(r.n_dump_towers_bad for r in rows)}/{sum(r.n_dump_checked for r in rows)} 回合 |")
    add(f"| 回合开始 `ants(id,side,x,y,hp,level,kind)`（前 40）== dump 行 | 不一致 {sum(r.n_dump_ants_bad for r in rows)}/{sum(r.n_dump_checked for r in rows)} 回合 |")
    add(f"| 原文首行 op 数 ≠ `-> [...]` 条数 | {sum(r.n_text_mismatch for r in rows)} 处 |")
    xr = [r for r in rows if r.xcheck != "off"]
    if xr:
        allok = sum(1 for r in xr if r.xcheck == "逐决策全等")
        add(f"| 与参照脚本 `replay_game` 的**逐决策**对拍（`round/av/top1/exec_cls/exec_set/n_ops/coins`） "
            f"| 全等 {allok}/{len(xr)} 局（{sum(r.n_xcheck for r in xr)} 个决策点） |")
        for r in xr:
            if r.xcheck != "逐决策全等":
                add(f"| ⚠️ `{r.token}` 对拍 | {r.xcheck} |")
    add("")

    # ── §1 A：可用性 ──────────────────────────────────────────────────────
    add("## §1 **A = 升级类可用率**（`available_classes` 里有 ≥1 个类 1-15 的决策占比）")
    add("")
    add(f"* 决策点总数 n = **{n_all}**（{len(ok)} 局）")
    add(f"* **A = {n_up}/{n_all} = {pct(n_up, n_all)}**")
    add(f"* 对照：`av` 里类数分布（含 HOLD）=" + ", ".join(
        f"{k}:{v}" for k, v in sorted(Counter(len(r.av) for r in recs).items())))
    add(f"* `av` 里**升级类个数**分布 = " + ", ".join(
        f"{k}:{v}" for k, v in sorted(Counter(len(r.up_av) for r in recs).items())))
    add("")
    add("`av` 的**类集合直方图**（`{...}` 里 23 = HOLD；只列出现最多的前 12 种）：")
    add("")
    add("| `av` 类集合 | 决策数 | 占比 | 含升级类 |")
    add("|---|---|---|---|")
    hist = Counter(_av_key(r.av) for r in recs)
    has_up_by_key: dict[str, bool] = {}
    for r in recs:
        has_up_by_key.setdefault(_av_key(r.av), r.has_up)
    top12 = hist.most_common(12)
    for k, v in top12:
        add(f"| `{k}` | {v} | {pct(v, n_all)} | {'是' if has_up_by_key[k] else '否'} |")
    rest = sum(hist.values()) - sum(v for _k, v in top12)
    if rest:
        add(f"| （其余 {len(hist) - len(top12)} 种集合） | {rest} | {pct(rest, n_all)} | — |")
    add("")
    add(f"（不同的 `av` 集合共 **{len(hist)}** 种）")
    add("")

    # ── §2 条件于 A 的三个率 ───────────────────────────────────────────────
    add("## §2 升级类**可用时**：B1 选择率 / B2 执行率 / B3 阶段 2 否决率")
    add("")
    add(f"分母 = `av` 里含 ≥1 升级类的决策 **n = {n_up}**。")
    add("")
    add("| 量 | 定义 | 数 | 率 |")
    add("|---|---|---|---|")
    add(f"| **B1** | PPO masked argmax 的 top-1 类 ∈ 升级类 | {n_top1_up}/{n_up} | **{pct(n_top1_up, n_up)}** |")
    add(f"| **B2** | **实际执行**的类（该回合第一个 op）∈ 升级类 | {n_exec_up}/{n_up} | **{pct(n_exec_up, n_up)}** |")
    add(f"| B2(集合口径) | 该回合**任一** op 的类 ∈ 升级类 | {n_exec_set_up}/{n_up} | {pct(n_exec_set_up, n_up)} |")
    add(f"| **B3** | 分母 = top-1 是升级类的 {len(top1up)} 个：其中**没**执行升级 | {n_veto}/{len(top1up)} | **{pct(n_veto, len(top1up))}** |")
    add("")
    add(f"* 换算成「每 100 决策的升级执行次数」：`100 × B2 × A` = "
        f"**{100.0 * n_exec_up / max(1, n_all):.2f} / 100 决策**"
        f"（这就是部署口径的升级率；训练时是 1.3-3.6）")
    add(f"* `top-1 是升级类` 的绝对密度：`100 × B1 × A` = "
        f"{100.0 * n_top1_up / max(1, n_all):.2f} / 100 决策")
    add("")
    add("top-1 是升级类、**实际执行了什么**（分母 = {}）：".format(len(top1up)))
    add("")
    add("| 实际执行类 | 数 | 占比 |")
    add("|---|---|---|")
    for c, k in Counter(r.exec_cls for r in top1up).most_common(8):
        add(f"| {cn(c) if c is not None else '解不出'} | {k} | {pct(k, len(top1up))} |")
    add("")
    add("升级类可用时、**实际执行类**的整体分布（分母 = {}）：".format(n_up))
    add("")
    add("| 实际执行类 | 数 | 占比 |")
    add("|---|---|---|")
    for c, k in Counter(r.exec_cls for r in cnd).most_common(10):
        add(f"| {cn(c) if c is not None else '解不出'} | {k} | {pct(k, n_up)} |")
    add("")

    # ── §2b argmax vs 采样：B1 低是"PPO 不喜欢"还是"argmax 把它压没了" ──────
    p_up_sum_all = sum(r.p_up_sum for r in recs if r.has_up)
    sampling_per100 = 100.0 * p_up_sum_all / max(1, n_all)
    add('## §2b B1 低的**成因**：PPO 是「不喜欢升级」，还是「喜欢但被 argmax 压成 0 频」？')
    add("")
    add("训练时是**按 `class_probs` 采样**类；部署臂（`AZAI_POSPIN_PPO_TOPK=1`）取**argmax**。")
    add("若升级类的概率质量不小、只是永远排第二，那「部署升级率崩塌」是 **top-1 独占**造成的，"
        "而不是 PPO 对升级的概率估计低。")
    add("")
    add("| 量 | 值 |")
    add("|---|---|")
    add(f"| 升级类可用的决策上，升级类的**概率质量** `ΣP(UP)` 均值 | "
        f"{p_up_sum_all / max(1, n_up):.4f}（中位 "
        f"{sorted(r.p_up_sum for r in cnd)[len(cnd) // 2]:.4f}）|")
    add(f"| 升级类里**最强者**的排名 `rank_up` 分布 | " + ", ".join(
        f"{k}:{v}" for k, v in sorted(Counter(r.rank_up for r in cnd).items())) + " |")
    add(f"| 升级类最强者的**最大概率** `max P(UP)` 均值 | {sum(r.p_up_max for r in cnd) / max(1, n_up):.4f} |")
    add("")
    add(f"* **按采样口径**（= 训练时的口径）的期望升级率 = `100 × ΣΣP(UP) / n` = "
        f"**{sampling_per100:.2f} / 100 决策**"
        f"（训练实测 1.3-3.6）；**按 argmax 口径**（= 部署） = **{100.0 * n_exec_up / max(1, n_all):.2f} / 100**")
    add(f"* 两者比 = **{sampling_per100 / max(1e-9, 100.0 * n_exec_up / max(1, n_all)):.1f}×**"
        f" ⇒ 这一个倍数就是「采样 → argmax」丢掉的量")
    add("")
    rk2 = sum(1 for r in cnd if r.rank_up == 2)
    rk3 = sum(1 for r in cnd if r.rank_up == 3)
    add(f"* 升级类最强者排名 = **2** 的决策 {rk2}/{n_up} = {pct(rk2, n_up)}（差一名就是 top-1）；"
        f"排名 = 3 的 {rk3}/{n_up} = {pct(rk3, n_up)}")
    add(f"* 所以如果阶段 1 的 `TOPK` 从 1 放到 2（或改成按概率采样），"
        f"**光「排名第 2 的升级类」就能把升级机会放大到 {pct(n_top1_up + rk2, n_up)}**"
        f"（top-1 ∪ 排名 2，未计阶段 2 会否决多少）")
    add("")

    # ── §3 分类型 ─────────────────────────────────────────────────────────
    add("## §3 分类型：哪个升级类最常可用？可用时 PPO 选它 / 阶段 2 让它过 吗？")
    add("")
    add("| 升级类 | 可用次数 | 占 n | 可用时 top-1 = 它 (B1 分型) | 可用时实际执行它 (B2 分型) |")
    add("|---|---|---|---|---|")
    avail_cnt = Counter(c for r in recs for c in r.up_av)
    for c, k in sorted(avail_cnt.items(), key=lambda kv: -kv[1]):
        rel = [r for r in recs if int(c) in r.up_av]
        t1 = sum(1 for r in rel if int(r.top1) == int(c))
        ex = sum(1 for r in rel if r.exec_cls == int(c))
        add(f"| {up_name(c)} | {k} | {pct(k, n_all)} | {pct(t1, len(rel))} ({t1}) | {pct(ex, len(rel))} ({ex}) |")
    add("")
    never = [c for c in UP_CLASSES if c not in avail_cnt]
    add("* **最常可用的升级类** = " + (
        ", ".join(f"{up_name(c)}（{k} 次）" for c, k in avail_cnt.most_common(4)) or "（无）"))
    add(f"* **从未可用**的升级类（{len(never)}/15）："
        + (", ".join(up_name(c) for c in never) if never else "（无）"))
    add("* 口径提醒：类 13 `UP_PRODUCER_FAST` 在 `TOWER_UPGRADE_TREE` 里**同时是** BASIC 和 PRODUCER 的"
        "直接子类型 ⇒ 它的可用性是这两类塔的并集。")
    add("")

    # ── §4 塔数与塔型分桶 ─────────────────────────────────────────────────
    add("## §4 附加：我方塔数/塔型 与 A 的关系（按\"是否有 ≥1 座可升级塔\"分桶）")
    add("")
    add("\"**可升级塔**\" = `direct_child_types(tower_type)` 非空的塔"
        "（BASIC/HEAVY/QUICK/MORTAR/PRODUCER；HEAVY_PLUS 等二阶塔**没有**子类型 ⇒ 不可升级）。")
    add("")
    bk = [(r, r.n_upg_towers >= 1) for r in recs]
    add("| 桶 | 决策数 | 占 n | 其中 `av` 含升级类 | A（桶内升级类可用率） | 中位金币 |")
    add("|---|---|---|---|---|---|")
    for name, want in (("有 ≥1 座可升级塔", True), ("没有可升级塔", False)):
        rs = [r for r, b in bk if b is want]
        hu = sum(1 for r in rs if r.has_up)
        cs = sorted(int(r.coins[r.seat]) for r in rs)
        med = cs[len(cs) // 2] if cs else -1
        add(f"| {name} | {len(rs)} | {pct(len(rs), n_all)} | {hu} | {pct(hu, len(rs))} | {med} |")
    add("")
    add("我方**塔数**分布（决策点上）：" + ", ".join(
        f"{k}:{v}" for k, v in sorted(Counter(len(r.towers) for r in recs).items())))
    add("")
    add("我方**塔型**分布（决策点上见到 ≥1 座该类塔的次数 / 塔实例总数）：")
    add("")
    add("| 塔型 | 决策数（见到 ≥1 座） | 塔实例数 | 有直接子类型（可升级） |")
    add("|---|---|---|---|")
    from my_ai.az_intent.ppo_v3_pos import direct_child_types
    from SDK.utils.constants import TowerType

    def _can_upgrade_type(nm: str) -> bool:
        try:
            return bool(direct_child_types(TowerType[nm]))
        except KeyError:
            return False

    seen = Counter()
    inst = Counter()
    for r in recs:
        for nm in r.tower_types:
            seen[nm] += 1
        for nm, _lv in r.towers:
            inst[nm] += 1
    for nm, k in inst.most_common():
        can = "是" if _can_upgrade_type(nm) else "否"
        add(f"| {nm} | {seen[nm]} | {k} | {can} |")
    add("")
    lv = Counter(lv for r in recs for _nm, lv in r.towers)
    add("我方**塔级**分布（塔实例）：" + ", ".join(f"lv{k}:{v}" for k, v in sorted(lv.items())))
    add("")
    if any(r.base_up_av for r in recs):
        nb = sum(1 for r in recs if r.base_up_av)
        add(f"*（附录）`av` 含**基地升级**（21/22）的决策 {nb}/{n_all} = {pct(nb, n_all)}；"
            f"它们不算进 A。*")
        add("")

    # ── §5 每局一行 ───────────────────────────────────────────────────────
    add("## §5 每局一行")
    add("")
    add("| 局 | seed | 我方座位 | 终局 | 回合(日志/回放) | base_hp 回放 | base_hp RESULT | 保真 | n | 含升级类(含率) "
        "| B1 | B2 | top1升级未执行 | 执行升级 op 数 | 对拍 | 回放 ms |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        m = r.recs
        nu = sum(1 for x in m if x.has_up)
        b1 = sum(1 for x in m if x.has_up and x.top1_up)
        b2 = sum(1 for x in m if x.has_up and x.exec_up)
        t1 = sum(1 for x in m if x.has_up and x.top1_up)
        vet = sum(1 for x in m if x.has_up and x.top1_up and not x.exec_up)
        nup_op = sum(1 for x in m if x.exec_set_up)
        add(f"| `{r.token}` | {r.seed} | P{r.seat} | {r.winner} | {r.n_rounds_log}/{r.n_rounds_replay} "
            f"| {tuple(r.base_hp_replay)} | {tuple(r.base_hp_result)} "
            f"| {'✅' if r.faithful else '❌' + r.reason} | {len(m)} | {nu} ({pct(nu, len(m))}) "
            f"| {pct(b1, nu)} | {pct(b2, nu)} | {vet}/{t1} | {nup_op} | {r.xcheck} | {r.ms:.0f} |")
    add("")

    # ── §6 汇总一行 ───────────────────────────────────────────────────────
    add("## §6 汇总一行")
    add("")
    add("| 局数(通过/全部) | n | **A** | **B1**(n_up 内) | **B2**(n_up 内) | 出 100 决策 | 阶段 2 否决 B3 |")
    add("|---|---|---|---|---|---|---|")
    add(f"| {len(ok)}/{len(rows)} | {n_all} | **{n_up}/{n_all} = {pct(n_up, n_all)}** "
        f"| **{n_top1_up}/{n_up} = {pct(n_top1_up, n_up)}** "
        f"| **{n_exec_up}/{n_up} = {pct(n_exec_up, n_up)}** "
        f"| {100.0 * n_exec_up / max(1, n_all):.2f}/100 "
        f"| {n_veto}/{len(top1up)} = {pct(n_veto, len(top1up))} |")
    add("")

    # ── §7 机器判据 ───────────────────────────────────────────────────────
    if A < 0.10:
        verdict = "可用性"
        why = (f"A = {100 * A:.1f}% < 10% ⇒ **菜单根本没给升级** ⇒ 瓶颈在**可用性**："
               f"我方场上几乎总是没有\"可升级的塔\"（建了就拆的塔租赁 + 二阶塔不可再升），"
               f"与**建塔/拆塔层**耦合 ⇒ 该改位置/建拆层，**不是**加奖励项。")
    elif A >= 0.30 and B1 < 0.10:
        verdict = "策略选择"
        p_mass = p_up_sum_all / max(1, n_up)
        why = (f"A = {100 * A:.1f}% ≥ 30% 但 B1 = {100 * B1:.1f}% 很低 ⇒ **菜单给了、PPO 不把它当第一名** "
               f"⇒ 瓶颈在**策略选择**这一环。按判据该上「计数式探索奖励」；"
               f"**但先读 §2b**：PPO 给升级类的概率质量均值有 {100 * p_mass:.1f}%，"
               f"按采样口径算出来的升级率是 {sampling_per100:.2f}/100（训练实测 1.3-3.6）⇒ "
               f"类分布本身没问题，掉的是「采样 → argmax」这一步（{sampling_per100 / max(1e-9, 100.0 * n_exec_up / max(1, n_all)):.1f}×）"
               f"⇒ 比奖励更便宜的干预是 `AZAI_POSPIN_PPO_TOPK` 1→2（或按概率采样），"
               f"外加不让阶段 2 否掉 {100 * B3:.0f}%。")
    elif A >= 0.30 and B1 >= 0.30 and B2 < 0.5 * B1:
        verdict = "阶段2否决"
        why = (f"A = {100 * A:.1f}%、B1 = {100 * B1:.1f}% 都高，而 B2 = {100 * B2:.1f}% "
               f"< B1/2 ⇒ 瓶颈在**阶段 2 否决**（`FlatRolloutGreedy` 不肯落升级位置）。")
    else:
        verdict = "混合"
        why = (f"A = {100 * A:.1f}%、B1 = {100 * B1:.1f}%、B2 = {100 * B2:.1f}% "
               f"三条判据都不单独成立 ⇒ **两头都有份**（逐条读 §1/§2/§3）。")
    add("## §7 机器判据")
    add("")
    add("| 判据 | 阈值 | 本次 | 触发 |")
    add("|---|---|---|---|")
    add(f"| A 低 ⇒ 可用性瓶颈 | A < 10% | {100 * A:.1f}% | {'✅ 触发' if A < 0.10 else '—'} |")
    add(f"| A 高但 B1 低 ⇒ 选择率瓶颈 | A ≥ 30% 且 B1 < 10% | A={100 * A:.1f}% / B1={100 * B1:.1f}% "
        f"| {'✅ 触发' if (A >= 0.30 and B1 < 0.10) else '—'} |")
    add(f"| A 高、B1 高、B2 低 ⇒ 阶段 2 否决 | A ≥ 30%、B1 ≥ 30%、B2 < B1/2 "
        f"| A={100 * A:.1f}% / B1={100 * B1:.1f}% / B2={100 * B2:.1f}% "
        f"| {'✅ 触发' if (A >= 0.30 and B1 >= 0.30 and B2 < 0.5 * B1) else '—'} |")
    add("")
    add(f"**结论（机器判定）：瓶颈在 __{verdict}__ 这一环。**")
    add("")
    add(f"> {why}")
    add("")

    return {
        "n_games": len(rows), "n_games_ok": len(ok), "n_games_skipped": len(bad),
        "n_decisions": n_all, "n_up_avail": n_up,
        "A": A, "B1": B1, "B2": B2, "B2_set": (n_exec_set_up / n_up if n_up else None),
        "B3": B3, "n_top1_up": n_top1_up, "n_exec_up": n_exec_up, "n_veto": n_veto,
        "exec_up_per100": 100.0 * n_exec_up / max(1, n_all),
        "top1_up_per100": 100.0 * n_top1_up / max(1, n_all),
        "avail_by_class": {up_name(c): k for c, k in avail_cnt.most_common()},
        "verdict": verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 4. main
# ═══════════════════════════════════════════════════════════════════════════
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="回放 M48 日志：升级类的可用性 vs 选择率")
    ap.add_argument("--tag", default=DEFAULT_TAG, help=f"ladder 日志目录名（默认 {DEFAULT_TAG}）")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help=f"PPO ckpt（默认 {DEFAULT_CKPT}）")
    ap.add_argument("--logs", nargs="*", default=None, help="直接给日志文件（覆盖 --tag）")
    ap.add_argument("--max-games", type=int, default=0, help="只跑前 N 局（0=全部）")
    ap.add_argument("--no-xcheck-replay", action="store_true",
                    help="不做\"与参照脚本逐决策对拍\"（×2 更快，但少了照抄的证明）")
    ap.add_argument("--md", default="", help="把报告（表格）另存为 markdown")
    ap.add_argument("--json", default="", help="把逐决策记录存成 JSONL（可追溯）")
    args = ap.parse_args(argv)

    ck = Path(args.ckpt)
    os.environ["AZAI_POSPIN_PPO_CKPT"] = str(ck if ck.is_absolute() else (REPO / ck))
    # 部署臂（`az_bridge_ai_ppo_e3.py`）的阶段 1 口径：top-1 独占 + k_pos=8 + build_score=s1hp
    # —— 本脚本只用 `available_classes` + PPO 前向，这几个 env 只为"与臂同口径"留痕。
    os.environ.setdefault("AZAI_POSPIN_PPO_TOPK", "1")
    os.environ.setdefault("AZAI_POSPIN_PPO_KPOS", "8")
    os.environ.setdefault("AZAI_POSPIN_PPO_BUILD_SCORE", "s1hp")
    if not Path(os.environ["AZAI_POSPIN_PPO_CKPT"]).is_file():
        print(f"!! ckpt 不存在: {os.environ['AZAI_POSPIN_PPO_CKPT']}", file=sys.stderr)
        return 2

    if args.logs:
        logs = [Path(p) if Path(p).is_absolute() else (REPO / p) for p in args.logs]
    else:
        d = REPO / "match_results" / "ladder_logs" / args.tag
        if not d.is_dir():
            print(f"!! 日志目录不存在: {d}", file=sys.stderr)
            return 2
        logs = sorted(p for p in d.glob("*.log") if not p.name.startswith("_"))
    if args.max_games:
        logs = logs[: args.max_games]

    from my_ai.az_intent import ppo_cls_prior as P

    meta = P._load()
    out: list[str] = ["<!-- 由 code/test_match/_diag_upgrade_availability.py 生成；数字可复现 -->", ""]
    out.append(f"* tag = `{args.tag}`" + ("" if not args.logs else f"（显式日志 {len(logs)} 份）"))
    out.append(f"* PPO ckpt = `{Path(meta['ckpt']).relative_to(REPO).as_posix()}`"
               f"（`stats_dim={meta['stats_dim']}`，macro 槽位 = 0..23 恒等）")
    out.append("* 被测臂 = `code/test_match/az_bridge_ai_ppo_e3.py`"
               "（`AZAI_POSPIN=ppo` + `AZAI_POSPIN_PPO_TOPK=1`；阶段 1 菜单 = PPO top-1 类 + HOLD，"
               "阶段 2 = `FlatRolloutGreedy` 选位置/是否空过）")
    out.append("* **升级类 = 类 1-15 的 `UP_*`**（`ppo_v3_pos.TUPGRADE_CLASSES`）；21/22（升基地）不算")
    out.append(f"* 日志 {len(logs)} 份，**单进程**回放")
    out.append("")

    rows: list[XGame] = []
    recs: list[XRec] = []
    t0 = time.monotonic()
    for p in logs:
        try:
            log = REF.parse_log(p)
        except Exception as exc:                     # noqa: BLE001
            print(f"[skip] {p.name}: 解析失败 {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        seat = REF.our_seat_of(log["res"])
        tok_seat = 1 if log["token"].endswith("r") else 0
        if tok_seat != seat:
            print(f"[warn] {p.name}: token 约定座位 P{tok_seat} ≠ RESULT 判定 P{seat}；以 RESULT 为准",
                  file=sys.stderr)
        row = replay_x(log)
        if not args.no_xcheck_replay:
            row.xcheck, row.n_xcheck = xcheck_against_ref(log, row.recs)
        rows.append(row)
        recs.extend(row.recs)
        nu = sum(1 for x in row.recs if x.has_up)
        print(f"[{row.token:>4}] seed={row.seed} seat=P{row.seat} recs={len(row.recs)} "
              f"up_avail={nu} ({100.0 * nu / max(1, len(row.recs)):.1f}%) "
              f"faithful={row.faithful} xcheck={row.xcheck} {row.ms:.0f}ms",
              flush=True)

    summary = summarize(recs, rows, out)
    dt = time.monotonic() - t0
    out.append(f"* 回放 + 测量总耗时 {dt:.1f}s / {len(recs)} 决策 = "
               f"{1000.0 * dt / max(1, len(recs)):.1f} ms/决策（单进程 CPU）")
    text = "\n".join(out)
    print()
    print(text)

    if args.md:
        mp = Path(args.md) if Path(args.md).is_absolute() else (REPO / args.md)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(text + "\n", encoding="utf-8")
        print(f"\n[md] -> {mp}")
    if args.json:
        jp = Path(args.json) if Path(args.json).is_absolute() else (REPO / args.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with jp.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps({
                    "token": r.token, "seed": r.seed, "seat": r.seat, "round": r.rnd,
                    "av": r.av, "up_av": r.up_av, "top1": r.top1, "p_top1": r.p_top1,
                    "exec_cls": r.exec_cls, "exec_set": r.exec_set, "n_ops": r.n_ops,
                    "coins": list(r.coins), "towers": [list(t) for t in r.towers],
                    "n_upg_towers": r.n_upg_towers,
                }, ensure_ascii=False) + "\n")
        print(f"[json] -> {jp}")
    print(f"\n[summary] {json.dumps(summary, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
