#!/usr/bin/env python
"""**静态位置频率图** 的可行性：按动作类统计"具体格子"的频率分布有多尖（低熵）多平（高熵）。

问题（结论写在 `docs/static_pos_freq_entropy_20261107.md`）
----------------------------------------------------------
之前考虑过"用一个**静态、不依赖局面**的每动作类释放频率图去引导位置选择"（当格子级先验）。
本脚本用 `training_history/collect_v2_s1/`（256 局 unified 自对弈）回答：这张图在**合法位置**上
是"尖"（少数格子吃掉大部分，静态图能预测具体格子）还是"平"（均匀摊开，位置强局面相依）。

判定口径是**熵**，不是几何聚类：看能不能预测"具体哪一格"。

做法
----
1. 用 native C++ 引擎按 `seed + 每回合双方 ops` **精确重放**每一局（同 `verify_replay.py` 的机制，
   终局 hp/winner 逐局核对），在**每个 op 之前**算该动作类的**合法格子集**；
2. 频率 = 该动作类实际落在每个合法格子上的次数，**只在合法格子上归一化**；
3. 算香农熵 `H = -Σ p log p`、归一化熵 `H/log|L|`、top-1/5/10 捕获率；
4. 两个对照，防止把"结构性可得性"误读成"位置偏好"：
   · `q`/avail 基线：q(c) ∝ 该格"曾经合法"的 op-slot 数（= 只懂"哪些格常空着"的静态先验）；
   · 前一半局拟合 / 后一半局检验的 **log-loss 增益**（bits/决策）与 **top-1 命中率**。

合法位置口径（本脚本定义，写进文档）
------------------------------------
| 动作类 | 合法格子集 | 其它前置条件 |
|---|---|---|
| 建塔 11 | **己方高地 33 格**（`HIGHLAND_CELLS[player]`；引擎 `is_highland` 只允许在高地建塔） | 该格没有任何塔、不在**敌方** EMP 区域内、金币 ≥ 下一座塔造价 |
| 闪电 21 | **全部 271 个非 VOID 格**（引擎 `is_valid_pos`：172 path + 33 barrier + 66 highland；`VALID_CELLS` 只有 240 格、漏了 BARRIER，实测 1660 次闪电里 157 次落在 BARRIER 上，别用它） | 自己闪电 CD==0、金币 ≥ 90 |
| 升级 12 | 己方塔所在格（"位置"= 选哪座塔，属离散选择不是空间位置，单列） | 不在敌方 EMP 内、金币够升级价 |
| 降级 13 | 己方塔所在格（同上） | 不在敌方 EMP 内 |

⚠️ 建塔的两侧高地**不是**镜像（两侧各 33 格，但位置不同；`rot180` / `mirror_x` 都只能对上 19/33 格），
所以建塔/升级/降级的分布**按侧分开统计**（同一张静态格子图不能跨侧共用）；闪电用绝对坐标，
同一张图两侧通用，但打击方向朝敌方会让它双侧化，故也给分侧读数。

用法
----
    D:\\anaconda3\\envs\\pytorch-gpu\\python.exe code/test_match/analyze_static_pos_freq_entropy.py
    ... --limit 256 --out-json match_results/static_pos_freq_entropy.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "Ant-Game", REPO / "code", REPO / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from SDK.utils.constants import (  # noqa: E402
    HIGHLAND_CELLS, MAP_PROPERTY, MAP_SIZE, PLAYER_BASES, Terrain, OperationType,
    SuperWeaponType,
)
from SDK.utils.geometry import hex_distance  # noqa: E402
from SDK.backend.model import Operation  # noqa: E402

DATA = REPO / "training_history" / "collect_v2_s1"
OP_BUILD = int(OperationType.BUILD_TOWER)              # 11
OP_UPGRADE = int(OperationType.UPGRADE_TOWER)          # 12
OP_DOWNGRADE = int(OperationType.DOWNGRADE_TOWER)      # 13
OP_LIGHTNING = int(OperationType.USE_LIGHTNING_STORM)  # 21
LIGHTNING_COST = 90
EMP_RADIUS = 3
# 闪电的合法落点 = 引擎 `is_valid_pos` 的全部非 VOID 格（271 格；含 33 个 BARRIER，
# 注意 `VALID_CELLS` 只列 path+highland+base = 240 格，漏掉 BARRIER，别拿它当合法集）
LIGHT_CELLS = tuple(
    (x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE)
    if MAP_PROPERTY[x][y] != Terrain.VOID
)
KINDS = ("build", "light", "upgrade", "downgrade")
SUPPORT_BOTH = tuple(HIGHLAND_CELLS[0]) + tuple(HIGHLAND_CELLS[1])   # 升级/降级用（任意塔都在高地上）


# --------------------------------------------------------------------------- #
def _facade(seed: int):
    from my_ai.az_intent.game_state_facade import GameStateFacade
    return GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=True)


def _emp_blocked(effects, player: int, cells) -> set:
    """敌方 EMP（owner != player）半径 3 内的格子。"""
    out: set = set()
    emp = [e for e in effects
           if int(e.weapon_type) == int(SuperWeaponType.EMP_BLASTER) and int(e.player) != player]
    if not emp:
        return out
    for (x, y) in cells:
        for e in emp:
            if hex_distance(int(e.x), int(e.y), x, y) <= EMP_RADIUS:
                out.add((x, y))
                break
    return out


def legal_build_cells(st, player: int) -> list:
    """己方高地 - 任何塔（含敌方塔） - 敌方 EMP。"""
    occ = {(int(t.x), int(t.y)) for t in st.towers}
    highs = [c for c in HIGHLAND_CELLS[player] if c not in occ and c not in PLAYER_BASES]
    blocked = _emp_blocked(st.active_effects, player, highs)
    return [c for c in highs if c not in blocked]


def build_cost(st, player: int) -> int:
    return int(st.build_tower_cost(len(st.towers_of(player))))


def own_tower_cells(st, player: int) -> list:
    """升级/降级的候选 = 己方塔（排除敌方 EMP 内）。"""
    tw = [(int(t.x), int(t.y)) for t in st.towers_of(player)]
    blocked = _emp_blocked(st.active_effects, player, tw)
    return [c for c in tw if c not in blocked]


def light_ok(st, player: int) -> bool:
    return int(st.weapon_cooldowns[player, 1]) <= 0 and int(st.coins[player]) >= LIGHTNING_COST


# --------------------------------------------------------------------------- #
class Acc:
    """一个 (动作类, 侧) 的累加器。"""

    def __init__(self):
        self.count: Counter = Counter()      # 被选中的格子 -> 次数
        self.avail: Counter = Counter()      # 该格"可作为候选"的 op-slot 数（分母）
        self.n_actions = 0                   # 实际发生次数
        self.n_slots = 0                     # 该类"可行"的 op-slot 数
        self.n_slots_with_choice = 0         # 可行且合法格 >= 2 的 op-slot 数
        self.n_illegal = 0                   # 实动不在合法集里（sanity，应 0）
        self.n_bad_tower = 0                 # 12/13: tower_id 找不到（sanity，应 0）
        self.slot_legal_sizes: list = []
        self.records: list = []              # (split, chosen, frozenset(legal), round)

    def add_possible(self, legal: list, split: int):
        self.n_slots += 1
        if len(legal) >= 2:
            self.n_slots_with_choice += 1
        self.slot_legal_sizes.append(len(legal))
        for c in legal:
            self.avail[c] += 1

    def add_action(self, chosen, legal: list, split: int, rnd: int = 0):
        self.count[chosen] += 1
        self.n_actions += 1
        self.records.append((split, chosen, frozenset(legal), int(rnd)))
        if chosen not in legal:
            self.n_illegal += 1


# --------------------------------------------------------------------------- #
PHASES = ((0, 64), (64, 128), (128, 256), (256, 512))   # 回合阶段分箱（粗粒度"局面信息"）


def phase_of(rnd: int) -> int:
    for i, (lo, hi) in enumerate(PHASES):
        if lo <= rnd < hi:
            return i
    return len(PHASES) - 1


def summarize(acc: "Acc", support: tuple) -> dict:
    """在 `support`（该类合法格全集）上算熵/捕获率。"""
    sup = [c for c in support if acc.avail.get(c, 0) > 0]
    n = acc.n_actions
    counts = sorted(((c, acc.count.get(c, 0)) for c in sup), key=lambda kv: (-kv[1], kv[0]))
    ps = [k / n for _, k in counts] if n else []
    H = -sum(p * math.log(p) for p in ps if p > 0)
    L = len(sup)
    tot_av = sum(acc.avail.get(c, 0) for c in sup)
    qs = [acc.avail.get(c, 0) / tot_av for c in sup] if tot_av else []
    Hq = -sum(q * math.log(q) for q in qs if q > 0)

    # ── 相位条件熵：H(cell | 回合阶段)；H - H_cond = "阶段"能解释的 bits ──
    by_phase: dict = defaultdict(Counter)
    tot_phase: Counter = Counter()
    for _s, c, _legal, rnd in acc.records:
        b = phase_of(rnd)
        by_phase[b][c] += 1
        tot_phase[b] += 1
    H_cond = 0.0
    for b, cc in by_phase.items():
        nb = tot_phase[b]
        H_cond += (nb / n) * -sum((k / nb) * math.log(k / nb) for k in cc.values() if k > 0)

    def cap(seq, k):
        return 100.0 * sum(seq[:k])

    def n_for(frac: float) -> int:
        """装下 frac 的质量需要的最少格数（按频率降序）。"""
        if not ps:
            return 0
        acc_mass = 0.0
        for i, k in enumerate(sorted(ps, reverse=True), start=1):
            acc_mass += k
            if acc_mass >= frac:
                return i
        return L

    return {
        "n_actions": n, "n_slots": acc.n_slots, "n_slots_with_choice": acc.n_slots_with_choice,
        "n_illegal": acc.n_illegal, "n_bad_tower": acc.n_bad_tower,
        "n_cells_used": sum(1 for c in sup if acc.count.get(c, 0) > 0),
        "L": L, "mean_legal": sum(acc.slot_legal_sizes) / max(1, len(acc.slot_legal_sizes)),
        "H": H, "H_norm": (H / math.log(L)) if L > 1 else 0.0, "H_bits": H / math.log(2),
        "H_cond_phase": H_cond,
        "I_phase_bits": (H - H_cond) / math.log(2),
        "perplexity": math.exp(H) if n else 0.0,
        "n_cells_50": n_for(0.50), "n_cells_90": n_for(0.90),
        "top1": cap(sorted(ps, reverse=True), 1), "top5": cap(sorted(ps, reverse=True), 5),
        "top10": cap(sorted(ps, reverse=True), 10),
        "top1_cell": counts[0][0] if counts else None, "top1_count": counts[0][1] if counts else 0,
        "top_cells": [(c, k) for c, k in counts[:20]],
        "counts_all": [(c, k) for c, k in counts if k > 0],     # 每个具体格子的出现次数（降序）
        "avail_all": [(c, acc.avail.get(c, 0)) for c in sup],  # 每格的"可行 op-slot"数
        "avail_H": Hq, "avail_H_norm": (Hq / math.log(L)) if L > 1 else 0.0,
        "avail_top10": cap(sorted(qs, reverse=True), 10),
    }


def eval_static(acc: "Acc", support: tuple, *, alpha: float = 0.5) -> dict:
    """前一半局拟合静态图，后一半局算 log-loss 增益 + top-1 命中（只在该回合合法集上归一化）。"""
    sup = [c for c in support if acc.avail.get(c, 0) > 0]
    L = len(sup)
    tr = [(c, legal, rnd) for s, c, legal, rnd in acc.records if s == 0]
    te = [(c, legal, rnd) for s, c, legal, rnd in acc.records if s == 1]
    if not tr or not te or L < 2:
        return {}

    cnt: Counter = Counter()
    av: Counter = Counter()
    cnt_ph: dict = defaultdict(Counter)
    n_ph: Counter = Counter()
    for c, legal, rnd in tr:
        cnt[c] += 1
        b = phase_of(rnd)
        cnt_ph[b][c] += 1
        n_ph[b] += 1
        for x in legal:
            av[x] += 1
    n_tr = len(tr)

    def prior(kind: str) -> dict:
        if kind == "raw":                 # 频率 / 总动作数（+ 平滑）
            base = {c: (cnt.get(c, 0) + alpha) / (n_tr + alpha * L) for c in sup}
        elif kind == "avail_norm":        # 频率 / 可得性
            base = {c: (cnt.get(c, 0) + alpha) / (av.get(c, 0) + alpha) for c in sup}
        else:                             # 纯可得性
            base = {c: max(av.get(c, 0), 1e-9) for c in sup}
        tot = sum(base.values())
        return {c: v / tot for c, v in base.items()}

    def phase_prior(b: int) -> dict:
        """按回合阶段分箱的"半静态"图（拟合侧每箱各自的频率）。"""
        cc, nb = cnt_ph.get(b), n_ph.get(b, 0)
        if nb == 0:
            return prior("raw")
        base = {c: (cc.get(c, 0) + alpha) / (nb + alpha * L) for c in sup}
        tot = sum(base.values())
        return {c: v / tot for c, v in base.items()}

    out = {}
    for kind in ("raw", "avail_norm", "q"):
        p = prior(kind)
        ll_prior = ll_unif = 0.0
        hit = 0
        hit3 = hit5 = 0
        for c, legal, _rnd in te:
            tot = sum(p[x] for x in legal) or 1e-300
            if c in legal:
                ll_prior += -math.log(p[c] / tot)
            else:                          # 不该发生（else 记重罚）
                ll_prior += 60.0
            ll_unif += -math.log(1.0 / len(legal))
            ranked = sorted(legal, key=lambda x: -p.get(x, 0.0))
            hit += int(ranked[0] == c)
            hit3 += int(c in ranked[:3])
            hit5 += int(c in ranked[:5])
        n = len(te)
        unif_hit = sum(1.0 / len(l) for _, l, _r in te) / n
        out[kind] = {
            "test_n": n,
            "logloss_prior_bits": ll_prior / n / math.log(2),
            "logloss_uniform_bits": ll_unif / n / math.log(2),
            "gain_bits": (ll_unif - ll_prior) / n / math.log(2),
            "top1_hit": 100.0 * hit / n,
            "top3_hit": 100.0 * hit3 / n,
            "top5_hit": 100.0 * hit5 / n,
            "uniform_top1_hit": 100.0 * unif_hit,
            "top1_lift_x": (100.0 * hit / n) / max(1e-9, 100.0 * unif_hit),
        }

    # 阶段条件版（同一份数据，只多了一个"回合阶段"标签）
    ll_prior = hit = 0
    for c, legal, rnd in te:
        p = phase_prior(phase_of(rnd))
        tot = sum(p[x] for x in legal) or 1e-300
        ll_prior += -math.log(p[c] / tot) if c in legal else 60.0
        ranked = sorted(legal, key=lambda x: -p.get(x, 0.0))
        hit += int(ranked[0] == c)
    n = len(te)
    out["raw_phase"] = {
        "test_n": n,
        "logloss_prior_bits": ll_prior / n / math.log(2),
        "logloss_uniform_bits": out["raw"]["logloss_uniform_bits"],
        "gain_bits": out["raw"]["logloss_uniform_bits"] - ll_prior / n / math.log(2),
        "top1_hit": 100.0 * hit / n,
        "uniform_top1_hit": out["raw"]["uniform_top1_hit"],
        "top1_lift_x": (100.0 * hit / n) / max(1e-9, out["raw"]["uniform_top1_hit"]),
    }
    return out


# --------------------------------------------------------------------------- #
def replay_game(path: Path, *, split: int, verbose: bool = False):
    """重放一局 → (events, possible, ok)。

    events   : [(kind, side, split, chosen(x,y), legal, round)]  实际动作
    possible : [(kind, side, split, legal)]              该类此 op-slot 可行（含未做）
    """
    rp = json.loads(path.read_text(encoding="utf-8"))
    seed = int(rp["seed"])
    st = _facade(seed)
    events, possible = [], []
    bad_tower = 0

    for step in rp["steps"]:
        if st.terminal:
            break
        rnd = int(step.get("round", 0))
        for p in (0, 1):
            if st.terminal:
                break
            raw_ops = [(int(t), int(a0), int(a1)) for (t, a0, a1) in (step.get(f"op{p}") or [])]
            slots = raw_ops if raw_ops else [None]     # 空过也算一个"没做"的 slot
            for op in slots:
                # ── 该 op-slot 的合法集（op 之前的状态）──
                legal_b = legal_build_cells(st, p)
                cost_b = build_cost(st, p)
                if legal_b and int(st.coins[p]) >= cost_b:
                    possible.append(("build", p, split, legal_b))
                if light_ok(st, p):
                    possible.append(("light", p, split, list(LIGHT_CELLS)))
                tower_cells = own_tower_cells(st, p)
                if tower_cells:
                    possible.append(("downgrade", p, split, tower_cells))
                    if int(st.coins[p]) >= 60:
                        possible.append(("upgrade", p, split, tower_cells))
                if op is None:
                    continue
                t, a0, a1 = op
                if t == OP_BUILD:
                    if legal_b and int(st.coins[p]) >= cost_b:
                        events.append(("build", p, split, (a0, a1), legal_b, rnd))
                elif t == OP_LIGHTNING:
                    if light_ok(st, p):
                        events.append(("light", p, split, (a0, a1), list(LIGHT_CELLS), rnd))
                elif t in (OP_UPGRADE, OP_DOWNGRADE):
                    tw = st.tower_by_id(a0)
                    if tw is None:
                        bad_tower += 1
                    else:
                        kind = "upgrade" if t == OP_UPGRADE else "downgrade"
                        legal_t = own_tower_cells(st, p)
                        if kind == "upgrade" and int(st.coins[p]) < (60 if a1 < 10 else 200):
                            legal_t = []
                        if legal_t:
                            events.append((kind, p, split, (int(tw.x), int(tw.y)), legal_t, rnd))
                st.apply_operation_list(p, [Operation(OperationType(t), a0, a1)])
        if not st.terminal:
            st.advance_round()

    res = rp.get("result") or {}
    ok = True
    if res.get("hp") and list(res["hp"]) != [int(st.bases[0].hp), int(st.bases[1].hp)]:
        ok = False
    if "winner" in res and res["winner"] != (None if st.winner is None else int(st.winner)):
        ok = False
    if verbose and not ok:
        print(f"  !! {path.name} 终局不一致")
    return events, possible, ok, bad_tower


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=256)
    ap.add_argument("--split", type=int, default=None, help="前多少局拟合（默认一半）")
    ap.add_argument("--out-json", default="match_results/static_pos_freq_entropy.json")
    ap.add_argument("--out-txt", default="match_results/static_pos_freq_entropy.txt")
    a = ap.parse_args()

    reps = sorted(DATA.glob("*.replay.json"))[: a.limit]
    if not reps:
        raise SystemExit(f"没找到 replay：{DATA}/*.replay.json")
    splits = a.split if a.split is not None else len(reps) // 2
    print(f"[数据] {DATA}: {len(reps)} 局（前 {splits} 局拟合 / 后 {len(reps) - splits} 局检验）")

    accs: dict = defaultdict(Acc)
    n_ok = 0
    bad_tower = 0
    op_total: Counter = Counter()
    for gi, rp in enumerate(reps):
        split = 0 if gi < splits else 1
        events, possible, ok, bt = replay_game(rp, split=split)
        n_ok += int(ok)
        bad_tower += bt
        for kind, p, _s, legal in possible:
            accs[(kind, p)].add_possible(legal, split)
        for kind, p, _s, chosen, legal, rnd in events:
            accs[(kind, p)].add_action(chosen, legal, split, rnd)
        for kind, p, _s, *_ in events:
            op_total[kind] += 1
        if (gi + 1) % 32 == 0:
            print(f"  已重放 {gi + 1}/{len(reps)} 局（终局一致 {n_ok}）", flush=True)

    print(f"[重放] {len(reps)} 局，终局 hp/winner 一致 {n_ok}/{len(reps)}；tower_id 找不到 {bad_tower}")

    supports = {}
    for p in (0, 1):
        supports[("build", p)] = tuple(HIGHLAND_CELLS[p])
        supports[("light", p)] = LIGHT_CELLS
        supports[("upgrade", p)] = SUPPORT_BOTH
        supports[("downgrade", p)] = SUPPORT_BOTH
    supports[("build", -1)] = tuple(HIGHLAND_CELLS[0]) + tuple(HIGHLAND_CELLS[1])
    for k in ("light", "upgrade", "downgrade"):
        supports[(k, -1)] = LIGHT_CELLS if k == "light" else SUPPORT_BOTH

    result = {}
    for (kind, p), acc in sorted(accs.items()):
        s = summarize(acc, supports[(kind, p)])
        s["ev"] = eval_static(acc, supports[(kind, p)])
        result[f"{kind}_{p}"] = s

    # 两侧合并（同一张图吃两侧 ⇒ 建塔/升级/降级会双侧化）
    for kind in KINDS:
        m = Acc()
        for p in (0, 1):
            src = accs.get((kind, p))
            if src is None:
                continue
            m.count.update(src.count)
            m.avail.update(src.avail)
            m.n_actions += src.n_actions
            m.n_slots += src.n_slots
            m.n_slots_with_choice += src.n_slots_with_choice
            m.n_illegal += src.n_illegal
            m.slot_legal_sizes.extend(src.slot_legal_sizes)
            m.records.extend(src.records)
        s = summarize(m, supports[(kind, -1)])
        s["ev"] = eval_static(m, supports[(kind, -1)])
        result[f"{kind}_-1"] = s

    lines: list = []

    def w(txt: str = ""):
        lines.append(txt)
        print(txt)

    rows = [("build", -1, "建塔 11 (合并)"), ("build", 0, "  建塔 11 P0"), ("build", 1, "  建塔 11 P1"),
            ("light", -1, "闪电 21 (合并)"), ("light", 0, "  闪电 21 P0"), ("light", 1, "  闪电 21 P1"),
            ("upgrade", -1, "升级 12 (合并)"), ("downgrade", -1, "降级 13 (合并)")]

    w("=" * 140)
    w("表 1  静态位置频率图：按动作类的熵 / 捕获率（只在合法格上归一化）")
    w("=" * 140)
    w(f"{'动作类':<18}{'n动作':>7}{'可行slot':>9}{'合法格':>7}{'均合法':>7}"
      f"{'H(nat)':>8}{'H/logL':>8}{'perplex':>9}{'n50%':>6}{'n90%':>6}"
      f"{'top1%':>7}{'top5%':>7}{'top10%':>8}{'availH':>8}{'avail10%':>9}")
    w("-" * 140)
    for kind, p, label in rows:
        s = result[f"{kind}_{p}"]
        w(f"{label:<18}{s['n_actions']:>7}{s['n_slots']:>9}{s['L']:>7}{s['mean_legal']:>7.1f}"
          f"{s['H']:>8.3f}{s['H_norm']:>8.3f}{s['perplexity']:>9.1f}"
          f"{s['n_cells_50']:>6}{s['n_cells_90']:>6}"
          f"{s['top1']:>7.1f}{s['top5']:>7.1f}{s['top10']:>8.1f}"
          f"{s['avail_H']:>8.3f}{s['avail_top10']:>9.1f}")
    w("-" * 140)
    w("H = 香农熵（nat）；H/logL：0 = 全在一格，1 = 完全均匀；perplex = exp(H) = 有效格数；")
    w("n50%/n90% = 装下 50% / 90% 质量需要的最少格数（均匀时 = L 的 50%/90%）；topN% = 最高 N 格占总频率；")
    w("availH/avail10% = **只懂\"哪些格常空着\"** 的可得性基线（频率图必须比它更尖，才算真有位置偏好）")

    w()
    w("=" * 124)
    w("表 2  前一半局拟合 / 后一半局检验：静态图能带来多少增益（只在该回合合法集上重新归一化）")
    w("=" * 124)
    w(f"{'动作类':<18}{'test_n':>7}{'uniform':>9}{'p_raw':>8}{'gain':>8}"
      f"{'avail-gain':>11}{'q-gain':>8}{'phase-gain':>11}{'top1%':>7}{'top3%':>7}{'top5%':>7}{'unif1%':>7}{'lift':>7}")
    w("-" * 124)
    for kind, p, label in rows:
        s = result[f"{kind}_{p}"]
        ev = s.get("ev") or {}
        if not ev:
            w(f"{label:<18}{'（样本不足）':>12}")
            continue
        raw, avn, q = ev["raw"], ev["avail_norm"], ev["q"]
        ph = ev.get("raw_phase") or {"gain_bits": float("nan")}
        w(f"{label:<18}{raw['test_n']:>7}{raw['logloss_uniform_bits']:>9.3f}"
          f"{raw['logloss_prior_bits']:>8.3f}{raw['gain_bits']:>+8.3f}"
          f"{avn['gain_bits']:>+11.3f}{q['gain_bits']:>+8.3f}{ph['gain_bits']:>+11.3f}"
          f"{raw['top1_hit']:>7.1f}{raw['top3_hit']:>7.1f}{raw['top5_hit']:>7.1f}"
          f"{raw['uniform_top1_hit']:>7.1f}{raw['top1_lift_x']:>6.2f}x")
    w("-" * 124)
    w("uniform/p_raw = 交叉熵（bits/决策）；gain = uniform − p_raw（越大越有用）；")
    w("q-gain = 只用\"可得性\"的静态先验的增益（用来剥离\"位置偏好\"与\"可得性结构\"）")

    w()
    w("=" * 124)
    w("表 3  \"局面依赖\"还剩多少：相位（回合阶段）条件熵 vs 静态熵")
    w("=" * 124)
    w(f"{'动作类':<18}{'n动作':>7}{'用了格':>7}{'H(静态)':>8}{'H(cell|阶段)':>12}"
      f"{'阶段解释bits':>11}{'H/logL':>8}{'有效格数':>9}")
    w("-" * 124)
    for kind, p, label in rows:
        s = result[f"{kind}_{p}"]
        w(f"{label:<18}{s['n_actions']:>7}{s['n_cells_used']:>7}{s['H']:>8.3f}"
          f"{s['H_cond_phase']:>12.3f}{s['I_phase_bits']:>+9.3f}"
          f"{s['H_norm']:>8.3f}{s['perplexity']:>9.1f}")
    w("-" * 124)
    w("阶段 = 回合分箱 [0,64) / [64,128) / [128,256) / [256,512)；I(cell;阶段) 就是\"只多一个粗局面标签\"能拿到的 bits")
    w("（H(静态) 与表 1 相同；差值小 ⇒ 位置选择对局面不敏感，静态图已经吃到大部分；差值大 ⇒ 必须局面依赖）")

    w()
    w("=" * 124)
    w("表 4  各动作类最高频格子（top-10，括号=占总动作 %）")
    w("=" * 124)
    for kind, p, label in rows:
        s = result[f"{kind}_{p}"]
        n = max(1, s["n_actions"])
        cells = ", ".join(f"{tuple(c)}({100.0 * k / n:.1f}%)" for c, k in s["top_cells"][:10])
        w(f"{label:<18} n={s['n_actions']:<6} {cells}")

    w()
    w("=" * 124)
    w("表 5  静态图到底是什么形状：按\"离己方基地的六角距离\"分箱（实测% / 合法集内均匀的期望%）")
    w("=" * 124)
    buckets = [(0, 2), (3, 4), (5, 6), (7, 8), (9, 99)]

    def bin_of(d: int) -> str:
        for d0, d1 in buckets:
            if d0 <= d <= d1:
                return f"{d0}-{d1}" if d1 < 99 else f"{d0}+"
        return "?"

    def hist(acc: "Acc", ref) -> tuple:
        got: Counter = Counter()
        exp: Counter = Counter()
        for c, k in acc.count.items():
            got[bin_of(hex_distance(c[0], c[1], ref[0], ref[1]))] += k
        for c, k in acc.avail.items():
            exp[bin_of(hex_distance(c[0], c[1], ref[0], ref[1]))] += k
        ng, ne = sum(got.values()) or 1, sum(exp.values()) or 1
        return ({b: 100.0 * v / ng for b, v in got.items()},
                {b: 100.0 * v / ne for b, v in exp.items()})

    keys = [bin_of(d) for d0, d1 in buckets for d in (d0,)]
    w(f"{'动作类':<18}" + "".join(f"{k:>12}" for k in keys))
    w("-" * 124)
    for kind, p, label in rows:
        if p not in (0, 1):
            continue
        acc = accs.get((kind, p))
        if acc is None or not acc.n_actions:
            continue
        got, exp = hist(acc, PLAYER_BASES[p])
        w(f"{label:<18}" + "".join(f"{got.get(k, 0.0):>5.1f}/{exp.get(k, 0.0):<6.1f}" for k in keys))
    w("-" * 124)
    w("建塔只能建在己方高地 ⇒ 距离箱天然不全；\"实测 vs 均匀\"一比就知道偏好是不是\"越近越好\"")

    w()
    w("[sanity] 实动不在合法集： " + ", ".join(f"{k}={v['n_illegal']}" for k, v in sorted(result.items())))
    w("[sanity] 动作总数核对： " + ", ".join(f"{k}={v}" for k, v in sorted(op_total.items())))

    out_txt = REPO / a.out_txt
    out_json = REPO / a.out_json
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\n[写盘] {out_txt}\n[写盘] {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
