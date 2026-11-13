# -*- coding: utf-8 -*-
"""位置网 argmax 闪电落点的反事实差分（档 1a）—— 与「敌蚁最多格 +4.10」「随机格 +1.78」并排。

计划：`docs/plan_counterfactual_posnet_lightning_20261113.md`
结论：`docs/counterfactual_probe_20261112.md` 的「位置网 argmax 落点」一节。
框架来源：`code/test_match/counterfactual_probe.py`（**直接 import 复用**，不改它）。

问题：部署搜索阶段 1 用**位置网**（`checkpoints/posnet_A_k5_m32.pt` 的 `pos_head`）在闪电合法格上
取 argmax 来选落点。这个落点在**反事实差分**口径下值多少 HP？和已知的两个锚点比：

  · 敌蚁最多格（启发式主口径）  Δ1a = **+4.100 ± 0.420 HP**（n=250，t=19.1，正 86.4%）
  · 均匀随机合法格（对照）      Δ1a = **+1.780 HP**
  ⇒ 若 argmax ≈ +4.10：落点不是瓶颈；≈ +1.78：位置网闪电通道在反事实口径下≈随机。

口径（与探针档 1a 逐位一致）
--------------------------
  Γ(s,x) = 从决策点 s 施加 x 后**双方 HOLD** 到终局的己方视角血差 hp_self − hp_opp
  Δ(x)   = Γ(s,x) − Γ(s,HOLD)

落点构造（本脚本新增的那一支）：
  FE(局面) → pos_head 前向 → `action_map[17]`（(24,19,19)，索引 `[x,y]`）
  → 在**闪电合法格**上取 argmax。合法格口径 = 探针 `CELLS_VALID`（全部非 VOID 格，
  与 `decoder.make_position_masks` 的 `mask[17]` 一致）∧ `can_apply_operation`；并列按 (x,y) 字典序。

额外一支（校验 + 配对对照）：同一决策点也算「敌蚁最多格」（`pick_action(cls=17)`，确定性）
  ⇒ 可以（a）复现 +4.10 证明框架没跑偏；（b）给出**同点配对差**（argmax − 敌蚁最多）。

抽样：**完全复用** `counterfactual_probe.py --mode probe --seed 0 --n-per-class 250` 的抽样
（census → 按局比例分配 → 每类均匀抽 250；为逐位复现，这里照抄它的 `plan` 构造，只留类 17）。

用法：
  PY=D:/anaconda3/envs/pytorch-gpu/python.exe
  ... -u code/test_match/counterfactual_posnet_lightning.py --mode probe --jobs 10 \
      --n 250 --seed 0 --out training_history/runs/cf_posnet/rows.json
  ... -u code/test_match/counterfactual_posnet_lightning.py --mode analyze \
      --in training_history/runs/cf_posnet/rows.json --report .../report.txt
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

import counterfactual_probe as cp  # noqa: E402  复用 Replayer / rollout / pick_action / 统计

CKPT = str(ROOT / "checkpoints" / "posnet_A_k5_m32.pt")
LIGHT = 17

# 探针已经测出的两个锚点（`docs/counterfactual_probe_20261112.md` §4.3，同 250 个决策点）
ANCHOR_EM_MEAN = 4.100
ANCHOR_EM_CI = 0.420
ANCHOR_RAND_MEAN = 1.780
ANCHOR_DIFF = 2.320          # 主 − 随机
ANCHOR_DIFF_CI = 0.490

# 历史"离敌方基地距离"读数（`docs/goal_register.md`：A1 32 局 n=360 次闪电）
HIST_DIST_MEAN = 5.59
HIST_DIST_MED = 4.0


# ── worker 全局（spawn 后各自初始化）─────────────────────────────────────
_O = None
_POS = None
_FE = None


def _make_posnet():
    """加载位置网（`load_three_models` 的 pos_model）+ 特征提取器（42 维 stats，不启 fireable）。"""
    import torch
    torch.set_num_threads(1)
    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.fireable_features import FeatureExtractor
    _cls, pos_model, _val = load_three_models(CKPT)
    pos_model.eval()
    return pos_model, FeatureExtractor(max_actions=96)


def _init():
    global _O, _POS, _FE
    _O = cp._engine()
    cp._O = _O                     # 让 `cp._census_one` 在本进程里也能用
    _POS, _FE = _make_posnet()


def _action_map(st, player: int) -> np.ndarray:
    """位置网前向 → `action_map[17]`（19×19，索引 [x,y]，= 闪电通道的位置打分）。"""
    import torch
    obs = _FE.encode_observation(st, player, np.zeros(96))
    b = torch.from_numpy(obs["board"]).unsqueeze(0).float()
    s = torch.from_numpy(obs["stats"]).unsqueeze(0).float()
    with torch.no_grad():
        out = _POS(b, s)
    am = out["action_map"].squeeze(0).detach().cpu().numpy()
    return np.asarray(am[LIGHT], dtype=np.float64)


def _lightning_op(x: int, y: int):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType.USE_LIGHTNING_STORM, int(x), int(y))


def _n_hit(st, player: int, x: int, y: int) -> int:
    from SDK.utils.geometry import hex_distance
    return int(sum(1 for a in st.ants_of(1 - player)
                   if a.is_alive() and hex_distance(x, y, a.x, a.y) <= 3))


def _dist_to_enemy_base(player: int, x: int, y: int) -> int:
    from SDK.utils.constants import PLAYER_BASES
    from SDK.utils.geometry import hex_distance
    ex, ey = PLAYER_BASES[1 - player]
    return int(hex_distance(x, y, ex, ey))


def _dist_to_my_base(player: int, x: int, y: int) -> int:
    from SDK.utils.constants import PLAYER_BASES
    from SDK.utils.geometry import hex_distance
    bx, by = PLAYER_BASES[player]
    return int(hex_distance(x, y, bx, by))


def _pool(jobs: int):
    """spawn 池；initializer 是**本模块**的 `_init`（引擎 + 位置网各进程自己加载）。

    ⚠️ 不能用 `counterfactual_probe._pool`：那个 initializer 只设 `cp._O`，不建位置网。
    """
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    return ctx.Pool(jobs, initializer=_init)


# ── 单决策点 ────────────────────────────────────────────────────────────
def probe_dp(st, player: int, rnd: int, seed: int) -> dict:
    o = _O
    t0 = time.time()
    row = dict(ok=True, group="lightning", cls=LIGHT, player=int(player),
               seed=int(seed), **cp.env_of(st, player, o))   # env_of 自带 round/hp_diff/coins/cd 等

    # ① HOLD 分支（两支共用）
    g_h = cp.rollout_to_end(st.clone(), player, None)[0]
    row["g_hold"] = int(g_h)

    # ② 位置网 argmax 分支
    am = _action_map(st, player)
    cells = o["CELLS_VALID"]
    ranked = sorted(((-float(am[x][y]), int(x), int(y)) for (x, y) in cells))
    top = [(x, y) for (_, x, y) in ranked]
    # 该局面的合法格数（闪电：非 VOID ∧ can_apply）
    legal_cells = [(x, y) for (x, y) in top if st.can_apply_operation(player, _lightning_op(x, y))]
    row["n_legal"] = len(legal_cells)
    if not legal_cells:
        return {"ok": False, "reason": "no_legal_cell", "seed": int(seed), "round": int(rnd),
                "player": int(player)}
    px, py = legal_cells[0]
    act = (int(o["OperationType"].USE_LIGHTNING_STORM), int(px), int(py))
    s_applied, applied = cp._apply_and_check(st, player, act, o)
    row["applied"] = bool(applied)
    row["pos_op"] = [int(px), int(py)]
    row["pos_am"] = float(am[px][py])
    row["pos_n_hit"] = _n_hit(st, player, px, py)
    row["pos_dist_enemy_base"] = _dist_to_enemy_base(player, px, py)
    row["pos_dist_my_base"] = _dist_to_my_base(player, px, py)
    row["pos_gap_top2"] = float(am[legal_cells[0][0]][legal_cells[0][1]]
                                - am[legal_cells[1][0]][legal_cells[1][1]]) \
        if len(legal_cells) > 1 else 0.0
    row["d_argmax"] = int(cp.rollout_to_end(s_applied, player, None)[0] - g_h)

    # ③ 敌蚁最多格分支（探针主口径，确定性；用于复现 + 配对对照）
    act_em, info_em = cp.pick_action(st, player, LIGHT, o, rng=None)
    if act_em is not None:
        ex, ey = int(act_em[1]), int(act_em[2])
        s_em, applied_em = cp._apply_and_check(st, player, act_em, o)
        row["applied_em"] = bool(applied_em)
        row["em_op"] = [ex, ey]
        row["em_n_hit"] = int(info_em.get("n_hit", _n_hit(st, player, ex, ey)))
        row["em_dist_enemy_base"] = _dist_to_enemy_base(player, ex, ey)
        row["em_dist_my_base"] = _dist_to_my_base(player, ex, ey)
        row["em_am"] = float(am[ex][ey])
        # 敌蚁最多格在位置网排序里的名次（1 = 位置网也认为它最好）
        row["em_rank_in_pos"] = int(next((i + 1 for i, c in enumerate(legal_cells)
                                          if c == (ex, ey)), 0))
        row["same_cell"] = bool((ex, ey) == (px, py))
        row["g_em"] = int(cp.rollout_to_end(s_em, player, None)[0])
        row["d_em"] = int(row["g_em"] - g_h)
        row["d_argmax_minus_em"] = int(row["d_argmax"] - row["d_em"])
    else:
        row["same_cell"] = False
        row["em_op"] = None

    row["ms"] = round((time.time() - t0) * 1000.0, 2)
    row["n_roll"] = 3
    return row


# ── 抽样（逐位复现 counterfactual_probe.py 的 plan）─────────────────────
def _probe_one(args) -> list:
    seed, dps = args
    rp = cp.Replayer(seed, _O)
    need = {(int(r), int(pl)) for (r, pl) in dps}
    rows = []
    for r, st, who in rp.states():
        pl = 0 if who == "p0" else 1
        if st.terminal or (int(r), pl) not in need:
            continue
        rr = probe_dp(st, pl, r, seed)
        rows.append(rr)
    return rows


def build_plan(cen: list, n_want: int, seed: int) -> dict:
    """照抄 `counterfactual_probe.main()` 的 probe 分支：**同一个 rng 顺序**（ALL_CLASSES 0..22）。

    只保留类 17 的清单；但 rng 必须按原顺序把前面各类的 `choice` 都抽掉，才能逐位复现。
    """
    tot = Counter()
    for rec in cen:
        for k, v in rec["counts"].items():
            tot[int(k)] += int(v)
    rng = np.random.default_rng(seed)
    out = {}
    for cls in cp.ALL_CLASSES:
        n_avail = tot.get(cls, 0)
        if n_avail == 0:
            continue
        want = min(n_want, n_avail)
        games = [(rec["seed"], len(rec["dps"].get(cls, []))) for rec in cen]
        games = [(s, k) for (s, k) in games if k > 0]
        alloc = {s: 0 for (s, _) in games}
        if games:
            quotas = {s: want * k / n_avail for (s, k) in games}
            for s in quotas:
                alloc[s] = int(math.floor(quotas[s]))
            rem = want - sum(alloc.values())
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
        picked = {}
        for rec in cen:
            s = rec["seed"]
            k = alloc.get(s, 0)
            if k <= 0:
                continue
            lst = rec["dps"].get(cls, [])
            idx = rng.choice(len(lst), size=min(k, len(lst)), replace=False)
            picked[s] = [tuple(int(y) for y in lst[int(i)]) for i in idx]
        if cls == LIGHT:
            out = picked
            print(f"[plan] 类 17 合法 {n_avail} → 抽 {sum(len(v) for v in picked.values())} "
                  f"（{len(picked)} 局）", flush=True)
    return out


# ── 统计 ────────────────────────────────────────────────────────────────
def stat(vals):
    return cp.stat(vals)


def paired(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    se = d.std(ddof=1) / math.sqrt(d.size) if d.size > 1 else 0.0
    t = cp._t975(d.size)
    return dict(n=int(d.size), mean=float(d.mean()), std=float(d.std(ddof=1)) if d.size > 1 else 0.0,
                ci_lo=float(d.mean() - t * se), ci_hi=float(d.mean() + t * se),
                pos=float((d > 0).mean()), neg=float((d < 0).mean()), zero=float((d == 0).mean()))


def analyze(rows, n_want: int):
    L = []
    ok = [r for r in rows if r.get("ok")]
    bad = [r for r in rows if not r.get("ok")]
    ok_n = [r for r in ok if r.get("applied", True) and r.get("applied_em", True)]
    L.append("=" * 122)
    L.append("=== 位置网 argmax 闪电落点的反事实差分（档 1a，双方 HOLD 到终局，己方视角 HP） ===")
    L.append("=" * 122)
    L.append(f"n(决策点)={len(ok)}  生效={len(ok_n)}  "
             f"位置网支未生效={sum(1 for r in ok if not r.get('applied', True))}  "
             f"敌蚁最多支未生效={sum(1 for r in ok if not r.get('applied_em', True))}  "
             f"抽点失败={len(bad)}")
    if bad:
        L.append(f"  失败明细: {dict(Counter(r.get('reason', '?') for r in bad))}")
    L.append(f"位置网前向+3 条 rollout 的单点耗时: mean={np.mean([r['ms'] for r in ok]):.0f} ms（串行）")

    d_pos = [r["d_argmax"] for r in ok]
    d_em = [r.get("d_em") for r in ok if "d_em" in r]
    sp, sem = stat(d_pos), stat(d_em)

    L.append("")
    L.append("--- 三种落点口径并排（同 250 个决策点）---")
    L.append(f"{'落点口径':<26}{'n':>5}{'Δ mean':>10}{'std':>8}{'95%CI':>22}"
             f"{'正%':>7}{'负%':>7}{'零%':>7}{'中位':>8}")
    L.append(f"{'敌蚁最多格（探针主口径·重算）':<26}{sem['n']:>5}{sem['mean']:>+10.3f}"
             f"{sem['std']:>8.3f}   [{sem['ci_lo']:>+7.3f},{sem['ci_hi']:>+7.3f}]"
             f"{sem['pos'] * 100:>6.1f}%{sem['neg'] * 100:>6.1f}%{sem['zero'] * 100:>6.1f}%"
             f"{sem['med']:>+8.3f}")
    L.append(f"{'位置网 argmax':<26}{sp['n']:>5}{sp['mean']:>+10.3f}"
             f"{sp['std']:>8.3f}   [{sp['ci_lo']:>+7.3f},{sp['ci_hi']:>+7.3f}]"
             f"{sp['pos'] * 100:>6.1f}%{sp['neg'] * 100:>6.1f}%{sp['zero'] * 100:>6.1f}%"
             f"{sp['med']:>+8.3f}")
    L.append(f"{'随机合法格（探针已测，非本跑）':<26}{250:>5}{ANCHOR_RAND_MEAN:>+10.3f}"
             f"{'—':>8}{'—':>22}{'—':>7}{'—':>7}{'—':>7}{'—':>8}")
    L.append("")
    L.append(f"  探针档 1a 记录值（`docs/counterfactual_probe_20261112.md` §4.3）："
             f"敌蚁最多格 {ANCHOR_EM_MEAN:+.3f}±{ANCHOR_EM_CI:.3f}、随机格 {ANCHOR_RAND_MEAN:+.3f}、"
             f"差 {ANCHOR_DIFF:+.3f}±{ANCHOR_DIFF_CI:.3f}")
    L.append(f"  本次重算敌蚁最多格 = {sem['mean']:+.3f}"
             f"（与记录值差 {sem['mean'] - ANCHOR_EM_MEAN:+.3f}；"
             f"{'逐位复现 ✅' if abs(sem['mean'] - ANCHOR_EM_MEAN) < 1e-6 else '不一致 ⚠️'}）")

    t_pos = sp["mean"] / sp["se"] if sp["se"] > 0 else float("inf")
    half = sp["ci_hi"] - sp["mean"]
    L.append("")
    L.append(f"  位置网 argmax：Δ = {sp['mean']:+.3f} ± {half:.3f} HP"
             f"（95%CI [{sp['ci_lo']:+.3f}, {sp['ci_hi']:+.3f}]），t = {t_pos:+.2f}，"
             f"n = {sp['n']}，正 {sp['pos'] * 100:.1f}%")
    L.append(f"  与「敌蚁最多格」的差（同点配对）：{ANCHOR_EM_MEAN:+.3f} − {sp['mean']:+.3f} = "
             f"**{ANCHOR_EM_MEAN - sp['mean']:+.3f} HP**（= 落点还有多少可榨，正 = 位置网更差）")
    L.append(f"  与「随机合法格」的差：{sp['mean']:+.3f} − {ANCHOR_RAND_MEAN:+.3f} = "
             f"**{sp['mean'] - ANCHOR_RAND_MEAN:+.3f} HP**（正 = 位置网比随机好）")
    if sp["mean"] - ANCHOR_RAND_MEAN > 0 and ANCHOR_EM_MEAN > sp["mean"]:
        frac = sp["mean"] - ANCHOR_RAND_MEAN
        L.append(f"  ⇒ 位置网落点捕获了「随机→最优」这条落点价值（{ANCHOR_DIFF:+.3f} HP）的 "
                 f"{100 * frac / ANCHOR_DIFF:.0f}%，剩下的 {100 * (1 - frac / ANCHOR_DIFF):.0f}% 没榨到。")

    # 配对差（argmax − 敌蚁最多）
    pr = [r["d_argmax_minus_em"] for r in ok if "d_argmax_minus_em" in r]
    if pr:
        pd = paired([r["d_argmax"] for r in ok if "d_argmax_minus_em" in r],
                    [r["d_em"] for r in ok if "d_argmax_minus_em" in r])
        L.append("")
        L.append(f"  同点配对差（位置网 argmax − 敌蚁最多）：{pd['mean']:+.3f} ± "
                 f"{(pd['ci_hi'] - pd['mean']):.3f} HP（95%CI [{pd['ci_lo']:+.3f}, {pd['ci_hi']:+.3f}]，"
                 f"n={pd['n']}），正 {pd['pos'] * 100:.1f}% / 负 {pd['neg'] * 100:.1f}% / "
                 f"零 {pd['zero'] * 100:.1f}%")

    # 胜负口径
    L.append("")
    L.append("--- 胜负口径（终局血差 > 0 记赢）---")
    for name, key in (("位置网 argmax", "d_argmax"), ("敌蚁最多格", "d_em")):
        rs = [r for r in ok if key in r]
        if not rs:
            continue
        g = [r["g_hold"] for r in rs]
        ga = [r["g_hold"] + r[key] for r in rs]
        L.append(f"  {name:<14} n={len(rs):>4}  赢率(闪电)={np.mean([x > 0 for x in ga]) * 100:5.1f}%  "
                 f"赢率(HOLD)={np.mean([x > 0 for x in g]) * 100:5.1f}%  "
                 f"输→赢={np.mean([(a > 0) and (h <= 0) for a, h in zip(ga, g)]) * 100:5.1f}%  "
                 f"赢→输={np.mean([(a <= 0) and (h > 0) for a, h in zip(ga, g)]) * 100:5.1f}%")

    # ── 交叉读数 ──
    L.append("")
    L.append("=" * 122)
    L.append("=== 交叉读数：与「敌蚁最多格」的重合率 / 命中数 / 离敌基地距离 ===")
    L.append("=" * 122)
    both = [r for r in ok if "em_op" in r and r["em_op"]]
    if both:
        same = np.mean([r["same_cell"] for r in both])
        L.append(f"  两者是**同一个格**的比例 = {same * 100:.1f}%（n={len(both)}）")
        try:
            from SDK.utils.geometry import hex_distance
            dd = np.array([hex_distance(r["pos_op"][0], r["pos_op"][1],
                                        r["em_op"][0], r["em_op"][1]) for r in both], dtype=float)
            L.append(f"  两个落点之间的六边形距离：mean={dd.mean():.2f} 中位={np.median(dd):.1f} "
                     f"远处(>3) 占 {100 * (dd > 3).mean():.0f}%")
        except Exception:  # noqa: BLE001
            pass
        ranks = np.array([r["em_rank_in_pos"] for r in both if r["em_rank_in_pos"] > 0], dtype=float)
        nleg = float(np.mean([r["n_legal"] for r in both]))
        if ranks.size:
            L.append(f"  敌蚁最多格在位置网排序里的名次：mean={ranks.mean():.1f} 中位={np.median(ranks):.0f} "
                     f"前1={100 * (ranks <= 1).mean():.1f}% 前3={100 * (ranks <= 3).mean():.1f}% "
                     f"前10={100 * (ranks <= 10).mean():.1f}%"
                     f"（若位置网对此完全无信息，随机基线：前1={100 / nleg:.1f}% "
                     f"前3={300 / nleg:.1f}% 前10={1000 / nleg:.1f}%）")
        L.append(f"  命中敌蚁数：位置网 argmax mean={np.mean([r['pos_n_hit'] for r in both]):.2f} "
                 f"（零命中 {100 * np.mean([r['pos_n_hit'] == 0 for r in both]):.1f}%） vs "
                 f"敌蚁最多格 mean={np.mean([r['em_n_hit'] for r in both]):.2f}")
        L.append(f"  合法格数 |legal|：mean={np.mean([r['n_legal'] for r in both]):.1f}")
        for name, key in (("位置网 argmax", "pos_dist_enemy_base"), ("敌蚁最多格", "em_dist_enemy_base")):
            v = np.array([r[key] for r in both], dtype=float)
            L.append(f"  离**敌方基地**距离（{name}）：mean={v.mean():.2f} 中位={np.median(v):.1f} "
                     f"≤4 占 {100 * (v <= 4).mean():.0f}%，分位 "
                     f"p10={np.percentile(v, 10):.0f}/p25={np.percentile(v, 25):.0f}"
                     f"/p50={np.percentile(v, 50):.0f}/p75={np.percentile(v, 75):.0f}"
                     f"/p90={np.percentile(v, 90):.0f}")
        v = np.array([r["pos_dist_enemy_base"] for r in both], dtype=float)
        L.append(f"  历史读数（A1 32 局 n=360 次实战闪电）mean={HIST_DIST_MEAN} 中位={HIST_DIST_MED:.0f}"
                 f" ⇒ 本次 {'复现' if abs(v.mean() - HIST_DIST_MEAN) < 0.8 else '未复现'}")

        # argmax 格本身有多"必胜"：位置网打分与 Δ 的关系
        try:
            c = np.corrcoef([r["pos_am"] for r in both], [r["d_argmax"] for r in both])[0, 1]
            L.append(f"  corr(位置网在 argmax 格的打分, Δ_argmax) = {c:+.3f}")
        except Exception:  # noqa: BLE001
            pass

    # 分回合段 / 分命中数（argmax 支）
    L.append("")
    L.append("--- 位置网 argmax 支的分布细节（Δ 按回合段 / 命中数）---")
    for lo, hi, name in ((0, 100, "r<100"), (100, 200, "100≤r<200"),
                         (200, 300, "200≤r<300"), (300, 999, "r≥300")):
        ss = stat([r["d_argmax"] for r in ok if lo <= r["round"] < hi])
        if ss["n"]:
            L.append(f"  {name:<12} n={ss['n']:>4} mean={ss['mean']:+7.3f} std={ss['std']:6.3f} "
                     f"正={ss['pos'] * 100:5.1f}%")
    for lo, hi, name in ((0, 1, "命中0"), (1, 3, "命中1-2"), (3, 6, "命中3-5"), (6, 99, "命中≥6")):
        ss = stat([r["d_argmax"] for r in ok if lo <= r["pos_n_hit"] < hi])
        if ss["n"]:
            L.append(f"  {name:<12} n={ss['n']:>4} mean={ss['mean']:+7.3f} std={ss['std']:6.3f} "
                     f"正={ss['pos'] * 100:5.1f}%")
    for name, key in (("回合", "round"), ("当前血差", "hp_diff"), ("我方金币", "coins"),
                      ("敌蚁数", "n_ant_opp")):
        try:
            c = np.corrcoef([r[key] for r in ok], [r["d_argmax"] for r in ok])[0, 1]
            L.append(f"  corr(Δ_argmax, {name}) = {c:+.3f}")
        except Exception:  # noqa: BLE001
            pass

    # 结论行
    L.append("")
    L.append("=" * 122)
    L.append("=== 判据（任务书）===")
    L.append("=" * 122)
    gap = ANCHOR_EM_MEAN - sp["mean"]
    if sp["mean"] >= ANCHOR_EM_MEAN - 0.5:
        verdict = "位置网落点 ≈ 最优启发式 ⇒ 落点不是瓶颈"
    elif sp["mean"] <= ANCHOR_RAND_MEAN + 0.5:
        verdict = ("位置网落点 ≈ 随机 ⇒ 位置网闪电通道在反事实口径下没学到东西"
                   "（与离线 Spearman 读数对不上，照实说）")
    else:
        verdict = f"介于两者之间 ⇒ 比随机好 {sp['mean'] - ANCHOR_RAND_MEAN:+.2f} HP、比最优差 {gap:+.2f} HP"
    L.append(f"  Δ_argmax={sp['mean']:+.3f} HP｜敌蚁最多 {ANCHOR_EM_MEAN:+.3f}｜随机 {ANCHOR_RAND_MEAN:+.3f}"
             f" ⇒ {verdict}")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "analyze"], default="probe")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--in", dest="inp", default="")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    if args.mode == "probe":
        from counterfactual_probe import _all_seeds
        seeds = _all_seeds(args.limit)
        t0 = time.time()
        with _pool(args.jobs) as pool:
            cen = pool.map(cp._census_one, seeds)
        print(f"[probe] census {len(seeds)} 局 {time.time() - t0:.1f}s", flush=True)
        plan = build_plan(cen, args.n, args.seed)
        tasks = [(s, plan[s]) for s in sorted(plan) if plan[s]]
        print(f"[probe] {len(tasks)} 局有活, 决策点 {sum(len(v) for v in plan.values())}",
              flush=True)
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
        # 顺手打一份报告（方便 run_logged 的 output.log 里直接看到）
        print("\n".join(analyze(rows, args.n)))
        return

    rows = json.loads(Path(args.inp).read_text(encoding="utf-8"))
    txt = "\n".join(analyze(rows, args.n))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(txt + "\n", encoding="utf-8")
        print(f"[analyze] -> {args.report}")
    print(txt)


if __name__ == "__main__":
    main()
