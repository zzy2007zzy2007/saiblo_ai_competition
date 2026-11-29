# -*- coding: utf-8 -*-
"""**落点探针**：反事实口径下量 E3 小位置网的「落点价值」，与 incumbent 配对对比。

计划：`docs/plan_e3_landing_probe_20261117.md`；结果：`docs/e3_landing_probe_20261117.md`
框架来源：`code/test_match/counterfactual_probe.py`（**直接 import 复用**，不改它）；
闪电单类版本见 `code/test_match/counterfactual_posnet_lightning.py`（本脚本是它的**双类 + 多先验**版）。

问题
----
E3（`checkpoints/posnet_rng_smallgeo_20261117.pt`，58,584 参数，6×32 从零训 + geo12）在**静态 OOF**
上把 incumbent 打得很难看（捕获率 +0.364 vs −0.119）。但部署搜索真正吃的是「**argmax 那一格**」，
而静态指标是「12 格排序的捕获率」—— **静态好 ≠ 落点好**。本探针量落点：

  对决策点 s、动作类 c（**17 闪电** / **0 建塔**）、先验 π（给出 action_map[24,19,19]）：
    x*(π)  = π[c] 在**该 dp 的合法格**上的 argmax（并列按 (x,y) 字典序）
    Γ(s,x) = 施加 x 之后**双方 HOLD** 到终局的己方视角血差 hp_self − hp_opp
    Δ(x)   = Γ(s,x) − Γ(s,HOLD)
  ⇒ 落点价值 = Δ(x*(π))，**同一个 dp 上跨先验配对**

四个臂（同一 dp 上全跑）
----------------------
  ① `inc`      = incumbent `posnet_A_k5_m32`（三网 ckpt 的 pos 前向，**部署实际用的**）
  ② `e3`       = E3（28 board + 12 现算 geo）
  ③ `geo0`     = E3 但 12 张几何图**置 0**（消融：几何通道贡献了多少；不是 G 臂，G 权重没落盘）
  ④ `heur`     = 探针主口径的确定性启发式（闪电 = 敌蚁最多格；建塔 = STRATEGIC_BUILD_ORDER 首个合法格）
                 —— 闪电这一支的已知锚点是 **+4.100 HP**，用来确认框架没跑偏

判据（上镜像 A/B 的闸门）
-----------------------
`E3 − incumbent` 的**按 dp 配对差 95%CI 排除 0 且 mean > 0**。不满足 ⇒ 照实写"落点价值没有更优"。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
& $py -u code/test_match/probe_landing_e3.py --mode probe --jobs 4 --n 20 --games 96 `
    --out training_history/runs/e3_landing/rows.json
& $py -u code/test_match/probe_landing_e3.py --mode analyze `
    --in training_history/runs/e3_landing/rows.json --report training_history/runs/e3_landing/report.txt
```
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

import counterfactual_probe as cp  # noqa: E402  复用 Replayer / rollout / stat / pick_action

INC_CKPT = str(ROOT / "checkpoints" / "posnet_A_k5_m32.pt")
E3_CKPT = str(ROOT / "checkpoints" / "posnet_rng_smallgeo_20261117.pt")
CLASSES = (17, 0)                      # 闪电 / 建塔
CLASS_NAME = {17: "闪电(17)", 0: "建塔(0)"}
R_MIN, R_MAX = 60, 400                 # 「中局」：回合 ∈ [60,400)
MAX_TRIES = 6                          # 某臂的 argmax 施加不生效时，按排名往后最多试几格

# 已知锚点（`docs/counterfactual_probe_20261112.md` §4.3/§11，n=250，collect_v2_s1 全量）
ANCHOR_LIGHT_HEUR = 4.100
ANCHOR_LIGHT_INC = 3.724
ANCHOR_LIGHT_RAND = 1.780


# ── worker 全局（spawn 后各自初始化）─────────────────────────────────────
_O = None
_INC = None
_E3 = None
_FE = None
_ZEROS = None


def _init():
    global _O, _INC, _E3, _FE, _ZEROS
    import torch
    torch.set_num_threads(1)
    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.az_intent.pos_small import load_pos_small
    from my_ai.fireable_features import FeatureExtractor

    _O = cp._engine()
    cp._O = _O                       # `cp._census_one` 在本进程里也要能用
    _c, _inc, _v = load_three_models(INC_CKPT)
    _inc.eval()
    _INC = _inc
    _E3 = load_pos_small(E3_CKPT)
    _FE = FeatureExtractor(max_actions=96)
    _ZEROS = np.zeros(96)


def _feat_maps(st, player: int, cls: int):
    """`am` 的取格口径：解码器自己的 `position_mask[cls]`（= 合法格，**已含**可执行性）。"""
    from my_ai.decoder import make_position_masks
    pm = make_position_masks(st, player, intent_decoding=True)
    return pm[cls], pm


def _arm_from_am(st, player: int, cls: int, am: np.ndarray, mask) -> dict:
    """在 `mask` 的合法格上按 `am[cls]` 降序取第一个**真能生效**的格。

    返回 dict(x, y, applied, tries, rank, g=Γ, n_legal)。`rank` = 在合法格里的 1-based 名次。
    """
    o = _O
    OT = o["OperationType"]
    ot = OT.USE_LIGHTNING_STORM if cls == 17 else OT.BUILD_TOWER
    cells = np.argwhere(mask)
    if len(cells) == 0:
        return dict(applied=False, reason="no_legal_cell", n_legal=0)
    ch = am[cls]
    vals = ch[cells[:, 0], cells[:, 1]]
    order = np.argsort(-vals, kind="stable")          # 稳定排序 ⇒ 并列按 (x,y)（argwhere 行主序）
    tried = 0
    for k in order:
        x, y = int(cells[k][0]), int(cells[k][1])
        act = (int(ot), x, y)
        s_applied, applied = cp._apply_and_check(st, player, act, o)
        tried += 1
        if applied:
            return dict(x=x, y=y, applied=True, tries=tried, rank=int(k) + 1,
                        n_legal=int(len(cells)), g=int(cp.rollout_to_end(s_applied, player, None)[0]),
                        am_val=float(vals[k]))
        if tried >= MAX_TRIES:
            break
    return dict(applied=False, reason="not_applied", tries=tried, n_legal=int(len(cells)))


def _arm_from_act(st, player: int, act, o: dict) -> dict:
    """启发式臂：已知的确定性动作 → 施加 + rollout。"""
    if act is None:
        return dict(applied=False, reason="no_act")
    s_applied, applied = cp._apply_and_check(st, player, act, o)
    if not applied:
        return dict(applied=False, reason="not_applied")
    return dict(x=int(act[1]), y=int(act[2]), applied=True,
                g=int(cp.rollout_to_end(s_applied, player, None)[0]))


def _rank_of(cell_xy, am: np.ndarray, cls: int, mask) -> int:
    """`cell_xy` 在 `am[cls]` 合法格排序里的 1-based 名次（0 = 不在合法格里）。"""
    if cell_xy is None:
        return 0
    cells = np.argwhere(mask)
    if not len(cells):
        return 0
    vals = am[cls][cells[:, 0], cells[:, 1]]
    order = np.argsort(-vals, kind="stable")
    for i, k in enumerate(order):
        if int(cells[k][0]) == int(cell_xy[0]) and int(cells[k][1]) == int(cell_xy[1]):
            return i + 1
    return 0


def _n_hit(st, player: int, x: int, y: int) -> int:
    from SDK.utils.geometry import hex_distance
    return int(sum(1 for a in st.ants_of(1 - player)
                   if a.is_alive() and hex_distance(x, y, a.x, a.y) <= 3))


def _dist_enemy_base(player: int, x: int, y: int) -> int:
    from SDK.utils.constants import PLAYER_BASES
    from SDK.utils.geometry import hex_distance
    ex, ey = PLAYER_BASES[1 - player]
    return int(hex_distance(x, y, ex, ey))


# ── 单决策点 ────────────────────────────────────────────────────────────
def probe_dp(st, player: int, cls: int, rnd: int, seed: int) -> dict:
    o = _O
    import torch
    t0 = time.time()
    row = dict(ok=True, cls=int(cls), group=cp.GROUP[cls], player=int(player),
               seed=int(seed), **cp.env_of(st, player, o))   # env_of 自带 round/hp_diff/coins/cd 等
    assert int(row["round"]) == int(rnd), f"env_of 的 round={row['round']} ≠ {rnd}"

    # ① HOLD 基线
    g_hold = int(cp.rollout_to_end(st.clone(), player, None)[0])
    row["g_hold"] = g_hold

    # ② 三个网络先验的 action_map（board 编码口径 = 采集/训练时同一个调用）
    obs = _FE.encode_observation(st, player, _ZEROS)
    board = np.asarray(obs["board"], dtype=np.float32)
    t_fwd = time.time()
    with torch.no_grad():
        am_inc = _INC(torch.from_numpy(board)[None],
                      torch.from_numpy(np.asarray(obs["stats"], np.float32))[None]
                      )["action_map"][0].detach().cpu().numpy()
    am_e3 = _E3.action_map_obs(obs, player)
    am_geo0 = _E3.action_map_obs(obs, player, geo_scale=0.0)
    row["ms_fwd"] = round((time.time() - t_fwd) * 1000.0, 2)

    mask, pm = _feat_maps(st, player, cls)
    arms = {"inc": am_inc, "e3": am_e3, "geo0": am_geo0}
    for name, am in arms.items():
        a = _arm_from_am(st, player, cls, am, mask)
        a["d"] = (a["g"] - g_hold) if a.get("applied") else None
        a.pop("g", None)
        for k, v in a.items():                       # d → `d_{name}`；其余 → `{name}_{k}`
            row[(f"d_{name}" if k == "d" else f"{name}_{k}")] = v
    row["n_legal"] = int(len(np.argwhere(mask)))

    # ③ 启发式臂（探针主口径；闪电 = 敌蚁最多格 / 建塔 = STRATEGIC_BUILD_ORDER 首个合法格）
    act, info = cp.pick_action(st, player, cls, o, rng=None)
    h = _arm_from_act(st, player, act, o)
    h["d"] = (h["g"] - g_hold) if h.get("applied") else None
    h.pop("g", None)
    for k, v in h.items():
        row[(f"d_heur" if k == "d" else f"heur_{k}")] = v

    # ④ 交叉读数（落点位置/命中/名次）
    for name in ("inc", "e3", "geo0"):
        x, y = row.get(f"{name}_x"), row.get(f"{name}_y")
        if row.get(f"{name}_applied") and x is not None:
            row[f"{name}_n_hit"] = _n_hit(st, player, x, y) if cls == 17 else 0
            row[f"{name}_dist_enemy_base"] = _dist_enemy_base(player, x, y)
    e3_cell = (row.get("e3_x"), row.get("e3_y")) if row.get("e3_applied") else None
    inc_cell = (row.get("inc_x"), row.get("inc_y")) if row.get("inc_applied") else None
    geo0_cell = (row.get("geo0_x"), row.get("geo0_y")) if row.get("geo0_applied") else None
    row["same_e3_inc"] = bool(e3_cell is not None and e3_cell == inc_cell)
    row["same_e3_geo0"] = bool(e3_cell is not None and e3_cell == geo0_cell)
    row["e3_rank_in_inc"] = _rank_of(e3_cell, am_inc, cls, mask)
    row["inc_rank_in_e3"] = _rank_of(inc_cell, am_e3, cls, mask)
    row["geo0_rank_in_e3"] = _rank_of(geo0_cell, am_e3, cls, mask)

    row["ms"] = round((time.time() - t0) * 1000.0, 2)
    row["n_roll"] = 1 + sum(1 for k in ("inc", "e3", "geo0", "heur") if row.get(f"{k}_applied"))
    return row


def _probe_one(args) -> list:
    seed, dps = args
    rp = cp.Replayer(seed, _O)
    need = defaultdict(list)
    for cls, lst in dps.items():
        for (r, pl) in lst:
            need[(int(r), int(pl))].append(int(cls))
    rows = []
    for r, st, who in rp.states():
        pl = 0 if who == "p0" else 1
        cls_list = need.get((int(r), pl))
        if cls_list and not st.terminal:
            for cls in cls_list:
                rows.append(probe_dp(st, pl, int(cls), int(r), int(seed)))
    return rows


# ── 逐格模式：把「合法格全枚举」的 Δ 当真值，量每个先验的**排序/捕获率** ──────
def probe_dp_cells(st, player: int, cls: int, rnd: int, seed: int) -> dict:
    """对一个 dp 枚举**全部合法格**的 Δ（每格一条 HOLD-to-end rollout），
    然后看每个先验在这些格上的排序有多好。

    这是「静态 OOF 捕获率」的**终点血差版**：同一个量（capture rate / Spearman / top1），
    但标签从 `Δhp_us@32` 换成反事实 `Δhp_terminal` ⇒ 可以正面回答"静态好 ≠ 落点好"。
    """
    import torch
    o = _O
    t0 = time.time()
    mask, pm = _feat_maps(st, player, cls)
    cells = np.argwhere(mask)
    if len(cells) == 0:
        return dict(ok=False, reason="no_legal_cell", seed=int(seed), round=int(rnd),
                    player=int(player), cls=int(cls))
    OT = o["OperationType"]
    ot = OT.USE_LIGHTNING_STORM if cls == 17 else OT.BUILD_TOWER
    g_hold = int(cp.rollout_to_end(st.clone(), player, None)[0])

    obs = _FE.encode_observation(st, player, _ZEROS)
    board = np.asarray(obs["board"], dtype=np.float32)
    with torch.no_grad():
        am_inc = _INC(torch.from_numpy(board)[None],
                      torch.from_numpy(np.asarray(obs["stats"], np.float32))[None]
                      )["action_map"][0].detach().cpu().numpy()
    am_e3 = _E3.action_map_obs(obs, player)
    am_geo0 = _E3.action_map_obs(obs, player, geo_scale=0.0)

    ds, kept = [], []
    for (x, y) in cells:
        s_applied, applied = cp._apply_and_check(st, player, (int(ot), int(x), int(y)), o)
        if not applied:
            continue
        ds.append(int(cp.rollout_to_end(s_applied, player, None)[0]) - g_hold)
        kept.append((int(x), int(y)))
    kept = np.asarray(kept, dtype=np.int64)
    v_inc = am_inc[cls][kept[:, 0], kept[:, 1]].astype(np.float64)
    v_e3 = am_e3[cls][kept[:, 0], kept[:, 1]].astype(np.float64)
    v_geo0 = am_geo0[cls][kept[:, 0], kept[:, 1]].astype(np.float64)
    return dict(ok=True, cls=int(cls), player=int(player), seed=int(seed),
                **cp.env_of(st, player, o),                     # env_of 自带 round
                n_legal=int(len(kept)), g_hold=g_hold, d=[int(v) for v in ds],
                v_inc=v_inc.tolist(), v_e3=v_e3.tolist(), v_geo0=v_geo0.tolist(),
                ms=round((time.time() - t0) * 1000.0, 2))


def _probe_cells_one(args) -> list:
    seed, dps = args
    rp = cp.Replayer(seed, _O)
    need = defaultdict(list)
    for cls, lst in dps.items():
        for (r, pl) in lst:
            need[(int(r), int(pl))].append(int(cls))
    rows = []
    for r, st, who in rp.states():
        pl = 0 if who == "p0" else 1
        cls_list = need.get((int(r), pl))
        if cls_list and not st.terminal:
            for cls in cls_list:
                rows.append(probe_dp_cells(st, pl, int(cls), int(r), int(seed)))
    return rows


def _rankdata(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    rk = np.empty(len(v), float)
    rk[order] = np.arange(len(v))
    return rk


def _spear(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = _rankdata(np.asarray(x, float))
    ry = _rankdata(np.asarray(y, float))
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def _arm_metrics(d: np.ndarray, v: np.ndarray) -> dict:
    """单 dp 上某先验的落点读数（与 `train_pos_rng.dp_metrics` 同构）。"""
    n = len(d)
    if n < 3 or np.allclose(d, d[0]):
        return dict(cap=float("nan"), rho=float("nan"), top1=float("nan"), pct=float("nan"),
                    d_argmax=float("nan"))
    i = int(np.argmax(v))
    d_arg = float(d[i])
    dmax = float(d.max())
    dmean = float(d.mean())
    denom = dmax - dmean
    cap = (d_arg - dmean) / denom if abs(denom) > 1e-12 else float("nan")
    # 分位：argmax 格的 Δ 在全部合法格 Δ 里的分位（0..1，1 = 最好）
    pct = float((d < d_arg).mean() + 0.5 * (d == d_arg).mean())
    return dict(cap=cap, rho=_spear(v, d), top1=1.0 if i == int(np.argmax(d)) else 0.0,
                pct=pct, d_argmax=d_arg)


def analyze_cells(rows: list, meta: dict | None = None) -> list:
    L = []
    ok = [r for r in rows if r.get("ok")]
    L.append("=" * 126)
    L.append("=== E3 落点探针 · 逐格模式：**终点 HP 标签**上的排序/捕获率（同 `train_pos_rng` 的口径） ===")
    L.append("=" * 126)
    L.append(f"n(决策点)={len(ok)} 失败={sum(1 for r in rows if not r.get('ok'))}  "
             f"每点耗时 mean={np.mean([r['ms'] for r in ok]):.0f} ms（串行，= 合法格数条 rollout）")
    if meta:
        L.append(f"抽样：n_want={meta.get('n')} / seed={meta.get('seed')} / games={meta.get('games')} / "
                 f"回合∈[{meta.get('r_min')},{meta.get('r_max')})"
                 + (f"  ⚠️ 合并 {len(meta['merged'])} 份并去重（上面这行是**第一份**的抽样参数）"
                    if meta.get("merged") else ""))
    L.append("")
    L.append("口径：对每个 dp **枚举全部合法格**，每格一条「施加后双方 HOLD 到终局」的 rollout ⇒ "
             "Δ(格)；再问每个先验 `v = action_map[cls]` 在这批格上的排序质量：")
    L.append("  · `捕获率` = (Δ[argmax_v] − mean Δ) / (max Δ − mean Δ)（1 = 挑到最好；0 = 平均；"
             "负 = 比平均差）")
    L.append("  · `ρ` = Spearman(v, Δ) 跨格 ｜ `top1` = argmax_v 是否就是 Δ 的最大格 ｜ "
             "`分位` = Δ[argmax_v] 在 Δ 分布里的分位")
    L.append("⚠️ 这是**终点血差**标签（反事实），不等于训练用的 `Δhp_us@32`（8 折视界、K=128 条流平均）。")
    for cls in CLASSES:
        rs = [r for r in ok if int(r["cls"]) == cls]
        if not rs:
            continue
        L.append("")
        L.append("─" * 126)
        L.append(f"### 类 {cls}（{CLASS_NAME[cls]}） n={len(rs)} dp / {len({r['seed'] for r in rs})} 局；"
                 f"合法格 mean={np.mean([r['n_legal'] for r in rs]):.1f}；"
                 f"Δ 跨格 std mean={np.mean([np.std(r['d']) for r in rs]):.3f}")
        L.append("")
        L.append(f"{'先验':<22}{'n':>4}{'捕获率 中位':>12}{'捕获率 均值':>12}{'ρ 中位':>10}"
                 f"{'ρ 均值':>10}{'top1':>8}{'分位 中位':>11}{'argmax Δ 均值':>15}")
        for key, name in (("inc", "incumbent posnet_A"), ("e3", "**E3 小 CNN+geo12**"),
                          ("geo0", "E3 但 geo 置 0")):
            ms = [_arm_metrics(np.asarray(r["d"], float), np.asarray(r[f"v_{key}"], float)) for r in rs]
            ms = [m for m in ms if not math.isnan(m["cap"])]
            if not ms:
                L.append(f"{name:<22}{0:>4}   （Δ 全同 ⇒ 无可比性）")
                continue
            cap = np.array([m["cap"] for m in ms])
            rho = np.array([m["rho"] for m in ms])
            L.append(f"{name:<22}{len(ms):>4}{np.median(cap):>+12.3f}{cap.mean():>+12.3f}"
                     f"{np.median(rho):>+10.3f}{rho.mean():>+10.3f}"
                     f"{np.mean([m['top1'] for m in ms]) * 100:>7.1f}%"
                     f"{np.median([m['pct'] for m in ms]):>11.3f}"
                     f"{np.mean([m['d_argmax'] for m in ms]):>+15.3f}")
        # ── 配对：每 dp 上两两相减（同一个 Δ 真值，唯一差别是先验）──
        L.append("")
        L.append("  **按 dp 配对差**（捕获率 / ρ / argmax 的 Δ）：")
        for k1, k2, label in (("e3", "inc", "E3 − incumbent"), ("e3", "geo0", "E3 − geo0")):
            m1 = [_arm_metrics(np.asarray(r["d"], float), np.asarray(r[f"v_{k1}"], float)) for r in rs]
            m2 = [_arm_metrics(np.asarray(r["d"], float), np.asarray(r[f"v_{k2}"], float)) for r in rs]
            keep = [(a, b, r) for a, b, r in zip(m1, m2, rs)
                    if not math.isnan(a["cap"]) and not math.isnan(b["cap"])]
            if len(keep) < 2:
                continue
            for label2, kk in (("捕获率", "cap"), ("ρ", "rho"), ("argmax Δ", "d_argmax")):
                pd = paired([a[kk] for a, _, _ in keep], [b[kk] for _, b, _ in keep])
                cb = cluster_boot(np.array([a[kk] - b[kk] for a, b, _ in keep]),
                                  np.array([r["seed"] for _, _, r in keep]))
                star = "✅" if (pd["ci_lo"] > 0 or pd["ci_hi"] < 0) else "  "
                L.append(f"    {label} · {label2:<9} {pd['mean']:+8.4f} "
                         f"（iid 95%CI [{pd['ci_lo']:+.4f},{pd['ci_hi']:+.4f}]，t={pd['t']:+.2f}，n={pd['n']}；"
                         f"按局 bootstrap [{cb['ci_lo']:+.4f},{cb['ci_hi']:+.4f}]）{star}")
    return L


# ── 抽样（复刻 `counterfactual_probe` 的按局比例分配 + largest-remainder）────
def build_plan(cen: list, n_want: int, seed: int, classes=CLASSES,
               r_min: int = R_MIN, r_max: int = R_MAX) -> dict:
    """每个类各抽 `n_want` 个**中局** dp（回合 ∈ [r_min, r_max)），按各局候选点数比例分配。"""
    out = {}
    rng = np.random.default_rng(seed)
    for cls in classes:
        pool = {}
        for rec in cen:
            lst = [(int(r), int(pl)) for (r, pl) in rec["dps"].get(cls, [])
                   if r_min <= int(r) < r_max]
            if lst:
                pool[rec["seed"]] = lst
        n_avail = sum(len(v) for v in pool.values())
        if n_avail == 0:
            print(f"[plan] 类 {cls}: 0 个中局合法 dp ⇒ 跳过", flush=True)
            continue
        want = min(n_want, n_avail)
        alloc = {s: 0 for s in pool}
        quotas = {s: want * len(v) / n_avail for s, v in pool.items()}
        for s in quotas:
            alloc[s] = int(math.floor(quotas[s]))
        rem = want - sum(alloc.values())
        order = sorted(quotas, key=lambda s: (-(quotas[s] - alloc[s]), s))
        i = 0
        while rem > 0 and order:
            s = order[i % len(order)]
            i += 1
            if alloc[s] < len(pool[s]):
                alloc[s] += 1
                rem -= 1
            elif all(alloc[x] >= len(pool[x]) for x in order):
                break
        picked = {}
        for s, lst in pool.items():
            k = alloc.get(s, 0)
            if k <= 0:
                continue
            idx = rng.choice(len(lst), size=min(k, len(lst)), replace=False)
            picked[s] = [lst[int(j)] for j in idx]
        out[cls] = picked
        print(f"[plan] 类 {cls}（{CLASS_NAME[cls]}）中局合法 {n_avail} → 抽 "
              f"{sum(len(v) for v in picked.values())} dp / {len(picked)} 局", flush=True)
    return out


# ── 统计 ────────────────────────────────────────────────────────────────
def stat(vals) -> dict:
    return cp.stat(vals)


def paired(a, b) -> dict:
    """按 dp 配对差 `a − b`：mean + t-CI（可选按局 cluster bootstrap 见 `cluster_boot`）。"""
    a = np.asarray([x for x in a if x is not None], dtype=float)
    b = np.asarray([x for x in b if x is not None], dtype=float)
    d = a - b
    n = d.size
    if n == 0:
        return dict(n=0)
    se = d.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    t = cp._t975(n)
    return dict(n=int(n), mean=float(d.mean()), std=float(d.std(ddof=1)) if n > 1 else 0.0,
                se=se, ci_lo=float(d.mean() - t * se), ci_hi=float(d.mean() + t * se),
                t=(float(d.mean() / se) if se > 0 else float("inf")),
                pos=float((d > 0).mean()), neg=float((d < 0).mean()), zero=float((d == 0).mean()),
                med=float(np.median(d)))


def cluster_boot(d: np.ndarray, games: np.ndarray, n_boot: int = 4000, seed: int = 0) -> dict:
    """按**局** cluster bootstrap 的配对差 CI（同局决策点相关 ⇒ 比 iid t-CI 稳）。"""
    d = np.asarray(d, float)
    games = np.asarray(games)
    rng = np.random.default_rng(seed)
    uniq = np.unique(games)
    if d.size < 2 or uniq.size < 2:
        return dict(n=int(d.size), mean=float(d.mean()) if d.size else float("nan"),
                    ci_lo=float("nan"), ci_hi=float("nan"), n_games=int(uniq.size))
    idx_by_game = {g: np.where(games == g)[0] for g in uniq}
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, uniq.size, uniq.size)
        sel = np.concatenate([idx_by_game[uniq[i]] for i in pick])
        means[b] = d[sel].mean()
    return dict(n=int(d.size), n_games=int(uniq.size), mean=float(d.mean()),
                ci_lo=float(np.percentile(means, 2.5)), ci_hi=float(np.percentile(means, 97.5)))


ARMS = (("inc", "incumbent posnet_A"), ("e3", "**E3 小 CNN+geo12**"),
        ("geo0", "E3 但 geo 置 0"), ("heur", "启发式（探针主口径）"))


def analyze(rows, meta: dict | None = None) -> list:
    L = []
    ok = [r for r in rows if r.get("ok")]
    L.append("=" * 126)
    L.append("=== E3 落点探针：反事实差分（双方 HOLD 到终局，己方视角 hp_self−hp_opp） ===")
    L.append("=" * 126)
    L.append(f"n(决策点)={len(ok)}  抽点失败={sum(1 for r in rows if not r.get('ok'))}  "
             f"每点耗时 mean={np.mean([r['ms'] for r in ok]):.0f} ms（串行，含 5 条 rollout）")
    if meta:
        L.append(f"抽样：n_want={meta.get('n')} / seed={meta.get('seed')} / "
                 f"games={meta.get('games')} / 回合∈[{meta.get('r_min')},{meta.get('r_max')})  "
                 f"data={meta.get('data')}"
                 + (f"  ⚠️ 合并 {len(meta['merged'])} 份并去重（上面这行是**第一份**的抽样参数）"
                    if meta.get("merged") else ""))
    L.append("")
    L.append("口径：`Δ(x) = Γ(s,x) − Γ(s,HOLD)`；每臂的落点 = 该臂 `action_map[cls]` 在**该 dp 合法格**"
             "上的 argmax（并列按 (x,y)）；「未生效」= 该臂选出的格施加后引擎没变化（已按名次回退试 %d 格）"
             % MAX_TRIES)

    for cls in CLASSES:
        rs = [r for r in ok if int(r["cls"]) == cls]
        if not rs:
            continue
        L.append("")
        L.append("─" * 126)
        L.append(f"### 类 {cls}（{CLASS_NAME[cls]}） n={len(rs)} dp / "
                 f"{len({r['seed'] for r in rs})} 局；合法格数 mean={np.mean([r['n_legal'] for r in rs]):.1f}")
        L.append("")
        L.append(f"{'臂':<24}{'n':>4}{'Δ mean':>10}{'std':>8}{'95%CI（iid t）':>24}"
                 f"{'正%':>7}{'负%':>7}{'零%':>7}{'中位':>8}")
        for key, name in ARMS:
            d = [r.get(f"d_{key}") for r in rs if r.get(f"d_{key}") is not None]
            s = stat(d)
            if not s.get("n"):
                L.append(f"{name:<24}   0   （无有效落点）")
                continue
            L.append(f"{name:<24}{s['n']:>4}{s['mean']:>+10.3f}{s['std']:>8.3f}"
                     f"   [{s['ci_lo']:>+8.3f},{s['ci_hi']:>+7.3f}]"
                     f"{s['pos'] * 100:>6.1f}%{s['neg'] * 100:>6.1f}%{s['zero'] * 100:>6.1f}%"
                     f"{s['med']:>+8.3f}")
        n_inapp = {k: sum(1 for r in rs if r.get(f"{k}_applied") is False) for k, _ in ARMS}
        L.append(f"  未生效数：{n_inapp}")

        # ── 配对差（主判据）──
        L.append("")
        L.append("  **按 dp 配对差**（同一 dp 上两臂相减；正 = 前者更好）：")
        def _pair(k1: str, k2: str, label: str) -> str | None:
            a = [r.get(f"d_{k1}") for r in rs]
            b = [r.get(f"d_{k2}") for r in rs]
            keep = [(x, y) for (x, y) in zip(a, b) if x is not None and y is not None]
            if len(keep) < 2:
                return None
            pd = paired([x for x, _ in keep], [y for _, y in keep])
            games = [r["seed"] for r in rs
                     if r.get(f"d_{k1}") is not None and r.get(f"d_{k2}") is not None]
            cb = cluster_boot(np.array([x - y for x, y in keep]), np.array(games))
            star = "✅" if (pd["ci_lo"] > 0 or pd["ci_hi"] < 0) else "  "
            return (f"    {label:<34} {pd['mean']:+7.3f} ± {(pd['ci_hi'] - pd['mean']):5.3f} "
                    f"（iid 95%CI [{pd['ci_lo']:+.3f},{pd['ci_hi']:+.3f}]，t={pd['t']:+.2f}，n={pd['n']}；"
                    f"按局 bootstrap [{cb['ci_lo']:+.3f},{cb['ci_hi']:+.3f}]，{cb['n_games']} 局）"
                    f" 正 {pd['pos'] * 100:.0f}%/负 {pd['neg'] * 100:.0f}% {star}")
        for k1, k2, label in (("e3", "inc", "E3 − incumbent（**闸门**）"),
                              ("e3", "geo0", "E3 − geo0（几何通道的贡献）"),
                              ("e3", "heur", "E3 − 启发式"),
                              ("inc", "heur", "incumbent − 启发式"),
                              ("geo0", "inc", "geo0 − incumbent")):
            line = _pair(k1, k2, label)
            if line:
                L.append(line)

        # ── 名次/分位 ──
        L.append("")
        L.append("  落点排序交叉读数（名次 = 在该臂合法格排序里的 1-based 名次；1 = 该臂认为最好）：")
        for key, name in (("e3_rank_in_inc", "E3 的落点在 incumbent 排序里"),
                          ("inc_rank_in_e3", "incumbent 的落点在 E3 排序里"),
                          ("geo0_rank_in_e3", "geo0 的落点在 E3 排序里")):
            v = np.array([r[key] for r in rs if r.get(key, 0) > 0], dtype=float)
            if v.size == 0:
                continue
            nl = float(np.mean([r["n_legal"] for r in rs]))
            L.append(f"    {name:<28} n={v.size:>3} mean={v.mean():6.1f} 中位={np.median(v):5.0f} "
                     f"前1={100 * (v <= 1).mean():4.1f}% 前3={100 * (v <= 3).mean():4.1f}% "
                     f"前10={100 * (v <= 10).mean():4.1f}% "
                     f"（无信息基线 @|legal|≈{nl:.0f}：前1={100 / nl:.1f}% 前3={300 / nl:.1f}% "
                     f"前10={1000 / nl:.1f}%）")
        same = np.mean([r["same_e3_inc"] for r in rs])
        same_g = np.mean([r["same_e3_geo0"] for r in rs])
        L.append(f"    与 incumbent **同一格**：{same * 100:.1f}%；与 geo0 同一格：{same_g * 100:.1f}%")
        for key in ("inc", "e3", "geo0"):
            v = [r.get(f"{key}_dist_enemy_base") for r in rs if r.get(f"{key}_dist_enemy_base") is not None]
            if v:
                L.append(f"    {key:<5} 落点离敌方基地距离：mean={np.mean(v):5.2f} 中位={np.median(v):4.1f}")
        v = [r.get("e3_n_hit") for r in rs if r.get("e3_n_hit") is not None]
        w = [r.get("inc_n_hit") for r in rs if r.get("inc_n_hit") is not None]
        if cls == 17 and v:
            L.append(f"    命中敌蚁数：E3 mean={np.mean(v):.2f} / incumbent mean={np.mean(w):.2f}")

        # ── 分回合段 ──
        L.append("")
        L.append("  分回合段（Δ mean，括号内 n）：")
        for lo, hi in ((R_MIN, 120), (120, 200), (200, 300), (300, R_MAX)):
            seg = [r for r in rs if lo <= r["round"] < hi]
            if not seg:
                continue
            parts = []
            for key, _name in ARMS:
                d = [r.get(f"d_{key}") for r in seg if r.get(f"d_{key}") is not None]
                parts.append(f"{key}={np.mean(d):+7.3f}" if d else f"{key}=   —   ")
            L.append(f"    r∈[{lo},{hi}) n={len(seg):>3}  " + "  ".join(parts))

    # ── 判据 ──
    L.append("")
    L.append("=" * 126)
    L.append("=== 判据（上镜像 A/B 的闸门）：E3 的落点价值显著优于 incumbent ===")
    L.append("=" * 126)
    verdicts = {}
    for cls in CLASSES:
        rs = [r for r in ok if int(r["cls"]) == cls]
        keep = [(r.get("d_e3"), r.get("d_inc")) for r in rs]
        keep = [(a, b) for (a, b) in keep if a is not None and b is not None]
        if len(keep) < 2:
            L.append(f"  类 {cls}（{CLASS_NAME[cls]}）：有效配对 <2 ⇒ 无法判定")
            verdicts[cls] = "n/a"
            continue
        pd = paired([a for a, _ in keep], [b for _, b in keep])
        pass_ = (pd["ci_lo"] > 0) and (pd["mean"] > 0)
        verdicts[cls] = "PASS" if pass_ else "FAIL"
        L.append(f"  类 {cls}（{CLASS_NAME[cls]}）：E3 − incumbent = {pd['mean']:+.3f} HP，"
                 f"95%CI [{pd['ci_lo']:+.3f},{pd['ci_hi']:+.3f}]，n={pd['n']} ⇒ "
                 f"{'✅ 过闸门（显著优于 incumbent）' if pass_ else '❌ 未过闸门'}")
    if verdicts and any(v == "PASS" for v in verdicts.values()) \
            and all(v == "PASS" for v in verdicts.values() if v != "n/a"):
        L.append("  总判据：**过** —— 可以进镜像 A/B。")
    else:
        L.append("  总判据：**未过** —— 照实写「落点价值没有显著优于 incumbent」，不上镜像 A/B。"
                 "（注：即便未过，也要看 §风险 里「静态 OOF 好 ≠ 落点好」的机制解释）")
    return L


# ── 主流程 ──────────────────────────────────────────────────────────────
def _pool(jobs: int):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    return ctx.Pool(jobs, initializer=_init)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "analyze", "cells"], default="probe")
    ap.add_argument("--jobs", type=int, default=4, help="worker 数（**≤4**：机器上另有采集在跑）")
    ap.add_argument("--n", type=int, default=20, help="每类抽多少 dp")
    ap.add_argument("--games", type=int, default=96, help="census 用多少局（0 = 全部）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--in", dest="inp", nargs="+", default=None,
                    help="analyze: 一份或多份 rows json（多份按 (seed,round,player,cls) 去重后合并）")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    if args.mode in ("probe", "cells"):
        seeds = cp._all_seeds(0)
        if args.games:
            seeds = seeds[: args.games]
        t0 = time.time()
        with _pool(args.jobs) as pool:
            cen = pool.map(cp._census_one, seeds)
        print(f"[{args.mode}] census {len(seeds)} 局 {time.time() - t0:.1f}s（jobs={args.jobs}）",
              flush=True)
        plan = build_plan(cen, args.n, args.seed)
        tasks = []
        for cls, picked in plan.items():
            by_seed = defaultdict(dict)
            for s, lst in picked.items():
                by_seed[s][cls] = lst
            tasks.extend([(s, dps) for s, dps in sorted(by_seed.items()) if dps])
        n_dp = sum(len(v) for picked in plan.values() for v in picked.values())
        print(f"[{args.mode}] {len(tasks)} 局有活，决策点 {n_dp}（2 类合计）", flush=True)
        t1 = time.time()
        fn = _probe_one if args.mode == "probe" else _probe_cells_one
        with _pool(args.jobs) as pool:
            chunks = pool.map(fn, tasks)
        rows = [r for ch in chunks for r in ch]
        print(f"[{args.mode}] rollouts {time.time() - t1:.1f}s, rows={len(rows)}, "
              f"总 {time.time() - t0:.1f}s", flush=True)
        meta = dict(n=args.n, seed=args.seed, games=len(seeds), r_min=R_MIN, r_max=R_MAX,
                    data=str(cp.DATA), inc_ckpt=INC_CKPT, e3_ckpt=E3_CKPT,
                    anchors=dict(light_heur=ANCHOR_LIGHT_HEUR, light_inc=ANCHOR_LIGHT_INC,
                                 light_rand=ANCHOR_LIGHT_RAND),
                    secs=round(time.time() - t0, 1))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(dict(meta=meta, rows=rows), ensure_ascii=False),
                                      encoding="utf-8")
            print(f"[{args.mode}] -> {args.out}")
        txt = "\n".join(analyze(rows, meta) if args.mode == "probe" else analyze_cells(rows, meta))
        print(txt)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(txt + "\n", encoding="utf-8")
            print(f"[{args.mode}] report -> {args.report}")
        return 0

    # ── analyze：可**合并多次独立抽样**（按 (seed, round, player, cls) 去重；等同更大的随机样本）──
    rows, metas = [], []
    for p in args.inp:
        blob = json.loads(Path(p).read_text(encoding="utf-8"))
        rows.extend(blob["rows"])
        metas.append(blob.get("meta", {}))
    seen, uniq = set(), []
    for r in rows:
        key = (r.get("seed"), r.get("round"), r.get("player"), r.get("cls"))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    print(f"[analyze] 合并 {len(args.inp)} 份：{len(rows)} 行 → 去重后 {len(uniq)} 行"
          f"（覆盖 {len({r.get('seed') for r in uniq})} 局）")
    is_probe = any("d_inc" in r for r in uniq)
    meta = dict(metas[0]) if metas else {}
    meta["merged"] = [str(p) for p in args.inp]
    meta["n_unique"] = len(uniq)
    txt = "\n".join(analyze(uniq, meta) if is_probe else analyze_cells(uniq, meta))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(txt + "\n", encoding="utf-8")
        print(f"[analyze] -> {args.report}")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
