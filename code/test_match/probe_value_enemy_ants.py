"""值网对**敌方蚂蚁**的敏感度：`∂V/∂(敌蚁)` 是多少、方向对不对。

对应 `docs/lightning_antkill_vs_net_20261105.md` §2。

要回答
------
1. board 里哪几个通道是"敌方蚂蚁"？—— **ch11**（`hp/max_hp` 按格累加，`features.py:184-188`）；
   ch10 = 我蚁；ch12/13/16-19 是**不分归属**的蚁属性。
   ⚠️ 42 维 stats 里**没有**任何"敌蚁数量"或"敌蚁血量和"的聚合维度
   （`summarize()` 只用了 `enemy_front=min 距离` 和 `enemy_progress=均值`，`features.py:104-113`）
   ⇒ "敌蚁变少"这件事，**只有 board ch11 携带**（stats 只有间接的 min/mean）。
2. 敌蚁少 1 只 / 少 10% / 全死，V 变多少（**状态级反事实**：clone 状态 → 删蚁 → 重新编码 → 前后 V）。
3. 方向：敌蚁少 ⇒ V 应该**变高**（ΔV > 0）。同时给 `∂V/∂(我蚁)` 作对照。

读数口径
--------
全部是**实测有限差分**（不用 `|grad|×std` 外推；`docs/value_net_attention_20261031.md:62-65` 已证伪）。
V 的量纲是 [−1,1]，×20 = HP（标签 = 血量差/20）。

- `路径隔离`：只改 board ch11 的那几只蚁的格子（stats 不动）⇒ 这就是"值网从 board 读敌蚁"的分量。
- `自洽`：连 stats 一起变（删蚁后重新 encode，`enemy_progress`/`enemy_front_distance`/
  `hostile_distance` 会跟着变）⇒ 这是"真实世界里敌蚁少一只，值网看到的总变化"。

对照物（同一个探针里一起测，才有可比性）：
- 花 90 币（闪电的价格）
- 我方多 1 只蚁 / 少 1 只蚁
- 我方血 −20（值网的"主币"，`docs/value_net_attention_20261031.md:259` 实测 +20 HP 血差 = +12.62 HP）

用法：
    D:\\anaconda3\\envs\\pytorch-gpu\\python.exe code/test_match/probe_value_enemy_ants.py
    ... --games 2 --every 2 --ckpt checkpoints/posnet_A_k5_m32.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
ORIG = REPO / "其他版本ai" / "rule_v4"
for _p in (REPO / "Ant-Game", REPO / "code", REPO / "Ant-Game" / "SDK", ORIG):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from SDK.backend.state import PythonBackendState                        # noqa: E402
from SDK.backend.model import Tower                                     # noqa: E402
from SDK.utils.constants import (PLAYER_BASES, SuperWeaponType,          # noqa: E402
                                 TowerType)
from my_ai.fireable_features import FeatureExtractor                         # noqa: E402
from SDK.utils.geometry import hex_distance                             # noqa: E402
from my_ai.az_intent.az_selfplay import load_three_models               # noqa: E402

HP = 20.0
LIGHTNING_RADIUS = 3
CH_ENEMY_ANT = 11
CH_MY_ANT = 10


def _load_ai():
    spec = importlib.util.spec_from_file_location("rv4_probe_enemy_ants", ORIG / "ai.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rv4_probe_enemy_ants"] = mod
    spec.loader.exec_module(mod)
    mod.RuleBasedAI.log = staticmethod(lambda message: None)
    return mod.AI


def fwd(value_model, stats, board, chunk=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(stats), chunk):
            st = torch.from_numpy(np.ascontiguousarray(stats[i:i + chunk])).float()
            bd = torch.from_numpy(np.ascontiguousarray(board[i:i + chunk])).float()
            o = value_model(bd, st)
            v = o["value"] if isinstance(o, dict) else o
            out.append(v.numpy().ravel())
    return np.concatenate(out) if out else np.zeros(0)


def encode(feat, state, p):
    obs = feat.encode_observation(state, p, np.zeros(96))
    return obs["stats"].copy(), obs["board"].copy()


def raw(state):
    """PythonBackendState 是包在 `GameState` 外面的 facade（`state.py:69-75`），改实体要走 `_state`。"""
    return getattr(state, "_state", state)


def drop_ants(state, ids):
    ids = set(ids)
    st = state.clone()
    r = raw(st)
    r.ants = [a for a in r.ants if a.ant_id not in ids]
    return st


def board_minus(board, ants):
    """只从 ch11 扣掉这些敌蚁的 hp 占比（其余通道不动）——"只走 board 通路"。"""
    b = board.copy()
    for a in ants:
        b[CH_ENEMY_ANT, a.x, a.y] = max(0.0, b[CH_ENEMY_ANT, a.x, a.y] - a.hp / max(a.max_hp, 1))
    return b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--every", type=int, default=2, help="每几回合取一个局面")
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="match_results/probe_value_enemy_ants.txt")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    feat = FeatureExtractor(max_actions=96)
    _c, _p, value_model = load_three_models(str(REPO / a.ckpt))
    value_model.eval()
    print(f"[值网] {a.ckpt} 的 value_state（= valnet_A2）")

    AI = _load_ai()
    snaps = []           # (state, perspective, meta)
    for g in range(a.games):
        seed = a.seed + g
        ais = [AI(seed=seed), AI(seed=seed)]
        st = PythonBackendState.initial(seed=seed, cold_handle_rule_illegal=True)
        for rnd in range(a.max_rounds):
            if st.terminal:
                break
            ops = [list(ais[0].choose_operations(st, 0)), list(ais[1].choose_operations(st, 1))]
            for pl in (0, 1):
                st.apply_operation_list(pl, ops[pl])
            if not st.terminal:
                st.advance_round()
            if rnd % a.every == 0 and not st.terminal:
                for p in (0, 1):
                    snaps.append((st.clone(), p, {"round": st.round_index, "game": g}))
        print(f"[game {g}] seed={seed} rounds={st.round_index} hp={st.bases[0].hp}:{st.bases[1].hp}")

    snaps = [s for s in snaps if len(s[0].ants_of(1 - s[1])) > 0]
    print(f"[样本] {len(snaps)} 个（局面, 视角），都至少有 1 只敌蚁")

    # ---------- 逐样本反事实 ---------- #
    rows = defaultdict(list)
    row_meta = defaultdict(list)
    grad_occ = defaultdict(list)
    inv = 0.0
    inv_board_drop = []
    inv_grad_board = []
    for state, p, meta in snaps:
        e = 1 - p
        my_ants = state.ants_of(p)
        en_ants = state.ants_of(e)
        s0, b0 = encode(feat, state, p)
        v0 = float(fwd(value_model, s0[None], b0[None])[0])
        inv += 1
        meta = {"v0": v0, "coins": int(state.coins[p]), "round": int(state.round_index),
                "n_enemy": len(en_ants), "n_my": len(my_ants)}

        def rec(name, dv):
            rows[name].append(dv)
            row_meta[name].append(meta)

        # 1) 删 1 只敌蚁（离我基地最近的 = 最威胁）
        mb = PLAYER_BASES[p]
        near = min(en_ants, key=lambda an: hex_distance(an.x, an.y, *mb))
        s1, b1 = encode(feat, drop_ants(state, [near.ant_id]), p)
        rec("删 1 只敌蚁（最靠近我基地）· 自洽", float(fwd(value_model, s1[None], b1[None])[0]) - v0)
        rec("删 1 只敌蚁（最靠近我基地）· 只走 board ch11",
            float(fwd(value_model, s0[None], board_minus(b0, [near])[None])[0]) - v0)
        inv_board_drop.append(near.hp / max(near.max_hp, 1))

        # 2) 删 1 只我蚁（离敌基地最近的 = 我的前锋）
        if my_ants:
            eb = PLAYER_BASES[e]
            front = min(my_ants, key=lambda an: hex_distance(an.x, an.y, *eb))
            s2, b2 = encode(feat, drop_ants(state, [front.ant_id]), p)
            rec("删 1 只我蚁（最靠近敌基地）· 自洽", float(fwd(value_model, s2[None], b2[None])[0]) - v0)
            b3 = b0.copy()
            b3[CH_MY_ANT, front.x, front.y] = max(
                0.0, b3[CH_MY_ANT, front.x, front.y] - front.hp / max(front.max_hp, 1))
            rec("删 1 只我蚁 · 只走 board ch10",
                float(fwd(value_model, s0[None], b3[None])[0]) - v0)

        # 3) 闪电形状：以"最密的敌蚁簇中心"为落点，半径 3 内全删
        best, best_n = None, -1
        for cand in en_ants:
            n = sum(1 for an in en_ants
                    if hex_distance(cand.x, cand.y, an.x, an.y) <= LIGHTNING_RADIUS)
            if n > best_n:
                best, best_n = cand, n
        cluster = [an for an in en_ants
                   if hex_distance(best.x, best.y, an.x, an.y) <= LIGHTNING_RADIUS]
        s3, b3b = encode(feat, drop_ants(state, [an.ant_id for an in cluster]), p)
        rec("闪电簇（半径3最密处全灭）· 自洽", float(fwd(value_model, s3[None], b3b[None])[0]) - v0)
        rec("闪电簇 · 只走 board ch11",
            float(fwd(value_model, s0[None], board_minus(b0, cluster)[None])[0]) - v0)
        rows["_cluster_n"].append(len(cluster))
        rows["_enemy_n"].append(len(en_ants))
        rows["_my_n"].append(len(my_ants))

        # 4) 敌蚁 10% 血（四舍五入至少 1 点）
        ids_hp = {an.ant_id: max(1, int(round(an.hp * 0.10))) for an in en_ants}
        st10 = state.clone()
        for an in raw(st10).ants:
            if an.ant_id in ids_hp:
                an.hp = max(1, an.hp - ids_hp[an.ant_id])
        s4, b4 = encode(feat, st10, p)
        rec("敌蚁全体 −10% 血 · 自洽", float(fwd(value_model, s4[None], b4[None])[0]) - v0)

        # 5) 敌蚁全灭
        s5, b5 = encode(feat, drop_ants(state, [an.ant_id for an in en_ants]), p)
        rec("敌蚁全灭 · 自洽", float(fwd(value_model, s5[None], b5[None])[0]) - v0)

        # 6) 花 90 币（闪电的价格）
        st6 = state.clone()
        st6.coins[p] = max(0, st6.coins[p] - 90)
        s6, b6 = encode(feat, st6, p)
        rec("花 90 币（闪电价格）· 自洽", float(fwd(value_model, s6[None], b6[None])[0]) - v0)

        # 7) 闪电 t+0 净收益 = 杀敌蚁簇 + 击杀金币 − 90 币（全部自洽重编码）
        gold = 0
        for an in cluster:
            gold += 18 if int(an.kind) == 1 else [6, 10, 14][min(an.level, 2)]
        st7 = drop_ants(state, [an.ant_id for an in cluster])
        st7.coins[p] = max(0, st7.coins[p] - 90 + gold)
        s7, b7 = encode(feat, st7, p)
        rec("闪电 t+0 净收益（簇灭+击杀金币−90币）", float(fwd(value_model, s7[None], b7[None])[0]) - v0)
        rec("_gold_cluster", gold)

        # 8) 我方基地血 −20（"主币"对照）
        st8 = state.clone()
        st8.bases[p].hp -= 20
        s8, b8 = encode(feat, st8, p)
        rec("我方基地血 −20（值网主币）· 自洽", float(fwd(value_model, s8[None], b8[None])[0]) - v0)

        # 8b) 我方金币 +90（与"花 90 币"配对，看币价对称性）
        st8b = state.clone()
        st8b.coins[p] = st8b.coins[p] + 90
        s8b, b8b = encode(feat, st8b, p)
        rec("我方金币 +90 · 自洽", float(fwd(value_model, s8b[None], b8b[None])[0]) - v0)

        # 8c) **真正要做的决策**：花币建一座 BASIC 塔（board 写一格 + stats 侧 + 币）
        #     与"花 90 币放闪电"在同一个局面上直接比
        cost_build = int(state.build_tower_cost())
        occ = b0[4] > 0.5
        cands = [(x, y) for (x, y) in state.strategic_slots(p) if not occ[x, y]]
        rec("_build_cost", cost_build)
        placed = 0
        for (x, y) in cands:
            if placed >= 3 or state.coins[p] < cost_build:
                break
            stt = state.clone()
            stt.coins[p] = stt.coins[p] - cost_build
            r = raw(stt)
            r.towers.append(Tower(tower_id=r.next_tower_id, player=p, x=x, y=y,
                                  tower_type=TowerType.BASIC))
            r.next_tower_id += 1
            s8c, b8c = encode(feat, stt, p)
            rec("建一座 BASIC 塔（含 %d 币）· 自洽" % cost_build,
                float(fwd(value_model, s8c[None], b8c[None])[0]) - v0)
            placed += 1

        # 9) autograd：占位格上的 |∂V/∂ch11|（"每 1 点血占比"）
        with torch.enable_grad():
            st_t = torch.tensor(s0[None].copy())
            bd_t = torch.tensor(b0[None].copy())
            st_t.requires_grad_(True)
            bd_t.requires_grad_(True)
            o = value_model(bd_t, st_t)
            v = o["value"] if isinstance(o, dict) else o
            gs, gb = torch.autograd.grad(v.sum(), [st_t, bd_t])
        g11 = gb[0, CH_ENEMY_ANT].numpy()
        g10 = gb[0, CH_MY_ANT].numpy()
        occ11 = b0[CH_ENEMY_ANT] > 0
        occ10 = b0[CH_MY_ANT] > 0
        if occ11.any():
            grad_occ["∂V/∂ch11（占位格均值）"].append(float(g11[occ11].mean()))
        if occ10.any():
            grad_occ["∂V/∂ch10（占位格均值）"].append(float(g10[occ10].mean()))
        grad_occ["Σ∂V/∂ch11（整通道求和）"].append(float(g11.sum()))
        grad_occ["Σ∂V/∂ch10（整通道求和）"].append(float(g10.sum()))

    # ---------- 汇总 ---------- #
    rep = []
    def P(s=""):
        print(s)
        rep.append(s)

    meta0 = snaps[0][2] if snaps else {}
    P("=" * 112)
    P("0. 样本")
    P("=" * 112)
    P(f"  {len(snaps)} 个（局面, 视角）；每局面敌方蚁 {np.mean(rows['_enemy_n']):.1f} 只、"
      f"我方蚁 {np.mean(rows['_my_n']):.1f} 只；"
      f"闪电簇（半径3最密处）平均 {np.mean(rows['_cluster_n']):.2f} 只")

    P("\n" + "=" * 112)
    P("1. 状态级反事实：ΔV（单位 HP = V×20；正 = 对我有利）")
    P("=" * 112)
    order = [
        "删 1 只敌蚁（最靠近我基地）· 自洽",
        "删 1 只敌蚁（最靠近我基地）· 只走 board ch11",
        "闪电簇（半径3最密处全灭）· 自洽",
        "闪电簇 · 只走 board ch11",
        "敌蚁全体 −10% 血 · 自洽",
        "敌蚁全灭 · 自洽",
        "删 1 只我蚁（最靠近敌基地）· 自洽",
        "删 1 只我蚁 · 只走 board ch10",
        "闪电 t+0 净收益（簇灭+击杀金币−90币）",
        "花 90 币（闪电价格）· 自洽",
        "我方金币 +90 · 自洽",
        "我方基地血 −20（值网主币）· 自洽",
    ]
    order += sorted(k for k in rows if k.startswith("建一座 BASIC 塔"))
    P(f"  {'干预':<44}{'ΔV 均值':>10}{'×20[HP]':>10}{'ΔV 中位':>10}{'ΔV<0 占比':>10}{'n':>6}")
    for name in order:
        v = np.array(rows[name])
        if not len(v):
            continue
        P(f"  {name:<44}{v.mean():>+10.5f}{v.mean() * HP:>+10.4f}"
          f"{np.median(v):>+10.5f}{100 * (v < 0).mean():>9.1f}%{len(v):>6}")

    P("\n" + "=" * 112)
    P("2. autograd：board 通道的局部斜率（对照用，不当主读数）")
    P("=" * 112)
    for name, v in grad_occ.items():
        v = np.array(v)
        P(f"  {name:<34} 均值 {v.mean():+.6f}  （×20 = {v.mean() * HP:+.4f} HP/单位血占比）")

    # ---- 2b. 按"我方金币"分层：币价与蚁价都依赖场面（safe_coin 未归一化，强非线性） ---- #
    P("\n" + "=" * 112)
    P("2b. 按「我方金币」三分层（币价在这批样本里强非线性，必须看分层）")
    P("=" * 112)
    coins = np.array([m["coins"] for m in row_meta["删 1 只敌蚁（最靠近我基地）· 自洽"]], float)
    v0s = np.array([m["v0"] for m in row_meta["删 1 只敌蚁（最靠近我基地）· 自洽"]], float)
    P(f"  我方金币 中位 {np.median(coins):.0f}，p10 {np.percentile(coins, 10):.0f}，"
      f"p90 {np.percentile(coins, 90):.0f}；"
      f"V0 中位 {np.median(v0s):+.3f}、p10 {np.percentile(v0s, 10):+.3f}、"
      f"p90 {np.percentile(v0s, 90):+.3f}、均值 {v0s.mean():+.3f}、std {v0s.std():.3f}"
      f"（= {v0s.std() * HP:.2f} HP）")
    qs = np.percentile(coins, [33, 67])
    layers = [("金币低", coins <= qs[0]), ("金币中", (coins > qs[0]) & (coins <= qs[1])),
              ("金币高", coins > qs[1])]
    P(f"  {'层':<8}{'n':>6}{'金币中位':>10}{'∂V/∂敌蚁[HP]':>16}{'花90币[HP]':>12}{'得90币[HP]':>12}")
    for lbl, m in layers:
        if m.sum() < 5:
            continue
        e_l = np.array(rows["删 1 只敌蚁（最靠近我基地）· 自洽"])[m] * HP
        c_l = np.array(rows["花 90 币（闪电价格）· 自洽"])[m] * HP
        g_l = np.array(rows["我方金币 +90 · 自洽"])[m] * HP
        P(f"  {lbl:<8}{int(m.sum()):>6}{np.median(coins[m]):>10.0f}"
          f"{e_l.mean():>+16.3f}{c_l.mean():>+12.3f}{g_l.mean():>+12.3f}")

    P("\n" + "=" * 112)
    P("3. 判据")
    P("=" * 112)
    one_e = np.array(rows["删 1 只敌蚁（最靠近我基地）· 自洽"])
    one_e_b = np.array(rows["删 1 只敌蚁（最靠近我基地）· 只走 board ch11"])
    one_m = np.array(rows["删 1 只我蚁（最靠近敌基地）· 自洽"])
    cl = np.array(rows["闪电簇（半径3最密处全灭）· 自洽"])
    cl_b = np.array(rows["闪电簇 · 只走 board ch11"])
    all_e = np.array(rows["敌蚁全灭 · 自洽"])
    cost = np.array(rows["花 90 币（闪电价格）· 自洽"])
    net = np.array(rows["闪电 t+0 净收益（簇灭+击杀金币−90币）"])
    p_one = 1.0 if one_e.mean() > 0 else 0.0
    sign_ok = (one_e > 0).mean()
    P(f"  ① ∂V/∂敌蚁（删 1 只，自洽）= **{one_e.mean() * HP:+.3f} HP/只**"
      f"（中位 {np.median(one_e) * HP:+.3f}，SE {one_e.std(ddof=1) / np.sqrt(len(one_e)) * HP:.3f}；"
      f"方向正确（>0）的样本占 {100 * sign_ok:.1f}%）")
    P(f"     只走 board ch11 = {one_e_b.mean() * HP:+.3f} HP/只"
      f" ⇒ board 通路占自洽总量的 "
      f"{100 * one_e_b.mean() / one_e.mean() if abs(one_e.mean()) > 1e-12 else float('nan'):.0f}%")
    P(f"  ② ∂V/∂我蚁（删 1 只，自洽）= {one_m.mean() * HP:+.3f} HP/只"
      f"（应该为负；为负的占 {100 * (one_m < 0).mean():.1f}%）")
    P(f"  ③ 一次闪电形状（簇 {np.mean(rows['_cluster_n']):.2f} 只全灭）= **{cl.mean() * HP:+.3f} HP**"
      f"（只走 board ch11 = {cl_b.mean() * HP:+.3f} HP）")
    P(f"  ④ 敌蚁全灭 = {all_e.mean() * HP:+.3f} HP（V 的上界参考）")
    P(f"  ⑤ 花 90 币 = {cost.mean() * HP:+.3f} HP")
    P(f"  ⑥ 闪电 t+0 净收益 = **{net.mean() * HP:+.3f} HP**（n={len(net)}，"
      f"为正的样本占 {100 * (net > 0).mean():.1f}%）")
    P(f"  ⇒ 判据：如果 ①>0 且明显非零 ⇒ 值网**读得懂**敌蚁；如果 ①≈0 或 <0 ⇒ 读不懂。")

    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rep) + "\n", encoding="utf-8")
    np.savez(REPO / "match_results" / "probe_value_enemy_ants.npz",
             **{k: np.array(v, dtype=float) for k, v in rows.items()},
             **{f"grad::{k}": np.array(v, dtype=float) for k, v in grad_occ.items()})
    print(f"\n[落盘] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
