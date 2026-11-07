"""两个"值网为什么判 build > lightning"假说的量化探针 —— **直接打在 256 局采集数据上**。

对应 `docs/two_hypotheses_quant_20261105.md`。

数据（`training_history/collect_v2_s1/`，256 局 `az_selfplay`，`search=unified`、`cand_k=48`、
`flat_horizon=16`）
-------------------------------------------------------------------------------
* `*.npz`：**每决策点**已经编码好的 `board (28,19,19)` + `stats (42)` + `player` + `value_target`
  ⇒ **不需要跑引擎、不需要重新 encode**，所有反事实都是"在真实观测上打补丁"。
* `*.ents.jsonl`：同索引（逐行对齐，已自检：`player`/`tower_count`/`weapon_cd` 100% 对上）
  给出**逐只蚂蚁**的 `[id, player, x, y, hp, max_hp, kind, age, level]` ⇒ 可以精确重建
  `board ch11`（敌蚁血量和）与 `stats[5,7,19]`（敌人最前/推进度均值/最近距离）。
* `*.replay.json` / `*.cand.jsonl`：见另一个脚本 `analyze_build_vs_lightning_256.py`。

假说 1：**值网不认 cd** ⇒ 金币价平 ⇒ 闪电 90 币代价被高估
假说 2：**值网把塔定价太高**

口径（全部"定局面反事实"，**不用观测分箱**；`coin_sens_test.py` 的教训：分箱比是混杂的）
--------------------------------------------------------------------------
* 值网 = `checkpoints/posnet_A_k5_m32.pt` 的 `value_state`（与 `valnet_A2` 同）。
  V 的量纲 = 血量差/20 ⇒ **×20 = HP**（net 输出不受 [−1,1] 约束，所以均值/中位都给）。
* `stats` 下标（`features.py:134-158` + `encode_stats`）：
  2 `coin_ratio`、3 `safe_coin`、5 `enemy_front_distance`、7 `enemy_progress`、
  9 `tower_count`、11 `tower_level_sum`、15 `tower_spread`、16 `slot_fill_ratio`、
  19 `hostile_distance`、20 `base_arc_coverage`、21 `tower_spacing`、
  22 `coins/300`、23 `enemy_coins/300`、26 `cd_lightning/35`、31 `cd_enemy_EMP/45`、34 `usage/16`。
* 金币三编码**一起动**（`safe_coin` 的阈值 `safe_coin_threshold` 由敌币+敌 EMP 冷却精确算出，
  与引擎 `engine.py:362-372` 同式）⇒ 不会出现"只改了 coins/300 其它没动"的假读数。
* 两个时点：`t0` = 该决策点的真实观测；`t16` = **同一局同一玩家 16 回合后**的真实观测
  （同一 `npz` 里行号 +32；是"叶子长什么样"的真实样子，不是造出来的）。
  部署真正打分的是"打这一手 → 安静推进 16 回合"的叶子，`t16` 是它的真实分布近似。

用法：
    python code/test_match/probe_two_hypotheses_256.py                # 全部 256 局
    ... --limit 32 --every 8                                        # 冒烟
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "Ant-Game", REPO / "code", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from SDK.utils.constants import (HIGHLAND_CELLS, MAP_PROPERTY,        # noqa: E402
                                 PLAYER_BASES, Terrain)
from my_ai.fireable_features import FeatureExtractor                       # noqa: E402
from SDK.utils.geometry import hex_distance                           # noqa: E402
from my_ai.az_intent.az_selfplay import load_three_models              # noqa: E402

HP = 20.0
DATA = REPO / "training_history" / "collect_v2_s1"

# stats 下标
S_RATIO, S_SAFE, S_EFRONT, S_EPROG = 2, 3, 5, 7
S_TW, S_TLVL, S_TSPREAD, S_FILL, S_HOST, S_ARC, S_TSPACE = 9, 11, 15, 16, 19, 20, 21
S_COIN, S_ECOIN, S_CD, S_EMP_CD, S_USAGE = 22, 23, 26, 31, 34

COIN_LEVELS = [0, 30, 60, 90, 120, 150, 180, 210, 240]
CD_PROBE = [0, 19, 35]
CD_GRID = [0, 1, 2, 3, 5, 8, 12, 16, 19, 20, 25, 30, 35]
LIGHT_COST, LIGHT_CD, LIGHT_R = 90, 35, 3
CH_MY_TOWER, CH_MY_ANT, CH_ENEMY_ANT, CH_STORM_MINE = 4, 10, 11, 20

_feat = FeatureExtractor(max_actions=96)


class _T:
    __slots__ = ("player", "x", "y", "level")

    def __init__(self, p, x, y, lv):
        self.player, self.x, self.y, self.level = p, x, y, lv


class _Shim:
    """只给 `features._tower_spacing_score` / `_base_arc_coverage` 用的最小 state。"""

    def __init__(self, ts):
        self.ts = ts

    def towers_of(self, p):
        return [t for t in self.ts if t.player == p]


def tower_spread(ts):
    """= `engine.tower_spread_score`（features.py 里叫 tower_spread）。"""
    if len(ts) < 2:
        return 0.0
    pen = 0.0
    for i in range(len(ts) - 1):
        for j in range(i + 1, len(ts)):
            d = hex_distance(ts[i].x, ts[i].y, ts[j].x, ts[j].y)
            pen += 5.0 if d <= 3 else (2.0 if d <= 6 else 0.0)
    return -pen


def safe_coin_threshold(stats):
    """与 `engine.py:362-372` 完全同式（EMP 冷却 45、成本 135）。"""
    emp_cd = int(round(float(stats[S_EMP_CD]) * 45))
    enemy_coin = int(round(float(stats[S_ECOIN]) * 300))
    capped = 134
    if emp_cd >= 35:
        return 0
    if emp_cd > 0:
        return max(int(min(enemy_coin, capped) - emp_cd * 1.66), 0)
    return min(enemy_coin, capped)


def patch_coins(stats, coins_new, thr):
    s = stats.copy()
    enemy_coin = max(float(stats[S_ECOIN]) * 300.0, 1.0)
    s[S_COIN] = coins_new / 300.0
    s[S_SAFE] = float(max(coins_new - thr, 0))
    s[S_RATIO] = coins_new / enemy_coin
    return s


def patch_cd(stats, cd):
    s = stats.copy()
    s[S_CD] = cd / float(LIGHT_CD)
    return s


def patch_usage(stats, usage):
    s = stats.copy()
    s[S_USAGE] = usage / 16.0
    return s


def my_towers(board, p):
    ch = CH_MY_TOWER if p == 0 else 5
    occ = np.argwhere(board[ch] > 0.5)
    ts = []
    for x, y in occ:
        lv = int(round(float(board[6, x, y]) * 2))
        ts.append(_T(p, int(x), int(y), lv))
    return ts


def tower_stats_from(ts, p):
    """(tower_count, level_sum, spread, fill, arc, spacing) —— 与 features.summarize 同式。"""
    shim = _Shim(ts)
    return (len(ts), sum(t.level for t in ts), tower_spread(ts),
            len(ts) / len(HIGHLAND_CELLS[p]),
            _feat._base_arc_coverage(shim, p), _feat._tower_spacing_score(shim, p))


def add_tower_patch(board, stats, p, x, y):
    """在 (x,y) 加一座**全新 BASIC**（level=0、hp 满、刚建好 ⇒ cooldown=speed=2）的自洽补丁。"""
    b = board.copy()
    s = stats.copy()
    ch = CH_MY_TOWER if p == 0 else 5
    b[ch, x, y] = 1.0
    b[6, x, y] = 0.0          # level 0 / 2
    b[7, x, y] = 1.0 / 6.0    # attack_range 1 / 6
    b[8, x, y] = 2.0 / 6.0    # cooldown_clock 2 / 6
    b[9, x, y] = 5.0 / 50.0   # damage 5 / 50
    ts = my_towers(board, p) + [_T(p, x, y, 0)]
    s[S_TW], s[S_TLVL], s[S_TSPREAD], s[S_FILL], s[S_ARC], s[S_TSPACE] = tower_stats_from(ts, p)
    return b, s


def enemy_from_ents(ents_row, p, alive_only=False):
    """(x, y, hp, max_hp, kind, age, level) 列表。

    `alive_only=True` 时只留 hp>0 的（= 引擎 `ants_of` 的口径）；
    默认**连尸体也返回**，因为 `encode_board` 不看 `is_alive`，尸体的 ch12/ch13（等级/年龄）
    仍然在 board 里（`features.py:184`）⇒ 删蚁时必须把它们一起减掉，否则留"幽灵"。
    """
    out = []
    for a in ents_row["ants"]:
        if int(a[1]) == p:
            continue
        if alive_only and float(a[4]) <= 0:
            continue
        out.append((int(a[2]), int(a[3]), float(a[4]), float(a[5]),
                    int(a[6]), int(a[7]), int(a[8])))
    return out


def rebuild_enemy_stats(stats, p, ants):
    """把敌人相关的 stats（ch11 由 board 单独处理）按 `features.summarize` 重算。"""
    s = stats.copy()
    bx, by = PLAYER_BASES[p]
    if ants:
        dists = [hex_distance(a[0], a[1], bx, by) for a in ants]
        s[S_EFRONT] = float(min(dists))
        s[S_EPROG] = float(np.mean([64.0 - a[5] - 1.5 * hex_distance(a[0], a[1], bx, by)
                                    for a in ants], dtype=np.float32))
        s[S_HOST] = float(min(dists))
    else:
        s[S_EFRONT] = 32.0
        s[S_EPROG] = 0.0
        s[S_HOST] = 32.0
    return s


def board_replace_enemy_ants(board, all_ants, keep_ants):
    """把 board 里的敌蚁换成 `keep_ants`：ch11(hp 占比) / ch12(level/2) / ch13(age/64) 一起改。

    `all_ants` 必须含尸体（见 `enemy_from_ents` 的说明），否则 ch12/13 会留幽灵。
    """
    b = board.copy()
    for (x, y, hp, mx, kind, age, lev) in all_ants:
        b[CH_ENEMY_ANT, x, y] = max(0.0, float(b[CH_ENEMY_ANT, x, y]) - hp / max(mx, 1.0))
        b[12, x, y] = max(0.0, float(b[12, x, y]) - lev / 2.0)
        b[13, x, y] = max(0.0, float(b[13, x, y]) - age / 64.0)
    for (x, y, hp, mx, kind, age, lev) in keep_ants:
        b[CH_ENEMY_ANT, x, y] += hp / max(mx, 1.0)
        b[12, x, y] += lev / 2.0
        b[13, x, y] += age / 64.0
    return b


def kill_reward(kind, level):
    return 18 if kind == 1 else (6, 10, 14)[min(level, 2)]


def add_storm_patch(board, p, x, y, strength=1.0):
    b = board.copy()
    for cx in range(b.shape[1]):
        for cy in range(b.shape[2]):
            if MAP_PROPERTY[cx][cy] == Terrain.VOID:
                continue
            if hex_distance(x, y, cx, cy) <= LIGHT_R:
                b[CH_STORM_MINE, cx, cy] = max(float(b[CH_STORM_MINE, cx, cy]), strength)
    return b


def densest_cell(ants):
    best, bn, bl = None, -1, []
    for cand in ants:
        lst = [a for a in ants if hex_distance(cand[0], cand[1], a[0], a[1]) <= LIGHT_R]
        if len(lst) > bn:
            best, bn, bl = cand, len(lst), lst
    return (best[0], best[1], bl) if best else (None, None, [])


def fwd(value_model, stats, boards, chunk=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(stats), chunk):
            st = torch.from_numpy(np.ascontiguousarray(stats[i:i + chunk])).float()
            bd = torch.from_numpy(np.ascontiguousarray(boards[i:i + chunk])).float()
            o = value_model(bd, st)
            v = o["value"] if isinstance(o, dict) else o
            out.append(v.detach().cpu().numpy().ravel())
    return np.concatenate(out) if out else np.zeros(0)


def price_block(value_model, board, stats, tag, coins_now, usage_now, thr):
    """一个局面上的完整价格表（全部 stats 补丁，精确）。"""
    variants, keys = [], []

    def add(b, s, k):
        variants.append((b, s))
        keys.append(k)

    st0 = patch_coins(stats, coins_now, thr)
    add(board, st0, f"{tag}|base")
    add(board, patch_coins(stats, coins_now, thr), f"{tag}|chk_c")
    add(board, patch_cd(st0, int(round(float(stats[S_CD]) * LIGHT_CD))), f"{tag}|chk_d")
    add(board, patch_usage(st0, usage_now), f"{tag}|chk_u")
    for cd in CD_PROBE:
        for lvl in COIN_LEVELS:
            add(board, patch_cd(patch_coins(stats, lvl, thr), cd), f"{tag}|V|{cd}|{lvl}")
    for lvl in COIN_LEVELS:
        for c in CD_GRID:
            add(board, patch_cd(patch_coins(stats, lvl, thr), c), f"{tag}|cd|{lvl}|{c}")
    for du in (1, 2):
        add(board, patch_usage(st0, usage_now + du), f"{tag}|usage|{du}")
    for cd in CD_PROBE:
        for d in (-90, -30, 0, 30):
            c = coins_now + d
            if c < 0:
                continue
            add(board, patch_cd(patch_coins(stats, c, thr), cd), f"{tag}|own|{cd}|{d}")

    sts = np.stack([v[1] for v in variants])
    bds = np.stack([v[0] for v in variants])
    vs = fwd(value_model, sts, bds)
    out = dict(zip(keys, [float(x) for x in vs]))
    out[f"{tag}|chk"] = (abs(out[f"{tag}|chk_c"] - out[f"{tag}|base"]),
                         abs(out[f"{tag}|chk_d"] - out[f"{tag}|base"]),
                         abs(out[f"{tag}|chk_u"] - out[f"{tag}|base"]))
    return out


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 局（0 = 全部 256）")
    ap.add_argument("--every", type=int, default=16, help="每局每几行取一个决策点")
    ap.add_argument("--horizon-rows", type=int, default=32,
                    help="leaf 代理 = 行号 + 多少（32 = 16 回合 × 2 个视角）")
    ap.add_argument("--out", default="match_results/probe_two_hypotheses_256.txt")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    _c, _p, value_model = load_three_models(str(REPO / a.ckpt))
    value_model.eval()
    print(f"[值网] {a.ckpt} 的 value_state（= valnet_A2）；HP = V×{HP:g}")

    npz_files = sorted(DATA.glob("az_selfplay_seed*.npz"))
    if a.limit:
        npz_files = npz_files[:a.limit]
    print(f"[数据] {len(npz_files)} 局")

    rows = []
    for gi, zf in enumerate(npz_files):
        stem = zf.name[:-4]
        z = np.load(zf)
        board_all = z["board"]
        stats_all = z["stats"]
        player_all = z["player"]
        action_map_all = z["action_map"]
        ents = [json.loads(line) for line in
                open(zf.with_name(stem + ".ents.jsonl"), encoding="utf-8")]
        n = len(stats_all)
        assert len(ents) == n, (len(ents), n)
        for i in range(0, n, a.every):
            p = int(player_all[i])
            board = board_all[i].astype(np.float32)
            stats = stats_all[i].astype(np.float32)
            e_all = enemy_from_ents(ents[i], p)                 # 含尸体（改 board 用）
            e_ants = [z for z in e_all if z[2] > 0]             # 活着（改 stats 用）
            coins = int(round(float(stats[S_COIN]) * 300))
            enemy_coin = int(round(float(stats[S_ECOIN]) * 300))
            thr = safe_coin_threshold(stats)
            usage_now = int(round(float(stats[S_USAGE]) * 16))
            cd_now = int(round(float(stats[S_CD]) * LIGHT_CD))
            ts = my_towers(board, p)
            rec = dict(game=stem, row=i, p=p, coins=coins, coins_enemy=enemy_coin,
                       cd=cd_now, usage=usage_now, n_enemy=len(e_ants),
                       n_tower=len(ts), thr=thr,
                       selfcheck_thr=float(stats[S_SAFE]) - max(coins - thr, 0))

            # 自检：塔相关 stats 能否从 board 复现
            got = tower_stats_from(ts, p)
            exp = (stats[S_TW], stats[S_TLVL], stats[S_TSPREAD], stats[S_FILL],
                   stats[S_ARC], stats[S_TSPACE])
            rec["tower_stat_err"] = max(abs(g - e) for g, e in zip(got, exp))

            # ---- t0 价格表 ----
            P0 = price_block(value_model, board, stats, "t0", coins, usage_now, thr)
            rec["P0"] = P0
            rec["chk0"] = P0["t0|chk"]

            # ---- t0 塔：毛 / 净 / 可回收 / 无敌蚁（三种落点：热力图最高 / 离基地最近 / 最远） ----
            for nm in ("hot", "near", "far", "noenemy", "samecell_enemy"):
                rec[f"tower_{nm}"] = np.nan
                rec[f"towerpaid_{nm}"] = np.nan
            empty = [(x, y) for (x, y) in HIGHLAND_CELLS[p]
                     if not any(t.x == x and t.y == y for t in ts)]
            if empty:
                amap = action_map_all[i]
                hot = max(empty, key=lambda xy: float(amap[0, xy[0], xy[1]]))
                near = min(empty, key=lambda xy: hex_distance(xy[0], xy[1], *PLAYER_BASES[p]))
                far = max(empty, key=lambda xy: hex_distance(xy[0], xy[1], *PLAYER_BASES[p]))
                cost = build_cost(len(ts))
                base_v = P0["t0|base"]
                for nm, (x, y) in (("hot", hot), ("near", near), ("far", far)):
                    bg, sg = add_tower_patch(board, stats, p, x, y)
                    rec[f"tower_{nm}"] = float(fwd(value_model, sg[None], bg[None])[0]) - base_v
                    stp = patch_coins(sg, max(coins - cost, 0), thr)
                    rec[f"towerpaid_{nm}"] = float(fwd(value_model, stp[None], bg[None])[0]) - base_v
                rec["hot_xy"] = hot
                # 配对：热格加塔，有敌蚁 vs 把敌蚁全删掉（自洽：ch11/12/13 + stats 5/7/19）
                if e_ants:
                    x, y = hot
                    bn = board_replace_enemy_ants(board, e_all, [])
                    sn = rebuild_enemy_stats(stats, p, [])
                    vn = float(fwd(value_model, sn[None], bn[None])[0])
                    bg, sg = add_tower_patch(bn, sn, p, x, y)
                    rec["tower_noenemy"] = float(fwd(value_model, sg[None], bg[None])[0]) - vn
                    bg2, sg2 = add_tower_patch(board, stats, p, x, y)
                    rec["tower_samecell_enemy"] = (
                        float(fwd(value_model, sg2[None], bg2[None])[0]) - base_v)
            cost = build_cost(len(ts))
            rec["build_cost"] = cost
            rec["salvage_coins"] = int(0.9 * cost)
            rec["salvage_dv"] = float(fwd(
                value_model, patch_coins(stats, coins + rec["salvage_coins"], thr)[None],
                board[None])[0]) - P0["t0|base"]

            # ---- 空风暴（只写 ch20）----
            rec["storm_fp_dv"] = np.nan
            if e_ants:
                bx, by, _cl = densest_cell(e_ants)
                bfp = add_storm_patch(board, p, bx, by)
                rec["storm_fp_dv"] = float(fwd(
                    value_model, patch_coins(stats, coins, thr)[None], bfp[None])[0]) - P0["t0|base"]

            # ---- 放闪电的完整反事实（t0）：5 个因子做精确 Shapley ----
            rec["cast"] = None
            if e_ants:
                bx, by, cluster = densest_cell(e_ants)
                rest = [x for x in e_ants if x not in cluster]
                gold = sum(kill_reward(c[4], c[6]) for c in cluster)
                c0 = max(coins, LIGHT_COST)      # 钱包顶到 90 让"放闪电"合法（只动币）
                base_s, base_b = patch_coins(stats, c0, thr), board
                v_base = float(fwd(value_model, base_s[None], base_b[None])[0])

                # 5 个因子作用在**互不相交**的通道上 ⇒ 任意子集组合的状态是良定义的
                def F_coins(b, s):
                    return b, patch_coins(s, c0 - LIGHT_COST + gold, thr)

                def F_cd(b, s):
                    return b, patch_cd(s, LIGHT_CD)

                def F_usage(b, s):
                    return b, patch_usage(s, usage_now + 1)

                def F_ants(b, s):
                    return (board_replace_enemy_ants(b, e_all, rest),
                            rebuild_enemy_stats(s, p, rest))

                def F_storm(b, s):
                    return add_storm_patch(b, p, bx, by), s

                facs = [("coins", F_coins), ("cd", F_cd), ("usage", F_usage),
                        ("ants", F_ants), ("storm", F_storm)]
                # 32 个子集全部打分
                sub_v = {}
                for mask in range(32):
                    b, s = base_b, base_s
                    for k, (_nm, fn) in enumerate(facs):
                        if mask >> k & 1:
                            b, s = fn(b, s)
                    sub_v[mask] = float(fwd(value_model, s[None], b[None])[0])
                parts = {}
                n_f = len(facs)
                for k, (nm, _fn) in enumerate(facs):
                    acc = 0.0
                    for mask in range(32):
                        if mask >> k & 1:
                            continue
                        sz = bin(mask).count("1")
                        w = (math.factorial(sz) * math.factorial(n_f - sz - 1)
                             / math.factorial(n_f))
                        acc += w * (sub_v[mask | (1 << k)] - sub_v[mask])
                    parts[nm] = acc * HP
                parts["total"] = (sub_v[31] - v_base) * HP
                parts["n_killed_cluster"] = len(cluster)
                parts["gold"] = gold
                parts["base_coins"] = c0
                parts["killed_near_base"] = sum(
                    1 for c in cluster if hex_distance(c[0], c[1], *PLAYER_BASES[p]) <= 6)
                rec["cast"] = parts

            # ---- t16（同一局、同玩家、+16 回合）价格表 + 塔 ----
            j = i + a.horizon_rows
            if j < n and int(player_all[j]) == p:
                board2 = board_all[j].astype(np.float32)
                stats2 = stats_all[j].astype(np.float32)
                coins2 = int(round(float(stats2[S_COIN]) * 300))
                thr2 = safe_coin_threshold(stats2)
                P16 = price_block(value_model, board2, stats2, "lf", coins2,
                                  int(round(float(stats2[S_USAGE]) * 16)), thr2)
                rec["P16"] = P16
                rec["chk16"] = P16["lf|chk"]
                rec["leaf_coins"] = coins2
                rec["leaf_cd"] = int(round(float(stats2[S_CD]) * LIGHT_CD))
                rec["leaf_n_enemy"] = len(enemy_from_ents(ents[j], p, alive_only=True))
                ts2 = my_towers(board2, p)
                rec["leaf_n_tower"] = len(ts2)
                rec["leaf_tower_gross"] = np.nan
                rec["leaf_tower_paid"] = np.nan
                rec["leaf_salvage_dv"] = np.nan
                empty2 = [(x, y) for (x, y) in HIGHLAND_CELLS[p]
                          if not any(t.x == x and t.y == y for t in ts2)]
                if empty2:
                    near2 = sorted(empty2,
                                   key=lambda xy: hex_distance(xy[0], xy[1], *PLAYER_BASES[p]))[:3]
                    cost2 = build_cost(len(ts2))
                    gs, ps = [], []
                    for (x, y) in near2:
                        bg, sg = add_tower_patch(board2, stats2, p, x, y)
                        gs.append(float(fwd(value_model, sg[None], bg[None])[0]) - P16["lf|base"])
                        stp = patch_coins(sg, max(coins2 - cost2, 0), thr2)
                        ps.append(float(fwd(value_model, stp[None], bg[None])[0]) - P16["lf|base"])
                    rec["leaf_tower_gross"] = float(np.mean(gs))
                    rec["leaf_tower_paid"] = float(np.mean(ps))
                    sv2 = int(0.9 * cost2)
                    rec["leaf_salvage_coins"] = sv2
                    rec["leaf_salvage_dv"] = float(fwd(
                        value_model, patch_coins(stats2, coins2 + sv2, thr2)[None],
                        board2[None])[0]) - P16["lf|base"]
            rows.append(rec)
        if (gi + 1) % 16 == 0:
            print(f"  ... {gi + 1}/{len(npz_files)} 局，{len(rows)} 个决策点")

    print(f"[样本] {len(rows)} 个真实决策点")
    report(rows, a.out)
    return 0


def build_cost(n: int) -> int:
    n = max(int(n), 0)
    c = 15
    for _ in range(n // 2):
        c *= 3
    if n % 2 == 1:
        c *= 2
    return c


# ---------------------------------------------------------------- 汇总
def report(rows, out_path):
    rep = []

    def P(s=""):
        print(s)
        rep.append(s)

    chk0 = np.array([r["chk0"] for r in rows])
    chk16 = np.array([r["chk16"] for r in rows if "chk16" in r])
    terr = np.array([r["tower_stat_err"] for r in rows])
    P("=" * 122)
    P("0. 自检（口径不对下面全别信）")
    P("=" * 122)
    P(f"  「金币 / cd / usage 打回原值」vs 原值 最大偏差：t0 "
      f"{chk0[:, 0].max():.1e}/{chk0[:, 1].max():.1e}/{chk0[:, 2].max():.1e}，t16 "
      f"{chk16[:, 0].max():.1e}/{chk16[:, 1].max():.1e}/{chk16[:, 2].max():.1e}（V 单位）")
    P(f"  「从 board 重算塔相关 6 个 stats」vs 真实 stats 的最大偏差：{terr.max():.3e}"
      f"（中位 {np.median(terr):.1e}；float16 存储 ⇒ ~1e-2 属正常）"
      f"，>0.05 的占 {100 * (terr > 0.05).mean():.2f}%")
    P(f"  「用敌币+敌 EMP 冷却重算 safe_coin 阈值」vs 真实 safe_coin 的偏差："
      f"{np.abs([r['selfcheck_thr'] for r in rows]).max():.3e}")
    coins = np.array([r["coins"] for r in rows], float)
    lcoins = np.array([r.get("leaf_coins", np.nan) for r in rows], float)
    ne = np.array([r["n_enemy"] for r in rows], float)
    nt = np.array([r["n_tower"] for r in rows], float)
    cds = np.array([r["cd"] for r in rows], float)
    P(f"  样本 {len(rows)} 个决策点 / {len(set(r['game'] for r in rows))} 局："
      f"我方金币 中位 {np.median(coins):.0f}（p10 {np.percentile(coins, 10):.0f}/"
      f"p90 {np.percentile(coins, 90):.0f}/max {coins.max():.0f}）；"
      f"t16 金币 中位 {np.nanmedian(lcoins):.0f}"
      f"（p10 {np.nanpercentile(lcoins, 10):.0f}/p90 {np.nanpercentile(lcoins, 90):.0f}）")
    P(f"  敌蚁 {ne.mean():.1f} 只；我塔 {nt.mean():.2f} 座；cd==0 占 {100 * (cds == 0).mean():.1f}%；"
      f"cd 中位 {np.median(cds):.0f}")

    def Vof(Pt, tag, cd, lvl):
        return Pt[f"{tag}|V|{cd}|{lvl}"]

    def price(Pt, tag, cd, lvl, d=30):
        lo, hi = lvl - d, lvl + d
        if lo < 0 or hi > max(COIN_LEVELS):
            return np.nan
        return (Vof(Pt, tag, cd, hi) - Vof(Pt, tag, cd, lo)) / (2 * d) * HP

    def own_price(Pt, tag, cd):
        lo, hi = f"{tag}|own|{cd}|-30", f"{tag}|own|{cd}|30"
        return (Pt[hi] - Pt[lo]) / 60.0 * HP if (lo in Pt and hi in Pt) else np.nan

    def cost90(Pt, tag, cd, lvl):
        if lvl - 90 < 0:
            return np.nan
        return (Vof(Pt, tag, cd, lvl - 90) - Vof(Pt, tag, cd, lvl)) * HP

    def own_cost90(Pt, tag, cd):
        lo, hi = f"{tag}|own|{cd}|-90", f"{tag}|own|{cd}|0"
        return (Pt[lo] - Pt[hi]) * HP if (lo in Pt and hi in Pt) else np.nan

    for tag, label, key in (("t0", "t0（决策时刻）", "P0"), ("lf", "t16（+16 回合的真实局面）", "P16")):
        sub = [r for r in rows if key in r]
        P("\n" + "=" * 122)
        P(f"1. 假说 1-a：∂V/∂金币 在 cd=0 vs cd>0 —— {label}（n={len(sub)}）")
        P("=" * 122)
        P("  定局面 sweep：同一局面上把金币三编码一起改（精确），中心差分 D=30 币。HP/100 币。")
        P(f"  {'金币水位':<10}{'cd=0':>16}{'cd=19':>16}{'cd=35':>16}{'cd19/cd0':>11}{'cd35/cd0':>11}")
        for lvl in [30, 60, 90, 120, 150, 210]:
            p0 = np.array([price(r[key], tag, 0, lvl) for r in sub]) * 100
            p19 = np.array([price(r[key], tag, 19, lvl) for r in sub]) * 100
            p35 = np.array([price(r[key], tag, 35, lvl) for r in sub]) * 100
            ok = np.isfinite(p0) & np.isfinite(p19) & np.isfinite(p35) & (np.abs(p0) > 1e-9)
            P(f"  {lvl:<10}"
              f"{np.nanmedian(p0):>+9.2f}({np.nanmean(p0):>+5.2f})"
              f"{np.nanmedian(p19):>+9.2f}({np.nanmean(p19):>+5.2f})"
              f"{np.nanmedian(p35):>+9.2f}({np.nanmean(p35):>+5.2f})"
              f"{(np.nanmedian(p19[ok] / p0[ok]) if ok.any() else float('nan')):>11.3f}"
              f"{(np.nanmedian(p35[ok] / p0[ok]) if ok.any() else float('nan')):>11.3f}")
        q0 = np.array([own_price(r[key], tag, 0) for r in sub]) * 100
        q19 = np.array([own_price(r[key], tag, 19) for r in sub]) * 100
        q35 = np.array([own_price(r[key], tag, 35) for r in sub]) * 100
        ok = np.isfinite(q0) & np.isfinite(q19) & np.isfinite(q35) & (np.abs(q0) > 1e-9)
        P(f"  **自己水位上**（中位 {np.nanmedian([r['coins'] if tag == 't0' else r['leaf_coins'] for r in sub]):.0f}"
          f" 币）：cd=0 {np.nanmedian(q0):+.2f} / cd=19 {np.nanmedian(q19):+.2f} / "
          f"cd=35 {np.nanmedian(q35):+.2f} HP/100 币；比值中位 "
          f"cd19/cd0 = **{np.nanmedian(q19[ok] / q0[ok]):.3f}**，"
          f"cd35/cd0 = **{np.nanmedian(q35[ok] / q0[ok]):.3f}**（n={int(ok.sum())}）")

        P(f"\n  花 90 币（闪电价）的 HP 代价 —— {label}")
        P(f"  {'金币水位':<10}{'cd=0':>10}{'cd=19':>10}{'cd=35':>10}")
        for lvl in [90, 120, 150, 210]:
            c0 = np.array([cost90(r[key], tag, 0, lvl) for r in sub])
            c19 = np.array([cost90(r[key], tag, 19, lvl) for r in sub])
            c35 = np.array([cost90(r[key], tag, 35, lvl) for r in sub])
            P(f"  {lvl:<10}{np.nanmedian(c0):>+10.3f}{np.nanmedian(c19):>+10.3f}"
              f"{np.nanmedian(c35):>+10.3f}")
        d0 = np.array([own_cost90(r[key], tag, 0) for r in sub])
        d19 = np.array([own_cost90(r[key], tag, 19) for r in sub])
        P(f"  自己水位：{np.nanmedian(d0):+.3f}（cd=0）/ {np.nanmedian(d19):+.3f}（cd=19）HP，"
          f"n={int(np.isfinite(d0).sum())}")

        P(f"\n2. 假说 1-b：∂V/∂cd —— {label}")
        P("  cd 只进 stats[26] ⇒ 打补丁精确。ΔV 相对 cd=0。")
        for lvl in (90, 150):
            rel = np.stack([np.array([r[key][f"{tag}|cd|{lvl}|{c}"] for c in CD_GRID]) for r in sub])
            rel = rel - rel[:, [0]]
            keep = np.abs(rel[:, -1]) < 3.0
            P(f"  金币={lvl}：cd0→35 = **{np.median(rel[keep, -1]) * HP:+.3f} HP**"
              f"（均值 {rel[keep, -1].mean() * HP:+.3f}，n={int(keep.sum())}）；"
              f"cd0→19 = {np.median(rel[keep, CD_GRID.index(19)]) * HP:+.3f} HP；"
              f"cd=0 处斜率 {np.median(rel[keep, 1] - rel[keep, 0]) * HP:+.3f} HP/回合；"
              f"「越长越差」占 {100 * (rel[keep, -1] < 0).mean():.0f}%")

    P("\n" + "=" * 122)
    P("3. 值网的价目表（真实决策点；HP；中位(均值)）")
    P("=" * 122)
    P(f"  {'项目':<44}{'t0':>20}{'t16':>20}")

    def both(nm, f0, f16, meta=True):
        a = np.array([f0(r) for r in rows], float)
        b = np.array([f16(r) for r in rows if "P16" in r], float)
        s0 = f"{np.nanmedian(a):+.3f}({np.nanmean(a):+.3f})" if meta else f"{np.nanmedian(a):+.3f}"
        s1 = f"{np.nanmedian(b):+.3f}({np.nanmean(b):+.3f})" if meta else f"{np.nanmedian(b):+.3f}"
        P(f"  {nm:<44}{s0:>20}{s1:>20}")

    both("加 1 座 BASIC 塔（毛价，不扣钱；热格）",
         lambda r: r["tower_hot"] * HP, lambda r: r["leaf_tower_gross"] * HP)
    both("加 1 座 BASIC 塔（净价，扣 15/30/45…；热格）",
         lambda r: r["towerpaid_hot"] * HP, lambda r: r["leaf_tower_paid"] * HP)
    both("满血 BASIC 可回收金币（0.9×建塔价）",
         lambda r: r["salvage_dv"] * HP, lambda r: r["leaf_salvage_dv"] * HP)
    both("空风暴（只写 board ch20，不杀蚁不扣钱）", lambda r: r["storm_fp_dv"] * HP,
         lambda r: np.nan)
    both("花 90 币（cd=0，level=90）",
         lambda r: cost90(r["P0"], "t0", 0, 90), lambda r: cost90(r["P16"], "lf", 0, 90))
    both("花 90 币（cd=19，level=90）",
         lambda r: cost90(r["P0"], "t0", 19, 90), lambda r: cost90(r["P16"], "lf", 19, 90))
    both("花 90 币（cd=0，level=150）",
         lambda r: cost90(r["P0"], "t0", 0, 150), lambda r: cost90(r["P16"], "lf", 0, 150))
    both("花 90 币（cd=19，level=150）",
         lambda r: cost90(r["P0"], "t0", 19, 150), lambda r: cost90(r["P16"], "lf", 19, 150))
    both("花 15 币（cd=0，自己水位）",
         lambda r: 15 * own_price(r["P0"], "t0", 0), lambda r: 15 * own_price(r["P16"], "lf", 0))

    # ---- 4. 放闪电的完整分解 ----
    casts = [r["cast"] for r in rows if r.get("cast")]
    P("\n" + "=" * 122)
    P(f"4. 假说 1-c：把「放闪电」逐项拆开（真实决策点上的完整反事实，5 因子精确 Shapley，n={len(casts)}）")
    P("=" * 122)
    if casts:
        nk = np.array([c["n_killed_cluster"] for c in casts], float)
        gold = np.array([c["gold"] for c in casts], float)
        bc = np.array([c["base_coins"] for c in casts], float)
        P(f"  落点簇（半径 3 最密处）平均删掉 {nk.mean():.2f} 只敌蚁、赏金 {gold.mean():.1f} 币；"
          f"计价基线钱包顶到 {bc.mean():.0f} 币")
        P(f"  （真实一次闪电实测杀 3.92 只、赏金 26.9 币，见 lightning_antkill_vs_net_20261105.md）")
        P(f"  {'项':<26}{'HP 中位':>10}{'HP 均值':>10}{'>0 占比':>9}")
        for k, nm in (("coins", "金币（−90+赏金）"), ("cd", "cd 0→35"),
                      ("usage", "usage+1"), ("ants", "敌蚁（删簇）"),
                      ("storm", "风暴 footprint(ch20)"), ("total", "合计")):
            x = np.array([c[k] for c in casts], float)
            P(f"  {nm:<26}{np.median(x):>+10.3f}{x.mean():>+10.3f}{100 * (x > 0).mean():>8.1f}%")

    # ---- 5. 塔价拆解 ----
    P("\n" + "=" * 122)
    P("5. 假说 2：塔价拆解（可回收金币 / 杀蚁 / 残余防御）")
    P("=" * 122)
    g = np.array([r["tower_hot"] for r in rows], float) * HP
    paid = np.array([r["towerpaid_hot"] for r in rows], float) * HP
    gnear = np.array([r["tower_near"] for r in rows], float) * HP
    gfar = np.array([r["tower_far"] for r in rows], float) * HP
    sv = np.array([r["salvage_dv"] for r in rows], float) * HP
    lg = np.array([r.get("leaf_tower_gross", np.nan) for r in rows], float) * HP
    lsv = np.array([r.get("leaf_salvage_dv", np.nan) for r in rows], float) * HP
    P(f"  ① 加一座 BASIC 塔毛价（三种落点）：热格(action_map[0] 最高) **{np.nanmedian(g):+.3f}**"
      f"（均值 {np.nanmean(g):+.3f}）、近基地 {np.nanmedian(gnear):+.3f}、"
      f"最远 {np.nanmedian(gfar):+.3f} HP；t16 热格 {np.nanmedian(lg):+.3f} HP")
    P(f"     净价（扣建塔钱）：t0 {np.nanmedian(paid):+.3f} HP；t16 "
      f"{np.nanmedian(np.array([r.get('leaf_tower_paid', np.nan) for r in rows], float) * HP):+.3f} HP")
    P(f"  ② 可回收金币（{int(np.median([r['salvage_coins'] for r in rows]))} 币）定价："
      f"t0 {np.nanmedian(sv):+.3f} HP；t16 {np.nanmedian(lsv):+.3f} HP")
    P("  ③ 杀蚁：0.43 只/15 回合 × 0.62 HP/只 = +0.27 HP（256 局实测）")
    for nm, gg, ss in (("t0", np.nanmedian(g), np.nanmedian(sv)),
                       ("t16", np.nanmedian(lg), np.nanmedian(lsv))):
        P(f"  ④ 残余「防御/其它」{nm}：{gg:+.3f} − {ss:+.3f} − 0.27 = **{gg - ss - 0.27:+.3f} HP**"
          f"（占塔价 {100 * (gg - ss - 0.27) / gg if abs(gg) > 1e-6 else float('nan'):.0f}%）")

    P("\n  ⑤ 塔价随敌方蚁数量（定局面配对：同格加塔，有敌蚁 vs 删光敌蚁）")
    both_ = np.array([r.get("tower_samecell_enemy", np.nan) for r in rows], float) * HP
    noe_ = np.array([r.get("tower_noenemy", np.nan) for r in rows], float) * HP
    ok = np.isfinite(both_) & np.isfinite(noe_)
    if ok.sum() > 20:
        P(f"    有敌蚁 {np.nanmedian(both_[ok]):+.3f} HP；删光敌蚁 {np.nanmedian(noe_[ok]):+.3f} HP；"
          f"**差 {np.nanmedian(both_[ok] - noe_[ok]):+.3f} HP**（n={int(ok.sum())}，"
          f"逐样本差的均值 {np.nanmean(both_[ok] - noe_[ok]):+.3f}）")
    P(f"\n    {'敌蚁数':<9}{'n':>7}{'t0 毛价':>10}{'t16 毛价':>10}")
    for lo, hi in [(0, 1), (2, 3), (4, 5), (6, 8), (9, 99)]:
        m = (ne >= lo) & (ne <= hi) & np.isfinite(g)
        if m.sum() < 20:
            continue
        P(f"    {f'{lo}-{hi}':<9}{int(m.sum()):>7}{np.nanmedian(g[m]):>+10.3f}"
          f"{np.nanmedian(lg[m]):>+10.3f}")

    P("\n  ⑥ 塔价随已有塔数")
    P(f"    {'已有塔':<8}{'n':>7}{'t0 毛价':>10}{'t16 毛价':>10}{'建塔价[币]':>12}{'退款[币]':>10}")
    for k in range(0, 6):
        m = (nt == k) & np.isfinite(g)
        if m.sum() < 20:
            continue
        P(f"    {k:<8}{int(m.sum()):>7}{np.nanmedian(g[m]):>+10.3f}{np.nanmedian(lg[m]):>+10.3f}"
          f"{build_cost(k):>12}{int(0.9 * build_cost(k)):>10}")

    out = REPO / out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rep) + "\n", encoding="utf-8")

    npz = dict(
        coins=coins, leaf_coins=lcoins, n_enemy=ne, n_tower=nt, cd=cds,
        tower_hot=g, tower_near=gnear, tower_far=gfar, tower_paid=paid,
        salvage_dv=sv, leaf_tower_gross=lg, leaf_salvage_dv=lsv,
        tower_noenemy=noe_, tower_samecell_enemy=both_,
        storm_fp=np.array([r["storm_fp_dv"] for r in rows], float) * HP,
    )
    if casts:
        for k in ("coins", "cd", "usage", "ants", "storm", "total"):
            npz[f"cast_{k}"] = np.array([c[k] for c in casts], float)
        npz["cast_nkilled"] = np.array([c["n_killed_cluster"] for c in casts], float)
    for tag, key in (("t0", "P0"), ("lf", "P16")):
        sub = [r for r in rows if key in r]
        npz[f"price_{tag}"] = np.array([[
            [r[key][f"{tag}|V|{cd}|{lvl}"] for lvl in COIN_LEVELS] for cd in CD_PROBE]
            for r in sub])
        npz[f"cdcurve_{tag}"] = np.stack([
            np.array([r[key][f"{tag}|cd|150|{c}"] for c in CD_GRID]) for r in sub])
    np.savez(REPO / "match_results" / "probe_two_hypotheses_256.npz", **npz)
    print(f"\n[落盘] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
