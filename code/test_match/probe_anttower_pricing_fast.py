"""**快速版**蚁/塔/币定价探针（2026-11-08）：把"自对弈采样"和"每 ckpt 的评估"解耦。

原版 `probe_value_enemy_ants.py` 每个 ckpt 都要重跑一遍 **4 局 rule_v4 自对弈**（这才是 7 分钟的大头，
不是 encode/forward：实测 encode 只有 **0.51 ms/次**、forward 更便宜）。
本版把流程拆成两段：

1. `--build-cache`（只跑一次，~3 分钟）：4 局 rule_v4 自对弈 ⇒ 1,466 个局面 ⇒ 存
   `match_results/probe_ant_snaps_v1.pkl`；
2. 默认（每个 ckpt ~20 秒）：读缓存 ⇒ **把所有干预的 (stats, board) 堆成大 batch** ⇒
   `torch` 一次性批量前向（有 CUDA 就上 GPU）⇒ 汇总。

干预定义、口径、样本集**与原版完全一致**（同一个 seed/`--games 4 --every 2`、同一个
"自洽 vs 只走 board" 区分、同样的 ×20 = HP 换算），所以数字可以直接和
`docs/lightning_antkill_vs_net_20261105.md` 的 +0.62 / +0.59 / 1.9~2.5 对比。

用法：
    # ① 建缓存（一次）
    python code/test_match/probe_anttower_pricing_fast.py --build-cache
    # ② 跑 11 个 ckpt（incumbent + 9 臂 + 可选）
    python code/test_match/probe_anttower_pricing_fast.py
    # ③ 只跑指定的几个臂 / 临时加 ckpt（不改 ARMS 硬编码）：
    python code/test_match/probe_anttower_pricing_fast.py \
        --extra-ckpts v1_terminal=training_history/value_retrain_v2/v1_terminal.pt \
        --only incumbent,v1_terminal

2026-11-12 追加（塔/蚁定价对比用，见 `docs/value_net_retrain_v2_td_bootstrap_20261108.md` §10）：
  * `--extra-ckpts name=path,...` 临时加臂、`--only name,...` 只跑指定臂（默认全跑，行为不变）；
  * 新增干预 **拆一座 BASIC 塔**（退款 = 引擎 `destroy_tower_income(tower_count, tower)`，逐局面精确），
    于是能给出「塔价拆解」：塔价(含币) − 退款→HP − 杀蚁项 = 防御残余；
  * 杀蚁项用 256 局实测的 **0.43 只/塔·15 回合**（`docs/lightning_antkill_vs_net_20261105.md` §1.3）
    × 该臂自己的蚁价；退款→HP 用该臂自己的币价换（`(|花90币|+得90币)/2/90`），都是**近似**，
    只在跨臂比较时用（绝对值与 `two_hypotheses_quant_20261105.md` §2.4 的表不同口径，别直接比）。
"""
from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
import time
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

from SDK.backend.model import Tower                                     # noqa: E402
from SDK.backend.state import PythonBackendState                        # noqa: E402
from SDK.utils.constants import PLAYER_BASES, TowerType                  # noqa: E402
from SDK.utils.geometry import hex_distance                             # noqa: E402
from my_ai.az_intent.az_selfplay import load_three_models                # noqa: E402
from my_ai.fireable_features import FeatureExtractor                     # noqa: E402

HP = 20.0
LIGHTNING_RADIUS = 3
CH_ENEMY_ANT = 11
CH_MY_ANT = 10
CACHE = REPO / "match_results" / "probe_ant_snaps_v1.pkl"

ARMS = [
    ("incumbent", "checkpoints/posnet_A_k5_m32.pt"),
    ("arm_terminal", "training_history/value_retrain_v1/arm_terminal.pt"),
    ("arm_kgeo50", "training_history/value_retrain_v1/arm_kgeo50.pt"),
    ("arm_kgeo25", "training_history/value_retrain_v1/arm_kgeo25.pt"),
    ("arm_kgeo10", "training_history/value_retrain_v1/arm_kgeo10.pt"),
    ("arm_kgeo100", "training_history/value_retrain_v1/arm_kgeo100.pt"),
    ("arm_rel50", "training_history/value_retrain_v1/arm_rel50.pt"),
    ("arm_relk50", "training_history/value_retrain_v1/arm_relk50.pt"),
    ("arm_abs50", "training_history/value_retrain_v1/arm_abs50.pt"),
    ("arm_aux2_kgeo50", "training_history/value_retrain_v1/arm_aux2_kgeo50.pt"),
    # 嫁接到现役 ckpt 的两个（class/pos 逐位照抄现役、只换 value_state）——就是 A/B 用的那两个
    ("abs50_grafted", "checkpoints/abs50_grafted.pt"),
    ("kgeo50_grafted", "checkpoints/kgeo50_grafted.pt"),
]


def _load_ai():
    spec = importlib.util.spec_from_file_location("rv4_probe_fast", ORIG / "ai.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rv4_probe_fast"] = mod
    spec.loader.exec_module(mod)
    mod.RuleBasedAI.log = staticmethod(lambda message: None)
    return mod.AI


def raw(state):
    return getattr(state, "_state", state)


def drop_ants(state, ids):
    ids = set(ids)
    st = state.clone()
    r = raw(st)
    r.ants = [a for a in r.ants if a.ant_id not in ids]
    return st


def build_snaps(games: int, every: int, max_rounds: int, seed0: int):
    AI = _load_ai()
    feat = FeatureExtractor(max_actions=96)
    snaps = []
    for g in range(games):
        seed = seed0 + g
        ais = [AI(seed=seed), AI(seed=seed)]
        st = PythonBackendState.initial(seed=seed, cold_handle_rule_illegal=True)
        for rnd in range(max_rounds):
            if st.terminal:
                break
            ops = [list(ais[0].choose_operations(st, 0)), list(ais[1].choose_operations(st, 1))]
            for pl in (0, 1):
                st.apply_operation_list(pl, ops[pl])
            if not st.terminal:
                st.advance_round()
            if rnd % every == 0 and not st.terminal:
                for p in (0, 1):
                    if len(st.ants_of(1 - p)) > 0:
                        snaps.append((st.clone(), p))
        print(f"  [game {g}] seed={seed} rounds={st.round_index} "
              f"hp={st.bases[0].hp}:{st.bases[1].hp} snaps={len(snaps)}", flush=True)
    return snaps


def refund_of(state, p):
    """卖一座 BASIC 塔的退款（引擎口径，逐局面精确）：`0.9 · cost(塔数−1) · hp/max_hp`。

    选「hp 最低」的那座（退款最少的保守口径）。没有己方塔 ⇒ None。
    """
    tw = state.towers_of(p)
    if not tw:
        return None
    ts = min(tw, key=lambda t: t.hp)
    r = raw(state)
    return ts, int(r.destroy_tower_income(r.tower_count(p), ts))


def variants_of(feat, state, p):
    """返回 [(name, stats, board)]，第一个是 `_v0`（基线）。与原版逐条对应。"""
    e = 1 - p
    my_ants, en_ants = state.ants_of(p), state.ants_of(e)

    def enc(st):
        o = feat.encode_observation(st, p, np.zeros(96))
        return o["stats"].copy(), o["board"].copy()

    s0, b0 = enc(state)
    out = [("_v0", s0, b0)]

    def add(name, st):
        s, b = enc(st)
        out.append((name, s, b))

    def add_board(name, board):
        out.append((name, s0.copy(), board))

    # 1) 删 1 只敌蚁（离我基地最近）
    mb = PLAYER_BASES[p]
    near = min(en_ants, key=lambda an: hex_distance(an.x, an.y, *mb))
    add("删 1 只敌蚁（最靠近我基地）· 自洽", drop_ants(state, [near.ant_id]))
    bm = b0.copy()
    bm[CH_ENEMY_ANT, near.x, near.y] = max(
        0.0, bm[CH_ENEMY_ANT, near.x, near.y] - near.hp / max(near.max_hp, 1))
    add_board("删 1 只敌蚁（最靠近我基地）· 只走 board ch11", bm)

    # 2) 删 1 只我蚁（离敌基地最近）
    if my_ants:
        eb = PLAYER_BASES[e]
        front = min(my_ants, key=lambda an: hex_distance(an.x, an.y, *eb))
        add("删 1 只我蚁（最靠近敌基地）· 自洽", drop_ants(state, [front.ant_id]))
        b3 = b0.copy()
        b3[CH_MY_ANT, front.x, front.y] = max(
            0.0, b3[CH_MY_ANT, front.x, front.y] - front.hp / max(front.max_hp, 1))
        add_board("删 1 只我蚁 · 只走 board ch10", b3)

    # 3) 闪电簇（半径 3 最密处全灭）
    best, best_n = None, -1
    for cand in en_ants:
        n = sum(1 for an in en_ants
                if hex_distance(cand.x, cand.y, an.x, an.y) <= LIGHTNING_RADIUS)
        if n > best_n:
            best, best_n = cand, n
    cluster = [an for an in en_ants
               if hex_distance(best.x, best.y, an.x, an.y) <= LIGHTNING_RADIUS]
    add("闪电簇（半径3最密处全灭）· 自洽", drop_ants(state, [an.ant_id for an in cluster]))
    b4 = b0.copy()
    for an in cluster:
        b4[CH_ENEMY_ANT, an.x, an.y] = max(
            0.0, b4[CH_ENEMY_ANT, an.x, an.y] - an.hp / max(an.max_hp, 1))
    add_board("闪电簇 · 只走 board ch11", b4)

    # 4) 敌蚁全体 −10% 血
    ids_hp = {an.ant_id: max(1, int(round(an.hp * 0.10))) for an in en_ants}
    st10 = state.clone()
    for an in raw(st10).ants:
        if an.ant_id in ids_hp:
            an.hp = max(1, an.hp - ids_hp[an.ant_id])
    add("敌蚁全体 −10% 血 · 自洽", st10)

    # 5) 敌蚁全灭
    add("敌蚁全灭 · 自洽", drop_ants(state, [an.ant_id for an in en_ants]))

    # 6) 花 90 币
    st6 = state.clone()
    st6.coins[p] = max(0, st6.coins[p] - 90)
    add("花 90 币（闪电价格）· 自洽", st6)

    # 7) 闪电 t+0 净收益
    gold = 0
    for an in cluster:
        gold += 18 if int(an.kind) == 1 else [6, 10, 14][min(an.level, 2)]
    st7 = drop_ants(state, [an.ant_id for an in cluster])
    st7 = st7.clone()
    st7.coins[p] = max(0, st7.coins[p] - 90 + gold)
    add("闪电 t+0 净收益（簇灭+击杀金币−90币）", st7)

    # 8) 我方基地血 −20
    st8 = state.clone()
    st8.bases[p].hp -= 20
    add("我方基地血 −20（值网主币）· 自洽", st8)

    # 8b) 我方金币 +90
    st8b = state.clone()
    st8b.coins[p] = st8b.coins[p] + 90
    add("我方金币 +90 · 自洽", st8b)

    # 8c) 建一座 BASIC 塔（最多 3 个候选格）
    cost = int(state.build_tower_cost())
    occ = b0[4] > 0.5
    cands = [(x, y) for (x, y) in state.strategic_slots(p) if not occ[x, y]]
    placed = 0
    for (x, y) in cands:
        if placed >= 3 or state.coins[p] < cost:
            break
        stt = state.clone()
        stt.coins[p] = stt.coins[p] - cost
        r = raw(stt)
        r.towers.append(Tower(tower_id=r.next_tower_id, player=p, x=x, y=y,
                              tower_type=TowerType.BASIC))
        r.next_tower_id += 1
        add(f"建一座 BASIC 塔（含 {cost} 币）· 自洽", stt)
        placed += 1

    # 8d) 拆（卖）一座 BASIC 塔：塔 −1、退款 = 引擎 destroy_tower_income（2026-11-12 新增）
    rf = refund_of(state, p)
    if rf is not None:
        ts, refund = rf
        stt = state.clone()
        r = raw(stt)
        r.towers = [t for t in r.towers if t.tower_id != ts.tower_id]
        stt.coins[p] = stt.coins[p] + refund
        add(f"拆一座 BASIC 塔（退款 {refund} 币）· 自洽", stt)
    return out, cost


def forward(model, S, B, chunk=2048):
    dev = next(model.parameters()).device
    out = np.empty(len(S), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(S), chunk):
            st = torch.from_numpy(np.ascontiguousarray(S[i:i + chunk])).float().to(dev)
            bd = torch.from_numpy(np.ascontiguousarray(B[i:i + chunk])).float().to(dev)
            o = model(bd, st)
            v = o["value"] if isinstance(o, dict) else o
            out[i:i + chunk] = v.detach().cpu().numpy().ravel()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="match_results/probe_anttower_pricing_fast.txt")
    ap.add_argument("--extra-ckpts", default="",
                    help="临时加臂：`name=path,name2=path2`（path 可省 name ⇒ 用文件 stem）")
    ap.add_argument("--only", default="",
                    help="只跑这些臂（逗号分隔，名字同 ARMS/--extra-ckpts；缺省全跑）")
    a = ap.parse_args()

    arms = list(ARMS)
    for tok in (a.extra_ckpts or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            nm, pt = tok.split("=", 1)
            arms.append((nm.strip(), pt.strip()))
        else:
            arms.append((Path(tok).stem, tok))
    if a.only:
        want = [x.strip() for x in a.only.split(",") if x.strip()]
        known = {n for n, _ in arms}
        miss = [w for w in want if w not in known]
        if miss:
            raise SystemExit(f"[arms] --only 里有未注册的臂：{miss}（可用：{sorted(known)}）")
        order = {n: i for i, (n, _) in enumerate(arms)}
        arms = sorted(((n, p) for n, p in arms if n in set(want)), key=lambda x: order[x[0]])
    print(f"[arms] 跑 {len(arms)} 个：{', '.join(n for n, _ in arms)}", flush=True)

    if a.build_cache or not CACHE.exists():
        print(f"[cache] 建缓存：{a.games} 局 rule_v4 自对弈 …", flush=True)
        t0 = time.perf_counter()
        snaps = build_snaps(a.games, a.every, a.max_rounds, a.seed)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("wb") as fh:
            pickle.dump(snaps, fh, protocol=4)
        print(f"[cache] {len(snaps)} 个局面 → {CACHE}  "
              f"({CACHE.stat().st_size/1048576:.1f} MB, {time.perf_counter()-t0:.0f}s)", flush=True)
        if a.build_cache:
            return 0
    else:
        with CACHE.open("rb") as fh:
            snaps = pickle.load(fh)
        print(f"[cache] 读缓存 {len(snaps)} 个局面 ← {CACHE}", flush=True)

    # 一次性把所有 (局面, 干预) 都 encode 好
    print("[encode] 构建全部干预 …", flush=True)
    t0 = time.perf_counter()
    feat = FeatureExtractor(max_actions=96)
    names_by_snap: list[list[str]] = []
    S_all, B_all = [], []
    costs: list[int] = []
    refunds: list[int] = []                     # 只收「有己方塔」的局面（卖塔可执行）
    for k, (st, p) in enumerate(snaps):
        vs, cost = variants_of(feat, st, p)
        costs.append(int(cost))
        rf = refund_of(st, p)
        if rf is not None:
            refunds.append(int(rf[1]))
        names_by_snap.append([nm for nm, _, _ in vs])
        for (_, s, b) in vs:
            S_all.append(s)
            B_all.append(b)
    S_all = np.stack(S_all)
    B_all = np.stack(B_all)
    print(f"[encode] {len(S_all)} 个样本（{len(snaps)} 局面 × 平均 "
          f"{len(S_all)/len(snaps):.1f} 个干预）  {time.perf_counter()-t0:.1f}s", flush=True)

    use_cuda = torch.cuda.is_available()
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    say(f"[device] {'cuda' if use_cuda else 'cpu'}；样本 {S_all.shape} / {B_all.shape}")
    say("=" * 118)
    say(f"{'ckpt':<18}{'∂V/∂敌蚁':>11}{'建塔(含15币)':>14}{'花90币':>10}{'+90币':>9}"
        f"{'闪电簇全灭':>11}{'敌蚁全灭':>10}{'基地血-20':>11}{'秒':>6}")
    say("=" * 118)

    results = {}
    for tag, ck in arms:
        t1 = time.perf_counter()
        _, _, vm = load_three_models(str(REPO / ck))
        vm.eval()
        if use_cuda:
            vm = vm.cuda()
        v = forward(vm, S_all, B_all)
        # 逐局面扣掉 _v0，再按干预名汇总
        acc = defaultdict(list)
        idx = 0
        for k in range(len(snaps)):
            names = names_by_snap[k]
            m = len(names)
            block = v[idx:idx + m]
            idx += m
            v0 = float(block[0])
            for j, nm in enumerate(names[1:], start=1):
                acc[nm].append(float(block[j]) - v0)
        got = {nm: (float(np.mean(x)) * HP, len(x)) for nm, x in acc.items()}

        def g(key, default=float("nan")):
            for nm, val in got.items():
                if nm.startswith(key):
                    return val[0]
            return default

        ant = g("删 1 只敌蚁（最靠近我基地）· 自洽")
        ant_bd = g("删 1 只敌蚁（最靠近我基地）· 只走 board ch11")
        tow = g("建一座 BASIC 塔")
        sell = g("拆一座 BASIC 塔")
        co = g("花 90 币")
        ci = g("我方金币 +90")
        cl = g("闪电簇（半径3最密处全灭）· 自洽")
        ak = g("敌蚁全灭 · 自洽")
        bh = g("我方基地血 −20")
        dt = time.perf_counter() - t1
        results[tag] = dict(ant=ant, ant_board=ant_bd, tow=tow, sell=sell,
                            coin_out=co, coin_in=ci,
                            cluster=cl, allkill=ak, basehp=bh, secs=dt)
        say(f"{tag:<18}{ant:>+11.3f}{tow:>+14.3f}{co:>+10.3f}{ci:>+9.3f}"
            f"{cl:>+11.3f}{ak:>+10.3f}{bh:>+11.2f}{dt:>6.1f}")
        del vm
        if use_cuda:
            torch.cuda.empty_cache()

    say("\n" + "=" * 118)
    say("相对现役 valnet_A2（蚁价 / 塔价 / 塔÷蚁；蚁价另有 board 口径）")
    say("=" * 118)
    base = results.get("incumbent")
    say(f"{'ckpt':<18}{'蚁价(自洽)':>11}{'蚁价(board)':>11}{'Δ蚁价':>9}{'蚁价×':>8}"
        f"{'Δ塔价':>9}{'塔价×':>8}{'塔/蚁':>8}")
    for tag, _ in arms:
        r = results[tag]
        if base is not None:
            d_ant, r_ant = r["ant"] - base["ant"], r["ant"] / base["ant"]
            d_tow, r_tow = r["tow"] - base["tow"], r["tow"] / base["tow"]
        else:
            d_ant = r_ant = d_tow = r_tow = float("nan")
        say(f"{tag:<18}{r['ant']:>+11.3f}{r.get('ant_board', float('nan')):>+11.3f}"
            f"{d_ant:>+9.3f}{r_ant:>8.2f}{d_tow:>+9.3f}{r_tow:>8.2f}"
            f"{r['tow']/max(1e-9, r['ant']):>8.2f}")

    # ---- 塔价拆解（2026-11-12 新增）：塔价(含币) − 退款→HP − 杀蚁项 = 防御残余 ------- #
    # 口径：退款 = 引擎 destroy_tower_income 的逐局面均值（币），用**该臂自己的币价**换 HP：
    #       coin_rate = (|花 90 币| + 得 90 币) / 2 / 90  [HP/币]
    #       杀蚁项 = 0.43 只/(塔·15 回合) × 该臂蚁价（0.43 来自 256 局实测，§1.3）
    # ⚠️ 与 `two_hypotheses_quant_20261105.md` §2.4 的绝对值不同口径（那里用分层币价表），
    #    只用于**跨臂**比较。
    KILLS_PER_TOWER = 0.43
    say("\n" + "=" * 118)
    say("塔价拆解（退款 = 引擎 destroy_tower_income 均值；退款→HP 用该臂自身币价）")
    say("=" * 118)
    say(f"{'ckpt':<18}{'蚁价':>8}{'塔价(含币)':>11}{'拆塔卖价':>10}{'退款币':>8}"
        f"{'退款→HP':>9}{'杀蚁项':>8}{'防御残余':>9}{'币价[HP/币]':>12}")
    rf_mean = float(np.mean(refunds)) if refunds else float("nan")
    say(f"{'（样本常数）':<18}{'':>8}{'建塔价均值':>11}{f'{np.mean(costs):.1f}':>10}"
        f"{rf_mean:>9.1f}{' n(卖塔)=' + str(len(refunds)):>10}")
    for tag, _ in arms:
        r = results[tag]
        coin_rate = (abs(r["coin_out"]) + r["coin_in"]) / 2.0 / 90.0
        refund_hp = rf_mean * coin_rate
        kills_hp = KILLS_PER_TOWER * r["ant"]
        resid = r["tow"] - refund_hp - kills_hp
        r.update(coin_rate=coin_rate, refund_coins=rf_mean, refund_hp=refund_hp,
                 kills_hp=kills_hp, defense=resid)
        say(f"{tag:<18}{r['ant']:>+8.3f}{r['tow']:>+11.3f}{r['sell']:>+10.3f}"
            f"{rf_mean:>8.1f}{refund_hp:>+9.3f}{kills_hp:>+8.3f}{resid:>+9.3f}{coin_rate:>12.5f}")

    op = Path(a.out)
    op = op if op.is_absolute() else (REPO / op)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[落盘] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
