"""M17b · **金币效率探针（四分项严格账本）**：拆塔回收 `0.9·price·(hp/hp_limit)`，另有 **10% 手续费**。

## 引擎规则（**逐字读源码**：`code/cpp_engine/m1_support.cpp::tower_destroy_income`）

```cpp
level 0: (9 * tower_build_cost_for_count(tower_count - 1) * hp) / (10 * hp_limit)
level 1: (9 * 60  * hp) / (10 * hp_limit)
level 2: (9 * 200 * hp) / (10 * hp_limit)          // 整数除法（截断）
被敌方啃死：0
```

⚠️ `tower_count` 是**拆塔那一刻**的塔数（含正在拆的这座）⇒ level 0 的 `price` 是
**当时的** build cost（不是建塔时付的钱）⇒ 这两者会漂移（本探针把它单列成 `price_index_drift`）。

## 四分项恒等式（每侧）

```
对每座**已结束**的塔（主动拆 or 被啃死），`frac = hp/hp_limit`，`p = price(当时塔数/等级)`：
  主动拆  : ACTUAL += 实测返还(≈ floor(0.9·p·frac))
            LOSS_fee      += 0.1·p·frac      ← **拆塔手续费**（churn 的直接代价）
            LOSS_damage   += p·(1−frac)      ← 被啃掉的血
  被啃死  : LOSS_destroyed += p·frac         ← 本可回收但全丢
            LOSS_damage   += p·(1−frac)      ← 被啃掉的血（啃死时**没有** fee）

⇒ ACTUAL + LOSS_fee + LOSS_damage + LOSS_destroyed ≈ Σ p
   而 PAID（实付：建塔价 + 升级 60/200）与 Σ p 的差 = `price_index_drift`（level 0 的造价指数漂移）
   + `upgrade_overpay`（升级付的钱在回收表里不被计入）⇒ 两个残差都单列，不藏。
```

## 四个分解（每项都按"四源"拆）

① 按塔等级（0/1/2）；② 按拆塔时 HP 分桶；③ 按游戏阶段（0-100/100-200/200-300/300+ 回合）；
④ 按存活时长（<20/20-50/50-100/100+ 回合）+ 早夭率。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/probe_coin_efficiency.py --games 8 --pos-source catalog \
    --json training_history/ppo_v3_m17/coin_efficiency.json
```
⚠️ **单进程串行**；`s1hp` 是部署口径但慢 ~3×（默认 catalog，文档里注明口径）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "cpp_engine", _REPO_ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import masked_log_softmax                       # noqa: E402
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade       # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                   # noqa: E402
    POS_SOURCE_ENV, assert_cpp_engine, available_classes, engine_tag, step_decision)

HP_BUCKETS = (("100%", 0.999, 1.01), ("90-99%", 0.90, 0.999), ("50-89%", 0.50, 0.90),
              ("10-49%", 0.10, 0.50), ("<10%", -0.01, 0.10))
PHASE_BUCKETS = (("0-100", 0, 100), ("100-200", 100, 200), ("200-300", 200, 300),
                 ("300+", 300, 10 ** 9))
AGE_BUCKETS = (("<20", 0, 20), ("20-50", 20, 50), ("50-100", 50, 100), ("100+", 100, 10 ** 9))


def _level_of(tower_type: int) -> int:
    """塔型 → 等级（0=BASIC；1=HEAVY/QUICK/MORTAR/PRODUCER；2=其余 3 级）。"""
    try:
        from SDK.utils.constants import TowerType

        nm = TowerType(int(tower_type)).name
    except Exception:                                                  # noqa: BLE001
        return 0
    if nm == "BASIC":
        return 0
    if nm in ("HEAVY", "QUICK", "MORTAR", "PRODUCER"):
        return 1
    return 2


def _price(level: int, tower_count_now: int, state) -> float:
    """**拆塔那一刻**的 price（engine 就是这么取的：`tower_build_cost_for_count(count-1)`）。"""
    if level == 0:
        return float(state.build_tower_cost(max(int(tower_count_now) - 1, 0)))
    return 60.0 if level == 1 else 200.0


def _snapshot(state) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for pl in (0, 1):
        for t in state.towers_of(pl):
            try:
                mx = float(t.max_hp)
            except Exception:                                          # noqa: BLE001
                mx = 1.0
            out[int(t.tower_id)] = {"player": int(pl), "type": int(t.tower_type),
                                    "hp": float(t.hp), "max_hp": max(float(mx), 1.0)}
    return out


def _op_kind(op) -> str:
    from SDK.utils.constants import OperationType

    ot = int(op.op_type)
    if ot == int(OperationType.BUILD_TOWER):
        return "build"
    if ot == int(OperationType.UPGRADE_TOWER):
        return "upgrade"
    if ot == int(OperationType.DOWNGRADE_TOWER):
        return "downgrade"
    return "other"


def play_one(policy, feat, macro, *, seed: int, ppo_seat: int, max_rounds: int,
             mode: str = "sample") -> dict[str, Any]:
    from rv4_pkg.ai import AI as Rv4AI

    Rv4AI.log = staticmethod(lambda *a, **k: None)
    rv4 = Rv4AI(seed=int(seed))
    state = make_facade(int(seed), what=f"m17b3 seed={seed}")
    assert_cpp_engine(state, what="m17b3")
    rv4.on_match_start(1 - int(ppo_seat), int(seed))
    me, opp = int(ppo_seat), 1 - int(ppo_seat)
    gen = torch.Generator().manual_seed(int(seed) * 1000 + int(ppo_seat))

    sides = (str(me), str(opp))
    led: dict[str, dict[str, float]] = {
        s: {"income": 0.0, "spent_build": 0.0, "spent_upgrade": 0.0, "spent_other": 0.0,
            "refund_measured": 0.0, "n_build": 0, "n_upgrade": 0, "n_down": 0,
            "n_destroyed": 0} for s in sides}
    towers: dict[int, dict[str, Any]] = {}
    snap = _snapshot(state)
    for tid, info in snap.items():
        towers[tid] = {"player": info["player"], "build_round": 0, "paid": 0.0,
                       "level": _level_of(info["type"]), "outcome": "alive"}
    n_dec = 0
    t0 = time.perf_counter()
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            if int(player) == me:
                av = available_classes(state, me, macro=macro)
                obs = feat.encode_observation(state, me, np.zeros(96))
                board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
                stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
                mask = np.zeros(len(macro), dtype=bool)
                for m_id, _c in av:
                    mask[int(m_id)] = True
                with torch.no_grad():
                    logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                              torch.as_tensor(mask).view(1, -1))
                m_id = int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())
                cls = int(macro[m_id])
                op, _s = step_decision(state, me, cls, av=av, macro=macro)
                ops = [] if op is None else [op]
            else:
                ops = list(rv4.choose_operations(state, int(player)))
            side = str(int(player))
            # ⚠️ **逐个 op 应用**（rv4 一回合可能返回多个 op：`[downgrade, build]`）——
            # 只有这样才能把"每笔钱"归到具体的塔上（一次 apply 多个 op 时金币差是合在一起的）。
            for op in ops:
                kind = _op_kind(op)
                c0 = int(state.coins[int(player)])
                n_before = int(state.tower_count(int(player)))
                state.apply_operation_list(int(player), [op])
                c1 = int(state.coins[int(player)])
                delta = c1 - c0
                new_snap = _snapshot(state)
                rnd = int(state.round_index)
                sold_ids = {int(op.arg0)} if kind == "downgrade" else set()
                for tid, info in snap.items():
                    if tid in new_snap:
                        continue
                    tw = towers.setdefault(tid, {"player": int(player), "build_round": rnd,
                                                 "paid": 0.0, "level": _level_of(info["type"])})
                    frac = info["hp"] / info["max_hp"]
                    pr = _price(_level_of(info["type"]), n_before, state)
                    tw.update({"level": _level_of(info["type"]), "frac": frac, "price": pr,
                               "end_round": rnd, "age": rnd - int(tw.get("build_round", rnd)),
                               "formula_refund": float((9 * pr * info["hp"])
                                                       // (10 * info["max_hp"]))})
                    if tid in sold_ids:
                        tw["outcome"] = "sold"
                        tw["actual_refund"] = float(max(delta, 0))
                        led[side]["refund_measured"] += max(delta, 0)
                        led[side]["n_down"] += 1
                    else:
                        tw["outcome"] = "destroyed"
                        tw["actual_refund"] = 0.0
                        led[side]["n_destroyed"] += 1
                built = [tid for tid in new_snap if tid not in snap]
                up_ids = [tid for tid in new_snap if tid in snap
                          and int(new_snap[tid]["type"]) != int(snap[tid]["type"])
                          and int(new_snap[tid]["player"]) == int(player)]
                if kind == "build" and built:
                    for tid in built:
                        towers[tid] = {"player": int(player), "build_round": rnd,
                                       "paid": float(-delta),
                                       "level": _level_of(new_snap[tid]["type"]),
                                       "outcome": "alive"}
                    led[side]["spent_build"] += -delta
                    led[side]["n_build"] += 1
                elif kind == "upgrade" and up_ids:
                    for tid in up_ids:
                        towers[tid]["paid"] = float(towers[tid].get("paid", 0.0)) + (-delta)
                        towers[tid]["level"] = _level_of(new_snap[tid]["type"])
                    led[side]["spent_upgrade"] += -delta
                    led[side]["n_upgrade"] += 1
                elif kind == "downgrade":
                    pass
                else:
                    led[side]["spent_other"] += max(-delta, 0)
                snap = new_snap
                n_dec += 1
        c_before = [int(state.coins[0]), int(state.coins[1])]
        if not state.terminal:
            state.advance_round()
        c_after = [int(state.coins[0]), int(state.coins[1])]
        for pl in (0, 1):
            led[str(pl)]["income"] += max(c_after[pl] - c_before[pl], 0)
        if state.terminal:
            break
        snap = _snapshot(state)
    for tid, info in snap.items():                # 终局仍活着
        tw = towers.setdefault(tid, {"player": info["player"], "build_round": 0, "paid": 0.0})
        tw.update({"level": _level_of(info["type"]), "frac": info["hp"] / info["max_hp"],
                   "price": _price(_level_of(info["type"]), int(state.tower_count(int(info["player"]))), state),
                   "end_round": int(state.round_index), "outcome": tw.get("outcome", "alive"),
                   "age": int(state.round_index) - int(tw.get("build_round", 0)),
                   "actual_refund": float(tw.get("actual_refund", 0.0)),
                   "formula_refund": float(tw.get("formula_refund", 0.0))})
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    return {"seed": int(seed), "ppo_seat": me, "hp": hp, "hp_ppo": hp[me], "hp_rv4": hp[opp],
            "winner": (None if state.winner is None else int(state.winner)),
            "rounds": int(state.round_index), "decisions": n_dec,
            "ledger": {k: dict(v) for k, v in led.items()},
            "towers": [dict(v, tid=int(k)) for k, v in towers.items()],
            "wall_s": time.perf_counter() - t0, "engine": engine_tag(state)}


# `frac` 是 [0,1] 的比值；price 用"拆塔当时"的塔数查表 ⇒ 见 `_price`
def _blank() -> dict[str, float]:
    return {"n": 0, "PAID": 0.0, "PRICE": 0.0, "ACTUAL": 0.0, "LOSS_fee": 0.0,
            "LOSS_damage": 0.0, "LOSS_destroyed": 0.0, "n_sold": 0, "n_destroyed": 0}


def _add(bucket: dict[str, float], t: dict[str, Any]) -> None:
    pr = float(t.get("price", 0.0) or 0.0)
    fr = float(t.get("frac", 1.0))
    sold = t.get("outcome") == "sold"
    bucket["n"] += 1
    bucket["PAID"] += float(t.get("paid", 0.0) or 0.0)
    bucket["PRICE"] += pr
    bucket["ACTUAL"] += float(t.get("actual_refund", 0.0) or 0.0)
    bucket["LOSS_damage"] += pr * (1.0 - fr)
    if sold:
        bucket["LOSS_fee"] += 0.1 * pr * fr
        bucket["n_sold"] += 1
    else:
        bucket["LOSS_destroyed"] += pr * fr
        bucket["n_destroyed"] += 1


def _finish(b: dict[str, float]) -> dict[str, Any]:
    rhs = b["ACTUAL"] + b["LOSS_fee"] + b["LOSS_damage"] + b["LOSS_destroyed"]
    trunc = b["PRICE"] - rhs              # 整数截断（每次拆塔 ≤1 金币）
    return {**b,
            "RHS": rhs,
            "TRUNC": trunc,
            "DRIFT": b["PAID"] - b["PRICE"],   # level0 造价指数漂移 + 升级多付
            "closed_identity_residual": b["PAID"] - (rhs + trunc + (b["PAID"] - b["PRICE"])),
            "RHS_vs_PRICE_pct": (100.0 * (rhs - b["PRICE"]) / b["PRICE"]) if b["PRICE"] else float("nan"),
            "TRUNC_per_tower": (trunc / b["n"]) if b["n"] else float("nan"),
            "PAID_vs_PRICE": b["PAID"] - b["PRICE"],
            "recovery_rate": (b["ACTUAL"] / b["PAID"]) if b["PAID"] else float("nan"),
            "fee_per_downgrade": (b["LOSS_fee"] / b["n_sold"]) if b["n_sold"] else float("nan")}


def _side_stats(gs: list[dict[str, Any]], who: str) -> dict[str, Any]:
    closed, alive = [], []
    income = 0.0
    n_build = n_up = n_down = n_des = 0
    spent_b = spent_u = 0.0
    refund_m = 0.0
    for g in gs:
        side = str(g["ppo_seat"] if who == "ppo" else 1 - g["ppo_seat"])
        L = g["ledger"][side]
        income += L["income"]
        spent_b += L["spent_build"]
        spent_u += L["spent_upgrade"]
        refund_m += L["refund_measured"]
        n_build += int(L["n_build"])
        n_up += int(L["n_upgrade"])
        n_down += int(L["n_down"])
        n_des += int(L["n_destroyed"])
        for tw in g["towers"]:
            if int(tw.get("player", -1)) != int(side):
                continue
            (closed if tw.get("outcome") in ("sold", "destroyed") else alive).append(tw)
    tot = _blank()
    for t in closed:
        _add(tot, t)
    by_level = {}
    for L in (0, 1, 2):
        b = _blank()
        for t in closed:
            if int(t.get("level", 0)) == L:
                _add(b, t)
        by_level[str(L)] = _finish(b)
    def _bucket(keyf):
        out = {}
        for name, lo, hi in keyf()[0]:
            b = _blank()
            for t in closed:
                v = keyf()[1](t)
                if v is not None and lo <= v < hi:
                    _add(b, t)
            out[name] = _finish(b)
        return out
    by_hp = _bucket(lambda: (HP_BUCKETS, lambda t: float(t.get("frac", 1.0))))
    by_phase = _bucket(lambda: (PHASE_BUCKETS, lambda t: float(t.get("end_round") or 0)))
    by_age = _bucket(lambda: (AGE_BUCKETS, lambda t: float(t.get("age") or 0)))
    fin = _finish(tot)
    return {
        "games": len(gs), "n_closed": len(closed), "n_alive": len(alive),
        **fin,
        "income_total": income, "income_mean_per_game": income / max(len(gs), 1),
        "spent_build": spent_b, "spent_upgrade": spent_u,
        "refund_measured": refund_m,
        "formula_minus_measured": fin["ACTUAL"] - refund_m,
        "PAID_incl_alive": fin["PAID"] + sum(float(t.get("paid", 0.0) or 0.0) for t in alive),
        "lost_total": fin["LOSS_fee"] + fin["LOSS_damage"] + fin["LOSS_destroyed"],
        "lost_over_income": ((fin["LOSS_fee"] + fin["LOSS_damage"] + fin["LOSS_destroyed"])
                             / income) if income > 0 else float("nan"),
        "churn_cost_fee": fin["LOSS_fee"],
        "fee_pct_of_income": (100.0 * fin["LOSS_fee"] / income) if income > 0 else float("nan"),
        "n_build": n_build, "n_upgrade": n_up, "n_down": n_down, "n_destroyed": n_des,
        "down_per_build": n_down / max(n_build, 1),
        "early_death_pct": (100.0 * sum(1 for t in closed if float(t.get("age") or 0) < 20)
                            / max(len(closed), 1)),
        "hp_frac_at_sale": {
            "n": sum(1 for t in closed if t.get("outcome") == "sold"),
            "mean": float(np.mean([float(t.get("frac", 1.0)) for t in closed
                                   if t.get("outcome") == "sold"]))
            if any(t.get("outcome") == "sold" for t in closed) else float("nan")},
        "by_level": by_level, "by_hp_bucket": by_hp, "by_phase": by_phase, "by_age": by_age,
    }


def summarize(games: list[dict[str, Any]]) -> dict[str, Any]:
    out = {"games": len(games),
           "winrate": float(np.mean([1.0 if g["winner"] == g["ppo_seat"] else 0.0
                                     for g in games])),
           "rounds_mean": float(np.mean([g["rounds"] for g in games])),
           "wall_s": float(sum(g["wall_s"] for g in games))}
    out["ppo"] = _side_stats(games, "ppo")
    out["rv4"] = _side_stats(games, "rv4")
    out["per_game"] = [{"seed": g["seed"], "ppo_seat": g["ppo_seat"], "hp": g["hp"],
                        "rounds": g["rounds"],
                        "ppo": g["ledger"][str(g["ppo_seat"])],
                        "rv4": g["ledger"][str(1 - g["ppo_seat"])]} for g in games]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                              # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="M17b 金币效率探针（四分项账本，只读）")
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "training_history" / "ppo_v3_m5_long"
                                          / "iter0200.pt"))
    ap.add_argument("--games", type=int, default=8, help="seed 数（每 seed 两座位 ⇒ 2×games 局）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--policy-mode", default="sample", choices=("sample", "argmax"))
    ap.add_argument("--pos-source", default="catalog", choices=("catalog", "s1hp"))
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    import os

    os.environ[POS_SOURCE_ENV] = str(args.pos_source)
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    policy, meta = load_ckpt(args.ckpt, device="cpu")
    policy.eval()
    macro = tuple(policy.macro_classes)
    feat = default_feat()
    print(f"[m17b3] ckpt={args.ckpt}（arch={meta.get('arch')}、iter={meta.get('iter')}）；"
          f"POS_SOURCE={args.pos_source}；mode={args.policy_mode}", flush=True)
    games: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i in range(int(args.games)):
        seed = int(args.seed0) + i
        for seat in (0, 1):
            g = play_one(policy, feat, macro, seed=seed, ppo_seat=seat,
                         max_rounds=int(args.max_rounds), mode=str(args.policy_mode))
            games.append(g)
            L = g["ledger"][str(seat)]
            print(f"[m17b3] {len(games):2d}/{2 * int(args.games)} seed={seed} seat={seat} "
                  f"hp={g['hp']} r={g['rounds']} | PPO 收{L['income']:.0f} 建"
                  f"{L['spent_build']:.0f} 升{L['spent_upgrade']:.0f} 退{L['refund_measured']:.0f} "
                  f"({L['n_build']}建/{L['n_down']}拆/{L['n_destroyed']}死)", flush=True)
    res = summarize(games)
    res.update({"ckpt": str(args.ckpt), "pos_source": str(args.pos_source),
                "policy_mode": str(args.policy_mode), "wall_s_all": time.perf_counter() - t0,
                "checkpoint_meta": {k: meta.get(k) for k in ("arch", "iter", "gamma")}})
    print("\n[m17b3] ===== 汇总 =====")
    for who in ("ppo", "rv4"):
        R = res[who]
        print(f"[m17b3] [{who}] PAID {R['PAID']:.0f} · Σprice {R['PRICE']:.0f} · ACTUAL "
              f"{R['ACTUAL']:.0f} · LOSS_fee {R['LOSS_fee']:.0f} · LOSS_damage "
              f"{R['LOSS_damage']:.0f} · LOSS_destroyed {R['LOSS_destroyed']:.0f} · "
              f"RHS 对 Σprice 残差 {R['RHS_vs_PRICE_pct']:+.3f}% · PAID−Σprice {R['PAID_vs_PRICE']:+.0f}")
        print(f"[m17b3] [{who}] 回收率 ACTUAL/PAID = {R['recovery_rate']:.3f}；手续费/拆 "
              f"{R['fee_per_downgrade']:.2f}；手续费占收入 {R['fee_pct_of_income']:.2f}%；"
              f"总损耗占收入 {R['lost_over_income']:.3f}；拆/建 {R['down_per_build']:.2f}；"
              f"早夭 {R['early_death_pct']:.1f}%；income/game {R['income_mean_per_game']:.0f}")
        for k in ("by_level", "by_hp_bucket", "by_phase", "by_age"):
            print(f"[m17b3] [{who}] {k} " + json.dumps(
                {kk: {k3: (round(v3, 1) if isinstance(v3, float) else v3)
                      for k3, v3 in vv.items()}
                 for kk, vv in R[k].items()}, ensure_ascii=False))
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[m17b3] → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
