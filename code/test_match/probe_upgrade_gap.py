"""M16 · **3 级升级的"不能" vs "不会"**（只读探针，不训练、不改现有代码）。

背景（M16 任务书 + 我方统计）：训练/评测里**升级类的占比只有 1–3%，而且 3 级升级恒为 0**
（出现过的升级类只有 `{1,5,9,13}` = BASIC 的直接子类；`2,3,4,6,7,8,10,11,12,14,15` 全为 0），
而部署搜索的 192 局 dump 里升级占 **4.93%**、且**有** 3 级。要分辨两种解释：

* **①"不能"**：3 级升级在 `available_classes` 里几乎从不出现（因为很少升到 2 级 / 缺 200 金币）
  ⇒ 修法是"提高 2 级升级率 / 攒钱"；
* **②"不会"**：3 级升级**合法**却几乎不被选 ⇒ 这是**可修的缺口**（加先验 / 辅助奖励）。

本脚本做的事（全部只读）：让一个已训策略在 **C++ facade** 上跑 N 局 vs **rule_v4**（`sample` +
catalog 位置层，与评测同口径），**逐决策**记录：

1. `available_classes` 里有没有 **2 级类** `{1,5,9,13}` / **3 级类** `{2,3,4,6,7,8,10,11,12,14,15}`；
2. 场上**己方** 1/2/3 级塔的数量（按 `tower_type` 精确分类，不按类号 —— 类 13 是
   "BASIC→PRODUCER" 与 "PRODUCER→PRODUCER_FAST" **共用**的重载类，按类号会分不清）；
3. **条件选择率**：在"3 级合法"的决策上被选中的比例（= "不会" 的度量），2 级同理；
4. 3 级**不合法**的原因分解：有 2 级塔但**没钱**（`LEVEL3_TOWER_UPGRADE_COST = 200`）/
   **根本没有 2 级塔** / 有 2 级塔且有钱但 `can_apply` 仍不过（其他原因）；
5. 金币分布（在 3 级合法 / 有 2 级塔的决策上）与"离 200 还差多少"。

用法：

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/probe_upgrade_gap.py \
    --ckpt training_history/ppo_v3_m7_long2/iter0200.pt --games 8 --seed0 7000000 \
    --pos-source catalog --json training_history/ppo_v3_m16/upgrade_gap.json
```

⚠️ 纪律：机器上可能还有长跑在跑（m15）。默认 `--workers 1`（**串行、单进程**）；要并行也 ≤4。
"""
from __future__ import annotations

import argparse
import json
import statistics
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
from my_ai.az_intent.ppo_v3_collect import (                              # noqa: E402
    default_feat, make_facade)
from my_ai.az_intent.ppo_v3_pos import (                                  # noqa: E402
    POS_SOURCE_ENV, assert_cpp_engine, available_classes, class_semantics,
    engine_tag, step_decision)

#: 2 级塔的**类号**（BASIC 的直接子类）与 3 级塔的类号
L2_CLASSES = (1, 5, 9, 13)
L3_CLASSES = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
#: 按 `TowerType` **精确**分级（类 13 是重载类 ⇒ 只按 tower_type 分类才可靠）
L1_TYPES = ("BASIC",)
L2_TYPES = ("HEAVY", "QUICK", "MORTAR", "PRODUCER")
L3_TYPES = ("HEAVY_PLUS", "ICE", "BEWITCH", "QUICK_PLUS", "DOUBLE", "SNIPER",
            "MORTAR_PLUS", "PULSE", "MISSILE", "PRODUCER_FAST", "PRODUCER_SIEGE",
            "PRODUCER_MEDIC")


def _tower_level_name(t: Any) -> str:
    """`TowerType` 的名字（用于精确分级）；拿不到就返回 `"?<repr>"`。"""
    try:
        from SDK.utils.constants import TowerType

        return TowerType(int(t.tower_type)).name
    except Exception:                                                     # noqa: BLE001
        return f"?{getattr(t, 'tower_type', 'None')}"


def _tower_counts(towers: list) -> tuple[int, int, int]:
    """`(1 级, 2 级, 3 级)` 塔数（按 tower_type 名字精确分级）。"""
    n1 = n2 = n3 = 0
    for t in towers:
        nm = _tower_level_name(t)
        if nm in L2_TYPES:
            n2 += 1
        elif nm in L3_TYPES:
            n3 += 1
        else:
            n1 += 1                     # BASIC（或未知 → 记成 1 级）
    return n1, n2, n3


def _quantiles(x: Sequence[float]) -> dict[str, float]:
    if not x:
        return {}
    a = np.asarray(x, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "p10": float(np.percentile(a, 10)),
            "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "min": float(a.min()), "max": float(a.max())}


def play_one(policy, feat, macro, *, seed: int, ppo_seat: int, max_rounds: int,
             mode: str = "sample", l3_cost: int = 200) -> dict[str, Any]:
    """一局：PPO（sample）vs rule_v4，**逐决策**记录升级相关的读数。"""
    from rv4_pkg.ai import AI as Rv4AI

    Rv4AI.log = staticmethod(lambda *a, **k: None)      # 关掉它写 135 MB 的 ai_decisions.log
    rv4 = Rv4AI(seed=int(seed))
    state = make_facade(int(seed), what=f"m16 seed={seed}")
    assert_cpp_engine(state, what="m16")
    rv4.on_match_start(1 - int(ppo_seat), int(seed))
    gen = torch.Generator().manual_seed(int(seed) * 1000 + int(ppo_seat))

    recs: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            if int(player) == int(ppo_seat):
                towers = list(state.towers_of(int(player)))
                coins = int(state.coins[int(player)])
                n1, n2, n3 = _tower_counts(towers)
                av = available_classes(state, int(player), macro=macro)
                av_cls = [int(c) for _m, c in av]
                has_l2 = any(c in L2_CLASSES for c in av_cls)
                has_l3 = any(c in L3_CLASSES for c in av_cls)
                obs = feat.encode_observation(state, int(player), np.zeros(96))
                board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
                stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
                mask = np.zeros(len(macro), dtype=bool)
                for m_id, _c in av:
                    mask[int(m_id)] = True
                avail_t = torch.as_tensor(mask).view(1, -1)
                with torch.no_grad():
                    logp = masked_log_softmax(policy({"board": board, "stats": stats}), avail_t)
                if mode == "sample":
                    m_id = int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())
                else:
                    m_id = int(torch.argmax(logp[0]).item())
                cls = int(macro[m_id])
                p_l3 = float(logp[0].exp().gather(
                    0, torch.as_tensor([i for i, c in enumerate(macro)
                                        if int(c) in L3_CLASSES])).sum()) if has_l3 else 0.0
                op, _snap = step_decision(state, int(player), cls, av=av, macro=macro)
                ops = [] if op is None else [op]
                recs.append({"round": int(state.round_index), "coins": int(coins),
                             "n_l1": int(n1), "n_l2": int(n2), "n_l3": int(n3),
                             "cls": int(cls), "has_l2": bool(has_l2), "has_l3": bool(has_l3),
                             "n_avail": int(len(av_cls)), "p_l3_avail": p_l3})
            else:
                ops = list(rv4.choose_operations(state, int(player)))
            state.apply_operation_list(int(player), ops)
        if not state.terminal:
            state.advance_round()
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    return {"seed": int(seed), "ppo_seat": int(ppo_seat), "hp": hp,
            "hp_ppo": hp[int(ppo_seat)], "hp_rv4": hp[1 - int(ppo_seat)],
            "winner": (None if state.winner is None else int(state.winner)),
            "terminal": bool(state.terminal), "rounds": int(state.round_index),
            "decisions": len(recs), "wall_s": time.perf_counter() - t0,
            "engine": engine_tag(state), "recs": recs}


def summarize(games: list[dict[str, Any]], *, l3_cost: int = 200,
              l2_cost: int = 60) -> dict[str, Any]:
    """把逐决策记录汇总成任务书要的 1–5。"""
    recs = [r for g in games for r in g["recs"]]
    n = max(len(recs), 1)

    def pct(k: int, d: int) -> float:
        return 100.0 * k / max(int(d), 1)

    cls_hist: dict[int, int] = {}
    for r in recs:
        cls_hist[int(r["cls"])] = cls_hist.get(int(r["cls"]), 0) + 1
    up_a = [r for r in recs if int(r["cls"]) in L2_CLASSES or int(r["cls"]) in L3_CLASSES]
    l2_sel = [r for r in recs if int(r["cls"]) in L2_CLASSES]
    l3_sel = [r for r in recs if int(r["cls"]) in L3_CLASSES]
    av2 = [r for r in recs if r["has_l2"]]
    av3 = [r for r in recs if r["has_l3"]]
    # 3 级**不合法**的原因分解（以"有 2 级塔"的决策为分母）
    with_l2t = [r for r in recs if int(r["n_l2"]) > 0]
    no_l2t = [r for r in recs if int(r["n_l2"]) == 0]
    l2t_not_av3 = [r for r in with_l2t if not r["has_l3"]]
    l2t_not_av3_poor = [r for r in l2t_not_av3 if int(r["coins"]) < int(l3_cost)]
    l2t_not_av3_rich = [r for r in l2t_not_av3 if int(r["coins"]) >= int(l3_cost)]
    l2t_av3 = [r for r in with_l2t if r["has_l3"]]
    # 已有 3 级塔的决策（= 真的升上去过）
    got_l3 = [r for r in recs if int(r["n_l3"]) > 0]
    n_l2_dist: dict[str, int] = {"0": 0, "1": 0, "2": 0, "3+": 0}
    for r in recs:
        k = int(r["n_l2"])
        n_l2_dist["3+" if k >= 3 else str(k)] += 1
    n_l3_dist: dict[str, int] = {"0": 0, "1": 0, "2": 0, "3+": 0}
    for r in recs:
        k = int(r["n_l3"])
        n_l3_dist["3+" if k >= 3 else str(k)] += 1
    # "离 200 还差多少"（在有 2 级塔的决策上）
    gap = [max(int(l3_cost) - int(r["coins"]), 0) for r in with_l2t]
    return {
        "games": len(games), "decisions": len(recs),
        "engine": sorted({g["engine"] for g in games}),
        "hp_ppo_mean": float(np.mean([g["hp_ppo"] for g in games])),
        "hp_rv4_mean": float(np.mean([g["hp_rv4"] for g in games])),
        "winrate": float(np.mean([1.0 if (g["winner"] == g["ppo_seat"]) else 0.0
                                  for g in games])),
        "rounds_mean": float(np.mean([g["rounds"] for g in games])),
        "wall_s": float(sum(g["wall_s"] for g in games)),
        # ① 可用性
        "avail_l2_pct": pct(len(av2), n), "avail_l3_pct": pct(len(av3), n),
        "n_avail_mean": float(np.mean([r["n_avail"] for r in recs])),
        # ② 场上 2 级塔
        "has_l2_tower_pct": pct(len(with_l2t), n),
        "has_l3_tower_pct": pct(len(got_l3), n),
        "n_l2_dist": n_l2_dist, "n_l3_dist": n_l3_dist,
        "n_l2_mean": float(np.mean([r["n_l2"] for r in recs])),
        # ③ 条件选择率
        "upgrade_pct": pct(len(up_a), n), "upgrade_l2_pct": pct(len(l2_sel), n),
        "upgrade_l3_pct": pct(len(l3_sel), n),
        "p_l2_given_avail": pct(len(l2_sel), len(av2)),
        "p_l3_given_avail": pct(len(l3_sel), len(av3)),
        "p_upgrade_given_l2tower": pct(len([r for r in with_l2t
                                            if int(r["cls"]) in L2_CLASSES
                                            or int(r["cls"]) in L3_CLASSES]), len(with_l2t)),
        # ④ 3 级不合法的原因
        "l2tower_decisions": len(with_l2t),
        "l2tower_poor_pct": pct(len(l2t_not_av3_poor), len(l2t_not_av3)),
        "l2tower_other_pct": pct(len(l2t_not_av3_rich), len(l2t_not_av3)),
        "no_l2tower_pct": pct(len(no_l2t), n),
        "avail_l3_given_l2tower_pct": pct(len(l2t_av3), len(with_l2t)),
        # ⑤ 金币
        "coins_at_l3_avail": _quantiles([int(r["coins"]) for r in av3]),
        "coins_at_l2_avail": _quantiles([int(r["coins"]) for r in av2]),
        "coins_at_l2tower": _quantiles([int(r["coins"]) for r in with_l2t]),
        "coins_all": _quantiles([int(r["coins"]) for r in recs]),
        "coins_ge200_pct_all": pct(sum(1 for r in recs if int(r["coins"]) >= 200), n),
        "coins_ge275_pct_all": pct(sum(1 for r in recs if int(r["coins"]) >= 275), n),
        "coins_by_round": {f"{lo}-{hi}": _quantiles([int(r["coins"]) for r in recs
                                                     if lo <= int(r["round"]) < hi])
                           for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 10 ** 9))},
        # "2 级升级的价格（60） vs 当时金币"：在**有 BASIC 塔**的决策上
        "coins_at_l1tower": _quantiles([int(r["coins"]) for r in recs if int(r["n_l1"]) > 0]),
        "coins_ge_l2cost_pct_at_l1tower": pct(
            sum(1 for r in recs if int(r["n_l1"]) > 0 and int(r["coins"]) >= int(l2_cost)),
            sum(1 for r in recs if int(r["n_l1"]) > 0)),
        "gap_to_l3_cost_at_l2tower": _quantiles(gap),
        "coins_ge_l3cost_pct_at_l2tower": pct(sum(1 for r in with_l2t
                                                 if int(r["coins"]) >= int(l3_cost)),
                                             len(with_l2t)),
        # 附：搜索侧的口径（模型自己在 3 级合法时的概率质量）
        "p_l3_avail_mass_mean": float(np.mean([r["p_l3_avail"] for r in av3])) if av3 else 0.0,
        "cls_hist": {str(k): int(v) for k, v in sorted(cls_hist.items())},
        "costs": {"l2": int(l2_cost), "l3": int(l3_cost)},
    }


def main(argv: Sequence[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                                 # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="M16 3 级升级 gap 探针（只读）")
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "training_history" / "ppo_v3_m7_long2"
                                          / "iter0200.pt"))
    ap.add_argument("--games", type=int, default=8, help="seed 数（每 seed 两个座位 ⇒ 2×games 局）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--policy-mode", default="sample", choices=("sample", "argmax"))
    ap.add_argument("--pos-source", default="catalog", choices=("catalog", "s1hp"))
    ap.add_argument("--json", default="")
    ap.add_argument("--l3-cost", type=int, default=200)
    ap.add_argument("--ban-classes", default="",
                    help="**M17**：透传给 AZAI_PPO_V3_BAN_CLASSES（度量禁掉某类之后的可用集）")
    ap.add_argument("--l2-cost", type=int, default=60)
    args = ap.parse_args(argv)

    import os

    os.environ[POS_SOURCE_ENV] = str(args.pos_source)
    if str(args.ban_classes).strip():
        from my_ai.az_intent.ppo_v3_pos import BAN_ENV

        os.environ[BAN_ENV] = str(args.ban_classes).strip()
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    policy, meta = load_ckpt(args.ckpt, device="cpu")
    policy.eval()
    macro = tuple(policy.macro_classes)
    feat = default_feat()
    print(f"[m16] ckpt={args.ckpt}（arch={meta.get('arch')}、head_mlp={meta.get('head_mlp')}、"
          f"critic={meta.get('critic')}、γ={meta.get('gamma')}）；M={len(macro)}；"
          f"POS_SOURCE={args.pos_source}；mode={args.policy_mode}", flush=True)

    games: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i in range(int(args.games)):
        seed = int(args.seed0) + i
        for seat in (0, 1):
            g = play_one(policy, feat, macro, seed=seed, ppo_seat=seat,
                         max_rounds=int(args.max_rounds), mode=str(args.policy_mode),
                         l3_cost=int(args.l3_cost))
            print(f"[m16] game {len(games) + 1}/{2 * int(args.games)}: seed={seed} seat={seat} "
                  f"hp {g['hp']} winner={g['winner']} rounds={g['rounds']} "
                  f"dec={g['decisions']} {g['wall_s']:.1f}s；局部：升级(2级)="
                  f"{sum(1 for r in g['recs'] if int(r['cls']) in L2_CLASSES)} "
                  f"升级(3级)={sum(1 for r in g['recs'] if int(r['cls']) in L3_CLASSES)} "
                  f"有2级塔的决策={sum(1 for r in g['recs'] if int(r['n_l2']) > 0)} "
                  f"3级合法={sum(1 for r in g['recs'] if r['has_l3'])}", flush=True)
            games.append(g)

    res = summarize(games, l3_cost=int(args.l3_cost), l2_cost=int(args.l2_cost))
    res["ckpt"] = str(args.ckpt)
    res["checkpoint_meta"] = {k: meta.get(k) for k in ("arch", "head_mlp", "critic", "gamma",
                                                       "board_dtype", "iter")}
    res["pos_source"] = str(args.pos_source)
    res["policy_mode"] = str(args.policy_mode)
    res["wall_total_s"] = time.perf_counter() - t0

    print("\n[m16] ===== 汇总（PPO 侧逐决策） =====")
    keys = ["games", "decisions", "rounds_mean", "winrate", "hp_ppo_mean", "hp_rv4_mean",
            "avail_l2_pct", "avail_l3_pct", "has_l2_tower_pct", "has_l3_tower_pct",
            "n_l2_mean", "upgrade_pct", "upgrade_l2_pct", "upgrade_l3_pct",
            "p_l2_given_avail", "p_l3_given_avail", "p_upgrade_given_l2tower",
            "l2tower_decisions", "avail_l3_given_l2tower_pct", "l2tower_poor_pct",
            "l2tower_other_pct", "no_l2tower_pct", "coins_ge_l3cost_pct_at_l2tower",
            "p_l3_avail_mass_mean", "wall_total_s"]
    for k in keys:
        print(f"[m16]   {k:32s} {res[k]}")
    print(f"[m16]   n_l2_dist {res['n_l2_dist']}；n_l3_dist {res['n_l3_dist']}")
    print(f"[m16]   coins@l3_avail {res['coins_at_l3_avail']}")
    print(f"[m16]   coins@l2tower {res['coins_at_l2tower']}")
    print(f"[m16]   gap_to_200@l2tower {res['gap_to_l3_cost_at_l2tower']}")
    print(f"[m16]   cls_hist {res['cls_hist']}")
    print(f"[m16]   coins_all {res['coins_all']}；coins@l2_avail {res['coins_at_l2_avail']}")
    print(f"[m16]   coins@l1tower {res['coins_at_l1tower']}（≥60 的占比 "
          f"{res['coins_ge_l2cost_pct_at_l1tower']:.1f}%）")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[m16] → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
