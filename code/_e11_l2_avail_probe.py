"""**A1 的第一级判据探针**：用同一个 ckpt、同一份代码，量「**L2 到底可不可做**」。

为什么需要它：`n_avail(L2)` 只有 A1（`--goal-bias-p>0`）才落 `goal_bias_classes.csv`；
λ=0 的对照臂（E8b）**没有**这份表 ⇒ 想给判据①一个**基线的分母**，只能在**同一份代码、同一批局**上
把两个 ckpt 各探一次。探针里 `logit_bonus=None`（干净部署口径）或 = A1 的逐局表（干预口径）。

产物（stdout，建议 `tee` 到 `training_history/_e11_l2_probe.log`）：
  · 逐类 `n_avail / n_chosen / 采纳%`（**L2 十一类单列**）
  · `upg_trans_hist` 的 TowerType 对（含 `0:2`=QUICK / `0:3`=MORTAR / `2:23`=QUICK→SNIPER）
  · `coins_p50/p90`、建/拆/闪 每局次数、终局 HP 差
  · 若 collect 已记 `tower_life_*`（塔存活回合）就一起报

用法：
  # 基线：E8b（λ=0）的 iter0040
  python code/_e11_l2_avail_probe.py --ckpt training_history/ppo_v3_e8b_scratch_control/iter0040.pt \
      --games 8 --seed 900000 --out-json training_history/_e11_probe_e8b.json
  # A1 臂部署口径（无偏置）
  python code/_e11_l2_avail_probe.py --ckpt training_history/ppo_v3_e11_goal_bias_p50/iter0040.pt \
      --games 8 --seed 900000 --out-json training_history/_e11_probe_e11.json
  # A1 干预口径（8 局全给目标 8 = SNIPER，只给 seat 0）
  python code/_e11_l2_avail_probe.py --ckpt .../iter0040.pt --goal-cls 8 --seat 0 --p 1.0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

L1 = (1, 5, 9)
L2 = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--seed", type=int, default=900_000)
    ap.add_argument("--max-rounds", type=int, default=0, help="0 = 用 collect 的默认值")
    ap.add_argument("--goal-cls", type=int, default=-1,
                    help="-1 = **不加任何偏置**（干净部署口径）；否则给该目标类加 A1 的 η·v/‖v‖")
    ap.add_argument("--pool", default="", help="（不用；只保留给 --goal-cls 的兼容）")
    ap.add_argument("--table", default="code/test_match/goal_bias_table_a1.json")
    ap.add_argument("--seat", type=int, default=0, choices=(-1, 0, 1))
    ap.add_argument("--p", type=float, default=1.0, help="--goal-cls 时的覆盖率（默认 1.0 = 每局都设）")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                                 # noqa: BLE001
        pass

    from my_ai.az_intent import ppo_v3_collect as C
    from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT
    from my_ai.az_intent.ppo_v3_train import (
        GoalBiasController, load_ckpt, load_goal_bias_table)

    pol, meta = load_ckpt(args.ckpt, device=str(args.device), head_mlp=64, critic="vsep")
    dev = torch.device(str(args.device))
    pol.to(dev)
    pol.device = dev
    pol.eval()
    macro = list(pol.macro_classes)
    print(f"[probe] ckpt={args.ckpt}（iter={meta.get('iter')}）games={args.games} "
          f"seed0={args.seed} goal_cls={args.goal_cls}")

    lb = None
    ctrl = None
    if int(args.goal_cls) >= 0:
        table = load_goal_bias_table(args.table, n_macro=len(macro))
        ctrl = GoalBiasController(len(macro), p=float(args.p), pool=[int(args.goal_cls)],
                                  table=table, macro=macro, seed=int(args.seed),
                                  seat=int(args.seat))
        lb, pick, _p_eff = ctrl.draw(0, 1, list(range(int(args.games))))
        e = ctrl.entries[int(args.goal_cls)]
        vec = np.asarray(ctrl.bias[e["slot"]], dtype=np.float64)
        print(f"[probe] 干预：目标 {args.goal_cls}:{e['name']} η={e['eta']:g} ‖v‖={e['norm']:.4f} "
              f"seat={args.seat} ⇒ 加到 logits 上："
              + " ".join(f"{c}:{CLASS_SHORT[c]}={vec[macro.index(c)]:+.3f}"
                         for c in (0, 1, 5, 8, 9, 16, 17, 23) if c in macro))
        print(f"[probe] 逐局目标={pick}")
    else:
        print("[probe] **无偏置**（logit_bonus=None；= 部署口径）")

    n_av = np.zeros(len(macro), dtype=np.int64)
    n_ch = np.zeros(len(macro), dtype=np.int64)
    hist_tot: dict[str, int] = {}
    hp_diffs: list[int] = []
    coins = {"p10": [], "p50": [], "p90": []}
    per_game: list[dict[str, Any]] = []
    life: list[float] = []
    mr = int(args.max_rounds) if int(args.max_rounds) > 0 else C.DEFAULT_MAX_ROUNDS
    for g in range(int(args.games)):
        st: dict[str, Any] = {}
        rows = C.collect_game_policy(pol, int(args.seed) + g, max_rounds=mr, game_id=g,
                                     stats_out=st, logit_bonus=lb)
        av = np.stack([np.asarray(r["avail_mask"], dtype=bool) for r in rows])
        n_av += av.sum(axis=0).astype(np.int64)
        n_ch += np.bincount(np.asarray([int(r["macro_id"]) for r in rows], dtype=np.int64),
                            minlength=len(macro)).astype(np.int64)
        for k, v in (st.get("upg_trans_hist") or {}).items():
            hist_tot[str(k)] = hist_tot.get(str(k), 0) + int(v)
        hp = st.get("hp_final") or [0, 0]
        hp_diffs.append(int(hp[0]) - int(hp[1]))
        for k in ("p10", "p50", "p90"):
            coins[k].append(float(st.get(f"coins_{k}", float("nan"))))
        if "tower_life_mean" in st:
            life.append(float(st["tower_life_mean"]))
        ch = np.asarray(st.get("class_hist") or np.zeros(len(macro)), dtype=np.int64)
        per_game.append({"game_id": g, "decisions": len(rows), "hp": [int(hp[0]), int(hp[1])],
                         "rounds": int(st.get("rounds", 0)),
                         "n_build": int(ch[0]) if 0 in macro else 0,
                         "n_down": int(ch[macro.index(16)]) if 16 in macro else 0,
                         "n_light": int(ch[macro.index(17)]) if 17 in macro else 0,
                         "upg_trans_hist": dict(st.get("upg_trans_hist") or {})})
        print(f"[probe]   game {g}: {len(rows)} 决策 / {pformat_hp(hp)} / 升级 "
              + " ".join(f"{k}:{v}" for k, v in sorted((st.get('upg_trans_hist') or {}).items())))

    games = max(int(args.games), 1)
    print("\n### 逐类可用/被选（%d 局合并；分母 = 该类在这些决策点上可用）" % games)
    print("| cls | 名称 | 层 | n_avail | n_chosen | 采纳% | n_avail/局 |")
    print("|---|---|---|---|---|---|---|")
    for c in list(L1) + list(L2) + [0, 13, 16, 17, 18, 19, 20, 21, 22, 23]:
        if c not in macro:
            continue
        s = macro.index(c)
        pct = (100.0 * n_ch[s] / n_av[s]) if n_av[s] else float("nan")
        layer = "L1" if c in L1 else ("L2" if c in L2 else "")
        print(f"| {c} | {CLASS_SHORT[c]} | {layer} | {n_av[s]} | {n_ch[s]} | {pct:.4f} | "
              f"{n_av[s] / games:.2f} |")
    l2_av = int(sum(int(n_av[macro.index(c)]) for c in L2 if c in macro))
    l2_ch = int(sum(int(n_ch[macro.index(c)]) for c in L2 if c in macro))
    l1_av = int(sum(int(n_av[macro.index(c)]) for c in L1 if c in macro))
    l1_ch = int(sum(int(n_ch[macro.index(c)]) for c in L1 if c in macro))
    print(f"- **L2 合计：n_avail={l2_av}（{l2_av / games:.2f}/局）、n_chosen={l2_ch}**")
    print(f"- L1 合计：n_avail={l1_av}（{l1_av / games:.2f}/局）、n_chosen={l1_ch}")

    print("\n### upg_trans_hist（TowerType 对；`0:2`=BASIC→QUICK、`0:3`=BASIC→MORTAR、"
          "`2:23`=QUICK→SNIPER）")
    print("- 合计：" + ("、".join(f"`{k}`={v}" for k, v in sorted(hist_tot.items())) or "（无）"))
    print("- 每局：" + ("、".join(f"`{k}`={v / games:.3f}" for k, v in sorted(hist_tot.items()))
                       or "（无）"))
    print("\n### 行为/金币（每局均值）")
    print(f"- coins_p10/p50/p90 = {np.nanmean(coins['p10']):.1f} / "
          f"{np.nanmean(coins['p50']):.1f} / {np.nanmean(coins['p90']):.1f}")
    nb = sum(p["n_build"] for p in per_game) / games
    nd = sum(p["n_down"] for p in per_game) / games
    nl = sum(p["n_light"] for p in per_game) / games
    print(f"- 建 {nb:.2f}/局、拆 {nd:.2f}/局（churn {nb + nd:.2f}）、闪 {nl:.2f}/局")
    print(f"- 终局 HP 差（hp0−hp1）均值 = {np.mean(hp_diffs):+.3f}（{len(hp_diffs)} 局）")
    if life:
        print(f"- 塔存活时间（`tower_life_mean`，回合）= {np.mean(life):.3f}"
              f"（n={len(life)} 局）")
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "ckpt": args.ckpt, "iter": meta.get("iter"), "games": games, "seed0": args.seed,
            "goal_cls": int(args.goal_cls), "seat": int(args.seat),
            "n_avail": {CLASS_SHORT[c]: int(n_av[macro.index(c)]) for c in macro},
            "n_chosen": {CLASS_SHORT[c]: int(n_ch[macro.index(c)]) for c in macro},
            "l2_n_avail": l2_av, "l2_n_chosen": l2_ch,
            "l1_n_avail": l1_av, "l1_n_chosen": l1_ch,
            "upg_trans_hist": hist_tot,
            "coins": {k: float(np.nanmean(v)) for k, v in coins.items()},
            "per_game_mean": {"build": nb, "down": nd, "light": nl},
            "hp_diff_mean": float(np.mean(hp_diffs)),
            "tower_life_mean": (float(np.mean(life)) if life else None),
            "per_game": per_game}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[probe] → {out}")
    return 0


def pformat_hp(hp) -> str:
    return f"hp {int(hp[0])}-{int(hp[1])}"


if __name__ == "__main__":
    raise SystemExit(main())
