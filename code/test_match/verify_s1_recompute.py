# -*- coding: utf-8 -*-
"""§1 复核：把 `cand.jsonl` 里记录的 `s1` 用**重放 + idle rollout** 逐位复算。

`s1` = 阶段 1（bandit 生成候选时）的**确定性 idle rollout 分**：
`clone → apply(bundle) → (P1 才 advance_round) → horizon(=16) 次 advance_round → 叶值网 tanh`
（`flat_rollout_greedy.py:555-587` 的 `idle_rollout_values`，被 `unified_cand.py:850` 当
阶段 1 的 `rollout_fn` 注入）。确定性 ⇒ 复算应当**逐位一致**（只受 CPU/GPU 前向差影响）。

用法：
    python -u code/test_match/verify_s1_recompute.py --seed 9000000 --round 128 --player 0 --top 6
    python -u code/test_match/verify_s1_recompute.py --seed 9000000 --round 128 --player 0 --all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in [ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    sys.path.insert(0, str(p))

sys.path.insert(0, str(ROOT / "code" / "test_match"))
from dump_rollout_tree import CFG, DATA, cat, has_op, replay_state  # noqa: E402

CKPT = str(ROOT / "checkpoints" / "posnet_A_k5_m32.pt")
LIGHT = 21


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--player", type=int, required=True)
    ap.add_argument("--all", action="store_true", help="复算全部候选（默认只复算前 N + 闪电）")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args()
    seed, rnd, player = args.seed, args.round, args.player

    cand_lines = (DATA / f"az_selfplay_seed{seed}.cand.jsonl").read_text(
        encoding="utf-8").splitlines()
    ent_lines = (DATA / f"az_selfplay_seed{seed}.ents.jsonl").read_text(
        encoding="utf-8").splitlines()
    rec = ent = None
    for cl, el in zip(cand_lines, ent_lines):
        c = json.loads(cl)
        if int(c["round"]) == rnd and int(c["player"]) == player:
            rec, ent = c, json.loads(el)
            break
    if rec is None:
        raise SystemExit(f"找不到决策 (round={rnd}, player={player}) in seed={seed}")

    cand, s1, s2 = rec["cand"], rec["s1"], rec["s2"]
    n_cand = len(cand)
    coins = int(ent["coins"][player])
    cd = int(ent["weapon_cd"][player][1])
    print(f"=== seed={seed} round={rnd} player={player}: n_cand={n_cand} coins={coins} "
          f"闪电cd={cd} chosen={cat(rec['chosen'])} ===")

    # ── 重放 + 校验 ──
    st = replay_state(seed, rnd, player)
    print(f"[重放校验] coins={int(st.coins[player])}(期望{coins}) "
          f"cd={int(st.weapon_cooldowns[player, 1])}(期望{cd})")

    import torch
    from my_ai.fireable_features import FeatureExtractor
    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy

    _, _, value_model = load_three_models(CKPT)
    value_model.eval()                       # 采集时值网在 CPU 上跑（见 dump_rollout_tree.py 注释）
    feat = FeatureExtractor(max_actions=96)
    searcher = FlatRolloutGreedy(lambda s, p: None, **CFG, value_model=value_model,
                                 feature_extractor=feat)

    idxs = list(range(n_cand)) if args.all else sorted(
        set(list(range(min(args.top, n_cand))) +
            [i for i in range(n_cand) if has_op(cand[i], LIGHT)]))
    print(f"复算 {len(idxs)}/{n_cand} 个候选（idle_rollout_values, horizon={CFG['horizon']}, CPU）\n")
    print(f"{'idx':>4} {'类别':<16} {'s1 记录':>10} {'s1 复算':>10} {'Δ':>10} {'s2 记录':>10}")
    deltas = []
    for i in idxs:
        bundle = cand[i]
        # idle_rollout_values 内部自己做 clone→apply→(P1 advance)→horizon 次 advance→叶值网
        got = float(searcher.idle_rollout_values(st, player, [bundle])[0])
        deltas.append(got - float(s1[i]))
        print(f"{i:>4} {cat(bundle):<16} {float(s1[i]):>+10.6f} {got:>+10.6f} "
              f"{got - float(s1[i]):>+10.2e} {float(s2[i]):>+10.6f}")
    d = np.asarray(deltas)
    print(f"\n|Δ| max={np.max(np.abs(d)):.3e}  mean={d.mean():+.3e}  "
          f"n={d.size} ⇒ {'逐位一致 ✓' if np.max(np.abs(d)) < 1e-5 else '✗ 不一致'}")
    print("注：idle 是确定性的 ⇒ 残差只可能来自值网 CPU/GPU 数值差（本脚本强制 CPU，与采集一致）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
