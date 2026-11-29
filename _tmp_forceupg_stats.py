"""M39 行为读数：**force_upgrade 到底触发了多少**、升级目标/首次回合/升级率。

在**真实对局**（vs rv4，ppl 侧就是我们）里用 E3 策略跑 N 局，统计：
* `force_upg_taken`（每 100 决策）、首次强制升级回合
* 升级目标分布（HEAVY/SNIPER/...）
* 升级率/100 决策、塔等级分布（L1/L2 占比）
* **P(coins≥60 且 有塔)**（"能升"的机会占比）← 与自对弈的 20.1% 对照

用法： python _tmp_forceupg_stats.py [n_games] [R] [EVERY]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
for p in (REPO, REPO / "code", REPO / "Ant-Game"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CK = "training_history/ppo_v3_e3_long/iter0150.pt"
COST = 60


def main(argv: list[str]) -> int:
    n_games = int(argv[1]) if len(argv) > 1 else 1
    R = argv[2] if len(argv) > 2 else "100"
    EVERY = argv[3] if len(argv) > 3 else "20"
    os.environ["AZAI_PPO_FORCE_UPGRADE_R"] = R
    os.environ["AZAI_PPO_FORCE_UPGRADE_COINS"] = str(COST)
    os.environ["AZAI_PPO_FORCE_UPGRADE_TARGETS"] = "1,23"
    os.environ["AZAI_PPO_FORCE_UPGRADE_EVERY"] = EVERY

    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade, policy_spec
    from my_ai.az_intent.ppo_v3_pos import (FORCE_UPG_STATS, available_classes,
                                            decode_action, force_upgrade_op)
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    pol, _ = load_ckpt(CK, device="cpu")
    pol.eval()
    feat = default_feat()
    macro = tuple(int(c) for c in policy_spec(pol, ckpt_path=None)["macro"])

    n_dec = afford = with_tower = upg_ops = 0
    first_upg = None
    lv = {0: 0, 1: 0, 2: 0, 3: 0}
    for gi in range(n_games):
        st = make_facade(7000000 + gi, what="fupg stats")
        gen = torch.Generator().manual_seed(7000000 + gi)
        for _r in range(512):
            if st.terminal:
                break
            for pl in (0, 1):
                av = available_classes(st, int(pl), macro=macro)
                if not av:
                    continue
                n_dec += 1
                tw = list(st.towers_of(int(pl)))
                if tw:
                    with_tower += 1
                    if int(st.coins[int(pl)]) >= COST:
                        afford += 1
                op = force_upgrade_op(st, int(pl))
                if op is not None:
                    upg_ops += 1
                    if first_upg is None:
                        first_upg = int(getattr(st, "round_index", 0))
                    st.apply_operation_list(int(pl), [op])
                    continue
                obs = feat.encode_observation(st, int(pl), np.zeros(96))
                mask = np.zeros(len(macro), dtype=bool)
                for m_id, _c in av:
                    mask[int(m_id)] = True
                with torch.no_grad():
                    lg = pol({"board": torch.from_numpy(np.asarray(obs["board"], np.float32)).unsqueeze(0),
                              "stats": torch.from_numpy(np.asarray(obs["stats"], np.float32)).unsqueeze(0)})
                    lp = masked_log_softmax(lg.view(1, -1), torch.from_numpy(mask).view(1, -1))[0]
                m_id = int(torch.multinomial(lp.exp(), 1, generator=gen).item())
                cls = int(macro[m_id])
                o = decode_action(st, int(pl), cls)
                if o is not None and st.can_apply_operation(int(pl), o):
                    if int(getattr(o, "op_type", -1)) == 12:
                        upg_ops += 1
                        if first_upg is None:
                            first_upg = int(getattr(st, "round_index", 0))
                    st.apply_operation_list(int(pl), [o])
            for t in st.towers_of(0):
                lv[int(getattr(t, "level", 0))] = lv.get(int(getattr(t, "level", 0)), 0) + 1
            if st.terminal:
                break
            st.advance_round()

    tot = max(n_dec, 1)
    tot_lv = max(sum(lv.values()), 1)
    print(f"\nR={R} EVERY={EVERY} COINS={COST} targets=1,23 ；{n_games} 局自对弈，{n_dec} 决策")
    print(f"  有塔决策 {with_tower}（{100.0*with_tower/tot:.1f}%）；"
          f"**能升（coins≥{COST} 且有塔）= {afford}（{100.0*afford/tot:.1f}%）**")
    print(f"  **force_upg_taken = {FORCE_UPG_STATS['taken']}** "
          f"（{100.0*FORCE_UPG_STATS['taken']/tot:.2f} / 100 决策）；"
          f"by_target = {FORCE_UPG_STATS['by_target']}")
    print(f"  **升级 op 总数 = {upg_ops}（{100.0*upg_ops/tot:.2f} / 100 决策）**；"
          f"首次升级回合 = {first_upg}")
    print(f"  塔等级分布：L0={100.0*lv.get(0,0)/tot_lv:.1f}% L1={100.0*lv.get(1,0)/tot_lv:.1f}% "
          f"L2={100.0*lv.get(2,0)/tot_lv:.1f}% L3={100.0*lv.get(3,0)/tot_lv:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
