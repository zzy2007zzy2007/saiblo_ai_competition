"""M39 离线量化：**"升不起"到底占多少** —— P(coins≥60 且 有己方塔)。

背景（今晚）：亚军升级 2.79/100 决策、首次升级第 32 回合；我们 0.83/100、首次第 362 回合。
因果链假说：**churn ⇒ 钱被烧 ⇒ 常年 0-40 ⇒ 达不到 60 门槛 ⇒ 升不起 ⇒ 塔永远 BASIC ⇒ 更难赢**。

⚠️ 本脚本用**自对弈**（E3 策略 vs E3 策略）采样决策点，因为 M38 的 dec 日志**没有 coins/towers 字段**
   （只有 `tag/dec/round/seat/cls/navail/ms/op/engine`）⇒ 真实对局的这个数要等**下一批带 `coins=` 的日志**。
   自对弈是**上界友好**的口径（对手不是亚军，压制更小 ⇒ 钱可能更宽裕）。

用法： python _tmp_upgrade_afford.py [n_games]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
for p in (REPO, REPO / "code", REPO / "Ant-Game"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CK = "training_history/ppo_v3_e3_long/iter0150.pt"
COST_HEAVY = 60


def main(argv: list[str]) -> int:
    n_games = int(argv[1]) if len(argv) > 1 else 2
    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade, policy_spec
    from my_ai.az_intent.ppo_v3_pos import (TUPGRADE_CLASSES, available_classes,
                                            decode_action)
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    pol, _ = load_ckpt(CK, device="cpu")
    pol.eval()
    feat = default_feat()
    macro = tuple(int(c) for c in policy_spec(pol, ckpt_path=None)["macro"])

    n_dec = afford = with_tower = upg_in_av = 0
    coins_hist = []
    first_upg_round = None
    upg_ops = 0
    for gi in range(n_games):
        st = make_facade(7000000 + gi, what="afford")
        gen = torch.Generator().manual_seed(7000000 + gi)
        for _r in range(512):
            if st.terminal:
                break
            for pl in (0, 1):
                av = available_classes(st, int(pl), macro=macro)
                if not av:
                    continue
                n_dec += 1
                n_tw = len(list(st.towers_of(int(pl))))
                coins = int(st.coins[int(pl)])
                if n_tw > 0:
                    with_tower += 1
                    coins_hist.append(coins)
                    if coins >= COST_HEAVY:
                        afford += 1
                has_upg = any(int(c) in TUPGRADE_CLASSES for _m, c in av)
                if has_upg:
                    upg_in_av += 1
                    if first_upg_round is None:
                        first_upg_round = int(getattr(st, "round_index", 0))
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
                op = decode_action(st, int(pl), cls)
                if op is not None and st.can_apply_operation(int(pl), op):
                    if int(getattr(op, "op_type", -1)) == 12:
                        upg_ops += 1
                    st.apply_operation_list(int(pl), [op])
            if st.terminal:
                break
            st.advance_round()

    ch = np.asarray(coins_hist, dtype=float) if coins_hist else np.zeros(1)
    print(f"\n决策点 {n_dec}（{n_games} 局自对弈，E3/iter0150）")
    print(f"  有己方塔的决策 = {with_tower}（{100.0*with_tower/max(n_dec,1):.1f}%）")
    print(f"  **P(coins≥{COST_HEAVY} 且 有塔) = {afford}/{n_dec} = "
          f"{100.0*afford/max(n_dec,1):.1f}%**"
          f"（占'有塔'的 {100.0*afford/max(with_tower,1):.1f}%）")
    print(f"  有塔决策点的金币：p10={np.percentile(ch,10):.0f} p50={np.percentile(ch,50):.0f} "
          f"p90={np.percentile(ch,90):.0f}")
    print(f"  升级类**出现在可用集**的决策 = {upg_in_av}（{100.0*upg_in_av/max(n_dec,1):.1f}%）；"
          f"首次 = 第 {first_upg_round} 回合")
    print(f"  实际发出的升级 op = {upg_ops}（{100.0*upg_ops/max(n_dec,1):.2f} / 100 决策）")
    print("\n判据：若 P(coins≥60 且 有塔) 只有 5-15% ⇒ **'升不起'完整解释 0.83 vs 2.79**，"
          "\n      那杠杆是'停止烧钱'而不是'强制升级'。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
