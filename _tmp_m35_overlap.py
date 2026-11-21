"""M35 诊断（跑 P3 之前，~10 min）：**PPO top-3 vs `_econ_rank` top-3 的重合率**。

为什么（父任务 2026-11-21）：K2（`_econ_rank` 放宽到 3 个类）9/16 时 1/11 = 9.1%、Δhp −11.27
⇒ 系统性偏差，像"第 2/3 名本身就比第 1 名差"。若 PPO 的 top-3 与 `_econ_rank` 的 top-3
**重合率 >80%**，那 P3 ≈ K2（结果会差且没信息量）⇒ **先知道这个能省 2 小时对局**。

口径（与 `bundle_mcts.py:801-807` **逐字相同**）：
```
_AM = net_out["action_map"];  base_cls_mask / base_pos_mask = intent_decoding=True 的 mask
_econ_rank = [ (_AM[c][pos_mask[c]].max(), c) for c in 0..16 if cls_mask[c] and pos_mask[c].any() ]
             按分数降序
```
PPO 侧：`ppo_cls_prior.topk_classes(state, player, 3)`（masked softmax 的概率 top-3）。
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
for p in (REPO, REPO / "code", REPO / "Ant-Game"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CK = "checkpoints/posnet_A_k5_m32.pt"
N_POINTS = 60


def main() -> int:
    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.decoder import make_class_mask, make_position_masks
    from my_ai.az_intent.game_state_facade import GameStateFacade
    from my_ai.az_intent.ppo_v3_collect import make_facade
    from my_ai.az_intent.ppo_cls_prior import topk_classes

    _cls, _vm, pos = load_three_models(CK)
    pos.eval()
    import torch

    top1_hit = top3_jac = 0
    n = 0
    econ_top1 = Counter()
    ppo_top1 = Counter()
    for seed in (7000000, 7000001):
        st = make_facade(seed, what="m35 overlap")
        for _r in range(420):
            if st.terminal or n >= N_POINTS:
                break
            for pl in (0, 1):
                pos_mask = make_position_masks(st, pl, intent_decoding=True)
                cls_mask = make_class_mask(st, pl, position_mask=pos_mask, intent_decoding=True)
                from my_ai.az_intent.ppo_v3_collect import default_feat
                feat = default_feat()
                obs = feat.encode_observation(st, pl, np.zeros(96))
                with torch.no_grad():
                    out = pos(torch.from_numpy(np.asarray(obs["board"], np.float32)).unsqueeze(0),
                              torch.from_numpy(np.asarray(obs["stats"], np.float32)).unsqueeze(0))
                AM = np.asarray(out["action_map"][0].cpu() if hasattr(out["action_map"], "cpu")
                                else out["action_map"], dtype=np.float32)
                rank = []
                for c in range(0, 17):
                    if cls_mask[c] and pos_mask[c].any():
                        v = float(np.where(pos_mask[c], AM[c], -np.inf).max())
                        if np.isfinite(v):
                            rank.append((v, int(c)))
                rank.sort(key=lambda x: -x[0])
                if rank and n < N_POINTS:
                    econ3 = [c for _v, c in rank[:3]]
                    ppo3 = topk_classes(st, pl, 3)
                    n += 1
                    econ_top1[econ3[0]] += 1
                    if ppo3:
                        ppo_top1[ppo3[0]] += 1
                        top1_hit += int(ppo3[0] == econ3[0])
                        inter = len(set(ppo3) & set(econ3))
                        union = len(set(ppo3) | set(econ3))
                        top3_jac += (inter / union if union else 0.0)
                # 推进（用真实策略的一手，简单起见用 econ top-1 的 decode）
                if rank:
                    from my_ai.az_intent.ppo_v3_pos import decode_action
                    op = decode_action(st, pl, int(rank[0][1]))
                    if op is not None and st.can_apply_operation(pl, op):
                        st.apply_operation_list(pl, [op])
            if st.terminal or n >= N_POINTS:
                break
            st.advance_round()
        if n >= N_POINTS:
            break

    print(f"\n决策点 {n}")
    print(f"**top-1 重合率** = {100.0 * top1_hit / max(n, 1):.1f}%")
    print(f"**top-3 集合 Jaccard 均值** = {top3_jac / max(n, 1):.3f}")
    print(f"_econ_rank top-1 分布（前 6）: {econ_top1.most_common(6)}")
    print(f"PPO     top-1 分布（前 6）: {ppo_top1.most_common(6)}")
    print("\n判读：Jaccard >0.8（或 top-1 重合 >80%）⇒ P3 ≈ K2（先别跑那 2 小时）；"
          "重合低 ⇒ P3 是一次真正不同的尝试。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
