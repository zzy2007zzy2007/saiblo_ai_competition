"""M35 类级反事实探针：**mc_quiet 选类准不准**（只读，不改行为）。

思路（父任务 2026-11-21）：
1. 真实决策点上，对**每个有合法 op 的类** c，取它"最好的那个束"（部署位置层 `decode_action(c)`）；
2. 用**部署的阶段 2 口径**给这个束打分 = `mean(V)` over N=64 × H=16 的 rollout（对手随机 churn、叶值网 tanh）
   —— 直接复用 `ppo_v3_pos` 里 flatroll 的那套函数（同一个口径，避免"另写一份"）；
3. 类级 oracle = max over c 的分数；
4. 四方实际会选的类：**mc_quiet**（`pos_pin` 真跑一次 `_expand` 拿 `_econ_rank`/MC 选择）、
   **PPO top-1**、**`_econ_rank[0]`**、**随机类**（5 次平均）；
5. regret = oracle − 该法选中类的分数。

⚠️ 口径近似（写清楚，别糊）：
* 每类的"束" = `decode_action(state, pl, c)` 的**单个 op**（不做 BASE 的 MC_CELLS 多格展开）⇒ 这是**下界**口径，
  但**对四方是同一个近似**，所以 regret 的**相对比较**仍然有意义；
* `mc_quiet` 的选择用 `_econ_rank[0]` 代表（`pos_pin=mc_quiet` 且 `MC_CELLS=4` 时它先比 `[23, 17, 经济类...]`，
  多数情况下赢家是经济类首名或 HOLD；HOLD 单独报）。

用法： python _tmp_class_choice_probe.py [n_points]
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


def bundle_score(state, pl: int, op) -> float:
    """部署阶段 2 口径的分数：`mean(V)` over N × H（复用 ppo_v3_pos 的 flatroll 原语）。"""
    from my_ai.az_intent import ppo_v3_pos as P
    from SDK.utils.constants import HIGHLAND_CELLS

    ctx = P._vleaf_ctx()
    torch_ = ctx["torch"]
    vm, feat, leaf = ctx["vm"], ctx["feat"], ctx["leaf"]
    N = max(1, int(P._flatroll_env("AZAI_FLAT_ROLLOUTS", "64")))
    H = max(1, int(P._flatroll_env("AZAI_FLAT_HORIZON", "16")))
    rng = np.random.default_rng((int(getattr(state, "round_index", 0)) * 7919 + pl * 97) & 0x7FFFFFFF)
    cells = {0: list(HIGHLAND_CELLS[0]), 1: list(HIGHLAND_CELLS[1])}
    base = state.clone()
    try:
        base.apply_operation_list(int(pl), [op])
    except Exception:                                          # noqa: BLE001
        return float("-inf")
    opp = 1 - int(pl)
    leaves = []
    for _n in range(N):
        sim = base.clone()
        for r in range(H):
            if sim.terminal:
                break
            a = P._flatroll_opp_action(sim, opp, rng, P._flatroll_prob(r), cells)
            if a is not None:
                try:
                    sim.apply_operation_list(opp, [a])
                except Exception:                              # noqa: BLE001
                    pass
            sim.advance_round()
        leaves.append(sim)
    vals = leaf._leaf_values_with(vm, feat, leaves, int(pl))
    return float(np.mean(vals))


def class_best(st, pl: int, cls: int):
    """该类"最好的束"的分数 + 那个 op（位置层 = `decode_action`）。"""
    from my_ai.az_intent.ppo_v3_pos import decode_action

    op = decode_action(st, int(pl), int(cls))
    if op is None:
        return None, None
    try:
        if not st.can_apply_operation(int(pl), op):
            return None, None
    except Exception:                                          # noqa: BLE001
        return None, None
    return bundle_score(st, int(pl), op), op


def econ_rank(st, pl: int):
    """复现 `bundle_mcts:801-807` 的 `_econ_rank`（用 3 网 pos 网的 action_map + masks）。"""
    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.decoder import make_class_mask, make_position_masks

    _cls, _vm, pos = load_three_models("checkpoints/posnet_A_k5_m32.pt")
    pos.eval()
    feat = default_feat()
    pos_mask = make_position_masks(st, int(pl), intent_decoding=True)
    cls_mask = make_class_mask(st, int(pl), position_mask=pos_mask, intent_decoding=True)
    obs = feat.encode_observation(st, int(pl), np.zeros(96))
    with torch.no_grad():
        out = pos(torch.from_numpy(np.asarray(obs["board"], np.float32)).unsqueeze(0),
                  torch.from_numpy(np.asarray(obs["stats"], np.float32)).unsqueeze(0))
    AM = out["action_map"]
    AM = AM[0].cpu().numpy() if hasattr(AM, "cpu") else np.asarray(AM)
    rank = []
    for c in range(0, 17):
        if cls_mask[c] and pos_mask[c].any():
            v = float(np.where(pos_mask[c], AM[c], -np.inf).max())
            if np.isfinite(v):
                rank.append((v, int(c)))
    rank.sort(key=lambda x: -x[0])
    return [c for _v, c in rank]


def main(argv: list[str]) -> int:
    n_want = int(argv[1]) if len(argv) > 1 else 6
    from my_ai.az_intent.ppo_cls_prior import topk_classes
    from my_ai.az_intent.ppo_v3_collect import make_facade
    from my_ai.az_intent.ppo_v3_pos import available_classes, decode_action

    cand_n, cand_d, cand_u = [], [], []
    rows = []
    st = make_facade(7000000, what="class probe")
    done = 0
    rng = np.random.default_rng(20261121)
    for _r in range(420):
        if st.terminal or done >= n_want:
            break
        for pl in (0, 1):
            if done >= n_want:
                break
            av = [int(c) for _m, c in available_classes(st, pl)]
            # ⚠️ 只在**中局**采点：前 12 回合只有 2 个合法类（HOLD + 16）⇒ 四方选同一个 ⇒ 退化
            # （实测 12 个早期点的 mc_quiet/PPO regret 全为 0.0000 ⇒ 那不是准，是没得选）
            _rnd_now = int(getattr(st, "round_index", 0))
            if _rnd_now >= 50 and len(av) >= 3:
                per_class = {}
                for c in av:
                    sc, _op = class_best(st, pl, c)
                    if sc is not None:
                        per_class[c] = sc
                if len(per_class) >= 2:
                    oracle = max(per_class.values())
                    oracle_cls = max(per_class, key=lambda k: per_class[k])
                    er = [c for c in econ_rank(st, pl) if c in per_class]
                    ppo3 = [c for c in topk_classes(st, pl, 1) if c in per_class]
                    picks = {
                        "mc_quiet(_econ[0])": (er[0] if er else None),
                        "PPO top-1": (ppo3[0] if ppo3 else None),
                        "random": None,
                    }
                    rnd = rng.choice([c for c in per_class if c not in (None,)])
                    reg = {}
                    for name, c in picks.items():
                        if name == "random":
                            rs = [oracle - per_class[c2] for c2 in rng.choice(list(per_class), size=min(5, len(per_class)), replace=False)]
                            reg[name] = float(np.mean(rs))
                        else:
                            reg[name] = (oracle - per_class[c]) if c is not None else float("nan")
                    done += 1
                    rows.append((int(getattr(st, "round_index", -1)), pl, len(per_class), oracle_cls, reg))
                    print(f"[{done:2d}] round={rows[-1][0]:3d} p{pl} |classes|={len(per_class):2d} "
                          f"oracle_cls={oracle_cls:2d} | " +
                          " ".join(f"{k}={v:+.4f}" for k, v in reg.items()), flush=True)
                op = decode_action(st, pl, av[0])
                if op is not None and st.can_apply_operation(pl, op):
                    st.apply_operation_list(pl, [op])
        if st.terminal or done >= n_want:
            break
        st.advance_round()

    if rows:
        print("\n=== regret（oracle − 该法选中类的分数；越小越好）===")
        for name in ("mc_quiet(_econ[0])", "PPO top-1", "random"):
            vals = [r[4][name] for r in rows if np.isfinite(r[4][name])]
            if vals:
                print(f"  {name:20s} mean={np.mean(vals):+.4f}  p50={np.percentile(vals,50):+.4f}  "
                      f"n={len(vals)}")
        print("\n判读：mc_quiet 的 regret 显著大于 random ⇒ 它选类确实不行（假说成立）；"
              "≈0 ⇒ 它选类很准。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
