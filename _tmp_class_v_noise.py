"""M35 补充诊断：**V 度量在类之间到底有没有分辨力**（便宜，随探针一起跑）。

对同一批中局决策点，报告：
1. **类间 V 极差**（oracle − 最差类）p50/p90；
2. **oracle 类 == mc_quiet 选的类** 的命中率（以及 == PPO top-1 的命中率）；
3. **噪声尺度**：把同一个类的分数重算两次（不同 rollout 种子）⇒ `|ΔV|` 的 p50（= 打分的重复性误差）
   ⇒ 若「类间极差」与「重复性误差」同量级 ⇒ **V 根本区分不了类，regret 全是噪声**。

用法： python _tmp_class_v_noise.py [n_points]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
for p in (REPO, REPO / "code", REPO / "Ant-Game"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def score(state, pl: int, op, seed_bump: int = 0) -> float:
    """部署口径的分数；`seed_bump` 用来做"同一束重算两次"的重复性检验。"""
    import numpy as np

    from my_ai.az_intent import ppo_v3_pos as P
    from SDK.utils.constants import HIGHLAND_CELLS

    ctx = P._vleaf_ctx()
    vm, feat, leaf = ctx["vm"], ctx["feat"], ctx["leaf"]
    N = max(1, int(P._flatroll_env("AZAI_FLAT_ROLLOUTS", "64")))
    H = max(1, int(P._flatroll_env("AZAI_FLAT_HORIZON", "16")))
    rng = np.random.default_rng(
        (int(getattr(state, "round_index", 0)) * 7919 + pl * 97 + 104729 * seed_bump) & 0x7FFFFFFF)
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
    return float(np.mean(leaf._leaf_values_with(vm, feat, leaves, int(pl))))


def main(argv: list[str]) -> int:
    n_want = int(argv[1]) if len(argv) > 1 else 6
    from my_ai.az_intent.ppo_cls_prior import topk_classes
    from my_ai.az_intent.ppo_v3_collect import make_facade
    from my_ai.az_intent.ppo_v3_pos import available_classes, decode_action

    sys.path.insert(0, str(REPO))
    from _tmp_class_choice_probe import class_best, econ_rank

    spreads, noises = [], []
    hit_mcq = hit_ppo = 0
    n = 0
    st = make_facade(7000000, what="v noise")
    for _r in range(420):
        if st.terminal or n >= n_want:
            break
        for pl in (0, 1):
            if n >= n_want:
                break
            av = [int(c) for _m, c in available_classes(st, pl)]
            if int(getattr(st, "round_index", 0)) < 50 or len(av) < 3:
                continue
            per = {}
            ops = {}
            for c in av:
                sc, op = class_best(st, pl, c)
                if sc is not None:
                    per[c] = sc
                    ops[c] = op
            if len(per) < 3:
                continue
            n += 1
            vals = np.asarray(list(per.values()))
            spreads.append(float(vals.max() - vals.min()))
            oracle_cls = max(per, key=lambda k: per[k])
            # 重复性：拿 oracle 类的 op 重算一次（不同 rollout 种子）
            noises.append(abs(per[oracle_cls] - score(st, pl, ops[oracle_cls], seed_bump=1)))
            er = [c for c in econ_rank(st, pl) if c in per]
            ppo = [c for c in topk_classes(st, pl, 1) if c in per]
            hit_mcq += int(bool(er) and er[0] == oracle_cls)
            hit_ppo += int(bool(ppo) and ppo[0] == oracle_cls)
            print(f"[{n:2d}] round={int(getattr(st, 'round_index', -1)):3d} p{pl} "
                  f"|cls|={len(per):2d} spread={spreads[-1]:.4f} noise={noises[-1]:.4f} "
                  f"oracle={oracle_cls} mcq={er[0] if er else None} ppo={ppo[0] if ppo else None}",
                  flush=True)
            op = decode_action(st, pl, av[0])
            if op is not None and st.can_apply_operation(pl, op):
                st.apply_operation_list(pl, [op])
        if st.terminal or n >= n_want:
            break
        st.advance_round()

    if spreads:
        print("\n=== V 度量的分辨力 vs 噪声 ===")
        print(f"  类间极差（oracle − 最差）  p50={np.percentile(spreads,50):.4f} "
              f"p90={np.percentile(spreads,90):.4f}  n={len(spreads)}")
        print(f"  同束重算的 |ΔV|（噪声）    p50={np.percentile(noises,50):.4f} "
              f"p90={np.percentile(noises,90):.4f}")
        r = np.percentile(spreads, 50) / max(np.percentile(noises, 50), 1e-9)
        print(f"  **信噪比（极差p50 / 噪声p50）= {r:.2f}×** "
              f"{'⇒ V 能区分类' if r > 2 else '⇒ **V 区分不了类：regret 全是噪声**'}")
        print(f"  oracle 命中率：mc_quiet {hit_mcq}/{len(spreads)}、PPO top-1 {hit_ppo}/{len(spreads)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
