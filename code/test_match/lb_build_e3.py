# -*- coding: utf-8 -*-
"""**`e3` 臂（挑战）**：建塔落点 = E3 小位置网在 `action_map[BUILD_CH]` 上的 argmax（限合法格）。

E3 = `checkpoints/posnet_rng_smallgeo_20261117.pt`（240 KB / 58,584 参数的小 CNN，
28 通道 board + **12 张现算几何图**，只输出 `action_map (24,19,19)`）。
建塔标签 OOF 捕获率 **+0.364** vs incumbent **−0.119**（`docs/posnet_rng_train_20261115.md` §15）
——本臂就是把这个**静态度量**换成**真对局胜负**来读。

⚠️ 三个口径**不在这里重新发明**，全部走 `my_ai.az_intent.pos_small`：
1. 只能用 `pos_small.load_pos_small`（不是三网 ckpt，`AZAI_CKPT` 那条路装不进去）；
2. 12 张几何图由 `pos_geo.build_geo_v2` 在 wrapper 内部现算（训练/推理同一份实现，
   加载时用 ckpt 的 `geo_spec` 自检）；
3. board 视角 = 决策者（`FeatureExtractor.encode_observation(st, player, zeros96)`）。

本脚本不 import 搜索、不放闪电、不升级、不降级、不拆塔。CPU 单线程前向，不占 GPU。

用法（调试：在某局面打印三臂选格）：
    python code/test_match/lb_build_e3.py --seed 41001 --round 200
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # 让 `import lb_build_common` 生效
import lb_build_common as C                                    # noqa: E402

NAME = "e3"
DESC = "E3 小位置网 action_map[0] 在合法建塔格上的 argmax（并列按 (x,y) 字典序）"
CKPT = C.E3_CKPT

_CACHE: dict = {}


def _net():
    """懒加载（每个进程只加载一次）。`AZAI_POS_SMALL_E3` 可覆盖 ckpt 路径（消融用）。"""
    if not _CACHE:
        import torch
        torch.set_num_threads(1)
        from my_ai.az_intent.pos_small import load_pos_small
        from my_ai.fireable_features import FeatureExtractor
        path = (os.environ.get("AZAI_POS_SMALL_E3") or "").strip() or CKPT
        ps = load_pos_small(path, device="cpu")
        _CACHE.update(ps=ps, feat=FeatureExtractor(max_actions=96), path=path,
                      torch=torch)
    return _CACHE


def action_map(state, player: int) -> np.ndarray:
    """(24,19,19) float32：E3 的完整位置先验（`build_geo_v2` 在 wrapper 内现算）。"""
    s = _net()
    am = s["ps"].action_map_state(state, int(player), s["feat"])
    if am.shape[0] != 24:
        raise RuntimeError(f"E3 action_map 通道数 {am.shape[0]} ≠ 24")
    return am


def scores(state, player: int) -> np.ndarray:
    """(19,19) float：E3 在**建塔通道**（`BUILD_CH = 0`，即 E3 唯一被训练过的通道）上的原始 logit。"""
    return np.asarray(action_map(state, player)[C.BUILD_CH], dtype=np.float64)


def choose_cell(state, player: int, cells: np.ndarray) -> tuple[int, int] | None:
    """E3 臂的**唯一**决策：合法格内 `action_map[BUILD_CH]` 最大（并列按 (x,y) 字典序）。"""
    sc = scores(state, player)
    if not np.isfinite(np.nan_to_num(sc, nan=np.nan, posinf=np.nan, neginf=np.nan)).any():
        return None
    return C.pick_best_cell(sc, cells)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    """调试入口：用规则臂推进到指定回合，打印三臂在该局面上的选格与分数。"""
    seed, rnd = 41001, 200
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--round="):
            rnd = int(a.split("=", 1)[1])
    import lb_build_inc as inc_arm
    import lb_build_rule as rule_arm
    state = C.new_state(seed)
    for r in range(1, rnd + 1):
        if state.terminal:
            break
        for pl in (0, 1):
            if state.terminal:
                break
            ops, _info = C.decide(state, pl, rule_arm.choose_cell)
            C.apply_ops(state, pl, ops)
        if state.terminal:
            break
        if r == rnd:
            break
        state.advance_round()
    print(f"ckpt={_net()['path']}  seed={seed} round≈{rnd} "
          f"hp={[int(b.hp) for b in state.bases]} coins={[int(c) for c in state.coins]}")
    for pl in (0, 1):
        cells = C.legal_cells(state, pl)
        sc = scores(state, pl)
        rc = rule_arm.choose_cell(state, pl, cells)
        ec = choose_cell(state, pl, cells)
        ic = inc_arm.choose_cell(state, pl, cells)
        print(f"p{pl} fireable={C.build_fireable(state, pl)} "
              f"n_legal={int(np.count_nonzero(cells))} "
              f"rule={rc} e3={ec}(val={float(sc[ec]) if ec else float('nan'):.4f}) "
              f"inc={ic}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
