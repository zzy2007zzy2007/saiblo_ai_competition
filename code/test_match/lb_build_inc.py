# -*- coding: utf-8 -*-
"""**`inc` 臂（对照/现役）**：建塔落点 = 现役位置网 `checkpoints/posnet_A_k5_m32.pt` 的
`action_map[BUILD_CH]` 在合法格上的 argmax。

本脚本不 import 搜索、不放闪电、不升级、不降级、不拆塔。

与 `e3` / `rule` 臂的关系：**除了 `scores()` 用什么当分数，逐字相同**（共享内核
`lb_build_common.py`）。

**加载/编码路径直接复用 `lb_lightning_net` 的那一份**（`load_three_models` +
`FeatureExtractor.encode_observation`，42 维 stats，即部署口径）——不复制代码，
只改「取哪一条通道」⇒ `inc` 的读数与闪电 A/B 里的 `net` 臂**逐位同源**。

用法（调试：在某局面打印三臂选格）：
    python code/test_match/lb_build_inc.py --seed 41001 --round 200
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # 让 `import lb_build_common` 生效
import lb_build_common as C                                    # noqa: E402
import lb_lightning_net as _ln                                 # noqa: E402  （只借加载/编码路径）

NAME = "inc"
DESC = "现役 posnet_A_k5_m32 的 action_map[0] 在合法建塔格上的 argmax（并列按 (x,y) 字典序）"
CKPT = C.INCUMBENT_CKPT


def action_map(state, player: int) -> np.ndarray:
    """(24,19,19) float32：现役位置网的完整 `action_map`。

    逐字复用 `lb_lightning_net._net()` 的懒加载缓存（同一个 ckpt、同一个
    `FeatureExtractor(max_actions=96)`、同一个 `zeros(96)`），只把前后向代码搬过来
    以取**全部**通道（那边只取 17）。
    """
    s = _ln._net()
    obs = s["feat"].encode_observation(state, int(player), s["zeros"])
    board = np.asarray(obs["board"], dtype=np.float32)
    stats = np.asarray(obs["stats"], dtype=np.float32)
    if stats.reshape(-1).shape[0] != 42:
        raise RuntimeError(f"stats 宽度 {stats.shape} ≠ 42（是不是误开了 AZAI_FEAT_FIREABLE？）")
    with s["torch"].no_grad():
        out = s["pos"](s["torch"].from_numpy(board)[None],
                       s["torch"].from_numpy(stats)[None])
    am = out["action_map"][0].detach().cpu().numpy()
    if am.shape[0] != 24:
        raise RuntimeError(f"action_map 通道数 {am.shape[0]} ≠ 24")
    return np.asarray(am, dtype=np.float32)


def scores(state, player: int) -> np.ndarray:
    """(19,19) float：现役网在建塔通道（`BUILD_CH = 0`）上的原始 logit。"""
    return np.asarray(action_map(state, player)[C.BUILD_CH], dtype=np.float64)


def choose_cell(state, player: int, cells: np.ndarray) -> tuple[int, int] | None:
    """现役臂的**唯一**决策：合法格内 `action_map[BUILD_CH]` 最大（并列按 (x,y) 字典序）。"""
    sc = scores(state, player)
    if not np.isfinite(np.nan_to_num(sc, nan=np.nan, posinf=np.nan, neginf=np.nan)).any():
        return None
    return C.pick_best_cell(sc, cells)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    seed, rnd = 41001, 200
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--round="):
            rnd = int(a.split("=", 1)[1])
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
    print(f"ckpt={CKPT}  seed={seed} round≈{rnd} "
          f"hp={[int(b.hp) for b in state.bases]} coins={[int(c) for c in state.coins]}")
    for pl in (0, 1):
        cells = C.legal_cells(state, pl)
        print(f"p{pl} fireable={C.build_fireable(state, pl)} "
              f"n_legal={int(np.count_nonzero(cells))} "
              f"rule={rule_arm.choose_cell(state, pl, cells)} "
              f"inc={choose_cell(state, pl, cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
