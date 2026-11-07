"""稀疏 UCB 冒烟/判据脚本的共用小工具（不是交付物主体，见 docs/sparse_ucb_impl_20261107.md）。

内容：
  * `build_searcher()`：**部署口径**（`code/test_match/_us_vs_external.sh` 的 BASE）建
    `FlatRolloutGreedy`，只允许改少数几个参数 ⇒ 两个臂（现役随机 churn / 稀疏 PUCT）可比；
  * `replay_log()` / `scan_lightning_positions()`：从真实对局日志重放局面
    （闪电只有"coins≥90 ∧ cd==0"时才可放，空棋盘/早期局面根本碰不到）；
  * `candidate_bundles()`：同一局面上的「闪电 / 建塔 / 降级 / HOLD」四个候选（单 op）。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402

CKPT = str(REPO / "checkpoints/posnet_A_k5_m32.pt")

# ── 部署 BASE（逐字抄 `docs/pin_save34_mechanism_20261105.md` §1.1，来源
#    `code/test_match/_us_vs_external.sh` 的 BASE）────────────────────────────────
DEPLOY_MCTS = dict(
    iterations=256, max_depth_rounds=4, sample_mult=15, t_class=0.5, t_pos=1.0,
    c_puct=1.25, seed=0, pos_pin="mc_quiet", skip_single_candidate=False,
    search_mode="pos-only", mc_every=1, mc_root_only=1, mc_cells=4,
    mc_horizon=16, mc_score="net", mc_net_samples=4,
)
DEPLOY_FLAT = dict(
    rollouts_per_candidate=64, horizon=16, value_batch=32, eval_mode="net",
    rollout_mode="random", rollout_random_side="opponent", rollout_prob_mode="decay",
    rollout_decay_c=1.0, rollout_decay_k=3.0, rollout_share_prefix=True,
    rollout_seed=53, max_total_rounds=49152,
)

_OPLINE = re.compile(r"\[round (\d+)\] (p[01])\((\S+?)\) 原文='(.*?)' -> \[(.*?)\]", re.S)
_OP = re.compile(r"OperationType\.(\w+): (\d+)>, arg0=(-?\d+), arg1=(-?\d+)")


def read_ops(tag: str, name: str) -> dict:
    f = REPO / "match_results" / "ladder_logs" / tag / name
    txt = f.read_text(encoding="utf-8", errors="replace")
    out: dict[int, dict[int, list]] = {}
    for m in _OPLINE.finditer(txt):
        rnd, pl = int(m.group(1)), int(m.group(2)[1])
        ops = [(int(o.group(2)), int(o.group(3)), int(o.group(4))) for o in _OP.finditer(m.group(5))]
        out.setdefault(rnd, {})[pl] = ops
    return out


def traced_logs(tag: str) -> list[Path]:
    """该 tag 下**带 trace-ops** 的日志（按 seed 数字升序；确定性）。"""
    d = REPO / "match_results" / "ladder_logs" / tag
    out = []
    for f in sorted(d.glob("*.log")):
        try:
            head = f.read_text(encoding="utf-8", errors="replace")[:200000]
        except OSError:
            continue
        if "原文=" in head:
            out.append(f)

    def _key(p: Path):
        m = re.match(r"(\d+)", p.stem)
        return (int(m.group(1)) if m else 10 ** 9, p.stem)

    return sorted(out, key=_key)


def replay(tag: str, stem: str, stop_round: int, *, with_ops: bool = True):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.game_state_facade import GameStateFacade

    rounds = read_ops(tag, f"{stem}.log") if with_ops else {}
    st = GameStateFacade.initial(seed=int(re.match(r"(\d+)", stem).group(1)),
                                 cold_handle_rule_illegal=True)
    for r in range(0, int(stop_round)):
        for pl in (0, 1):
            ops = rounds.get(r, {}).get(pl, [])
            if ops:
                try:
                    st.apply_operation_list(
                        pl, [Operation(OperationType(t), a0, a1) for (t, a0, a1) in ops])
                except Exception:  # noqa: BLE001 —— 重放只为拿"像样的中局"，个别 op 不合规就跳过
                    pass
        st.advance_round()
    return st


def scan_lightning_positions(tag: str, *, max_rounds: int = 260, stride: int = 10,
                             max_logs: int = 60, want: int = 24) -> list[dict]:
    """扫真实对局，收集「我方**此刻能放闪电**」的决策点（coins≥90 ∧ cd==0）。

    顺带要求"有塔"（否则建塔/降级候选没法构造）且非终局。
    """
    from my_ai.fireable_features import fireable_features

    out: list[dict] = []
    seen = set()
    for f in traced_logs(tag)[:max_logs]:
        if len(out) >= want:
            break
        stem = f.stem
        try:
            rounds = read_ops(tag, f"{stem}.log")
        except OSError:
            continue
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType
        from my_ai.az_intent.game_state_facade import GameStateFacade

        st = GameStateFacade.initial(seed=int(re.match(r"(\d+)", stem).group(1)),
                                     cold_handle_rule_illegal=True)
        for r in range(0, int(max_rounds)):
            if st.terminal:
                break
            if r % stride == 0 and r > 0:
                for pl in (0, 1):
                    key = (stem, r, pl)
                    if key in seen:
                        continue
                    ff = np.asarray(fireable_features(st, pl, 1)).reshape(-1)
                    tws = list(st.towers_of(pl))
                    if ff[17] > 0 and tws and len(tws) < 6:
                        seen.add(key)
                        out.append({"log": stem, "round": int(r), "player": int(pl),
                                    "state": st.clone(), "n_towers": len(tws),
                                    "coins": int(st.coins[pl])})
                        if len(out) >= want:
                            break
            for pl in (0, 1):
                ops = rounds.get(r, {}).get(pl, [])
                if ops:
                    try:
                        st.apply_operation_list(
                            pl, [Operation(OperationType(t), a0, a1) for (t, a0, a1) in ops])
                    except Exception:  # noqa: BLE001
                        pass
            st.advance_round()
    return out


def candidate_bundles(state, player: int, rng=None) -> dict[str, tuple]:
    """同一局面上构造「闪电 / 建塔 / 降级 / HOLD」四个单 op 候选（不可构造的键缺席）。

    位置口径与稀疏树的 v1 一致（合法格里均匀随机）；用 `can_apply_operation` 兜底。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType
    from my_ai.az_intent.sparse_ucb import _cells_valid

    rng = rng or np.random.default_rng(0)
    player = int(player)
    out: dict[str, tuple] = {}

    def _ok(op):
        return state.can_apply_operation(player, op)

    # 闪电（17）：格只在"非 VOID"里随便挑一个（全局武器，位置无关）
    cells = _cells_valid()
    for _ in range(16):
        x, y = cells[int(rng.integers(len(cells)))]
        op = (int(OperationType.USE_LIGHTNING_STORM), int(x), int(y))
        if _ok(Operation(OperationType(op[0]), op[1], op[2])):
            out["lightning"] = op
            break

    # 建塔（0）：高地空格
    occ = {(t.x, t.y) for t in state.towers_of(player)}
    empty = [(x, y) for (x, y) in HIGHLAND_CELLS[player] if (x, y) not in occ]
    for k in rng.permutation(len(empty))[:16] if empty else []:
        x, y = empty[int(k)]
        op = (int(OperationType.BUILD_TOWER), int(x), int(y))
        if _ok(Operation(OperationType(op[0]), op[1], op[2])):
            out["build"] = op
            break

    # 降级（16）：拆我方的塔
    tws = list(state.towers_of(player))
    for k in rng.permutation(len(tws))[:8] if tws else []:
        tw = tws[int(k)]
        op = (int(OperationType.DOWNGRADE_TOWER), int(tw.tower_id), -1)
        if _ok(Operation(OperationType(op[0]), op[1], op[2])):
            out["downgrade"] = op
            break
    # HOLD 放最后（`order` 字段记录插入顺序；⚠️ 候选顺序 = 这个 dict 的顺序，
    #  `search(only_extra=1)` 的 `last_scores` / `last_sparse` 都按它对齐）
    out["hold"] = ()
    return out


def build_searcher(*, cls=None, net_fn=None, value_model=None, feat=None, ckpt=None, **over):
    """按部署 BASE 建 `FlatRolloutGreedy`（只允许 over 覆盖少数参数）。

    `ckpt` 默认 = `checkpoints/posnet_A_k5_m32.pt`（部署 BASE）；换 fireable 66 维时传
    `checkpoints/posnet_A_k5_m32_fireable_m1.pt`（其 class/pos 是**零列扩宽**，策略逐位等价）。
    """
    from my_ai.az_intent.az_selfplay import load_three_models, make_net_fn_from_ckpt
    from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy
    from my_ai.fireable_features import FeatureExtractor, fireable_mode

    ckpt = str(ckpt or CKPT)
    cls = cls or FlatRolloutGreedy
    feat = feat or FeatureExtractor(max_actions=96)
    if net_fn is None or value_model is None:
        _cm, _pm, vm = load_three_models(ckpt, stats_dim=(42 + 24 * (fireable_mode() > 0)))
        vm.eval()
        value_model = value_model or vm
        net_fn = net_fn or make_net_fn_from_ckpt(ckpt, feat, value_tanh=True, value_rel_to_abs=0.0)[1]
    kw = dict(DEPLOY_MCTS)
    kw["k"] = int(over.pop("k", 48))
    flat = dict(DEPLOY_FLAT)
    for key in ("rollouts_per_candidate", "horizon", "max_total_rounds", "rollout_share_prefix",
                "rollout_seed"):
        if key in over:
            flat[key] = over.pop(key)
    return cls(net_fn, value_model=value_model, feature_extractor=feat, **flat, **kw, **over)


def _norm_bundle(b) -> tuple:
    if isinstance(b, (list, tuple)) and len(b) == 3 and all(isinstance(x, (int, np.integer))
                                                          for x in b):
        b = (b,)
    return tuple(tuple(int(x) for x in op) for op in (b or ()))


def score_candidates(searcher, state, player: int, named: dict[str, tuple]) -> dict:
    """用 `only_extra` 让搜索器**只评这批候选**，返回 `{名字: 分}` + 诊断。

    `named` = {名字: bundle}，bundle 可以是 `(op, a0, a1)` 或 `()`（HOLD）或 op 列表。
    """
    names = list(named)
    bundles = [_norm_bundle(named[k]) for k in names]
    searcher.set_only_extra(True)
    searcher.set_extra_bundles(bundles)
    res = searcher.search(state.clone(), int(player), temperature=0.0)
    scores = [float(x) for x in np.asarray(searcher.last_scores).ravel().tolist()]
    by_key = {_norm_bundle(b): s for b, s in zip(res.bundles, scores)}
    out = {k: by_key.get(_norm_bundle(named[k])) for k in names}
    return {"by_name": out, "by_key": by_key, "res": res,
            "sparse": searcher.last_sparse, "timing": dict(searcher.last_timing or {}),
            "n_roll": int(searcher.last_rollouts), "rounds": int(searcher.last_rounds)}
