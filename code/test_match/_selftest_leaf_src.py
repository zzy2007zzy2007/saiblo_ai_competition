"""**M52 自检**：同一个局面、同一组候选、**同一批叶子**，`legacy` 与 `critic` 两种叶子打分
分别得到什么分、**排序是否不同**（任务书 ④）。

两个模式：

1. **`--mode candidates`（默认，主证据）** —— 完全可控的对照：
   * 从一个**真实中局**（有塔、有钱）出发，手工枚举一组混合候选
     （HOLD / 建塔若干格 / 降级 / 升级），与 `FlatRolloutGreedy.search()` 里的候选同构；
   * 每条候选按**与现役 flat rollout 相同的**随机出招方式（`_random_actions` + `advance_round`，
     种子 `f(rollout_seed, 决策序号, 候选序号, 采样序号)`）走 H=16 回合 ⇒ 得到 N 个叶子；
   * 同一批叶子分别用 **legacy**（`_leaf_values_with`：值网 + tanh）和 **critic**
     （`CriticLeaf.values`：`hp_diff(leaf) + γ^Δ·V`，HP 量纲）打分；
   * 报：候选均值/排序是否不同（argmax 一致率）、Spearman、逐叶配对对照、量纲统计。

2. **`--mode search`（集成检查）** —— 用 `az_bridge_ai.build_engine()` 建**真引擎**，
   同一个局面跑两次 `search()`（把 `_decision_idx` 归零 ⇒ 两次的 rollout 种子逐个相同 ⇒
   同一批叶子），第一次 legacy、第二次挂 `critic_leaf` ⇒ 看**真实搜索链**上的选择是否改变。

3. **`--hash-only`** —— 只打 legacy 真搜索的指纹（**改代码前后**比"默认路径逐位不变"用）。

跑法：
    python code/test_match/_selftest_leaf_src.py                       # 主证据（快）
    python code/test_match/_selftest_leaf_src.py --mode search         # 集成检查（较慢）
    python code/test_match/_selftest_leaf_src.py --hash-only           # 逐位不变指纹
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_CODE = _REPO / "code"
for _p in (_REPO, _CODE, _REPO / "Ant-Game", _REPO / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 与 `code/test_match/az_bridge_ai_m52_criticleaf.py` 的 BASE **同一份配置**（唯一差别 = 叶子来源）
_ARM_ENV = {
    "AZAI_CKPT": "checkpoints/posnet_A_k5_m32.pt",
    "AZAI_ITERS": "256", "AZAI_DEPTH": "4", "AZAI_SAMPLE_MULT": "15",
    "AZAI_MODE": "pos-only", "AZAI_POSPIN": "ppo", "AZAI_MC_EVERY": "1",
    "AZAI_MC_ROOTONLY": "1", "AZAI_MC_CELLS": "4", "AZAI_SKIP1": "1",
    "AZAI_TCLASS": "0.5", "AZAI_TPOS": "1.0", "AZAI_TEMP": "1e-6",
    "AZAI_POSPRIOR": "off", "AZAI_SEARCH": "flat", "AZAI_MC_HORIZON": "16",
    "AZAI_MC_SCORE": "net", "AZAI_MC_NET_SAMPLES": "4", "AZAI_FLAT_BATCH": "32",
    "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_K": "48",
    "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_ROLLOUT_MODE": "random",
    "AZAI_FLAT_RANDOM_SIDE": "opponent", "AZAI_FLAT_PROB_MODE": "decay",
    "AZAI_FLAT_DECAY_C": "1.0", "AZAI_FLAT_DECAY_K": "3.0",
    "AZAI_FLAT_ROUNDS": "49152", "AZAI_FLAT_SEED": "53",
    "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
    "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
    "AZAI_POSPIN_PPO_BUILD_SCORE": "s1hp",
}
CRITIC_CKPT = (os.environ.get("AZAI_LEAF_CRITIC_CKPT")
               or "training_history/ppo_v3_m14_g098_vsep/iter0080.pt")


def _log(msg: str = "") -> None:
    """统一走 stderr（`az_bridge_ai` 在 import 时把 sys.stdout 换成了 stderr）。"""
    sys.stderr.write(str(msg) + "\n")
    sys.stderr.flush()


def _spearman(a, b) -> float:
    """Spearman ρ（含平局的平均秩；std=0 ⇒ NaN）。"""
    import numpy as np

    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 2 or x.size != y.size:
        return float("nan")

    def _rank(v):
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(v.size, dtype=np.float64)
        i = 0
        while i < v.size:
            j = i
            while j + 1 < v.size and v[order[j + 1]] == v[order[i]]:
                j += 1
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return ranks

    rx, ry = _rank(x), _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float("nan") if den <= 1e-12 else float((rx * ry).sum() / den)


def _make_state(seed: int, rounds: int, tower_target: int = 4):
    """建一个**真实中局**：空推进若干回合（蚂蚁自动打、金币累积），期间按需给双方建塔。

    建塔**只在买得起时**建（且最多 `tower_target` 座）⇒ 决策点上通常**既有塔、又有余钱**
    （否则候选会退化成"只有 HOLD"）。
    """
    from SDK.utils.constants import HIGHLAND_CELLS

    from my_ai.az_intent.game_state_facade import GameStateFacade
    from my_ai.az_intent.light_s1hp import make_build_op

    st = GameStateFacade.initial(seed=int(seed))
    rng = random.Random(int(seed))
    n_built = 0
    for r in range(int(rounds)):
        if st.terminal:
            break
        if r % 3 == 0:
            for pl in (0, 1):
                if len(list(st.towers_of(pl))) >= int(tower_target):
                    continue
                try:
                    cost = int(st.build_tower_cost(st.tower_count(pl)))
                except Exception:                        # noqa: BLE001
                    cost = 20
                if int(st.coins[pl]) < cost + 8:
                    continue
                occ = {(int(t.x), int(t.y)) for t in st.towers}
                cells = [c for c in HIGHLAND_CELLS[pl] if (int(c[0]), int(c[1])) not in occ]
                rng.shuffle(cells)
                for (x, y) in cells[:10]:
                    op = make_build_op(int(x), int(y))
                    try:
                        ok = bool(st.can_apply_operation(int(pl), op, []))
                    except TypeError:
                        ok = bool(st.can_apply_operation(int(pl), op))
                    if ok:
                        st.apply_operation_list(int(pl), [op])
                        n_built += 1
                        break
        st.advance_round()
    return st, n_built


def _candidates(st, player: int, max_build: int = 6, max_down: int = 2, max_up: int = 2):
    """枚举一组**混合候选**（与 flat 搜索里的候选同构：单 op 束 / HOLD）。

    返回 `[(bundle, kind), ...]`，`bundle = ((op_type, a0, a1),)` 或 `()`（HOLD）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType, TOWER_UPGRADE_TREE

    from my_ai.az_intent.light_s1hp import make_build_op

    pl = int(player)
    out: list = [((), "hold")]

    def _ok(op):
        if not hasattr(op, "op_type"):                  # 三元组 → Operation（facade 只吃 Operation）
            op = Operation(OperationType(int(op[0])), int(op[1]), int(op[2]))
        try:
            return bool(st.can_apply_operation(int(pl), op, []))
        except TypeError:
            return bool(st.can_apply_operation(int(pl), op))

    occ = {(int(t.x), int(t.y)) for t in st.towers}
    cells = [c for c in list(HIGHLAND_CELLS[pl]) if (int(c[0]), int(c[1])) not in occ]
    n_b = 0
    for (x, y) in cells:
        if n_b >= int(max_build):
            break
        op = make_build_op(int(x), int(y))
        if _ok(op):
            out.append((((int(op.op_type), int(x), int(y)),), "build"))
            n_b += 1
    n_d = 0
    for t in list(st.towers_of(pl)):
        if n_d >= int(max_down):
            break
        op = (13, int(t.tower_id), -1)
        if _ok(op):
            out.append(((op,), "downgrade"))
            n_d += 1
    n_u = 0
    for t in list(st.towers_of(pl)):
        if n_u >= int(max_up):
            break
        tgt = None
        for cand in (TOWER_UPGRADE_TREE.get(int(t.tower_type), ()) or ()):
            if _ok((12, int(t.tower_id), int(cand))):
                tgt = int(cand)
                break
        if tgt is not None:
            out.append((((12, int(t.tower_id), tgt),), "upgrade"))
            n_u += 1
    return out


def _rollout_leaves(searcher, st, player: int, bundle, n_roll: int, horizon: int,
                    base_seed: int, dec_idx: int, cand_idx: int):
    """一条候选 → `n_roll` 个叶子（**与 `FlatRolloutGreedy.search()` 同一口径**）。

    * ops 施加后，`player==1` 要多推进一回合（P1 在 P0 之后行动）；
    * 之后每回合：`_random_actions`（`rollout_mode=random`）+ `advance_round()`；
    * 种子 = `f(FLAT_SEED, 决策序号, 候选序号, 采样序号)`（与现役同一公式）。
    """
    import numpy as np
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    rctx = {"cells": {0: list(HIGHLAND_CELLS[0]), 1: list(HIGHLAND_CELLS[1])}}
    leaves = []
    for k in range(int(n_roll)):
        sim = st.clone()
        if bundle:
            ops = [Operation(OperationType(int(t[0])), int(t[1]), int(t[2])) for t in bundle]
            sim.apply_operation_list(int(player), ops)
        if int(player) == 1:
            sim.advance_round()
        rng = np.random.default_rng((int(base_seed) * 1000003 + int(dec_idx)) * 100003
                                    + int(cand_idx) * 101 + int(k))
        for _r in range(int(horizon)):
            if sim.terminal:
                break
            searcher._random_actions(sim, rng, rctx, int(player), _r)
            sim.advance_round()
        leaves.append(sim)
    return leaves


def _mode_candidates(args, mcts, feat, cl, seeds, rounds, players) -> dict:
    """主证据：同一局面 / 同一组候选 / 同一批叶子，两种叶子打分逐项对照。"""
    from my_ai.az_intent.critic_leaf import hp_diff

    horizon = int(_ARM_ENV["AZAI_FLAT_HORIZON"])
    base_seed = int(_ARM_ENV["AZAI_FLAT_SEED"])
    n_roll = int(args.rollouts)
    samples = []
    tot = 0
    tot_diff = 0
    leaf_legacy_all: list[float] = []
    leaf_critic_all: list[float] = []
    leaf_critic_future: list[float] = []
    for seed in seeds:
        for r in rounds:
            st, n_built = _make_state(seed, r, args.towers)
            if st.terminal:
                _log(f"[selftest] seed={seed} rounds={r} 已终局 ⇒ 跳过")
                continue
            for pl in players:
                cands = _candidates(st, pl, args.max_build, args.max_down, args.max_up)
                root_round = int(getattr(st, "round_index", 0))
                hp_now = float(hp_diff(st, int(pl)))
                sc_l, sc_c, leaf_l, leaf_c, leaf_cf = [], [], [], [], []
                for ci, (bundle, kind) in enumerate(cands):
                    leaves = _rollout_leaves(mcts, st, int(pl), bundle, n_roll, horizon,
                                             base_seed, 1, ci)
                    # ① legacy：走**现役**的 `_leaf_values_with`（值网 + tanh）
                    mcts.critic_leaf = None
                    vl = mcts._leaf_values_with(mcts.value_model, mcts.feature_extractor,
                                                leaves, int(pl))
                    # ② critic：`hp_diff(leaf) + γ^Δ·V(leaf)`（HP 量纲）
                    vc = cl.values(leaves, int(pl), root_round=root_round, hp_now=hp_now)
                    sc_l.append(float(vl.mean()))
                    sc_c.append(float(vc.mean()))
                    leaf_l.extend(float(x) for x in vl)
                    leaf_c.extend(float(x) for x in vc)
                leaf_cf.extend(float(x) - hp_now for x in vc)   # 相对根血差：模拟前缀 + critic 未来部分
                a_l = int(max(range(len(sc_l)), key=lambda i: sc_l[i]))
                a_c = int(max(range(len(sc_c)), key=lambda i: sc_c[i]))
                same = bool(a_l == a_c and cands[a_l][0] == cands[a_c][0])
                rho = _spearman(sc_l, sc_c)
                same_bundle_set = True
                tot += 1
                tot_diff += 0 if same else 1
                leaf_legacy_all.extend(leaf_l)
                leaf_critic_all.extend(leaf_c)
                leaf_critic_future.extend(leaf_cf)
                rec = {
                    "seed": seed, "rounds": r, "player": pl, "n_towers": n_built,
                    "n_cand": len(cands),
                    "kinds": [k for _b, k in cands],
                    "cand_scores_legacy": sc_l, "cand_scores_critic": sc_c,
                    "argmax_legacy": a_l, "argmax_critic": a_c,
                    "bundle_legacy": cands[a_l][0], "bundle_critic": cands[a_c][0],
                    "same_pick": same, "same_cand_set": same_bundle_set,
                    "spearman_cand": rho,
                    "spearman_leaf": _spearman(leaf_l, leaf_c),
                    "hp_now": hp_now, "root_round": root_round,
                    "leaf_mean_legacy_hp": (sum(leaf_l) / len(leaf_l) * 20.0 if leaf_l else None),
                    "leaf_mean_critic_hp": (sum(leaf_c) / len(leaf_c) if leaf_c else None),
                }
                samples.append(rec)
                _log(f"[cands] seed={seed} r={r} p={pl} n_cand={len(cands)} "
                     f"pick_legacy={cands[a_l][1]}{cands[a_l][0]} "
                     f"pick_critic={cands[a_c][1]}{cands[a_c][0]} same={same} "
                     f"rho_cand={rho:+.3f} rho_leaf={rec['spearman_leaf']:+.3f}")

    n = len(samples)
    rhos = [s["spearman_cand"] for s in samples if s["spearman_cand"] == s["spearman_cand"]]
    rleaf = [s["spearman_leaf"] for s in samples if s["spearman_leaf"] == s["spearman_leaf"]]
    _log("")
    _log(f"[selftest] 决策点 {n}；候选集相同 {sum(1 for s in samples if s['same_cand_set'])}/{n}；"
         f"**选中项不同 {tot_diff}/{n} = {100.0 * tot_diff / max(1, n):.1f}%**")
    if rhos:
        _log(f"[selftest] 候选分 Spearman：中位 {sorted(rhos)[len(rhos) // 2]:+.3f} "
             f"（min {min(rhos):+.3f} / max {max(rhos):+.3f}）")
    if rleaf:
        _log(f"[selftest] 逐叶 Spearman：中位 {sorted(rleaf)[len(rleaf) // 2]:+.3f} "
             f"（min {min(rleaf):+.3f} / max {max(rleaf):+.3f}）")
    if leaf_legacy_all and leaf_critic_all:
        ll = leaf_legacy_all
        lc = leaf_critic_all
        _log(f"[selftest] 叶子数 {len(ll)}；legacy 均值×20 = {sum(ll) / len(ll) * 20.0:+.3f} HP "
             f"（std {_std(ll) * 20.0:.3f}），critic 均值 = {sum(lc) / len(lc):+.3f} HP "
             f"（std {_std(lc):.3f}）")
        _log(f"[selftest] 全部叶子配对的 Spearman = {_spearman(ll, lc):+.4f}")
        cf = leaf_critic_future
        n_flip = sum(1 for a, b in zip(ll, cf) if (a > 0) != (b > 0))
        _log(f"[selftest] 逐叶 Spearman（legacy vs critic 的**未来部分** γ^Δ·V）= "
             f"{_spearman(ll, cf):+.4f}")
        _log(f"[selftest] 叶子符号不一致（legacy>0 与 γ^Δ·V>0 不同侧）{n_flip}/{len(ll)} "
             f"= {100.0 * n_flip / max(1, len(ll)):.1f}%")
    _log(f"[selftest] 反例（选中项不同）逐条：")
    for s in samples:
        if not s["same_pick"]:
            _log(f"    seed={s['seed']} r={s['rounds']} p={s['player']} n_cand={s['n_cand']} "
                 f"rho={s['spearman_cand']:+.3f}: legacy={s['bundle_legacy']} "
                 f"critic={s['bundle_critic']} hp_now={s['hp_now']:+.0f}")
    return {"mode": "candidates", "samples": samples, "n": n, "n_diff": tot_diff}


def _std(xs) -> float:
    import numpy as np

    return float(np.std(np.asarray(xs, dtype=np.float64))) if len(xs) else float("nan")


class _Spy:
    """把 `_leaf_values` 的输出录下来（不改任何数值）。"""

    def __init__(self, searcher):
        self.searcher = searcher
        self.buf: list[float] = []
        self.calls = 0

    def __enter__(self):
        orig = self.searcher._leaf_values
        spy = self

        def _wrapped(states, root_player, *a, **k):
            v = orig(states, root_player, *a, **k)
            spy.calls += 1
            spy.buf.extend(float(x) for x in v)
            return v

        self.searcher._leaf_values = _wrapped
        return self

    def __exit__(self, *exc):
        try:
            del self.searcher._leaf_values
        except AttributeError:
            pass


def _mode_search(args, mcts, cl, seeds, rounds, players, hash_only: bool) -> dict:
    """集成检查 / 指纹：真 `search()` 跑两次（legacy vs critic），rollout 种子逐个相同。"""
    hash_lines, samples = [], []
    for seed in seeds:
        for r in rounds:
            st, n_built = _make_state(seed, r, args.towers)
            if st.terminal:
                continue
            for pl in players:
                mcts.critic_leaf = None
                mcts._decision_idx = 0
                with _Spy(mcts) as spy_l:
                    res_l = mcts.search(st, int(pl), temperature=0.0)
                s_l = [float(x) for x in (mcts.last_scores if mcts.last_scores is not None else [])]
                b_l = [tuple(map(tuple, b)) for b in (res_l.bundles or [])]
                idx_l = int(res_l.chosen_index)
                leaves_l = list(spy_l.buf)
                h = hashlib.sha256()
                h.update(json.dumps([[list(map(list, b)) for b in b_l],
                                     [repr(float(x)) for x in s_l]],
                                    sort_keys=True).encode())
                hash_lines.append(f"{seed} {r} {pl} {h.hexdigest()} n_cand={len(b_l)} "
                                  f"pick={b_l[idx_l] if b_l else None} n_leaves={len(leaves_l)}")
                if hash_only:
                    _log(f"[selftest] seed={seed} r={r} p={pl} n_cand={len(b_l)} "
                         f"n_leaves={len(leaves_l)}")
                    continue
                mcts.critic_leaf = cl
                mcts._decision_idx = 0
                with _Spy(mcts) as spy_c:
                    res_c = mcts.search(st, int(pl), temperature=0.0)
                s_c = [float(x) for x in (mcts.last_scores if mcts.last_scores is not None else [])]
                b_c = [tuple(map(tuple, b)) for b in (res_c.bundles or [])]
                idx_c = int(res_c.chosen_index)
                leaves_c = list(spy_c.buf)
                mcts.critic_leaf = None
                same_cand = (b_l == b_c)
                same_pick = (bool(idx_l == idx_c and b_l[idx_l] == b_c[idx_c]) if b_l else None)
                rho = _spearman(s_l, s_c) if same_cand else float("nan")
                rho_leaf = (_spearman(leaves_l, leaves_c)
                            if len(leaves_l) == len(leaves_c) else float("nan"))
                samples.append({
                    "seed": seed, "rounds": r, "player": pl, "n_cand": len(b_l),
                    "same_cand": bool(same_cand), "same_pick": same_pick,
                    "bundle_legacy": b_l[idx_l] if b_l else None,
                    "bundle_critic": b_c[idx_c] if b_c else None,
                    "score_legacy": s_l, "score_critic": s_c,
                    "spearman_cand": rho, "spearman_leaf": rho_leaf,
                    "n_leaves": len(leaves_l)})
                _log(f"[search] seed={seed} r={r} p={pl} n_cand={len(b_l)} same_cand={same_cand} "
                     f"pick_l={b_l[idx_l] if b_l else None} pick_c={b_c[idx_c] if b_c else None} "
                     f"same_pick={same_pick} rho_cand={rho:+.3f} rho_leaf={rho_leaf:+.3f}")
    if hash_only:
        for line in hash_lines:
            _log("[hash] " + line)
        return {"mode": "hash", "lines": hash_lines}
    n = len(samples)
    n_diff = sum(1 for s in samples if s["same_pick"] is False)
    _log("")
    _log(f"[selftest] 真搜索：决策点 {n}；候选集相同 "
         f"{sum(1 for s in samples if s['same_cand'])}/{n}；选中项不同 {n_diff}/{n}")
    for s in samples:
        if s["same_pick"] is False:
            _log(f"    Δ选择 seed={s['seed']} r={s['rounds']} p={s['player']} n_cand={s['n_cand']}: "
                 f"legacy={s['bundle_legacy']} critic={s['bundle_critic']}")
    return {"mode": "search", "samples": samples, "n": n, "n_diff": n_diff}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="candidates", choices=("candidates", "search"))
    ap.add_argument("--hash-only", action="store_true", help="只打 legacy 真搜索的指纹（逐位不变用）")
    ap.add_argument("--seeds", default="11,12,13")
    ap.add_argument("--rounds", default="80,160")
    ap.add_argument("--players", default="0,1")
    ap.add_argument("--towers", type=int, default=4, help="建局时给每方建几座塔（上限）")
    ap.add_argument("--rollouts", type=int, default=8, help="candidates 模式：每条候选几条 rollout")
    ap.add_argument("--max-build", type=int, default=6)
    ap.add_argument("--max-down", type=int, default=2)
    ap.add_argument("--max-up", type=int, default=2)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    for k, v in _ARM_ENV.items():
        os.environ[k] = v
    os.environ.pop("AZAI_LEAF_SRC", None)        # 本脚本手工挂 critic，不让 bridge 自己决定
    os.environ.setdefault("AZAI_VERIFY", "1")

    import az_bridge_ai                                     # noqa: E402（会把 stdout → stderr）
    from my_ai.az_intent.critic_leaf import load_critic_leaf  # noqa: E402

    seeds = [int(x) for x in str(args.seeds).split(",") if x.strip()]
    rounds = [int(x) for x in str(args.rounds).split(",") if x.strip()]
    players = [int(x) for x in str(args.players).split(",") if x.strip()]

    mcts, _model, feat = az_bridge_ai.build_engine(int(seeds[0]), int(players[0]))
    cl = None if args.hash_only else load_critic_leaf(CRITIC_CKPT, feat)
    if cl is not None:
        _log(cl.describe())

    if args.hash_only or args.mode == "search":
        out = _mode_search(args, mcts, cl, seeds, rounds, players, hash_only=args.hash_only)
    else:
        out = _mode_candidates(args, mcts, feat, cl, seeds, rounds, players)

    if args.json:
        p = Path(args.json)
        if not p.is_absolute():
            p = _REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str),
                     encoding="utf-8")
        _log(f"[selftest] JSON -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
