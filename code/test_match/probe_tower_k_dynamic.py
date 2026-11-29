"""**动态**测 K_TOWER：从真实对局重建关键局面，实跑 per-decision 稀疏 UCB（2026-11-08）。

和 §7.10 的静态 re-score 不同：这里**真的跑搜索**，所以能看到"搜索会不会自适应地避开建塔分支"
（用户提的机制：K_TOWER<0 ⇒ 建塔→塔多→被扣分 ⇒ PUCT 主动少探建塔）。

流程：
1. 从 uniform A/B 的 progress 日志 replay 出关键局面（C++ 引擎、确定性）：
   * **needy**：`cd==0 ∧ coins<90`（拆塔攒钱场景）
   * **能放没放**：`cd==0 ∧ coins≥90` 但该回合没有放闪电
2. 对每个局面，用 `AZAI_LEAF_TOWER_K ∈ {0, -0.01, -0.02}` 各建一个搜索器，跑 `search()`；
3. 记录：中选候选类型、**各候选类型子树的叶子平均塔数**、建塔候选的访问占比。

用法：
    python code/test_match/probe_tower_k_dynamic.py --max-pos 40 --games 8
"""
from __future__ import annotations

import argparse
import os
import re
import statistics as S
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)
import analyze_q_vs_real16 as base  # noqa: E402
import _sparse_ucb_util as U  # noqa: E402

LIGHT, DOWN, BUILD, UPGRADE = 21, 13, 11, 12


def kind(ops) -> str:
    s = set(int(x) for x in ops)
    if LIGHT in s:
        return "闪电"
    if DOWN in s and BUILD in s:
        return "拆塔+建塔"
    if DOWN in s:
        return "拆塔/降级"
    if BUILD in s:
        return "建塔"
    if UPGRADE in s:
        return "升级"
    if not s:
        return "HOLD"
    return "其它"


def harvest(od: Path, pd: Path, n_games: int, max_pos: int, want: dict):
    """从 progress + trace 日志重放，收集关键局面 (state, player, tag)。"""
    out = []
    cnt = Counter()
    for f in sorted(pd.glob("az_progress_seed*.txt"))[:n_games]:
        m = re.search(r"seed(\d+)_", f.name)
        s = re.search(r"_p(\d)\.txt$", f.name)
        if not (m and s):
            continue
        seed, seat = int(m.group(1)), int(s.group(1))
        log = od / f"seed{seed}_p{seat}.log"
        if not log.exists():
            continue
        ops = base.read_ops(log)
        if not ops:
            continue
        states, _fp = base.replay(ops, seed, max(ops.keys()) + 2)
        fired = set()
        for rnd, per in ops.items():
            for pl, lst in per.items():
                if pl == seat and any(int(t) == LIGHT for (t, _a, _b) in lst):
                    fired.add(rnd)
        for rnd in sorted(states):
            st = states[rnd]
            if st.terminal:
                break
            try:
                cd = int(st.weapon_cooldowns[seat][1])
                coins = int(st.coins[seat])
            except Exception:  # noqa: BLE001
                continue
            if cd != 0:
                continue
            tag = None
            if coins < 90:
                tag = "needy"
            elif rnd not in fired:
                tag = "can_no_fire"
            if tag is None or cnt[tag] >= want.get(tag, 0):
                continue
            cnt[tag] += 1
            out.append((st.clone(), seat, tag))
            if len(out) >= max_pos:
                return out
    return out


def leaf_tow_by_kind(tree: dict, player: int):
    """→ {候选类型: 该类型候选子树里叶子的**平均我方塔数**}（ends 加权）。"""
    nodes = {int(n["id"]): n for n in (tree.get("nodes") or [])}
    kids = {}
    for e in (tree.get("edges") or []):
        kids.setdefault(int(e["parent"]), []).append(e)
    in_edge = {}
    for e in (tree.get("edges") or []):
        if e.get("child") is not None:
            in_edge[int(e["child"])] = e
    ends = {}
    for nid, nd in nodes.items():
        cn = sum(int(x.get("n") or 0) for x in kids.get(nid, []))
        ends[nid] = int(nd.get("n") or 0) - cn
    acc = defaultdict(lambda: [0.0, 0.0])
    for lf in (tree.get("leaves") or []):
        if lf.get("leaf_v") is None:
            continue
        w = ends.get(int(lf["node"]), 0)
        if w <= 0:
            continue
        cur, path, g = int(lf["node"]), [], 0
        while cur in in_edge and g < 64:
            e = in_edge[cur]
            path.append(e)
            cur = int(e["parent"])
            g += 1
        if cur != 0 or not path:
            continue
        ops = [int(x[0]) for x in (path[-1].get("op") or [])]
        info = lf.get("info") or {}
        tow = info.get("tow")
        if isinstance(tow, (list, tuple)):
            tow = tow[player]
        a = acc[kind(ops)]
        a[0] += w * float(tow or 0)
        a[1] += w
    return {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform")
    ap.add_argument("--progress-dir", default="training_history/progress/g1_uniform_20261110_191344")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--max-pos", type=int, default=40)
    ap.add_argument("--dump-root", default="")
    ap.add_argument("--ks", nargs="+", type=float, default=[0.0, -0.01, -0.02])
    a = ap.parse_args()
    od = REPO / a.out_dir if not Path(a.out_dir).is_absolute() else Path(a.out_dir)
    pd = REPO / a.progress_dir if not Path(a.progress_dir).is_absolute() else Path(a.progress_dir)

    # 环境：per-decision v3 + unified + 稀疏 UCB
    os.environ["AZAI_CAND_MODE"] = "unified"
    os.environ["AZAI_FLAT_SPARSE_UCB"] = "1"
    os.environ["AZAI_SPARSE_UCB_PERDECISION"] = "1"
    os.environ["AZAI_SPARSE_UCB_FIRSTVISIT"] = "1"
    os.environ["AZAI_SPARSE_UCB_ROOT_C_PUCT"] = "2.0"
    os.environ["AZAI_SPARSE_UCB_MINVISIT"] = "1"
    os.environ["AZAI_SPARSE_UCB_DUMP"] = "1"
    os.environ["AZAI_SPARSE_UCB_DUMP_EVERY"] = "1"
    _dump_root = a.dump_root or tempfile.mkdtemp(prefix="towerk_")

    want = {"needy": max(1, a.max_pos // 2), "can_no_fire": max(1, a.max_pos // 2)}
    pos = harvest(od, pd, a.games, a.max_pos, want)
    print(f"[pos] 重建 {len(pos)} 个关键局面：{Counter(t for _s, _p, t in pos)}")

    rows = []
    for K in a.ks:
        os.environ["AZAI_LEAF_TOWER_K"] = str(K)
        _kd = Path(_dump_root) / f"k{K}"
        _kd.mkdir(parents=True, exist_ok=True)
        os.environ["AZAI_SPARSE_UCB_DUMP_PATH"] = str(_kd)
        searcher = U.build_searcher()
        chosen = Counter()
        tow_by_kind = defaultdict(list)
        build_vis = []
        for (st, pl, tag) in pos:
            try:
                res = searcher.search(st.clone(), int(pl), temperature=0.0)
            except Exception as e:  # noqa: BLE001
                print("  !! search failed:", e); continue
            bundle = []
            try:
                bundle = [int(x[0]) for x in (res.bundles[0] if res.bundles else [])]
            except Exception:  # noqa: BLE001
                bundle = []
            chosen[kind(bundle)] += 1
        # dump 到文件的树才是完整的（`last_sparse` 里不带 tree）⇒ 回读文件统计
        import json as _json
        for jf in sorted(Path(os.environ["AZAI_SPARSE_UCB_DUMP_PATH"]).glob("*.jsonl")):
            for ln in jf.open(encoding="utf-8", errors="replace"):
                if not ln.startswith("{"):
                    continue
                d = _json.loads(ln)
                if d.get("kind") != "decision":
                    continue
                ch = next((c for c in (d.get("cands") or []) if c.get("tree")), None)
                if not ch:
                    continue
                tree = ch["tree"]
                tb = leaf_tow_by_kind(tree, int(d.get("player", 0)))
                for k, v in tb.items():
                    if v == v:
                        tow_by_kind[k].append(v)
                kids = [e for e in (tree.get("edges") or []) if int(e.get("parent", -1)) == 0]
                tot = sum(int(e.get("n") or 0) for e in kids) or 1
                bv = sum(int(e.get("n") or 0) for e in kids
                         if BUILD in [int(x[0]) for x in (e.get("op") or [])])
                build_vis.append(bv / tot)
                chosen[kind([int(x[0]) for x in (ch.get("bundle") or [])])] += 1
        n = sum(chosen.values()) or 1
        print(f"\n===== K_TOWER={K}（{n} 个局面）=====")
        print("  argmax： " + "  ".join(f"{k} {100*v/n:.1f}%" for k, v in chosen.most_common()))
        print("  叶子平均我方塔数：" + "  ".join(
            f"{k} {S.mean(v):.2f}" for k, v in sorted(tow_by_kind.items(), key=lambda kv: -len(kv[1]))))
        if build_vis:
            print(f"  建塔候选的访问占比：均值 {100*S.mean(build_vis):.1f}% 中位 {100*S.median(build_vis):.1f}%")
        rows.append((K, chosen, tow_by_kind, build_vis))

    print("\n===== 汇总（动态）=====")
    print(f"{'K':>7}{'拆塔叶子塔数':>14}{'建塔叶子塔数':>14}{'拆塔 argmax':>12}"
          f"{'建塔 argmax':>12}{'建塔访问占比':>14}")
    for (K, chosen, tb, bv) in rows:
        n = sum(chosen.values()) or 1
        print(f"{K:>7.2f}{S.mean(tb.get('拆塔/降级', [float('nan')])):>14.2f}"
              f"{S.mean(tb.get('建塔', [float('nan')])):>14.2f}"
              f"{100*chosen.get('拆塔/降级', 0)/n:>11.1f}%{100*chosen.get('建塔', 0)/n:>11.1f}%"
              f"{100*S.mean(bv) if bv else float('nan'):>13.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
