"""搜索 Q vs **真实 16 回合后**局面的 V：TD 误差按动作类型分组（2026-11-08）。

* **Q**：dump 里"被选中的候选"的 `q`（= W/N，该候选子树推进到 horizon=16 的叶子值均值，
  即搜索对"16 回合后这个局面多好"的预测，**我方视角**）。
* **V(s_{+16} 真实)**：用 trace 日志 replay 出**真实对局**在 `round_index + 16` 的局面，
  再用**同一个值网**算 `V`（我方视角，与叶子值同一口径）。
* **TD 误差 = Q − V(s_{+16})**，按选中动作类型分组（建塔 / 闪电 / 拆塔 / HOLD / 升级 / 其它）。

匹配：dump 文件不带 seed ⇒ 用每个文件前若干决策的
`(round, player, base_hp, n_towers, n_ants, coins)` 指纹去和"逐局 replay 出来的指纹"比对，
取匹配率最高的那局。

用法：
    python code/test_match/analyze_q_vs_real16.py \
        --out-dir match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform \
        --dump match_results/uniform_prior_vs_prob_ab_20261107/g1_uniform/dump_a \
        --progress-dir training_history/progress/g1_uniform_20261110_191344
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as S
import sys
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

torch.set_num_threads(1)

from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402

LIGHT, DOWN, BUILD, UPGRADE = 21, 13, 11, 12
RE_OPLINE = re.compile(
    r"\[round (\d+)\] p(\d)\(\S+?\) 原文='.*?' -> \[(.*?)\]", re.S)
RE_OP = re.compile(r"OperationType\.\w+: (\d+)>, arg0=(-?\d+), arg1=(-?\d+)")


def read_ops(log: Path) -> dict:
    """{round: {player: [(t,a0,a1), ...]}}"""
    out = {}
    txt = log.read_text(encoding="utf-8", errors="replace")
    for m in RE_OPLINE.finditer(txt):
        rnd, pl = int(m.group(1)), int(m.group(2))
        ops = [(int(o.group(1)), int(o.group(2)), int(o.group(3))) for o in RE_OP.finditer(m.group(3))]
        out.setdefault(rnd, {})[pl] = ops
    return out


def replay(ops: dict, seed: int, max_round: int):
    """逐回合重放，返回 {round: state_clone} 与指纹 {round: (hp0,hp1,tow0,tow1,ant0,ant1,coin0,coin1)}。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    st = GameStateFacade.initial(seed=int(seed), cold_handle_rule_illegal=True)
    states, fp = {}, {}
    for r in range(0, max_round + 1):
        states[r] = st.clone()
        try:
            fp[r] = (int(st.bases[0].hp), int(st.bases[1].hp),
                     len(list(st.towers_of(0))), len(list(st.towers_of(1))),
                     len(list(st.ants_of(0))), len(list(st.ants_of(1))),
                     int(st.coins[0]), int(st.coins[1]))
        except Exception:  # noqa: BLE001
            break
        if st.terminal:
            break
        for pl in (0, 1):
            o = ops.get(r, {}).get(pl, [])
            if o:
                try:
                    st.apply_operation_list(
                        pl, [Operation(OperationType(t), a0, a1) for (t, a0, a1) in o])
                except Exception:  # noqa: BLE001
                    pass
        st.advance_round()
    return states, fp


def dump_decisions(dump: Path):
    """每个 dump 文件 → [(round, player, base_hp, n_tow, n_ant, coins, q, action_types)]"""
    files = sorted(dump.glob("*.jsonl")) if dump.is_dir() else [dump]
    out = []
    for f in files:
        recs = []
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") != "decision":
                continue
            rs = d.get("root_state") or {}
            p = int(d.get("player", -1))
            if p not in (0, 1):
                continue
            ch = None
            for c in (d.get("cands") or []):
                if c.get("chosen"):
                    ch = c
                    break
            if ch is None:
                continue
            kids = [e for e in ((ch.get("tree") or {}).get("edges") or [])
                    if int(e.get("parent", -1)) == 0]
            ci = int(ch.get("cand_index", -1))
            q = None
            for e in kids:
                if int(e.get("cls", -1)) == ci:
                    q = float(e.get("w") or 0.0) / max(1, int(e.get("n") or 1))
                    break
            if q is None:
                # per-decision 下 root edges 的 cls 可能不是 cand_index ⇒ 退回用分数
                q = float(ch.get("score") or 0.0)
            recs.append(dict(
                round=int(d.get("round", -1)), player=p, q=q,
                hp=int((rs.get("base_hp") or [0, 0])[p]),
                tow=int((rs.get("n_towers") or [0, 0])[p]),
                ant=int((rs.get("n_ants") or [0, 0])[p]),
                coins=int((rs.get("coins") or [0, 0])[p]),
                acts=[int(x[0]) for x in (ch.get("bundle") or [])],
            ))
        if recs:
            out.append((f.name, recs))
    return out


def act_kind(acts) -> str:
    s = set(acts)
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
    if not acts:
        return "HOLD"
    return "其它"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--progress-dir", required=True)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--horizons", type=int, nargs="+", default=None,
                    help="多口径并排（如 16 32）；给了就覆盖 --horizon")
    ap.add_argument("--max-games", type=int, default=16)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    hs = [int(x) for x in (a.horizons or [a.horizon])]
    od = Path(a.out_dir)
    od = od if od.is_absolute() else (REPO / od)
    dp = Path(a.dump)
    dp = dp if dp.is_absolute() else (REPO / dp)
    pd = Path(a.progress_dir)
    pd = pd if pd.is_absolute() else (REPO / pd)

    # 1) 逐局 replay，建指纹
    games = {}
    for f in sorted(pd.glob("az_progress_seed*.txt"))[: a.max_games]:
        m = re.search(r"seed(\d+)_", f.name)
        s = re.search(r"_p(\d)\.txt$", f.name)
        if not (m and s):
            continue
        seed, seat = int(m.group(1)), int(s.group(1))
        log = od / f"seed{seed}_p{seat}.log"
        if not log.exists():
            continue
        ops = read_ops(log)
        if not ops:
            continue
        states, fp = replay(ops, seed, max(ops.keys()) + 2)
        games[(seed, seat)] = dict(states=states, fp=fp)
    print(f"[replay] {len(games)} 局")

    # 2) 匹配 dump 文件 → 局
    decls = dump_decisions(dp)
    print(f"[dump] {len(decls)} 个 dump 文件")

    def match(recs):
        best, best_ok = None, 0
        sample = recs[:30]
        for key, g in games.items():
            ok = 0
            for r in sample:
                f = g["fp"].get(r["round"])
                if f is None:
                    continue
                p = r["player"]
                if (f[p], f[2 + p], f[4 + p], f[6 + p]) == (r["hp"], r["tow"], r["ant"], r["coins"]):
                    ok += 1
            if ok > best_ok:
                best, best_ok = key, ok
        return best, best_ok / max(1, len(sample))

    pairs = []
    for name, recs in decls:
        key, rate = match(recs)
        if key is not None and rate >= 0.8:
            pairs.append((key, recs, name, rate))
    print(f"[match] 成功匹配 {len(pairs)}/{len(decls)} 个 dump 文件"
          f"（匹配率中位 {S.median([p[3] for p in pairs]) if pairs else 0:.2f}）")
    if not pairs:
        print("!! 没匹配上，无法计算"); return 1

    # 3) 值网算 V(s_{+16})
    import _sparse_ucb_util as U  # noqa: E402
    import os
    os.environ.setdefault("AZAI_SPARSE_UCB_HORIZON", str(hs[0]))
    searcher = U.build_searcher()
    rows = []          # (kind, q, v, player, round)
    for (seed, seat), recs, name, _rate in pairs:
        g = games[(seed, seat)]
        need = []
        for r in recs:
            ts = [r["round"] + h for h in hs]
            if all(t in g["states"] for t in ts):
                need.append((r, ts))
        if not need:
            continue
        vals = [[0.0] * len(hs) for _ in need]
        for hi, _h in enumerate(hs):
            sts = [g["states"][ts[hi]] for (_r, ts) in need]
            # ⚠️ 必须按**行棋方视角**算 V（Q 也是行棋方视角）
            for pl in (0, 1):
                idx = [i for i, (r, _ts) in enumerate(need) if r["player"] == pl]
                if not idx:
                    continue
                vv = searcher._leaf_values_with(
                    searcher.value_model, searcher.feature_extractor, [sts[i] for i in idx], pl)
                for i, v in zip(idx, vv):
                    vals[i][hi] = float(v)
        for i, (r, _ts) in enumerate(need):
            rows.append((act_kind(r["acts"]), float(r["q"]), vals[i], r["player"], r["round"]))

    if not rows:
        print("!! 没有可用样本"); return 1
    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps([[k, q, vs] for (k, q, vs, _p, _r) in rows],
                                 ensure_ascii=False), encoding="utf-8")
        print(f"[json] -> {jp}（{len(rows)} 行）")
    print(f"\n[h] 样本 {len(rows)} 个决策（horizons={hs}）")
    hdr = f"{'动作':<12}{'n':>6}{'Q 均值':>10}"
    for h in hs:
        hdr += f"{'V(s+%d)' % h:>11}{'TD%d' % h:>9}{'Q>V%d' % h:>8}"
    print(hdr)
    by = defaultdict(list)
    for k, q, vs, p, r in rows:
        by[k].append((q, vs))
    for k in sorted(by, key=lambda x: -len(by[x])):
        xs = by[k]
        q = S.mean([x[0] for x in xs])
        line = f"{k:<12}{len(xs):>6}{q:>+10.4f}"
        for hi, _h in enumerate(hs):
            v = S.mean([x[1][hi] for x in xs])
            pos = 100.0 * sum(1 for x in xs if x[0] > x[1][hi]) / len(xs)
            line += f"{v:>+11.4f}{q - v:>+9.4f}{pos:>7.1f}%"
        print(line)
    line = f"{'总计':<12}{len(rows):>6}{S.mean([x[1][0] if False else x[1] for x in []]) if False else S.mean([x[1] for x in rows])*0 + S.mean([r[1] for r in rows]):>+10.4f}"
    for hi, _h in enumerate(hs):
        v = S.mean([r[2][hi] for r in rows])
        pos = 100.0 * sum(1 for r in rows if r[1] > r[2][hi]) / len(rows)
        line += f"{v:>+11.4f}{S.mean([r[1] for r in rows]) - v:>+9.4f}{pos:>7.1f}%"
    print(line)
    qs = np.array([r[1] for r in rows])
    for hi, h in enumerate(hs):
        vs = np.array([r[2][hi] for r in rows])
        if qs.std() > 1e-9 and vs.std() > 1e-9:
            print(f"[corr h={h}] pearson(Q,V)={float(np.corrcoef(qs, vs)[0,1]):+.3f}; "
                  f"V 均值 {vs.mean():+.3f} (sd {vs.std():.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
