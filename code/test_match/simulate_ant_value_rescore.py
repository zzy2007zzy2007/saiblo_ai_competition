"""**离线 re-score 仿真**：假设值网"更重视蚂蚁"，搜索会改选"拆塔→放闪电"吗？（2026-11-08）

纯离线：用现有完整 dump（每个节点带局面摘要 `s`、每个叶子带 `info` + `leaf_v`、树结构完整），
把 leaf_v 里的"敌蚁项"按 α 放大，**重新 backprop** 出新的候选 Q、重新 argmax —— **不跑对局、不改代码**。

做法（与树的记账严格一致）：
1. 每个节点 `X` 的"迭代在此结束"次数 `ends(X) = n(X) − Σ_子 n(子)`；
2. 叶子值 `v'(X) = leaf_v(X) + (α−1)·(w_dAnts·敌方蚁数 + w_dAhp·敌方蚁总血)`，局面取 `leaves[X].info`（= 推到 horizon 后的局面）；
3. 自底向上 `W'(X) = Σ_子 W'(子) + ends(X)·v'(X)`；候选 Q' = `W'(候选)/n(候选)`；
4. `argmax` → 新候选，与原始 `chosen_index` 比。

分类：
* **拆塔候选** = bundle 含 `op_type 13`；
* **"拆塔→放闪电"** = 拆塔候选，且**沿它的贪婪子树路径**（每层选 Q 最高的子边）能走到一条 `op_type 21` 的边。

用法：
    python code/test_match/simulate_ant_value_rescore.py \
        --dump training_history/logs/_salvage_dump \
        --weights training_history/logs/_ant_value.json
"""
from __future__ import annotations

import argparse
import json
import statistics as STATS
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

LIGHT_OP, DOWN_OP = 21, 13
ALPHAS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.7, 5.0)


def _norm(inf):
    if not inf:
        return None

    def pick(*ks):
        for k in ks:
            if k in inf:
                return inf[k]
        return None

    ants, ahp = pick("ants"), pick("ahp", "ant_hp")
    hp = pick("hp", "base_hp")
    if ants is None or ahp is None or hp is None:
        return None
    return {"ants": ants, "ahp": ahp, "hp": hp}


def rescore(tree: dict, player: int, alpha: float, w_ant: float, w_ahp: float,
            beta: float = 1.0, w_hp: float = 0.0) -> dict:
    """返回 {cls: (Q_new, n, bundle_ops, light_reachable)}；cls = 根候选下标。"""
    nodes = {int(n["id"]): n for n in (tree.get("nodes") or [])}
    edges = tree.get("edges") or []
    kids: dict[int, list] = {}
    for e in edges:
        kids.setdefault(int(e["parent"]), []).append(e)
    leaf_info = {}
    for lf in (tree.get("leaves") or []):
        info = _norm(lf.get("info") or {})
        if info is not None and lf.get("leaf_v") is not None:
            leaf_info[int(lf["node"])] = (info, float(lf["leaf_v"]))

    q = 1 - player
    W = {}

    def w_of(nid: int) -> float:
        if nid in W:
            return W[nid]
        node = nodes.get(nid)
        if node is None:
            W[nid] = 0.0
            return 0.0
        ch = kids.get(nid, [])
        child_n = sum(int(e.get("n") or 0) for e in ch)
        ends = int(node.get("n") or 0) - child_n
        total = 0.0
        for e in ch:
            if e.get("child") is not None:
                total += w_of(int(e["child"]))
        if ends > 0:
            li = leaf_info.get(nid)
            if li is None:      # 没有叶子信息的节点（不该发生）：退回原值
                v = float(node.get("leaf_v") or 0.0)
            else:
                info, lv = li
                v = lv + (alpha - 1.0) * (w_ant * info["ants"][q] + w_ahp * info["ahp"][q])
                v = v + (beta - 1.0) * (w_hp * info["hp"][player])
            total += ends * v
        W[nid] = total
        return total

    out = {}
    for e in kids.get(0, []):
        cls = int(e["cls"])
        ch = e.get("child")
        n = int(e.get("n") or 0)
        if ch is None or n <= 0:
            continue
        qnew = w_of(int(ch)) / n
        # 沿贪婪子树路径看能不能走到闪电边
        cur = int(ch)
        light = False
        guard = 0
        while guard < 32:
            guard += 1
            subs = [x for x in kids.get(cur, []) if int(x.get("n") or 0) > 0]
            if not subs:
                break
            best = max(subs, key=lambda x: (float(x.get("w") or 0) / max(1, int(x.get("n") or 1))))
            if LIGHT_OP in [int(y[0]) for y in (best.get("op") or [])]:
                light = True
                break
            if best.get("child") is None:
                break
            cur = int(best["child"])
        out[cls] = (qnew, n, [int(x[0]) for x in (e.get("op") or [])], light)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="training_history/logs/_salvage_dump")
    ap.add_argument("--weights", default="training_history/logs/_ant_value.json")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    dp = Path(a.dump)
    dp = dp if dp.is_absolute() else (REPO / dp)
    wp = Path(a.weights)
    wp = wp if wp.is_absolute() else (REPO / wp)
    W = json.loads(wp.read_text(encoding="utf-8"))["weights"]
    w_ant, w_ahp = float(W["d_ants"]), float(W["d_ahp"])
    w_hp = float(W.get("hp", 0.0))
    print(f"[weights] w_dAnts={w_ant:+.5f}/只  w_dAhp={w_ahp:+.6f}/点  (from {wp.name})")

    files = sorted(dp.glob("*.jsonl")) if dp.is_dir() else [dp]
    decs = []
    for f in files:
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") != "decision":
                continue
            tree = None
            for c in (d.get("cands") or []):
                if c.get("tree"):
                    tree = c["tree"]
                    break
            if not tree:
                continue
            decs.append((d, tree))
    print(f"[dump] {len(decs)} 个决策")
    if not decs:
        return 1

    # 基线：α=1 时 argmax 是否等于记录的 chosen_index（健全性检查）
    same0 = 0
    for (d, tree) in decs:
        res = rescore(tree, int(d.get("player", 0)), 1.0, w_ant, w_ahp)
        if res:
            best = max(res.items(), key=lambda kv: kv[1][0])[0]
            same0 += int(best == int(d.get("chosen_index", -1)))
    print(f"[sanity] α=1 时 argmax(Q') == 原始 chosen_index：{same0}/{len(decs)} "
          f"({100.0*same0/len(decs):.0f}%)")

    print(f"\n===== re-score 后 argmax 的变化（α 只放大敌蚁；β 放大我方基地血）=====")
    print(f"  {'α':>5}{'β':>5}{'改变选择':>10}{'改选拆塔':>10}{'改选拆塔→闪电':>15}"
          f"{'新选中有闪电路径':>18}")
    rows = {}
    combos = [(x, 1.0) for x in ALPHAS] + [(2.0, 2.0), (2.5, 2.0), (2.0, 3.0)]
    for (alpha, beta) in combos:
        n_chg = n_down = n_downlight = n_light = 0
        for (d, tree) in decs:
            res = rescore(tree, int(d.get("player", 0)), alpha, w_ant, w_ahp, beta, w_hp)
            if not res:
                continue
            best = max(res.items(), key=lambda kv: kv[1][0])[0]
            q, n, ops, light = res[best]
            if best != int(d.get("chosen_index", -1)):
                n_chg += 1
            if DOWN_OP in ops:
                n_down += 1
                if light:
                    n_downlight += 1
            if light:
                n_light += 1
        rows[f"a{alpha}_b{beta}"] = dict(changed=n_chg, down=n_down,
                                          down_light=n_downlight, light=n_light,
                                          total=len(decs))
        print(f"  {alpha:>5.1f}{beta:>5.1f}{n_chg:>10}{n_down:>10}"
              f"{n_downlight:>15}{n_light:>18}")

    # A−B / A−C 的 re-score 差（线性，用来和 §2 的 α 扫描对上）
    print("\n===== A−B / A−C 的 re-score 差（叶子层面，线性）=====")
    print(f"  {'α':>5}{'A−B':>12}{'A−C':>12}")
    for alpha in (1.0, 2.0, 3.0, 3.7):
        dl = json.loads(wp.read_text(encoding="utf-8"))["feat_deltas"]
        ab = sum(float(W.get(k, 0.0)) * v for k, v in dl["A-B"].items())
        ac = sum(float(W.get(k, 0.0)) * v for k, v in dl["A-C"].items())
        d_ab = (alpha - 1.0) * (w_ant * dl["A-B"]["d_ants"] + w_ahp * dl["A-B"]["d_ahp"])
        d_ac = (alpha - 1.0) * (w_ant * dl["A-C"]["d_ants"] + w_ahp * dl["A-C"]["d_ahp"])
        print(f"  {alpha:>5.1f}{ab + d_ab:>+12.4f}{ac + d_ac:>+12.4f}")

    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        jp.write_text(json.dumps({str(k): v for k, v in rows.items()},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[json] -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
