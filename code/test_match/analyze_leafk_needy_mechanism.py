"""为什么"手调蚂蚁价值"没用？—— 在**真实搜索树**上逐决策量"门槛"与"K 的增量"（2026-11-08）。

输入：`AZAI_SPARSE_UCB_DUMP=1` + `TREES=1` + 每节点 state 摘要的 per-decision 树 dump
（`match_results/leaf_ant_hp_k_vs_incumbent_ab_20261107/g{1,2}_*/dump_{a,b}`）。

对每个 **needy 决策**（`cd_light[我方]==0 ∧ coins[我方]<90`）：

1. **门槛**：`Q_best(非拆塔) − Q_best(拆塔)`（V 单位）。>0 表示拆塔候选输多少。
   （Q 取树根上各候选边的 `W/N`；拆塔 = bundle 含 `op_type 13`。）
2. **K 的增量**：对每个候选，按"叶子被访问次数"加权平均 `K_ANT·Δ蚁 + K_HP·Δ血`
   （Δ 从**我方视角**：我方蚁−敌方蚁、我方基地血−敌方基地血），得到 `lift(c)`；
   真正影响 argmax 的是**相对量** `lift(best拆塔) − lift(best非拆塔)`。
3. **会不会翻**：`lift_diff > 门槛` ⇒ 这一档 K 能把 argmax 翻成拆塔。
   ⇒ 对每个 K 档直接给出"预测翻转率"，与实测（K 臂 dump 里 argmax 真的是拆塔的比例）对比。
4. 另外报："拆塔→闪电"（拆塔候选且其子树贪婪路径出现 `op_type 21`）的比例与门槛。

用法：
    python code/test_match/analyze_leafk_needy_mechanism.py \
        --dumps match_results/leaf_ant_hp_k_vs_incumbent_ab_20261107/g1_k005_015/dump_a \
                match_results/leaf_ant_hp_k_vs_incumbent_ab_20261107/g1_k005_015/dump_b
"""
from __future__ import annotations

import argparse
import json
import statistics as STATS
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOWN, LIGHT, BUILD = 13, 21, 11


def _pick(d, *ks):
    for k in ks:
        if k in d:
            return d[k]
    return None


def scan(path: Path):
    """→ list of per-needy-decision dict。"""
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    out = []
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
            rs = d.get("root_state") or {}
            p = int(d.get("player", -1))
            if p not in (0, 1):
                continue
            cd = _pick(rs, "cd_light") or [0, 0]
            coins = _pick(rs, "coins") or [0, 0]
            if int(cd[p]) != 0 or int(coins[p]) >= 90:
                continue          # 只要 needy
            tree = None
            for c in (d.get("cands") or []):
                if c.get("tree"):
                    tree = c["tree"]
                    break
            if not tree:
                continue
            nodes = {int(n["id"]): n for n in (tree.get("nodes") or [])}
            in_edge = {}
            for e in (tree.get("edges") or []):
                ch = e.get("child")
                if ch is not None:
                    in_edge[int(ch)] = e
            leaf_info = {}
            for lf in (tree.get("leaves") or []):
                inf = lf.get("info") or {}
                lv = lf.get("leaf_v")
                if lv is None or not inf:
                    continue
                ants = _pick(inf, "ants")
                ahp = _pick(inf, "ahp", "ant_hp")
                hp = _pick(inf, "hp", "base_hp")
                if ants is None or hp is None:
                    continue
                leaf_info[int(lf["node"])] = (float(lv), ants, hp)

            # ends 权重：每个节点"迭代在此结束"的次数
            kids = {}
            for e in (tree.get("edges") or []):
                kids.setdefault(int(e["parent"]), []).append(e)
            ends = {}
            for nid, nd in nodes.items():
                cn = sum(int(e.get("n") or 0) for e in kids.get(nid, []))
                ends[nid] = int(nd.get("n") or 0) - cn

            # 每个叶子的 root 候选 + 权重
            per_cand = {}     # cls -> list of (weight, leaf_v, delta_ants, delta_hp)
            for nid, (lv, ants, hp) in leaf_info.items():
                w = ends.get(nid, 0)
                if w <= 0:
                    continue
                cur, path = nid, []
                guard = 0
                while cur in in_edge and guard < 64:
                    e = in_edge[cur]
                    path.append(e)
                    cur = int(e["parent"])
                    guard += 1
                if cur != 0 or not path:
                    continue
                cls = int(path[-1]["cls"])
                q = 1 - p
                per_cand.setdefault(cls, []).append(
                    (w, lv, float(ants[p] - ants[q]), float(hp[p] - hp[q])))

            cand = {}
            for e in kids.get(0, []):
                cls = int(e["cls"])
                n = int(e.get("n") or 0)
                if n <= 0:
                    continue
                ops = [int(x[0]) for x in (e.get("op") or [])]
                # 贪婪子树里有没有闪电边
                light = False
                cur = int(e["child"]) if e.get("child") is not None else None
                guard = 0
                while cur is not None and guard < 32:
                    guard += 1
                    subs = [x for x in kids.get(cur, []) if int(x.get("n") or 0) > 0]
                    if not subs:
                        break
                    best = max(subs, key=lambda x: float(x.get("w") or 0) / max(1, int(x.get("n") or 1)))
                    if LIGHT in [int(y[0]) for y in (best.get("op") or [])]:
                        light = True
                        break
                    cur = int(best["child"]) if best.get("child") is not None else None
                qv = float(e.get("w") or 0) / n
                leaves = per_cand.get(cls, [])
                tot = sum(x[0] for x in leaves) or 1
                m_da = sum(x[0] * x[2] for x in leaves) / tot
                m_dh = sum(x[0] * x[3] for x in leaves) / tot
                cand[cls] = dict(q=qv, n=n, ops=ops, light=light,
                                 m_da=m_da, m_dh=m_dh, nleaf=len(leaves))
            if not cand:
                continue
            downs = {c: v for c, v in cand.items() if DOWN in v["ops"]}
            nondowns = {c: v for c, v in cand.items() if DOWN not in v["ops"]}
            if not downs or not nondowns:
                continue
            bd = max(downs, key=lambda c: downs[c]["q"])
            bn = max(nondowns, key=lambda c: nondowns[c]["q"])
            ch = int(d.get("chosen_index", -1))
            chd = cand.get(ch)
            out.append(dict(
                round=int(d.get("round", -1)), player=p,
                coins=int(coins[p]),
                chosen=ch,
                chosen_ops=(chd["ops"] if chd else []),
                chosen_light=bool(chd["light"]) if chd else False,
                n_cand=len(cand),
                q_down=downs[bd]["q"], q_nondown=nondowns[bn]["q"],
                m_da_down=downs[bd]["m_da"], m_dh_down=downs[bd]["m_dh"],
                m_da_non=nondowns[bn]["m_da"], m_dh_non=nondowns[bn]["m_dh"],
                down_light=bool(downs[bd]["light"]),
                non_ops=nondowns[bn]["ops"],
                down_ops=downs[bd]["ops"],
            ))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--k1", default="0.005,0.015")
    ap.add_argument("--k2", default="0.008,0.02")
    a = ap.parse_args()
    labels = a.labels or [Path(p).parent.name + "/" + Path(p).name for p in a.dumps]
    k1 = [float(x) for x in a.k1.split(",")]
    k2 = [float(x) for x in a.k2.split(",")]

    rows = {}
    for lab, p in zip(labels, a.dumps):
        pp = Path(p)
        pp = pp if pp.is_absolute() else (REPO / pp)
        r = scan(pp)
        rows[lab] = r
        print(f"[dump] {lab}: {len(r)} 个 needy 决策（有拆塔+非拆塔候选）")

    print("\n===== 每个 dump：**实测 argmax 选了什么**（在 needy 决策里）=====")
    print(f"{'dump':<26}{'n':>6}{'选拆塔':>8}{'选拆塔→闪电':>12}"
          f"{'选建塔':>8}{'选HOLD':>8}{'选其它':>8}")
    for lab, r in rows.items():
        n = max(1, len(r))
        sel_down = sum(1 for x in r if DOWN in x["chosen_ops"])
        sel_dl = sum(1 for x in r if DOWN in x["chosen_ops"] and x["chosen_light"])
        sel_build = sum(1 for x in r if BUILD in x["chosen_ops"])
        sel_hold = sum(1 for x in r if not x["chosen_ops"])
        sel_other = len(r) - sel_down - sum(
            1 for x in r if not (DOWN in x["chosen_ops"]) and BUILD in x["chosen_ops"] and not x["chosen_ops"] is False)
        print(f"{lab:<26}{len(r):>6}{sel_down:>8}{sel_dl:>12}"
              f"{sel_build:>8}{sel_hold:>8}{len(r) - sel_down - sel_build - sel_hold:>8}")
        del sel_other

    print("\n===== '拆塔候选'有没有赢（Q 比较，精确：argmax 必在 best拆塔/best非拆塔 之间）=====")
    print(f"{'dump':<26}{'拆塔赢占比':>11}{'其中→闪电':>10}{'门槛中位':>10}")
    for lab, r in rows.items():
        n = max(1, len(r))
        win = sum(1 for x in r if x["q_down"] >= x["q_nondown"])
        winl = sum(1 for x in r if x["q_down"] >= x["q_nondown"] and x["down_light"])
        gap = STATS.median([x["q_nondown"] - x["q_down"] for x in r]) if r else float("nan")
        print(f"{lab:<26}{100.0*win/n:>10.1f}%{100.0*winl/n:>9.1f}%{gap:>+10.4f}")

    print("\n===== 门槛 & K 的增量（用每个 dump 自己的树，K 增量按叶子上重算）=====")
    print(f"{'dump':<26}{'门槛中位':>10}{'门槛<0占比':>11}"
          f"{'K1Δ中位':>10}{'K1翻盘率':>10}{'K2Δ中位':>10}{'K2翻盘率':>10}")
    for lab, r in rows.items():
        gaps, d1s, d2s = [], [], []
        for x in r:
            gap = x["q_nondown"] - x["q_down"]
            gaps.append(gap)
            d1 = ((k1[0] * x["m_da_down"] + k1[1] * x["m_dh_down"])
                  - (k1[0] * x["m_da_non"] + k1[1] * x["m_dh_non"]))
            d2 = ((k2[0] * x["m_da_down"] + k2[1] * x["m_dh_down"])
                  - (k2[0] * x["m_da_non"] + k2[1] * x["m_dh_non"]))
            d1s.append(d1)
            d2s.append(d2)
        n = len(gaps)
        if not n:
            continue
        flip1 = sum(1 for g, d in zip(gaps, d1s) if d > g)
        flip2 = sum(1 for g, d in zip(gaps, d2s) if d > g)
        print(f"{lab:<26}{STATS.median(gaps):>+10.4f}"
              f"{100.0*sum(1 for g in gaps if g < 0)/n:>10.1f}%"
              f"{STATS.median(d1s):>+10.4f}{100.0*flip1/n:>9.1f}%"
              f"{STATS.median(d2s):>+10.4f}{100.0*flip2/n:>9.1f}%")

    print("\n注：'翻盘率' = 该档 K 让 `lift(拆塔) − lift(非拆塔)` 超过当前门槛的决策比例；")
    print("    '门槛中位' > 0 表示拆塔候选平均落后多少 V；'门槛<0占比' = 拆塔本来就赢的比例。")

    print("\n===== K 的 lift 拆开看：为什么方向是负的 =====")
    print(f"{'dump':<26}{'Δ蚁(拆−非)':>12}{'Δ血(拆−非)':>12}"
          f"{'K1蚂蚁部分':>11}{'K1血部分':>10}{'K1合计':>9}")
    for lab, r in rows.items():
        if not r:
            continue
        d_ant = [x["m_da_down"] - x["m_da_non"] for x in r]
        d_hp = [x["m_dh_down"] - x["m_dh_non"] for x in r]
        a1 = [k1[0] * v for v in d_ant]
        h1 = [k1[1] * v for v in d_hp]
        print(f"{lab:<26}{STATS.median(d_ant):>+12.3f}{STATS.median(d_hp):>+12.3f}"
              f"{STATS.median(a1):>+11.4f}{STATS.median(h1):>+10.4f}"
              f"{STATS.median(a1) + STATS.median(h1):>+9.4f}")
    print("  （正 = 拆塔候选的叶子比非拆塔候选**更**值钱；负 = K 反而在惩罚拆塔）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
