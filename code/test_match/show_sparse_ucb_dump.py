"""把一个 `sparse_ucb` dump（JSONL）读成人看的表（2026-11-07）。

用途：A/B 落地后**不写新脚本**就能查"某个决策点上闪电 vs 建塔在树里怎么记的"。

打印内容（每个 `kind=decision` 行）：
  · round / player / `root_state`（coins / cd / 塔数 / 蚂蚁数 / 能不能放闪电）；
  · 选中的候选（bundle + score）；
  · 每个被 dump 的候选：根子表（类 / op / 先验 P / N / W / **Q**，按 N 降序）+ 叶子 V 分布
    （整体 + 按根类拆的子树均值，可与该边的 Q 对照）。

用法：
    python code/test_match/show_sparse_ucb_dump.py --path <dump.jsonl>            # 每行都打
    python code/test_match/show_sparse_ucb_dump.py --path <dir> --limit 3         # 目录里取前 N 个文件
    python code/test_match/show_sparse_ucb_dump.py --path <dump.jsonl> --light     # 只看能放闪电的决策
    python code/test_match/show_sparse_ucb_dump.py --path <dump.jsonl> --round 155 # 只看某回合
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

CLS_NAME = {0: "建塔", 16: "降级", 17: "闪电", 18: "EMP", 19: "偏转", 20: "闪避",
            21: "升产速", 22: "升产蚁", 23: "HOLD"}


def _leaf_stats(vals: list[float]) -> str:
    if not vals:
        return "—"
    import statistics as st
    return (f"n={len(vals)} mean={st.mean(vals):+.4f} "
            f"min={min(vals):+.4f} max={max(vals):+.4f} "
            f"std={st.pstdev(vals) if len(vals) > 1 else 0.0:.4f}")


def show_decision(d: dict, *, show_leaves: bool = True) -> None:
    rs = d.get("root_state") or {}
    print(f"\n=== round={d.get('round')} player={d.get('player')} "
          f"decision={d.get('decision')} n_iters={d.get('n_iters')} "
          f"chosen_index={d.get('chosen_index')}")
    print(f"    root_state: coins={rs.get('coins')} cd_light={rs.get('cd_light')} "
          f"towers={rs.get('n_towers')} ants={rs.get('n_ants')} hp={rs.get('base_hp')} "
          f"can_light={rs.get('can_light')}")
    for c in d.get("cands") or []:
        tag = "HOLD候选" if not c.get("bundle") else f"候选{c['bundle']}"
        print(f"\n  ── {tag} {'【选中】' if c.get('chosen') else ''} "
              f"score={c.get('score'):+.6f} root_n={c.get('root_n')} "
              f"节点={c.get('n_nodes')} 叶子={c.get('n_leaves')} 回合推进={c.get('n_advances')} "
              f"非法op={c.get('n_illegal')}")
        rc = c.get("root_children") or []
        if rc:
            print(f"     {'类':<10}{'P':>8}{'N':>6}{'W':>11}{'Q=W/N':>11}  op")
            for ch in sorted(rc, key=lambda x: -x["n"]):
                nm = CLS_NAME.get(ch["cls"], f"类{ch['cls']}")
                op = ch.get("op")
                ops = "（未展开）" if op is None else (str(op) if op else "（HOLD）")
                q = ch.get("q")
                print(f"     {nm + '/' + str(ch['cls']):<10}{ch['prior']:>8.4f}{ch['n']:>6}"
                      f"{ch['w']:>+11.4f}{(q if q is not None else float('nan')):>+11.4f}  {ops}")
        if not show_leaves:
            continue
        tr = c.get("tree") or {}
        lv = [x["leaf_v"] for x in (tr.get("leaves") or [])]
        if lv:
            print(f"     叶子 V：{_leaf_stats(lv)}")
        nodes = {x["id"]: x for x in (tr.get("nodes") or [])}
        by_root: dict = {}
        for x in (tr.get("leaves") or []):
            cur, guard = x["node"], 0
            while cur is not None and nodes.get(cur, {}).get("parent") not in (0, -1) and guard < 64:
                cur = nodes[cur]["parent"]
                guard += 1
            if cur is None or cur not in nodes:
                continue
            by_root.setdefault(nodes[cur].get("in_cls"), []).append(x["leaf_v"])
        for k in sorted(by_root, key=lambda z: (z is None, z)):
            nm = CLS_NAME.get(k, f"类{k}")
            print(f"     子树叶子（根类 {nm}/{k}）：{_leaf_stats(by_root[k])}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, help="dump 文件或目录")
    ap.add_argument("--limit", type=int, default=0, help="目录时最多读几个文件（0=全部）")
    ap.add_argument("--max-decisions", type=int, default=0, help="最多打多少个决策（0=全部）")
    ap.add_argument("--round", type=int, default=-1, help="只看该回合")
    ap.add_argument("--light", action="store_true", help="只看 can_light=true 的决策")
    ap.add_argument("--no-leaves", action="store_true", help="不展开叶子 V")
    a = ap.parse_args()

    p = Path(a.path)
    p = p if p.is_absolute() else (REPO / p)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    if a.limit:
        files = files[: a.limit]
    print(f"[dump] {len(files)} 个文件")
    n_dec = 0
    for f in files:
        if not f.is_file():
            print(f"  !! 缺失 {f}")
            continue
        print(f"\n########## {f.name} ##########")
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") == "header":
                cfg = d.get("cfg") or {}
                print(f"[header v={d.get('v')}] rounds={cfg.get('rounds')} "
                      f"c_puct={cfg.get('c_puct')} prior={cfg.get('prior_mode')} "
                      f"leaf={cfg.get('leaf')} dump_cands={cfg.get('dump_cands')}")
                continue
            if d.get("kind") != "decision":
                continue
            rs = d.get("root_state") or {}
            if a.round >= 0 and int(d.get("round", -1)) != a.round:
                continue
            if a.light and not rs.get("can_light"):
                continue
            show_decision(d, show_leaves=not a.no_leaves)
            n_dec += 1
            if a.max_decisions and n_dec >= a.max_decisions:
                print(f"\n[dump] 已打 {n_dec} 个决策（--max-decisions 截断）")
                return 0
    print(f"\n[dump] 共 {n_dec} 个决策")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
