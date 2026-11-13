"""从 `sparse_ucb` dump 里抽 **根→叶子的动作路径**（"搜索计划"，方案 §2 B8 的落地口径）。

背景：`AZAI_SPARSE_UCB_DUMP=1` 的 dump（`cands[].tree`）里树是**完整**的：每个节点有
`state_summary`（局面摘要），每条边有 `cls`（**24 类动作空间**的下标）+ `op`（真实 op 三元组）
+ `n/w/q`（访问数/累计值/Q），每个被当叶子评估过的节点有 `leaf_v`（+ `info` 局面快照）。
⇒ "搜索计划"= 从根（决策点）沿边走到某个末端节点的那条动作序列 + 该末端的值。

本脚本**只读** dump，不改任何东西。

## 口径（与 `docs/collect_v3_full_runner_20261113.md` §4 一致）

* **per-decision 形态**（`AZAI_SPARSE_UCB_PERDECISION=1`，本批采集用的就是这个）：
  树只有一棵，**根的第 1 层 = 候选**（根上每条边的 `op` 是**整个候选 bundle**，`cls` 是候选下标，
  不是动作类）。默认只抽**中选候选**那条子树（`--candidate chosen`），带 `--candidate all` 可全要。
* 第 2 层起才是**类动作**（`cls` ∈ 0..23 = 24 类动作空间；`op` = 该类这次采样定的具体落点）。
* 一条路径的终点 = 该节点**没有已展开的子节点**（不是"有 leaf_v"：树的每个节点首次被访问时都会
  被当叶子估一次值，所以 `leaf_v != null` 的节点照样可能有子树 —— 这条曾经把路径全截在深度 1）。
* `paths[].weak_n` = 这条路径上**最弱一环的访问数**（= 该分支被真正采样的次数；用来区分主干/噪声枝）。
* `paths[].leaf_v` = 终点节点的值（`null` = 该节点没被当叶子估过 = 只被"边"访问过）。

用法（git-bash）：

    PY=D:/anaconda3/envs/pytorch-gpu/python.exe

    # ⓪ 先看摘要（不写文件）
    $PY code/test_match/extract_action_paths.py --dump <dump 文件或目录> --pick 5 --summary

    # ① 均匀抽 200 个决策点（每个决策最多 20 条路径）
    $PY code/test_match/extract_action_paths.py --dump training_history/collect_v3_full/dump \\
        --pick 200 --max-paths 20 --out training_history/collect_v3_full/paths_sample.jsonl

    # ② 只挑"能放闪电"的决策（root_state.can_light=1）
    $PY ... --require-can-light 1 --pick 50 --out .../paths_light.jsonl

    # ③ 只挑中选候选里含闪电(类 17)/建塔(类 0) 的决策
    $PY ... --require-class 17 --pick 50 --out .../paths_light_chosen.jsonl
    $PY ... --require-class 0  --pick 50 --out .../paths_build.jsonl

    # ④ 只挑深局（round>=120）
    $PY ... --round-min 120 --pick 50 --out .../paths_deep.jsonl

    # ⑤ 想看**全部候选**的子树（默认只有中选的）
    $PY ... --candidate all --max-paths 6 --pick 20 --out .../paths_allcand.jsonl

⚠️ 备选方案（方案 §1 "动作路径采样"的另一条路）：单独小规模采 ~10 局 `AZAI_SPARSE_UCB_DUMP_CANDS=all`
  再抽 200 个决策点 —— 好处是**每个**候选都有整棵树（默认 `chosen` 时其实各候选子树也都在 payload 里，
  只是 dump 的 `cands[]` 记录只有中选那条挂了 tree）；代价是再花 ~10 局机时。见文档 §4 的 TODO。
"""
from __future__ import annotations

import argparse
import glob
import json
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

# 24 类动作空间（`my_ai/decoder.py: CHANNEL_TO_TOWER_TYPE` / `CHANNEL_TO_SUPER_WEAPON`）
CLASS_NAME = {
    0: "BUILD_BASIC", 1: "UP_HEAVY", 2: "UP_HEAVY+", 3: "UP_ICE", 4: "UP_BEWITCH",
    5: "UP_QUICK", 6: "UP_QUICK+", 7: "UP_DOUBLE", 8: "UP_SNIPER", 9: "UP_MORTAR",
    10: "UP_MORTAR+", 11: "UP_PULSE", 12: "UP_MISSILE", 13: "UP_PRODUCER_FAST",
    14: "UP_SIEGE", 15: "UP_MEDIC", 16: "DOWNGRADE", 17: "LIGHTNING", 18: "EMP",
    19: "DEFLECTOR", 20: "EVASION", 21: "UP_SPEED", 22: "UP_ANT_HP", 23: "HOLD",
}
# bundle 里 op 的**真实 operation type**（不是 24 类空间的下标）
OP_NAME = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHTNING", 22: "EMP",
           23: "DEFLECTOR", 24: "EVASION", 25: "UP_SPEED", 26: "UP_ANT_HP"}


def dump_files(raw: str) -> list[Path]:
    p = Path(raw)
    if not p.is_absolute():
        p = REPO / p
    if p.is_dir():
        return sorted(Path(f) for f in glob.glob(str(p / "*.jsonl")))
    return [p] if p.exists() else []


def iter_decisions(paths: list[Path]):
    """流式产出 `(文件名, 行号, decision 记录)`（只产出**带树**的 kind=decision 行）。"""
    for fp in paths:
        with open(fp, "r", encoding="utf-8", errors="replace") as fh:
            for ln, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("kind") != "decision":
                    continue
                yield fp.name, ln, obj


def tree_of(rec: dict):
    """取这一行里**带树**的那个候选记录（`DUMP_CANDS=chosen` ⇒ 通常正好一个）。"""
    for c in (rec.get("cands") or ()):
        tr = c.get("tree")
        if tr and tr.get("nodes"):
            return c, tr
    return None, None


def _step(e: dict) -> dict:
    return {"cls": int(e["cls"]),
            "name": CLASS_NAME.get(int(e["cls"]), str(e["cls"])),
            "op": e.get("op") or [],
            "n": int(e.get("n", 0)), "w": e.get("w"), "q": e.get("q")}


def _pv_path(nodes: dict, kids: dict, start: int, *, prefix: list, max_depth: int) -> dict | None:
    """**主变例**（principal variation）：每层都走访问数最大的已展开子边 ⇒ 一条"搜索的主干计划"。"""
    steps = list(prefix)
    nid = int(start)
    while True:
        node = nodes.get(nid)
        if node is None:
            return None
        ch = [e for e in kids.get(nid, ()) if e.get("child") is not None]
        if not ch or len(steps) >= max_depth:
            if not steps:
                return None
            ns = [int(s["n"]) for s in steps]
            return {"steps": steps, "weak_n": min(ns), "top_n": max(ns),
                    "depth": len(steps), "leaf_v": node.get("leaf_v"),
                    "ply": node.get("ply"), "rounds_done": node.get("rounds_done"),
                    "node_n": int(node.get("n", 0)), "node_q": node.get("q"),
                    "leaf_s": node.get("s")}
        e = max(ch, key=lambda x: (int(x.get("n", 0)), -int(x["cls"])))
        steps = steps + [_step(e)]
        nid = int(e["child"])


def _walk(nodes: dict, kids: dict, start: int, *, prefix: list, prefix_weak: int,
          max_paths: int, max_depth: int, min_path_n: int) -> list[dict]:
    """从 `start` 往下 DFS，产出所有"到末端"的路径（粗枝优先，最多 max_paths 条）。"""
    out: list[dict] = []
    stack: list[tuple[int, list[dict], int]] = [(start, list(prefix), prefix_weak)]
    guard = 0
    while stack and guard < 200000:
        guard += 1
        nid, steps, weak = stack.pop()
        node = nodes.get(nid)
        if node is None:
            continue
        ch = [e for e in kids.get(nid, ()) if e.get("child") is not None]
        if (not ch) or len(steps) >= max_depth:
            # 末端：没有已展开的子节点（或到深度上限）
            if steps and weak >= min_path_n:
                ns = [int(s["n"]) for s in steps]
                out.append({"steps": steps, "weak_n": int(weak), "top_n": max(ns),
                            "depth": len(steps),
                            "leaf_v": node.get("leaf_v"),
                            "ply": node.get("ply"),
                            "rounds_done": node.get("rounds_done"),
                            "node_n": int(node.get("n", 0)),
                            "node_q": node.get("q"),
                            "leaf_s": node.get("s")})
            continue
        for e in ch:
            stack.append((int(e["child"]), steps + [_step(e)],
                          min(weak, int(e.get("n", 0)))))
    out.sort(key=lambda d: (-d["top_n"], -d["weak_n"], d["depth"]))
    return out[:max_paths]


def extract_paths(tree: dict, *, perdecision: bool, chosen_index: int,
                  candidate: str = "chosen", max_paths: int = 20, max_depth: int = 8,
                  min_path_n: int = 1) -> tuple[list[dict], dict | None]:
    """把一棵 dump 树展开成若干条路径；每条路径带 `cand_index` / `cand_bundle`。

    返回 `(paths, pv)`：`paths` = 到末端的路径（按 top_n 排序，最多 max_paths 条），
    `pv` = **主变例**（每层走访问数最大的子边的那一条，最像"搜索认定的主线"）。
    """
    nodes = {int(n["id"]): n for n in (tree.get("nodes") or ())}
    kids: dict[int, list[dict]] = {}
    for e in (tree.get("edges") or ()):
        kids.setdefault(int(e["parent"]), []).append(e)
    for v in kids.values():
        v.sort(key=lambda e: (-int(e.get("n", 0)), int(e["cls"])))
    if 0 not in nodes:
        return [], None

    root_edges = list(kids.get(0, ()))

    if not perdecision:
        # per-candidate：根就是局面节点，第 1 层起是类动作
        pts = _walk(nodes, kids, 0, prefix=[], prefix_weak=10 ** 9, max_paths=max_paths,
                    max_depth=max_depth, min_path_n=min_path_n)
        return pts, _pv_path(nodes, kids, 0, prefix=[], max_depth=max_depth)

    # per-decision：根的第 1 层 = 候选
    want = str(candidate).strip().lower()
    paths: list[dict] = []
    pv = None
    for e in root_edges:
        ci = int(e["cls"])
        if want == "chosen" and ci != int(chosen_index):
            continue
        if want not in ("all", "chosen") and want != str(ci):
            continue
        head = {"cls": ci, "name": f"cand#{ci}", "op": e.get("op") or [],
                "n": int(e.get("n", 0)), "w": e.get("w"), "q": e.get("q")}
        cid = e.get("child")
        if cid is None:
            continue          # 该候选一次都没被展开（per-decision 首采会展开全部，罕见）
        sub = _walk(nodes, kids, int(cid), prefix=[head], prefix_weak=int(e.get("n", 0)),
                    max_paths=max_paths, max_depth=max_depth, min_path_n=min_path_n)
        for p in sub:
            p["cand_index"] = ci
            p["cand_bundle"] = e.get("op") or []
        paths.extend(sub)
        if pv is None:
            pv = _pv_path(nodes, kids, int(cid), prefix=[head], max_depth=max_depth)
            if pv is not None:
                pv["cand_index"] = ci
                pv["cand_bundle"] = e.get("op") or []
    paths.sort(key=lambda d: (-d["top_n"], -d["weak_n"], d["depth"]))
    return paths[:max_paths], pv


def keep_decision(rec: dict, cand: dict, *, round_min: int, require_can_light: int,
                  require_class: list[int], min_chosen_n: int) -> bool:
    if int(rec.get("round", -1)) < int(round_min):
        return False
    rs = rec.get("root_state") or {}
    if require_can_light == 1 and not rs.get("can_light"):
        return False
    if require_can_light == 0 and rs.get("can_light"):
        return False
    if require_class:
        cap = set(int(x[0]) for x in (cand.get("bundle") or ()))
        chs = set(int(x) for x in (cand.get("classes") or ()))
        if not ((cap | chs) & set(require_class)):
            return False
    if min_chosen_n > 0 and int(cand.get("n_visits") or 0) < min_chosen_n:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="从 sparse_ucb dump 抽根→叶子的动作路径（搜索计划）")
    ap.add_argument("--dump", required=True, help="dump 文件或目录（目录 ⇒ 取 *.jsonl）")
    ap.add_argument("--out", default="", help="输出 JSONL 路径（配 --summary 时只打印）")
    ap.add_argument("--pick", type=int, default=200, help="最多落多少个决策点")
    ap.add_argument("--stride", type=int, default=1,
                    help="每 stride 个**通过过滤**的决策取 1 个（>1 = 更稀疏的均匀抽样）")
    ap.add_argument("--candidate", default="chosen",
                    help="per-decision 形态取哪些候选的子树：chosen（默认）| all | 候选下标")
    ap.add_argument("--max-paths", type=int, default=20, help="每个决策最多落几条路径")
    ap.add_argument("--max-depth", type=int, default=8, help="路径最大步数（8 = AZAI_FLAT_HORIZON/2）")
    ap.add_argument("--min-path-n", type=int, default=1, help="路径最弱一环的最小访问数（剪噪声枝）")
    ap.add_argument("--round-min", type=int, default=0)
    ap.add_argument("--require-can-light", type=int, default=-1,
                    help="1 = 只要 root_state.can_light=1；0 = 只要 =0；-1（默认）= 不管")
    ap.add_argument("--require-class", type=str, default="",
                    help="只要中选候选含这些**动作类**（24 类空间：17=闪电、0=建塔；逗号分隔）")
    ap.add_argument("--min-chosen-n", type=int, default=0,
                    help="只要中选候选的访问数 >= 这个值（滤掉'几乎没搜'的决策）")
    ap.add_argument("--summary", action="store_true", help="只打摘要（不写 out）")
    args = ap.parse_args()

    files = dump_files(args.dump)
    if not files:
        raise SystemExit(f"--dump {args.dump!r} 找不到文件")
    req_cls = ([int(x) for x in args.require_class.replace(",", " ").split()]
               if args.require_class.strip() else [])

    seen = kept = rows = n_paths = 0
    out_fh = None
    if args.out and not args.summary:
        op = Path(args.out)
        if not op.is_absolute():
            op = REPO / op
        op.parent.mkdir(parents=True, exist_ok=True)
        out_fh = open(op, "w", encoding="utf-8")
        print(f"[paths] 写出 -> {op}")

    for fname, ln, rec in iter_decisions(files):
        cand, tree = tree_of(rec)
        if tree is None:
            continue
        seen += 1
        if not keep_decision(rec, cand, round_min=args.round_min,
                             require_can_light=args.require_can_light,
                             require_class=req_cls, min_chosen_n=args.min_chosen_n):
            continue
        kept += 1
        if args.stride > 1 and (kept % args.stride) != 0:
            continue
        if rows >= args.pick:
            continue
        chosen_index = int(rec.get("chosen_index", cand.get("cand_index", 0)))
        # per-decision 的判据：一棵树覆盖全部候选（total 迭代 = 候选数 × 每候选迭代）
        perdec = (int(rec.get("n_iters_total", 0)) > int(rec.get("n_iters", 0))
                  or len(rec.get("cands") or ()) > 1)
        paths, pv = extract_paths(tree, perdecision=perdec, chosen_index=chosen_index,
                                  candidate=args.candidate, max_paths=args.max_paths,
                                  max_depth=args.max_depth, min_path_n=args.min_path_n)
        row = {"file": fname, "line": ln,
               "decision": int(rec.get("decision", -1)),
               "round": int(rec.get("round", -1)),
               "player": int(rec.get("player", -1)),
               "perdecision": bool(perdec),
               "n_iters": int(rec.get("n_iters", 0)),
               "n_iters_total": int(rec.get("n_iters_total", 0)),
               "chosen_index": chosen_index,
               "root_state": rec.get("root_state"),
               "cand": {"index": int(cand.get("cand_index", -1)),
                        "bundle": cand.get("bundle") or [],
                        "bundle_ops": [OP_NAME.get(int(x[0]), str(x[0]))
                                       for x in (cand.get("bundle") or ())],
                        "classes": cand.get("classes") or [],
                        "score": cand.get("score"),
                        "n_visits": cand.get("n_visits"),
                        "root_n": cand.get("root_n"),
                        "leaf_n": cand.get("leaf_n"),
                        "leaf_mean": cand.get("leaf_mean"),
                        "leaf_std": cand.get("leaf_std")},
               "tree_nodes": len(tree.get("nodes") or ()),
               "tree_leaves": len(tree.get("leaves") or ()),
               "n_paths": len(paths),
               "pv": pv,
               "paths": paths}
        rows += 1
        n_paths += len(paths)
        if out_fh is not None:
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if args.summary:
            _pv = ("" if not pv else
                   " | PV=" + "→".join(f"{s['name']}(n{s['n']})" for s in pv["steps"]))
            print(f"[paths] {fname}:{ln} round={row['round']} p{row['player']} "
                  f"cand#{row['cand']['index']}{row['cand']['classes']} "
                  f"tree={row['tree_nodes']}节点 → {len(paths)} 条末端路径{_pv}")

    if out_fh is not None:
        out_fh.close()
    print(f"[paths] 扫到 {seen} 个带树的决策，过滤后 {kept} 个，落 {rows} 个决策 / {n_paths} 条路径"
          + ("" if not args.out or args.summary else f" -> {args.out}"))


if __name__ == "__main__":
    main()
