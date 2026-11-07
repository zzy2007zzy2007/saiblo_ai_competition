#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pin 的阶段 1（mc_quiet）在**真实决策点**上的分数审计（2026-11-05）。

问题：pin 为什么能攒到 90 金币（34% 决策 coins≥90）？阶段 1 `pos_pin=mc_quiet` 到底在
按什么打分、HOLD 为什么会赢。

做法：
  1. 把这批对局的 trace **确定性 replay** 回真实局面（与 `arm_salvage_gold.py` 同一条路子，
     divergence=0 才可信）；
  2. 在选中决策点上用**部署配置**（`code/test_match/_us_vs_external.sh:68` 的 BASE）重跑
     pin 的类仲裁 `BundleMCTS(pos_pin="mc_quiet", mc_score="net", mc_horizon=16,
     mc_cells=4, mc_root_only=1, …)`，把 `mc_last_scores`（候选 → 分数）**原样**读出来；
     ⚠️ `iterations=1`：MC 只在**根节点展开**时算一次（`mc_root_only=1`）⇒ 分数与部署逐位
     相同，只省掉 256 次展开（那只影响阶段 2 的位置排序）。
  3. **叶子复算**（复刻 `mc_quiet_choose` 的 `net` 分支）：leaf = 打这一手 →（player==1 再推进
     一回合）→ 安静推进 `horizon` 回合，读 leaf 的 coins / 塔数 / 终局 / V(leaf)。
     复算的 V 必须与 (2) 的 `mc_last_scores` 一致（自检，不一致会报点数）。
  4. **反事实菜单**（关键）：pin 的菜单里"经济候选"只有一个类（`_econ_rank[0]`）的最热 4 格 +
     我方全部塔格。当那个类是**降级(16)** 时，菜单里就**一个建塔候选都没有**。这里补上
     "如果菜单里有建塔候选"会怎样：在 0–15 里挑合法且买得起的最优建塔类、取最热 4 个**空格**，
     用同一套 `net` 分数打分，与 HOLD / 当前赢家比。

用法：
    python -u code/test_match/pin_mc_score_audit.py --max-games 16 --per-game 12 --hsw 0,16,64
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "code" / "cpp_engine",
           REPO / "Ant-Game"):
    sys.path.insert(0, str(_p))

import os  # noqa: E402

try:
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
    os.add_dll_directory(str(REPO / "Ant-Game"))
    os.add_dll_directory(r"C:/mingw64/bin")
except OSError:
    pass

import numpy as np  # noqa: E402

from arm_salvage_gold import NAME_RE, _HEAD, split_sides  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402

PROGRESS = REPO / "training_history" / "progress"
# 部署配置（`code/test_match/_us_vs_external.sh:68` 的 BASE；只列与本审计相关的项）
BASE = dict(AZAI_CKPT="checkpoints/posnet_A_k5_m32.pt", AZAI_ITERS=256, AZAI_DEPTH=4,
            AZAI_SAMPLE_MULT=15, AZAI_MODE="pos-only", AZAI_POSPIN="mc_quiet",
            AZAI_MC_EVERY=1, AZAI_MC_ROOTONLY=1, AZAI_MC_CELLS=4, AZAI_SKIP1=1,
            AZAI_TCLASS=0.5, AZAI_TPOS=1.0, AZAI_TEMP=1e-6, AZAI_POSPRIOR="off",
            AZAI_SEARCH="flat", AZAI_MC_HORIZON=16, AZAI_MC_SCORE="net",
            AZAI_MC_NET_SAMPLES=4, AZAI_FLAT_BATCH=32, AZAI_FLAT_HORIZON=16,
            AZAI_FLAT_SHARE_PREFIX=1, AZAI_K=48, AZAI_FLAT_ROLLOUTS=64,
            AZAI_FLAT_ROLLOUT_MODE="random", AZAI_FLAT_RANDOM_SIDE="opponent",
            AZAI_FLAT_PROB_MODE="decay", AZAI_FLAT_DECAY_C=1.0, AZAI_FLAT_DECAY_K=3.0,
            AZAI_FLAT_ROUNDS=49152, AZAI_FLAT_SEED=53)


def classify_ops(ops: list) -> str:
    if not ops:
        return "hold"
    nums = {int(o.op_type) for o in ops}
    if 21 in nums:
        return "lightning"
    if 11 in nums:
        return "build"
    if 12 in nums:
        return "upgrade"
    if 13 in nums:
        return "downgrade"
    return "other"


def op_income(st, side: int, op) -> int:
    if op is None or op[0] is None:
        return 0
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    try:
        return int(st.operation_income(
            int(side), Operation(OperationType(int(op[0])), int(op[1]), int(op[2]))))
    except Exception:  # noqa: BLE001
        return 0


def replay_snapshots(trace: Path, want_rounds: set) -> dict:
    m = NAME_RE.match(trace.name)
    seed, file_side = int(m.group(1)), int(m.group(2))
    pin_side = 1 - file_side
    st = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    snaps: dict[int, dict] = {}
    diverge = 0
    for ln in trace.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.rstrip()
        if not ln:
            continue
        if ln.startswith("terminal"):
            break
        hm = _HEAD.match(ln)
        if not hm:
            continue
        rnd = int(hm.group(1))
        if rnd != int(st.round_index):
            diverge += 1
        ops0, ops1 = split_sides(hm.group(6))
        if rnd in want_rounds:
            ops_mine = (ops0, ops1)[pin_side]
            cost = sum(op_income(st, pin_side, (int(o.op_type), int(o.arg0), int(o.arg1)))
                       for o in ops_mine)
            snaps[rnd] = {"state": st.clone(), "coins": int(st.coins[pin_side]),
                          "cd": int(st.weapon_cooldowns[pin_side][1]),
                          "acted": classify_ops(ops_mine), "n_ops": len(ops_mine),
                          "cost": int(cost), "n_towers": int(st.tower_count(pin_side)),
                          "terminal": bool(st.terminal)}
        st.apply_operation_list(0, ops0)
        st.apply_operation_list(1, ops1)
        st.advance_round()
    return {"seed": seed, "pin_side": pin_side, "snaps": snaps, "diverge": diverge}


def q(xs, p):
    ys = sorted(float(x) for x in xs)
    if not ys:
        return float("nan")
    return ys[min(len(ys) - 1, max(0, int(round(p * (len(ys) - 1)))))]


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="vs_pin_20261105_100619")
    ap.add_argument("--ckpt", default=BASE["AZAI_CKPT"])
    ap.add_argument("--max-games", type=int, default=16)
    ap.add_argument("--per-game", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=int(BASE["AZAI_MC_HORIZON"]))
    ap.add_argument("--hsw", default="", help="逗号分隔的 horizon 扫（同批候选只换 rollout 长度）")
    ap.add_argument("--no-counterfactual", action="store_true")
    ap.add_argument("--out-jsonl", default=str(REPO / "match_results" / "pin_save34_20261105"
                                               / "pin_mc_score_audit.jsonl"))
    ap.add_argument("--out", default=str(REPO / "match_results" / "pin_save34_20261105"
                                         / "pin_mc_score_audit.txt"))
    args = ap.parse_args()

    from my_ai.fireable_features import FeatureExtractor
    from my_ai.az_intent.az_selfplay import load_three_models, make_net_fn_from_ckpt
    from my_ai.az_intent.bundle_mcts import BundleMCTS
    from my_ai.az_intent.mc_quiet import _decode_class_op, _decode_class_op_at_cell
    from my_ai.decoder import make_class_mask, make_position_masks
    from my_ai.az_intent.value_batch import make_batched_value_fn

    ckpt = str((REPO / args.ckpt).resolve())
    feat = FeatureExtractor(max_actions=96)
    _model, net_fn = make_net_fn_from_ckpt(ckpt, feat, value_tanh=True, value_rel_to_abs=0.0)
    _, _, value_model = load_three_models(ckpt)
    value_model.eval()
    value_fn = make_batched_value_fn(value_model, feat, batch_size=int(BASE["AZAI_FLAT_BATCH"]))
    HSW = [int(x) for x in args.hsw.split(",") if x.strip()] or []

    def make_mcts(seed: int) -> BundleMCTS:
        return BundleMCTS(
            net_fn, iterations=1, max_depth_rounds=int(BASE["AZAI_DEPTH"]),
            k=int(BASE["AZAI_K"]), sample_mult=int(BASE["AZAI_SAMPLE_MULT"]),
            t_class=float(BASE["AZAI_TCLASS"]), t_pos=float(BASE["AZAI_TPOS"]),
            c_puct=1.25, seed=seed, search_mode=str(BASE["AZAI_MODE"]),
            pos_pin=str(BASE["AZAI_POSPIN"]),
            skip_single_candidate=bool(int(BASE["AZAI_SKIP1"])),
            mc_horizon=args.horizon, mc_every=int(BASE["AZAI_MC_EVERY"]),
            mc_root_only=int(BASE["AZAI_MC_ROOTONLY"]), mc_cells=int(BASE["AZAI_MC_CELLS"]),
            mc_score=str(BASE["AZAI_MC_SCORE"]),
            mc_net_samples=int(BASE["AZAI_MC_NET_SAMPLES"]),
            mc_value_fn=value_fn, mc_margin=0.0, mc_upg=0, mc_topk=0, mc_top2=0, mc_m4=0,
            mc_no_downgrade=0, pin_k=0)

    def leaf_of(st, player: int, op, horizon: int):
        s = st.clone()
        if op is not None and op[0] is not None:
            from SDK.backend.model import Operation
            from SDK.utils.constants import OperationType
            s.apply_operation_list(int(player),
                                   [Operation(OperationType(int(op[0])), int(op[1]), int(op[2]))])
        if int(player) == 1:
            s.advance_round()
        for _ in range(int(horizon)):
            if s.terminal:
                break
            s.advance_round()
        return s

    def decode_cand(k, st, player, hl0, amap, cm, pm):
        """把 MC 候选键解成 op（**必须与 bundle_mcts 一致**：(类,x,y) 走 at_cell 强制落格）。"""
        if isinstance(k, (tuple, list)) and len(k) >= 2 and k[0] == "op":
            return (12, int(k[2]), int(k[3])), 12
        if isinstance(k, (tuple, list)):
            op = _decode_class_op_at_cell(hl0, amap, cm, pm, st, player, int(k[0]),
                                          int(k[1]), int(k[2]))
            return op, int(k[0])
        if int(k) == 23:
            return None, 23
        return _decode_class_op(hl0, amap, cm, pm, st, player, int(k)), int(k)

    traces = []
    for f in sorted((PROGRESS / args.dir).glob("az_progress_seed*.txt")):
        m = NAME_RE.match(f.name)
        if m:
            traces.append((int(m.group(1)), 1 - int(m.group(2)), f))
    traces.sort()
    traces = traces[: args.max_games]

    lines: list[str] = []

    def P(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    recs: list[dict] = []
    fh = open(args.out_jsonl, "w", encoding="utf-8")
    P("# pin 阶段1（mc_quiet）分数审计")
    P(f"# 部署口径（BASE）：score_mode={BASE['AZAI_MC_SCORE']} horizon={args.horizon} "
      f"cells={BASE['AZAI_MC_CELLS']} net_samples={BASE['AZAI_MC_NET_SAMPLES']} "
      f"rootonly={BASE['AZAI_MC_ROOTONLY']} k={BASE['AZAI_K']} ckpt={args.ckpt}")
    t_total = 0.0
    n_bad = 0
    for seed, pin_side, f in traces:
        rounds = []
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            hm = _HEAD.match(ln)
            if hm:
                rounds.append(int(hm.group(1)))
        if not rounds:
            continue
        if args.per_game <= 0:           # 0 = **全部决策点**（不抽样）
            pick = sorted(set(rounds))
        else:
            pick = sorted({rounds[int(i * (len(rounds) - 1) / max(1, args.per_game - 1))]
                           for i in range(args.per_game)})
        r = replay_snapshots(f, set(pick))
        P(f"\n## seed{seed} pin=p{pin_side}  取点 {len(r['snaps'])}  "
          f"replay_round_mismatch={r['diverge']}")
        for rnd in sorted(r["snaps"]):
            s = r["snaps"][rnd]
            if s["terminal"]:
                continue
            t0 = time.time()
            m = make_mcts(int(seed) * 1000 + rnd)
            try:
                m.search(s["state"], int(pin_side), temperature=1e-6)
            except Exception as exc:  # noqa: BLE001
                P(f"  r{rnd:4d} 搜索异常 {type(exc).__name__}: {exc}")
                continue
            dt = time.time() - t0
            t_total += dt
            sc = getattr(m, "mc_last_scores", None) or {}
            nn = net_fn(s["state"], int(pin_side))
            hl0 = np.asarray(nn["head_logits"][0], dtype=np.float32)
            amap = np.asarray(nn["action_map"], dtype=np.float32)
            pm = make_position_masks(s["state"], int(pin_side), intent_decoding=True)
            cm = make_class_mask(s["state"], int(pin_side), position_mask=pm, intent_decoding=True)
            cands = []
            for k in sc:
                op, cls = decode_cand(k, s["state"], int(pin_side), hl0, amap, cm, pm)
                lf = leaf_of(s["state"], int(pin_side), op, args.horizon)
                v = float(value_fn([lf], int(pin_side))[0])
                kind = ("hold" if op is None else
                        {11: "build", 12: "upgrade", 13: "downgrade", 21: "lightning"}.get(
                            int(op[0]), f"op{op[0]}"))
                cands.append({"cand": str(k), "score": float(sc[k]), "kind": kind,
                              "cls": int(cls), "op": str(op),
                              "op_list": (list(op) if op else None),
                              "cost": int(op_income(s["state"], int(pin_side), op)),
                              "leaf_coins": int(lf.coins[int(pin_side)]),
                              "leaf_towers": int(lf.tower_count(int(pin_side))),
                              "leaf_terminal": bool(lf.terminal), "leaf_v": round(v, 6)})
            dif = [abs(c["score"] - c["leaf_v"]) for c in cands]
            bad = max(dif) if dif else 0.0
            if bad > 1e-4:
                n_bad += 1

            # ── 反事实：如果菜单里有"建塔"候选会怎样 ─────────────────────
            cf = []
            if not args.no_counterfactual:
                occupied = {(int(t.x), int(t.y)) for t in s["state"].towers}
                best_cls, best_v, best_cells = None, -np.inf, []
                for c in range(0, 16):
                    if not cm[c]:
                        continue
                    xs, ys = np.where(pm[c])
                    free = [(int(x), int(y)) for x, y in zip(xs, ys) if (int(x), int(y)) not in occupied]
                    if not free:
                        continue
                    vals = np.array([amap[c][x, y] for x, y in free], dtype=np.float64)
                    mv = float(vals.max())
                    if mv > best_v:
                        best_v, best_cls, best_cells = mv, c, free
                if best_cls is not None:
                    vals = np.array([amap[best_cls][x, y] for x, y in best_cells])
                    order = np.argsort(-vals)[: max(1, int(BASE["AZAI_MC_CELLS"]))]
                    seen = set()
                    for i in order:
                        x, y = best_cells[int(i)]
                        op = _decode_class_op_at_cell(hl0, amap, cm, pm, s["state"],
                                                      int(pin_side), int(best_cls), x, y)
                        if op is None or int(op[0]) != 11 or op in seen:
                            continue
                        cost = int(op_income(s["state"], int(pin_side), op))
                        if cost < 0 and s["coins"] + cost < 0:
                            continue          # 买不起 ⇒ 施法会被引擎静默跳过，别当候选
                        seen.add(op)
                        lf = leaf_of(s["state"], int(pin_side), op, args.horizon)
                        cf.append({"cand": f"cf_build({best_cls},{x},{y})", "kind": "build",
                                   "op": str(op), "op_list": list(op), "cost": cost,
                                   "score": round(float(value_fn([lf], int(pin_side))[0]), 6),
                                   "leaf_coins": int(lf.coins[int(pin_side)]),
                                   "leaf_towers": int(lf.tower_count(int(pin_side)))})

            best = max(sc, key=lambda c: sc[c]) if sc else None
            kinds = {c["kind"] for c in cands}
            hold_s = next((c["score"] for c in cands if c["kind"] == "hold"), None)
            alts = [c for c in cands if c["kind"] != "hold"]
            best_alt = max(alts, key=lambda c: c["score"]) if alts else None
            rec = {"seed": seed, "pin_side": pin_side, "round": rnd, "coins": s["coins"],
                   "cd": s["cd"], "n_towers": s["n_towers"], "acted": s["acted"],
                   "acted_cost": s["cost"], "taken": bool(getattr(m, "mc_taken", 0)),
                   "skipped": bool(getattr(m, "mc_skipped", 0)),
                   "has_build": "build" in kinds, "has_downgrade": "downgrade" in kinds,
                   "has_lightning": "lightning" in kinds, "has_upgrade": "upgrade" in kinds,
                   "menu_n": len(cands), "chosen": str(best),
                   "hold_leaf_terminal": bool(next(
                       (c["leaf_terminal"] for c in cands if c["kind"] == "hold"), False)),
                   "hold_score": hold_s,
                   "hold_strict_win": bool(hold_s is not None and best_alt is not None
                                           and hold_s > best_alt["score"]),
                   "hold_tie": bool(hold_s is not None and best_alt is not None
                                    and abs(hold_s - best_alt["score"]) < 1e-9),
                   "alt_best_kind": (best_alt["kind"] if best_alt else None),
                   "alt_best_score": (best_alt["score"] if best_alt else None),
                   "alt_best_cost": (best_alt["cost"] if best_alt else None),
                   "cands": cands, "cf": cf,
                   "replica_maxdiff": round(bad, 8), "wall_s": round(dt, 3)}
            if HSW:
                hrec = {}
                for h in HSW:
                    hrec[h] = [{"cand": c["cand"], "kind": c["kind"],
                                "v": round(float(value_fn(
                                    [leaf_of(s["state"], int(pin_side),
                                             (tuple(c["op_list"]) if c["op_list"] else None), h)],
                                    int(pin_side))[0]), 6)} for c in cands]
                rec["hsw"] = hrec
            recs.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            _cfwin = ""
            if cf:
                _bcf = max(cf, key=lambda c: c["score"])["score"]
                _cur = max(sc.values(), default=-9.0)
                _cfwin = f"  cf建塔{'赢' if _bcf > _cur + 1e-9 else ('平' if abs(_bcf - _cur) <= 1e-9 else '输')}"
            P(f"  r{rnd:4d} coins={s['coins']:3d} cd={s['cd']:2d} 塔={s['n_towers']:2d} "
              f"acted={s['acted']:<9} 赢={str(best):<14} " +
              " ".join(f"{c['kind'][:4]}:{c['score']:+.3f}(c{c['cost']:+d},t{c['leaf_towers']})"
                       for c in cands) + _cfwin + f"  [{dt:.2f}s]")
    fh.close()

    # ── 汇总 ─────────────────────────────────────────────────────────────
    # ── 忠实性：MC 赢家 → 类别 vs trace 里实际发出的 op ─────────────────
    chosen_kind = {}
    for r in recs:
        c = next((x for x in r["cands"] if x["cand"] == r["chosen"]), None)
        chosen_kind[r["chosen"]] = chosen_kind.get(r["chosen"], 0) + 1
        r["chosen_kind"] = (c["kind"] if c else "?")
    agree = sum(1 for r in recs if r["chosen_kind"] == r["acted"])
    P(f"\n  忠实性：MC 赢家 → 动作类 与 trace 实际一致 {agree}/{n} = {pct(agree, n):.1f}%")
    P("  MC 赢家的类分布 Top：")
    keys = sorted(chosen_kind, key=lambda k: -chosen_kind[k])[:8]
    for k in keys:
        c = next((x for x in recs if x["chosen"] == k), None)
        cn = next((x["cand"] for r in recs for x in r["cands"] if x["cand"] == k), k)
        P(f"    {k:<16} {chosen_kind[k]:5d}  ({pct(chosen_kind[k], n):5.1f}%)")
    # 菜单里"经济类"的分布（每个点的第一个 (类,x,y) 候选）
    cls_hist = {}
    for r in recs:
        cs = [c["cls"] for c in r["cands"] if c["kind"] != "hold" and c["cls"] != 17]
        if cs:
            cls_hist[min(cs)] = cls_hist.get(min(cs), 0) + 1
    if cls_hist:
        P("  菜单里**经济候选的类号**分布（每点取最小类号）：" +
          "  ".join(f"{k}:{cls_hist[k]}({pct(cls_hist[k], n):.0f}%)"
                    for k in sorted(cls_hist, key=lambda k: -cls_hist[k])[:8]))

    P("\n" + "=" * 72)
    n = len(recs)
    P(f"## 汇总（部署口径 score_mode=net / horizon={args.horizon}）")
    P(f"  决策点 {n} 个；单点墙钟 mean={t_total / max(1, n):.2f}s；"
      f"叶子复算与真实分数不一致的点 {n_bad} 个（应为 0）")
    sizes = [r["menu_n"] for r in recs]
    P("  MC 菜单大小：" + "  ".join(f"{k}:{sum(1 for x in sizes if x == k)}"
                                for k in sorted(set(sizes))))
    P(f"  菜单只有 HOLD（被动）：{sum(1 for r in recs if r['menu_n'] == 1)}/{n}")
    P("\n  **菜单里有哪些类**（一个点可多类）：")
    for k in ("build", "downgrade", "upgrade", "lightning"):
        c = sum(1 for r in recs if r["has_" + k])
        P(f"    {k:<10} {c:4d}/{n} = {pct(c, n):5.1f}%")
    nob = [r for r in recs if not r["has_build"]]
    P(f"\n  **菜单里没有建塔候选**（只剩 HOLD / 卖塔 / 闪电）：{len(nob)}/{n} = "
      f"{pct(len(nob), n):.1f}%")
    P(f"  菜单里有建塔候选：{n - len(nob)} 个 —— 其中 HOLD 严格胜出 "
      f"{sum(1 for r in recs if r['has_build'] and r['hold_strict_win'])}，"
      f"HOLD 因**平局**胜出 {sum(1 for r in recs if r['has_build'] and r['hold_tie'] and not r['hold_strict_win'])}")
    P(f"  菜单里没有建塔候选时：HOLD 严格胜出 "
      f"{sum(1 for r in nob if r['hold_strict_win'])}/{len(nob)} = "
      f"{pct(sum(1 for r in nob if r['hold_strict_win']), len(nob)):.1f}%，"
      f"平局 {sum(1 for r in nob if r['hold_tie'])}")
    P("\n  HOLD 胜出（含平局，= 实际判决）vs 金币：")
    P(f"    {'coins':<10}{'点':>5}{'菜单无建塔':>11}{'HOLD赢':>8}{'胜率':>8}")
    for lo, hi, lab in ((0, 45, "0-44"), (45, 90, "45-89"), (90, 150, "90-149"),
                        (150, 10 ** 6, "150+")):
        sub = [r for r in recs if lo <= r["coins"] < hi]
        if not sub:
            continue
        h = sum(1 for r in sub if r["chosen"] == "23")
        P(f"    {lab:<10}{len(sub):>5}{sum(1 for r in sub if not r['has_build']):>11}"
          f"{h:>8}{pct(h, len(sub)):>7.1f}%")
    P("\n  HOLD 判决 vs 闪电冷却 cd：")
    for lo, hi, lab in ((0, 1, "cd=0"), (1, 10, "cd 1-9"), (10, 25, "cd 10-24"),
                        (25, 10 ** 6, "cd 25+")):
        sub = [r for r in recs if lo <= r["cd"] < hi]
        if not sub:
            continue
        h = sum(1 for r in sub if r["chosen"] == "23")
        P(f"    {lab:<10}{len(sub):>5}  HOLD赢 {h:>4} = {pct(h, len(sub)):5.1f}%")

    # margin（有非 HOLD 候选的点；**排除 leaf 已终局**的点 —— 那些点的 V 全是 ±1，无信息）
    n_term = sum(1 for r in recs if r.get("hold_leaf_terminal"))
    if n_term:
        P(f"\n  （注：{n_term} 个点的 HOLD leaf 在 {args.horizon} 回合内就终局 ⇒ V 全被 clip 到 ±1，"
          f"下面 margin/反事实统计**排除**它们）")
    recs_live = [r for r in recs if not r.get("hold_leaf_terminal")]
    marg = []
    for r in recs_live:
        if not r["cands"]:
            continue
        hold = next((c for c in r["cands"] if c["kind"] == "hold"), None)
        alts = [c for c in r["cands"] if c["kind"] != "hold"]
        if hold is None or not alts:
            continue
        b = max(alts, key=lambda c: c["score"])
        marg.append({"m": hold["score"] - b["score"], "kind": b["kind"],
                     "cost": b["cost"], "coins": r["coins"], "cd": r["cd"],
                     "has_build": r["has_build"]})
    if marg:
        P(f"\n  margin = score(HOLD) − score(最佳非 HOLD)：mean={statistics.mean([x['m'] for x in marg]):+.4f} "
          f"中位={q([x['m'] for x in marg], .5):+.4f}；>0 占 {pct(sum(1 for x in marg if x['m'] > 0), len(marg)):.1f}%，"
          f"|margin|<1e-9（平局）占 {pct(sum(1 for x in marg if abs(x['m']) < 1e-9), len(marg)):.1f}%")
        P("\n  margin vs 最佳非 HOLD 候选的**类型**（cost<0 = 花钱，>0 = 拿钱）：")
        for kind in ("build", "downgrade", "upgrade", "lightning"):
            sub = [x for x in marg if x["kind"] == kind]
            if not sub:
                continue
            P(f"    {kind:<10} n={len(sub):4d} cost中位={q([x['cost'] for x in sub], .5):+6.0f}"
              f" margin中位={q([x['m'] for x in sub], .5):+.4f}"
              f" HOLD胜 {sum(1 for x in sub if x['m'] > 0)}/{len(sub)}")
        # Δscore ~ Δleaf_coins + Δleaf_towers 的最小二乘
        pairs = []
        for r in recs_live:
            hold = next((c for c in r["cands"] if c["kind"] == "hold"), None)
            if hold is None:
                continue
            for c in r["cands"]:
                if c["kind"] == "hold":
                    continue
                pairs.append((c["kind"], c["cost"], c["score"] - hold["score"],
                              c["leaf_coins"] - hold["leaf_coins"],
                              c["leaf_towers"] - hold["leaf_towers"]))
        if pairs:
            P("\n  Δscore(候选−HOLD) vs leaf 上的 Δ（逐候选配对，value 单位）：")
            P(f"    {'kind':<10}{'n':>5}{'Δscore中位':>12}{'Δleaf_coins中位':>16}"
              f"{'Δleaf_towers中位':>17}")
            for kind in ("build", "downgrade", "lightning", "upgrade"):
                sub = [p for p in pairs if p[0] == kind]
                if not sub:
                    continue
                P(f"    {kind:<10}{len(sub):>5}{q([p[2] for p in sub], .5):>+12.4f}"
                  f"{q([p[3] for p in sub], .5):>+16.0f}{q([p[4] for p in sub], .5):>+17.0f}")
            xs = np.array([[p[3], p[4]] for p in pairs], dtype=np.float64)
            ys = np.array([p[2] for p in pairs], dtype=np.float64)
            try:
                A = np.column_stack([np.ones(len(xs)), xs])
                coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
                P(f"    最小二乘 Δscore ≈ {coef[0]:+.4f} {coef[1]:+.6f}·Δleaf_coins "
                  f"{coef[2]:+.5f}·Δleaf_towers   (n={len(xs)})")
                P("    读法：Δleaf_coins 系数 = 值网在 leaf 上对金币的边际定价（value/币）；"
                  "Δleaf_towers = 多/少一座塔的边际价值。")
            except Exception as exc:  # noqa: BLE001
                P(f"    回归失败: {type(exc).__name__}: {exc}")

    # ── 反事实：补一个建塔候选 ────────────────────────────────────────────
    cfp = [r for r in recs_live if r["cf"] and not r["has_build"]]
    if cfp:
        P(f"\n## 反事实：**菜单里没有建塔**的 {len(cfp)} 个点，补上最优建塔候选后会怎样")
        wins, ties, loses = 0, 0, 0
        dv = []
        for r in cfp:
            b = max(r["cf"], key=lambda c: c["score"])
            cur = max(r["cands"], key=lambda c: c["score"])["score"]
            d = b["score"] - cur
            dv.append(d)
            if d > 1e-9:
                wins += 1
            elif abs(d) <= 1e-9:
                ties += 1
            else:
                loses += 1
        P(f"  补进来的建塔候选**分数高于当前赢家**：{wins}/{len(cfp)} = {pct(wins, len(cfp)):.1f}%"
          f"；平局 {ties}；低于 {loses}")
        P(f"  Δ = score(cf 建塔) − score(当前赢家)：mean={statistics.mean(dv):+.4f} "
          f"中位={q(dv, .5):+.4f} p10={q(dv, .1):+.4f} p90={q(dv, .9):+.4f}")
        # 分金币层
        P(f"    {'coins':<10}{'点':>5}{'cf建塔赢':>10}{'Δ中位':>10}")
        for lo, hi, lab in ((0, 45, "0-44"), (45, 90, "45-89"), (90, 150, "90-149"),
                            (150, 10 ** 6, "150+")):
            sub = [r for r in cfp if lo <= r["coins"] < hi]
            if not sub:
                continue
            w = 0
            ds = []
            for r in sub:
                b = max(r["cf"], key=lambda c: c["score"])
                cur = max(r["cands"], key=lambda c: c["score"])["score"]
                ds.append(b["score"] - cur)
                w += int(b["score"] - cur > 1e-9)
            P(f"    {lab:<10}{len(sub):>5}{w:>10}{q(ds, .5):>+10.4f}")
        # 好候选的建塔成本
        P(f"  这些反事实建塔候选的成本分布：" +
          "  ".join(f"{c}:{sum(1 for r in cfp if max(r['cf'], key=lambda z: z['score'])['cost'] == c)}"
                    for c in sorted({max(r['cf'], key=lambda z: z['score'])['cost'] for r in cfp})))

    # 对照：有建塔候选的点，建塔赢了多少
    hp = [r for r in recs_live if r["has_build"]]
    if hp:
        w = sum(1 for r in hp if r["chosen"] != "23")
        P(f"\n## 对照：菜单**有**建塔候选的 {len(hp)} 个点，HOLD 之外（= 建塔）胜出 {w} = "
          f"{pct(w, len(hp)):.1f}%")

    if HSW:
        P("\n## horizon 扫描（同一批候选，只换安静 rollout 长度）")
        P(f"    {'horizon':>8}{'V(HOLD)中位':>13}{'V(非HOLD)中位':>15}{'HOLD 胜率':>11}")
        for h in HSW:
            vh, va, win, tot = [], [], 0, 0
            for r in recs_live:
                if "hsw" not in r:
                    continue
                hh = r["hsw"].get(h) or r["hsw"].get(str(h))
                if not hh:
                    continue
                hold = next((x for x in hh if x["kind"] == "hold"), None)
                alts = [x for x in hh if x["kind"] != "hold"]
                if hold is None or not alts:
                    continue
                vh.append(hold["v"])
                b = max(alts, key=lambda x: x["v"])
                va.append(b["v"])
                tot += 1
                win += int(hold["v"] > b["v"])
            if vh:
                P(f"    {h:>8}{q(vh, .5):>+13.4f}{q(va, .5):>+15.4f}{pct(win, tot):>10.1f}%")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
