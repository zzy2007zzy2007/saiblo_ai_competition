# -*- coding: utf-8 -*-
"""**闪电落点三组配对 A/B**：`s1hp`（单流 clone rollout Δhp_us@H）vs `rule` vs `net`。

A = 被测试/挑战臂，B = 对照臂（与仓库其它 A/B 一致；A 胜率 >50% 或 Δhp(A−B)>0 = A 更好）。

支持的三组（`--a/--b` 任选）：
    --a s1hp32 --b rule      # G1
    --a s1hp8  --b rule      # G2
    --a s1hp32 --b s1hp8     # G3
    --a s1hp32 --b net       # 顺手可跑（不在本次必报范围内）

对局循环、门控、合法格、取格、落子、日志**全部**来自 `lb_lightning_common.py`
（本文件不改它一个字节）；两臂各自只提供 `choose_cell(state, player, cells)`。
`s1hp` 的臂实例由 `lb_lightning_s1hp.make_arm(H, topk)` 现造 ⇒ **同一进程里可以让
`s1hp32` 和 `s1hp8` 对打**（两个独立实例，统计也各自归集）。

`s1hp` 臂的**每局统计**（单决策耗时 / 与规则 argmax 的重合率 / 并列率 / Δ 分布 / 候选
can_apply 失败数）通过 `row["S1"] = {"A": snap, "B": snap}` 从 worker 带回来
（**不需要**给共享内核加钩子）。

用法：
    python code/test_match/lb_lightning_s1hp_ab.py --selftest
    python code/test_match/lb_lightning_s1hp_ab.py --a s1hp32 --b rule \\
        --seeds 64 --workers 2 --out training_history/runs/lb_lightning_s1hp32_vs_rule
    python code/test_match/lb_lightning_s1hp_ab.py --analyze <dir1> <dir2> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lb_lightning_common as C                                   # noqa: E402
import lb_lightning_s1hp as s1                                     # noqa: E402
from lb_lightning_landing_ab import _binom_two_sided, summarize    # noqa: E402


# ══════════════════════════════════════════════════════════════════════════
# 臂解析（"rule" / "net" / "s1hp<H>"）
# ══════════════════════════════════════════════════════════════════════════
def make_arm(spec: str, topk: int, horizon: int | None = None):
    spec = spec.strip().lower()
    if spec == "rule":
        import lb_lightning_rule as m
        return m
    if spec == "net":
        import lb_lightning_net as m
        return m
    mt = re.fullmatch(r"s1hp(\d*)", spec)
    if mt:
        # 带数字（s1hp8/s1hp32）⇒ 用名字里的 H；裸 s1hp ⇒ 用 --s1-h（缺省 32）
        h = int(mt.group(1)) if mt.group(1) else int(horizon or s1.H_DEFAULT)
        return s1.make_arm(h, topk)
    raise SystemExit(f"未知臂名 {spec!r}（可选 rule / net / s1hp<H>，如 s1hp8 / s1hp32）")


def _snap(arm):
    return arm.snapshot() if hasattr(arm, "snapshot") else None


# ══════════════════════════════════════════════════════════════════════════
# worker
# ══════════════════════════════════════════════════════════════════════════
def _job(args):
    seed, a_seat, a_spec, b_spec, topk, horizon = args
    arm_a = make_arm(a_spec, topk, horizon)
    arm_b = make_arm(b_spec, topk, horizon)
    row = C.play_game(int(seed), int(a_seat), arm_a, arm_b)
    row["S1"] = dict(A=_snap(arm_a), B=_snap(arm_b))
    return row


# ══════════════════════════════════════════════════════════════════════════
# 汇总：复用 landing_ab 的通用聚合 + 追加 s1hp 专属读数
# ══════════════════════════════════════════════════════════════════════════
def _agg_s1(rows: list[dict], which: str) -> dict | None:
    snaps = [r.get("S1", {}).get(which) for r in rows]
    snaps = [x for x in snaps if x]
    if not snaps:
        return None

    def _sum(k):
        return sum(int(x[k]) for x in snaps)

    def _wmean(k, weight="n_dec"):
        w = sum(int(x[weight]) for x in snaps)
        if w <= 0:
            return 0.0
        return sum(float(x[k]) * int(x[weight]) for x in snaps) / w

    n_dec = _sum("n_dec")
    n_cand = _sum("n_scored_cand")
    d_n = _sum("d_n")
    # Δ 的均值/方差按候选取值合并（每个快照给了 mean/sd/n, 这里反推 sum 与 sqsum）
    d_sum = sum(float(x["d_mean"]) * int(x["d_n"]) for x in snaps)
    d_sq = sum((float(x["d_sd"]) ** 2 + float(x["d_mean"]) ** 2) * int(x["d_n"]) for x in snaps)
    dm = d_sum / d_n if d_n else 0.0
    dsd = (max(d_sq / d_n - dm * dm, 0.0) ** 0.5) if d_n else 0.0
    t_all = np.asarray([v for x in snaps for v in x.get("t_ms_raw", [])], dtype=np.float64)
    t_total = sum(float(x["t_ms_total"]) for x in snaps)
    return dict(
        arm=snaps[0]["name"], horizon=int(snaps[0]["horizon"]), topk=int(snaps[0]["topk"]),
        n_dec=int(n_dec), n_scored_cand=int(n_cand),
        cand_per_dec=(n_cand / n_dec if n_dec else 0.0),
        n_empty=_sum("n_empty"), n_no_score=_sum("n_no_score"),
        apply_fail=_sum("apply_fail"),
        n_same_rule=_sum("n_same_rule"),
        same_rate=(_sum("n_same_rule") / n_dec if n_dec else 0.0),
        n_tie_max=_sum("n_tie_max"),
        tie_rate=(_sum("n_tie_max") / n_dec if n_dec else 0.0),
        n_tie_all=_sum("n_tie_all"),
        d_mean=dm, d_sd=dsd, d_n=int(d_n),
        d_nonzero_rate=(_sum("d_nonzero") / d_n if d_n else 0.0),
        d_min=min(float(x["d_min"]) for x in snaps),
        d_max=max(float(x["d_max"]) for x in snaps),
        d_best_mean=_wmean("d_best_mean"),
        t_ms_mean=(float(t_all.mean()) if t_all.size else 0.0),
        t_ms_p50=(float(np.percentile(t_all, 50)) if t_all.size else 0.0),
        t_ms_p95=(float(np.percentile(t_all, 95)) if t_all.size else 0.0),
        t_ms_max=(float(t_all.max()) if t_all.size else max(float(x["t_ms_max"]) for x in snaps)),
        t_pre_ms_mean=_wmean("t_pre_ms_mean"), t_roll_ms_mean=_wmean("t_roll_ms_mean"),
        t_ms_total=t_total,
        dec_per_game=(n_dec / len(snaps) if snaps else 0.0),
        s_per_game=(t_total / 1000.0 / len(snaps) if snaps else 0.0),
        games_with_arm=len(snaps),
    )


def summarize_ab(rows: list[dict]) -> dict:
    s = summarize(rows)                    # landing_ab 的通用聚合（不改）
    s["S1"] = dict(A=_agg_s1(rows, "A"), B=_agg_s1(rows, "B"))
    s["arm_names"] = dict(A=rows[0]["A"]["arm"], B=rows[0]["B"]["arm"])
    return s


# ══════════════════════════════════════════════════════════════════════════
# 报告
# ══════════════════════════════════════════════════════════════════════════
def report(s: dict) -> str:
    na, nb = s["arm_names"]["A"], s["arm_names"]["B"]
    L = []
    L.append("=" * 78)
    L.append(f"闪电落点三组配对：A = {na}（挑战臂）  vs  B = {nb}（对照臂）")
    L.append("=" * 78)
    L.append(f"局数 {s['n_games']}（{s['n_seeds']} seed × 2 座位）｜"
             f"终局回合 {s['rounds_mean']:.1f}｜单局 {s['ms_mean']:.0f} ms")
    L.append("")
    L.append("── ① 胜负 / 血量 ────────────────────────────────────────────────")
    L.append(f"A({na}) 胜率 = {s['a_wins']}/{s['n_games']} = {s['a_win_rate']*100:.1f}%  "
             f"Wilson95% CI [{s['win_ci95'][0]*100:.1f}%, {s['win_ci95'][1]*100:.1f}%]")
    L.append(f"B({nb}) 胜 {s['b_wins']}，平 {s['draws']}")
    d = s["dhcp_paired"]
    L.append(f"Δhp(A−B) 配对（seed 为单位，n={s['n_seeds']}）= {d['mean']:+.2f} "
             f"± {d['ci95_half']:.2f} (95%CI, se={d['se']:.2f})；"
             f"符号 +{d['pos']}/-{d['neg']}/={d['zero']}，二项 p={d['binom_p']:.4f}")
    L.append(f"Δhp 逐局均值 = {s['dhcp_overall']:+.2f}")
    L.append("")
    L.append("── ② 机会均等（两臂必须拿到同样的闪电机会）──────────────────────")
    c = s["casts_per_game"]
    L.append(f"闪电次数/局 ： A {c['A']:.2f}   B {c['B']:.2f}   相对差 {c['rel_diff']*100:.1f}%")
    L.append(f"门控打开/局 ： A {s['gate_open_per_game']['A']:.2f}   "
             f"B {s['gate_open_per_game']['B']:.2f}")
    k, kh = s["kills_lo_per_game"], s["kills_hi_per_game"]
    L.append(f"闪电击杀/局 ： A {k['A']:.2f} (上界 {kh['A']:.2f})   "
             f"B {k['B']:.2f} (上界 {kh['B']:.2f})")
    L.append(f"落点命中数/次（半径3内敌蚁）： A {s['n_hit_at_cast']['A']:.2f}   "
             f"B {s['n_hit_at_cast']['B']:.2f}")
    L.append(f"到己方基地距离/次： A {s['dist_own_base']['A']:.1f}   "
             f"B {s['dist_own_base']['B']:.1f}｜到敌方基地： "
             f"A {s['dist_foe_base']['A']:.1f}   B {s['dist_foe_base']['B']:.1f}")
    L.append(f"选到非法格： {s['bad_cell']}｜引擎拒收： {s['engine_reject']}")
    L.append("")
    L.append("── ③ s1hp 臂的代价与重合率 ──────────────────────────────────────")
    any_s1 = False
    for which, nm in (("A", na), ("B", nb)):
        z = s["S1"].get(which)
        if not z:
            L.append(f"{nm}: 不是 s1hp 臂（无 clone rollout 统计）")
            continue
        any_s1 = True
        L.append(f"{nm}（H={z['horizon']}, top-K={z['topk']}）：")
        L.append(f"  决策 {z['n_dec']} 次（{z['dec_per_game']:.2f}/局），"
                 f"每次平均算 {z['cand_per_dec']:.1f} 个候选（= clone 次数）")
        L.append(f"  单决策耗时： mean {z['t_ms_mean']:.1f} ms｜p50 {z['t_ms_p50']:.1f}｜"
                 f"p95 {z['t_ms_p95']:.1f}｜max {z['t_ms_max']:.1f}"
                 f"（其中预筛 {z['t_pre_ms_mean']:.1f} ms + rollout {z['t_roll_ms_mean']:.1f} ms）")
        L.append(f"  该臂决策耗时合计 {z['s_per_game']:.2f} s/局；"
                 f"整局 {s['ms_mean']:.0f} ms（两臂合计）")
        L.append(f"  **与规则 argmax 的重合率： {z['n_same_rule']}/{z['n_dec']} = "
                 f"{z['same_rate']*100:.1f}%**")
        L.append(f"  最大 Δ 不唯一（并列 ⇒ 靠 (x,y) 字典序定）: {z['n_tie_max']}/{z['n_dec']} = "
                 f"{z['tie_rate']*100:.1f}%；全部候选同分: {z['n_tie_all']}")
        L.append(f"  Δ 分布： n={z['d_n']} mean {z['d_mean']:+.3f} sd {z['d_sd']:.3f} "
                 f"[{z['d_min']:+.0f},{z['d_max']:+.0f}] 非零占比 {z['d_nonzero_rate']*100:.1f}%"
                 f"；被选中那格的 Δ 均值 {z['d_best_mean']:+.3f}")
        L.append(f"  候选在 clone 上 can_apply 失败 {z['apply_fail']}；"
                 f"合法格为空 {z['n_empty']}；打不出分 {z['n_no_score']}")
    if not any_s1:
        L.append("（两组都不是 s1hp 臂）")
    L.append("")
    L.append("── ④ 座位拆分 / 落点分布 ────────────────────────────────────────")
    L.append("座位：" + "；".join(
        f"a_seat={kk} n={v['n']} A 胜率={v['a_win_rate']*100:.1f}%"
        f"[{v['win_ci95'][0]*100:.1f}%,{v['win_ci95'][1]*100:.1f}%] "
        f"Δhp={v['mean_margin']:+.2f}±{v['margin_ci95_half']:.2f}"
        for kk, v in s["seat_split"].items()))
    for arm in ("A", "B"):
        L.append(f"{arm}({s['arm_names'][arm]}): 不同格 {s['landing_distinct'][arm]} 个；"
                 f"top8 = " + ", ".join(f"({kk})×{v}" for kk, v in s["landing_top"][arm]))
    return "\n".join(L)


def _load(dirpaths) -> list[dict]:
    rows = []
    for d in dirpaths:
        p = Path(d) / "rows.jsonl"
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="s1hp32", help="挑战臂：rule / net / s1hp<H>")
    ap.add_argument("--b", default="rule", help="对照臂：rule / net / s1hp<H>")
    ap.add_argument("--s1-topk", type=int, default=s1.TOPK_DEFAULT,
                    help="s1hp 预筛候选数（默认 24）")
    ap.add_argument("--s1-h", type=int, default=None,
                    help="把 --a/--b 里的 s1hp<H> 统一改成这个 H（配合 --a s1hp0 --b s1hp0 用不满时别用）")
    ap.add_argument("--seeds", type=int, default=64, help="seed 数（每 seed 打 2 局）")
    ap.add_argument("--start-seed", type=int, default=41000)
    ap.add_argument("--workers", type=int, default=2,
                    help="进程数（默认 2；机器上已有其它 A/B 时别超总 16）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--single-side", action="store_true", help="只打 A 坐 0")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--analyze", nargs="+", default=None,
                    help="只汇总已有的 rows.jsonl（可给多个目录）")
    a = ap.parse_args()

    if a.analyze:
        rows = _load(a.analyze)
        print(f"[analyze] {len(rows)} 局，来自：{', '.join(a.analyze)}", flush=True)
        s = summarize_ab(rows)
        txt = report(s)
        print(txt, flush=True)
        out = Path(a.out or a.analyze[0])
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary_combined.json").write_text(
            json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "report_combined.txt").write_text(txt + "\n", encoding="utf-8")
        print(f"\n[analyze] 已写 {out}/summary_combined.json + report_combined.txt", flush=True)
        return 0

    if a.selftest:
        t0 = time.time()
        print("[selftest] 1/3 敌蚁数网格 ≡ 官方口径 …", flush=True)
        v = s1.verify_enemy_grid()
        print(json.dumps(v, ensure_ascii=False), flush=True)
        assert v["mismatch"] == 0, f"enemy_count_grid 与官方口径不一致：{v}"

        print("[selftest] 2/3 共享内核的两臂等价性（net vs rule）…", flush=True)
        r = C.selftest()
        print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)

        print("[selftest] 3/3 s1hp 在真对局每个决策点上的合法性 + 差异性 …", flush=True)
        import lb_lightning_rule as rule_arm
        arm8 = s1.make_arm(8, a.s1_topk)
        arm32 = s1.make_arm(32, a.s1_topk)
        tot = dict(decisions=0, fired=0, same8=0, same32=0, diff_8_32=0,
                   illegal=0, reject=0, apply_fail=0, t8=0.0, t32=0.0)
        for seed in (41001, 41002):
            st = C.new_state(seed)
            for _ in range(1, C.MAX_ROUNDS + 1):
                if st.terminal:
                    break
                for pl in (0, 1):
                    if st.terminal:
                        break
                    tot["decisions"] += 1
                    cells = C.legal_cells(st, pl) if C.lightning_fireable(st, pl) else None
                    if cells is None:
                        ops, _ = C.decide(st, pl, rule_arm.choose_cell)
                        C.apply_ops(st, pl, ops)
                        continue
                    tot["fired"] += 1
                    t = time.perf_counter()
                    c8 = arm8.choose_cell(st, pl, cells)
                    tot["t8"] += time.perf_counter() - t
                    t = time.perf_counter()
                    c32 = arm32.choose_cell(st, pl, cells)
                    tot["t32"] += time.perf_counter() - t
                    rc = rule_arm.choose_cell(st, pl, cells)
                    flat = {(int(x), int(y)) for x, y in zip(*np.nonzero(cells))}
                    for c in (c8, c32, rc):
                        assert c is not None and tuple(c) in flat, f"选出非法格 {c}"
                    if tuple(c8) == tuple(rc):
                        tot["same8"] += 1
                    if tuple(c32) == tuple(rc):
                        tot["same32"] += 1
                    if tuple(c8) != tuple(c32):
                        tot["diff_8_32"] += 1
                    ops, info = C.decide(st, pl, arm32.choose_cell)
                    if info["reason"] == "illegal_cell":
                        tot["illegal"] += 1
                    elif info["reason"] == "engine_reject":
                        tot["reject"] += 1
                    C.apply_ops(st, pl, ops)
                if st.terminal:
                    break
                st.advance_round()
        snap8, snap32 = arm8.snapshot(), arm32.snapshot()
        tot["apply_fail"] = int(snap8["apply_fail"] + snap32["apply_fail"])
        assert tot["illegal"] == 0 and tot["reject"] == 0 and tot["apply_fail"] == 0, tot
        tot["same_rate8"] = tot["same8"] / max(tot["fired"], 1)
        tot["same_rate32"] = tot["same32"] / max(tot["fired"], 1)
        tot["ms_mean8"] = 1000.0 * tot["t8"] / max(tot["fired"], 1)
        tot["ms_mean32"] = 1000.0 * tot["t32"] / max(tot["fired"], 1)
        print(json.dumps(tot, ensure_ascii=False, indent=1), flush=True)
        assert tot["fired"] > 0, "整局都没放过闪电 ⇒ selftest 没覆盖到任何决策点"
        assert tot["diff_8_32"] > 0, "H=8 与 H=32 从未选出不同格 ⇒ s1hp 没有自变量"
        print(f"[selftest] PASS（{time.time()-t0:.1f}s）—— 网格口径逐格一致、"
              f"落点全合法、H=8/H=32 在 {tot['diff_8_32']}/{tot['fired']} 次上不同", flush=True)
        return 0

    a_spec, b_spec = a.a.lower(), a.b.lower()
    out = Path(a.out or f"training_history/runs/lb_lightning_{a_spec}_vs_{b_spec}")
    jobs = []
    for i in range(a.seeds):
        seed = a.start_seed + i
        jobs.append((seed, 0, a_spec, b_spec, a.s1_topk, a.s1_h))
        if not a.single_side:
            jobs.append((seed, 1, a_spec, b_spec, a.s1_topk, a.s1_h))

    t0 = time.time()
    print(f"[ab] A={a_spec} vs B={b_spec}｜{len(jobs)} 局"
          f"（{a.seeds} seed × {1 if a.single_side else 2} 座位）｜"
          f"workers={a.workers}｜s1 top-K={a.s1_topk}", flush=True)
    rows: list[dict] = []
    if a.workers <= 1:
        for j in jobs:
            rows.append(_job(j))
            if len(rows) % 16 == 0:
                print(f"[ab] {len(rows)}/{len(jobs)} 局 {time.time()-t0:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(_job, jobs, chunksize=1):
                rows.append(r)
                if len(rows) % 16 == 0:
                    print(f"[ab] {len(rows)}/{len(jobs)} 局 {time.time()-t0:.0f}s", flush=True)

    s = summarize_ab(rows)
    s["elapsed_s"] = time.time() - t0
    s["argv"] = " ".join(sys.argv)
    txt = report(s)
    print(txt, flush=True)

    out.mkdir(parents=True, exist_ok=True)
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"\n[ab] 已写 {out}/rows.jsonl + summary.json + report.txt", flush=True)

    if s["casts_per_game"]["rel_diff"] > 0.10:
        print("!! 警告：两臂闪电次数相对差 > 10% —— 按 bug 查（共同门控下唯一正当机制是"
              "闪电击杀带来的金币反馈；看 gate_open / coins_end 是否解释了它）", flush=True)
    if s["bad_cell"]["A"] + s["bad_cell"]["B"] > 0 or \
            s["engine_reject"]["A"] + s["engine_reject"]["B"] > 0:
        print("!! 警告：有非法格/引擎拒收 ⇒ 合法性口径出了问题", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
