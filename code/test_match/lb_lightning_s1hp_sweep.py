# -*- coding: utf-8 -*-
"""**s1hp 的 H 剂量曲线扫描**：把多个 H 一次性跑完，出一张"H → 读数"的表。

为什么要它：接进部署搜索前要先定 H。H 是"clone rollout 现算 Δhp_us 的视界"，
它同时控制三件事：(a) 目标函数有多长视；(b) 单决策耗时（随 H 近似线性）；
(c) **目标的可区分性**（H 太短 ⇒ 大量候选 Δ 并列 ⇒ 决策退化成字典序挑一个）。

对 `--base` 跑 `--hs` 里的每个 H（`--base rule` ⇒ 剂量曲线；`--base s1hp32` ⇒ 直接定
"哪个 H 比现役 H=32 好"）。每组可给多个 seed 批次（`--start-seeds 41000 51000`），
批次分别汇总 + 合并汇总（学上次的教训：两个独立批次同向才算稳）。

复用（不改）：
  * `lb_lightning_common.py` —— 门控/合法格/取格/落子/对局循环（一个字节没动）；
  * `lb_lightning_s1hp.make_arm(H, topk)` —— A 臂；
  * `lb_lightning_s1hp_ab._job / summarize_ab` —— 单个对局的 worker 与通用聚合。

用法：
    python code/test_match/lb_lightning_s1hp_sweep.py --base rule \\
        --hs 8 16 24 32 48 64 --start-seeds 41000 51000 \\
        --seeds 64 --workers 3 --s1-topk 24 \\
        --out training_history/runs/lb_lightning_s1hp_sweep_vs_rule
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 测量期把「冻结版 s1hp 臂」放到最前面：同一个文件可能正被别的会话改成
# `my_ai/az_intent/light_s1hp.py` 的单一实现，worker 若在改写瞬间 import 会拿到
# 半新半旧的文件（2026-11-17 实测：一次 9 分钟的扫描因此在 2/6 组处崩掉）。
# 用法：AZAI_S1HP_ARM_DIR=C:\Temp\s1hp_freeze（里面放一份 `lb_lightning_s1hp.py`）。
_PIN = os.environ.get("AZAI_S1HP_ARM_DIR", "").strip()
if _PIN:
    sys.path.insert(0, _PIN)
import lb_lightning_common as C                                          # noqa: E402
# ⚠️ 顺序要紧：先在 sys.modules 里钉住 `lb_lightning_s1hp`（它才会从 `_PIN` 目录加载），
#    再 import `lb_lightning_s1hp_ab`（那个模块 import 时会把 repo 目录插到 sys.path[0]）。
import lb_lightning_s1hp as _s1                                           # noqa: E402
from lb_lightning_s1hp_ab import _job, summarize_ab                      # noqa: E402


# ══════════════════════════════════════════════════════════════════════════
def run_group(a_spec: str, b_spec: str, start_seed: int, seeds: int,
              workers: int, topk: int) -> list[dict]:
    jobs = []
    for i in range(seeds):
        seed = start_seed + i
        jobs.append((seed, 0, a_spec, b_spec, topk, None))
        jobs.append((seed, 1, a_spec, b_spec, topk, None))
    rows: list[dict] = []
    if workers <= 1:
        for j in jobs:
            rows.append(_job(j))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_job, jobs, chunksize=1):
                rows.append(r)
    return rows


def _line(H: int, s: dict) -> dict:
    """把一次 summarize_ab 压成剂量曲线上的一行。"""
    z = s["S1"]["A"] or {}
    d = s["dhcp_paired"]
    return dict(
        H=int(H), n=int(s["n_games"]),
        a_wins=int(s["a_wins"]), b_wins=int(s["b_wins"]), draws=int(s["draws"]),
        win_rate=float(s["a_win_rate"]),
        ci95=list(s["win_ci95"]),
        dhp=float(d["mean"]), dhp_half=float(d["ci95_half"]), dhp_se=float(d["se"]),
        dhp_pos=int(d["pos"]), dhp_neg=int(d["neg"]), dhp_zero=int(d["zero"]),
        binom_p=float(d["binom_p"]),
        rounds=float(s["rounds_mean"]), ms_game=float(s["ms_mean"]),
        casts_a=float(s["casts_per_game"]["A"]),
        casts_b=float(s["casts_per_game"]["B"]),
        casts_rel=float(s["casts_per_game"]["rel_diff"]),
        kills_a=float(s["kills_lo_per_game"]["A"]),
        kills_b=float(s["kills_lo_per_game"]["B"]),
        n_hit_a=float(s["n_hit_at_cast"]["A"]),
        n_hit_b=float(s["n_hit_at_cast"]["B"]),
        dist_own_a=float(s["dist_own_base"]["A"]),
        dist_own_b=float(s["dist_own_base"]["B"]),
        bad_cell=int(s["bad_cell"]["A"] + s["bad_cell"]["B"]),
        engine_reject=int(s["engine_reject"]["A"] + s["engine_reject"]["B"]),
        # ── s1hp 臂自己（A 侧）的读数
        n_dec=int(z.get("n_dec", 0)),
        same_rate=float(z.get("same_rate", 0.0)),
        tie_rate=float(z.get("tie_rate", 0.0)),
        tie_all=int(z.get("n_tie_all", 0)),
        d_mean=float(z.get("d_mean", 0.0)), d_sd=float(z.get("d_sd", 0.0)),
        d_nonzero_rate=float(z.get("d_nonzero_rate", 0.0)),
        d_best_mean=float(z.get("d_best_mean", 0.0)),
        d_min=float(z.get("d_min", 0.0)), d_max=float(z.get("d_max", 0.0)),
        ms_dec=float(z.get("t_ms_mean", 0.0)),
        ms_dec_p50=float(z.get("t_ms_p50", 0.0)),
        ms_dec_p95=float(z.get("t_ms_p95", 0.0)),
        ms_dec_max=float(z.get("t_ms_max", 0.0)),
        ms_pre=float(z.get("t_pre_ms_mean", 0.0)),
        s_per_game=float(z.get("s_per_game", 0.0)),
        apply_fail=int(z.get("apply_fail", 0)),
    )


def _fmt_row(r: dict, base: str) -> str:
    ci = r["ci95"]
    return (f"H={r['H']:<3d} n={r['n']:<4d} 胜率 {r['win_rate']*100:5.1f}% "
            f"[{ci[0]*100:4.1f},{ci[1]*100:4.1f}]  "
            f"Δhp {r['dhp']:+6.2f}±{r['dhp_half']:.2f} (p={r['binom_p']:.1e})  "
            f"并列 {r['tie_rate']*100:4.1f}%  同格 {r['same_rate']*100:4.1f}%  "
            f"Δ {r['d_mean']:+5.2f}±{r['d_sd']:.2f}(非零{r['d_nonzero_rate']*100:3.0f}%)  "
            f"{r['ms_dec']:5.1f} ms/决策 ({r['s_per_game']:.2f} s/局)  "
            f"整局 {r['ms_game']:5.0f} ms｜越界 {r['bad_cell']}/{r['engine_reject']}/{r['apply_fail']}"
            f"｜vs {base}")


def report(curve: list[dict], base: str, args, elapsed: float) -> str:
    L = []
    L.append("=" * 132)
    L.append(f"s1hp 的 H 剂量曲线：A = s1hp<H>（挑战臂） vs B = {base}｜"
             f"每 H 两个 seed 批次合并，paired sides")
    L.append("=" * 132)
    L.append(f"批次起点 {args.start_seeds}，每批 {args.seeds} seed × 2 座位；"
             f"top-K={args.s1_topk}；workers={args.workers}；计时 {elapsed:.0f}s")
    L.append(f"s1hp 臂文件：{_s1.__file__}")
    L.append(f"  sha256={hashlib.sha256(Path(_s1.__file__).read_bytes()).hexdigest()}")
    L.append("")
    L.append("── ① 剂量曲线（vs " + base + "）──────────────────────────────────────────"
             "──────────────────────────────────────────────")
    L.append("列说明：胜率 + Wilson95%CI｜Δhp 配对（seed 为单位，符号检验二项 p）｜"
             "**并列率** = 最大 Δ 不唯一的决策占比｜同格 = 与规则 argmax 同格占比（base=rule 时才等于换策略率）"
             "｜Δ 均值/标准差/非零占比（每候选取值）｜单决策耗时｜整局墙钟｜"
             "越界 = bad_cell/engine_reject/clone can_apply 失败")
    for r in curve:
        L.append(_fmt_row(r, base))
    L.append("")
    L.append("── ② 耗时 vs H（应近似线性）────────────────────────────────────")
    for r in curve:
        L.append(f"H={r['H']:<3d} 单决策 {r['ms_dec']:6.1f} ms "
                 f"(p50 {r['ms_dec_p50']:6.1f} / p95 {r['ms_dec_p95']:6.1f} / "
                 f"max {r['ms_dec_max']:6.1f})｜预筛 {r['ms_pre']:.2f} ms｜"
                 f"每次决策 {r['n_dec']/max(r['n'],1):.2f} 次 ⇒ {r['s_per_game']:.2f} s/局")
    L.append("")
    L.append("── ③ 目标的可区分性 vs H（并列率何时收敛）───────────────────────")
    for r in curve:
        L.append(f"H={r['H']:<3d} 并列率 {r['tie_rate']*100:5.1f}%｜全部候选同分 {r['tie_all']:5d} 次｜"
                 f"Δ 范围 [{r['d_min']:+.0f},{r['d_max']:+.0f}]｜被选中那格 Δ 均值 {r['d_best_mean']:+.2f}")
    L.append("")
    L.append("── ④ 机制（两臂机会是否均等 / 落点偏好）────────────────────────")
    for r in curve:
        L.append(f"H={r['H']:<3d} 闪电次数/局 A {r['casts_a']:.2f} vs B {r['casts_b']:.2f}"
                 f"（相对差 {r['casts_rel']*100:.1f}%）｜击杀/局 A {r['kills_a']:.1f} vs B {r['kills_b']:.1f}"
                 f"｜命中/次 A {r['n_hit_a']:.2f} vs B {r['n_hit_b']:.2f}"
                 f"｜到己方基地 A {r['dist_own_a']:.1f} vs B {r['dist_own_b']:.1f}")
    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hs", type=int, nargs="+", default=[8, 16, 24, 32, 48, 64])
    ap.add_argument("--base", default="rule", help="对照臂：rule / net / s1hp<H>")
    ap.add_argument("--seeds", type=int, default=64, help="每个批次的 seed 数（× 2 座位）")
    ap.add_argument("--start-seeds", type=int, nargs="+", default=[41000, 51000],
                    help="每个批次的起始 seed（两个独立批次同向才算稳）")
    ap.add_argument("--s1-topk", type=int, default=24)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = Path(a.out or f"training_history/runs/lb_lightning_s1hp_sweep_vs_{a.base}")
    out.mkdir(parents=True, exist_ok=True)
    arm_sha = hashlib.sha256(Path(_s1.__file__).read_bytes()).hexdigest()
    print(f"[sweep] s1hp 臂实际加载：{_s1.__file__}  sha256={arm_sha[:16]}", flush=True)
    t0 = time.time()
    curve, per_batch = [], {}
    for H in a.hs:
        a_spec = f"s1hp{int(H)}"
        all_rows, batch_lines = [], []
        for st_seed in a.start_seeds:
            t1 = time.time()
            rows = run_group(a_spec, a.base, int(st_seed), a.seeds, a.workers, a.s1_topk)
            s = summarize_ab(rows)
            ln = _line(H, s)
            ln["batch_start_seed"] = int(st_seed)
            batch_lines.append(ln)
            all_rows.extend(rows)
            print(f"[sweep] {a_spec} vs {a.base}  batch {st_seed}: "
                  f"{ln['a_wins']}/{ln['n']} = {ln['win_rate']*100:.1f}% "
                  f"[{ln['ci95'][0]*100:.1f},{ln['ci95'][1]*100:.1f}] "
                  f"Δhp {ln['dhp']:+.2f}±{ln['dhp_half']:.2f}  "
                  f"并列 {ln['tie_rate']*100:.1f}%  {ln['ms_dec']:.1f} ms/决策  "
                  f"({time.time()-t1:.0f}s)", flush=True)
            d = out / a_spec
            d.mkdir(parents=True, exist_ok=True)
            with (d / f"rows_{st_seed}.jsonl").open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s_all = summarize_ab(all_rows)
        ln = _line(H, s_all)
        curve.append(ln)
        per_batch[H] = batch_lines
        d = out / a_spec
        with (d / "rows.jsonl").open("w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (d / "summary.json").write_text(json.dumps(s_all, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
        print(f"[sweep] {a_spec} vs {a.base}  **合并 n={ln['n']}**: "
              f"{ln['a_wins']}/{ln['n']} = {ln['win_rate']*100:.1f}% "
              f"[{ln['ci95'][0]*100:.1f},{ln['ci95'][1]*100:.1f}] "
              f"Δhp {ln['dhp']:+.2f}±{ln['dhp_half']:.2f}  "
              f"并列 {ln['tie_rate']*100:.1f}%  {ln['ms_dec']:.1f} ms/决策", flush=True)

    txt = report(curve, a.base, a, time.time() - t0)
    print("\n" + txt, flush=True)
    (out / "dose.json").write_text(json.dumps(dict(base=a.base, curve=curve,
                                                   per_batch={str(k): v for k, v in per_batch.items()},
                                                   arm_file=str(_s1.__file__), arm_sha256=arm_sha,
                                                   argv=" ".join(sys.argv)),
                                             ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "dose.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"\n[sweep] 已写 {out}/dose.json + dose.txt + s1hp<H>/{{rows,summary}}.jsonl", flush=True)

    worst = max(curve, key=lambda r: r["bad_cell"] + r["engine_reject"] + r["apply_fail"])
    if worst["bad_cell"] + worst["engine_reject"] + worst["apply_fail"] > 0:
        print(f"!! 警告：H={worst['H']} 有非法格/引擎拒收/clone can_apply 失败 ⇒ 合法性口径出问题",
              flush=True)
    if max(r["casts_rel"] for r in curve) > 0.10:
        print("!! 警告：某组两臂闪电次数相对差 > 10% ⇒ 按 bug 查", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
