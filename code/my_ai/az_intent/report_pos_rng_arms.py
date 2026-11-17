# -*- coding: utf-8 -*-
"""把多个 `train_pos_rng.py` 的 `.json` 汇总成**一张臂对照表**（2×2 扫或任意多臂）。

为什么单独一个脚本：`train_pos_rng.py` 的 report 是"单臂详细报告"，横比多臂时会把同一张
配对表重复 N 遍、很难读。这里只抽**横比需要的列**，并强制带上三个判别读数
（塌缩判别 `pattern_std` / `ρ vs incumbent`、CE 地板 `ln 12`、in-sample vs OOF、天花板）。

用法：
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
& $py code/my_ai/az_intent/report_pos_rng_arms.py `
    --outs training_history/pos_rng/armH1,training_history/pos_rng/armH2,training_history/pos_rng/armU1,training_history/pos_rng/armU2 `
    --names "H1 head β2=.999,H2 head β2=.9,U1 unfreeze1 β2=.999,U2 unfreeze1 β2=.9" `
    --out training_history/pos_rng/arms_table.txt
```
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _f(x, nd=3, sign=True):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "nan"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outs", required=True, help="逗号分隔的 report 前缀（对应 <out>.json）")
    ap.add_argument("--names", default="", help="逗号分隔的臂名（默认用目录名）")
    ap.add_argument("--key", default="", help="取哪个配置的读数（默认取该 json 里主口径 = 第一个 *_tau0.5）")
    ap.add_argument("--out", default="", help="把表也写进这个文件")
    args = ap.parse_args()

    outs = [Path(s.strip()) for s in args.outs.split(",") if s.strip()]
    names = [s.strip() for s in args.names.split(",") if s.strip()]
    L: list = []
    W = L.append

    rows = []
    for i, p in enumerate(outs):
        j = json.loads(Path(str(p) + ".json").read_text(encoding="utf-8"))
        name = names[i] if i < len(names) else p.name
        key = args.key
        if not key:
            cands = [k for k in j["table"] if k.endswith("_tau0.5")]
            key = cands[0] if cands else list(j["table"])[0]
        a = j["table"][key]["a12"]
        v = j["verdicts"].get(f"{key}|12 格", {})
        dg = (j.get("diag") or {}).get(key) or {}
        ins = (j.get("insample") or {})
        scope = key.split("_tau")[0]
        # in-sample 的 scope 名不一定等于 key 前缀（unfreeze1 vs unfreeze）
        insk = None
        for k in ins:
            if scope.startswith(k) or k == scope:
                insk = k
        insv = ins.get(insk or "", {})
        ce = (j.get("curves") or {}).get(key) or {}
        tr = va = float("nan")
        if ce.get("tr_ce"):
            tr = sum(f[-1] for f in ce["tr_ce"]) / len(ce["tr_ce"])
            va = sum(f[-1] for f in ce["va_ce"]) / len(ce["va_ce"])
        rows.append(dict(name=name, key=key, a=a, v=v, dg=dg, ins=insv, tr=tr, va=va,
                         data=j["data"], n_dp=j["n_dp"], n_games=j["n_games"],
                         ceiling={(r["k_sel"]): r for r in j["ceiling"]["rows"]},
                         inc=j["incumbent"]["a12"], cfg=j.get("cfg") or {}))

    W("=" * 138)
    W("位置网 v3：多臂对照表（OOF，按局 5 折；**主指标 = 捕获率 / ρ**；全部 vs 同一个 incumbent）")
    W("=" * 138)
    for r in rows[:1]:
        W(f"# data={r['data']}  {r['n_games']} 局 / {r['n_dp']} dp   配置键={r['key']}")

    W("")
    W("## 1 主读数（12 格口径）")
    W(f"  {'臂':<26}{'ρ 中位':>9}{'ρ 均值':>9}{'捕获率 中位':>12}{'捕获率 均值':>12}"
      f"{'分位':>7}{'top1':>7}{'HP 增益':>9}{'vs8':>8}{'val CE':>8}")
    for r in rows:
        a = r["a"]
        W(f"  {r['name']:<26}{_f(a['rho']['med']):>9}{_f(a['rho']['mean']):>9}"
          f"{_f(a['cap']['med']):>12}{_f(a['cap']['mean']):>12}"
          f"{a['pct']['med']:>7.3f}{a['hit']['mean'] * 100:>6.1f}%{_f(a['gain']['mean']):>9}"
          f"{_f(a.get('gain_r8', {}).get('mean', float('nan'))):>8}{_f(r['va'], 4):>8}")
    W(f"  {'incumbent':<26}{_f(rows[0]['inc']['rho']['med']):>9}{_f(rows[0]['inc']['rho']['mean']):>9}"
      f"{_f(rows[0]['inc']['cap']['med']):>12}{_f(rows[0]['inc']['cap']['mean']):>12}"
      f"{rows[0]['inc']['pct']['med']:>7.3f}{rows[0]['inc']['hit']['mean'] * 100:>6.1f}%"
      f"{_f(rows[0]['inc']['gain']['mean']):>9}{'nan':>8}{'nan':>8}")

    W("")
    W("## 2 配对 Δ vs incumbent（按局 cluster bootstrap 95% CI）")
    W(f"  {'臂':<26}{'Δ捕获率':>10}{'95% CI':>22}{'Δρ':>9}{'95% CI':>22}{'改善 dp':>8}{'判据':>8}")
    for r in rows:
        v = r["v"]
        if not v:
            continue
        ok = "✅" if v.get("pass_") else "❌"
        cci, rci = v["cap_ci"], v["rho_ci"]
        W(f"  {r['name']:<26}{_f(v['d_cap_mean']):>10}"
          f"{f'[{cci[0]:+.3f},{cci[1]:+.3f}]':>22}"
          f"{_f(v['d_rho']):>9}{f'[{rci[0]:+.3f},{rci[1]:+.3f}]':>22}"
          f"{'':>8}{ok:>8}")

    W("")
    W("## 3 三个判别读数（塌缩 / CE 地板 / 瓶颈）")
    W(f"  {'臂':<26}{'pattern_std':>12}{'ρ vs inc':>10}{'level_std':>10}{'within_spread':>14}"
      f"{'train CE':>9}{'val CE':>8}{'CE 地板':>8}{'in-sample ρ':>12}{'in-sample 捕获率':>16}")
    floor = math.log(12.0)
    for r in rows:
        dg, ins = r["dg"], r["ins"]
        a = r["a"]
        W(f"  {r['name']:<26}{dg.get('pattern_std', float('nan')):>12.4f}"
          f"{_f(dg.get('rho_vs_inc', float('nan'))):>10}{dg.get('level_std', float('nan')):>10.3f}"
          f"{dg.get('within_spread', float('nan')):>14.3f}"
          f"{_f(r['tr'], 4):>9}{_f(r['va'], 4):>8}{floor:>8.3f}"
          f"{_f((ins.get('a12') or {}).get('rho', {}).get('med', float('nan'))):>12}"
          f"{_f((ins.get('a12') or {}).get('cap', {}).get('med', float('nan'))):>16}")
    W(f"  读法：`pattern_std` 明显 >0 且 `ρ vs inc` <1 ⇒ **没塌缩**（排序真的随局面变）；"
      f"反之为先验型塌缩。")
    W(f"        `val CE` 与地板 {floor:.4f} 比较：**撞地板 ≠ 塌缩**（见 docs/beta2_collapse_audit_20261102.md §2.4）。")
    W("        `in-sample` 远高于 OOF ⇒ 数据瓶颈；in-sample ≈ OOF 且都远低于天花板 ⇒ 表示瓶颈。")

    W("")
    W("## 4 天花板（同一份数据，split-half：K_sel 条流选 / 其余评）")
    for r in rows[:1]:
        for k in sorted(r["ceiling"]):
            c = r["ceiling"][k]
            W(f"  K_sel={k:<3} 捕获率 均值 {_f(c['cap_mean'])} 中位 {_f(c['cap_med'])}  "
              f"split-half ρ 均值 {_f(c['rho_mean'])}")
        W(f"  ⇒ OOF 捕获率相对天花板（K=64）的比例："
          + "；".join(f"{r2['name']} {_f(r2['a']['cap']['med'] / r2['ceiling'][64]['cap_med'] * 100, 0, False)}%"
                      for r2 in rows))

    W("")
    W("## 5 结论位（人工填一句话）")
    rep = "\n".join(L)
    print(rep, flush=True)
    if args.out:
        Path(args.out).write_text(rep + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
