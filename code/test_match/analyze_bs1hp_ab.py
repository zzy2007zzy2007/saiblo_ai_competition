# -*- coding: utf-8 -*-
"""`docs/build_s1hp_vs_rule_20261117.md` 的读数助手：**只读 `rows.jsonl`**，不重跑对局。

打印四件事（文档 §2.3/§2.4/§2.5/§2.6/§3.2/§3.5 的数都出自这里）：

1. **批间一致性**：按 seed 前后各半，各自的胜率 + Wilson CI + Δhp 配对；
2. **逐 seed Δhp 分布**：min / 四分位 / max / 正零负计数；
3. **复现性**：把冒烟批（`_tmp_smoke_*`，若存在）与主批的同一 `(seed, 座位)` 逐字段比对
   （排除墙钟字段）；目录不在就跳过；
4. **三角形闭合**（Δhp 可加性检验）+ **建塔次数 vs 塔损** + **Δ 表体检汇总**（跨组）。

用法：
    python code/test_match/analyze_bs1hp_ab.py
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import lb_build_common as C                                        # noqa: E402


def load(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def half_split(rows, tag):
    by_seed = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)
    seeds = sorted(by_seed)
    h1, h2 = seeds[: len(seeds) // 2], seeds[len(seeds) // 2:]
    out = {}
    for name, ss in (("前半", h1), ("后半", h2)):
        sub = [r for r in rows if int(r["seed"]) in set(ss)]
        n = len(sub)
        w = sum(1 for r in sub if r["win_a"])
        lo, hi = C.wilson_ci(w, n)
        d = [statistics.mean(x["margin_a"] for x in by_seed[s]) for s in ss]
        m, hh, _ = C.mean_ci(d)
        out[name] = dict(seeds=f"{ss[0]}-{ss[-1]}", n=n, wins=w, rate=w / n,
                         ci=[lo, hi], dh=m, dh_ci=hh)
    print(f"\n[{tag}] 批间一致性（按 seed 前后各半）")
    for k, v in out.items():
        print(f"  {k} seed {v['seeds']}: {v['wins']}/{v['n']} = {v['rate']*100:.1f}% "
              f"[{v['ci'][0]*100:.1f},{v['ci'][1]*100:.1f}]  Δhp {v['dh']:+.2f}±{v['dh_ci']:.2f}")
    return out


def main():
    dirs = {
        "bs1hp32_vs_rule": "lb_build_bs1hp32_vs_rule",
        "bs1hp32_vs_e3": "lb_build_bs1hp32_vs_e3",
        "bs1hp64_vs_rule": "lb_build_bs1hp64_vs_rule",
        "bs1hp32K8_vs_rule": "lb_build_bs1hp32K8_vs_rule",
    }
    data = {k: load(ROOT / "training_history" / "runs" / v / "rows.jsonl")
            for k, v in dirs.items()}

    for k, rows in data.items():
        half_split(rows, k)

    # ── 逐 seed Δhp 分布（配对单位）
    print("\n[逐 seed Δhp 分布]")
    for k, rows in data.items():
        by_seed = {}
        for r in rows:
            by_seed.setdefault(int(r["seed"]), []).append(r["margin_a"])
        d = sorted(statistics.mean(v) for v in by_seed.values())
        q = lambda p: d[min(len(d) - 1, int(round(p * (len(d) - 1))))]
        print(f"  {k:22s} n={len(d)} min {d[0]:+.1f} p25 {q(.25):+.1f} 中位 {q(.5):+.1f} "
              f"p75 {q(.75):+.1f} max {d[-1]:+.1f} | 正/零/负 "
              f"{sum(1 for x in d if x>0)}/{sum(1 for x in d if x==0)}/{sum(1 for x in d if x<0)}")

    # ── 复现性：冒烟批（seeds 42000/42001，独立进程、独立时间）vs 主批
    print("\n[复现性：冒烟批 vs 主批（同 seed/座位，除墙钟字段外逐一比对）]")
    TIME_KEYS = {"dec_ms_sum", "dec_ms_p50", "dec_ms_p95", "shadow_ms_sum", "ms"}

    def strip(r):
        r = json.loads(json.dumps(r))
        r.pop("ms", None)
        for side in ("A", "B"):
            for kk in list(r[side]):
                if kk in TIME_KEYS or kk == "arm_stats":
                    r[side].pop(kk)
        return r

    smoke25 = load(ROOT / "_tmp_smoke_bs1hp2" / "rows.jsonl") if (
        ROOT / "_tmp_smoke_bs1hp2" / "rows.jsonl").exists() else None
    smokek8 = load(ROOT / "_tmp_smoke_bs1hpk8" / "rows.jsonl") if (
        ROOT / "_tmp_smoke_bs1hpk8" / "rows.jsonl").exists() else None
    pairs = [("bs1hp32_vs_rule", smoke25), ("bs1hp32K8_vs_rule", smokek8)]
    for tag, sm in pairs:
        if sm is None:
            print(f"  {tag}: 跳过（没有冒烟批目录；重跑 "
                  f"`--a bs1hp32 --b rule --seeds 2 --workers 1 --out _tmp_smoke_bs1hp2`）")
            continue
        main = data[tag]
        idx = {(r["seed"], r["a_seat"]): r for r in main}
        same = cmp = 0
        for r in sm:
            key = (r["seed"], r["a_seat"])
            if key not in idx:
                continue
            cmp += 1
            same += int(json.dumps(strip(r), sort_keys=True)
                        == json.dumps(strip(idx[key]), sort_keys=True))
        print(f"  {tag}: {same}/{cmp} 局逐字段相同" + ("  ✅" if cmp and same == cmp else ""))

    # ── 三角形闭合（Δhp 可加性）
    print("\n[三角形闭合]  Δhp(bs1hp32−rule) − Δhp(e3−rule) 应 ≈ Δhp(bs1hp32−e3)")
    S = {k: json.loads((ROOT / "training_history" / "runs" / v / "summary.json").read_text("utf-8"))
         for k, v in dirs.items() if (ROOT / "training_history" / "runs" / v / "summary.json").exists()}
    for k, v in S.items():
        print(f"  {k:22s} 胜率 {v['a_win_rate']*100:.1f}%  Δhp {v['dhcp_paired']['mean']:+.2f} "
              f"± {v['dhcp_paired']['ci95_half']:.2f}")
    # e3 vs rule 的历史读数（docs/build_landing_ab_20261117.md §2.2，合并 256 局）
    E3_RULE = -1.24
    d_bs_rule = S["bs1hp32_vs_rule"]["dhcp_paired"]["mean"]
    d_bs_e3 = S["bs1hp32_vs_e3"]["dhcp_paired"]["mean"]
    pred = d_bs_rule - E3_RULE
    print(f"  预测 bs1hp−e3 = {d_bs_rule:+.2f} − ({E3_RULE:+.2f}) = {pred:+.2f}；"
          f"实测 {d_bs_e3:+.2f} ⇒ 差 {d_bs_e3-pred:+.2f} HP")

    # ── 建塔次数/塔损（解释 >10% 相对差）
    print("\n[建塔次数 vs 终局塔数（= 塔损）]")
    for k, rows in data.items():
        bs = statistics.mean(r["A"]["builds"] for r in rows)
        tw = statistics.mean(r["A"]["towers_end"] for r in rows)
        bsB = statistics.mean(r["B"]["builds"] for r in rows)
        twB = statistics.mean(r["B"]["towers_end"] for r in rows)
        print(f"  {k:22s} A 建 {bs:.1f} 存 {tw:.1f} ⇒ 损失 {bs-tw:.1f}｜"
              f"B 建 {bsB:.1f} 存 {twB:.1f} ⇒ 损失 {bsB-twB:.1f}")

    # ── K=1 vs K=8 的 Δ 表对比（同口径、不同臂）
    print("\n[Δ 表体检汇总]")
    for k, rows in data.items():
        st = [r["A"].get("arm_stats") for r in rows
              if isinstance(r["A"].get("arm_stats"), dict) and "error" not in r["A"]["arm_stats"]]
        if not st:
            continue
        n_dec = sum(s["n_dec"] for s in st)
        dn = sum(s["d_n"] for s in st)
        mean = sum(s["d_sum"] for s in st) / dn
        sd = (sum(s["d_sqsum"] for s in st) / dn - mean ** 2) ** 0.5
        print(f"  {st[0]['name']:12s} H={st[0]['horizon']} K={st[0]['n_off']}: "
              f"候选/决策 {statistics.mean(s['n_cells_mean'] for s in st):.1f}｜"
              f"Δ mean {mean:+.3f} sd {sd:.3f}｜"
              f"并列(最大) {sum(s['n_tie_max'] for s in st)/n_dec*100:.1f}%｜"
              f"全并列 {sum(s['n_tie_all'] for s in st)/n_dec*100:.1f}%｜"
              f"不同值 {statistics.mean(s['n_distinct_mean'] for s in st):.1f}｜"
              f"最佳Δ {statistics.mean(s['d_best_mean'] for s in st):+.2f}｜"
              f"与规则同格 {sum(s['n_same_rule'] for s in st)/n_dec*100:.1f}%")


if __name__ == "__main__":
    main()
