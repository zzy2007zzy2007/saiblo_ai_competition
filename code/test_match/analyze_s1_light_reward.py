#!/usr/bin/env python
"""阶段 1 闪电奖励 `AZAI_CAND_LIGHTNING_S1_REWARD` 的 A/B 汇总（2026-11-13）。

把 `_s1_light_reward_ab.sh` 跑出来的三档（λ ∈ {1,2,4}）汇成一张表，读的东西：
  * `value_ab_behavior.json`（`ab_search_modes.py` 出）⇒ A 胜率 / Δhp(A−B) / 行为计数（kills、建塔、
    拆塔、升级、HOLD%、塔数）——churn 判据就看这几列；
  * 每局 `seed<N>_p<side>.log`（`--trace-ops`）⇒ **闪电/局**（主判据之"量"）、命中数；
  * 每臂 dump（`dump_a/`、`dump_b/`）⇒ **能放决策数 / 释放率**（"能放时释放率"，口径同
    `analyze_leaf_lightning_k_lambda.py`：含 op21 的候选 = 能放，选中 = 放了）、落点集中度。
  * 每臂 dump 的 **header** ⇒ `cfg.cand_light_reward`（sanity：A 臂必须 = λ、B 臂 = 0）。

口径复用 `analyze_leaf_lightning_k_lambda.py` 的 `scan_logs` / `scan_dump`（同一批 A/B 的读法），
所以 "闪电/局"、"释放率" 与 lightning_k 那批**可以逐列对比**（对照：K_KILL=0.01 → 62.5%、闪电 +43%）。

用法：
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_s1_light_reward.py \
        --root match_results/s1_light_reward_vs_incumbent_ab_20261113 \
        --rows 1:slr1 2:slr2 4:slr4 \
        --md-out docs/s1_light_reward_ab_20261113.md
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import analyze_leaf_lightning_k_lambda as base          # noqa: E402  （复用 scan_logs / scan_dump）

# lightning_k 那批的对照锚点（`docs/leaf_lightning_k_20261112.md` / `perdecision_ant_value_tuning_20261107.md` §12）
KKILL_RATE = 0.625
KKILL_CAST_UP = 0.43


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def dump_header_rewards(arm_dir: Path) -> dict:
    """读该臂所有 dump 文件的 header：返回 {λ: 文件数}（sanity：一臂应该只有一个 λ）。"""
    seen: dict[float, int] = {}
    for f in sorted(glob.glob(str(arm_dir / "*.jsonl")))[:400]:
        try:
            with open(f, encoding="utf-8") as fh:
                h = json.loads(fh.readline())
        except Exception:                                     # noqa: BLE001
            continue
        if h.get("kind") != "header":
            continue
        v = ((h.get("cfg") or {}).get("cand_light_reward"))
        if v is None:
            continue
        seen[float(v)] = seen.get(float(v), 0) + 1
    return seen


def _m(x) -> float:
    return float(x) if isinstance(x, (int, float)) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="match_results/s1_light_reward_vs_incumbent_ab_20261113")
    ap.add_argument("--rows", default="1:slr1 2:slr2 4:slr4")
    ap.add_argument("--seeds", default="100-115")
    ap.add_argument("--md-out", default="")
    ap.add_argument("--skip-dump", action="store_true",
                    help="只读日志/behavior（dump 很大，跑批期间内存紧张时用；释放率列会显示 nan）")
    a = ap.parse_args()
    root = Path(a.root)
    root = root if root.is_absolute() else REPO / root
    seeds = parse_seeds(a.seeds)

    rows = []

    def _nan_dump() -> dict:
        nan = float("nan")
        return dict(files=0, nlit_dec=0, chosen_lit=0, release=nan, top1=nan, eff=nan,
                    top1_all=nan, n_conc=0, cell_hist={})

    for spec in a.rows.split():
        lam_s, label = spec.split(":", 1)
        g = root / label
        beh = {}
        jf = g / "value_ab_behavior.json"
        if jf.is_file():
            beh = json.loads(jf.read_text(encoding="utf-8"))
        logs = base.scan_logs(g, seeds)
        if a.skip_dump:
            da, db = _nan_dump(), _nan_dump()
            ha, hb = {}, {}
        else:
            da = base.scan_dump(g / "dump_a")
            db = base.scan_dump(g / "dump_b")
            ha, hb = dump_header_rewards(g / "dump_a"), dump_header_rewards(g / "dump_b")
        rows.append(dict(lam=float(lam_s), label=label, beh=beh, A=logs["A"], B=logs["B"],
                         dump_a=da, dump_b=db, hdr_a=ha, hdr_b=hb))

    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    n_games = len(seeds) * 2
    say(f"# 阶段 1 闪电奖励 λ 扫描（root={root.name}，seeds {seeds[0]}-{seeds[-1]} × 2 座位 = "
        f"{n_games} 局/档）")
    say("")
    say("## 1. 主表：胜率 / Δhp / 闪电频率 / 释放率 / 候选池")
    say("")
    say("| λ | A 胜率 | Δhp(A−B) | 闪电/局 A | 闪电/局 B | 相对 B | 能放决策(A) | 释放率(A) | "
        "释放率(B) | 闪电命中数(A) |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        rate = _m(r["beh"].get("rate"))
        dhp = _m(r["beh"].get("dhp_mean"))
        ca = r["A"]["casts"] / max(1, n_games)
        cb = r["B"]["casts"] / max(1, n_games)
        up = (ca / cb - 1.0) * 100 if cb else float("nan")
        say(f"| **{r['lam']:g}** | {rate * 100:.1f}% | {dhp:+.1f} | {ca:.2f} | {cb:.2f} | "
            f"{up:+.0f}% | {r['dump_a']['nlit_dec']} | {r['dump_a']['release'] * 100:.1f}% | "
            f"{r['dump_b']['release'] * 100:.1f}% | {r['A']['hits']:.1f} |")
    say("")
    say(f"对照锚点：K_KILL=0.01 ⇒ 胜率 {KKILL_RATE * 100:.1f}%、闪电 +{KKILL_CAST_UP * 100:.0f}%；"
        f"判据 = A 胜率 >50% / Δhp>0 / 闪电频率与释放率上升。")
    say("")
    say("## 2. churn 判据（A 臂行为计数；B 臂 = 现役同批，用来判「是不是只有 A 变了」）")
    say("")
    say("| λ | 击杀/局 A | 击杀/局 B | 建塔/100 A | 建塔/100 B | 拆塔/100 A | 拆塔/100 B | "
        "升级/100 A | 升级/100 B | HOLD% A | HOLD% B | 塔数 A | 塔数 B |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        beh = r["beh"]

        def m(arm, key):
            return _m((beh.get(arm) or {}).get(key))

        say(f"| **{r['lam']:g}** | {m('A', 'kills'):.1f} | {m('B', 'kills'):.1f} | "
            f"{m('A', 'build_p100'):.2f} | {m('B', 'build_p100'):.2f} | "
            f"{m('A', 'downgrade_p100'):.2f} | {m('B', 'downgrade_p100'):.2f} | "
            f"{m('A', 'upgrade_p100'):.2f} | {m('B', 'upgrade_p100'):.2f} | "
            f"{m('A', 'hold_pct'):.1f} | {m('B', 'hold_pct'):.1f} | "
            f"{m('A', 'towers_mean'):.2f} | {m('B', 'towers_mean'):.2f} |")
    say("")
    say("## 3. sanity：dump header 里每臂实际生效的 λ")
    say("")
    for r in rows:
        say(f"* {r['label']}（期望 A={r['lam']:g}、B=0）：A 臂 header λ 分布 = "
            f"{r['hdr_a']}；B 臂 = {r['hdr_b']}")
    say("")
    say("## 4. 落点集中度（dump 口径，参考；口径限制同 lightning_k 的分析脚本）")
    say("")
    say("| λ | 能放决策 A | 释放率 A | 闪电候选 top-1 访问占比 A | 有效候选数 A | 全候选 top-1 占比 A | 每决策不同落点直方图 A |")
    say("|---|---|---|---|---|---|---|")
    for r in rows:
        da = r["dump_a"]
        say(f"| **{r['lam']:g}** | {da['nlit_dec']} | {da['release'] * 100:.1f}% | {da['top1']:.3f} | "
            f"{da['eff']:.2f} | {da['top1_all']:.3f} | {json.dumps(da['cell_hist'], ensure_ascii=False)} |")
    say("")

    # ── 5. 判据自动裁决（诚实：每格只报"是/否/无数据"，不粉饰）────────────────────
    say("## 5. 判据自动裁决")
    say("")
    say("| λ | 胜率>50% | Δhp>0 | 闪电/局↑ | 释放率↑ | 建塔暴跌? | 拆塔暴涨? | 闪电崩? | 结论 |")
    say("|---|---|---|---|---|---|---|---|---|")

    def _ok(v: float) -> str:
        return "—" if (isinstance(v, float) and v != v) else ("✅" if v else "❌")

    for r in rows:
        beh = r["beh"]
        rate = _m(beh.get("rate"))
        dhp = _m(beh.get("dhp_mean"))
        ca = r["A"]["casts"] / max(1, n_games)
        cb = r["B"]["casts"] / max(1, n_games)
        rel_a = r["dump_a"]["release"]
        rel_b = r["dump_b"]["release"]

        def m(arm, key):
            return _m((beh.get(arm) or {}).get(key))

        # churn 阈值（刻意宽：只抓"暴跌/暴涨"，不到"波动"）
        build_a, build_b = m("A", "build_p100"), m("B", "build_p100")
        down_a, down_b = m("A", "downgrade_p100"), m("B", "downgrade_p100")
        churn_build = (build_b > 0 and build_a < build_b * 0.75)
        churn_down = (down_b > 0 and down_a > down_b * 1.5)
        churn_drop = (cb > 0 and ca < cb * 0.7)
        flags = [_ok(rate > 0.5 if rate == rate else float("nan")),
                 _ok(dhp > 0 if dhp == dhp else float("nan")),
                 _ok(ca > cb if cb else float("nan")),
                 _ok(rel_a > rel_b if (rel_a == rel_a and rel_b == rel_b) else float("nan"))]
        bad = [x for x, b in zip(("建塔暴跌", "拆塔暴涨", "闪电崩"),
                                 (churn_build, churn_down, churn_drop)) if b]
        if any(f == "❌" for f in flags[:2]) or bad:
            concl = "不支持" + (f"（churn: {'/'.join(bad)}）" if bad else "")
        elif all(f == "✅" for f in flags):
            concl = "**支持**（四条全过）"
        else:
            concl = "部分（见左列）"
        say(f"| **{r['lam']:g}** | {flags[0]} | {flags[1]} | {flags[2]} | {flags[3]} | "
            f"{'⚠️ 是' if churn_build else '否'} | {'⚠️ 是' if churn_down else '否'} | "
            f"{'⚠️ 是' if churn_drop else '否'} | {concl} |")
    say("")
    say("⚠️ 裁决口径（写死在脚本里，避免事后挑指标）：胜率>50%、Δhp>0 是**主判据**；闪电/局与释放率"
        "上升是**机制判据**；churn 三条是**否决项**（建塔 < 0.75×B、拆塔 > 1.5×B、闪电/局 < 0.7×B）。")
    say("⚠️ 32 局/档的 2SE ≈ ±18pp，胜率单看 50% 附近分辨不出小效应 ⇒ 三档**一致为正/为负**才算信号；"
        "且本改动的剂量已在冒烟关 D 证明饱和（λ≥0.06 后候选池层面不再变化）⇒ 三档之间**不应**出现剂量效应。")
    say("")

    if a.md_out:
        p = Path(a.md_out)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n[md] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
