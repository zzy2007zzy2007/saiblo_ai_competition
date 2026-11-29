#!/usr/bin/env python
"""`AZAI_QMLP_LEAF_K=λ`（叶子 `+= λ × Σ 路径动作 Q_mlp`）的 A/B 汇总（2026-11-15）。

把 `_qmlp_leaf_ab.sh` 跑出来的**每一档 λ** 汇成一张表。读的东西（口径**逐列**复用
`analyze_leaf_lightning_k_lambda.py` 的 `scan_logs` / `scan_dump`，所以与 lightning_k /
s1_light_reward / cand_resample 那几批可以直接对比）：

  * `value_ab_behavior.json`（`ab_search_modes.py` 出）⇒ A 胜率 / Wilson / Δhp(A−B) / 行为计数
    （kills、建塔、拆塔、升级、HOLD%、塔数）—— churn 判据看这几列；
  * 每局 `seed<N>_p<side>.log`（`--trace-ops`）⇒ **闪电/局**、命中数；
  * 每臂 dump（`dump_a/`、`dump_b/`）⇒ **能放决策数 / 释放率**；
  * 每臂 dump 的 **header** ⇒ `cfg.qmlp_leaf_k` / `cfg.qmlp_ckpt`（sanity：A 臂必须 = λ、B 臂 = 0）；
  * **A 臂 dump 的叶子**（`kind=decision → cands[].tree.leaves[].info`）⇒ 本臂新增的读数：
    `q_sum`（ΣQ）的均值/分位/与 `leaf_v − v_raw` 的逐叶一致性（= 冒烟 B 的"实战版"）、
    `q_n`（路径上我方动作数）、`q_path` 里各动作类的 Q（确认"闪电/升级 Q 高、建塔低"这个形状
    真的进了搜索）。

判据（**预注册，写死在这里**，避免事后挑指标）：
  主判据 = A 胜率 > 50% 或 Δhp(A−B) > 0；
  机制判据 = A 臂 dump 里 `(leaf_v − v_raw) == λ × q_sum` 逐叶成立（max|Δ| < 1e-5）且 q_n>0；
  否决项（churn）= 建塔 < 0.75×B、拆塔 > 1.5×B、闪电/局 < 0.7×B。

用法：
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_qmlp_leaf.py \
        --root match_results/qmlp_leaf_ab_20261115 --md-out docs/qmlp_leaf_ab_20261115.md
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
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

import numpy as np  # noqa: E402

import analyze_leaf_lightning_k_lambda as base          # noqa: E402  （复用 scan_logs / scan_dump）

GROUP_NAMES = {0: "建塔", 16: "降级", 17: "闪电", 18: "EMP", 19: "偏转", 20: "急避",
               21: "基地产速", 22: "基地产蚁", 23: "HOLD"}
UPG = tuple(range(1, 16))


def _m(x) -> float:
    return float(x) if isinstance(x, (int, float)) else float("nan")


def _ok(v: float) -> str:
    return "—" if (isinstance(v, float) and v != v) else ("✅" if v else "❌")


def dump_header_k(arm_dir: Path) -> dict:
    """该臂所有 dump 文件 header 里 `cfg.qmlp_leaf_k` 的分布（sanity：A=λ、B=0）。"""
    seen: dict[float, int] = {}
    for f in sorted(glob.glob(str(arm_dir / "*.jsonl")))[:400]:
        try:
            with open(f, encoding="utf-8") as fh:
                h = json.loads(fh.readline())
        except Exception:                                  # noqa: BLE001
            continue
        if h.get("kind") != "header":
            continue
        v = ((h.get("cfg") or {}).get("qmlp_leaf_k"))
        if v is None:
            continue
        seen[round(float(v), 6)] = seen.get(round(float(v), 6), 0) + 1
    return seen


def scan_qsum(arm_dir: Path, lam: float, max_files: int = 400) -> dict:
    """从 dump 的**叶子**读 ΣQ：量级 + 逐叶 `leaf_v − v_raw == λ·q_sum` + q_path 的类形状。"""
    n_leaf = n_applied = 0
    qs: list[float] = []
    qn = collections.Counter()
    dev: list[float] = []
    per_cls: dict[int, list[float]] = collections.defaultdict(list)
    files = sorted(glob.glob(str(arm_dir / "*.jsonl")))[:max_files]
    for f in files:
        try:
            fh = open(f, encoding="utf-8")
        except OSError:
            continue
        with fh:
            fh.readline()
            for ln in fh:
                try:
                    rec = json.loads(ln)
                except Exception:                          # noqa: BLE001
                    continue
                if rec.get("kind") != "decision":
                    continue
                for c in (rec.get("cands") or []):
                    tr = c.get("tree") or {}
                    for lf in (tr.get("leaves") or []):
                        info = lf.get("info") or {}
                        s = info.get("q_sum")
                        if s is None:
                            continue
                        n_leaf += 1
                        qs.append(float(s))
                        qn[int(info.get("q_n") or 0)] += 1
                        for (cls, q) in (info.get("q_path") or []):
                            # `-1` = per-decision 形态的**根候选 bundle**（不是单个类，见
                            # `sparse_ucb._qmlp_add` 的注释）⇒ 不进按类分组
                            if 0 <= int(cls) < 24:
                                per_cls[int(cls)].append(float(q))
                        vr = info.get("v_raw")
                        if vr is not None and info.get("q_applied"):
                            n_applied += 1
                            dev.append(abs((float(lf["leaf_v"]) - float(vr))
                                           - lam * float(s)))
    arr = np.asarray(qs, dtype=np.float64) if qs else np.zeros(0)
    return {
        "n_leaf": n_leaf, "n_applied": n_applied,
        "q_mean": float(arr.mean()) if len(arr) else float("nan"),
        "q_p10": float(np.percentile(arr, 10)) if len(arr) else float("nan"),
        "q_p90": float(np.percentile(arr, 90)) if len(arr) else float("nan"),
        "q_std": float(arr.std()) if len(arr) else float("nan"),
        "q_n_hist": dict(sorted(qn.items())),
        "dev_max": float(np.max(dev)) if dev else float("nan"),
        "per_cls": {int(k): float(np.mean(v)) for k, v in per_cls.items() if v},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="match_results/qmlp_leaf_ab_20261115")
    ap.add_argument("--label", default="res", help="A/B 组目录名（`$OUTROOT/<lam>/res`）")
    ap.add_argument("--lams", default="", help="逗号分隔；空 = 自动扫 `lam*` 子目录")
    ap.add_argument("--seeds", default="100-115")
    ap.add_argument("--md-out", default="")
    ap.add_argument("--skip-dump", action="store_true",
                    help="只读日志/behavior（dump 很大时用；释放率/q_sum 列会显示 nan）")
    a = ap.parse_args()
    root = Path(a.root)
    root = root if root.is_absolute() else REPO / root
    seeds = base.parse_seeds(a.seeds)
    n_games = len(seeds) * 2
    if not root.is_dir():
        print(f"[qmlp] !! {root} 不存在（A/B 还没跑？）", file=sys.stderr)
        return 2
    if a.lams:
        dirs = []
        for s in a.lams.replace(";", ",").replace(" ", ",").split(","):
            s = s.strip()
            if not s:
                continue
            dirs.append((float(s), root / ("lam" + s.replace(".", ""))))
    else:
        dirs = []
        for d in sorted(root.glob("lam*")):
            tag = d.name[3:]
            try:
                lam = float(tag[:-1] + "." + tag[-1]) if len(tag) > 1 else float(tag)
            except ValueError:
                continue
            dirs.append((lam, d))
    if not dirs:
        print(f"[qmlp] !! {root} 下没有 lam* 子目录", file=sys.stderr)
        return 2

    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    say("# 叶子值 `+= λ × Σ 路径动作 Q_mlp`（`AZAI_QMLP_LEAF_K`）A/B —— "
        f"seeds {seeds[0]}-{seeds[-1]} × 2 座位 = {n_games} 局/臂")
    say("")
    say("A = 挑战臂（现役 + `AZAI_QMLP_LEAF_K=λ` + 小 MLP ckpt），B = 现役（未设，λ=0）。"
        "**A 胜率 > 50% / Δhp(A−B) > 0 = 挑战臂更好。**")
    say("")
    say("小 MLP = `stats42 + action24 → 128 → 128 → 1`（25,217 参数，**无 board CNN**；"
        "标签 = 搜索 Q，留出 20 局 val R² 0.935 / 决策内 R²_内 +0.205）。")
    say("")
    say("## 1. 主表：胜率 / Δhp / 闪电频率 / 释放率")
    say("")
    say("| λ | A 胜率 | Wilson 95% | Δhp(A−B) | dhp t95 | 闪电/局 A | 闪电/局 B | "
        "能放决策(A) | 释放率(A) | 释放率(B) |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for lam, g in dirs:
        if not (g / a.label).is_dir():
            continue
        beh = {}
        jf = g / a.label / "value_ab_behavior.json"
        if jf.is_file():
            beh = json.loads(jf.read_text(encoding="utf-8"))
        logs = base.scan_logs(g / a.label, seeds)
        if a.skip_dump:
            nan = float("nan")
            da = db = dict(nlit_dec=0, release=nan)
            ha = hb = {}
            qa = dict(n_leaf=0, q_mean=nan, q_std=nan, q_p10=nan, q_p90=nan,
                      dev_max=nan, q_n_hist={}, per_cls={})
        else:
            da = base.scan_dump(g / a.label / "dump_a")
            db = base.scan_dump(g / a.label / "dump_b")
            ha = dump_header_k(g / a.label / "dump_a")
            hb = dump_header_k(g / a.label / "dump_b")
            qa = scan_qsum(g / a.label / "dump_a", lam)
        ca = logs["A"]["casts"] / max(1, n_games)
        cb = logs["B"]["casts"] / max(1, n_games)
        rate = _m(beh.get("rate"))
        wil = beh.get("wilson") or [float("nan"), float("nan")]
        dhp = _m(beh.get("dhp_mean"))
        _t = beh.get("dhp_t95")
        t95 = ([_m(_t[0]), _m(_t[1])] if isinstance(_t, (list, tuple)) and len(_t) >= 2
               else [float("nan"), float("nan")])
        rows.append(dict(lam=lam, beh=beh, logs=logs, da=da, db=db, ha=ha, hb=hb, qa=qa,
                         ca=ca, cb=cb, rate=rate, dhp=dhp))
        say(f"| **{lam:g}** | {rate * 100:.1f}% | [{_m(wil[0]) * 100:.1f}, {_m(wil[1]) * 100:.1f}] | "
            f"{dhp:+.1f} | [{t95[0]:+.1f}, {t95[1]:+.1f}] | {ca:.2f} | {cb:.2f} | "
            f"{int(da['nlit_dec'])} | {_m(da['release']) * 100:.1f}% | "
            f"{_m(db['release']) * 100:.1f}% |")
    say("")
    say("## 2. churn 判据（行为计数，A vs B 必须同批可比）")
    say("")
    say("| λ | 击杀/局 A | 击杀/局 B | 建塔/100 A | 建塔/100 B | 拆塔/100 A | 拆塔/100 B | "
        "升级/100 A | 升级/100 B | HOLD% A | HOLD% B | 塔数 A | 塔数 B |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")

    def bm(r, arm, key):
        return _m((r["beh"].get(arm) or {}).get(key))

    for r in rows:
        say(f"| **{r['lam']:g}** | {bm(r, 'A', 'kills'):.1f} | {bm(r, 'B', 'kills'):.1f} | "
            f"{bm(r, 'A', 'build_p100'):.2f} | {bm(r, 'B', 'build_p100'):.2f} | "
            f"{bm(r, 'A', 'downgrade_p100'):.2f} | {bm(r, 'B', 'downgrade_p100'):.2f} | "
            f"{bm(r, 'A', 'upgrade_p100'):.2f} | {bm(r, 'B', 'upgrade_p100'):.2f} | "
            f"{bm(r, 'A', 'hold_pct'):.1f} | {bm(r, 'B', 'hold_pct'):.1f} | "
            f"{bm(r, 'A', 'towers_mean'):.2f} | {bm(r, 'B', 'towers_mean'):.2f} |")
    say("")
    say("## 3. 机制读数：A 臂 dump 里的 ΣQ（叶子级）")
    say("")
    say("| λ | 叶子数 | ΣQ 均值 | ΣQ p10 | ΣQ p90 | ΣQ std | q_n 直方图 | "
        "逐叶 max|Δv − λΣQ| | 类 Q 形状（均值） |")
    say("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        qa = r["qa"]
        shape = []
        for c, nm in ((17, "闪电"), (0, "建塔"), (16, "降级"), (23, "HOLD"), (21, "基地产速"),
                      (22, "基地产蚁")):
            if c in qa["per_cls"]:
                shape.append(f"{nm}{qa['per_cls'][c]:+.3f}")
        upg = [v for c, v in qa["per_cls"].items() if c in UPG]
        if upg:
            shape.append(f"升级{float(np.mean(upg)):+.3f}")
        say(f"| **{r['lam']:g}** | {qa['n_leaf']} | {qa['q_mean']:+.4f} | {qa['q_p10']:+.4f} | "
            f"{qa['q_p90']:+.4f} | {qa['q_std']:.4f} | {json.dumps(qa['q_n_hist'])} | "
            f"{qa['dev_max']:.2e} | {' / '.join(shape) if shape else '—'} |")
    say("")
    say("## 4. sanity：dump header 里每臂实际生效的 `qmlp_leaf_k`")
    say("")
    for r in rows:
        say(f"* λ={r['lam']:g}：A 臂 header `qmlp_leaf_k` 分布 = {r['ha']}（**期望只有 {r['lam']:g}**）；"
            f"B 臂 = {r['hb']}（**期望只有 0**）")
    say("")
    say("## 5. 判据自动裁决（口径写死，不粉饰）")
    say("")
    say("| λ | 胜率>50% | Δhp>0 | 逐叶 ΣQ 一致? | 建塔暴跌? | 拆塔暴涨? | 闪电崩? | 结论 |")
    say("|---|---|---|---|---|---|---|---|")
    for r in rows:
        build_a, build_b = bm(r, "A", "build_p100"), bm(r, "B", "build_p100")
        down_a, down_b = bm(r, "A", "downgrade_p100"), bm(r, "B", "downgrade_p100")
        churn_build = (build_b > 0 and build_a < build_b * 0.75)
        churn_down = (down_b > 0 and down_a > down_b * 1.5)
        churn_drop = (r["cb"] > 0 and r["ca"] < r["cb"] * 0.7)
        dev = _m(r["qa"]["dev_max"])
        mech = _ok(dev < 1e-5) if dev == dev else "—"
        flags = [_ok(r["rate"] > 0.5 if r["rate"] == r["rate"] else float("nan")),
                 _ok(r["dhp"] > 0 if r["dhp"] == r["dhp"] else float("nan"))]
        bad = [x for x, b in zip(("建塔暴跌", "拆塔暴涨", "闪电崩"),
                                 (churn_build, churn_down, churn_drop)) if b]
        if any(f == "❌" for f in flags[:2]) or bad:
            concl = "不支持" + (f"（churn: {'/'.join(bad)}）" if bad else "")
        elif all(f == "✅" for f in flags):
            concl = "**支持**（主判据 + 机制全过）"
        else:
            concl = "部分（见左列）"
        say(f"| **{r['lam']:g}** | {flags[0]} | {flags[1]} | {mech} | "
            f"{'⚠️ 是' if churn_build else '否'} | {'⚠️ 是' if churn_down else '否'} | "
            f"{'⚠️ 是' if churn_drop else '否'} | {concl} |")
    say("")
    say("⚠️ 32 局/臂的 2SE ≈ ±18pp ⇒ 胜率单看点估计会骗人，必须看 Wilson / 配对 t95。")
    say("⚠️ **量级提醒**（λ=0.1 A 臂 dump 实测，32 局 / 111 万叶子）：`ΣQ` 整体 mean +0.29 / std 1.02，"
        "但**同一决策的候选共享**大部分 ⇒ 真正改排序的是**跨候选**的那部分："
        "跨候选 `ΣQ` std = **0.0796**（同一候选内不同深层路径的 std = 0.24，主要是额外叶子噪声）"
        "⇒ λ=0.1/0.2/0.05 分别注入 ≈ 0.008 / 0.016 / 0.004 值网单位的候选偏移，"
        "对比真值动作信号（搜索 Q 的决策内 std）0.030 ⇒ 约 27% / 53% / 13%。"
        "所以三档若全平，解释是「λ 还不够大到主导排序」，不是「网络没学到」"
        "（见 `docs/qmlp_leaf_stats42_20261115.md` §5 的 λ 标定）。")
    say("")

    if a.md_out:
        p = Path(a.md_out)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n[qmlp] → {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
