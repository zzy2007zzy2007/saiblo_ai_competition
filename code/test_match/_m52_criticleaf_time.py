"""**M52 读数**：从 `match_results/ladder_logs/<TAG>/stderr/*.stderr.log` 里抽
**每决策耗时**（p50/p95/max）与 critic 叶子的自证行（`[leaf] 统计 ... n_states=...`），按臂聚合。

只读日志，不跑对局、不改任何东西（胜负/配对/Δhp 仍由 `_m51_tiebreak_ab.py` 报，两边口径不重叠）。

用法：
    python code/test_match/_m52_criticleaf_time.py --tag=M52_CRITICLEAF
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = ROOT / "match_results" / "ladder_logs"

DEC_RE = re.compile(r"决策耗时: n=(\d+) p50=([\d.]+)s p95=([\d.]+)s max=([\d.]+)s")
# 对局中每 25 决策就打一条**累计**行：`⏱️ 决策耗时 p50=… p95=… max=… n=K`
# ⇒ 收尾行被 bridge 硬杀丢掉时（实测 ai0 侧全丢），用它兜底（只少最后 <25 个决策）
DEC_CUM_RE = re.compile(r"决策耗时 p50=([\d.]+)s p95=([\d.]+)s max=([\d.]+)s n=(\d+)")
EXIT_RE = re.compile(r"退出报告: rounds=(\d+) mismatch=(\d+) illegal=(\d+)")
# ⚠️ 这个模式在**每个进程**里会出现多次（每 25 决策一条 `⏱️ 耗时累计:` + 收尾的 `退出报告:`）
#   ⇒ 必须取 `dec_n` **最大**的那条，否则会读到第 25 个决策时的早期累计值（踩过）。
EXIT_DEC_RE = re.compile(r"dec_n=(\d+) dec_max=([\d.]+)s dec_slow=(\d+) "
                         r"dec_ge10=(\d+)\([^)]*\) dec_ge20=(\d+)\([^)]*\) dec_ge30=(\d+)\(")
LEAF_RE = re.compile(r"\[leaf\] 统计: LEAF_SRC=(\w+) ckpt=(\S+) gamma=([\d.]+) n_states=(\d+) "
                     r"forward_s=([\d.]+) dec_n=(\d+)")


def _arm_of(name: str) -> str:
    """`ai0_az_bridge_ai_m52_criticleaf_seed7.stderr.log` → `az_bridge_ai_m52_criticleaf`."""
    stem = Path(name).name
    for pre in ("ai0_", "ai1_"):
        if stem.startswith(pre):
            stem = stem[len(pre):]
    m = re.match(r"(.+?)_seed\d+", stem)
    return m.group(1) if m else stem


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="M52_CRITICLEAF")
    args = ap.parse_args(argv)
    d = LOG_ROOT / args.tag / "stderr"
    if not d.is_dir():
        print(f"[m52time] ⚠️ 没有 {d}（ladder 收尾后才把 stderr 收进来）", file=sys.stderr)
        return 2
    per: dict[str, dict] = {}
    for f in sorted(d.glob("*.stderr.log")):
        arm = _arm_of(f.name)
        try:
            txt = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        st = per.setdefault(arm, {"games": 0, "n": 0, "p50": [], "p95": [], "mx": [],
                                  "rounds": [], "illegal": [], "mismatch": [],
                                  "dec_n": [], "ge10": 0, "ge20": 0, "ge30": 0,
                                  "final": 0, "nodesc": 0, "exitlines": 0,
                                  "leaf_states": 0, "leaf_fwd_s": 0.0, "leaf_dec": 0})
        st["games"] += 1
        # 每决策耗时：**取该进程 n 最大的那条**（收尾行优先；被硬杀时用最后一次累计行）
        best = None
        m = DEC_RE.search(txt)
        if m:
            best = (int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
            st["final"] += 1
        for mm in DEC_CUM_RE.finditer(txt):
            n_, p50_, p95_, mx_ = int(mm.group(4)), float(mm.group(1)), float(mm.group(2)), float(mm.group(3))
            if best is None or n_ > best[0]:
                best = (n_, p50_, p95_, mx_)
        if best:
            st["n"] += best[0]
            st["p50"].append(best[1])
            st["p95"].append(best[2])
            st["mx"].append(best[3])
        else:
            st["nodesc"] += 1
        m = EXIT_RE.search(txt)
        if m:
            st["rounds"].append(int(m.group(1)))
            st["mismatch"].append(int(m.group(2)))
            st["illegal"].append(int(m.group(3)))
            st["exitlines"] += 1
        bestx = None
        for mm in EXIT_DEC_RE.finditer(txt):
            if bestx is None or int(mm.group(1)) > bestx[0]:
                bestx = (int(mm.group(1)), int(mm.group(4)), int(mm.group(5)), int(mm.group(6)))
        if bestx:
            st["dec_n"].append(bestx[0])
            st["ge10"] += bestx[1]
            st["ge20"] += bestx[2]
            st["ge30"] += bestx[3]
        for m in LEAF_RE.finditer(txt):
            st["leaf_states"] += int(m.group(4))
            st["leaf_fwd_s"] += float(m.group(5))
            st["leaf_dec"] += int(m.group(6))

    def med(xs):
        return statistics.median(xs) if xs else float("nan")

    print(f"[m52time] tag={args.tag}  dir={d}")
    hdr = (f"{'臂':<32}{'局':>3}{'决策':>6}{'p50中位':>9}{'p95中位':>9}{'单局max中位':>12}"
           f"{'全局max':>9}{'≥10s':>6}{'≥20s':>6}{'illegal':>8}{'critic叶':>10}")
    print(hdr)
    for arm, st in sorted(per.items()):
        leaf = (f"{st['leaf_states']}({1000.0 * st['leaf_fwd_s'] / st['leaf_states']:.2f}ms/叶)"
                if st["leaf_states"] else "-")
        print(f"{arm:<32}{st['games']:>3}{st['n']:>6}{med(st['p50']):>9.2f}"
              f"{med(st['p95']):>9.2f}{med(st['mx']):>12.2f}"
              f"{(max(st['mx']) if st['mx'] else float('nan')):>9.2f}"
              f"{st['ge10']:>6}{st['ge20']:>6}"
              f"{sum(st['illegal']):>8}{leaf:>10}")
        print(f"    （收尾行完整 {st['final']}/{st['games']} 个进程；"
              f"其余用最后一次累计行兜底；无耗时行 {st['nodesc']} 个）")
    print("\n（p50/p95/max 单位 s，来自每个 AI 进程收尾的 `决策耗时:` 行；"
          "`≥10s`/`≥20s` 是 dec_ge10/dec_ge20 之和 = 该臂所有局里超过 10s/20s 的决策条数）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
