"""从 **progress 日志**读 K_ANT 镜像 A/B 的行为/基地血（不需要完整树 dump）2026-11-08。

progress 日志格式（`match_via_sdk.py` 每回合写一行，`training_history/progress/<tag>/`）：

    round=285 HP0=16 HP1=22 G0=28 G1=18 P0=[DOWNGRADE(id=190)] P1=[BUILD(5,3)]

* `HP0/HP1` = 双方基地血（**基地血曲线**直接从这里读）；
* `G0/G1` = 金币；
* `P0/P1` = 该回合双方的操作（`LIGHTNING(...)` = 放闪电）。

座位约定：文件名 `..._p0.txt` ⇒ **A(被测 K_ANT 臂) 坐 P0**；`..._p1.txt` ⇒ A 坐 P1。
（`ab_search_modes --paired-sides` 每个 seed 两局，正好各坐一次。）

用法：
    python code/test_match/analyze_kant_progress.py \
        --dirs training_history/progress/g3_kant144_* --label-b "B(incumbent)"
"""
from __future__ import annotations

import argparse
import re
import statistics as STATS
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RE_PROG = re.compile(r"round=(\d+) HP0=(\d+) HP1=(\d+) G0=(\d+) G1=(\d+) P0=\[(.*?)\]\s+P1=\[(.*?)\]")
RE_OP = re.compile(r"([A-Z_]+)\(")


def parse_file(f: Path):
    a_seat = 0 if f.stem.endswith("_p0") else 1
    b_seat = 1 - a_seat
    rounds = []
    for ln in f.open(encoding="utf-8", errors="replace"):
        m = RE_PROG.search(ln)
        if not m:
            continue
        rnd = int(m.group(1))
        hp = (int(m.group(2)), int(m.group(3)))
        gold = (int(m.group(4)), int(m.group(5)))
        ops = (RE_OP.findall(m.group(6)), RE_OP.findall(m.group(7)))
        rounds.append((rnd, hp, gold, ops))
    return a_seat, b_seat, rounds


def summarize(files, label):
    per_game = []
    for f in files:
        a_seat, b_seat, rounds = parse_file(f)
        if not rounds:
            continue
        rounds.sort(key=lambda x: x[0])
        n = len(rounds)
        cnt = {"A": Counter(), "B": Counter()}
        hp_a, hp_b, gold_a = [], [], []
        for (rnd, hp, gold, ops) in rounds:
            hp_a.append(hp[a_seat])
            hp_b.append(hp[b_seat])
            gold_a.append(gold[a_seat])
            for nm, seat in (("A", a_seat), ("B", b_seat)):
                o = ops[seat]
                if not o:
                    cnt[nm]["HOLD"] += 1
                for x in o:
                    cnt[nm][x] += 1
        span = max(1, rounds[-1][0] - rounds[0][0])
        q = max(1, n // 4)
        per_game.append(dict(
            file=f.stem, n=n, rounds=rounds[-1][0],
            A_light=100.0 * cnt["A"]["LIGHTNING"] / n,
            B_light=100.0 * cnt["B"]["LIGHTNING"] / n,
            A_down=100.0 * cnt["A"]["DOWNGRADE"] / n,
            B_down=100.0 * cnt["B"]["DOWNGRADE"] / n,
            A_build=100.0 * cnt["A"]["BUILD"] / n,
            B_build=100.0 * cnt["B"]["BUILD"] / n,
            A_hold=100.0 * cnt["A"]["HOLD"] / n,
            B_hold=100.0 * cnt["B"]["HOLD"] / n,
            A_light_n=cnt["A"]["LIGHTNING"], B_light_n=cnt["B"]["LIGHTNING"],
            A_hp_last=hp_a[-1], B_hp_last=hp_b[-1],
            A_hp_slope=(hp_a[-1] - hp_a[0]) / span, B_hp_slope=(hp_b[-1] - hp_b[0]) / span,
            A_hp_q=[STATS.mean(hp_a[i * q:(i + 1) * q]) for i in range(4)],
            B_hp_q=[STATS.mean(hp_b[i * q:(i + 1) * q]) for i in range(4)],
            gold_a=STATS.mean(gold_a),
            A_dead=1 if hp_a[-1] <= 0 else 0, B_dead=1 if hp_b[-1] <= 0 else 0,
        ))
    if not per_game:
        print(f"[{label}] 无数据")
        return per_game

    def m(k):
        return STATS.mean([g[k] for g in per_game])

    print(f"\n[{label}] {len(per_game)} 局（每局回合数均值 {m('rounds'):.0f}）")
    print("          闪电/百回合  拆塔/百回合  建塔/百回合  HOLD%   基地血末值  崩速/回合  金币均值  被打到0")
    for nm in ("A", "B"):
        print(f"  {nm}:      {m(nm + '_light'):>10.2f}{m(nm + '_down'):>13.2f}"
              f"{m(nm + '_build'):>12.2f}{m(nm + '_hold'):>8.1f}"
              f"{m(nm + '_hp_last'):>11.1f}{m(nm + '_hp_slope'):>11.3f}"
              f"{m('gold_a') if nm == 'A' else float('nan'):>10.1f}{m(nm + '_dead'):>10.2f}")
    for nm in ("A", "B"):
        qs = [STATS.mean([g[nm + '_hp_q'][i] for g in per_game]) for i in range(4)]
        print(f"  {nm} 基地血四段: " + "  ".join(f"{x:.1f}" for x in qs))
    print(f"  闪电次数/局：A {m('A_light_n'):.2f}  B {m('B_light_n'):.2f}")
    return per_game


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="progress 目录（可给多个）")
    ap.add_argument("--label-a", default="A(K_ANT)")
    ap.add_argument("--label-b", default="B(incumbent)")
    a = ap.parse_args()
    files = []
    for d in a.dirs:
        p = Path(d)
        p = p if p.is_absolute() else (REPO / p)
        if p.is_dir():
            files.extend(sorted(p.glob("az_progress_seed*.txt")))
    print(f"[data] {len(files)} 个 progress 文件")
    if not files:
        return 1
    # 只保留成对的（_p0/_p1 各一）
    pg = summarize(files, f"A vs B（{a.label_a} / {a.label_b}）")
    if not pg:
        return 1
    print("\n===== 差值（A − B）=====")
    for k, nm, fmt in (("A_light", "闪电/百回合", "{:+.2f}"), ("A_down", "拆塔/百回合", "{:+.2f}"),
                       ("A_build", "建塔/百回合", "{:+.2f}"), ("A_hold", "HOLD%", "{:+.2f}"),
                       ("A_hp_slope", "基地血崩速", "{:+.4f}"),
                       ("A_hp_last", "基地血末值", "{:+.2f}"), ("A_dead", "被打到0比例", "{:+.3f}")):
        kk = k.replace("A_", "B_")
        print(f"  {nm:<16}{fmt.format(STATS.mean([g[k] for g in pg]) - STATS.mean([g[kk] for g in pg]))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
