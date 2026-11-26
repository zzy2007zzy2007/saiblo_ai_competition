# -*- coding: utf-8 -*-
"""单个 ckpt 的 **SNIPER（类 8）logit 读数**（父 agent 2026-11-26 要的 E22b 那一列）。

复用 `_measure_l2_logits_e11b.py` 里**同一套** `build_model` / `build_corpus_a` / `build_corpus_b` /
`arm_stats` / `sib_stats` ⇒ 与 E8b / E11b / E14 / E15 / E16 的锚点**逐口径可比**：

  语料 A = M48（我们 vs 亚军）**对手座位**上「QUICK 塔 + 200 币」的点（n=110）
  语料 B = E11 自对弈里「有 QUICK 塔但买不起」的点（n=216）

载 ckpt **只走 `load_ckpt`**（`build_model` 内部就是它；`Policy(ckpt_path=...)` 对 arch=small 会静默忽略权重）。

用法：`P -u code/test_match/_one_arm_l2_readout.py <ckpt> [arm_name]`
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _measure_l2_logits_e11b import (  # noqa: E402
    DEFAULT_TAG, DEFAULT_TRACE, SNIPER_CLS, arm_stats, build_corpus_a, build_corpus_b,
    build_model, sib_stats)


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    ckpt = argv[0]
    arm = argv[1] if len(argv) > 1 else "ARM"
    print("[readout] ckpt=%s  arm=%s" % (ckpt, arm), flush=True)
    models = {arm: build_model(ckpt, arm)}
    ca = build_corpus_a(models, DEFAULT_TAG, 1)
    cb = build_corpus_b(models, DEFAULT_TRACE, 1)
    print()
    for corp, title in ((ca, "语料 A（M48 对手座位：QUICK+200 币）"),
                        (cb, "语料 B（自对弈：有 QUICK 塔但买不起）")):
        rows = corp["rows"]
        print("## %s —— n = %d 点（%d 局）" % (title, len(rows), corp.get("n_games", 0)))
        if not rows:
            print("（无点）")
            print()
            continue
        st = arm_stats(rows, arm, SNIPER_CLS)
        print("| 指标 | 值 |")
        print("|---|---|")
        print("| ① 原始 logit p50 / p90 | **%.4f / %.4f** |" % (st["logit_p50"], st["logit_p90"]))
        print("| ② 中心化 logit p50 / p90（减 mean_{{k∈avail}}） | **%.4f / %.4f** |"
              % (st["cen_p50"], st["cen_p90"]))
        print("| ②' 中心化（减 24 类均值）p50 | %.4f |" % st["cen24_p50"])
        print("| ③ 24 类排名 p50 / p90 | **%.1f / %.1f** |" % (st["rank_all_p50"], st["rank_all_p90"]))
        print("| ③' avail 内排名 p50 | %.1f |" % st["rank_av_p50"])
        print("| ③'' **argmax 次数** | **%d / %d** |" % (st["n_argmax"], st["n"]))
        print("| margin p50（max_avail − logit） | %.4f |" % st["margin_p50"])
        print("| 该类可用的点数（n_avail_has_j） | %d / %d |" % (st["n_avail_has_j"], st["n"]))
        if corp["name"] == "B":
            print("| 「若塞进 avail 会不会赢」 | %d / %d |" % (st["n_would_win"], st["n"]))
        s6, s7 = sib_stats(rows, arm, 6), sib_stats(rows, arm, 7)
        print("| ④ 兄弟类 6（QUICK_PLUS）raw p50 / cen p50 | %.4f / %.4f |"
              % (s6["raw_p50"], s6["cen_p50"]))
        print("| ④ 兄弟类 7（DOUBLE）raw p50 / cen p50 | %.4f / %.4f |"
              % (s7["raw_p50"], s7["cen_p50"]))
        print("| ④' gap（类 6 − 类 8）p50 / 类 7 − 类 8 p50 | %.4f / %.4f |"
              % (s6["gap_p50"], s7["gap_p50"]))
        # ⑤ 类 8 真的可用的点（语料 A 全部是；语料 B 是"买不起"⇒ 通常 0）
        av_rows = [r for r in rows if SNIPER_CLS in [int(c) for c in r["avail"]]]
        print("| ⑤ 类 8 可用的点数 | %d |" % len(av_rows))
        if av_rows:
            sta = arm_stats(av_rows, arm, SNIPER_CLS)
            print("| ⑤' 这些点上 logit p50 / argmax | %.4f / **%d / %d** |"
                  % (sta["logit_p50"], sta["n_argmax"], sta["n"]))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
