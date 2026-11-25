# -*- coding: utf-8 -*-
"""采纳率双口径（`upg_argmax_pct` / `upg_sampled_pct`）+ 升级类可用时的选择率，逐臂汇总。

口径来自 `ppo_v3_collect` 的 `dia`：
* `n_upg_avail` = 升级类可用的决策点数
* `n_upg_argmax` = 其中 **masked argmax 落在升级类** 的点数 ⇒ `upg_argmax_pct`
* `n_upg_chosen` = 其中 **实际采样到升级类** 的点数 ⇒ `upg_sampled_pct`
（对照 E8b = 0.010% / 5.448%）

用法：`P -u code/test_match/_e18_adopt_rate.py`
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = (("E8b", "training_history/ppo_v3_e8b_scratch_control"),
        ("E16", "training_history/ppo_v3_e16_hitgate_k50"),
        ("E18", "training_history/ppo_v3_e18_ban17_goal"),
        ("E19", "training_history/ppo_v3_e19_gateeta_noban"),
        ("E20", "training_history/ppo_v3_e20_lowfreq_reward"))


def main() -> int:
    print("| 臂 | upg_argmax_pct（均值/[末 10 iter]） | upg_sampled_pct（均值/[末 10 iter]） | "
          "n_upg_avail Σ | upg_l1 Σ | upg_l2 Σ |")
    print("|---|---|---|---|---|---|")
    for nm, rel in ARMS:
        f = REPO / rel / "train.jsonl"
        if not f.exists():
            print("| %s | — | — | — | — | — |" % nm)
            continue
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        a = [r["upg_argmax_pct"] for r in rows if r.get("upg_argmax_pct") is not None]
        s = [r["upg_sampled_pct"] for r in rows if r.get("upg_sampled_pct") is not None]
        av = sum(int(r.get("n_upg_avail") or 0) for r in rows)
        print("| **%s** | %.3f%% / [%.3f%%] | %.3f%% / [%.3f%%] | %d | %d | %d |"
              % (nm, sum(a) / len(a) if a else float("nan"),
                 sum(a[-10:]) / len(a[-10:]) if a else float("nan"),
                 sum(s) / len(s) if s else float("nan"),
                 sum(s[-10:]) / len(s[-10:]) if s else float("nan"),
                 av, sum(int(r.get("upg_l1") or 0) for r in rows),
                 sum(int(r.get("upg_l2") or 0) for r in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
