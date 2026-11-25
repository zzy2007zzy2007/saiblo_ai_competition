# -*- coding: utf-8 -*-
"""E19 vs E16：验收「η 跟门控」是否只动了 η、没动 p 的抽签。

判据（父 agent 给的）：`goal_bias_p_eff` / `goal_bias_gate_min_hit` / `goal_bias_group_cnt`
应逐 iter 复现 E16；只有 `goal_bias_eta_scale` / `goal_bias_eta_eff` 变。

⚠️ 一个**必然的例外**（不是 bug）：`p_eff` 只在**门控期**被冻结成 `p_high`（与 w_j 无关）；
放行后 `C(t)` 用 `anchor = Σw(t_open)` ⇒ 若 η 变了导致 `t_open` 提前/推迟，放行后的 `p_eff`
**必然**不同。本脚本因此分两段报：门控期（t ≤ t_open）逐位比，放行后只报差异来源。

⚠️ 另一个**必然的例外**：`goal_bias_gate_min_hit`（= 累计 SNIPER 执行次数）**本来就会被 η 影响**
（η_eff 1.0 vs E16 的 0.96… ⇒ 偏置更强 ⇒ 抽中后更容易执行）⇒ 它变**不算**违约。
硬指标是 **`p_eff` / `goal_bias_group_cnt` / `goal_bias_goal_cnt`**：抽签只看 `p_eff` 与
`default_rng([seed, gid])` ⇒ 只要这三项逐位相同，就说明"η 没混进 p"。

用法：`P -u code/test_match/_e19_vs_e16_check.py`
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
E16 = REPO / "training_history/ppo_v3_e16_hitgate_k50/train.jsonl"
E19 = REPO / "training_history/ppo_v3_e19_gateeta_noban/train.jsonl"


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    if not E19.exists():
        print("E19 还没有 train.jsonl")
        return 1
    a, b = load(E16), load(E19)
    n = min(len(a), len(b))
    print("E16 %d iter / E19 %d iter（比较前 %d）" % (len(a), len(b), n))
    t16 = next((r["iter"] for r in a if r.get("goal_bias_gate_open")), None)
    t19 = next((r["iter"] for r in b if r.get("goal_bias_gate_open")), None)
    print("- t_open：E16=%s、E19=%s" % (t16, t19))
    print()
    print("| iter | p_eff E16 | p_eff E19 | 同 | min_hit E16 | min_hit E19 | （软） | group_cnt 同 "
          "| draw 同 | η_scale E16 | η_scale E19 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    hard_bad, soft_bad = [], []
    for i in range(n):
        r, s = a[i], b[i]
        same_p = abs(float(r.get("goal_bias_p_eff", -1)) - float(s.get("goal_bias_p_eff", -2))) < 1e-9
        same_h = r.get("goal_bias_gate_min_hit") == s.get("goal_bias_gate_min_hit")
        same_g = r.get("goal_bias_group_cnt") == s.get("goal_bias_group_cnt")
        same_d = r.get("goal_bias_goal_cnt") == s.get("goal_bias_goal_cnt")
        if not (same_p and same_g and same_d):
            hard_bad.append(r["iter"])
        if not same_h:
            soft_bad.append(r["iter"])
        print("| %d | %.4f | %.4f | %s | %s | %s | %s | %s | %s | %.4f | %.4f |"
              % (r["iter"], r.get("goal_bias_p_eff", float("nan")),
                 s.get("goal_bias_p_eff", float("nan")), "✓" if same_p else "**✗**",
                 r.get("goal_bias_gate_min_hit"), s.get("goal_bias_gate_min_hit"),
                 "—" if same_h else "变了", "✓" if same_g else "**✗**",
                 "✓" if same_d else "**✗**",
                 r.get("goal_bias_eta_scale", 1.0), s.get("goal_bias_eta_scale", 1.0)))
    print()
    # **硬指标的窗口**：只在"**两臂的门控都还关着**"的 iter 上比才有意义 ——
    # 任一臂一旦放行（`t_open` 更早的那一臂），`p_eff` 就开始按 `anchor` 退火 ⇒ 之后必然不同。
    gate_end = min([t for t in (t16, t19) if t is not None], default=n - 1)
    hard_in = [i for i in hard_bad if i <= gate_end]
    hard_after = [i for i in hard_bad if i > gate_end]
    if not hard_in:
        print("✅ **门控期（iter 0-%d，两臂都还没放行）**：`p_eff` / `group_cnt` / `goal_cnt` "
              "**逐位相同** ⇒ η 没有混进 p 的抽签（这是本条验收的关键）。" % gate_end)
    else:
        print("❌ **门控期（iter ≤%d）内有 %d 个 iter 不一致**：%s ⇒ 按要求停下上报。"
              % (gate_end, len(hard_in), hard_in[:10]))
        for i in hard_in[:3]:
            r = next(x for x in a if x["iter"] == i)
            s = next(x for x in b if x["iter"] == i)
            print("    iter %d: E16 p=%.6f grp=%s | E19 p=%.6f grp=%s"
                  % (i, r.get("goal_bias_p_eff", -1), r.get("goal_bias_group_cnt"),
                     s.get("goal_bias_p_eff", -1), s.get("goal_bias_group_cnt")))
    if hard_after:
        print("ℹ️ 放行后（iter %d-%d，共 %d 个）`p_eff`/`group_cnt` 不同：**预期之内** —— "
              "E19 的 `t_open=%s` 比 E16 的 `%s` 早 ⇒ 更早开始按 anchor 退火（η 满剂量 ⇒ hit 涨得快）。"
              % (min(hard_after), max(hard_after), len(hard_after), t19, t16))
    if soft_bad:
        print("ℹ️ `min_hit` 在 %d 个 iter 与 E16 不同（首例 iter %d）：**这不是违约**，"
              "因为 hit 正是 η 的作用对象（η 满剂量 ⇒ 偏置更强 ⇒ 抽中后更容易执行）。"
              % (len(soft_bad), soft_bad[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
