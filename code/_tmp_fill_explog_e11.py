"""把今天四条 run_logged 记录里的 `- **result**: _待填_` 补上（一次性工具）。"""
from pathlib import Path

p = Path("docs/experiment_log.md")
s = p.read_text(encoding="utf-8")
res = {
    "goal_selftest_before":
        "A1（目标条件探索）**改前**基准：从零 + seed 0 + 8 局/1 iter/4 workers + "
        "`--buffer-mode copy --save-buffer`，4016 决策；产物 "
        "`training_history/_goal_selftest_before/{buf.pt,iter0001.pt,train.jsonl}`。"
        "用于自检①「p=0 逐位不变」的 A 侧（见 `docs/e11_goal_bias_20261123.md` §1）。",
    "goal_selftest_after":
        "A1 的**改后**同一命令（+ `--goal-bias-p 0 ...`）：`cmp-run` 与 A 侧比对 ⇒ "
        "**buffer 11 列逐位相同、policy_state 18 张量逐位相同、99 个训练数值字段全同**"
        "（`docs/e11_goal_bias_20261123.md` §1）。",
    "e11_goal_bias":
        "**A1 正式臂 40 iter 成功**（92 分 19 秒，rc=0，闸门全 PASS，1,047,404 决策）。"
        "第一级：`n_avail(L2)` 0 → 40/40 iter 全 >0（iter0=118）、`upg_l2` 0 → 5.85/iter"
        "（合计 234，其中 QUICK→SNIPER 85）、coins_p50 74.5→95.4 / p90 123.2→157.4（尾10 vs E8b 同窗口）；"
        "churn 未降（+22/局）、塔存活变短（探针 4.56→2.25 回合）。"
        "第二级：L2 采纳率 SNIPER 34.7%，每类因果 Δ 全负（目标 5/8/9 = −3.12/−2.07/−3.93 HP）；"
        "镜像 vs E8b 43.75%（14:18，Δhp −2.59±2.30，不显著）。详见 `docs/e11_goal_bias_20261123.md`。",
    "e11_mirror_vs_e8b":
        "镜像 A/B（A=E11 `iter0040`，B=E8b `iter0040`，paired sides、s1hp、32 局）："
        "**A 14 : B 18**、a_winrate **43.75%**（Wilson 28.2–60.7%）、"
        "Δhp(A−B) **−2.594 ± 2.304(se)** ⇒ **不显著**（CI 含 0/50%）"
        "⇒「没把强度打崩，但也没变强」。`match_results/e11_vs_e8b_mirror.json`。",
}
n = 0
for name, txt in res.items():
    key = f" — {name}\n"
    i = s.find(key)
    if i < 0:
        print("MISS", name)
        continue
    j = s.find("- **result**: _待填_", i)
    if j < 0 or j > i + 6000:
        print("no placeholder for", name)
        continue
    s = s[:j] + "- **result**: " + txt + s[j + len("- **result**: _待填_"):]
    n += 1
p.write_text(s, encoding="utf-8")
print("filled", n)
