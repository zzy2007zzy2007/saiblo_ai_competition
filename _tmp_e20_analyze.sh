#!/usr/bin/env bash
# E20 跑完后的**串行只读**读数（不跑镜像，按用户 19:0x 指示）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_e20_analysis
mkdir -p "$OUT"

step () { echo; echo "==================== $* ===================="; }

step "1) β 标定表（含 Σ|r_aux|/Σ|r_true| 实测）"
$P -u code/test_match/_e20_beta_table.py | tee "$OUT/beta_table.md"

step "2) 逐 iter：β / gate_min / upg_l1|l2 / 金币 / 稳定性"
$P -u code/test_match/_e20_monitor.py > "$OUT/monitor.txt" 2>&1
tail -6 "$OUT/monitor.txt"

step "3) 关注集合可达性（K2 是否结构性可达）"
$P -u code/test_match/_e20_focus_reachable.py \
   training_history/ppo_v3_e20_lowfreq_reward training_history/ppo_v3_e8b_scratch_control \
   > "$OUT/focus_reachable.txt" 2>&1
cat "$OUT/focus_reachable.txt"

step "4) 行为并排（E8b / E16 / E18 / E19 / E20）"
$P -u code/test_match/_e18_cmp_behavior.py > "$OUT/cmp_behavior.txt" 2>&1
head -20 "$OUT/cmp_behavior.txt"

step "5) 采纳率双口径（判据 ②）"
$P -u code/test_match/_e18_adopt_rate.py > "$OUT/adopt_rate.txt" 2>&1
cat "$OUT/adopt_rate.txt"

step "6) 自检（无 goal-bias ⇒ 只看 class_hist[17] 与 upg_l2/class_hist[8]）"
$P -u code/test_match/_e18_selfcheck.py training_history/ppo_v3_e20_lowfreq_reward --n-head 2 \
   > "$OUT/selfcheck.txt" 2>&1
head -6 "$OUT/selfcheck.txt"
tail -6 "$OUT/selfcheck.txt"

echo; echo "==== DONE ===="
