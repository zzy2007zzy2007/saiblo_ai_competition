#!/usr/bin/env bash
# E19 跑完后的**串行**只读读数（不跑镜像：用户 19:0x 指示"机制优先，镜像攒到最后"）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_e19_analysis
mkdir -p "$OUT"

step () { echo; echo "==================== $* ===================="; }

step "1) E19 vs E16 验收（p_eff/group_cnt/goal_cnt 是否逐位复现）"
$P -u code/test_match/_e19_vs_e16_check.py > "$OUT/vs_e16_check.txt" 2>&1
tail -4 "$OUT/vs_e16_check.txt"

step "2) none 组主判据（E19 / E18 / E16 并排）"
$P -u code/test_match/_e18_none_group.py --arms E19,E18,E16,E8b > "$OUT/none_group.txt" 2>&1
cat "$OUT/none_group.txt"

step "3) 行为 / 金币 / 采纳率"
$P -u code/test_match/_e18_cmp_behavior.py > "$OUT/cmp_behavior.txt" 2>&1
$P -u code/test_match/_e18_adopt_rate.py > "$OUT/adopt_rate.txt" 2>&1
$P -u code/test_match/_e18_progress.py training_history/ppo_v3_e19_gateeta_noban > "$OUT/progress.txt" 2>&1
cat "$OUT/adopt_rate.txt"
tail -3 "$OUT/progress.txt"

step "4) 读数（含 E19 臂；判据 ①②④）"
$P -u code/test_match/_e14_e15_readout.py --md "$OUT/readout.md" > "$OUT/readout.log" 2>&1
echo "rc=$? → $OUT/readout.md"

step "5) 自检（禁闪电本来就没开 ⇒ 只核对 class_hist[17] 与 light_avail_pct）"
$P -u code/test_match/_e18_selfcheck.py training_history/ppo_v3_e19_gateeta_noban --n-head 2 \
   > "$OUT/selfcheck.txt" 2>&1
head -8 "$OUT/selfcheck.txt"

echo; echo "==== DONE ===="
