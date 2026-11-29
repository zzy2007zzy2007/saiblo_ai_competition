#!/usr/bin/env bash
# E21 的**只读**监控（每 20 iter 打一条到 training_history/_e21_watch.log）。
# 用途：长跑（160 iter ≈ 5-6 h）期间不用人盯，直接 tail 这个文件。
# 阈值（用户 2026-11-25 定）：iter 80 时 `min_j hit`（goal-bias 门控）仍 <50 ⇒ 停；
#                            `explore_beta_gate_min` 到 iter 100 仍 <150 ⇒ 上报（降 K₂=100）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
D=training_history/ppo_v3_e21_both_long
LOG=training_history/_e21_watch.log

while true; do
  N=$(wc -l < "$D/train.jsonl" 2>/dev/null || echo 0)
  {
    echo "==================== $(date '+%Y-%m-%d %H:%M:%S')  iters=$N ===================="
    $P -u code/test_match/_e21_watchline.py "$D" 2>&1
  } >> "$LOG" 2>&1
  # 告警
  $P -u code/test_match/_e21_watchline.py "$D" --alert 2>&1 | grep -q "^ALERT" && \
    $P -u code/test_match/_e21_watchline.py "$D" --alert 2>&1 | grep "^ALERT" >> "$LOG"
  sleep 1200
done
