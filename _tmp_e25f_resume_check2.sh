#!/usr/bin/env bash
# **续训 p_eff 连续性验证（修正版）**：`--iters` 在 `total` 模式下必须是**同一个总目标 T=120**
#   （第一次测我误传了 24 ⇒ trainer 把"总窗口"当成 24 ⇒ eta 窗口被压缩 ⇒ eta 0.267 而不是 0.918。
#    这是**用法陷阱**，不是代码 bug：`total` 模式的语义就是"跑到第 T iter"，T 变了退火窗口就变。）
# 跑 2 个 iter 就按 PID 杀掉，再与 E25f 自己的 iter20/21 对照。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
SRC=training_history/ppo_v3_e25f_g995_k150_120it/iter0020.pt
OUT=training_history/_e25f_resume_check2
rm -rf "$OUT"

env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 120 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 100 --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-anneal-shape linear \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --resume "$SRC" --out-dir "$OUT" > "$OUT.log" 2>&1 &
BGPID=$!
echo "started $BGPID"

# 等它写出 2 个 iter 就杀（不要跑满 100 iter）
for i in $(seq 1 120); do
  sleep 10
  if [ -f "$OUT/train.jsonl" ] && [ "$(wc -l < "$OUT/train.jsonl")" -ge 2 ]; then
    break
  fi
done
MAIN=$(grep -o "pid=[0-9]*" "$OUT.log" | head -1 | cut -d= -f2 || true)
echo "iters=$(wc -l < "$OUT/train.jsonl" 2>/dev/null)"
# 按命令行找主进程（安全：只匹配本 out-dir）
PIDS=$(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*_e25f_resume_check2*' }).ProcessId" | tr -d '\r')
echo "pids=$PIDS"
for p in $PIDS; do
  powershell.exe -NoProfile -Command "Stop-Process -Id $p -Force -ErrorAction SilentlyContinue"
done
sleep 3

echo "=== 恢复日志 ==="
grep -e "↳ 恢复" -e "iters-mode total" "$OUT.log" | head -8
echo "=== 续训的 iter20/21 ==="
"$P" -u _tmp_dump_keys.py "$OUT" goal_bias_p_eff,goal_bias_eta_scale,upg_l2 2>&1 | tail -8
echo "=== E25f 自己的 iter20/21（对照）==="
"$P" -u _tmp_show_e25f.py
