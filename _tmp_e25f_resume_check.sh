#!/usr/bin/env bash
# **续训的 `p_eff` 连续性验证**（用 E25f 的 `iter0020.pt` —— 第一个带 `gb_gate_anchor` 的 ckpt）。
# 期望：续训后 iter20/21 的 `p_eff` 与 `eta_scale` 与 E25f **自己的** iter20/21 **逐位相同**
#       （修之前 p_eff 会从 0.24 塌到 0.0098）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
SRC=training_history/ppo_v3_e25f_g995_k150_120it/iter0020.pt
OUT=training_history/_e25f_resume_check

env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 24 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 20 --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-anneal-shape linear \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --resume "$SRC" --out-dir "$OUT" > "$OUT.log" 2>&1
echo "rc=$?"

echo "=== ① 恢复日志（应看到 anchor / avail_rate / N_j / t_open） ==="
grep -e "explore_state" -e "↳ 恢复" -e "iters-mode total" "$OUT.log" | head -10

echo "=== ② 续训的 iter20/21 vs E25f 自己的 iter20/21 ==="
"$P" -u _tmp_dump_keys.py "$OUT" goal_bias_p_eff,goal_bias_eta_scale,upg_l2 2>&1 | tail -8
echo "--- E25f 自己的（对照）---"
"$P" -u _tmp_show_e25f.py 2>/dev/null || true
