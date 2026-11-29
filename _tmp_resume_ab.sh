#!/usr/bin/env bash
# **续训 A/B 冒烟**（审计 Y5 验证）：小规模（8 局/iter、4 workers ⇒ 不与 E25d 抢满资源）。
#   A：不中断跑 4 iter
#   B：跑 2 iter（ckpt）→ `--resume .../iter0002.pt --iters-mode total --iters 4` 续到 4 iter
# 检查：① 续训有 `explore_state`、② `explore_counts: ΣN > 0`（没从 0 开始）、
#       ③ `goal_bias: N_j / t_open` 接上、④ iter3/4 的 `dose_std_env` 不爆（与 A 同量级）、
#       ⑤ `upg_l2`/`coins_p90` 与 A 的对应 iter 同量级。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_resume_ab
mkdir -p "$OUT"
COMMON="--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
--games-per-iter 8 --workers 4 --gamma 0.995 --minibatch 4096 --ckpt-every 2 \
--seed 0 --device cuda \
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
--explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8 \
--goal-bias-min-count 2 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
--explore-beta 1.5 --explore-beta-eps 0.2 --explore-scope available \
--explore-beta-end 0.5 --explore-beta-gate-min-count 2 \
--explore-focus-classes 1,5,9,8,17 --explore-beta-gate-eta-scale 1 \
--explore-f share --explore-dose-min-pct 0 \
--goal-bias-table code/test_match/goal_bias_table_a1.json"

echo "=== A：不中断 4 iter ==="
env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON \
  --iters 4 --out-dir "$OUT/A_unbroken" > "$OUT/A.log" 2>&1
echo "rc=$?"

echo "=== B1：跑 2 iter（存 ckpt） ==="
env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON \
  --iters 2 --out-dir "$OUT/B_resumed" > "$OUT/B1.log" 2>&1
echo "rc=$?"

echo "=== B2：从 iter0002.pt 续训到**总第 4** iter ==="
env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON \
  --iters 4 --iters-mode total --resume "$OUT/B_resumed/iter0002.pt" \
  --out-dir "$OUT/B_resumed" > "$OUT/B2.log" 2>&1
echo "rc=$?"

echo
echo "=== ① 续训启动日志（explore_state / 恢复证据 / total 模式） ==="
grep -e "explore_state" -e "恢复 " -e "iters-mode total" -e "续训 " "$OUT/B2.log" | head -12

echo
echo "=== ② A vs B 的逐 iter 关键列 ==="
"$P" -u _tmp_cmp_runs.py _resume_ab/A_unbroken _resume_ab/B_resumed \
  explore_dose_std_env_pct,explore_r_aux_std,upg_l2,coins_p90,goal_bias_p_eff,goal_bias_gate_t_open

echo
echo "=== ③ B 自己的逐 iter 读数（看 iter3/4 有没有爆） ==="
"$P" -u _tmp_dump_keys.py "$OUT/B_resumed" \
  explore_dose_std_env_pct,explore_r_aux_std,upg_l2,coins_p90,goal_bias_p_eff
