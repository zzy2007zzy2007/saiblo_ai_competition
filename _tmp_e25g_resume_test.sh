#!/usr/bin/env bash
# **真实规模下的续训检验**（E25g 跑完后做）：从 `iter0020.pt` 续到**总第 22** iter（2 个 iter）。
# 检查：`explore_state` 恢复日志、`N_j`/`t_open1` 接上、`p_eff` 不回 0.5、`counts` 不从 0、
#       `eta_scale` 接上（gauss 退火不能重来）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
SRC=training_history/ppo_v3_e25g_g995_k150_gaussanneal/iter0020.pt
OUT=training_history/_e25g_resume_test

env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 22 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 20 --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-anneal-shape gauss --goal-bias-anneal-M2 20 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --resume "$SRC" \
  --out-dir "$OUT" > "$OUT.log" 2>&1
echo "rc=$?"

echo "=== ① 恢复日志 ==="
grep -e "explore_state" -e "↳ 恢复" -e "iters-mode total" -e "续训 " "$OUT.log" | head -10

echo "=== ② 续训这两个 iter 的读数（对照 E25g 自己的 iter20/21） ==="
"$P" -u _tmp_dump_keys.py "$OUT" goal_bias_p_eff,goal_bias_eta_scale,upg_l2,coins_p90 2>&1 | tail -9

echo "=== ③ E25g 自己的 iter20/21（同 iter 的对照） ==="
"$P" -u - <<'PY' 2>/dev/null || "$P" -u -c "
import json,sys
rows=[json.loads(l) for l in open('training_history/ppo_v3_e25g_g995_k150_gaussanneal/train.jsonl',encoding='utf-8')]
for r in rows[20:22]:
    print('iter %d  p_eff=%.4f  eta_scale=%.4f  upg_l2=%s  coins_p90=%.2f' % (
        r['iter'], r.get('goal_bias_p_eff') or -1, r.get('goal_bias_eta_scale') or -1,
        r.get('upg_l2'), r.get('coins_p90') or -1))
"
PY
