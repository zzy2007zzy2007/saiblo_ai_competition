#!/usr/bin/env bash
# **E28b = E28 + 带护栏降级为诊断**（`--explore-dose-band-pct ""` ⇒ 不检查，但 `dose_std_env` 照写）。
#
# 为什么降级是合理的（不是放宽标准）：
#   `raw` 的 `r_aux = β·f_i`，而 `f_i` 随 `N` 增长**天然衰减**（这就是 `gauss` 的自退火）
#   ⇒ 要求 `dose_std_env` 恒定在 [10,25] 与 `raw` 的设计**直接冲突**。
#   所以只有把带降级成诊断列，才能看"`raw` 能不能把 HOLD/钱/L2 维持住"这个问题本身。
#
# 判据（30 iter，与 E28 的前 8 iter 对齐比较）：
#   ① HOLD‰ 维持 ≥640（E28：iter1-7 大多 620-707、均值 667）
#   ② `coins_p90` 维持 ≥100（E28：102-127）
#   ③ `upg_l2` 逐 iter 持续（E28：8-14/iter）
#   ④ **剂量衰减曲线**（raw 的自退火速率，如实记录）
#   ⑤ `upg_sniper` 是否上升（E27 曾降到 0.06/千）
#   ⑥ 类 8 logit/argmax（iter0020/0030，同一套 110 点）
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e28b_raw_noguard30 \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 30 --iters-mode relative --games-per-iter 32 --workers 4 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-anneal-shape gauss --goal-bias-anneal-M2 60 \
  --explore-beta 1.5 --explore-beta-eps 0.2 --explore-scope available \
  --explore-beta-end 0.5 --explore-beta-gate-min-count 150 \
  --explore-focus-classes "1,5,9,8,17" --explore-beta-gate-eta-scale 1 \
  --explore-f gauss --explore-f-M1 300 --explore-r-aux raw \
  --explore-beta-loop 2 --explore-dose-band-pct "" --explore-dose-min-pct 0 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e28b_raw_noguard30
echo "EXIT=$?"
