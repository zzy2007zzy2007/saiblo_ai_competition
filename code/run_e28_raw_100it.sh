#!/usr/bin/env bash
# **E28 = E27 配置 + `--explore-r-aux raw`**（单变量：只换 `r_aux` 的结构）。
# 动机（2026-11-26 用户查出的机制）：`r_aux = β(f − mean f)` 里**负的那一半永远打在 HOLD 上**
#   （HOLD 是全场最频繁的类）⇒ 它在**惩罚攒钱** ⇒ 这就是三种 `f`（inv/share/gauss）全都崩钱的原因。
#   `raw` = `β·f ≥ 0` ⇒ **没有任何类被扣分** ⇒ HOLD 不再被打压。
# 其余与 E27 逐字相同（γ0.995 · K₁=150 · gauss M1=300 · η gauss M2=60 · β 闭环 mode 2 ·
#   `--iters 100 --iters-mode total` · 3 类池 5,9,8 · seat -1 · c0 0.06 · eps 50 · eta-end 0.2 ·
#   gate-eta 1 · a1 表 · 无 ban），只多 `--explore-r-aux raw`。
# 判据：① HOLD 份额回升（E27 567/千 vs E25e 667/千）② `coins_p90` 不崩（E27=57）
#       ③ `upg_l2` 逐 iter 持续 ④ `upg_sniper` 上升（E27 = 0.06/千）⑤ `dose_std_env` 留带内。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e28_raw_100it \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 100 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-anneal-shape gauss --goal-bias-anneal-M2 60 \
  --explore-beta 1.5 --explore-beta-eps 0.2 --explore-scope available \
  --explore-beta-end 0.5 --explore-beta-gate-min-count 150 \
  --explore-focus-classes "1,5,9,8,17" --explore-beta-gate-eta-scale 1 \
  --explore-f gauss --explore-f-M1 300 --explore-r-aux raw \
  --explore-beta-loop 2 --explore-dose-band-pct "10,25" --explore-dose-band-skip-iters 3 \
  --explore-dose-min-pct 0 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e28_raw_100it
echo "EXIT=$?"
