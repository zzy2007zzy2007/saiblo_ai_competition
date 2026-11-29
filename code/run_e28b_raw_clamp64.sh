#!/usr/bin/env bash
# **E28b = E28 配置 + `--explore-beta-loop-clamp-max 64`**（带护栏**保留**，这次剂量应该能被钉住）。
# 背景：E28（`raw`）判活（HOLD 667‰、`coins_p90` 109、`upg_l2` 8-14 持续），但在 iter 8 被带护栏击毙 ——
#   死因是 `r_aux_std` 随策略塌、β 撞 **8×β0 = 12** 后追不上 ⇒ 剂量掉到 7.99%。
#   把钳位放到 64（`β ≤ 96`）看"剂量能不能真的被钉在 17.5%"。
# 自检：`code/test_match/_selftest_clamp_max.py`（默认 8 ⇒ 逐位不变；64 ⇒ β 可到 96；两条轨迹不同）。
# 判据：① HOLD‰ ≥640 维持 30 iter ② `coins_p90` ≥100 ③ `upg_l2` 逐 iter 持续
#       ④ `dose_std_env` 曲线（这次应在带内）⑤ `upg_sniper` ⑥ 类 8 logit/argmax（iter0020/0030）
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e28b_raw_clamp64 \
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
  --explore-beta-loop 2 --explore-beta-loop-clamp-max 64 \
  --explore-dose-band-pct "10,25" --explore-dose-band-skip-iters 3 --explore-dose-min-pct 0 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e28b_raw_clamp64
echo "EXIT=$?"
