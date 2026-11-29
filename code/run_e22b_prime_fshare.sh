#!/usr/bin/env bash
# **E22b′** = E22b 的**重跑**（换 out-dir），只为绕开 2026-11-26 那个"奖励没进梯度"的 bug。
#
# bug 回顾（`ppo_v3.update()`）：我让可选的 `reward_env`（注入 r_aux **之前**的纯环境奖励）
# **替换**了训练用的 `r_env`，而 `r_eff = r_env + picked` ⇒ **r_aux 完全不进梯度**。
# 后果：E22b（share、β=1.5、40 iter）与 E19（无奖励）**逐位相同**
#   （`goal_bias_games.csv` MD5 一致、`entropy/upg_l2/coins_p90` 120/120 字段一致）。
# 现在 `r_env` 永远 = `cols["reward"]`（含 r_aux），`reward_env` 只喂 `g_env_pure` 算 `adv_std_env`；
# A/B 验证（β=1.5 share vs β=0、2 iter）：`entropy` 0.5277/0.5121、`coins_p90` 98.0/178.5、
# `upg_l2` 3/27 ⇒ 4/6 字段不同（修前是 120/120 全同）。
#
# 配置 = E22b 原配置（`--explore-f share --explore-beta 1.5 --goal-bias-min-count 50`，其余不动）
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e22b_prime_fshare \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --explore-beta 2.0 --explore-beta-eps 0.2 --explore-scope available \
  --explore-beta-end 0 --explore-beta-gate-min-count 150 \
  --explore-focus-classes "1,5,9,8,17" --explore-beta-gate-eta-scale 1 \
  --explore-f share --explore-dose-band-pct "10,25" --explore-dose-min-pct 0 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e22b_prime2_fshare
echo "EXIT=$?"
