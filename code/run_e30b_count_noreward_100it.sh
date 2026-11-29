#!/usr/bin/env bash
# **E30b = count 模式 + 关奖励**（`--explore-beta 0`），其余与 E30 完全相同。
#
# 为什么（2026-11-27 父 agent 的三步排除，E30 前 10 iter 的数据）：
#   ① 施加的 logits 三臂完全一致（η=13.20、target +7.223…）⇒ 偏置没坏、η 没被摊薄；
#   ② 但 **升级可用点只有一半**（iter0 `n_upg_avail` = **303 vs E25e 644**），而 `coins_p90` = **459 vs 128**
#      ⇒ 钱堆着没花 ⇒ 塔少 ⇒ SNIPER 的前置更少 ⇒ 点名也做不到；
#   ③ 行为对比（前 6 iter/千决策）：**HOLD −69、DOWN +45、BUILD +19** ⇒ churn 上升。
#   ⇒ 根因：**β=1.5 是真实奖励(±0.3 HP/步) 的 ~5 倍**，稀疏大奖把 PPO 拖进"拆建循环"。
# ⇒ 所以这一臂**只留 count 模式的偏置、关掉奖励**，单变量回答"count 退火本身行不行"。
#
# 判据：**none 组 `upg_l2` 率**（锚 E25e 1.21%）· `P(none)` 上升曲线（退火是否按 N 走）·
#       每类 `η_i`（5/9 先撤、8 保持）· `n_upg_avail`（能否维持 ~600+）· `coins_p90`
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e30b_count_noreward_100it \
  env AZAI_PPO_V3_POS_MAX_MS=20000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 100 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --anneal-mode count --anneal-Mp 150 --anneal-Meta 150 \
  --anneal-none-weight 3 --anneal-residual 0 --anneal-progress hits_or_draws \
  --goal-bias-c0 0.06 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 0 --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --explore-eps 50 --explore-beta 0 \
  --explore-dose-min-pct 0 \
  --out-dir training_history/ppo_v3_e30b_count_noreward_100it
echo "EXIT=$?"
