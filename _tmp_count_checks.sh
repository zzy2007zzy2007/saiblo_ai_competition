#!/usr/bin/env bash
# **count 模式的自检 a/b/e**（真实小规模运行，4 worker、3-4 iter 各一跑）：
#   a. `--anneal-mode time` ⇒ jsonl **没有** count 模式的键（键集合与改动前相同）
#   b. count 模式：**T=40 与 T=200 的前 3 iter 逐位相同**（与 T 解耦）；time 模式必须**不同**（反向）
#   e. count 模式续训：iter0002 → iter0004（T 保持 40）与不中断的 iter2/3 **逐位相同**
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_count_checks
mkdir -p "$OUT"
COMMON="--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
--games-per-iter 8 --workers 4 --gamma 0.995 --minibatch 4096 --ckpt-every 2 --seed 0 --device cuda \
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
--explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8 --goal-bias-min-count 0 \
--goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
--goal-bias-table code/test_match/goal_bias_table_a1.json"

run() {  # run <tag> <extra args...>
  local tag=$1; shift
  env AZAI_PPO_V3_POS_MAX_MS=20000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON \
    "$@" --out-dir "$OUT/$tag" > "$OUT/$tag.log" 2>&1
  echo "  [$tag] rc=$?"
}

echo "=== b1: count, T=40, 3 iter ==="
run cnt40 --iters 3 --anneal-mode count --anneal-Mp 150 --anneal-Meta 150 --anneal-none-weight 3 \
          --anneal-residual 0
echo "=== b2: count, T=200, 3 iter ==="
run cnt200 --iters 200 --anneal-mode count --anneal-Mp 150 --anneal-Meta 150 --anneal-none-weight 3 \
           --anneal-residual 0
# 只留前 3 iter 比较（T=200 那条我们只等 3 iter 就杀掉）
sleep 1
echo "=== a1: time, T=40, 3 iter ==="
run time40 --iters 3
echo "=== a2: time, T=200, 3 iter（反向：必须不同） ==="
run time200 --iters 3 --goal-bias-min-count 0

echo
echo "=== a. time 模式的键集合（必须**没有** count 模式的键） ==="
"$P" -u -c "
import json
rows=[json.loads(l) for l in open(r'$OUT/time40/train.jsonl',encoding='utf-8')]
ks=set(rows[0])
bad=[k for k in ('anneal_mode','goal_bias_pick_prob','goal_bias_p_none','goal_bias_eta_applied','goal_bias_N_progress') if k in ks]
print('  time40 有 count 键？', bad if bad else '❌ 有！' )
print('  time40 键数 =', len(ks), '（含 goal_bias_p_eff:', 'goal_bias_p_eff' in ks, '）')
"
echo "=== a'. count 模式必须**有**这些键 ==="
"$P" -u -c "
import json
rows=[json.loads(l) for l in open(r'$OUT/cnt40/train.jsonl',encoding='utf-8')]
r=rows[0]
for k in ('anneal_mode','anneal_Mp','anneal_M_eta','anneal_none_weight','anneal_residual','goal_bias_pick_prob','goal_bias_p_none','goal_bias_eta_applied','goal_bias_N_progress'):
    print('  %-26s %s' % (k, r.get(k, '<absent>')))
"
