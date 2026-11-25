#!/usr/bin/env bash
# E20 的 **β 标定探针**：每个 β 跑 1 iter（32 局），只为读 `r_aux_std / adv_std` 与
# `Σ|r_aux|/Σ|r_true|`，**不训练出结论**。目标区间：r_aux_std/adv_std ∈ [10%, 25%]。
# 其余参数 = E20 正式臂（无 ban、无 goal-bias）。
#
# 为什么标定里**不带** `--explore-beta-end 0 / --explore-beta-gate-*`：
# 门控在打开前把 β 钉在 β0 ⇒ **iter 0 的剂量与正式臂逐位相同**；而 `--beta-end 0`
# 要求门控线性路径（K2>0 + eta-scale 1），1-iter 的 T=1 是退化情形，没必要在这里跑。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_e20_calib
mkdir -p "$OUT"

for B in 0.02 0.05 0.1 0.3 1.0; do
  TAG=$(echo "$B" | tr '.' 'p')
  D="training_history/_e20_calib/beta_${TAG}"
  echo "=== β=$B ==="
  env AZAI_PPO_V3_POS_MAX_MS=2000 $P -u code/my_ai/az_intent/ppo_v3_train.py \
    --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
    --iters 1 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 10 \
    --seed 0 --device cuda \
    --explore-beta "$B" --explore-eps 0.2 --explore-scope available \
    --out-dir "$D" > "$OUT/beta_${TAG}.log" 2>&1
  echo "rc=$?"
done

echo; echo "=== 标定表（读 jsonl） ==="
$P -u code/test_match/_e20_beta_table.py | tee "$OUT/beta_table.md"
