#!/usr/bin/env bash
# 值网 TD bootstrap v2 第一格：用 `make_bootstrap_targets.py` 造出的三个 bootstrap 标签 cache 变体，
# 各训一个 V₂（其余全同 V₁：同一初始 ckpt / 3 epoch / lr 3e-4 / val-games 20 / freeze-bn / backbone 可训）。
#
# 为什么另写：`train_value_net.py` 只从 `<cache>/value_target.npy` 读标签，而三个 λ 的标签各在一个
# **硬链接 cache 变体**里（`cache_all_boot_l<λ>/`，board/stats/player/meta 与 cache_all 同一份 inode）。
#
# 前置（先跑一次）：
#   $PY -u code/test_match/make_bootstrap_targets.py \
#       --cache training_history/value_retrain_v2/cache_all \
#       --ckpt  training_history/value_retrain_v2/v1_terminal.pt --tau 16 --lambdas 0.3,0.5,0.7
#
# 用法： bash code/test_match/_train_value_boot_arms.sh            # λ=0.3,0.5,0.7
#        LAMBDAS="0.5" bash code/test_match/_train_value_boot_arms.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
CK="${CK:-checkpoints/posnet_A_k5_m32.pt}"        # ← 与 V₁ 完全同一起点（只换标签）
CACHEBASE="${CACHEBASE:-training_history/value_retrain_v2/cache_all}"
OUTD="${OUTD:-training_history/value_retrain_v2}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-3e-4}"
VAL_GAMES="${VAL_GAMES:-20}"
LAMBDAS="${LAMBDAS:-0.3 0.5 0.7}"
mkdir -p "$OUTD/logs"

echo "=============================================================="
echo "[bootarms] cache=${CACHEBASE}_boot_l<λ>  ckpt=$CK  epochs=$EPOCHS  lr=$LR  λ=[$LAMBDAS]"
echo "[bootarms] $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================="
fail=0
for L in $LAMBDAS; do
  cache="${CACHEBASE}_boot_l${L}"
  if [ ! -f "$cache/value_target.npy" ]; then
    echo "[bootarms] !! 缺标签 cache $cache（先跑 make_bootstrap_targets.py）" >&2
    fail=1; continue
  fi
  out="$OUTD/v2_boot_l${L}.pt"
  log="$OUTD/logs/v2_boot_l${L}.log"
  echo "[bootarm] λ=$L -> $out"
  "$P" -u code/my_ai/az_intent/train_value_net.py \
      --ckpt "$CK" --cache "$cache" --epochs "$EPOCHS" --lr "$LR" \
      --label-mode terminal --val-games "$VAL_GAMES" --freeze-bn \
      --out "$out" --device cuda > "$log" 2>&1
  rc=$?
  grep -E "标签 mode|epoch|最佳" "$log" | tail -5 | sed 's/^/    /'
  if [ "$rc" -ne 0 ]; then echo "[bootarm] !! λ=$L 失败 rc=$rc（见 $log）" >&2; fail=1; fi
done
echo "[bootarms] done（fail=$fail）"
exit "$fail"
