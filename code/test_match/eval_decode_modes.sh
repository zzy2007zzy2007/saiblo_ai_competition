#!/usr/bin/env bash
# M5 任务 2 预备：**三档解码对比**（同一 ckpt，64 局 × 3 档，`--seed0 7000000` ⇒ 可逐局配对）
#
# 要回答：**T=1 的采样随机性到底亏不亏**。
#   argmax ≈ sample 或更好 ⇒ 随机性不是问题，而且能确定性部署（M4 部署前的关键问题）
#   argmax 明显更差     ⇒ 策略还太平（分布本身没学出偏好 ⇒ 贪心会塌）
#
# ⚠️ 等长跑 `ppo_v3_m5_long` 结束后再跑（本脚本 8 workers + 1 主进程 = 9 进程）。
# 用法:
#   bash code/test_match/eval_decode_modes.sh <ckpt> [games] [pos_source]
set -u
CK="${1:?用法: eval_decode_modes.sh <ckpt> [games=32] [pos_source=s1hp]}"
GAMES="${2:-32}"
POS="${3:-s1hp}"
P=D:/anaconda3/envs/pytorch-gpu/python.exe
E=code/test_match/eval_ppo_v3_vs_rv4.py
OUT=match_results
mkdir -p "$OUT"
for mode in sample argmax-no-hold argmax; do
  bash code/run_logged.sh "decode3_${mode}" "$P" "$E" --ckpt "$CK" --games "$GAMES" --workers 8 \
      --policy-mode "$mode" --pos-source "$POS" --seed0 7000000 \
      --json "$OUT/decode3_${mode}.json" 2>&1 | tail -2
done
echo "[decode3] 用 python _tmp_paired.py <a.json> <b.json> 做逐局配对（sample 为基准）"
