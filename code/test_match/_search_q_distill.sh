#!/usr/bin/env bash
# 「搜索 Q 蒸馏进 Q 网」全流程（2026-11-14）
#
# 六步（每步都可单独重跑，见 `code/my_ai/az_intent/build_search_q_cache.py` 顶部注释）：
#   ① --extract   16 个 dump 文件并行正则解析（52 GB / ~50 s）
#   ② --index     每段 = 一局，按 12 元指纹配到 seed + n_cand/chosen_idx 交叉校验
#   ③ --build     预计算冻结 encoder 的 state_emb + 拼 cache
#   ④ --verify    对齐/标签自检（score vs leaf_mean 等价性、state_emb 等价性）
#   ⑤ --run-all   9 条臂（q/static/state × search/s1/score/abs_hp）
#   ⑥ --probe     按动作分组 Q 表 / 闪电读数 / 决策内排序 / 方差分解
#
# 用法（实验记录走 run_logged，见 docs/experiment_log.md）：
#   bash code/run_logged.sh search_q_distill bash code/test_match/_search_q_distill.sh
#
# 数据：training_history/collect_v3_full（192 局 / dump 52.8 GB / npz+ents+cand 各 192 份）
# 产物：training_history/search_q_distill/（不入库）
set -eu

PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
S="code/my_ai/az_intent/build_search_q_cache.py"
export PYTHONIOENCODING=utf-8

echo "############ search_q_distill  $(date '+%Y-%m-%d %H:%M:%S')"
echo "python: $PY"

echo "===== ① extract（解析 16 个 dump 文件）====="
"$PY" -u "$S" --extract --workers "${WORKERS:-8}"

echo "===== ② index（dump 段落 → 局号 + 对齐校验）====="
"$PY" -u "$S" --index

echo "===== ③ build（state_emb + cache）====="
"$PY" -u "$S" --build

echo "===== ④ verify（自检）====="
"$PY" -u "$S" --verify

echo "===== ⑤ run-all（9 条臂）====="
"$PY" -u "$S" --run-all

echo "===== ⑥ probe（读数）====="
"$PY" -u "$S" --probe

echo "############ search_q_distill 收尾  $(date '+%Y-%m-%d %H:%M:%S')"
