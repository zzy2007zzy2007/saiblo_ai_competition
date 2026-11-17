#!/usr/bin/env bash
# `bs1hp32sel12`（**训练语料同 12 格** + 单流）的两组配对：把"格采样"与"多流平均"拆开。
#   ① bs1hp32sel12 vs rule      两批（seed 42000– 与 43000–）⇒ n=256
#   ② bs1hp32sel12 vs bs1hp32   一批（seed 42000–）⇒ 128 局（重合率 = 12 格限制的代价）
# 计划：docs/plan_bs1hp_confound_20261117.md
#
# 用法：
#   "D:/Program Files/Git/bin/bash.exe" code/run_logged.sh bs1hp_sel12 \
#       code/test_match/_lb_build_s1hp_sel12.sh
#
# ⚠️ CPU：机器上有一个 13 进程的完整搜索 A/B，总进程上限 16 ⇒ WORKERS=2（+driver = 3）。
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
SEEDS="${SEEDS:-64}"
WORKERS="${WORKERS:-2}"
OUT_ROOT="${OUT_ROOT:-training_history/runs}"
export PYTHONIOENCODING=utf-8

run() {   # run <A> <B> <seed 数> <起始 seed> <输出目录>
    echo
    echo "== A/B：A=$1 vs B=$2，$3 seed × 2 座位 = $(( $3 * 2 )) 局，start_seed=$4 =="
    "$PY" -u code/test_match/lb_build_landing_ab.py \
        --a "$1" --b "$2" --seeds "$3" --workers "$WORKERS" \
        --start-seed "$4" --out "${OUT_ROOT}/$5" || exit 4
}

echo "== 0) sel12 口径自检（采集器同一份抽样 / 同一张网 / 同一合法格集合） =="
"$PY" -u code/test_match/lb_build_s1hp.py --verify-sel12 || exit 3

run bs1hp32sel12 rule "$SEEDS" 42000 lb_build_bs1hp32sel12_vs_rule
run bs1hp32sel12 rule "$SEEDS" 43000 lb_build_bs1hp32sel12_vs_rule_ext
run bs1hp32sel12 bs1hp32 "$SEEDS" 42000 lb_build_bs1hp32sel12_vs_bs1hp32
# 2×2 的最后一格：K=8 平均 × 语料 12 格（= "E3 的标签协议"照字面执行，但不用网）。
# 单决策 ~0.54 s ⇒ 关影子（重合率诊断对这张表不重要）。
echo
echo "== A/B：A=bs1hp32K8sel12 vs B=rule（关影子），$SEEDS seed × 2 座位 = $((SEEDS * 2)) 局 =="
"$PY" -u code/test_match/lb_build_landing_ab.py \
    --a bs1hp32K8sel12 --b rule --seeds "$SEEDS" --workers "$WORKERS" \
    --start-seed 42000 --no-shadow \
    --out "${OUT_ROOT}/lb_build_bs1hp32K8sel12_vs_rule" || exit 4

echo
echo "== 完成：① ② = 256 局，③ = 128 局，④ = 128 局（共 512 局） =="
