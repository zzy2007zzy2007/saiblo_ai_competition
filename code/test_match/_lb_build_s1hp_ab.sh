#!/usr/bin/env bash
# 建塔落点「决策时现算 Δhp」A/B 的驱动：四组配对
#   bs1hp32  vs rule   （主问：现算 Δhp vs 战略序）
#   bs1hp32  vs e3     （现算 vs 训练成网，同一个标签）
#   bs1hp64  vs rule   （H 更长；建塔没有风暴寿命约束）
#   bs1hp32K8 vs rule  （K=8 条 RNG 偏移平均；检验单流噪声是否致命）
# 计划：docs/plan_build_s1hp_20261117.md
#
# 用法（推荐走 run_logged，全路径 git-bash）：
#   "D:/Program Files/Git/bin/bash.exe" code/run_logged.sh lb_build_s1hp_ab \
#       code/test_match/_lb_build_s1hp_ab.sh
#
# 可覆盖的环境变量：
#   PY=/path/to/python  SEEDS=64  WORKERS=2  START_SEED=42000
#   OUT_ROOT=training_history/runs   RUN_TAG=lb_build
#   PAIRS="bs1hp32:rule bs1hp32:e3 bs1hp64:rule bs1hp32K8:rule"
#   NO_SHADOW_ARMS="bs1hp32K8"   # 这些臂当 A 时关影子（K=8 单决策 1.4 s，影子会再翻一倍）
#
# ⚠️ 变量名别叫 GROUPS：那是 bash 的**特殊数组**（用户组 id）。
#
# ⚠️ CPU：机器上有一个 13 进程的完整搜索 A/B 在跑，**总进程上限 16** ⇒ 只能 WORKERS=2
#    （+driver = 3，正好 16）。跑之前先数 `Get-Process python`：>13 就等 60 s 再数。
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
SEEDS="${SEEDS:-64}"          # seed 数（×2 座位 = 局数）
WORKERS="${WORKERS:-2}"
START_SEED="${START_SEED:-42000}"
OUT_ROOT="${OUT_ROOT:-training_history/runs}"
RUN_TAG="${RUN_TAG:-lb_build}"
PAIRS="${PAIRS:-bs1hp32:rule bs1hp32:e3 bs1hp64:rule bs1hp32K8:rule}"
NO_SHADOW_ARMS="${NO_SHADOW_ARMS:-bs1hp32K8}"
export PYTHONIOENCODING=utf-8

echo "== 0a) rollout 重构等价性 + ②主对局 RNG 零污染（两个进程，enable 必须先于建局） =="
"$PY" -u code/test_match/lb_build_s1hp.py --verify || exit 3
"$PY" -u code/test_match/lb_build_s1hp.py --verify-rng || exit 3

echo
echo "== 0b) 共享内核回归：三臂等价性 selftest（证明没动 rule/e3/inc 的执行路径） =="
"$PY" -u code/test_match/lb_build_landing_ab.py --selftest || exit 3

gi=0
for pair in $PAIRS; do
    ARM_A="${pair%%:*}"
    ARM_B="${pair##*:}"
    gi=$((gi + 1))
    EXTRA=""
    for ns in $NO_SHADOW_ARMS; do
        if [ "$ns" = "$ARM_A" ]; then EXTRA="--no-shadow"; fi
    done
    echo
    echo "== ${gi}) 真对局 A/B：A=${ARM_A} vs B=${ARM_B}，${SEEDS} seed × 2 座位 = $((SEEDS * 2)) 局 ${EXTRA} =="
    # shellcheck disable=SC2086
    "$PY" -u code/test_match/lb_build_landing_ab.py \
        --a "$ARM_A" --b "$ARM_B" --seeds "$SEEDS" --workers "$WORKERS" \
        --start-seed "$START_SEED" $EXTRA \
        --out "${OUT_ROOT}/${RUN_TAG}_${ARM_A}_vs_${ARM_B}" || exit 4
done

echo
echo "== 全部完成（${gi} 组） =="
