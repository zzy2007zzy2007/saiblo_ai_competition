#!/usr/bin/env bash
# E18 训练跑完后的**串行**分析流水（一笔跑完，不要并发第二个训练）。
#   ① 生效性自检 + 逐 iter 行为 + none 组主判据（只读 jsonl/csv，秒级）
#   ② 精确普查（E18 自对弈 16 局回放；L2-可用点数 / 有塔时金币峰值 / QUICK∧200）
#   ③ 镜像 32 局（A=E18、B=E8b）
#   ④ 探针（E18 / E16，无 ban ⇒ 类 17 的反事实可用性 + 金币/塔存活）
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
D=training_history/ppo_v3_e18_ban17_goal
OUT=training_history/_e18_analysis
mkdir -p "$OUT"

step () { echo; echo "==================== $* ===================="; }

step "1) 生效性自检 + 汇总"
$P -u code/test_match/_e18_selfcheck.py "$D" --n-head 40 > "$OUT/selfcheck.txt" 2>&1
head -20 "$OUT/selfcheck.txt"

step "1b) none 组主判据"
$P -u code/test_match/_e18_none_group.py --arms E18,E16,E8b > "$OUT/none_group.txt" 2>&1
cat "$OUT/none_group.txt"

step "1c) 行为并排（E8b / E16 / E18）"
$P -u code/test_match/_e18_cmp_behavior.py > "$OUT/cmp_behavior.txt" 2>&1
cat "$OUT/cmp_behavior.txt"

step "1d) 判据 ①②④ 读数（含 E18 臂）"
$P -u code/test_match/_e14_e15_readout.py --md "$OUT/readout.md" > "$OUT/readout.log" 2>&1
echo "rc=$? → $OUT/readout.md"

step "2) 精确普查（E18 自对弈 16 局 = 8 seed × 2 座位；含 trace-ops）"
$P -u code/test_match/_measure_l2_logits_selfplay.py \
   --ckpt "$D/iter0040.pt" \
   --trace-dir match_results/e18_selfplay_trace \
   --corpus-json match_results/e18_selfplay_corpus.json \
   --run-eval --games 8 --workers 4 \
   --eval-log "$OUT/e18_eval_corpus.log" \
   --compare-json "" --no-extra-quick \
   --md "$OUT/census.md" --json "$OUT/census.json" > "$OUT/census.log" 2>&1
echo "rc=$? → $OUT/census.md"

step "3) 镜像 32 局（A=E18、B=E8b；16 seed × 2 座位）"
$P -u code/test_match/eval_ppo_v3_vs_ppo.py \
   --ckpt-a "$D/iter0040.pt" \
   --ckpt-b training_history/ppo_v3_e8b_scratch_control/iter0040.pt \
   --games 16 --workers 8 --pos-source s1hp \
   --json match_results/e18_ban17_vs_e8b_mirror.json --tag e18_vs_e8b \
   > "$OUT/mirror.log" 2>&1
echo "rc=$?"
$P -u -c "import json;d=json.load(open('match_results/e18_ban17_vs_e8b_mirror.json'));print({k:d[k] for k in ('games','a_wins','b_wins','draws','a_winrate','wilson','dhp_mean','dhp_se','illegal','decisions') if k in d})" >> "$OUT/mirror.log" 2>&1
tail -3 "$OUT/mirror.log"

step "4) 探针（无 ban ⇒ 类 17 反事实可用性）"
for arm in E18 E16; do
  if [ "$arm" = "E18" ]; then CK="$D/iter0040.pt"; else CK=training_history/ppo_v3_e16_hitgate_k50/iter0040.pt; fi
  $P -u code/_e11_l2_avail_probe.py --ckpt "$CK" --games 8 --seed 900000 \
     --out-json "training_history/_e18_probe_${arm}_noban.json" > "$OUT/probe_${arm}.log" 2>&1
  echo "rc=$? ($arm)"
  grep -E "L2 合计|L1 合计|coins_p10|建 |塔存活|闪电" "$OUT/probe_${arm}.log" | head -8
done

echo; echo "==== DONE ===="
