#!/usr/bin/env bash
# 192 局**完整数据采集**（collect_v3_full）—— 2026-11-13
#
# 计划：`docs/plan_collect_192_full_20261113.md`（定稿）；实施口径：`docs/collect_v3_full_runner_20261113.md`
#
# 一件事：用**现役 unified selfplay 采集器**（`code/my_ai/az_intent/az_selfplay.py`）
#   跑 192 局自对弈，输出到 `training_history/collect_v3_full/`，格式**对齐 collect_v2_s1**
#   （`.npz` + `.ents.jsonl` + `.cand.jsonl` + `.replay.json`），另外多两样：
#     · `*.npz` 新字段 `kills_me` / `kills_opp`（逐决策击杀数，int16，(N,)）；
#     · `dump/sparse_ucb_dump_p<pid>.jsonl`（sparse UCB 树的完整 dump，含 `cands[].leaf_mean/std`）。
#
# ⚠️ **本脚本不会自己开始跑**：2026-11-13 晚机器上 lightning_k 第二批还在跑（CPU 紧），
#   等它跑完由人**手动**执行下面这条（≈ 每局 60~90 核·分，8 并行 ⇒ 12~20 小时）：
#
#     bash code/run_logged.sh collect_v3_full_192 bash code/test_match/_collect_v3_full_192.sh
#
#   断点续采：**同一条命令原样再敲**（已有 `.npz` 的 seed 会被跳过）。
#   冒烟（1 局、6 回合、1 进程、写到 `training_history/_smoke_collect_v3/`）：
#     SMOKE=1 bash code/test_match/_collect_v3_full_192.sh
#
# ── 192 局怎么来的（96 seed × 2 座位/镜像批）──────────────────────────────────────
#   * 自对弈**每一局同时覆盖两个座位**（P0/P1 都是我们自己的搜索，逐决策都落盘）⇒ "座位"不是
#     靠换人实现的，而是靠 `A`/`B` 两个批各 96 局、成对地覆盖"同一 seed 的两个视角批"。
#   * seed 范围**新开**、与既有语料不重叠（实测 `training_history/collect_v2_s1` 用的是
#     9000000..9000255；`fireable_v1` 是它的镜像）：
#       批 A = 9000400 .. 9000495（96）
#       批 B = 9000500 .. 9000595（96）   ⇒ 192 局，B 的第 i 局对 A 的第 i 局
#   * 想改规模：`GAMES=48 SEED_A=9000600 SEED_B=9000700` 之类（记得别和上面的区间重叠）。
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

PY="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
CKPT="${CKPT:-checkpoints/posnet_A_k5_m32.pt}"
SMOKE="${SMOKE:-0}"
GAMES="${GAMES:-96}"                 # 每批局数（× 2 批 = 总局数）
SEED_A="${SEED_A:-9000400}"
SEED_B="${SEED_B:-9000500}"
BLOCKS="${BLOCKS:-A B}"              # 只跑某批：BLOCKS=A
WORKERS="${WORKERS:-8}"              # ⚠️ 8~12；同时开的总进程数别超过 16
MAX_ROUNDS="${MAX_ROUNDS:-512}"      # 完整对局上限（与 collect_v2_s1 一致）
DUMP_EVERY="${DUMP_EVERY:-1}"        # 1 = 每个决策都 dump（体积外推 ~43 GB；2 ⇒ ~22 GB）
DUMP_CANDS="${DUMP_CANDS:-chosen}"   # chosen = 只有中选候选挂整棵树（候选清单仍是全部候选）
OUT="${OUT:-training_history/collect_v3_full}"
if [ "$SMOKE" = "1" ]; then
    # 冒烟：1 局 × 6 回合（12 个决策点），单独目录，跑完删掉
    GAMES=1; SEED_A=9000400; SEED_B=9000500; BLOCKS="A"; WORKERS=1; MAX_ROUNDS="${MAX_ROUNDS_SMOKE:-6}"
    OUT="${OUT_SMOKE:-training_history/_smoke_collect_v3}"
fi
DUMP_DIR="$OUT/dump"
LOG_DIR="$OUT/logs"
mkdir -p "$OUT" "$DUMP_DIR" "$LOG_DIR"

# ── 搜索配置 = 现役 unified selfplay + 完整 dump（`docs/plan_collect_192_full_20261113.md` §0/§1）──
#   BASE 的逐项数值走下面的**命令行参数**（与 collect_v2_s1 那次逐字相同：
#   iters=256 / depth4 / k=24 / cand_k=48 / rollouts=64 / horizon=16 / batch=32 /
#   rollout mode=random+opponent+decay(1.0,3.0) / share_prefix / seed=53 / rounds 预算=49152）。
# ── 配置基线 = `_us_vs_external.sh` 的 `BASE` **逐字全量** ─────────────────────────
#   用户 2026-11-13 拍板：**直接复用 BASE 全部参数，不精简、不删**（防隐式依赖出问题）。
#   历史遗留参数在 unified+flat 路径下不消费，但保留无害、去掉有风险
#   （2026-11-13 已核查 `az_bridge_ai.py` 的 `AZAI_SEARCH=flat` 分叉）。
#   标注：✅ = 本路径（unified 候选 + sparse UCB 树）**真的消费**；❌ = 历史遗留 / 由下面的 CLI 显式传入
#   （env 这一份只是"别让隐式读取拿到空值"，数值与 CLI 逐项一致）。
#     ✅ 生效：`AZAI_CAND_*`（候选生成）/ `AZAI_SPARSE_UCB_*`（树）/ `AZAI_LEAF_*`（叶值项）/
#              `AZAI_FLAT_SEED`（只当 sparse 种子的兜底）/ `AZAI_BAN_CLASSES` / `AZAI_FEAT_FIREABLE`
#     ❌ 遗留：`AZAI_CKPT` `AZAI_ITERS` `AZAI_DEPTH` `AZAI_SAMPLE_MULT` `AZAI_MODE` `AZAI_POSPIN`
#              `AZAI_MC_*` `AZAI_SKIP1` `AZAI_TCLASS` `AZAI_TPOS` `AZAI_TEMP` `AZAI_POSPRIOR`
#              `AZAI_SEARCH` `AZAI_K` `AZAI_FLAT_BATCH|HORIZON|SHARE_PREFIX|ROLLOUTS|ROLLOUT_MODE|
#              RANDOM_SIDE|PROB_MODE|DECAY_C|DECAY_K|ROUNDS`（这几项由 CLI 逐字传给 az_selfplay）
BASE="AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;AZAI_DEPTH=4;AZAI_SAMPLE_MULT=15;AZAI_MODE=pos-only;AZAI_POSPIN=mc_quiet;AZAI_MC_EVERY=1;AZAI_MC_ROOTONLY=1;AZAI_MC_CELLS=4;AZAI_SKIP1=1;AZAI_TCLASS=0.5;AZAI_TPOS=1.0;AZAI_TEMP=1e-6;AZAI_POSPRIOR=off;AZAI_SEARCH=flat;AZAI_MC_HORIZON=16;AZAI_MC_SCORE=net;AZAI_MC_NET_SAMPLES=4;AZAI_FLAT_BATCH=32;AZAI_FLAT_HORIZON=16;AZAI_FLAT_SHARE_PREFIX=1;AZAI_K=48;AZAI_FLAT_ROLLOUTS=64;AZAI_FLAT_ROLLOUT_MODE=random;AZAI_FLAT_RANDOM_SIDE=opponent;AZAI_FLAT_PROB_MODE=decay;AZAI_FLAT_DECAY_C=1.0;AZAI_FLAT_DECAY_K=3.0;AZAI_FLAT_ROUNDS=49152;AZAI_FLAT_SEED=53"

# ── 在 BASE 上**只叠加**下面几项（用户 2026-11-13 拍板）────────────────────────────
#   ① 候选 = 统一生成器（bandit + 位置游标），② 阶段 2 评估器 = 稀疏 PUCT 树（不是随机 churn），
#   ③ 一棵树覆盖全部候选（根 = 决策点），④ 树内部**不用** stats_mlp 先验
#      ⇒ 让搜索决策不混入 stats_mlp 偏好，后续蒸馏「搜索 Q」更纯粹（cand_root 本就硬编码均匀）。
BASE="$BASE;AZAI_CAND_MODE=unified;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1;AZAI_SPARSE_UCB_PRIOR_MODE=uniform"
#   ⑤ dump（本次采集新增）：候选清单全落 + 中选候选的整棵树 + **每候选叶子值分布**
#      `DUMP_EVERY=1`（用户 2026-11-13 拍板：每决策都 dump，难得采一次记录全一点）。
#      ⚠️ 体积是**实测外推**的 ~40-45 GB（不是 GB 级的 2-6）：
#        · 每决策 dump ≈ 410 B × (n_cand × 64) —— 410 B/迭代取自真实中局 dump
#          （`match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk050/dump_a`，137 个决策：
#           中位 183 KB / p90 823 KB / max 2 MB；n_cand=48 时 ≈ 1.3 MB）。
#        · n_cand 分布取自 collect_v2_s1 的 60 局真实 npz：均值 12.5、中位 8、p90 31。
#        · 每局 684 个决策 × 0.33 MB ≈ 224 MB ⇒ 192 局 ≈ 43 GB（D 盘剩 150 GB，够）。
#      嫌大就 `DUMP_EVERY=2`（≈22 GB）/ `=4`（≈11 GB）。
BASE="$BASE;AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=${DUMP_CANDS:-chosen};AZAI_SPARSE_UCB_DUMP_EVERY=${DUMP_EVERY:-1};AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1;AZAI_SPARSE_UCB_DUMP_PATH=$DUMP_DIR"
#   ⑥ 线程纪律（单局一核；机器上可能还有别的实验在跑）
BASE="$BASE;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;NUMEXPR_NUM_THREADS=1"

# 把 `A=B;C=D;...` 逐个 export（值里没有空格 ⇒ 按 ';' 切就安全）
while IFS='=' read -r _k _v; do
    [ -n "${_k:-}" ] && export "${_k}=${_v}"
done < <(echo "$BASE" | tr ';' '\n')

echo "############ collect_v3_full  smoke=$SMOKE  $(date +%Y-%m-%d\ %H:%M:%S)"
echo "  out=$OUT  dump=$DUMP_DIR  logs=$LOG_DIR"
echo "  块: $BLOCKS  每块 $GAMES 局  并发 $WORKERS  回合上限 $MAX_ROUNDS  ckpt=$CKPT"
echo "  search: unified + sparse_ucb(perdecision) prior=uniform（BASE 全量 + 4 项叠加）"
echo "  dump:   cands=${DUMP_CANDS:-chosen} every=${DUMP_EVERY:-1} leaf_stats=1 -> $DUMP_DIR（预计 ~43 GB）"
# 预检：D 盘剩余空间（every=1 时 dump 外推 ~43 GB；不够就别开，先调 DUMP_EVERY）
FREE_GB=$(df -Pk . 2>/dev/null | awk 'NR==2{print int($4/1048576)}')
if [ -n "${FREE_GB:-}" ] && [ "$FREE_GB" -lt 60 ]; then
    echo "[c3] ⚠️ 当前盘剩余 ${FREE_GB} GB，本批预计要 ~43 GB（every=1）"
    echo "      ⇒ 建议 DUMP_EVERY=2（≈22 GB）再跑，或先清盘"
fi

N_DONE=0
for blk in $BLOCKS; do
    case "$blk" in
        A) SBASE="$SEED_A" ;;
        B) SBASE="$SEED_B" ;;
        *) echo "[c3] !! BLOCKS 里只认 A/B，得到 '$blk'" >&2; exit 2 ;;
    esac
    # ── 待采 seed（跳过已有 npz ⇒ 断点续采）──
    SEEDS=""
    for i in $(seq 0 $((GAMES - 1))); do
        s=$((SBASE + i))
        f=$(printf "%s/az_selfplay_seed%05d.npz" "$OUT" "$s")
        if [ -s "$f" ]; then
            continue
        fi
        SEEDS="$SEEDS $s"
    done
    SEEDS="$(echo "$SEEDS" | xargs 2>/dev/null || true)"
    if [ -z "${SEEDS// /}" ]; then
        echo "[c3] 块 $blk（$SBASE..$((SBASE + GAMES - 1))）已全部采完，跳过"
        continue
    fi
    N_TODO=$(echo "$SEEDS" | wc -w)
    echo ""
    echo "==== [c3] 块 $blk：$N_TODO 局待采（$SBASE 起）$(date +%H:%M:%S) ===="
    echo "[c3] seeds: $SEEDS"
    # 一进程一 job（mp.Pool(workers) ⇒ 同时 $WORKERS 局在跑），整段输出落 `logs/` 一份。
    "$PY" -u code/my_ai/az_intent/az_selfplay.py \
        --checkpoint "$CKPT" \
        --seeds "$(echo $SEEDS | tr ' ' ',')" --workers "$WORKERS" \
        --max-rounds "$MAX_ROUNDS" \
        --iterations 256 --max-depth-rounds 4 \
        --k 24 --sample-mult 15 --t-class 0.5 --t-pos 1.0 \
        --c-puct 1.25 --temp-rounds 30 \
        --native-engine --skip-single-candidate \
        --search unified \
        --cand-k 48 --flat-rollouts 64 --flat-horizon 16 --flat-batch 32 \
        --flat-mode random --flat-random-side opponent --flat-prob-mode decay \
        --flat-decay-c 1.0 --flat-decay-k 3.0 --flat-share-prefix 1 --flat-seed 53 \
        --search-total-rounds 49152 \
        --write-npz --dump-cand 1 --dump-replay 1 \
        --out-dir "$OUT" \
        2>&1 | tee -a "$LOG_DIR/block_${blk}_$(date +%Y%m%d_%H%M%S).log"
    N_DONE=$((N_DONE + N_TODO))
    echo "==== [c3] 块 $blk 结束（提交 $N_TODO 局）$(date +%H:%M:%S) ===="
done

echo ""
echo "############ collect_v3_full 收尾  $(date +%Y-%m-%d\ %H:%M:%S)"
echo "  npz:    $(ls -1 "$OUT"/*.npz 2>/dev/null | wc -l) 局"
echo "  replay: $(ls -1 "$OUT"/*.replay.json 2>/dev/null | wc -l)"
echo "  cand:   $(ls -1 "$OUT"/*.cand.jsonl 2>/dev/null | wc -l)"
echo "  dump:   $(ls -1 "$DUMP_DIR"/*.jsonl 2>/dev/null | wc -l) 个文件，$(du -sh "$DUMP_DIR" 2>/dev/null | cut -f1) ，$(cat "$DUMP_DIR"/*.jsonl 2>/dev/null | wc -l) 行"
echo "  校验：$PY code/test_match/verify_replay.py --dir $OUT --glob '*.replay.json' --quiet"
echo "  （完成判据：npz 192 个 + replay 192 个 + dump 非空；见 docs/collect_v3_full_runner_20261113.md）"
