#!/usr/bin/env bash
# Gated, resumable C049/C048/C002 pilot mirror sequence. No games run with --dry-run.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
if (($#)); then
  echo "usage: bash code/test_match/run_ppo_runnerup_pilot_mirrors.sh [--dry-run]" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
BATCH_TAG="${PILOT_BATCH_TAG:-PILOT8750000_8750007_$(date +%Y%m%d_%H%M%S)}"
SEEDS="8750000-8750007"
MATCH_ROOT="match_results/ppo_runnerup_${BATCH_TAG}"
RUNNER="code/test_match/ab_search_modes.py"
M52_AI="code/test_match/az_bridge_ai_m52_criticleaf.py"
PILOT_AUDIT="code/test_match/audit_ppo_runnerup_pilot.py"
MIRROR_AUDIT="code/test_match/audit_m52_actor_mirror.py"
REGISTRY="docs/battle_config_registry.md"

C048_TRAIN="training_history/ppo_runnerup_mixture_20261211/pilot_control/iter0008.pt"
C049_TRAIN="training_history/ppo_runnerup_mixture_20261211/pilot_mixed/iter0008.pt"
C048="checkpoints/ppo_m52_selfplay_pilot8_seed740.pt"
C049="checkpoints/ppo_m52_runnerupmix25_pilot8_seed740.pt"
C002="training_history/ppo_v3_e3_long/iter0150.pt"
CRITIC="checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"

if ((DRY_RUN)); then
  echo "DRY RUN: artifacts and audits are intentionally not checked."
else
  echo "Checking both pilot training arms..."
  "$PYTHON_BIN" "$PILOT_AUDIT" \
    --control-dir "$(dirname "$C048_TRAIN")" --mixture-dir "$(dirname "$C049_TRAIN")"
  for f in "$C048_TRAIN" "$C049_TRAIN" "$C048" "$C049" "$C002" "$CRITIC"; do
    [[ -f "$f" ]] || { echo "required file missing: $f" >&2; exit 1; }
  done
  "$PYTHON_BIN" - "$C048_TRAIN" "$C048" "$C049_TRAIN" "$C049" <<'PY'
import hashlib, sys
from pathlib import Path
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
for source, frozen in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    a, b = sha(source), sha(frozen)
    print(f"SHA256 {source} {a}")
    print(f"SHA256 {frozen} {b}")
    if a != b:
        raise SystemExit(f"frozen checkpoint hash mismatch: {source} != {frozen}")
PY
  grep -F '| **C048 ' "$REGISTRY" | grep -Fq "$(basename "$C048")" || {
    echo "C048 archive is not registered in $REGISTRY" >&2; exit 1;
  }
  grep -F '| **C049 ' "$REGISTRY" | grep -Fq "$(basename "$C049")" || {
    echo "C049 archive is not registered in $REGISTRY" >&2; exit 1;
  }
  echo "Training audit, frozen checkpoint hashes, and registry entries passed."
fi

env_for_actor() {
  printf 'AZAI_M52_ACTOR_CKPT=%s;AZAI_LEAF_CRITIC_CKPT=%s;AZAI_LEAF_CRITIC_GAMMA=0.99;AZAI_LEAF_CRITIC_HP_SCALE=1.0;AZAI_TORCH_THREADS=1' "$1" "$CRITIC"
}

print_command() {
  printf '%q ' "$@"
  printf '\n'
}

run_pair() {
  local name="$1" a_label="$2" b_label="$3" actor_a="$4" actor_b="$5"
  local tag="${BATCH_TAG}_${name}"
  local out_dir="${MATCH_ROOT}/${name}"
  local env_a env_b
  env_a="$(env_for_actor "$actor_a")"
  env_b="$(env_for_actor "$actor_b")"
  local -a command=("$PYTHON_BIN" "$RUNNER" --seeds 8750000 8750001 8750002 8750003 8750004 8750005 8750006 8750007
    --jobs 8 --paired-sides --resume --retry-invalid 1 --out-dir "$out_dir"
    --ai-script "$M52_AI" --flat-env "$env_a" --mcts-env "$env_b")
  local -a logged=(bash code/run_logged.sh "ppo_runnerup_${BATCH_TAG}_${name}")
  if ((DRY_RUN)); then
    echo "[$name] A=$a_label ($actor_a), B=$b_label ($actor_b); fixed C002 G99 critic, HP scale 1, torch threads 1"
    print_command env "AB_SEARCH_SUFFIX_TAG=_${tag}" MVS_STDERR_SUFFIX=1 "${logged[@]}" "${command[@]}"
    print_command "$PYTHON_BIN" "$MIRROR_AUDIT" --run-dir "$out_dir" --seed-range "$SEEDS" \
      --a-actor "$actor_a" --b-actor "$actor_b" --stderr-tag "_${tag}"
    return 0
  fi

  echo "=== $name: $a_label (A) vs $b_label (B) ==="
  env "AB_SEARCH_SUFFIX_TAG=_${tag}" MVS_STDERR_SUFFIX=1 "${logged[@]}" "${command[@]}"
  echo "Auditing terminal results and startup configuration for $name..."
  "$PYTHON_BIN" "$MIRROR_AUDIT" --run-dir "$out_dir" --seed-range "$SEEDS" \
    --a-actor "$actor_a" --b-actor "$actor_b" --stderr-tag "_${tag}"
}

# Each pair is audited before the next pair is allowed to begin.
run_pair c049_vs_c048 C049 C048 "$C049" "$C048"
run_pair c049_vs_c002 C049 C002 "$C049" "$C002"
run_pair c048_vs_c002 C048 C002 "$C048" "$C002"
if ((DRY_RUN)); then
  echo "Dry-run command listing complete; no matches were launched."
else
  echo "All three mirror batches passed strict terminal and actor/critic wiring audits."
fi
