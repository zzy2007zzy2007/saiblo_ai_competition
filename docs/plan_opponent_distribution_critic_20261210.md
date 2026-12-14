# Opponent-distribution Vsep critic calibration plan (2026-12-10)

## Goal and scope

Build an offline-only, deployment-compatible prototype of a small `vsep` critic fitted to archived C002 games against the runner-up and champion. The target is future discounted change in C002-perspective base-HP difference, with `gamma=0.99`. This is a calibration study, not a production default change, a match, or a claim that value prediction alone improves action strength.

The prototype will load the existing `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`, keep its architecture and feature pipeline, and train only `policy.value_head`. The frozen checkpoint is the existing-E3 baseline. Policy and class heads remain unchanged. No official `Ant-Game` files or deployment defaults will be modified.

## Source games and frozen split

Use only complete, archived, legal C002 engine games:

- Runner-up seeds 7–14: `match_results/ladder_logs/E3_G99_CRITICLEAF_VS_RUNNERUP_16`.
- Runner-up seeds 15–22: `match_results/ladder_logs/C002_M52_RU_15_22_J8_20261203`.
- Champion seeds 15–30: `match_results/ladder_logs/C002_M52_CHAMP_15_30_J8_20261203`.

The initial log inventory found 64/64 game records with `verdict=engine`, `terminal=True`, and `illegal=0`. Before extracting examples, replay every included game from its logged seed and operations with the C++ `GameStateFacade`; require exact logged final round and HP/winner parity. Exclude a whole game if any action is unparsable, illegal, missing, or its replay endpoint differs.

Split by source seed, not by decision row, so seat-swapped games cannot leak across splits. Reserve all seed IDs 15–22 across both opponents for later C027 counterfactual candidate-rank verification; no examples from these seeds may be used for fitting or model/epoch selection. On the remaining games, freeze:

| Split | Runner-up seeds | Champion seeds | Seed clusters | Games |
|---|---|---|---:|---:|
| Train | 7–12 | 23–28 | 12 | 24 |
| Validation | 13–14 | 29–30 | 4 | 8 |
| Reserved, not used here | 15–22 | 15–22 | 8 | 32 |

Both seats from a seed stay together. The source opponent and seed are explicit metadata; results will report each opponent separately. The validation set is small (two seed clusters per opponent) and will be treated as an early-stopping/gate diagnostic, not an independent strength estimate. The reserved seed group stays untouched for a later candidate-ranking check on C027 branch roots.

## State timing, features, and target

Reconstruct the state before each player's own decision: P0 before P0's operation; P1 after applying P0's operation and before P1's operation. This matches the deployment input timing. Encode with the same feature extractor used by `critic_leaf.py` (`FeatureExtractor(max_actions=96)`) and the same board/stats dtypes and observation fields used by `CriticLeaf.values`.

For player `p`, define `d_t = hp_p(t) - hp_other(t)`. Consecutive own-decision transitions use `r_t = d_{t+1} - d_t`; the last transition uses terminal `d_terminal - d_last`. The fitted label is the exact backward return `G_t = r_t + 0.99 G_{t+1}`, with terminal bootstrap zero. This is the collector's per-seat reward timing and sign convention (`ppo_v3_collect.py`); it must be checked against `compute_returns`/`compute_gae` conventions before extraction. The label represents future HP-difference increments, not terminal HP difference. It does not include PPO auxiliary rewards.

The deployed leaf value remains `hp_diff(leaf) + gamma^Δ V(leaf)` for nonterminal leaves and exact `hp_diff(leaf)` for terminal leaves. Training targets use one factor of gamma per own decision, matching PPO's per-seat trajectory discount; deployment currently discounts by engine-round delta. Record this decision-vs-round approximation explicitly and do not claim exact rollout-return equivalence.

## Models and comparisons

1. **Existing E3 critic:** frozen iteration-50 `vsep` checkpoint, evaluated with deployment-identical feature encoding and raw HP output.
2. **Train-only baseline:** a scalar mean return estimated only from the training split; also report a descriptive opponent-by-phase mean baseline whose bins are estimated from train rows only. Neither may use validation/reserved targets to set means.
3. **Opponent-distribution prototype:** initialize from the same E3 checkpoint; freeze every parameter except `value_head`; train on train rows only, select epoch by validation MSE. Fix optimizer, learning rate, seed, epoch ceiling, normalization (train-only), and early-stopping rule in the script/metadata before observing validation metrics. The prototype is evaluated once on the frozen validation split.

Report sample counts by source game, seed cluster, opponent, seat, and absolute round phase (early 0–127, middle 128–255, late 256+); report MSE/MAE/R² in HP, plus per-seed-cluster errors. Weight opponents equally in the primary validation summary so the champion's larger inventory cannot dominate. Give a seed-cluster bootstrap interval descriptively; do not bootstrap individual decisions as independent samples.

## Predeclared evidence gate

Proceed to a separate, held-out C027 candidate-rank verification only if the prototype lowers opponent-balanced validation MSE by at least 5% versus both the frozen E3 critic and the train-only global-mean baseline, while neither opponent's validation MSE is more than 10% worse than its frozen-E3 MSE. Otherwise archive the prototype and diagnostics without scoring C027 reserved roots. Even if the gate passes, C027 ranking remains a small, selected diagnostic and cannot establish match-strength improvement.

## Implementation and verification

1. Add an offline script under `code/test_match/` (or another non-deployment `code/` location) that parses complete archived SDK action logs, replays all games through the existing C++ facade, encodes exact per-seat observations, constructs backward discounted labels, and writes compact arrays plus split/source metadata under a new `training_history/` output folder.
2. Verify replayed `RESULT` round, both base HP values, winner, and zero illegal actions against every source log. Verify a manual two-decision return calculation and direct equality against the existing `compute_returns` convention on a synthetic trajectory. Verify the E3 baseline forward on stored rows equals `CriticLeaf.values` future component before any fitting.
3. Train only the `vsep` value head with deterministic single-process settings. Keep the original checkpoint immutable; save prototype checkpoints and the full training/validation curves only under the experiment output.
4. Report whether the gate passed, the exact train/validation/reserved counts, opponent/phase results, and all implementation limits. No external match or deployment change is part of this task.

While C033 is active, cap this work at one Python process and one CPU thread; no multiprocess replay or extra game jobs.
