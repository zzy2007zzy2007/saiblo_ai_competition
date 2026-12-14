# C002 DOWNGRADE-veto BUILD candidate: fixed-root H16/N64 readout

## Finding

This offline experiment evaluated one extra BUILD candidate at archived C002
roots where PPO top-1 was DOWNGRADE, the logged action was HOLD, and BUILD was
legal. Across 32 fixed roots per opponent, the added candidate's H16/N64
CriticLeaf score exceeded the existing menu's best DOWNGRADE at both
diagnostic salts in 24/32 champion roots and 23/32 runner-up roots. Against
HOLD, the evidence was much weaker: BUILD scored higher at both salts in
13/32 champion roots and 16/32 runner-up roots. Mean BUILD-minus-HOLD across
the two paired diagnostic salts was −0.087 HP (champion) and −0.030 HP
(runner-up); seed-cluster bootstrap 95% intervals were [−0.267,+0.090] and
[−0.237,+0.175] HP.

So the selected BUILD often outranked the available demolition candidate, but
did not show a consistent H16 advantage over HOLD in this sample. This is a
short-rollout value diagnostic, not evidence of improved play. No game matches
were run.

## Frozen roots and validation

The candidate pool came from the already verified C002-versus-champion and
C002-versus-runner-up full-game traces. The previous class census counted
5,281 champion and 6,228 runner-up C002 decisions with top-1 DOWNGRADE,
logged HOLD, and BUILD in the legal class mask. From those rows we selected
one root per archived game using fixed seed 20261210 and stage-by-seat
round-robin ordering: 32 per opponent, 16 P0 and 16 P1, 12 early / 10 mid /
10 late, exactly two roots per base seed. Sampling did not use the source
terminal score or any short-rollout result.

All 64 roots passed native C++ state replay, recomputed top-1 DOWNGRADE and
legal BUILD checks, and stock-search reproduction of the logged HOLD under
seed 53. Stock menus contained one legal downgrade at 63 roots and two at one
root. The added operation was the first exact-legal position from the
production `PpoMenu.positions(state, player, BUILD)` S1HP/H32 ordering (default
`x` tie-break). Adding it after the existing menu preserved every stock
candidate score exactly at seed 53; each root received exactly one extra
64-rollout candidate, with a maximum of 1,024 H16 simulated advances before
early-terminal truncation.

For controlled action comparisons, HOLD, the source-menu highest-scoring
non-HOLD DOWNGRADE, and the S1HP/H32 BUILD were each scored alone as candidate
index zero at seeds 59 and 61. Thus all three actions within a salt used the
same rollout seed, decision index, candidate index, and sample order. These
common-stream scores are diagnostic alternatives to the production-menu
seed-53 scores, whose candidate-specific RNG streams are intentionally
preserved for baseline verification.

## Results

`Δ` is the BUILD score minus the comparison action. “Positive both” requires
strictly positive Δ at both diagnostic salts for that root. The `seed53 menu`
column is the fraction where the appended BUILD score exceeded the HOLD score
in the augmented production menu; it is descriptive and uses the ordinary
candidate-index streams.

| Opponent | Roots | Δ BUILD−HOLD mean across salts | Positive both salts | Δ BUILD−DOWNGRADE mean across salts | Positive both salts | BUILD selected in augmented seed-53 menu |
|---|---:|---:|---:|---:|---:|---:|
| Champion | 32 | −0.087 HP | 13/32 (40.6%) | +0.595 HP | 24/32 (75.0%) | 16/32 (50.0%) |
| Runner-up | 32 | −0.030 HP | 16/32 (50.0%) | +0.458 HP | 23/32 (71.9%) | 14/32 (43.8%) |

The two salts gave the same sign for BUILD−HOLD on 31/32 roots in each
opponent cohort. Salt-averaged BUILD−HOLD means by stage were:

| Opponent | Stage | n | Mean Δ BUILD−HOLD | Positive at both salts |
|---|---|---:|---:|---:|
| Champion | Early | 12 | +0.023 HP | 5/12 |
| Champion | Mid | 10 | −0.226 HP | 3/10 |
| Champion | Late | 10 | −0.078 HP | 5/10 |
| Runner-up | Early | 12 | +0.013 HP | 6/12 |
| Runner-up | Mid | 10 | −0.064 HP | 4/10 |
| Runner-up | Late | 10 | −0.049 HP | 6/10 |

Seed-cluster intervals resampled the 16 base seeds within each opponent 20,000
times (seed 20261210), with both seat roots kept together. The intervals for
mean two-salt BUILD−HOLD were [−0.267,+0.090] HP versus champion and
[−0.237,+0.175] HP versus runner-up. The per-root action sample is
stage-stratified, not weighted to real-game decision frequency; the
intervals quantify only seed variation in these selected roots.

## Reproduction and limits

The collection script pins the C002 top-1/KPOS8 menu, E3 iter150 policy,
CriticLeaf G99 checkpoint, flat random/opponent/decay rollout settings, and
one Torch/BLAS thread. The native SDK C++ facade is used for state replay,
legality, and H16/N64 scoring. Source terminal scores are used only to verify
archive integrity, never to select roots or compare candidate values.

```bash
bash code/run_logged.sh c002_downgrade_veto_build_smoke2_20261210 \
  /d/anaconda3/envs/pytorch-gpu/python.exe -u \
  code/test_match/collect_c002_downgrade_veto_build.py --phase smoke

bash code/run_logged.sh c002_downgrade_veto_build_20261210 \
  /d/anaconda3/envs/pytorch-gpu/python.exe -u \
  code/test_match/collect_c002_downgrade_veto_build.py --phase collect
```

Artifacts: [fixed-root inventory](../training_history/c002_downgrade_veto_build_20261210/inventory.json),
[raw scores](../training_history/c002_downgrade_veto_build_20261210/raw.jsonl),
[smoke output](../training_history/runs/20261210_130706_c002_downgrade_veto_build_smoke2_20261210/output.log),
[full run output](../training_history/runs/20261210_130732_c002_downgrade_veto_build_20261210/output.log),
[collector](../code/test_match/collect_c002_downgrade_veto_build.py), and
[pre-registered protocol](plan_c002_downgrade_veto_build_20261210.md).

H16 values are noisy short-horizon critic estimates; positive differences do
not imply terminal benefit. The selected roots are conditional on the
DOWNGRADE-veto-HOLD gate and cannot estimate how often the gate occurs or
represent all C002 decisions. Follow-up matches require separate authorization
and should compare fresh terminal continuations.
