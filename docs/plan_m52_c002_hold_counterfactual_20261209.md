# M52 C002: PPO top-1 HOLD counterfactual plan (2026-12-09)

## Question

When M52's actual masked PPO class argmax is HOLD, does the best legal position from the runner-up class produce a better C002 flat-rollout outcome than HOLD?

## Source and sampling

- Use actual C021/C002 mirror replay logs from 2026-12-09, selecting only C002 seat decisions where the masked `PpoMenu.class_probs` argmax is HOLD and at least one non-HOLD class is legal. Record PPO top-1 class separately from logged action; veto-HOLD decisions with non-HOLD PPO argmax are excluded.
- Target 48–64 points, round-robin across seeds, seats and early/mid/late stages. Record the full inventory count and how the sample was selected.
- At each point, retain HOLD plus up to eight legal positions from the highest-probability non-HOLD class, in canonical stage-1 order. Use C002 N=64, H=16, random-opponent schedule, seed 53 and the G99 E3 iter50 critic.
- Generate 128 samples per candidate, using 64 samples to select the best runner-up position and the other 64 as held-out evaluation. Preserve the full C002-64 outcome descriptively. Report runner-up classes, candidate counts and availability.

## Outcomes

- For each point, compare candidate score minus HOLD on both selection and held-out halves. Report held-out best-position win/tie/loss fractions and Δ≥0.25/0.5/1 HP.
- For selection gates 0/0.25/0.5/1 HP, report switch fraction, held-out positive/negative rates, and net mean gain across all points (unswitched points contribute zero). Keep held-out threshold prevalence distinct from the gate results.
- Scores use canonical `CriticLeaf.values`: root-player `hp_diff(leaf)+0.99^seat_decision_offset*V(leaf)` with terminal exact HP; preserve H16 depth, early-terminal mask and seat/round offset.

## Validation and execution

- Before collection, inspect the actual search dispatch to verify whether HOLD-only candidate menus call `FlatRolloutGreedy.search`; validate one canonical C002 HOLD point has exactly 64 samples. Confirm class masking, runner-up class and stage-1 position order against M52 source.
- Use replayed SDK/C++ engine states and deterministic per-point/per-candidate seeds. No production behavior changes and no formal battle.
- Run the registered collection through `D:/Program Files/Git/bin/bash.exe` and `bash code/run_logged.sh`; limit workers to 6–8. Save compact per-point arrays and metadata under `training_history/m52_c002_hold_counterfactual_20261209/`, then document aggregate results here and in the experiment log.

## Results

- The route check passed: `FlatRolloutGreedy.search` runs even when its candidate menu contains only HOLD. A smoke on a real C002 decision produced HOLD plus eight runner-up BUILD positions at H16/G99. N128's first 64 HOLD trajectories matched an independent N64 helper trace within 1.55e-6 HP; a stock HOLD-only `searcher.search` call matched that N64 mean within 3.84e-8 HP.
- Source inventory: the 32 C021/C002 paired game logs contain 13,560 actual C002 logged HOLDs among 16,321 C002 decisions (83.08%). The class audit was stratified at up to four logged HOLD points per game and stage (early/mid/late): 384 sampled logged HOLDs, of which 195 had PPO masked top-1 HOLD (50.8%), 189 were veto/other-class HOLDs, and one of those 195 lacked a legal second-class position. Thus 194/384 were eligible in this audited sample; this is not a population estimate because only the stratified sample was class-audited.
- Selected 64 eligible points across all 16 seeds and 32 game/seat logs: seat P0/P1 34/30; stage early/mid/late 25/17/22. Exact runner-up class counts: BUILD 30, DOWNGRADE 33, DEFLECTOR 1. Position counts were 8 for 30 points, 3 for 2, 2 for 1, and 1 for 31; HOLD plus every retained position passed the engine legality check.
- Collection used 128 samples per candidate and H16, with the first 64 used only to select the best runner-up position and the second 64 reserved for evaluation. Candidate index 0 was HOLD, preserving C002's actual N64 random stream; runner-up positions used indices 1 onward. Canonical critic was E3 iter0050, γ=.99, HP scale 1.0. Dataset: 343 candidate arrays (64 HOLD + 279 positions), 43,904 traces, 64 NPZs. All arrays were finite and passed shape `(candidate_count+1,128,17)`, valid-depth, terminal-padding, and round-offset checks. Four CUDA workers finished in 181 seconds wall time; no game simulation or production change was made.

| Runner-up selected on first 64 | Held-out Δ vs HOLD (second 64) |
|---|---:|
| Best runner-up position: positive / tie / negative | 37 / 2 / 25 of 64 |
| Δ ≥ 0.25 / 0.5 / 1 HP | 29 / 18 / 11 of 64 |
| Mean held-out Δ | +0.131 HP |

| Selection-fold switch threshold | Switched | Held-out + / tie / − among switches | Mean gain over all 64 points (unswitched = 0) |
|---:|---:|---:|---:|
| ≥ 0 HP | 42/64 (65.6%) | 36 / 2 / 4 | +0.441 HP |
| ≥ 0.25 HP | 29/64 (45.3%) | 27 / 0 / 2 | +0.416 HP |
| ≥ 0.5 HP | 18/64 (28.1%) | 18 / 0 / 0 | +0.371 HP |
| ≥ 1 HP | 13/64 (20.3%) | 13 / 0 / 0 | +0.312 HP |

The primary gate ≥0.5 estimate above is +0.371 HP per point from first-fold selection and second-fold evaluation. As a two-fold sensitivity, averaging the two reciprocal selection/evaluation directions gives +0.364 HP; its seed-cluster bootstrap 95% interval is +0.231 to +0.515 HP (independent parent check). The threshold prevalence above is based on held-out scores for the position selected from the first fold; it is not an oracle over held-out candidates. The 128 samples are split into two folds per point and do not create 128 independent decision points.

By runner-up class, held-out best-position Δ was positive / tie / negative for BUILD 27/1/2 (n=30; ≥0.5 HP in 17/30), DOWNGRADE 10/1/22 (n=33; ≥0.5 HP in 1/33), and DEFLECTOR 0/0/1 (n=1). This points to a class-specific effect in this selected sample, chiefly BUILD. The C002 N64 HOLD mean scores are descriptive states, not outcomes from a new match.

Files: [collector](../code/test_match/collect_m52_c002_hold_counterfactual.py), [summary](../training_history/m52_c002_hold_counterfactual_20261209_v2/summary.json), [metadata](../training_history/m52_c002_hold_counterfactual_20261209_v2/metadata.json), and per-point NPZs below that directory. The authoritative successful run is `training_history/runs/20261209_100801_m52_c002_hold_counterfactual_20261209_v2/`.
