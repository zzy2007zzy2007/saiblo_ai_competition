# C002 downgrade-to-HOLD flat score gaps (2026-12-09)

## Question

For logged C002 decisions where the masked PPO top-1 class was DOWNGRADE but the actual action was HOLD, how far did the flat rollout score for HOLD exceed the strongest legal downgrade candidate?

## Method

- Source the same 32 C021/C002 game-seat replay logs. Enumerate actual logged HOLD decisions and recompute the masked `PpoMenu.class_probs` top-1 from exact SDK/C++ replay states. Sample eight eligible decisions per game-seat log with a deterministic RNG, before rerunning search; do not condition selection on the rerun result.
- For every selected state, run the unmodified canonical C002 `searcher.search` with N=64, H=16, G99 E3 iter0050 critic, HP scale 1, random-opponent decay schedule, seed 53, and `decision_idx=round+1`. Use the actual PpoMenu order: legal downgrade candidates first in menu order, then HOLD. Assert menu legality and record whether the rerun selects HOLD; report mismatches separately.
- Record every candidate operation and flat score, plus `Q(HOLD)-max Q(DOWNGRADE)`, legal candidate count, actual logged action, proposal class, seat, round, game, and stage. Use per-game eligible-frame counts for prevalence weights if samples are balanced by game.

## Reporting and validation

- Report sample count, rerun-HOLD agreement, legal downgrade counts, median/P10/P25/P75/P90/P95 gap, and shares at ≤0.05/0.1/0.25/0.5/1 HP. Include early/mid/late summaries when sample sizes allow.
- Replay and PPO class selection must reproduce the recent full audit: C002 has 5,837 logged-HOLD decisions after DOWNGRADE top-1 among 6,851 DOWNGRADE proposals, across 32 logs. The sample frame is those 5,837 points only.
- Run collection with six to eight CPU workers using Git for Windows bash and `bash code/run_logged.sh`; no production changes and no formal battle. Save raw candidate-score JSONL and summary under `training_history/m52_c002_downgrade_veto_gap_20261209/`.

## Results

- The full recent replay audit found 5,837 eligible logged-HOLD decisions (top-1 class DOWNGRADE) in 32 game-seat logs. We sampled eight per log, 256 total; every point was selected from the logged action/class frame before rerunning search. Each point has weight `eligible count in that log / 8`, totaling the full 5,837 frame.
- All 256 stock C002 reruns reproduced logged HOLD, with no mismatches. Each search used N64/H16, γ=.99 E3 iter0050 critic and decision index `round+1`; actual menu order was downgrade positions then HOLD. Every selected candidate passed engine legality checks. The score gap is `Q(HOLD)-max Q(DOWNGRADE)` from the flat-search score vector.

| Weighted gap statistic | HP |
|---|---:|
| Mean | 0.765 |
| P10 / P25 | 0.099 / 0.254 |
| Median | 0.481 |
| P75 / P90 / P95 | 1.076 / 1.692 / 2.059 |
| Sample maximum | 4.538 |

| Gap ≤ | Weighted share |
|---:|---:|
| 0.05 HP | 5.1% |
| 0.1 HP | 10.1% |
| 0.25 HP | 24.7% |
| 0.5 HP | 51.1% |
| 1 HP | 71.7% |

Weighted legal downgrade-menu size was one candidate in 93.3% of points, two in 5.75%, and three in 0.95%. Stage weighted medians were early 0.557 HP (n=69), mid 0.468 (n=82), and late 0.472 (n=105); gap≤0.5 shares were 46.1%, 52.2%, and 53.3%. Eight CPU workers completed in 51 seconds. The sample is balanced across files rather than proportional to veto prevalence, so all aggregate distribution figures use per-log weights; gaps are the stochastic C002 N64 flat scores, not match outcome deltas.

Artifacts: [collector](../code/test_match/collect_m52_c002_downgrade_veto_gap.py), raw per-candidate scores `training_history/m52_c002_downgrade_veto_gap_20261209/raw.jsonl`, [summary](../training_history/m52_c002_downgrade_veto_gap_20261209/summary.json), and [sampling manifest](../training_history/m52_c002_downgrade_veto_gap_20261209/sampling_manifest.json). Run log: `training_history/runs/20261209_103116_m52_c002_downgrade_veto_gap_20261209/`.
