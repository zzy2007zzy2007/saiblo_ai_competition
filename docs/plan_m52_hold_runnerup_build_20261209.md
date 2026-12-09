# M52 C022: test runner-up BUILD when PPO top-1 is HOLD (2026-12-09)

## Candidate and question

C022 changes only the M52 stage-1 candidate menu on a narrow decision subset: when the legal masked PPO argmax is HOLD and its exact masked runner-up is BUILD_BASIC, evaluate the usual HOLD plus up to KPOS=8 legal BUILD positions from the existing S1HP/H32 ranker. The flat-search score alone selects among them. Does exposing these positions improve paired results against unchanged canonical C002?

No class-logit blending or other score changes are included in this candidate.

## Implementation rules

- Add an opt-in `AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD=1`, default off. It applies only when `topk_cls=1`, masked top-1 is HOLD, and the exact second class under the same stable probability sort is BUILD_BASIC (class 0).
- Generate positions through existing `PpoMenu.positions(state, player, BUILD_BASIC)`, preserving the M52 S1HP/H32 scoring, `AZAI_S1HP_TIEBREAK=x`, and KPOS cap; verify every added op with `can_apply_operation`. If no legal positions remain, keep the original HOLD-only menu.
- On affected states, order HOLD first (candidate index 0), followed by the S1HP-ranked BUILD positions. This preserves HOLD's C002 rollout RNG stream. Unaffected states, default-off behavior, and all rollout/critic parameters remain unchanged.
- Emit opt-in coverage counters for eligible top1-HOLD/runner-up-BUILD states and states where positions were added. In the battle, A enables the feature and B uses default-off C002.

## Paired evaluation

- Register C022 before the battle. Run 16 seeds (8100000–8100015), both seats, 8 jobs, using `ab_search_modes.py --paired-sides`; A is the challenger.
- Both arms use canonical C002: E3 iter0050 G99 critic, HP scale 1.0, KPOS=8, HOLD enabled, flat N64/H16/seed53, same stage-1 positions, and all other defaults. The only arm difference is A's opt-in menu flag.
- Use a unique suffix, `MVS_DEC_LAT=1`, `bash code/run_logged.sh` through Git for Windows bash, two invalid retries, and a 5400-second game watchdog. Verify arm environment, per-arm hit counters, legality, terminal verdicts, official W/L/ΔHP, seat split, and per-game latency.
- Before formal launch, compare default-off candidate generation with historical C002 and smoke one targeted top1-HOLD/runner-up-BUILD state. Check exact runner-up identity, S1HP position order, op legality, HOLD index 0, and unchanged HOLD rollout score.

## Results

- Formal paired C022 vs C002 completed all 32 games as valid engine terminals, with no retries or illegal actions. Both arms used flat N64/H16, KPOS=8, E3 iter0050 critic with γ=.99 and HP scale 1.0; only A enabled `AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD=1`. Results are in `training_history/m52_c022_hold_runnerup_build_vs_c002_32g_20261209/` and the `run_logged` output.
- A finished **18W–14L–0D** (56.2%); seat split was **6/16 in P0** and **12/16 in P1**. Mean ΔHP(A−B) was **−0.3125**; seed-paired bootstrap 95% interval **[−7.6875,+6.50] HP**. The interval is broad and includes both meaningful losses and gains, so this run does not establish a strength improvement.
- Per-decision action counts (15,700 decisions per arm): LIGHTNING **380/15,700 (2.420%)** for A vs **419/15,700 (2.669%)** for B (−0.248 percentage points; paired seed bootstrap 95% [−0.493,−0.037] pp); BUILD **1,593 vs 1,139**; HOLD **12,527 vs 13,168**. These are full-run frequencies and do not isolate the gated HOLD→BUILD decisions.
- Median across games of per-game decision-latency percentiles: A p50/p95/p99 **438/2,437.5/3,024 ms**, B **367/2,226.5/2,836 ms**. These reflect the 8-worker match run, not standalone single-process timing.
- The formal logs verified the opt-in arm environment, but did not include the `PpoMenu` teardown coverage counters. Therefore the number of eligible top-1-HOLD / runner-up-BUILD decisions and the number of actual switches cannot be recovered from the summary; do not interpret the missing counter as zero. The targeted smoke before the match verified the exact runner-up gate, eight legal S1HP positions, HOLD at index 0, and identical HOLD rollout score.

## Interpretation boundary

This was an initial actionability test, not a tuning sweep. It tested a narrow HOLD slice and did not alter PPO class probabilities. The result is inconclusive on strength and does not support a general HOLD policy claim.
