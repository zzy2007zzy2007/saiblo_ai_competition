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

## Interpretation boundary

This is an initial actionability test, not a tuning sweep. It checks whether S1HP-ranked BUILD options add useful alternatives in a narrow HOLD slice; it does not alter the PPO class probabilities or claim a general HOLD policy change.
