# M52 C023: PPO class log-probability bonus in flat HP scores (2026-12-09)

## Question and pre-run evidence

C023 tests one fixed, exploratory coefficient on the existing C022 M52 menu. For each supported candidate bundle of class `c`, select with

`Q_mix(bundle) = Q_flat(bundle) + λ × (log π_masked(c | s) − log π_masked(HOLD | s))`,

where `λ = 0.25 HP/nat`. The empty bundle is HOLD and receives a zero bonus. Every position candidate of the same class receives the same bonus. This is a first directional match, not a coefficient sweep.

Parent’s prior two-fold offline check on 30 top-1-HOLD / runner-up-BUILD states found held-out mean gains of +0.808, +0.757, +0.751, +0.577, and +0.264 HP for λ=0, .125, .25, .5, and 1.0. First-fold switch counts were 28/30, 19/30, 18/30, 12/30, and 5/30; swapped-fold counts were 28/30, 21/30, 19/30, 13/30, and 6/30. The .25 vs 0 held-out mean difference was −.057 HP (15-seed bootstrap 95% [−.100,−.017]). This motivates checking .25 but does not tune or validate match strength.

## Implementation contract

- Add opt-in `AZAI_FLAT_CLASS_LOGP_BONUS_HP`, default `0`; A sets `0.25`, B sets `0`. Both arms enable the same existing C022 HOLD / exact runner-up BUILD menu. All C002 settings remain shared.
- Use the masked policy `log_softmax` already computed when `PpoMenu` constructs that decision’s menu. Retain those stable log probabilities by root state fingerprint; do not run another policy forward or exponentiate then take logs.
- Apply the class offset only after the raw flat rollout means are available. Keep `last_scores` as raw `Q_flat` and leave the existing candidate order and first-index tie rule unchanged. Reject nonzero mode if the menu does not provide aligned class metadata, if a bundle is not a supported single operation or HOLD, or if another score-mixing mode makes the formula ambiguous.
- Default zero mode adds no scoring call or score adjustment. Provide an enabled-path marker and decision/candidate counters so logs can demonstrate that the metadata reached flat selection. Scope is current C022 single-action bundles plus HOLD in `FlatRolloutGreedy`; no multi-operation bundles.

## Validation and paired evaluation

- Smoke stable masked log-probabilities, exact formula in HP units, zero HOLD offset, identical bonus across positions of one class, no additional class-policy forward, raw `last_scores` unchanged, selection-chosen index from adjusted scores, and default-zero equivalence.
- Register C023 before battle. Compare A=λ .25 against B=λ 0 on seeds 8100000–8100015, both seats, 8 jobs, `ab_search_modes.py --paired-sides`. Both sides set `AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD=1`; both use M52 C002 N64/H16, G99 iter0050 critic, HP scale 1, KPOS=8 and all other settings equal. λ is the only arm difference.
- Use Git for Windows Bash and `bash code/run_logged.sh`, a unique suffix, `MVS_DEC_LAT=1`, two invalid retries, and 5400-second watchdog. Verify actual runtime settings and bonus activation, valid terminals, illegal count, W/L/ΔHP and seat split, action rates, and per-game latency percentiles.

## Interpretation boundary

The offline result is a directional interpretation only. The match has 16 paired seeds and one exploratory coefficient; it cannot establish a general class-prior policy or an optimum λ.
