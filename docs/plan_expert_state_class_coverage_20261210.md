# Plan: M52 macro-class coverage on archived expert states (2026-12-10)

## Question and scope

Measure whether the current C002/M52 masked macro-class policy ranks the
action-family set used by the external expert when evaluated from that expert's
pre-action C++ state and player POV. This is an offline behavior-coverage
diagnostic; it is not action value, policy quality, or strength evidence.

Use the 64 already verified full C002-vs-expert logs from the fixed
expert-single-action cohort: RU seeds 7–22 and champion seeds 15–30, both seats.
Reuse the frozen `expert-single-action-seed-split-v1` seed mapping from the
catalog manifest. Keep RU and champion separate. Do not retrain, score rollouts,
run matches, inspect locked-test labels for tuning, or alter official code.

## Mapping actual operations to M52 semantic classes

Use the action block before application and translate each operation explicitly:
empty block -> HOLD; BUILD -> class 0; tower upgrade -> class for the requested
target type using the existing tower-type mapping; DOWNGRADE -> class 16;
Lightning/EMP/Deflector/Evasion -> classes 17–20; base generation/ant upgrades
-> classes 21/22. A nonempty block is never treated as HOLD. Preserve the actual
family set for multi-operation blocks, count full and partial translation
failures, and report whether translated families are present in the M52 legal
class mask. Primary metrics use single-operation actions with exactly one
translated and M52-legal family. Separately report HOLD, multi-op any/all-set
coverage, and failed/unavailable translations.

## Comparisons

At each external expert decision state, compute the frozen C002 PPO masked
class probabilities using `PpoMenu.class_probs(state, expert_player)` and the
production legal mask. Record top-1/top-2 class, class probabilities and margin,
teacher family-set probability/rank, top-1 exact match, top-2 hit, and legal-mask
translation coverage. Report single-op accuracy by family/opponent, including
results with HOLD and after excluding teacher HOLD.

Build a train-only frequency ranker independently for RU and champion from the
training split's observed action-family sets (HOLD counted for empty blocks,
each distinct family counted once for multi-op blocks). Rank only classes in
that same row's exact M52 legal class mask; ties break by numeric class ID.
Evaluate the baseline on validation/locked-test only. Do not use validation or
locked-test labels in its counts. As a diagnostic ablation, also zero the
training count for HOLD while retaining the same exact legal mask. Use
per-base-seed bootstrap intervals for locked-test proportions; list the exact
seed clusters.

Separately census C002's own decision states against its own logged action
family set: top-1-class agreement, HOLD after non-HOLD top-1 (rollout/menu veto),
and actual non-HOLD family outside top-1. This is a mechanism census, not a
behavioral performance target. Keep C002 self-veto figures separate from
external expert coverage.

## Execution and deliverables

Implement a small read-only replay script under `code/test_match/`. Use native
C++ facade replay and the production C002 policy wrapper, set PyTorch and
OMP/MKL to one thread, and use no more than two workers. Validate source-game
and split inventory, legal masks, operation translation, and final terminal
records against the existing archive metadata. Save row-level raw metrics and
an aggregate summary under ignored `training_history/` paths. Document the
locked-test primary result, per-opponent counts, failure modes, C002-veto
census, exact command, and limitations in a result Markdown file; commit only
the scoped script and docs using the repository identity.
