# C033: learned BUILD extra versus next S1HP position (2026-12-10)

## Purpose and evidence

The 140-row locked-state menu audit found the model added 8 teacher BUILD labels beyond the original menu and next S1HP position (13 states passed the exact M52 BUILD-class gate). DOWNGRADE gained 11 labels from an exact-legal extension of the simple ActionCatalog score, matched by the CNN; this experiment therefore changes BUILD only. This is a fixed-budget **action search strength** test, not a test of expert-action imitation. Do not retrain or tune on these labels.

## Stable configuration IDs and A/B meaning

- **C033-A — M52-BuildLearned+1**: exact C002/M52 top-1 PPO menu, KPOS=8 BUILD S1HP/H32, same HOLD, plus at most one learned BUILD position outside the eight existing BUILD positions, selected by the frozen provisional proposal CNN.
- **C033-B — M52-BuildS1HPNext+1**: exact same C002/M52 configuration and HOLD, plus at most one next legal BUILD position after the eight existing cells in deterministic S1HP/H32 order.

Both use the same frozen C002/M52 E3 class policy, PpoMenu class-selection path, S1HP tie-break `x`, legal operation validation, stage-2 rollout policy and candidate order. Existing eight positions and HOLD keep their exact order and indices; the additional BUILD action is appended after HOLD as the final menu candidate. No candidate is added unless the exact native C++ BUILD mask confirms legality and the position is outside the existing eight. When the top-1 class is not BUILD, or there is no legal outside position, both arms add nothing. DOWNGRADE, all other action families, class selection, HOLD behavior, and default/off M52 behavior remain unchanged.

The learned proposal uses [the provisional checkpoint](../training_history/expert_proposal_training_fix_20261210/best_validation_provisional.pt), pinned to SHA256 `aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e`. It ranks exact-legal player-relative positions with the frozen training feature transformation (stats[36:40] canonicalized to relative self); no model update or training occurs. Proposal inference runs once while constructing the root candidate menu, outside the N64 rollouts, and is cached with that menu.

The paired evaluator uses the unchanged C002/M52 search parameters: `AZAI_FLAT_ROLLOUTS=64`, `AZAI_FLAT_HORIZON=16`, `AZAI_LEAF_CRITIC_GAMMA=0.99`, same critic/checkpoint, rollouts and seed streams. In BUILD-gated decisions each arm receives the same extra slot and therefore the same per-candidate rollout budget; no other rollout or evaluator settings change.

## Cheap verification before matches

Add a focused C033 smoke script using one fixed locked BUILD row (`runnerup` seed 8, round 404, player 0) from the audited source. With extra mode off, verify the exact original C002 family-menu contents/order and HOLD/menu size. With A and B enabled, assert the first eight positions and HOLD are identical to baseline, each arm appends exactly one distinct mask-legal outside position, A matches the frozen model's top-ranked outside point, B matches S1HP rank 9, and repeated uncached menus produce the same extra coordinate. Record model checkpoint SHA, candidate coordinate, base rank, legal mask, menu/candidate counts, and the M52 N64/H16/G99 config. Verify `PpoMenu` reports one model inference per root menu build and there is no model call in `FlatRolloutGreedy` rollout loops. Run a separate `off` parity check showing no C033 model import/call and byte-for-byte candidate bundles matching the fixed C002 reference.

## Paired mirror protocol (prepared, not launched)

Use `code/test_match/ab_search_modes.py --paired-sides` with 16 fixed seeds `7..22` to produce 32 seat-swapped games. A is C033-A (the `flat`/challenge side of the harness); B is C033-B (the `mcts`/control side). Pre-register the result direction: A wins if its paired win rate exceeds 50% or mean `ΔHP(A−B)` is positive; do not reverse this convention. Use up to 8 game workers only after the parent confirms C032 is no longer using the match slots; do not overlap the lanes. Run via `code/run_logged.sh`, with retries only for invalid logs, and keep separate per-seed P0/P1 traces.

Primary readout: valid A win rate and mean paired terminal HP difference, with seed-cluster interval and per-seat split. Also report valid/invalid counts, model proposal calls/appends/no-legal skips, next-S1HP appends, menu-size parity by gated class, class-gate frequency, and C002 M52 invariants (HOLD, N64/H16/G99, candidate count/order). Require all 32 valid games for the scheduled comparison; if any are invalid after one retry, disclose the shortfall and do not substitute new seeds after viewing outcomes. This 32-game mirror is an inexpensive direction check; it cannot certify the user's >60% per-opponent target.

## Deliverables and constraints

Code stays in `code/`; this plan and report stay in `docs/`. Register C033-A/B in `docs/battle_config_registry.md` before the paired match, and update the registry with the outcome afterward. Keep model/checkpoint provisional; do not copy it to important checkpoints. No external-opponent match or deployment default change is included. Do not launch the paired mirror in this implementation step.
