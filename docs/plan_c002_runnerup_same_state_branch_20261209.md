# C002 versus runner-up: same-state action branches (2026-12-09)

## Question

At real C002 roots, how do local alternative actions change the full game when both agents continue normally after a single intervention? Focus on BUILD chosen, LIGHTNING chosen, and the distinct downgrade-veto case where PPO's top legal class is DOWNGRADE but C002's ordinary search chooses HOLD. This is a diagnostic of local game-level consequences, not a new deployment policy.

## Source decisions and selection

- Source: the 16 official, `--trace-ops` C002 versus runner-up games in `match_results/ladder_logs/C002_M52_RU_15_22_J8_20261203` (seeds 15–22 with seats swapped). Require `verdict=engine`, a nonterminal decision, and a logged C002 action in BUILD, LIGHTNING, or DOWNGRADE.
- Select about 36 distinct roots, targeting 12 each: executed BUILD, executed LIGHTNING, and top-proposed-DOWNGRADE→actual-HOLD vetoes. Spread them across source games, C002 seats, early/middle/late rounds, and historical winners when the eligible inventory permits. If exact veto roots are insufficient, add a separately labeled secondary stratum of executed DOWNGRADE roots. Record realized counts and exclusions.
- Replay each candidate root from the original seed with `replay_adaptive_decisions.py`; reconstruct PPO's masked class probabilities, C002's ordinary search menu, and rerun its stock decision. Keep a root only when the stock action exactly matches the historical C002 action and the replayed state fingerprint matches the live branch state.
- For each accepted root, preserve the historical C002 action as baseline, select the nearest different legal action in the ordinary C002 menu by saved root score, and add one credible contrast. For executed BUILD/LIGHTNING roots, the contrast is HOLD if absent from the ordinary menu; for downgrade-veto roots, use the top-proposed legal DOWNGRADE if absent from the ordinary menu. If that action is already in the menu, use the next same-class S1HP position, then the highest-ranked legal PPO class whose operation is truly outside the menu, recording its class rank and source. Save concrete operation triples and menu membership per root before collection. Use the source game HP at the same absolute cutoff for H48 comparisons and the source full-game result for terminal comparisons; branches sharing a source game are clustered.

## Branch execution and fidelity

- Add a default-off `AZAI_BRANCH_SPEC` hook inside the C002 bridge's decision path, after its ordinary search returns but before the chosen operation is sent or applied to its shadow state. This keeps the judge, C002 shadow, and runner-up process synchronized after the intervention.
- Start each branch from the original seed using the normal C002 and runner-up processes. The branch spec is one-shot and pins seed/player/round, expected stock action, expected state hash, and legal replacement action. Abort the run if the expected stock action or live root hash differs, or if the replacement is illegal. No later action is copied from the historical log.
- Compare both players' logged actions at every pre-root round with the source trace; a state-text hash alone does not prove hidden process/RNG history. Require exact prefix agreement and report any drift as an excluded branch. Include engine RNG state in the root fingerprint if the facade exposes it.
- Run both alternatives once per root. Nonterminal-subset roots stop at absolute round `min(512, root_round+48)`; an outcome-blind subset (target four roots per family) runs to terminal. Terminal-subset traces also provide the H48 state, avoiding duplicate continuations. Compare branch HP with the source game at the same absolute endpoint; report terminal winner/HP only for full games. Never call a truncated horizon an official win/loss.
- Preserve full stdout/stderr, branch markers, engine verdict, illegal count, final HP, rounds, seat, and parent source game. Use the C++ `GameStateFacade` referee and existing `match_via_sdk.py` protocol; do not edit `Ant-Game`.

## Validation and reporting

- Smoke one source root: replay exact state, verify stock C002 output against its historical operation, verify the candidate menu and legal replacements, then run no-override and one replacement games through the same hook. The no-override run must reproduce the root action and proceed normally; the replacement must be applied once and appear in both judge and C002 shadow state.
- Report roots by family, seat, stage, source-game result, and excluded fidelity failures. For each branch type, report paired ΔHP against that root's historical result, engine terminal win/loss changes, and counts where the alternative helped/hurt/tied. Bootstrap by source game, not by treating multiple roots from one game as independent.
- This is a diagnostic collection, not a formal configuration battle; no configuration registry entry is needed. Record the significant run with `code/run_logged.sh`, then commit the plan, opt-in code, collector, and results under the configured Git identity.

## Run status

Plan written before implementation. The collector uses up to eight concurrent game jobs; each match keeps the C002 and runner-up processes alive from the original seed through the intervention. Run inventory, smoke, accepted roots, exclusions, endpoint comparisons, and outcomes below after execution.
