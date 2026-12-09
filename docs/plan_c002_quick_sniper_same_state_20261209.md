# C002 BASIC→QUICK→SNIPER same-state branch experiment (2026-12-09)

## Question

On real C002-vs-runner-up states where the player has at least 260 coins and a BASIC tower can legally become QUICK, does forcing that first BASIC→QUICK investment help? If the same tower can later become SNIPER without reserving coins or suppressing normal choices, does the second intervention add value beyond QUICK alone?

This is a local action-sequence diagnostic. It does not change the deployed policy or the official engine.

## Source roots and selection

- Use completed C002-vs-runner-up `--trace-ops` games for seeds 7–22 from `match_results/ladder_logs/E3_G99_CRITICLEAF_VS_RUNNERUP_16` and `match_results/ladder_logs/C002_M52_RU_15_22_J8_20261203`.
- Use every source game with an eligible root (15 found in the initial inventory), at most one root per game. Eligibility requires an exact replay of the historical pre-root action prefix, a nonterminal C002 decision, at least 260 coins, and a legal BASIC→QUICK upgrade. Selection is outcome-blind and deterministic: scan each game's own C002 decisions in increasing round order and select its first eligible root, with exact C002 stock-action parity required. Do not drop eligible games to balance seeds or seats; report realized source-game/seed clustering, seat, and stage. The 15 roots currently span 12 seeds, seats P0/P1=4/11, and stages early/mid/late=0/13/2.
- Query the normal C002 PPO position pipeline for legal class-5 (BASIC→QUICK) positions at that root. Select its highest-ranked legal BASIC tower, with the pipeline's catalog fallback and stable position tie order. Use the same tower ID for the QUICK and QUICK→SNIPER variants.
- For each accepted root, the branch specification records seed, player, round, stock action, root state/RNG fingerprint, selected tower ID, and legal BASIC→QUICK operation.

## Three live variants

1. **Stock control:** identity intervention at the root (replace the stock action with the identical stock action). Continue C002 and runner-up normally.
2. **QUICK-only:** replace C002's root action with the selected BASIC→QUICK operation once, then continue both agents under their unchanged stock policies. If C002 later chooses SNIPER on that tower naturally, allow it and record it.
3. **QUICK→SNIPER route:** use the same QUICK root action. At each later C002 own decision, do not reserve coins and do not alter stock choices while waiting. On the first decision where the same tower ID is still QUICK, coins are at least 200, and QUICK→SNIPER is legal, replace that decision with the SNIPER upgrade once, then continue both agents normally. Stop looking if the tower is destroyed, is changed to another type, or the game ends. Record each own-turn check, realized delay, and whether the second intervention was used, naturally superseded, unaffordable through terminal, or ended before eligibility. All assigned roots remain in the intent-to-treat denominator.

The opponent is never overridden. No historical action after the root is injected. Each of the three variants starts from the original seed with persistent C002 and runner-up processes and the same G99 critic settings.

## Fidelity, execution, and analysis

- Reuse the C027 default-off branch hook and C++ referee. Extend the hook only as needed for the delayed second event; validate the tower identity/type, available coins, and `can_apply_operation` on the unchanged live facade before applying it. Log every successful intervention and a final follow-up status. A failed root fingerprint, unexpected stock action, invalid replacement, missing event status, or illegal move invalidates that branch.
- The root QUICK and follow-up SNIPER interventions occur on distinct C002 own turns. The official engine's grouped-operation path rejects reusing one tower within one action list (`Ant-Game/game/src/game.cpp:2039`). A smoke-level native API check also showed that two direct apply calls can bypass that per-list guard without advancing the round; the live experiment does not use that bypass and waits for the next C002 turn.
- Before formal games, smoke one root for all three variants. Confirm stock identity behavior, QUICK application exactly once, and delayed SNIPER application/status handling. Verify the original pre-root action prefix and ensure the control produces a full-game result.
- Run all assigned branches to terminal in parallel batches of at most eight games. Use `code/run_logged.sh`, unique stderr suffixes/tags, and preserve each game log and per-root result JSON. Do not modify `Ant-Game`.
- Report terminal winner and final HP by root for stock, QUICK-only, and QUICK→SNIPER; paired HP and winner changes for QUICK−stock, route−QUICK, and route−stock; seed-clustered summaries; frequency and delay of natural/successful SNIPER upgrades on the selected tower; and every unavailable reason. Keep the sample limits explicit. This is not a formal battle and needs no battle-config registry entry.

## Run status

Plan written before code changes. Add the collector implementation, smoke, source root inventory, formal run ID, and results after execution.

## Formal result

The 45-branch run completed with all 45 valid and terminal. All 15 live stock-control branches exactly matched their historical source action traces, and all 15 route branches matched QUICK-only action history up to the later SNIPER intervention. Each route intervention applied to the same tower on the first subsequent own turn; no stock action at that turn was already the same SNIPER operation. No stock or QUICK-only branch naturally upgraded the selected tower to SNIPER. See [C028 results](c028_c002_quick_sniper_branches_results_20261209.md) for outcomes, clustered intervals, and limitations.
