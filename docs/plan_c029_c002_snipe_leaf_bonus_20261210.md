# C029: C002 same-state SNIPER leaf bonus diagnostic

## Question

After the existing C028 BASIC→QUICK→SNIPER route intervention, does a large positive terminal-leaf evaluation bonus for an owned SNIPER make C002 preserve the investment and change its subsequent choices? This is an intentionally exaggerated, diagnostic bonus, not a proposed deployment value.

## Design

- Reuse the 15 C028 route roots, source seeds/seats, branch fingerprints, and the exact same forced BASIC→QUICK then next-own-turn QUICK→SNIPER sequence. Run only 15 new complete games; compare C029 terminals primarily against the C028 route arm and secondarily against C028 QUICK-only and stock controls.
- Change one value: after the forced SNIPER operation is accepted, set an opt-in leaf bonus of +100 HP. On each later C002 flat-critic evaluation, add +100 to a leaf only if it is nonterminal and contains at least one SNIPER owned by the root player. Never add the bonus to a terminal leaf. The gate begins after the route intervention and is default-off in all other processes.
- Preserve the current PPO class menu and legal masking. An independent replay found 2 legal candidates at the immediate post-upgrade decisions for all 15 roots (top-1 class position plus HOLD). Stock replay selected DOWNGRADE at 14/15; with the leaf bonus, 2/15 still selected DOWNGRADE. Those two decisions had no nonterminal HOLD leaves retaining an owned SNIPER, so no bonus can accrue there. No HOLD or class candidate will be injected or hard-banned.
- Smoke a full C002/RU branch through at least one post-upgrade C002 decision. Confirm exact historical prefix through the root, the SNIPER operation in the next own turn, activation only after it, the +100 score on eligible nonterminal leaves, no bonus on terminal leaves, and preserved 2-choice candidate opportunity. If the value bonus is not reached or candidate menu differs, stop and report before any menu change.
- For each terminal result, replay logged engine operations after the verified SNIPER operation to report active SNIPER rounds, confirmed attack cooldown resets (a lower-bound shot proxy), possible attacks unobservable in a fatal resolution, and whether the same tower was downgraded, destroyed, or remained a SNIPER at terminal. Validate C029's operation trace against C028 through and including the forced SNIPER action.
- Run the 15 formal terminal branches through `code/run_logged.sh` with 8 jobs, unique stderr suffixes, and explicit G99 critic settings. Report terminal wins/HP against C028 route, QUICK-only, and stock; seed-clustered intervals; frequency of decisions/leaves where bonus applied; downgrade/HOLD choices; and whether the selected SNIPER survived to terminal. This is a diagnostic branch study, not a formal battle result.

## Provenance

- Root inventory, branch actions, and prior full-game control outputs: `training_history/c002_quick_sniper_branches_20261209/`.
- Prior route intervention code and result: `code/test_match/c002_quick_sniper_branches.py`, `docs/c028_c002_quick_sniper_branches_results_20261209.md`, commit `335250c`.
- Independent pre-run menu/leaf replay: same 15 C028 route roots, canonical C002 G99 H16/N64 scorer. The ordinary menu was preserved and HOLD was present on all roots.

## Smoke result

Seed 7, root `s7_p1_165_quick_sniper`, shortened at round 173: the full pre-root action prefix matched (331 actions), QUICK was applied at round 165, and the forced SNIPER was verified at round 166. A comparison against C028's route trace found zero action mismatches through the forced SNIPER. At the next C002 own decision the unchanged menu still had 2 candidates; C028 chose DOWNGRADE `[13,23,-1]`, while C029 chose HOLD `[]`. The bonus was armed at startup but activated only after the round-166 operation; the first active search recorded 64 eligible nonterminal leaf-state bonuses across 2 scorer calls, with scores `[20.699,117.097]`. A direct gate check confirmed the +100 applies to a nonterminal leaf with an owned SNIPER and adds zero to terminal, enemy-only, or no-SNIPER leaves. The smoke returned with zero illegal actions. Its shortened result is not counted among terminal outcomes.

Independent root replay found that for 13/15 immediate post-SNIPER choices the +100 bonus changes the selected operation from DOWNGRADE to HOLD; the other two have no nonterminal HOLD leaves containing an owned SNIPER, so neither candidate receives a bonus. These are leaf-survival effects under the unchanged random rollout schedule, not a guarantee that the tower survives the live game.

For the terminal report, SNIPER lifetime counts each resolution entered while the target tower is still a SNIPER, including a round in which it is destroyed during resolution. A confirmed-shot lower bound is counted only when its cooldown was below 2 before resolution and becomes 2 afterward while the SNIPER remains present. If the tower disappears during that resolution with cooldown below 2, the possible shot is listed separately as unobservable; cooldown cannot confirm it.
