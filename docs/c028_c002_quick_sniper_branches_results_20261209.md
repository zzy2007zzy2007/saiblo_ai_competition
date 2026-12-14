# C028: C002 BASIC→QUICK→SNIPER same-state branches

## Run and fidelity

The formal run used 8 workers and completed in 7,434 seconds. All 45 assigned branches (15 source roots × stock, QUICK-only, and QUICK→SNIPER) returned valid terminal engine results. There were no invalid jobs. Each of the 15 live stock controls exactly reproduced its historical source action trace; each route branch exactly matched its QUICK-only counterpart through the later intervention. Every route applied the same tower's QUICK→SNIPER upgrade on the first subsequent C002 own turn, one round after the QUICK root action. The stock action at that later turn was different in every case. Stock and QUICK-only never naturally upgraded the selected tower to SNIPER.

The source roots span 12 seeds, seats P0/P1=4/11, and stages early/mid/late=0/13/2. These roots were chosen outcome-blind as the first eligible point in each eligible source game. The source C002 agent won 13/15 games, so this sample has a strong win ceiling and primarily measures HP preservation among mostly winning trajectories. It is an exploratory, selected opportunity sample, not an estimate of upgrade frequency or a formal model comparison.

## Terminal outcomes

| Arm | C002 wins | Mean C002 HP difference | Paired change |
| --- | ---: | ---: | ---: |
| Stock control | 13/15 | 10.87 | reference |
| QUICK-only | 13/15 | 11.67 | vs stock: +0.80 HP (7 positive, 1 tied, 7 negative) |
| QUICK→SNIPER route | 12/15 | 12.00 | vs QUICK: +0.33 HP (8 positive, 0 tied, 7 negative) |

Across the 15 roots, the route arm's terminal HP difference averaged +1.13 versus stock. Seed-clustered bootstrap 95% intervals were [−4.13, +3.71] HP for QUICK−stock, [−3.42, +4.88] for route−QUICK, and [−4.79, +6.04] for route−stock. These wide intervals include effects in either direction; this sample does not establish a benefit from either intervention.

Selected per-root differences (C002 HP difference, route−QUICK) varied substantially: seed 9, −10; seed 12 P0, −4; seed 14 P0, +13; seed 18, −13; seed 19, +17. The complete per-root table and terminal HPs are in [`comparison_summary.json`](../training_history/c002_quick_sniper_branches_20261209/comparison_summary.json); raw branch rows and game logs are in [`training_history/c002_quick_sniper_branches_20261209`](../training_history/c002_quick_sniper_branches_20261209/).

## SNIPER lifetime on the board

Replaying all 15 route logs with the C++ engine reproduced the recorded terminal base HP and winner. Tracking each upgraded tower ID before each player's action and before and after round resolution showed that C002 downgraded all 15 SNIPERs back to QUICK at 15/15 HP. Fourteen reached exactly one round resolution as SNIPER, including the upgrade round. The exception was seed 13 P1, upgraded at round 217 and downgraded at round 225 after eight resolutions. Across all 15 roots, the median lifetime was one round and the mean was 1.47 rounds. No tower was destroyed while it was a SNIPER, and none stayed a SNIPER through the end of the game.

After the downgrade, 13 of those same tower IDs were eventually dismantled by C002. The remaining two disappeared during round resolution after returning to QUICK (seed 11 P1, round 342) or BASIC (seed 13 P1, round 260). The terminal results therefore measure a forced upgrade followed by C002's normal continuation, which almost always kept the upgraded tower for only the upgrade round.

The engine resets the attack timer on upgrade, and SNIPER requires two rounds before it can fire. Comparing each turret's cooldown before and after round resolution showed zero shots from all 14 one-round SNIPERs. The eight-round SNIPER fired four times (rounds 218, 220, 222, and 224). Two towers gained HP from the upgrade, one by 10 HP and one by 1 HP. Each upgrade cost 200 coins and each full-health downgrade refunded 180. The upgrade could also affect nearby ants' movement through the tower risk field before it fired.

## Interpretation

The smoke and formal trace checks show the branch hooks preserved the actual C002/RU prefix and made the requested later operation on the selected tower. This answers the mechanics question for these roots: QUICK followed by SNIPER was executable on separate own turns without reserving coins, and the route was applied at the first eligible subsequent turn. It does not imply the sequence is generally affordable or beneficial; roots were preselected for a BASIC→QUICK opportunity with at least 260 coins, and only 15 games were available. The no-intervention counterfactual after QUICK was continued under normal C002, as was the stock arm, so later game trajectories were allowed to diverge naturally.
