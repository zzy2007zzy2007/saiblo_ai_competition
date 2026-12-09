# C027 C002 same-state action branches: results (2026-12-09)

## Result summary

The collection completed with 72/72 valid branches from 36 roots: 12 executed BUILD, 12 executed LIGHTNING, and 12 PPO-top-DOWNGRADE→C002-HOLD veto decisions. All 72 matched the historical action prefix through the intervention, applied the one-shot branch action, and had zero illegal actions. Roots came from the eight seed pairs (15–22) in the historical C002-vs-runner-up set. The preselected terminal subset was 12 roots, four per family; each had both alternatives run through terminal (24 planned terminal jobs).

The H48 metric is the change in C002-minus-runner-up HP difference against the historical game at the same absolute round. Positive favors the branch; negative favors the source. For truncated games this is a cutoff comparison, not a win/loss. The terminal metric below is the change in final C002-minus-runner-up HP on the preselected 12 roots only.

| Root family | H48 ordinary-menu alternative: mean ΔHP; +/=/- | H48 outside-menu alternative: mean ΔHP; +/=/- | Terminal mean ΔHP: ordinary / outside | Terminal C002 wins: source → ordinary / outside |
|---|---:|---:|---:|---:|
| BUILD (n=12 H48; n=4 terminal) | −0.17; 4/4/4 | +0.58; 6/3/3 | 0.00 / −5.00 | 2/4 → 2/4 / 1/4 |
| LIGHTNING (n=12; n=4) | +0.42; 6/3/3 | −0.08; 5/1/6 | −5.00 / −5.75 | 1/4 → 1/4 / 1/4 |
| DOWNGRADE veto (n=12; n=4) | +0.25; 2/7/3 | −0.75; 2/6/4 | −5.25 / −2.00 | 3/4 → 4/4 / 3/4 |
| All roots (n=36; n=12) | +0.17; 12/14/10 | −0.08; 13/10/13 | −3.42 / −4.25 | 6/12 → 7/12 / 5/12 |

Across the preselected terminal roots, ordinary-menu branches changed the source C002 result from loss to win twice and win to loss once. Outside-menu branches changed it from loss to win once and win to loss twice. These 12 roots are too few to estimate general win-rate effects.

H48 and terminal comparisons can disagree: among the 24 terminal-subset branch rows, 17 had nonzero deltas at both endpoints and 7 of those 17 had opposite signs. For example, root `s18_p1_48_build` changed from +6 / +5 HP at H48 (ordinary / outside) to −18 / −24 HP at terminal. This is why H48 is only a short-horizon diagnostic.

There were 28 terminal-result branch rows in total: 24 from the predeclared terminal subset and four additional branches that ended before their H48 cutoff. Those four early endings are not added to the terminal subset summaries. The run summary's `terminal_valid=28` counts observed terminal rows, whereas `terminal_jobs=24` counts the planned full-game jobs.

## Interpretation and limits

- The outside-menu alternative is a legal action outside the normal C002 menu, chosen using the preregistered candidate rule. The menu alternative is the highest-scoring different legal action in C002's ordinary menu. Each branch replaces one action only; both persistent AIs then continue using their normal policies. Later historical actions are never replayed.
- Root coverage is stratified, not random: each family has 12 roots selected across source games, seats, stages, and source outcomes when the eligible inventory allowed. Seeds are the clustering unit because both seat-swapped source logs share a seed. The table gives descriptive counts and means; it does not treat the 72 branch rows as independent evidence.
- The downgrade cohort is specifically PPO-top-DOWNGRADE proposals that C002 vetoed to HOLD. It is not a sample of executed downgrade actions.
- The H48 endpoint uses the match RESULT's HP at the exact requested cutoff for truncated games, and trace-replayed HP for full games. The source HP is measured at the same absolute round. A branch ending before the cutoff uses its terminal HP and is flagged by its terminal result.
- Runner-up wall-time telemetry from the completed set included 29,948 decisions: maximum 4,521 ms, one decision at or above the 4.5 s soft fence, and none at or above the 6 s hard fence. This does not establish absence of wall-time effects.

## Reproduction

The plan, opt-in branch hook, shared state/RNG fingerprint helper, collector, inventory, roots, and full raw logs are preserved in the repository. The formal run used eight game workers and explicit G99 critic settings. `run_logged` reports 10,498 seconds (2 h 54 m 58 s).

```powershell
& 'D:\Program Files\Git\bin\bash.exe' code/run_logged.sh c027_c002_same_state_branch_20261209 D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/branch_c002_vs_runnerup.py --phase run --workers 8
```

The canonical log and data are [run output](../training_history/runs/20261209_180719_c027_c002_same_state_branch_20261209/output.log), [branch results](../training_history/c002_runnerup_same_state_branch_20261209/raw/branch_results.jsonl), [selected roots](../training_history/c002_runnerup_same_state_branch_20261209/roots.json), and [run summary](../training_history/c002_runnerup_same_state_branch_20261209/run_summary.json). The plan is [here](plan_c002_runnerup_same_state_branch_20261209.md).
