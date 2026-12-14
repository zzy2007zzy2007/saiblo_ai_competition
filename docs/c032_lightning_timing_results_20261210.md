# C032 — M52 Lightning timing same-state continuations

## Result

The preregistered 12 roots completed: four RU Lightning roots and eight champion roots (four HOLD, four Lightning). All 24 new treatment/control branches reached an engine terminal result with zero illegal operations. Each branch matched its archived C002 action prefix through the intervention root, and every intervention matched the recorded operation trace. The champion arms used archived Magica action recovery through the root and fresh identity-stock controls; archived champion outcomes are descriptive only.

| Source root | Root | Archived C002 HP diff | Fresh stock HP diff | Now HP diff | Defer HP diff |
|---|---|---:|---:|---:|---:|
| RU seed12 P0 r92 | Lightning | +3 | +3 | +3 | −9 |
| RU seed10 P0 r441 | Lightning | 0 | 0 | 0 | +1 |
| RU seed22r P1 r32 | Lightning | −5 | −5 | −5 | +24 |
| RU seed8r P1 r413 | Lightning | +5 | +5 | +5 | +1 |
| Champion seed21r P1 r63 | HOLD | −33 | −24 | −3 | −24 |
| Champion seed25 P0 r98 | Lightning | −18 | +5 | +5 | −11 |
| Champion seed28 P0 r109 | HOLD | −13 | +4 | −3 | +4 |
| Champion seed17r P1 r139 | Lightning | +2 | 0 | 0 | −23 |
| Champion seed22r P1 r74 | HOLD | −4 | −4 | −24 | −4 |
| Champion seed16 P0 r460 | Lightning | +2 | +3 | +3 | 0 |
| Champion seed29r P1 r314 | HOLD | +1 | +19 | −1 | +19 |
| Champion seed27r P1 r282 | Lightning | −3 | −3 | −3 | −14 |

`HP diff` is C002 player HP minus opponent HP. For champion Lightning roots, `now` is the same identity-stock branch. For RU roots, stock/now reuse the archived result. Champion HOLD roots use a fresh recovered stock control. All four HOLD-root defer actions matched the normal C002 action in the corresponding deferred branch at r+1, so defer and fresh stock had the same terminal HP on these roots.

| Stratum | n | Now vs stock, mean HP | Defer vs stock, mean HP | Stock wins | Now wins | Defer wins |
|---|---:|---:|---:|---:|---:|---:|
| Champion HOLD | 4 | −6.50 | 0.00 | 2/4 | 0/4 | 2/4 |
| Champion Lightning | 4 | 0.00 | −13.25 | 2/4 | 2/4 | 0/4 |
| RU Lightning | 4 | 0.00 | +3.50 | 3/4 | 3/4 | 3/4 |

These are small, selected same-state diagnostics, not a strength estimate. The RU mean is driven by one +29 HP seed22r change; its other defer differences were −12, +1, and −4 HP. There is no pooled timing winner across the three strata.

## Validation and interpretation

- RU defer cast Lightning at exactly the next own decision on all four roots. `same_as_stock=1` in the follow-up marker means the selected operation matched normal C002 search in the counterfactual HOLD branch. It does not mean the action matched archived r+1: archived RU roots had already cast at r and were on cooldown at r+1.
- Champion recovery smoke covered both seats: seed21 P1 r63 and seed25 P0 r98. Both matched their archived action prefixes (127 and 196 prior operations), preserved the root fingerprint/RNG checks, applied the intended branch action, and had zero illegal operations. The seed25 defer smoke forced the selected Lightning at r99.
- Champion historical stock and recovered fresh stock often differed: seed21r −33 vs −24 HP, seed25 −18 vs +5, seed28 −13 vs +4, and seed29r +1 vs +19. This came from the champion's five-second MCTS wall-time fence producing different actions. Fresh recovered controls are therefore the valid comparisons for those roots; the archived terminal is not a matched post-root control.
- Champion branches used the Magica archived-prefix recovery option in the SDK through the root. After the root, both agents returned to their live policies. Every fresh stock, now, and defer continuation started from the same recovered C002 root state for its source game.
- One Windows path-handling bug made the first RU and champion batch1 launchers exit 1 after games ended, while building records from relative output paths. The SDK logs themselves contain terminal `verdict=engine`, full game results, and zero illegals. Their SDK process exit codes were not retained, so the collection summaries mark them as raw-valid with `sdk_exit_code_captured=false`; no matches were rerun. Later three champion batches exited 0.
- Selection followed the preregistered eligible inventory and outcome-blind seed. Sample sizes are four per stratum; no inferential interval is reported.

## Reproduction artifacts

- Plan and selection rules: [plan_c032_lightning_timing_20261210.md](plan_c032_lightning_timing_20261210.md)
- Root inventory: `training_history/c032_lightning_timing_20261210/inventory_summary.json`
- Selected roots and scorer outputs: `training_history/c032_lightning_timing_20261210/roots.json`
- RU raw collection: `training_history/c032_lightning_timing_20261210/ru_partial/collection_summary.json`
- Champion batches: `training_history/c032_lightning_timing_20261210/champion_batch1/collection_summary.json`; `champion_batch2a/run_summary.json`; `champion_batch3a/run_summary.json`; `champion_batch3b/run_summary.json`
- Logged runs: `training_history/runs/20261210_111824_c032_ru_lightning_timing_partial_20261210/output.log`, `20261210_113023_c032_champion_recovered_batch1_20261210/output.log`, `20261210_114428_c032_champion_recovered_batch2a_20261210/output.log`, `20261210_115102_c032_champion_recovered_batch3a_20261210/output.log`, and `20261210_120322_c032_champion_recovered_batch3b_20261210/output.log`.
