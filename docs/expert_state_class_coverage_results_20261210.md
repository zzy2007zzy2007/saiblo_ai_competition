# M52 class coverage on archived expert states (2026-12-10)

## Result

This is a behavior-coverage diagnostic: it asks whether the current C002/M52
masked class policy ranks the action family used by the external expert from
the expert's own pre-action state and player POV. It does not measure action
value or playing strength.

On the locked-test single-operation decisions, M52 top-1 family coverage was
32.3% for the champion (305/943; seed-cluster bootstrap 95% interval
25.4–36.5%) and 21.6% for the runner-up (71/329; 14.4–26.5%). Top-2 coverage
was 55.6% and 47.4%; top-3 coverage was 82.1% and 67.5%. Every single-op
teacher family in these subsets was present in the M52 legal class mask. The
median expert-family rank was 2 for champion and 3 for runner-up. M52 top-1
probability margins averaged 0.645 and 0.813 respectively (medians 0.716 and
0.988).

The comparison is behavior imitation, not a target policy prescription. The
train-only frequency baseline that includes HOLD achieved 0% top-1 on the
single-op subsets because HOLD dominated the training counts. A diagnostic
variant that zeroes HOLD's count while retaining the same legal mask reached
46.1% for champion and 39.5% for runner-up. This is a simple class-frequency
baseline, not a learned or value-aware policy.

## Directed class disagreements

Counts below use the locked-test single-op rows and the exact teacher family
as the target. `Top-k` means the target class occurs within the first k M52
classes. The prediction counts show where the M52 top-1 went when the expert
used BUILD or DOWNGRADE.

| Expert family | Cohort | n | Top-1 | Top-2 | Top-3 | M52 top-1 predictions | HOLD then BUILD gate |
|---|---:|---:|---:|---:|---:|---|---:|
| BUILD | Champion | 402 | 48 (11.9%) | 123 (30.6%) | 353 (87.8%) | BUILD 48; DOWNGRADE 251; LIGHTNING 56; HOLD 46; QUICK 1 | 10 (2.5%) |
| BUILD | Runner-up | 115 | 21 (18.3%) | 44 (38.3%) | 88 (76.5%) | BUILD 21; DOWNGRADE 22; LIGHTNING 59; HOLD 12; other 1 | 5 (4.3%) |
| DOWNGRADE | Champion | 394 | 239 (60.7%) | 382 (97.0%) | 392 (99.5%) | DOWNGRADE 239; HOLD 116; LIGHTNING 22; BUILD 17 | — |
| DOWNGRADE | Runner-up | 105 | 27 (25.7%) | 87 (82.9%) | 102 (97.1%) | DOWNGRADE 27; LIGHTNING 56; HOLD 12; BUILD 10 | — |

These are directed disagreements, not evidence that the expert's action was
better. The recurring pattern is that expert BUILD is often ranked behind
DOWNGRADE or LIGHTNING; a simple HOLD-to-runner-up-BUILD gate would have
captured only 10/402 champion BUILD cases and 5/115 runner-up cases.

## Cohort, translation, and secondary groups

The source is 64 previously verified full C002-vs-expert games: runner-up
seeds 7–22 and champion seeds 15–30, both seats. The existing frozen
`expert-single-action-seed-split-v1` mapping was reused. Locked-test clusters
were runner-up seeds 8, 21, 22 and champion seeds 21, 22, 23, 30. The full
replay yielded 32,601 external-expert decisions and 32,601 C002 own decisions
(65,202 rows total).

Every logged operation block translated to M52 semantic classes: champion
had 10,200 HOLD, 3,639 single-op and 2,424 multi-op blocks; runner-up had
12,869 HOLD, 1,717 single-op and 1,752 multi-op blocks. There were no failed
or partial operation translations. Some translated families were unavailable
in the M52 legal mask at that state: 785 champion and 253 runner-up blocks,
mostly because multi-operation sequences can contain an action that is no
longer legal after preceding operations. Among locked-test single-op rows,
availability was 100% for both experts.

For all translated expert decisions including HOLD and multi-op blocks, any
teacher-family top-1 coverage was 34.7% champion and 19.6% runner-up; top-2
was 75.1% and 45.5%, top-3 was 90.2% and 62.8%. The train-only frequency
baseline including HOLD scored 62.2% and 79.4% on these mixed cohorts, largely
reflecting the high HOLD frequency. In the no-HOLD action subset the same
baseline scored 0% on both locked-test cohorts; zeroing HOLD's training count
but retaining the exact legal mask scored 63.3% champion and 68.5% runner-up.
Because a multi-op block has several family labels, these are any-family hits;
they do not model order or within-turn action dependencies.

## C002 own-state veto census

Separately, the script compares the current M52 top-1 class on C002's own
logged decision states with C002's logged action family. This is an
action-class mechanism census only; it did not replay stock N64/H16 search.

| Opponent cohort | Decisions | Non-HOLD top-1 then logged HOLD | Rate among non-HOLD top-1 | Top-1 DOWNGRADE, logged HOLD, BUILD legal |
|---|---:|---:|---:|---:|
| Champion, full 16 seeds | 16,263 | 6,069 | 66.1% (of 9,185) | 5,281 |
| Runner-up, full 16 seeds | 16,338 | 8,120 | 68.7% (of 11,821) | 6,228 |
| Champion, locked test | 4,013 | 1,261 | 63.8% (of 1,977) | 1,085 |
| Runner-up, locked test | 3,072 | 1,453 | 66.9% (of 2,173) | 1,208 |

This indicates a frequent disagreement between class top-1 and the final
logged action, consistent with downstream search/menu vetoes. It does not show
that accepting the class action would improve outcomes, nor that the action
was confirmed legal by the stock candidate generator.

## Reproduction and limitations

The replay uses the native C++ state facade and the production C002 masked
class policy, from the expert player's state and POV. The script checks source
game inventory, frozen seed split, translation, legal masks, and terminal
records. PyTorch/OMP/MKL were limited to one thread. The full collection was
run with the `run_logged` wrapper; aggregate recomputation from raw is also
logged below.

```bash
bash code/run_logged.sh expert_state_class_coverage_20261210 \
  /d/anaconda3/envs/pytorch-gpu/python.exe -u \
  code/test_match/audit_expert_state_class_coverage.py

bash code/run_logged.sh expert_state_class_coverage_summary4_20261210 \
  /d/anaconda3/envs/pytorch-gpu/python.exe -u \
  code/test_match/audit_expert_state_class_coverage.py \
  --from-raw training_history/expert_state_class_coverage_20261210/raw.jsonl \
  --out-dir training_history/expert_state_class_coverage_20261210
```

Files: [audit script](../code/test_match/audit_expert_state_class_coverage.py),
[frozen source manifest](../training_history/expert_single_actions_20261210_catalog/manifest.json),
[raw rows](../training_history/expert_state_class_coverage_20261210/raw.jsonl),
[summary JSON](../training_history/expert_state_class_coverage_20261210/summary.json),
[collection log](../training_history/runs/20261210_124326_expert_state_class_coverage_20261210/output.log),
[aggregate log](../training_history/runs/20261210_125716_expert_state_class_coverage_summary4_20261210/output.log),
and [experiment log](experiment_log.md).

The locked-test seed clusters are small, and these labels were already
examined in the single-op proposal audit. Thus the intervals describe only
seed-level variation in this fixed archive and do not remove prior-exposure
bias. The coverage metrics do not measure value, action legality after a
multi-op prefix, or strength. The C002 veto census compares logged outcomes
with top-1 probabilities and does not establish counterfactual benefits.
