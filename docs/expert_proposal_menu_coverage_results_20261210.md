# C002 menu overlap and learned extra slot (2026-12-10)

## Question and protocol

On 140 fixed locked-test states (10 rows from each of 14 nonempty seed × opponent × family buckets), does one learned legal BUILD/DOWNGRADE location add teacher-label coverage beyond the exact C002 M52 ordinary menu and a same-slot incumbent position candidate? This is a candidate coverage diagnostic, not action value, policy accuracy, or win rate. These held-out labels were already examined in the preceding offline report, so this is not an independent new holdout. No checkpoint or model settings changed.

The replay used the production `PpoMenu` path with the exact M52 policy checkpoint, top-1 class, KPOS=8, HOLD enabled, BUILD S1HP H=32 and default deterministic tie-break, and DOWNGRADE official ActionCatalog positions. All 14 source games replayed to exact terminal HP/winner; every sampled row reproduced raw stored board/stats and exact native masks before scoring, and every ordinary menu item passed the exact legal mask. A four-row phase test also confirmed repeatable class and menu outputs. The corrected 140-row pass took 10.8 seconds on one CPU thread.

The locked CNN checkpoint was pinned by SHA256 `aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e`; manifest SHA256 `da785e2a810ae8c92027eb34204c1bba17e8ac661c739a0108e3d0b24c9d7bca`. Full row data and metrics are in `training_history/expert_proposal_menu_coverage_corrected_20261210/`; execution log: `training_history/runs/20261210_120425_expert_proposal_menu_coverage_corrected_20261210/output.log`. The pre-registered audit and its comparator correction are documented in [the plan](plan_expert_proposal_c002_menu_coverage_20261210.md).

## Results

`M52 gate` means the exact top-1 macro class matched the expert single-operation family. Extra-slot methods are compared only in that shared-eligibility gate. The first coverage column counts exact expert operation labels present in the original C002 menu over all sampled states. The following columns report combined menu-plus-one hit rate within the gated rows; candidate unavailable is counted as a miss. `C002 next-9` preserves the actual menu selector and filters; for downgrades its top-eight generator often yields only 1–3 candidates, so there is no ninth candidate. `Canonical legal score` keeps the incumbent score order but ranks every exact-legal position outside the menu, including downgrade towers filtered by the official pressure threshold.

| Family × opponent | Sampled | M52 gate | Original menu | Learned + 1 | C002 next-9 + 1 | Canonical legal score + 1 | Both available, base-miss rows (learned / canonical label hits) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BUILD × runner-up | 30 | 5 (16.7%) | 1/30 (3.3%) | 4/5 (80.0%) | 1/5 (20.0%) | 1/5 (20.0%) | 4 (3 / 0) |
| BUILD × champion | 40 | 8 (20.0%) | 1/40 (2.5%) | 6/8 (75.0%) | 1/8 (12.5%) | 1/8 (12.5%) | 7 (5 / 0) |
| DOWNGRADE × runner-up | 30 | 6 (20.0%) | 4/30 (13.3%) | 6/6 (100%) | 4/6 (66.7%; no ninth) | 6/6 (100%) | 2 (2 / 2) |
| DOWNGRADE × champion | 40 | 25 (62.5%) | 16/40 (40.0%) | 25/25 (100%) | 16/25 (64.0%; no ninth) | 25/25 (100%) | 9 (9 / 9) |

Across the four cells, the equally weighted gated macro combined coverage was 88.8% for the learned extra, 88.8% for the no-filter canonical score extra, and 40.8% for the actual pressure-filtered C002 next-nine method. Pooled over 44 gated states, these were 41/44, 41/44, and 22/44. Exact ordinary C002 menu coverage over all 140 sampled states was 22/140 (15.7%). Only 44/140 (31.4%) passed the shared class gate.

The learned and no-filter canonical extra selected the same downgrade location in 20 of 24 cases where both had an outside candidate. On the 11 gated downgrade rows where the original menu missed the label and both one-slot methods were available, both selected the observed expert label on all 11. These 24 legal-score extras are available outside the current menu on 24 of 31 gated downgrade states; all 4/4 RU and 20/20 champion available candidates would have been rejected by the existing pressure filter. Thus the downgrade gain has no learned-model advantage in this audit; an exact-legal canonical score extension reproduces it. For BUILD, the CNN extra found 8/11 missed labels in the shared-eligible states versus 0/11 for the next S1HP-ranked legal cell.

## Cluster limits and interpretation

There are only 3 independent locked base-seed clusters for runner-up and 4 for champion. A descriptive seed-cluster bootstrap (5,000 resamples; seed resampling within each opponent/family cell) for the gated learned combined rates gives BUILD/RU `[0.00, 1.00]`, BUILD/champion `[0.50, 1.00]`, DOWNGRADE/RU `[1.00, 1.00]`, DOWNGRADE/champion `[1.00, 1.00]`. The small cluster count makes these intervals coarse; no row-level significance claim is warranted.

The evidence supports a separate next-step candidate-value experiment for **BUILD only**: one learned legal cell outside C002's existing top-eight S1HP menu versus the ninth S1HP-ordered legal cell at identical menu budget. For **DOWNGRADE**, the provisional CNN is unnecessary for this observed-label coverage: the no-filter canonical catalog score adds the same 11 labels. Neither result tells whether the added actions improve the search result, HP, or win rate. The champion/runner-up label policy and C002's M52 macro selection differ, and sampled states with HOLD or a different top-1 class provide no extra-slot evidence. Do not deploy or register a strength claim from this audit.

The initial 140-row pass verified the ordinary menu but used only the pressure-filtered rank-9 comparator, which is unavailable in all 31 gated downgrade rows. That pass is retained for provenance and is not the equal-slot conclusion. The corrected pass adds the pinned no-filter legal-score baseline; selection, labels, and checkpoint remained fixed.
