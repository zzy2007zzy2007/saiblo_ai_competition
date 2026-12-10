# C002 ordinary menu overlap and one-slot proposal audit (2026-12-10)

## Goal and boundary

Use only the fixed locked-test expert single-op BUILD/DOWNGRADE states from `training_history/expert_single_actions_20261210_catalog/` to answer whether the provisional CNN adds a novel expert-label candidate beyond M52's ordinary candidate menu at equal one-candidate budget. This is candidate coverage only. No rollout, candidate value estimate, C002 policy patch, live match, checkpoint selection, or claim of strength improvement. The locked labels and checkpoint are already fixed; no threshold or model update is permitted from this audit.

The prior broad test has already been inspected. This audit is a preregistered fixed-subset diagnostic, not a fresh independent holdout. It must not be used to make further model choices without new seeds.

## Frozen sample

- Read only the existing fixed `locked_test` split and verify the training manifest/checkpoint SHA. The split is by base seed, so same-seed games, opponents, seat orientations, and retry tokens stay together.
- Current locked data has 14 nonempty `(base seed, opponent, family)` buckets: 8/RU/{BUILD,DOWNGRADE}; 21/RU, 21/champion, 22/RU, 22/champion, 23/champion, 30/champion, each with BUILD and DOWNGRADE. Each bucket has at least 28 eligible labels.
- Select exactly 10 rows per bucket (140 total), sorting by `SHA256("expert-proposal-menu-v1|{seed}|{opponent}|{source_group}|{game_id}|{round}|{player}|{family}")` and taking the first 10. Assert exact bucket membership/count and no duplicate row key. This selection is fixed independently of model/menu scores; do not replace missing or inconvenient rows.
- Report per-bucket results and seed-cluster aggregation. RU contributes only 3 locked seed clusters and champion 4; the overlapping seeds remain one cluster each across cells. Avoid row-level significance claims.

## Exact C002 ordinary menu reconstruction

Replay each selected source game from its fixed initial seed with the same native C++ facade and exact action trace. Before each expert action, verify the replay state, player, round, target action and terminal game result against source data. Recompute `FeatureExtractor.encode_observation` and assert exact equality to stored board/stats before actor-id canonicalization; also assert exact BUILD/DOWNGRADE native legal masks and chosen operation coordinate/tower mapping match stored arrays. Fail closed on any mismatch.

At each selected state, construct M52's exact PPO candidate menu with the production `code/test_match/pos_menu_ppo.py::PpoMenu` path and its registered M52 settings: E3 policy checkpoint, top-1 class, KPOS=8, BUILD S1HP/H=32, DOWNGRADE official ActionCatalog ranking, default HOLD behavior and deterministic x/y tie break. Do not call rollout/search, mutate state, alter tie-breaks, or use a sampled/learned replacement for the class. Record selected macro class, each emitted legal bundle, per-family candidate coordinates/IDs, whether the expert action is already in the original menu, and menu size. Preserve exact operation tuple semantics; DOWNGRADE's location is the tower's pre-action `(x,y)`, but matching also verifies the target tower ID.

If a required checkpoint/configuration, deterministic class output, feature equality, replay key, or menu function is unavailable, stop and document the blocked invariant instead of substituting a different policy. No C002 full-menu rescore outside these 140 states.

## Equal-slot comparison

For each expert target row, define shared eligibility as `M52 selected macro class == target family` and the family has a nonempty legal mask. The main equal-slot comparison is limited to these shared-eligible rows; separately report the gate's fraction by opponent/family and original-menu label coverage on all 140 rows.

Baseline menu has the actual up-to-eight M52 positions for its selected class. Candidate slot methods each add at most one exact legal action of the same family, chosen outside that family’s original menu:

1. **Learned extra**: provisional CNN ranks locations using the saved checkpoint; apply exact native legal mask, remove coordinates already in the ordinary family menu, choose its highest-logit remaining location. For DOWNGRADE, map the coordinate back to its unique own tower ID and retain the exact operation parameters.
2. **C002 canonical candidate next-outside**: use the actual production candidate ordering and filters, choosing the ninth candidate when available. BUILD ordering is the full S1HP/H=32 order used by `PpoMenu.positions`; DOWNGRADE ordering preserves the official `_downgrade_candidates` pressure filter and production score/tie key. If the menu has fewer than nine positions, record this method unavailable; do not invent a candidate.
3. **No-filter canonical legal-score extra**: equal one-slot comparison that ranks all exact-legal locations outside the original menu by the incumbent position score. BUILD uses the same S1HP/H=32 ordering. DOWNGRADE applies the official ActionCatalog score formula `refund*0.04 - slot_priority*0.3 - tower.level*3` to every native-legal tower, including those omitted by its pressure filter; stable ties use tower ID as in the production operation tuple. Record if the candidate would have been pressure-filtered from the ordinary C002 menu.
4. **No-extra menu**: original M52 menu only.

For each baseline and eligible sample, compute (a) original menu contains the expert label; (b) candidate is unavailable (count as no proposal/miss for the all-eligible coverage denominator); (c) combined menu+one contains the expert label; (d) incremental label hits from outside-menu additions; (e) overlap between CNN extra and each canonical extra. Report the C002-pressure-filtered next-nine availability separately, plus paired both-available hit rates for the learned and no-filter canonical score extra. Keep all-eligible coverage including unavailable candidates; do not call either action superior. A label already in the ordinary menu counts as baseline-covered, not an incremental gain. If a family is not selected by M52, its add-one comparison is gated out, not counted as a miss for one method.

## Analysis and stop rule

Report exact N, gate eligibility, original menu coverage, combined top-of-menu+one coverage for CNN and incumbent, incremental hit counts, overlap, and no-candidate/gate rates by four `family × opponent` cells and equal-weight macro; also include state-level rows and seed-cluster bootstrap intervals descriptively. Include all-row original-menu coverage distinct from gate-only comparisons. Since the selected expert action is teacher-policy behavior, menu coverage is not teacher value or win-rate evidence. Both opponent/family mixture and sparse clusters must remain visible.

Run one CPU process with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and Torch intra/inter-op threads 1. No GPU training. The phase-test must first replay one row from each family and opponent, verify source/feature/mask/menu invariants and deterministic repeated outputs, and stop before full extraction. For the full 140-row audit, log with `bash code/run_logged.sh expert_proposal_c002_menu_coverage_20261210 ...`; use one worker only. If the exact S1HP path exceeds 3 minutes, stop cleanly, retain the partial timing/audit log, and report it; do not switch to approximate ranking.

## Deliverables and decision

After this plan, add a narrow replay collector under `code/test_match/` and a result document under `docs/`, keeping raw row-level artifacts and JSON under `training_history/`. Do not alter training code, checkpoints, C002, or the battle registry. A clear positive result only establishes that the CNN adds teacher-label coverage versus an equal-slot incumbent on this locked subset. Any later strength test requires a separately preregistered same-state C002 mirror or candidate-value evaluation, with fixed budget and fresh validation games.


### Sample-key uniqueness audit

The initial phase-test startup found that source `game_id` values are filenames reused across source groups, so the shorter sample key was not globally unique. No replay/model/menu evaluation ran. The fixed deterministic key is amended to include base seed, opponent, and source group before game ID; the 14 buckets and 10 rows per bucket remain unchanged. The corrected key is unique-asserted before phase testing.

### Replay source-key uniqueness audit

The retry reached its first selected state but failed before scoring it because `game_id` is a reused filename across opponent/source groups and the replay index was keyed by filename alone. No model/menu comparison from that failed retry is included. The collector now indexes by `(source_group, game_id)` and asserts the selected replay action; the committed sample hash includes the source group and remains unchanged.

### Candidate availability correction before rerun

The first 140-row audit completed and verified replay/features/masks/menu construction but showed the canonical C002 downgrade generator supplies only 1–3 positions on the gated states, so a ninth canonical candidate was unavailable in all of those rows. Its ordinary-menu coverage remains valid; its learned-versus-next-nine aggregate is exploratory and must not be used as the equal-slot conclusion. Preserve the separate pressure-filtered next-nine comparator, and add the preregistered equal-budget no-filter canonical legal-score comparator above, while reporting unavailable cases as misses and paired both-available results. The 140 selected keys, model checkpoint and labels stay fixed; the baseline formula is frozen here before rerun.
