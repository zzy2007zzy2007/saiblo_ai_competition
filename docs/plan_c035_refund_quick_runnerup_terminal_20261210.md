# C035: runner-up refund-funded QUICK terminal counterfactual

## Question

C034 found a small positive C002 G99 critic signal for refund-funded BASIC→QUICK groups against the runner-up, but no corresponding signal against the champion. This diagnostic asks whether a preselected, fresh runner-up root subset supports a terminal counterfactual follow-up. It does not change the live default or establish a general strength claim.

## Frozen source cohort and root selection

- Reuse only valid, full-terminal C002-versus-runner-up source logs already used by `collect_c034_refund_quick.py` through `c032_lightning_timing._games()`.
- Enumerate roots where C002 actually chose HOLD or one DOWNGRADE and the native cold legality oracle confirms at least one ordered pair: DOWNGRADE a BASIC tower, then upgrade a different BASIC tower to QUICK; the upgrade alone must be illegal.
- Exclude every exact `(source_path, player, round)` selected in C034 `formal/roots.json`. This is a fresh root sample within the archived games, not a held-out seed set.
- Before scoring, sample 12 roots with fixed seed `34035`, maximum one root per source log. Stratify evenly across the existing early/middle/late bins (round `<128`, `128–255`, `≥256`) and balance seats when possible. Within a stratum, prefer unused base seeds; if the archive cannot fill 12 unique seeds, allow another root from a used seed only after all eligible unused-seed choices have been considered. Record exact fallback and distinct-seed count. Do not inspect outcomes when selecting roots.

## Frozen screening and gate

Use the unchanged C034 candidate and score pipeline: canonical C002 H16/N64/G99; enumerate every legal refund group and the HOLD, source stock, best ordinary single, and selected group's downgrade-only control. Use salt 53 to select one best refund group and strongest single, then keep both fixed for salts 59 and 61. All isolated candidate scores use the same salt, decision index, and candidate ordinal, so their random rollout streams are paired.

A root is eligible for a terminal branch only when the same salt-53-selected group scores strictly above HOLD, the source stock action, and the strongest single on **both** recheck salts 59 and 61. No threshold or candidate is retuned after observing any branch outcome. If fewer than four roots pass, report the shortfall and do not launch terminal branches. If four or more pass, carry all passing roots forward, capped at eight by fixed root order (seed, source path, seat, round); preserve the complete screened table.

## Terminal branch protocol

For each passing root, run exactly one fresh terminal SDK branch with the C034 ordered group replacing the ordinary C002 action once. The branch hook must verify the original C002 action, the exact pre-action state plus engine-RNG fingerprint, and ordered replacement legality. Before accepting a root for a branch, require both `can_apply_dry` and `can_apply_cold` to accept the full ordered group; require distinct tower IDs and an individually illegal QUICK upgrade before the downgrade. Confirm from the SDK trace that exactly both intended operations were applied, the engine reaches a full terminal result, and there are zero illegal operations.

The matched reference is the original archived C002-versus-runner-up game only if the source run is valid and the source C002 action at the root exactly matches canonical C002 search on the replayed state. Verify the entire pre-root action trace and root fingerprint. The post-root opponent and C002 continuation are allowed to diverge naturally; this is a one-shot intervention against the archived stock terminal, not a simultaneous live A/B or a population-strength estimate. If the source C002/root/prefix checks fail, exclude that root before branch launch and report it; do not substitute another after inspecting outcomes.

Smoke at no more than one worker with a short root-relative horizon first. Confirm dry/cold parity, exact prefix and root operation trace, then stop for parent review before any multi-root terminal run. No full terminal jobs are allowed until parent confirms compute slots.

## Readout and interpretation

For each screened and branched root, report the C034 Q differences by salt, whether it passed the frozen gate, source and branch terminal HP from the C002 seat perspective, HP change, win/loss/tie and whether the terminal verdict is a full engine result. Summaries use root counts and seed-clustered descriptive intervals; do not treat repeated seats/logs from a base seed as independent. Keep screening results separate from terminal outcomes and disclose that the screening gate selects positive critic cases. The selected terminal subset is a follow-up diagnostic, not an unbiased strength estimate.

## Stop conditions

- Any root fails source C002 action, exact pre-root trace/fingerprint, dry/cold legality, or two-operation trace checks: exclude it and stop if fewer than four remain; never repair the intervention after seeing its outcome.
- Fewer than four roots pass the frozen Q gate: no terminal branch run.
- No default behavior, official engine code, or champion configuration changes are in scope.
