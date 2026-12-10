# C033 BUILD-extra smoke and mirror status (2026-12-10)

## Default-off and menu smoke

The focused smoke replays the locked RU source game `8r.log` at seed 8 through native C++ and checks the selected round-404/player-0 raw feature tensors and exact legal mask against the frozen extracted dataset. It then completes the source replay and matches the stored terminal HP/winner. The smoke uses the exact M52 wrapper environment and the audited state fingerprint `(404, (274, 160), (27, 28), (3, 7), ((), ((85, 12, 6, 0),)))`.

The baseline menu was identical to the audited C002 contents: eight ordered BUILD ops followed by HOLD at index 8 (nine candidates). No proposal-model import/forward occurred in `off` mode. C033-A appended `(BUILD,4,9)` after HOLD; C033-B appended the S1HP/H32 ninth legal position `(BUILD,8,16)`. Both stayed exact-mask legal, distinct from the original eight, repeatable after clearing the root menu cache, and had ten candidates. Each uncached learned root menu had one model forward; rollout code is unchanged. The pinned checkpoint SHA256 was `aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e`.

Across two uncached builds of this one state, the incremental extra-proposal path measured 5.99/1.74 ms for learned and 0.0032/0.0039 ms for S1HP-next. The first measurement includes cold model initialization; this is a smoke, not a latency benchmark. Full PpoMenu time was 128.8 ms p50 for learned and 125.1 ms for S1HP-next, dominated by the existing S1HP menu scorer. No speed claim is made.

The first logged attempt used base Python and failed to load `native_game` because its DLL dependency was unavailable. The Conda `pytorch-gpu` retry reached the smoke but exposed a harness assertion that fingerprinted the already-advanced terminal state. The smoke was corrected to inspect menu non-mutation at the selected decision before continuing replay. The final run passed:

- `training_history/runs/20261210_122538_c033_build_extra_smoke_20261210/` — environment DLL failure, retained.
- `training_history/runs/20261210_122605_c033_build_extra_smoke_gpuenv_20261210/` — initial harness assertion failure, retained.
- `training_history/runs/20261210_122738_c033_build_extra_smoke_retry_20261210/` — final passing smoke, Conda `pytorch-gpu`, one Torch thread.

## Interrupted first match attempt

The initial phase-1 launcher was interrupted before any terminal game result. Its bridge stderr confirms that the C033 wrapper successfully overrode the generic `ab_search_modes.py` mode defaults: PPO top-1/KPOS8, flat N64/H16, and the C002 class checkpoint were active. The invalid setting was the wrapper's historical default critic checkpoint, M14 gamma 0.98, instead of the registered C002 G99 critic. No outcomes from this partial run are included. To prevent same-name stderr overwrites, the partial seed logs, per-seat bridge stderr, and runner metadata were copied to `training_history/c033_build_extra_phase1_aborted_g098_20261210/`; the original partial output remains under its first-attempt directory. The corrected smoke re-ran successfully at `training_history/runs/20261210_123747_c033_build_extra_smoke_g99_retry_20261210/`, with `[arm]` confirming the G99 checkpoint. The mirror retry pins `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`, passes identical explicit N64/H16/G99 overlays to both harness sides, and sets `MVS_STDERR_SUFFIX=1`.

Reproduce the final smoke with:

```powershell
& 'D:\Program Files\Git\bin\bash.exe' code/run_logged.sh c033_build_extra_smoke_retry_20261210 conda run -n pytorch-gpu python code/test_match/smoke_c033_build_extra.py
```

## Paired mirror commands and result

C033-A is the learned supplemental BUILD position; C033-B is the equal-slot S1HP-next BUILD position. The registered mirror uses fresh seeds `8500000..8500015` and paired seat swaps. A four-seed-pair first tranche uses 8 games at 4 workers. The remaining 12 seed pairs stay reserved until C032 releases its slots; run them at no more than 8 workers and keep the combined active game count at or below 8. Do not use first-tranche results to change or cancel the second tranche. The exact seed block was searched in recorded seed fields/commands across `docs/`, `code/`, and `training_history/`; no prior use was found. The original draft's seeds 7–22 were discarded because they overlapped prior data.

After parent slot clearance, run each tranche with the same command except the fixed seed list and unique tag/output directory:

```powershell
& 'D:\Program Files\Git\bin\bash.exe' code/run_logged.sh c033_build_extra_phase1_g99_20261210 env MVS_STDERR_SUFFIX=1 conda run -n pytorch-gpu python code/test_match/ab_search_modes.py --seeds 8500000 8500001 8500002 8500003 --jobs 4 --paired-sides --retry-invalid 1 --flat-ai-script code/test_match/az_bridge_ai_m52_c033_buildlearn.py --mcts-ai-script code/test_match/az_bridge_ai_m52_c033_builds1hpnext.py --flat-env "AZAI_LEAF_CRITIC_CKPT=checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt;AZAI_SEARCH=flat;AZAI_FLAT_ROLLOUTS=64;AZAI_FLAT_HORIZON=16" --mcts-env "AZAI_LEAF_CRITIC_CKPT=checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt;AZAI_SEARCH=flat;AZAI_FLAT_ROLLOUTS=64;AZAI_FLAT_HORIZON=16" --out-dir training_history/c033_build_extra_phase1_g99_20261210
```

Phase 2 command: use tag `c033_build_extra_phase2_g99_20261210`, the same `env MVS_STDERR_SUFFIX=1 conda run ...`, the same explicit `--flat-env` and `--mcts-env` values, seeds `8500004` through `8500015`, `--jobs 8`, and output directory `training_history/c033_build_extra_phase2_g99_20261210`. C032 is now complete and the parent has cleared eight slots. Aggregate all valid paired seats by seed and report tranche and pooled rates, paired terminal HP difference, per-seat split, proposal counters, invalids, and seed-cluster interval. Require 32 valid games overall; retry invalids once and disclose any remaining shortfall without replacing seeds.

### Phase 1 result (seeds 8500000–8500003)

Phase 1 completed all eight seat-swapped games as valid engine terminals, with no invalid retries. C033-A (learned extra) scored **5W–3L–0D (62.5%)** against C033-B (S1HP-next), split **3/4 when A sat P0** and **2/4 when A sat P1**. Per seed, A scored 0–2 on 8500000, 2–0 on 8500001, 1–1 on 8500002, and 2–0 on 8500003. The phase is too small and seed-clustered to establish a real advantage; continue the already preregistered 12-pair phase 2 unchanged.

The completed run is `training_history/runs/20261210_124044_c033_build_extra_phase1_g99_20261210/output.log`; game and verdict records are in `training_history/c033_build_extra_phase1_g99_20261210/`. Both wrappers ran the pinned G99 checkpoint. All four A stderr summaries that included the C033 menu line reported no unavailable/filtered extras and one model forward per gated BUILD root; across those four recorded summaries this was 262/262 appends. The other four A diagnostic files retained the per-decision traces and illegal-operation summary but did not emit a final C033 counter line, so the 262 count is explicitly partial. Outcome diagnostics do not stop or resize phase 2.

### Phase 2 and pooled mirror (seeds 8500000–8500015)

Phase 2 completed all 24 seat-swapped games across seeds 8500004–8500015. The raw SDK logs were independently parsed and required one matching `RESULT` row per game, exact seed/seat/arm labels, `verdict=engine`, `terminal=True`, and `illegal=0`; all 24 passed. No invalid retry was needed. The run is `training_history/runs/20261210_130857_c033_build_extra_phase2_g99_20261210/output.log`, with raw results in `training_history/c033_build_extra_phase2_g99_20261210/`.

Across the complete preregistered 16-seed mirror, C033-A scored **19W–13L–0D/32 (59.4%)** against C033-B, with mean terminal ΔHP(A−B) **+5.03 per game**. A won **9/16 as P0** and **10/16 as P1**. Phase 1 was 5–3 with mean ΔHP +7.125; phase 2 was 14–10 with mean ΔHP +4.333. Seed-cluster percentile bootstrap over the 16 paired seed blocks (20,000 deterministic resamples) gives a 95% interval of **40.6–78.1%** for A win share and **+0.06 to +9.88 HP** for mean terminal ΔHP. This small mirror is directional evidence that the learned extra can beat the equal-slot S1HP-next alternative; it does not establish C033-A's advantage over original C002 or meet the external-opponent strength goal by itself.

The preregistered positive mirror gate was met, so the paired fresh-seed champion development pilot has started: C033-A and original C002 each play seeds 8740000–8740003 in both seats against the same champion binary. Both arms use four workers and the pinned E3/G99, N64/H16 environment, with separate run and stderr suffixes. At report time these pilot games are still running; no external win result is included here. The first G98 attempt remains excluded from all outcome totals.
