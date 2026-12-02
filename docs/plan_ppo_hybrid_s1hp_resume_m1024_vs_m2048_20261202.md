# PPO hybrid s1hp continuation mirror: C013 vs C014 (2026-12-02)

## Question

Compare the continued B3 hybrid actor at total iteration 100 with its C012 iteration-50 starting actor under the same deterministic s1hp placement interface. This is a checkpoint comparison, not a single-variable minibatch experiment: A has 40 additional updates after the saved C012 iteration-60 handoff, with a fresh optimizer in that continuation segment.

## Registered configurations

- **A / C013 · H-B3-L100-M1024-S1HP-I100**: `training_history/ppo_hybrid_b3_s1hp_resume_mb1024_32g_total100_20261202/iter0100.pt`. Hybrid (`hybrid_m=0`, no RoPE), full scope, independent `vsep` critic, gamma .99, GAE lambda 1, aux lambda 0. The run resumed the C012 continuation at iter0060 and completed zero-based updates 60–99 with minibatch 1024, 4 epochs, 32 games/update, `pos_source=s1hp`, CUDA fp16 board. All 40 updates passed gates.
- **B / C014 · H-B3-L100-M2048-S1HP-I50**: `training_history/ppo_hybrid_b3_catalog_mb2048_32g50i_20261202/iter0050.pt`, the original C012 checkpoint. Same hybrid architecture, full scope, `vsep`, gamma .99, lambda 1 and aux lambda 0; minibatch 2048, 4 epochs, 32 catalog games/update. Evaluation changes placement to s1hp, so it has a new ID separate from C012's catalog-evaluation behavior.

## Evaluation protocol

Use `code/test_match/ab_search_modes.py --paired-sides` with 32 shared seeds disjoint from training. Each seed plays twice with A seated at P0 and P1, for 64 total games. A is C013; B is C014. Count `verdict=engine` as valid; retry invalid games once. Run one match process tree with four concurrent games (up to 13 active evaluator/game/AI processes, under the 16-process limit). Use the C++ engine, full game length, CPU inference, one PyTorch thread and no search/leaf value.

Both arms use PPO class argmax (`AZAI_PPO_TEMP=0`), `AZAI_PPO_POS_SOURCE=s1hp`, build/lightning s1hp H32, upgrade/downgrade catalog, x-coordinate s1hp tie-break, and first-item catalog tie-break. Explicitly pass all these settings on both arms after clearing inherited `AZAI_*` environment variables. No logit biases or class masks are enabled. Record checkpoint metadata, actual source settings, seed set, validity, A W/D/L, mean hp(A−B), seat splits, and any adapter errors.

## Results

The 64-game mirror completed with **64/64 engine-valid games**, no retries, and no referee illegal actions. A/C013 finished **36W/0D/28L** against B/C014, mean `hp(A−B)=+1.8125` (paired SE 0.9775). By paired seed: A swept both seats on 4 seeds, the arms split the two seats on 28, and B swept 0. A won **11/32 P0 games (34.4%)** and **25/32 P1 games (78.1%)**; mean `hp(A−B)` was −6.3125 at P0 and +9.9375 at P1. The aggregate favors A slightly, with a strong seat asymmetry that should accompany the result.

Run: [`20261202_233954` output log](../training_history/runs/20261202_233954_ppo_hybrid_C013_s1hp_iter100_vs_C014_s1hp_iter50_64g_20261202/output.log). Game traces and progress are in `training_history/ppo_hybrid_C013_s1hp_iter100_vs_C014_s1hp_iter50_64g_20261202/`.
