# PPO hybrid recipes: paired mirror matches (2026-12-02)

## Goal

Compare three completed hybrid PPO training recipes on the same catalog position policy and the same 32 deterministic C++ game seeds. Run every pair with `code/test_match/ab_search_modes.py --paired-sides`, giving 64 games per pair and 192 total games. A is always the listed challenge arm; B is the control arm.

## Registered recipes

- C010 / H-B3-L095-M128: hybrid actor, `hybrid_m=0`, no RoPE, independent `vsep` critic, gamma .99, GAE lambda .95, auxiliary lambda 0, 32 catalog games/iteration, minibatch 128, 4 epochs, CUDA fp16 board training; final checkpoint `training_history/ppo_hybrid_b3_catalog_32g50i_20261202/iter0050.pt`.
- C011 / H-B3-L100-M128: same recipe and settings, GAE lambda 1.0, minibatch 128; final checkpoint `training_history/ppo_hybrid_b3_catalog_lam1_32g50i_20261202/iter0050.pt`.
- C012 / H-B3-L100-M2048: same as C011, minibatch 2048; final checkpoint `training_history/ppo_hybrid_b3_catalog_mb2048_32g50i_20261202/iter0050.pt`.

All three completed 50 iterations. During evaluation, all arms use PPO argmax for the action class (`AZAI_PPO_TEMP=0`), catalog position candidates, the common `ppo_v3_pos.step_decision` placement/upgrade selector, and CPU inference with one PyTorch thread. The three checkpoints are strictly reconstructed from their checkpoint policy specs. The 2048 training run finished before evaluation setup.

## Pairings and interpretation

1. C011 challenges C010.
2. C012 challenges C010.
3. C012 challenges C011.

Use one identical seed set disjoint from training, with each seed played twice, swapping A between P0 and P1. Count only `verdict=engine` games as valid; report missing/invalid games separately and retry only invalid games if needed. Per AGENTS.md, A win rate over 50% or positive mean hp(A-B) favors A. Record W/D/L, valid games, and mean hp difference for A-B.

## Harness implementation and execution controls

The existing PPO protocol adapter currently builds only board/stats observations. Add hybrid entity encoding with `ppo_hybrid_observation.encode_entities(state, player)` and apply the checkpoint's recorded board dtype quantization before inference, matching fp16 rollout inputs. Keep the existing PPO class argmax and placement code. Preflight each checkpoint for a nontrivial selected class and zero `error_hold` failures before full matches.

Run each pairing sequentially through `code/run_logged.sh`, with `--paired-sides`, 32 seeds, two concurrent games, CPU inference, catalog positions, unique output directories, and normal full-length games. Two jobs cap the match process tree while existing idle Python services remain present. No training or external-opponent matches will overlap.

## Known limits

This is a recipe comparison from one trained checkpoint per recipe, not a multi-seed estimate of training variance. Class selection is top-1, but position selection uses the shared deterministic catalog heuristic, so results isolate the learned class policy under that placement interface.

## Results

All three pairings completed 64/64 valid engine games with no retries or adapter `error_hold`, `decode_fail`, or illegal actions. Each challenge arm recorded 32 wins, 0 draws, 32 losses, and mean hp(A−B)=0.00. Thus none of the recipe arms won under the paired-seat protocol.

| Pair (A vs B) | Run | Valid | A W/D/L | Mean hp(A−B) | Duration |
| --- | --- | ---: | ---: | ---: | ---: |
| C011 vs C010 | [`20261202_182520`](../training_history/runs/20261202_182520_ppo_hybrid_C011_lam1_m128_vs_C010_lam095_m128_64g_20261202/output.log) | 64/64 | 32/0/32 | 0.00 | 464s |
| C012 vs C010 | [`20261202_183504`](../training_history/runs/20261202_183504_ppo_hybrid_C012_lam1_m2048_vs_C010_lam095_m128_64g_20261202/output.log) | 64/64 | 32/0/32 | 0.00 | 455s |
| C012 vs C011 | [`20261202_184351`](../training_history/runs/20261202_184351_ppo_hybrid_C012_lam1_m2048_vs_C011_lam1_m128_64g_20261202/output.log) | 64/64 | 32/0/32 | 0.00 | 457s |

For each comparison, the two swapped-seat game logs had identical action traces for all 32 seeds: 27,880/27,880 `原文=` lines matched, including 776 non-HOLD actions. This is consistent with deterministic top-1 equivalence despite different learned logits. A direct shared-state check of C010 and C011 on 256 decisions from a real C++ rollout found identical legal class argmaxes and catalog operations, with max legal-logit difference 5.54 and mean KL 0.0302; their score distributions differ while top-1 actions match. Treat the win/draw/loss and HP result as a tie under this action interface, not evidence that the underlying policies or value estimates are identical.
