# Opponent-distribution Vsep critic calibration (2026-12-10)

## Result

The archived C002 games replayed to the logged engine terminal HP, winner, and round in all 32 train/validation games. The fitted value head improved the equal-opponent validation MSE over the frozen E3 critic and the train-only mean, but it failed the preregistered per-opponent gate. The reserved C027 branch seeds were not evaluated with this model.

| Validation opponent | Rows | Prototype MSE / MAE / R² | Frozen E3 MSE / MAE / R² | Train-only mean MSE / MAE / R² |
|---|---:|---:|---:|---:|
| Runner-up | 1,024 | 15.394 / 3.120 / 0.071 | 18.091 / 3.470 / −0.091 | 16.578 / 3.321 / 0.000 |
| Champion | 1,024 | 6.866 / 2.176 / 0.102 | 5.936 / 2.027 / 0.224 | 7.648 / 2.199 / 0.000 |
| Equal-opponent macro MSE | — | **11.130** | 12.013 | 12.113 |

Macro MSE fell 7.4% versus E3 and 8.1% versus the global train mean. The runner-up subset improved over both baselines; champion MSE was 15.7% higher than E3. The seed-cluster bootstrap for prototype minus E3 macro MSE was −0.885 HP², percentile 95% interval [−2.016, +0.248], using only four validation seed clusters (two per opponent). This is descriptive and crosses zero.

The phase breakdown is mixed. On runner-up games, prototype/E3 MSE was 27.35/26.34 early, 22.90/26.86 midgame, and 5.66/9.58 late. On champion games it was 4.43/5.97 early, 7.89/8.28 midgame, and 7.57/4.75 late. The small validation seed count makes these phase slices especially noisy.

The predeclared gate required at least a 5% macro MSE reduction versus both E3 and the train-only baseline, and no opponent to regress more than 10% versus E3. The macro conditions passed, but champion regressed by 15.7%, so the gate failed. No C027 candidate-ranking scores were computed, and no external match or deployment change was made.

## Data, replay, and target

The split was committed before implementation in [the plan](plan_opponent_distribution_critic_20261210.md):

| Split | Runner-up seeds | Champion seeds | Games | Seed clusters | Sampled rows |
|---|---|---|---:|---:|---:|
| Train | 7–12 | 23–28 | 24 | 12 | 6,096 |
| Validation | 13–14 | 29–30 | 8 | 4 | 2,048 |
| Reserved for later C027 rank check | 15–22 | 15–22 | 32 | 8 | 0 |

Both seats from every seed remained in the same split. The historical source inventory contained 64 engine-terminal, zero-illegal games; all 32 train/validation games were replayed through the C++ facade and their terminal round, HP, and winner matched the logged result. The replay accepted 10,799 source operations. The fast `can_apply_dry` check disagreed with the authoritative cold-path check on 25 operations; all 25 were accepted by the cold path and by the engine replay. These are checker disagreements, not illegal source actions.

The state for P0 is captured before P0's action; the state for P1 is captured after P0's action and before P1's action. Labels use C002-perspective `diff = hp_us − hp_opp`. For each seat, the transition reward is the next same-seat decision's `diff` minus the current `diff`; the final transition is terminal `diff` minus the last decision's `diff`. The target is the backward `γ=0.99` discounted return with zero terminal bootstrap. It contains pure HP-difference increments and excludes PPO auxiliary rewards. The indexing was checked against `ppo_v3.compute_returns` on a synthetic trajectory and the `CriticLeaf` nonterminal/terminal HP equation was checked directly.

Observations use the deployment feature extractor (`FeatureExtractor(max_actions=96)`, board `(28,19,19)`, 42 stats), sampled at fixed absolute rounds divisible by four. The prototype initializes from `ppo_e3_vsep_g99_tierandom_iter0050.pt`, freezes all but its existing `vsep` value head (31,457 parameters), and fits only that head. Deterministic CPU training used one thread, Adam at `3e-4`, batches of 256, seed 20261210, and validation macro MSE early stopping; best epoch was 7 of 17. E3's loaded checkpoint forward matched the deployed `CriticLeaf` future-V component exactly on the direct parity check; the saved prototype also reloads through the production checkpoint loader and its leaf equation matched exactly.

The train-only scalar mean and all six train-only opponent-by-phase means were exactly 0 HP. This follows the balanced seat-swapped source data; the opponent/phase means therefore reduce to the same zero predictor. The frozen E3 checkpoint was trained with PPO's `aux_lambda=0.1`, whereas these new targets use only pure HP increments, so the comparison is a calibration test against the actual legacy checkpoint, not a like-for-like retraining ablation.

Training targets discount once per own-seat decision, following PPO's per-seat trajectory return. Deployment's leaf equation discounts by simulated engine-round depth. These conventions are close for one decision per round, but are not mathematically identical. The model and results are research-only; the prototype checkpoint is not copied to `checkpoints/` and is not a production default.

## Reproduction artifacts

- Plan and frozen split: [plan_opponent_distribution_critic_20261210.md](plan_opponent_distribution_critic_20261210.md)
- Replay/train script: [calibrate_opponent_distribution_critic.py](../code/test_match/calibrate_opponent_distribution_critic.py)
- Output folder: `training_history/opponent_distribution_critic_20261210/formal/`
- Summary and split/game manifest: `summary.json`, `source_inventory.json`, `replay_manifest.json`
- Compact train/validation arrays and validation predictions: `train_validation.npz`, `validation_predictions.npy`
- Research prototype checkpoint: `critic_prototype_vsep_g99.pt`
- Run log: `training_history/runs/20261210_125513_opponent_distribution_critic_20261210/output.log`; `docs/experiment_log.md` contains the `run_logged` command and status.
