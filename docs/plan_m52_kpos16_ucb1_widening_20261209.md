# M52 C025: widen UCB1 position menu from KPOS8 to KPOS16 (2026-12-09)

## Prerequisite and question

Run only after C024's equal-budget KPOS8 UCB1 mirror completes and passes validity checks. Test whether widening the existing top-1 M52 S1HP position menu from KPOS8 to KPOS16 improves decisions when both arms use the same HP-UCB allocation and a shared base-menu pull cap. This is an action-menu width test, separate from C024's allocation test.

## Locked configuration

- A: same C002 M52 N64/H16, gamma=.99 iter0050 CriticLeaf, random-opponent decay rollout, top-1 PPO class selection, S1HP/H32 ranking and HOLD behavior as C024; only positions widen to KPOS16.
- B: C024 KPOS8. Both arms use UCB1 c=1.5 HP, warm4, batch8, final sample-mean selection, and `budget_arms=9`, giving `min(candidate_count, 9) × 64` total pulls per decision. C002 is therefore unchanged when its normal menu has at most nine entries. Neither arm uses half budget or changes horizon, action proposals, critic, random schedule, and rollout seed settings.
- Preserve the original first eight position stream IDs and HOLD stream ID 8. In A, added positions after the first eight get IDs 9+ while HOLD retains ID8 even though PpoMenu appends it after positions. Record ordered candidate counts, allocation counts, chosen ordinal, unique prefix nodes and true advances per decision.
- Register C025 before the official mirror; run seeds 8100000–8100015 both seats, 8 jobs, `MVS_DEC_LAT=1`, Windows Git Bash `run_logged`, explicit critic envs and unique run suffix. Verify arm settings and coverage, 32/32 engine verdicts, illegal actions, W/L/HP, action rates, per-game latencies, and budget accounting.

## Interpretation

An offline sample of 47 matched BUILD/LIGHTNING roots using H16 leaf references favored KPOS16 by point estimates: batch8 UCB c1.5 at `min(m_original,9)×64` matched its held-out reference 68.1% of the time with 0.01824 HP regret, versus KPOS8 UCB at 45.7% and 0.09692 HP. KPOS8 fixed-top was 39.4% and 0.1011 HP. This is a small directional position-menu replay, not evidence of live strength or an independent validation set.

## Implementation parity smoke

Before the official match, replay validation passed for the widened menu at 576 pulls (9 arms × 64): the first eight position streams and HOLD stream id 8 are preserved exactly; added positions use stream ids 9–16. On shared first-prefix samples, maximum score drift was 1.02e-6 HP. In checked BUILD r22 and LIGHTNING r40/r489 roots, position advances changed 5598→6071, 8210→8465, and 7439→7913 respectively; one LIGHTNING root selected added position ordinal 12. All 16 positions were legal. These are mechanics checks, not strength evidence.
