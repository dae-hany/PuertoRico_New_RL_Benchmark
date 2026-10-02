# Deviations from the preregistration in the second revision

The preregistration (`docs/PREREGISTRATION.md`) and its addendum (`docs/PREREGISTRATION_ADDENDUM.md`) are locked. Addendum A7 records the deviations of the first revision. This file lists the changes of the second revision, which Supplementary §18 summarizes. D7 to D9 concern the role-selection experiments of the final revision (`docs/PROTOCOL_ROLE_SELECTION.md`).

## D1. Intervals of deterministic matches

The protocol computes Wilson intervals over all games. When an agent plays two copies of a deterministic agent (greedy PPO, AVA without exploration, BC), the two seatings that swap the copies produce the same game, so 996 games contain 498 distinct ones, and an interval over all games is about sqrt(2) times too narrow. The second revision computes the intervals over distinct games. Matches with Random or MCTS have no duplicate games and do not change. No decision against a preregistered threshold changes. For example, the best responses win 0.649 [0.606, 0.689] and 0.629 [0.585, 0.670] over 498 distinct games, against [0.618, 0.678] and [0.598, 0.658] over 996 games.

## D2. Analyses added after the results

The first revision described every confirmatory endpoint as registered before the results. The following analyses were not preregistered. Table IV of the main paper marks each analysis as preregistered (P), following a protocol fixed before the runs or before the state bank was collected (F), or exploratory (E).

- The two replications of the measurement of main §VII-A: SP-PPO-0 as the reference policy, and a second state bank.
- The dependence of the part of the value that depends on the non-selectors' decisions on the in-phase policy, with SP-PPO-0 as the reference policy (main §VII-B). The registered reference policy is the greedy AVA.
- The deficit of the curriculum experiment on the win-rate scale.
- The lesion and its controls (exploratory, main §VII-E).
- The training-condition experiment and the experiment in Race for the Galaxy (main §VII-E, Supplementary §13). They follow protocols fixed by a hash before their runs (`docs/PROTOCOL_TRAINING_CONDITIONS.md`, `docs/PROTOCOL_RFTG.md`), and their exploratory parts are named in main §VII-E: the evaluation of N as trained, the comparisons against the intermediate pairs and against two copies of SP-PPO-0, and the concentration of the extra loss of N.
- The role-selection experiments (D7).

## D3. Registered endpoints not reported in the first revision

H2 and the co-primary endpoint of the curriculum experiment (Addendum A2) are reported in Supplementary §11.

- H2: the VP-margin deficits are +12.4, +15.1, and +8.5 at stages 1 to 3. Because the design is balanced, the fixed-effect monotone contrast of the registered mixed-effects model equals the contrast of the run means: -3.84 (SE 2.42, t = -1.59, 24 degrees of freedom), one-sided p = 0.94. H2 is not supported. Script: `analysis/h2_reanalysis/analyze.py`.
- Co-primary endpoint: the median of the non-selectors' Xi_total is zero at all stages. The means on the win-share scale are +0.0270 (SE 0.0069), +0.0123 (0.0051), and +0.0113 (0.0030), which decrease rather than increase. The state banks of stages 1 and 2 do not record the source game of each state, so the preregistered test over source games cannot be computed, and its direction and the reason are reported instead. Script: `analysis/paper_numbers/compute.py`.

## D4. Rank table

The rank table of the first revision ordered players by final VP alone, so in games decided by the tie-break the probability of first place differed from the win rate. It also averaged the VP gap only over games in which the player trailed in VP. The rank table of the second revision (Supplementary Table S18) places the winners first (after the tie-break, with complete ties sharing first place), orders the other players by VP, averages the VP gap over every game the player did not win, and counts identical games once. Script: `analysis/rank_table/analyze.py`.

## D5. Training-condition experiment and lesion

- The training-condition experiment is outside the preregistration. Its protocol (`docs/PROTOCOL_TRAINING_CONDITIONS.md`) was written after the results of the curriculum experiment and the lesion were known, and it was fixed by its hash when training started on 2026-09-29.
- The primary estimand is the joint win rate, with ties counting as wins, as the protocol specifies. A first version of the analysis script used the split win share and was corrected. The two differ by at most 0.002. An additional contrast that the protocol does not name (S minus N evaluated with its training default) uses a separate random-number stream, so the primary intervals keep the protocol's sequence. The upper end of the interval of N minus A is close to zero: +0.001 in the paper's analysis script and -0.002 in the protocol's analysis program, which resamples the same units in a different order. The paper does not interpret N minus A.
- The lesion is reported with the default `d1` on the archived policies, evaluated on 128 new decks. The first revision used `d0`. Each deficit differs by at most 0.002 between the two defaults. The interaction is tested with Welch's t over the independent runs, not with a paired test over seed numbers.

## D6. Unfinished games in the learning curves

- The protocol of the training-condition experiment specifies secondary estimands that the first version of the second revision did not report, among them the learning curves and the mode-wise losses. Before these were analyzed, the programs to run and the hashes of their inputs were recorded (`analysis/protocol_completion/inputs_sha256.json`).
- The specified program (`experiments/training_conditions/analyze_training.py`) stopped on games of the learning curves without a winner. Four of the 150,000 games had reached the safety limit of 20,000 decisions, all in condition R: two `intact` games at 1,507,328 transitions of seed 0 and two `nonselector` games at 3,014,656 transitions of seed 4. The final evaluations have no unfinished game.
- The protocol neither counts such games as losses nor drops them. The program was left unchanged, and a copy that differs in three lines (`analysis/protocol_completion/analyze_training_unfinished.py`) computes the curves with the four games as losses (lower bound) and as wins (upper bound). The sequence of random numbers is that of the original program, and the VP margin uses the value recorded at the limit.
- A seed's win rate in each of the two affected cells changes by 2/300. In the means over five seeds, the two versions differ only at these two checkpoints, by 0.001 (Supplementary §14). Supplementary Fig. S5 shows the lower bound. The final evaluations and the mode-wise losses are the same in both versions.

## Training-code correction after all runs

A rollout stores 2,048 transitions per environment. When the last stored transition was the action that ended the game, the loop stopped before the step that records the terminal rewards. The other two players then kept a reward of 0 on their last transition, and the game was missing from the training log. The rewards were wrong only in self-play training. From the episode lengths in the training logs we estimate that at most about 1 in 2,048 training games was affected, 8 to 19 games per run. The correction (`docs/rollout_boundary_fix.patch`, 2026-09-30) was made after all runs, which were not repeated. Rollouts that do not end on a game's last action are unchanged.

## Engine correction after most runs

The Colonist of an occupied University was placed on the unused second space of a newly built Large Violet Building (fixed in commit `47c384e`, 2026-08-07). A replay of the same decks and seatings with the engine before and after the fix (`analysis/university_fix/`) changed the winner in at most 7 of 996 games and no win rate by more than 0.006. The affected runs were not repeated.

## D7. E4 in the main paper and the role-selection analyses (2026-10-01, before the new results)

- Before seeing any result, it had been decided on 2026-09-30, in a note of the working repository committed before the results, that E4 would be reported only in the Supplementary Material and that no endpoint would be added to the E4 data and no default-action version would be computed for it. On 2026-10-01 the central question of the manuscript became when and how much the opportunities given to the other players change the selector's role selection, and whether trained policies respond to that difference. Both decisions were changed.
- What had been seen: the prespecified endpoints of E4 (Adv_S, Adv_A, Sel and their contrasts). The new endpoints, the D version on the E4 bank, the confirmatory bank, the RS learners, the rollout-based selectors, and the evaluation against intermediate opponents did not exist when this was recorded. The values `picks_best_by_win_*` of `roles.json` had been computed and are not used as endpoints.
- The new analyses and experiments were specified in `docs/PROTOCOL_ROLE_SELECTION.md` and fixed by a commit and its SHA-256 before they were run. The new values on the E4 bank are labeled exploratory, and the confirmatory hypotheses (H1 to H3 of that protocol) apply only to the new confirmatory bank. The manuscript states the move of E4 into the main paper in Table IV and in Supplementary §18.

## D8. Execution record of the role-selection experiments (2026-10-01, not a deviation)

Changes in execution that do not change the results:
- Shared weights: the computation of the versions (`run_branch.py`), the match evaluations (`eval_matches.py`), and the rollout-based selectors first loaded the PPO weights in every worker, and with about 100 processes running at once the rollouts became three to six times slower (contention for the CPU caches). The parent process now loads the weights once and shares them by fork. The corrected program reproduced the 47 role values and state hashes of check C1 rollout by rollout, and the computation was restarted from the beginning, discarding the rows that the first run had finished.
- Workers: the computation on the confirmatory bank started with 36 workers and, after the exploratory bank was finished, continued with 60 workers, keeping the rows already completed.
- Throughput pilot of RS: the measurement of the throughput started against SP-PPO-0 before the measurement of the baseline win rate (0 of 300) had finished. The rule of the baseline win rate set the opponents to AVA, so this measurement was stopped by its PID and the throughput was measured again in the actual training setting, against AVA (`experiments/role_selection/rs_training/PILOT.json`).
- Evaluation of RS: learners were evaluated as soon as their training finished. The evaluation program skips existing result files, so every learner was evaluated on the same decks with the same program.
- Re-running the bank analyses: after the selections of the RS learners were recorded, `analyze.py` was run again on both banks. Each group has its own stream of random numbers, so every value of the existing groups was the same as before (checked by comparison).

## D9. Two exploratory contrasts added after an external review (2026-10-01, after the results)

- An external review asked for a direct contrast of whether the extra loss of the no-AOE policies is larger in the reversal states than in the other states, and for a figure of how the order of N, O, and R changes with the opponent. The definitions were written down before the computation, but their components (the extra loss in each set of states, the win rate of each group) had already been seen, so both values are exploratory.
- Computation 1: `experiments/role_selection/role_choice/analyze_extra.py` writes `experiments/role_selection/role_choice/results/analysis/extra_rev_minus_non.json`. With the bootstrap replicates of `analyze.py` (20,000, seed 20261011), it computes the 95% percentile interval of [extra loss in the reversal states] − [extra loss in the other states] (no p-value). It first reproduces the 12 component values of `confirm.json` (point estimates and intervals), with difference 0.
- Computation 2: `experiments/role_selection/champion_contrasts.py` writes `experiments/role_selection/opponent_ladder/champion_contrasts.json`. On the existing evaluation of the training-condition experiment against two copies of SP-PPO-0 (`results/training_conditions/eval_champion`, 128 decks, 768 games), it computes S − A, S − N, N − O, and N − R with the bootstrap of the intermediate opponents (multinomial deck weights, seeds resampled within each group, 20,000 replicates, seed 20261014). The point estimates of the group win rates equal those of Supplementary Table S22.
- Results: no-AOE (curriculum) − standard, reversal minus other states, 0.022 [0.010, 0.035]; A − S 0.017 [0.006, 0.029]; N − S (default reversals) 0.006 [−0.008, 0.019]. Against two copies of SP-PPO-0: N − O +0.026 [+0.016, +0.037], N − R +0.015 [+0.002, +0.028] (all three conditions win at most 0.03 of their games).

## Evaluation decks

The evaluations of the first revision use the deck seeds 0 to 165. The evaluations added in the second revision use the decks fixed in their protocols: 20261000 to 20261127 for the training-condition experiment and the lesion, 20266000 to 20266165 for the RS learners and the intermediate opponents, and 20268000 to 20268099 for the rollout-based selectors. For this reason SP-PPO-0 wins 0.884 of its games against two AVAs in Supplementary Table S31 and 0.902 in Supplementary Table S18.
