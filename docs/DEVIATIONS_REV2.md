# Deviations from the preregistration in the second revision

The preregistration (`docs/PREREGISTRATION.md`) and its addendum (`docs/PREREGISTRATION_ADDENDUM.md`) are locked. Addendum A7 records the deviations of the first revision. This file lists the changes of the second revision, which Supplementary §13 summarizes.

## D1. Intervals of deterministic matches

The protocol computes Wilson intervals over all games. When an agent plays two copies of a deterministic agent (greedy PPO, AVA without exploration, BC), the two seatings that swap the copies produce the same game, so 996 games contain 498 distinct ones, and an interval over all games is about sqrt(2) times too narrow. The second revision computes the intervals over distinct games. Matches with Random or MCTS have no duplicate games and do not change. No decision against a preregistered threshold changes. For example, the best responses win 0.649 [0.606, 0.689] and 0.629 [0.585, 0.670] over 498 distinct games, against [0.618, 0.678] and [0.598, 0.658] over 996 games.

## D2. Analyses added after the results

The first revision described every confirmatory endpoint as registered before the results. The following analyses were not preregistered, and the second revision reports them as exploratory (Table IV of the main paper).

- The dependence of the exercised value on the in-phase policy with SP-PPO-0 as the reference policy (main §VII-B). The registered reference policy is the greedy AVA.
- The deficit of the curriculum experiment on the win-rate scale.
- The lesion and its controls, and the training-condition experiment (main §VII-C).

## D3. Registered endpoints not reported in the first revision

H2 and the co-primary endpoint of the curriculum experiment (Addendum A2) are reported in the registered form in Supplementary §10.

- H2: the VP-margin deficits are +12.4, +15.1, and +8.5 at stages 1 to 3. Because the design is balanced, the fixed-effect monotone contrast of the registered mixed-effects model equals the contrast of the run means: -3.84 (SE 2.42, t = -1.59, 24 degrees of freedom), one-sided p = 0.94. H2 is not supported. Script: `analysis/h2_reanalysis/analyze.py`.
- Co-primary endpoint: the median of the non-selectors' Xi_total is zero at all stages. The means on the win-share scale are +0.0270 (SE 0.0069), +0.0123 (0.0051), and +0.0113 (0.0030), which decrease rather than increase. The state banks of stages 1 and 2 do not record the source game of each state, so the registered test over source games cannot be computed. Script: `analysis/paper_numbers/compute.py`.

## D4. Rank table

The rank table of the first revision ordered players by final VP alone, so in games decided by the tie-break the probability of first place differed from the win rate. It also averaged the VP gap only over games in which the player trailed in VP. Table VI of the second revision places the winners first (after the tie-break, with complete ties sharing first place), orders the other players by VP, averages the VP gap over every game the player did not win, and counts identical games once. Script: `analysis/rank_table/analyze.py`.

## D5. Training-condition experiment and lesion

- The training-condition experiment is outside the preregistration. Its protocol (`docs/PROTOCOL_TRAINING_CONDITIONS.md`) was written after the results of the curriculum experiment and the lesion were known, and it was fixed by its hash when training started on 2026-09-29.
- The primary estimand is the joint win rate, with ties counting as wins, as the protocol specifies. A first version of the analysis script used the split win share and was corrected. The two differ by at most 0.002. An additional contrast that the protocol does not name (S minus N evaluated with its training default) uses a separate random-number stream, so the primary intervals keep the protocol's sequence.
- The lesion is reported with the default `d1` on the archived policies, evaluated on 128 new decks. The first revision used `d0`. Each deficit differs by at most 0.002 between the two defaults. The interaction is tested with Welch's t over the independent runs, not with a paired test over seed numbers.

## Training-code correction after all runs

A rollout stores 2,048 transitions per environment. When the last stored transition was the action that ended the game, the loop stopped before the step that records the terminal rewards. The other two players then kept a reward of 0 on their last transition, and the game was missing from the training log. The rewards were wrong only in self-play training. From the episode lengths in the training logs we estimate that at most about 1 in 2,048 training games was affected, 8 to 19 games per run. The correction (`docs/rollout_boundary_fix.patch`, 2026-09-30) was made after all runs, which were not repeated. Rollouts that do not end on a game's last action are unchanged.

## Engine correction after most runs

The Colonist of an occupied University was placed on the unused second space of a newly built Large Violet Building (fixed in commit `47c384e`, 2026-08-07). A replay of the same decks and seatings with the engine before and after the fix (`analysis/university_fix/`) changed the winner in at most 7 of 996 games and no win rate by more than 0.006. The affected runs were not repeated.
