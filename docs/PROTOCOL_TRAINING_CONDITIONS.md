# Protocol: the training-condition experiment (main §VII-C, Supplementary §10)

This is an English translation of the parts of the protocol that concern the training-condition experiment. The original, in Korean, is `docs/original/PROTOCOL.ko.md`. It was written on 2026-09-29 before any result of this experiment was seen, and its SHA-256 at the start of training (2026-09-29 16:32 KST) was `21893ff1451a130bef4f6b544157c48530244e6ce30008ac5a9a9ae8dd78c357`, which every training run records in `results/training_conditions/train/*/run.json`. The original also specified three other measurements that the paper does not report. They are not translated here.

The experiment is a follow-up study, not an external preregistration. It was designed after the results of the curriculum experiment and of the lesion were known. Deviations were recorded separately and are listed at the end.

## Question

Within the standard rules, how does the learned policy change when the decisions made in phases selected by other players are removed during training? How does this compare with the AOE ablation, which changes the rules, and with removing decisions at random? No direction was predicted, and every contrast is reported with an interval.

## Definitions

- Selector: the player who selected the role of the phase. Non-selectors: the other two players.
- Default action `d1` (used in this experiment): Pass if Pass is legal. In the Mayor Phase, the player's placement recorded just before the role selection is restored kind by kind, and the remaining Colonists are placed on the lowest legal index. Otherwise the lowest legal index. Implementation: `common.default_preserving`.
- Default action `d0` (used by the earlier lesion): Pass if legal, otherwise the lowest legal index. Implementation: `common.default_lowest`.
- Reason for `d1`: at the start of a player's Mayor turn, the engine collects all of its Colonists. `d0` would place them again in index order and change the existing production, which is an intervention beyond not exercising the decision. `d1` keeps the existing placement and places only the new Colonists by a fixed rule. Results with both defaults are reported.
- Outcomes: the joint win indicator `I` (ties count as wins), the split win share `I/|W|`, and the final VP. The training reward is `r = 2I - 1`. The winner set `W` is decided by the lexicographic comparison of (VP, Doubloons + Goods).
- Archived policies: `results/rerun_20260804/{std,abl}_sp_full_s{0..4}/checkpoints/ckpt_final.pt`. PPO acts greedily in every evaluation. AVA acts greedily.
- Uncertainty: 20,000 bootstrap replicates, RNG seed 20261001, 95% percentile intervals. A non-significant result is not read as equivalence, and the fact that only one of two intervals excludes zero is not read as a difference between them.

## Training conditions

All conditions train PPO by self-play with one network shared by the three seats. The network and optimizer settings are the archived defaults (learning rate 3e-4 with linear decay, 2,048 steps x 8 environments, minibatch 512, 10 epochs, gamma 1, lambda 0.95, clip 0.2, entropy 0.01, value 0.5, gradient norm 0.5). Each run stores 5,013,504 transitions (306 updates).

| Condition | Rules | Intervention during training |
|---|---|---|
| standard (S) | standard | none |
| selector-only (A) | AOE ablation | none |
| nonselector-default (N) | standard | every player's decisions in phases selected by another player are replaced by `d1` |
| ownphase-default (O) | standard | every player's decisions in phases it selected itself are replaced by `d1` |
| random-phase (R) | standard | for each player and phase, with probability 2/3, that player's decisions in the phase are replaced by `d1` |

- A replaced decision is carried out in the game but is not stored for learning and does not count toward the budget. Role selection is never replaced.
- Seeds 0 to 4 for each condition, 25 runs in total. Runs with the same seed in different conditions are not treated as pairs.
- N and O contrast the kind of decision (in a phase selected by another player or by oneself), and R is a random control that ignores the kind. A condition that replaces both kinds is not run, because no Building, Plantation, or sale would ever happen and the game might never end.
- Because replaced decisions are not counted, the conditions play different numbers of games within the same budget. The training log records the cumulative number of games, and both transitions and games are reported.
- A checkpoint is saved about every 500,000 transitions (10 per run and a final one).
- S and A are trained again because (1) the archived policies were trained before the University correction of the engine, (2) most of their intermediate checkpoints were deleted, and (3) all conditions should use the same code, device, and log format.
- The probability 2/3 is the nominal share of the phases of a round that another player selects in the three-player game. It does not match the number of replaced decisions or their effect. The actual numbers of stored and replaced decisions are reported.
- In N, the Craftsman production, the distribution of Colonists in the Mayor Phase, and the compulsory loading of the Captain Phase still happen under the standard rules. N removes the exercise of decisions, not the inflow of resources.
- Device: CPU, 2 threads per run. No evaluation during training.

## Evaluation of the final policies

- Policies: the 25 new policies and the 10 archived ones (5 standard, 5 selector-only).
- Environment: the current standard three-player game. Opponents: two greedy AVAs. The evaluated policy is greedy.
- Decks 20261000 to 20261127 (128 decks), 6 seatings per deck, 768 games per policy and mode.
- Modes: `intact`, `nonselector` (decisions in phases selected by other players are replaced), `own_phase` (decisions in its own phases are replaced), `random_phase` (each phase with probability 2/3). The default is `d1`, and `nonselector` and `random_phase` are also run with `d0`. Role selection is never replaced.
- Second opponent profile: two copies of the archived standard seed-0 policy (SP-PPO-0), on the same decks, `intact` only.

## Estimands

- Primary: differences in the `intact` joint win rate between conditions: S - N, S - O, S - R, S - A, N - A, N - O, N - R.
- Secondary: VP margin (own VP minus the mean of the two opponents), the second opponent profile, the loss `L_m = p_intact - p_m` of each mode and its differences between conditions, and the training statistics (rounds per game, decisions per game, share of each kind of decision).
- Unit of analysis: training seeds are resampled within each condition, and decks are resampled jointly for all conditions and modes. The modes of one policy stay paired. The limit of five seeds per condition is stated.
- Multiple comparisons: the seven primary contrasts are reported as intervals without marks of significance.

## Pilot, stopping, and resources

- Training pilot: seed 90, 49,152 transitions per condition, used to check speed and the log format and not analyzed. About 37 to 39 seconds per update on 2 CPU threads (about 3.2 hours per run).
- Each game and rollout has a safety limit of 20,000 decisions. A game that reaches the limit is neither counted as a loss nor dropped, and the number of such games is disclosed. No game reached it.
- No seeds, decks, or states are added after seeing the direction or the intervals of a result.
- Failed runs are repeated with the same seed and source, and the repetition is recorded.

## What this protocol does not answer

- Other algorithms, player counts, or training budgets.
- Opponents other than AVA, except the second profile.
- N, O, and R also change the distribution of states and the behavior of the opponents during training, because the opponents in self-play receive the same intervention. A difference between conditions therefore cannot be attributed to the decision opportunity alone.

## Deviations (translated from the log)

1. The evaluation program was checked against the earlier lesion evaluation on the first 16 decks of the main sample, with the archived standard and selector-only seed-0 policies. Scores, winners, and decision counts of `intact`, `nonselector (d0)`, and `random_phase (d0)` matched exactly. This check also showed the 96-game win rates of the two policies in `nonselector (d1)` and `own_phase (d1)` before the main evaluation. The design and the sample were fixed before, and nothing was changed after. The analysis uses the full 128 decks.
2. The analysis of the archived policies was run first, when their evaluation was complete and before the new policies were evaluated.
3. The analysis also reports intervals for each single policy, resampling decks. The random-number sequence of the primary analysis is unchanged.
4. Recorded with the paper (`docs/DEVIATIONS_REV2.md`, D5): the primary estimand is the joint win rate `I` as specified. A first version of the paper's analysis script used the split win share, and it was corrected to `I`. The two differ by at most 0.002.
