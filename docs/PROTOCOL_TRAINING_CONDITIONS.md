# Protocol: the training-condition experiment and the other measurements of the follow-up study (main §VII-C, Supplementary §10 and §13)

This is an English translation of the protocol of the follow-up study. The original, in Korean, is `docs/original/PROTOCOL.ko.md`. It was written on 2026-09-29 before any result of this study was seen, and its SHA-256 at the start of training (2026-09-29 16:32 KST) was `21893ff1451a130bef4f6b544157c48530244e6ce30008ac5a9a9ae8dd78c357`, which every training run records in `results/training_conditions/train/*/run.json`. ## Questions and measurements

The third goal of the study is to show experimentally how the AOE affects learning. No single experiment answers this, so the protocol divides the question as follows. No positive result is assumed. No directional hypothesis is registered, and every contrast is reported with an interval.

| ID | Question | Measurement | New computation | Reported in |
|---|---|---|---|---|
| Q-M | Under fixed trained policies, how much does a shared phase change the final result of each player? | E2 | new evaluation | Supplementary §13 |
| Q-C | Does a policy trained in the standard game select roles in a way that reflects the opportunities its selection gives the other players? | E4 | new evaluation | Supplementary §13 |
| Q-R | How much does the performance of a trained policy depend on its decisions in phases selected by other players, compared with its decisions in its own phases? | E3 evaluation | new evaluation | Supplementary §10 and §13 |
| Q-T | Within the same standard rules, how does the learned policy change when the decisions in phases selected by other players are removed during training, compared with the selector-only environment, which changes the rules, and with random replacement? | E3 training | new training | main §VII-C, Supplementary §10 |
| Q-D | When during training do the difference in performance between the two training arms and the dependence on decisions in other players' phases appear? | E1, E3 curves | reanalysis, new evaluation | Supplementary §13 |

Q-M and Q-C are measurements of fixed policies. Q-T and Q-D are interventions in and observations of the learning process. The two kinds of evidence are not substituted for each other. The script `experiments/training_conditions/run_all.sh` runs E3, and `run_other_estimands.sh` runs E1, E2, E4, and the analyses of the learning curves.

The study is a follow-up study, not an external preregistration. It was designed after the results of the curriculum experiment and of the lesion were known. Deviations were recorded separately and are listed at the end.

## Question of E3

Within the standard rules, how does the learned policy change when the decisions made in phases selected by other players are removed during training? How does this compare with the AOE ablation, which changes the rules, and with removing decisions at random? No direction was predicted, and every contrast is reported with an interval.

## Definitions

- Selector: the player who selected the role of the phase. Non-selectors: the other two players.
- Default action `d1` (used in this experiment): Pass if Pass is legal. In the Mayor Phase, the player's placement recorded just before the role selection is restored kind by kind, and the remaining Colonists are placed on the lowest legal index. Otherwise the lowest legal index. Implementation: `common.default_preserving`.
- Default action `d0` (used by the earlier lesion): Pass if legal, otherwise the lowest legal index. Implementation: `common.default_lowest`.
- Reason for `d1`: at the start of a player's Mayor turn, the engine collects all of its Colonists. `d0` would place them again in index order and change the existing production, which is an intervention beyond not exercising the decision. `d1` keeps the existing placement and places only the new Colonists by a fixed rule. Results with both defaults are reported.
- Outcomes: the joint win indicator `I` (ties count as wins), the split win share `I/|W|`, and the final VP. The training reward is `r = 2I - 1`. The winner set `W` is decided by the lexicographic comparison of (VP, Doubloons + Goods).
- Archived policies: `results/rerun_20260804/{std,abl}_sp_full_s{0..4}/checkpoints/ckpt_final.pt`. PPO acts greedily in every evaluation and measurement. AVA opponents act greedily, and epsilon-AVA uses epsilon = 0.1.
- Uncertainty: 20,000 bootstrap replicates, RNG seed 20261001, 95% percentile intervals. A non-significant result is not read as equivalence, and the fact that only one of two intervals excludes zero is not read as a difference between them.

## E1: reanalysis of the archived learning curves (no new games)

- Data: `results/rerun_20260804/{std,abl}_sp_full_s{0..4}/retro_vs_ava/step_*/games_*.jsonl`, the records of ten checkpoints of each run (507,904 to 5,013,504 transitions), each evaluated in the standard game against two greedy AVAs. Each checkpoint has 50 decks x 6 seatings = 300 games, and all checkpoints and runs use the same decks (seeds 0 to 49).
- Estimands: the mean joint win rate of each training arm at each checkpoint, and the difference between the arms (standard minus selector-only).
- Unit of analysis: training seeds are resampled independently within each arm, and decks are resampled jointly for all checkpoints and arms.
- Limits: most intermediate checkpoint files were deleted, so no new measure can be computed. The curves were recorded with policies trained on the engine before the University correction (`47c384e`) and evaluated with that engine.

## E2: phase contrasts from saved states

### State bank

- 126 games of the standard three-player game are played, with deck seed `20263000 + g` (g = 0..125).
- Even g: three archived standard policies play greedily, with seeds `(g/2) mod 5`, `(g/2 + 1) mod 5`, and `(g/2 + 2) mod 5` in seat order. Odd g: three epsilon-AVAs play, with agent seed `deck_seed x 10 + seat`.
- Every state just before a role selection is a candidate. 14 states are drawn from each of the 36 cells of profile (2) x role (6) x round tercile (3), 504 in total. The terciles are set by the round distribution of the candidates of each profile. At most 8 states are drawn from one game. The sampling RNG seed is 20263999. If a cell cannot be filled, the run stops and the event is recorded as a deviation.
- The complete environment of each selected state is saved with pickle, and the SHA-256 of a normalized serialization of the engine state is recorded in the index. The games are replayed twice to check that the metadata and the hashes agree.
- Random policies are not used to collect states. This bank is a different sample from the archived bank of 504 states, so the two measurements are not merged.

### Branches and policies

From the same saved state, the recorded role is selected and one phase is played. There are four branches.

| Branch | Rules of the phase | Decisions of the non-selectors |
|---|---|---|
| S | standard | in-phase policy |
| A | selector-only (the engine class is swapped before the role selection and restored after the phase) | none |
| D1 | standard | default action `d1` |
| D0 | standard | default action `d0` |

After the phase, every branch returns to the standard rules, and all three players continue to the end of the game with the reference policy. Each branch plays the phase once, and K = 48 continuations are run from the resulting state. The hidden order of the Plantation supply is reshuffled by seed in each rollout. The random seed of state i is `20264000 + i`, shared by the branches and the reference policies.

There are six reference policies: epsilon-AVA and the archived standard PPO policies of seeds 0 to 4 (greedy). In each measurement the in-phase policy is the reference policy. The reference policy also makes the selector's decisions in the phase.

### Estimands and analysis

- Contrasts: `total = S - A`, `choice = S - D1`, `residual = D1 - A`. `choice(d0) = S - D0` is a sensitivity analysis.
- Primary estimand: the mean over the 504 states of the contrast averaged over the two non-selectors, on the VP, `I`, and `h` scales. The value under epsilon-AVA and the mean over the five PPO references are reported separately. It is a mean over a sample balanced by role, not a mean weighted by the role frequencies of natural games.
- Secondary estimands: the mean by role, the mean by collection profile, the selector's contrasts, the value of each PPO seed, the direct difference PPO mean minus epsilon-AVA, and the median of the single observations.
- Unit of analysis: source games (126) are resampled. For the PPO mean, the five reference seeds are also resampled independently.
- Consistency checks: the Craftsman `choice` must be exactly 0 in every state and on every scale, and the S branch run twice with the same seed must give identical results. If any check fails, the aggregation stops.

## E4: do role selections reflect the other players' participation?

- The 504 states of E2 are used. In each state, the S and A branches are run for **every legal role** phi, and the selector i's values `m_i(S|phi)` and `m_i(A|phi)` are estimated from K = 48 continuations. The reference policies are the archived standard PPO policies of seeds 0 to 4. The seed rule is that of E2.
- Selector contrast: `Xi_i(phi) = m_i(S|phi) - m_i(A|phi)`.
- Evaluated policies mu: the 5 standard PPO policies, the 5 selector-only PPO policies, and greedy AVA. The role `phi_mu(s)` that each policy selects in each saved state is recorded (one call of the policy on the saved state).
- Estimands (by scale, averaged over states):
  - `Adv_S(mu) = E[m_i(S|phi_mu) - mean_phi m_i(S|phi)]`: the advantage of the selection judged by the standard phase.
  - `Adv_A(mu) = E[m_i(A|phi_mu) - mean_phi m_i(A|phi)]`: the advantage judged by the selector-only phase.
  - `Sel(mu) = Adv_S(mu) - Adv_A(mu) = E[Xi_i(phi_mu) - mean_phi Xi_i(phi)]`.
  The baseline is the uniform mean over the legal roles, so all three values of a uniformly random selection are zero by definition.
- Main contrasts: `Adv_S(standard) - Adv_S(selector-only)` and `Sel(standard) - Sel(selector-only)`, using the mean of each group of policies and the mean over the five reference policies.
- Unit of analysis: source games are resampled, the seeds of the evaluated policies are resampled independently within each group, and the reference seeds are resampled.
- Scope of interpretation: the values are conditional on the continuations of the reference policy. They are on-policy values only when a standard policy is evaluated with the reference of its own seed. `Sel > 0` means a tendency to select roles in which the other players' participation is less unfavorable to the selector. Whether this comes from exposure to the AOE during training is judged together with the training contrasts of E3.
- Priority: after E2 and E3. If resources or time run short, the reference policies are reduced to seed 0 and the reduction is recorded as a deviation.

## E3: training conditions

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

## E3: evaluation of the final policies

- Policies: the 25 new policies and the 10 archived ones (5 standard, 5 selector-only).
- Environment: the current standard three-player game. Opponents: two greedy AVAs. The evaluated policy is greedy.
- Decks 20261000 to 20261127 (128 decks), 6 seatings per deck, 768 games per policy and mode.
- Modes: `intact`, `nonselector` (decisions in phases selected by other players are replaced), `own_phase` (decisions in its own phases are replaced), `random_phase` (each phase with probability 2/3). The default is `d1`, and `nonselector` and `random_phase` are also run with `d0`. Role selection is never replaced.
- Second opponent profile: two copies of the archived standard seed-0 policy (SP-PPO-0), on the same decks, `intact` only.

## E3: evaluation of the learning curves

- Each of the 10 checkpoints of the 25 new runs is evaluated against two greedy AVAs on decks 20265000 to 20265049 (50 decks) x 6 seatings, in the modes `intact` and `nonselector (d1)`.

## E3: estimands

- Primary: differences in the `intact` joint win rate between conditions: S - N, S - O, S - R, S - A, N - A, N - O, N - R.
- Secondary: VP margin (own VP minus the mean of the two opponents), the second opponent profile, the loss `L_m = p_intact - p_m` of each mode and its differences between conditions, the learning curves, the training statistics (rounds per game, decisions per game, share of each kind of decision), and the differences between the new S and A policies and the archived standard and selector-only policies.
- Unit of analysis: training seeds are resampled within each condition, and decks are resampled jointly for all conditions and modes. The modes of one policy stay paired. The limit of five seeds per condition is stated.
- Multiple comparisons: the seven primary contrasts are reported as intervals without marks of significance.

## Pilot, stopping, and resources

- Training pilot: seed 90, 49,152 transitions per condition, used to check speed and the log format and not analyzed. About 37 to 39 seconds per update on 2 CPU threads (about 3.2 hours per run). Condition O was added after the pilot and uses the same code path.
- Pilot of the evaluations and measurements: a few states and games with seeds different from the main sample (decks from 20269000) check legality, determinism, the record format, and the cost. They are not merged into the main analysis.
- Each game and rollout has a safety limit of 20,000 decisions. A game that reaches the limit is neither counted as a loss nor dropped. The number of such games is disclosed, and the treatment of the affected estimates is recorded as a deviation. Four of the 150,000 games of the learning curves reached the limit (last entry below). No game of the final evaluations and no rollout of E2, E2b, or E4 reached it.
- No seeds, decks, or states are added after seeing the direction or the intervals of a result.
- Failed runs are repeated with the same seed and source, and the repetition is recorded.

## What this protocol does not answer

- Other algorithms, player counts, or training budgets.
- Opponents other than AVA, except the second profile.
- N, O, and R also change the distribution of states and the behavior of the opponents during training, because the opponents in self-play receive the same intervention. A difference between conditions therefore cannot be attributed to the decision opportunity alone.

## Deviations (translated from the log `docs/original/DEVIATIONS.ko.md`)

The entries keep the numbers of the log. Entries 11 and 13 concern the text of an earlier draft of the paper, which was not used, and are not translated.

1. The evaluation program was checked against the earlier lesion evaluation on the first 16 decks of the main sample, with the archived standard and selector-only seed-0 policies. Scores, winners, and decision counts of `intact`, `nonselector (d0)`, and `random_phase (d0)` matched exactly. This check also showed the 96-game win rates of the two policies in `nonselector (d1)` and `own_phase (d1)` before the main evaluation (standard 0.354 and 0.271, selector-only 0.271 and 0.104). The design and the sample were fixed before, and nothing was changed after. The analysis uses the full 128 decks.
2. The turn counter within a phase was excluded from the state hash. `players_taken_action` is a bookkeeping value reset at every role selection, and including it gives different hashes to states that are the same in substance. It was found in the pilot and corrected before the main state bank was built.
3. The state bank has 125 source games. 126 games were played, and states were drawn from 125 of them. All 36 cells were filled with 14 states each.
4. E2b was added (17:16). The reference policies of E2 and E4 are the archived standard policies, which were trained on the engine before the University correction. As a sensitivity check, the S, A, and D1 branches are measured again on the same 504 states with the five new standard policies as reference policies. This was decided after the epsilon-AVA results of E2 were seen and before any PPO-reference result. The estimands and the unit of analysis are those of E2, and the results are reported in the Supplementary Material. The primary result remains E2 with the archived references, as specified.
5. An interim result of E2 was seen (17:36). When the first of the five PPO references (archived standard seed 0) had finished, the consistency checks were run and the summary of that reference was seen. All checks passed (no unfinished rollout, a Craftsman choice contrast of 0, and residuals of 0 in the Settler, Builder, and Trader Phases). The runs and the analysis of the other four references were not changed. The interim values are in `results/training_conditions/analysis/contrasts_partial.json` and are not used in the paper.
6. E4 was started earlier (decided at 19:28). The protocol runs E4 after E2 and E3. Because the threads of E2 were free until training ended, E4 started right after E2 had finished, with 28 workers (78 threads together with the 50 of training). The reference policies were processed in reverse order in a separate folder, and the finished files were hard-linked into `results/training_conditions/role_values/`, where the main pipeline skips references that are already present. When the main pipeline reached E4, the early run was to be stopped by its process ID. The states, seeds, branches, number of continuations, and programs are those of the protocol. No result of E4 existed when this was decided.
7. The analysis of the archived policies was run first (19:10), when their evaluation was complete and before the evaluation of the new policies had started. The values seen were the mean win rates of the archived standard policies: intact 0.901, other-phase 0.338, own-phase 0.343, and random-phase 0.153.
8. The analysis program of E4 was tested with synthetic scores (around 19:26) to check the array operations and the output format. The synthetic data and their output were kept in a temporary folder and not written to `results/`.
9. The 25 new policies were added to the policies evaluated by E4. The protocol names the 5 archived standard policies, the 5 archived selector-only policies, and greedy AVA. The pipeline written at 17:00, when no E4 data existed, includes the new policies, which only adds one policy call per saved state. The main contrast (archived standard minus archived selector-only) is reported as specified, and the results of the new policies are marked as additional analyses. The entry was written at 19:50.
10. The analysis also reports intervals for each single policy, resampling decks. The random-number sequence of the primary analysis is unchanged.
12. E2 finished (21:39) and was analyzed as specified. All consistency checks passed (no unfinished rollout, a Craftsman choice contrast of 0, residuals of 0 in the Settler, Builder, and Trader Phases, and matching state hashes). The analysis specification was not changed after the interim look of entry 5.

Recorded with the paper (`docs/DEVIATIONS_REV2.md`):

- D5: the primary estimand is the joint win rate `I` as specified. A first version of the paper's analysis script used the split win share, and it was corrected to `I`. The two differ by at most 0.002.
- D6: four of the 150,000 games of the learning curves (condition R, two checkpoints) reached the safety limit. The specified program `analyze_training.py` stops on these games, so an otherwise unchanged copy, `analysis/protocol_completion/analyze_training_unfinished.py`, computes the curves with them as losses (lower bound) and as wins (upper bound).
