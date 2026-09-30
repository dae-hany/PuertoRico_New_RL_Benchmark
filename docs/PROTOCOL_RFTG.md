# Protocol: decision replacement during training in Race for the Galaxy (Supplementary §12)

This is an English translation of the protocol and of its deviation log. The originals, in Korean, are `docs/original/PROTOCOL_RFTG.ko.md` and `docs/original/DEVIATIONS_RFTG.ko.md`. The protocol was written on 2026-09-29 at 19:50 KST, after a pilot and before any result of the main runs, and its SHA-256 at the start of the main runs was `ddd158546346cdd7c14c6e6e780e067ec2d4678692b02d4a5315ecf0f741e2ea`. It is a follow-up study, designed with the results of the Puerto Rico experiments known, and not an external preregistration.

## Purpose

Reviewer 2 noted that all experiments used a single game. This experiment carries out an intervention during training in a second game with shared phases. The question is: in another game with shared phases, how does the performance of the learned AI change when the decisions in phases selected by the opponent are removed during training, compared with removing the decisions in the player's own phases or removing decisions at random? No direction was predicted, and every contrast is reported with an interval.

## Game and learner

- Engine: `bnordli/rftg`, commit `eedc94a6ae2b5b582d7989d9df74b6d4fd881d47`. Base game, two players (not the advanced variant), no expansions or promotional cards.
- Learner: the AI included in the engine. It has an evaluation network and a role-prediction network, and after every game the engine's training procedure (`perform_training`) updates both. It is not PPO.
- Initialization: the programs are built with a data folder that holds no network files. The engine then creates new networks and runs its own initial training (`initial_training`, 5,000 games). The random initial weights are set by `srand(seed)`.
- Learning rates are the engine's defaults (evaluation network 0.0001, role network 0.0005).
- The sources of the engine and the AI are not modified. Only the build copy of `ai.c` receives accessor functions for its networks (`build.py`). The interventions are made in `rftg_lab.c`, which wraps the decision function of the AI.

## Intervention

The intervention applies to ordinary card placements in the Develop and Settle Phases. The AI makes its choice first, and when a replacement applies, the choice is changed to "place nothing". The AI's internal search is not changed.

| Condition | Number | Placements replaced |
|---|---|---|
| standard | 0 | none |
| other-phase replacement | 1 | placements in phases the player did not select (selected only by the opponent) |
| own-phase replacement | 2 | placements in phases the player selected (including phases both players selected) |
| random-phase replacement | 3 | each placement request with probability 1/2 (a random number keyed by run, game, round, phase, and player) |

During training the intervention applies to both players. During evaluation it applies only to the evaluated player.

## Training

- 4 conditions x 8 seeds (k = 0 to 7) = 32 runs, with seed `20266000 + 100 x condition + k`.
- 25,000 training games per run. The network released with the engine records 30,000 training games, of which 5,000 are initial training, so the same scale was chosen.
- The networks are saved every 2,500 games (10 per run).
- Training games use the engine's default limit of 30 rounds. A game that reaches the limit is trained on its score at that point, and the share of such games is recorded.

## Evaluation

- Opponent: the AI with the network released with the engine (fixed weights, learning rate 0).
- Evaluated player: the AI with the learned network (fixed weights). The networks are swapped at every call of the decision function so that the two players use different networks, and the AI's evaluation cache is cleared at each swap.
- Final evaluation: seeds 20267000 to 20267127 (128) x 2 seats, in the modes intact, other-phase, own-phase, and random-phase replacement. 1,024 games per run.
- Learning curves: the 10 saved networks on seeds 20268000 to 20268063 (64) x 2 seats, intact only.
- Baseline: the same final evaluation with the released network as the evaluated player.
- Evaluation games have a limit of 100 rounds. The winner of a game that reaches the limit is unknown, and the win rate is reported as the range of its possible values. The limit is not raised afterwards.
- Each game runs in a child process, so every game starts from the same program state.

## Estimands and analysis

- Primary: the intact win rate, its mean per condition, and the differences standard - other, standard - own, standard - random, other - own, and other - random.
- Secondary: the win rate and loss of each mode, learning curves, training statistics (rounds, share of games reaching the limit, placement requests and replacements), and the results of the released network.
- Unit of analysis: training seeds are resampled within each condition, and evaluation seeds are resampled jointly for all conditions and modes. 20,000 bootstrap replicates, RNG seed 20261001, 95% percentile intervals. With unfinished games, the outer interval runs from the 2.5th percentile of the lower bound to the 97.5th percentile of the upper bound.
- No seeds, games, or evaluation seeds are added after seeing the results.

## Validation and pilot

- Validation (done): with the released network for both players, 32 games (seeds 20262000 to 20262007, 2 seats, modes intact and other-phase) matched an earlier record in scores, tie-break values, winners, rounds, and ending, and the hash of the network matched.
- Pilot (done, not analyzed): standard condition, seed 90, 1,000 games in 91 seconds. The networks after 250 and 1,000 games were evaluated on seeds 202609400 to 202609447. The win rates over naturally finished games were 0.059 (85 games) and 0.100 (90 games), and 11 and 6 of 96 games reached the 100-round limit.

## Resources

One thread per run, about 40 to 60 minutes per run, at most 10 runs at a time, no GPU.

## What this protocol does not answer

- There is one learning algorithm (the engine's AI) and one card game of the same family (phase selection) as Puerto Rico.
- The AI's internal search assumes the rules without replacement, so learning under a replacement condition happens where the transitions assumed by the search differ from the real ones.
- Only placements in Develop and Settle are replaced. Decisions in Explore, Consume, and Produce are not.
- The training conditions also change the length of the games and the distribution of states.

## Deviations (translated from the log)

1. Pilot of the replacement conditions (19:55, not analyzed): conditions 1, 2, and 3 were run with seed 90 for 200 games each to check the program. In condition 1, no placement in the player's own phases was replaced, and every placement request in the opponent's phases was replaced (about 1,280 per 100 games, of which about 300 changed the AI's choice). In condition 2, every placement request in the player's own phases was replaced (about 4,700 per 100 games, of which about 4,200 changed the choice), and 5 to 12 of 100 games finished naturally. In condition 3, about half of the requests were replaced. The protocol was not changed. The pilot shows that replacing the player's own phases changes far more placements than replacing the opponent's phases, so the actual numbers of replacements are reported with the comparison.
2. Main runs (started 19:59) with 10 runs at a time. The hashes of the programs and sources are in `results/rftg/source_sha256.txt`. The load average of the server was about 75 just before the start.
