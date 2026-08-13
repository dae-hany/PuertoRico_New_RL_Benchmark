# Puerto Rico: an RL Benchmark with Action Opportunity Externality

Code, environment, and result provenance for the ToG submission
*"Puerto Rico: A Reinforcement Learning Benchmark with Action Opportunity
Externality"* (major revision). This repository is anonymized for review.

The three-player board game Puerto Rico has a structural property we call the
**action opportunity externality (AOE)**: the player who selects a role gives
*every* player the corresponding action opportunity. The repository provides
the environment (standard and AOE-ablation modes, plus a three-stage
curriculum), the agents, the preregistered experiment scripts, and the result
files behind every number in the paper.

## Where to find what

| You want | Go to |
|---|---|
| The environment / engine | `env/` (`engine.py`, `pr_env.py`, `aoe_ablation_*.py`, `wrappers.py`) |
| Agents (PPO, MCTS, heuristic AVA, BC, Random) | `agents/` |
| The Ξ (externality) estimator | `xi_measure.py` + `utils/rsaa/` |
| Preregistration (protocol locked before runs) | `PREREGISTRATION.md`, `PREREGISTRATION_ADDENDUM.md` |
| Every result-affecting code change vs. the original submission | `CHANGES.md` |
| Result files behind each paper number | `results/` — map below |
| Regenerate the paper's tables/figures from results | `make_paper_tables.py`, `make_paper_figures.py` |
| Tests (70, incl. bit-identical replay fingerprint) | `tests/` |

## Setup

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python -m pytest tests/ -q        # 70 tests
```

Python ≥ 3.12. A GPU is only needed to retrain policies; evaluation and the
Ξ estimator run on CPU.

## The environment in one paragraph

`env/pr_env.py` exposes the 3-player game as a PettingZoo AEC environment:
293-dim observation (74 global + 3×73 per-player), 200-dim discrete action
space with a phase-conditional legality mask. `--env_mode aoe_ablation`
selects the within-phase AOE ablation (only the role selector acts in each
phase; everything else identical). `--curriculum_stage {1,2,3}` selects the
difficulty ladder used in the curriculum × AOE factorial (stage 3 = full
game). Observations are egocentric (self-first block rotation);
`--obs_mode self_only` zeroes the opponent blocks (observation-masking study).

## Evaluation protocol v2

Every published number uses one protocol:

```
--rotate_seats --paired_decks --eval_greedy --game_log
```

six seat permutations per match, the same deck replayed across the six,
greedy action selection, tie = win for all tied players, Wilson 95% CIs,
per-agent aggregation; 996 games standard, 300 when MCTS is involved.
The designated **PPO champion** is the final checkpoint of standard self-play
seed 0 (`results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt`),
fixed in the preregistration before any result was viewed.

Example — the champion vs. the benchmark planner and the heuristic:

```bash
venv/bin/python evaluate.py --agents ppo mcts ava \
  --checkpoint results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt \
  --mcts_sims 200 --mcts_depth 100 \
  --rotate_seats --paired_decks --eval_greedy --game_log \
  --n_games 300 --seed 0 --out_dir /tmp/demo
```

## Paper claim → command → result files

| Paper item | Produced by | Result files |
|---|---|---|
| §VII-A Ξ exists (+0.51 VP/phase; Fig. 1a per-role split) | `xi_measure.py` (design: addendum A3) | `results/xi_full_official/xi_stage3_*.json` |
| §VII-B reference/strength ladders (Fig. 2a,b) | `run_xi_ladder_rev4.sh`, `run_xi_rev4_*.sh` (design: A3-S rev4) | `results/xi_ladder_rev4/` (rev2 kept in `results/xi_ladder_v2/`) |
| §VII-C curriculum × AOE (Table III) | `run_e2_curriculum.sh`, `run_e2_evals.sh` | `results/rerun_20260804/e2_{std,abl}_stage{1,2}_s*/eval_common_ava/`, `.../{std,abl}_sp_full_s*/eval_common_ava/` |
| §VII-C policy lesion (0.914 → 0.330; Fig. 1b) | `evaluate.py --lesion ...` | `results/rerun_20260804/lesion_study/` |
| §VII-C process metrics & archetypes | `analyze_process.py`, `analyze_outcomes.py` on the game logs | `results/outcome_analysis.json` + `games_*.jsonl` under the source dirs |
| §VII-D ablation-environment anchors (0.994 / 0.650) | `run_ablation_anchors.sh`, `finalize_ablation_anchors.sh` | `results/rerun_20260804/ablation_anchors/` |
| §VII-E league generations | `run_e5_league.sh`, `run_e5_league_gen23.sh` | league rows inside `final_matrix/` |
| §VII-E cross-play study (Supp. S11–S12; 36 matchups) | `run_final_matrix.sh`, `run_matrix_finalize.sh` | `results/rerun_20260804/final_matrix/` (+ `ratings.json`) |
| §VII-F MCTS budget sweep & crossover (Fig. 2c,d) | `run_e1_mcts_study.sh`, `run_e1_gate3200.sh` | `results/rerun_20260804/e1_mcts_study/` (`summary.json` + cells) |
| §VII-F rank distributions / VP gap (Table IV) | `analyze_outcomes.py` | `results/outcome_analysis.json` (from `roundrobin_v2/`, `e1_mcts_study/`, `br_ft_*/br_gap_eval/`, …) |
| §VII-F best-response gap (0.649/0.629) | `train_ppo.py --init_from <champion>` + `run_br_gap_eval.sh` | `results/rerun_20260804/br_ft_s*/br_gap_eval/` |
| Supp. S10 observation masking | `train_ppo.py --obs_mode self_only`, `run_c2_headtohead.sh` | `results/rerun_20260804/std_sp_selfonly_s*/eval_common_ava/`, `c2_headtohead/` |
| Supp. S13 self-play vs Random endpoints | per-seed offline eval | `results/rerun_20260804/{std,abl}_sp_full_s*/offline_eval/` |
| All tables / figures of the paper | `make_paper_tables.py` / `make_paper_figures.py` | reads the paths above, writes `paper/tables/`, `paper/figures/` |

Every `eval_*.json` carries its own provenance block (git commit, argv,
checkpoints, MCTS configuration, seeds), and every `games_*.jsonl` line one
game's seating, deck seed, and outcome. MCTS depth conventions: the budget
sweep uses unbounded rollouts; the cross-play reference cell MCTS₂₀₀ caps
rollout depth at 100 (the paper reports the measured difference as
statistically nil).

## Training the arms

```bash
# standard self-play (five seeds: 0..4); the seed-0 final is the champion
venv/bin/python train_ppo.py --training_mode selfplay --total_timesteps 5000000 --seed 0 \
  --out_dir results/rerun_20260804/std_sp_full_s0
# within-phase AOE ablation arm
venv/bin/python train_ppo.py --env_mode aoe_ablation ...
# curriculum stages
venv/bin/python train_ppo.py --curriculum_stage 1 ...
# behavior cloning from AVA, then BC-initialized PPO
venv/bin/python collect_bc_dataset.py && venv/bin/python bc_train.py
venv/bin/python train_ppo.py --init_from results/bc/bc_ava.pt ...
```

Long-run reproduction is expensive (5M steps ≈ GPU-days per seed). Shipped
final checkpoints (below) let you re-run any published evaluation directly.

## What is included from `results/`

Full evaluation JSONs and per-game logs for the core studies
(`final_matrix`, `lesion_study`, `ablation_anchors`, `e1_mcts_study`,
`c2_headtohead`, `roundrobin_v2`, Ξ measurements), the per-seed evaluation
JSONs of every training run, per-run training/eval logs, and the final
checkpoints of: the five standard and five ablation self-play seeds
(champion = std seed 0), the two best-response seeds, the transfer and BC-PPO
policies, and the BC model. Intermediate training checkpoints and the league
population (≈5 GB) are omitted for size; they are available on reasonable
request and will accompany the camera-ready release.

## Rules of the game

The engine was verified against the official rulebook; the rulebook itself is
not redistributed here (copyright). See the publisher's freely downloadable
rules for the 2002 alea/Ravensburger edition. `CHANGES.md` records the audit
that pinned engine behavior to primary-source citations, including three
audit claims that turned out to be false positives against the rulebook.
