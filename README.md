# Puerto Rico: A Reinforcement Learning Benchmark with Action Opportunity Externality

This repository contains the environment, the agents, the experiment scripts, and the result files of the paper *Puerto Rico: A Reinforcement Learning Benchmark with Action Opportunity Externality*. It is maintained by 최대한 ([dae-hany](https://github.com/dae-hany)), Chonnam National University.

In Puerto Rico, the player who selects a role gives every other player an opportunity to act in that phase. The paper calls this structure an **action opportunity externality (AOE)**. The repository provides the three-player game as a multi-agent environment, a variant in which only the selecting player acts (the **AOE ablation**), and everything needed to regenerate the figures, tables, and numbers of the paper and its Supplementary Material.

## Contents

| Folder or file | What it holds |
|---|---|
| `env/` | The game engine (`engine.py`), the PettingZoo environment (`pr_env.py`), the AOE ablation (`aoe_ablation_engine.py`, `aoe_ablation_env.py`), and wrappers |
| `agents/` | PPO, MCTS, the heuristic AVA (see `agents/AVA_REFERENCE.md`), BC, and Random |
| `configs/` | Game constants and the curriculum stages |
| `tests/` | 71 tests, including a bit-identical replay fingerprint of the engine |
| `train_ppo.py`, `evaluate.py`, `xi_measure.py` | Training, evaluation, and the direct measurement of the AOE |
| `bc_train.py`, `collect_bc_dataset.py` | Behavior cloning of AVA |
| `run_web_game.py`, `static/` | A browser interface for playing against the agents |
| `experiments/` | The scripts that ran the experiments of the paper (table below) |
| `experiments/role_selection/` | The role-selection experiments of the final revision, with their results (`experiments/role_selection/README.md`) |
| `experiments/rftg_direct/` | Fixed-policy measurements of one granted phase in Race for the Galaxy, with validated branching and a separate pilot/main protocol |
| `analysis/` | Analysis scripts and their outputs (`summary.json` in each folder) |
| `figures_tables/` | Scripts that regenerate the figures and tables of the paper, and the manuscript's own tables and figures in `figures_tables/reference/` |
| `results/` | The result files behind every reported number |
| `check_reproduction.py` | Regenerates the tables and reruns the analyses, and compares them with the manuscript and the included outputs |
| `docs/` | Preregistration, protocols of the added experiments, deviations, and the full paper map |
| `rule/README.md` | A summary of the rules as implemented |

## Setup

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python -m pytest tests/ -q        # 71 tests
```

Python 3.12 or later. A GPU speeds up training but is not required. Evaluation, the AOE measurement, and all analyses run on CPU. Every script is run from the repository root. On Windows, use `venv\Scripts\python` in place of `venv/bin/python`. The Python scripts run on Windows; the shell scripts of `experiments/` need bash (for example WSL), and the long experiments were run on Linux.

## The environment

`env/pr_env.py` exposes the three-player game as a PettingZoo AEC environment. The observation has 293 dimensions (74 global and 73 for each player, with the observing player first), and the action space has 200 discrete actions with a legality mask for the current phase. `--env_mode aoe_ablation` selects the AOE ablation, and `--curriculum_stage {1,2,3}` selects a curriculum stage (stage 3 is the full game). `--obs_mode self_only` sets the opponents' part of the observation to zero. The Supplementary Material (§4) lists the full encoding.

## Evaluation protocol

Every reported match uses

```
--rotate_seats --paired_decks --eval_greedy --game_log
```

The three agents play in all six seatings, the same shuffled deck is replayed in the six seatings, the policies act greedily, and results are aggregated per agent. Ties count as wins for all tied players. A standard match has 996 games (166 decks) and a match with MCTS has 300. When an agent plays against two copies of a deterministic agent, two seatings that swap the copies produce the same game, and the Wilson intervals are computed over the distinct games. The evaluations added in the second revision use the decks fixed in their protocols (`docs/DEVIATIONS_REV2.md`, "Evaluation decks").

## Reproducing the paper

### Checking the included results (minutes, CPU)

```bash
venv/bin/python check_reproduction.py            # tables, figures, and the analyses that take minutes
venv/bin/python check_reproduction.py --full     # also the bootstrap analyses of the two role-selection banks
venv/bin/python check_reproduction.py --tests    # also the unit tests
```

`check_reproduction.py` regenerates every generated table and compares it, byte for byte, with the manuscript's table in `figures_tables/reference/tables/`. It reruns each analysis, compares the new output with the included one number by number, and restores the included file. It writes the figures into `check_reproduction_output/figures/` for comparison with `figures_tables/reference/figures/`. The individual commands are:

```bash
venv/bin/python figures_tables/make_tables.py                 # all generated tables
venv/bin/python analysis/rank_table/analyze.py                # Supplementary Table S18
venv/bin/python figures_tables/make_restructure.py            # Figs. 2 to 6 and Supplementary Figs. S3, S4, S6
venv/bin/python figures_tables/make_figures.py                # Supplementary Fig. S5
venv/bin/python figures_tables/make_role_choice.py            # Supplementary Fig. S7
venv/bin/python analysis/paper_numbers/compute.py             # numbers printed by no table or figure
venv/bin/python analysis/role_selection_numbers.py            # numbers of the role-selection experiments
venv/bin/python experiments/rftg_direct/analyze.py main        # direct RftG effects and conditional phase preferences
venv/bin/python figures_tables/make_rftg_direct.py             # Supplementary Table S35
```

The table and figure scripts write to `figures_tables/output/`. Each folder of `analysis/` holds one analysis and its output, `experiments/role_selection/README.md` lists the analyses of the role-selection experiments, and `docs/PAPER_MAP.md` lists which file and script give each number of the paper.

### Re-running the experiments

| Paper | What | Script | Results | Cost |
|---|---|---|---|---|
| §IV-G | Game length and score in the AOE ablation | `analysis/ablation_effect/run.sh` | `analysis/ablation_effect/` | minutes |
| §VI, §VII-E, Fig. 5(a) | Self-play PPO in the standard game and the AOE ablation, curriculum stages, masking | `experiments/run_rerun_gpu0.sh`, `run_rerun_gpu1_batch1.sh`, `run_rerun_gpu1_batch2.sh`, `run_e2_curriculum.sh`, `run_e2_wave23.sh`, `run_e2_evals.sh`, `run_retro_curves.sh` | `results/rerun_20260804/{std,abl}_sp_full_s*`, `e2_*`, `std_sp_selfonly_s*`, `transfer_abl2std_s0`, `bcppo_s0` | about 9 hours per run on one GPU (about 160 steps per second) |
| §VII-A | Direct measurement of the AOE | `experiments/run_xi_full.sh`; reference-policy comparison with `results/xi_refcheck_20260916/officialbank_collection.patch` | `results/xi_full_official/`, `results/xi_refcheck_20260916/` | about 20 CPU minutes with 8 workers |
| §VII-B | Strength ladders | `experiments/run_xi_ladder_rev4.sh`, `run_xi_rev4_anchors*.sh`, `run_xi_rev4_yardstick*.sh` | `results/xi_ladder_rev4/`, `results/xi_ladder_rev4_ppoyard/` | CPU hours |
| §VII-C, §VII-D | Role selection under three versions of a phase, on two state banks | `experiments/role_selection/role_choice/run_stage_a.sh` (`make_bank.py`, `run_branch.py`, `record_choices.py`) | `experiments/role_selection/role_choice/results/` | many CPU hours with 36 to 64 workers |
| §VII-C | Rollout-based selectors | `experiments/role_selection/rollout_selector/rollout_selector.py` | `experiments/role_selection/rollout_selector/results/` | CPU hours |
| §VII-C, Supp. §25 | Direct RftG opportunity measurements | `experiments/rftg_direct/` (see its README) | `results/rftg_direct/` | about 5 minutes with four workers on Ryzen 7 7800X3D / WSL2 Ubuntu; analysis takes seconds |
| §VII-D | Role-selection learners (RS-S, RS-D, RS-Rnd) | `experiments/role_selection/rs_training/run_rs.sh` (`pilot_rs.py`, `train_rs.py`), then `experiments/role_selection/eval_matches.py` | `experiments/role_selection/rs_training/` | about 7 CPU hours per learner with two threads (24 learners) |
| §VII-E | Lesion, its controls, and the training-condition experiment | `experiments/training_conditions/run_all.sh` | `results/training_conditions/` | about 3 CPU hours per training run (25 runs) |
| §VII-E | Intermediate opponents | `experiments/role_selection/eval_matches.py` with `experiments/role_selection/opponent_ladder/focal_main.json` and `opponents.json` | `experiments/role_selection/opponent_ladder/results/` | CPU hours |
| Supp. §11 | Fixed baselines inside the AOE ablation | `experiments/run_ablation_anchors.sh` | `results/rerun_20260804/ablation_anchors/` | CPU hours (MCTS) |
| §VII-F, Supp. §8 | League training and the cross-play matches | `experiments/run_e5_league.sh`, `run_e5_league_gen23.sh`, `run_final_matrix.sh`, `run_matrix_finalize.sh` | `results/rerun_20260804/league/`, `final_matrix/` | about 9 GPU hours per generation and seed, then CPU hours for the matches |
| §VII-F | MCTS budget sweep | `experiments/run_e1_mcts_study.sh`, `run_e1_gate3200.sh`, then `analysis/merge_e1.py`, `analysis/analyze_e1.py` | `results/rerun_20260804/e1_mcts_study/` | many CPU hours (MCTS) |
| §VII-F | Best response and its evaluation | `experiments/run_br.sh`, `run_br_gap_eval.sh` | `results/rerun_20260804/br_ft_s*` | about 9 hours per run on one GPU |
| §VII-F, Supp. §12 | Time per move | `analysis/move_timing/measure.py` | `analysis/move_timing/` | minutes |
| Supp. §12, Table S18 | Round-robin match used by the rank table | `experiments/run_roundrobin_v2.sh` | `results/rerun_20260804/roundrobin_v2/` | minutes |
| Supp. §5 | Replay of the University correction | `analysis/university_fix/run.sh` | `analysis/university_fix/` | minutes |
| Supp. §7 | Observation masking, head-to-head | `experiments/run_c2_remeasure.sh`, `run_c2_headtohead.sh` | `results/rerun_20260804/c2_headtohead/` | minutes |
| Supp. §9 | Self-play policies against Random | `experiments/run_offline_eval.sh` | `results/rerun_20260804/*_sp_full_s*/offline_eval/` | minutes |
| Supp. §13 | Race for the Galaxy | `experiments/rftg/fetch_engine.sh`, `build.py`, `run_e5.sh`, `analyze_e5.py` | `results/rftg/` | about 1 CPU hour per run (32 runs) |
| Supp. §14 | Other measurements of the training-condition protocol (E1, E2, E2b, E4) and the learning curves | `experiments/training_conditions/run_other_estimands.sh` | `results/training_conditions/{bank,contrasts,contrasts_new,role_values,eval_curve,analysis}`, `analysis/protocol_completion/` | CPU hours for E2, E2b, and E4 with 28 to 80 workers |

The protocols of the experiments added in the second revision are in `docs/PROTOCOL_TRAINING_CONDITIONS.md`, `docs/PROTOCOL_RFTG.md`, and `docs/PROTOCOL_ROLE_SELECTION.md` (English translations; the Korean originals, fixed by their hashes, are in `docs/original/`), and `docs/DEVIATIONS_REV2.md` lists the deviations from the preregistration.

## Notes on provenance

- Result files keep the paths and commands of the original runs. Some of them name folders of the original working tree that are laid out differently here (`docs/PROTOCOL_ROLE_SELECTION.md` lists the correspondence).
- The released copies of four source files differ from the versions recorded in the result files only in comments and printed messages, which were translated into English (`env/engine.py`, `agents/action_value_agent.py`, `analysis/analyze_e1.py`, `analysis/analyze_matrix.py`). The scripts of `experiments/` and `analysis/` also differ in the path constants that locate this layout.
- The intermediate checkpoints of the training runs are not included, except those of SP-PPO-0 after 0.5M, 1.5M, and 2.5M transitions, which are the intermediate opponents and the training ladder (`results/rerun_20260804/std_sp_full_s0/checkpoints/`). The evaluation game logs of the other checkpoints are included (`results/rerun_20260804/*_sp_full_s*/retro_vs_ava/`, `results/training_conditions/eval_curve/`), and so are the roles that the checkpoints select on the two role-selection banks (`experiments/role_selection/role_choice/results/choices_*_checkpoints.json`).
- Four games of the learning curves of the training-condition experiment reached the safety limit of 20,000 decisions. The specified analysis program stops on them, and `analysis/protocol_completion/analyze_training_unfinished.py` computes the curves with them as losses and as wins (`docs/DEVIATIONS_REV2.md`, D6).
- Three launchers were not kept and are reconstructed from the arguments stored in the checkpoints and logs: `experiments/run_br.sh`, `run_offline_eval.sh`, and `run_xi_full.sh`.
- One engine correction (the Colonist of an occupied University on a new Large Violet Building) was made after most runs. Supplementary §5 reports its measured effect, and `analysis/university_fix/` replays it.
- One correction of the training code was made after all runs. When a self-play rollout stopped on the action that ended a game, the terminal rewards of the other two players were not stored (about 1 in 2,048 training games). Supplementary §5 and `docs/CHANGES.md` describe it. `docs/rollout_boundary_fix.patch` is the change, and reversing it on `train_ppo.py` gives the file whose SHA-256 the run records in `results/training_conditions/train/*/run.json` hold.
- The Race for the Galaxy engine is licensed under GPL-2 and is not included. `experiments/rftg/fetch_engine.sh` downloads it at the pinned commit and checks every file against `experiments/rftg/upstream_manifest.json`. A program built from it is covered by GPL-2.

## License

MIT (see `LICENSE`), except for the Race for the Galaxy engine, which is fetched separately under its own license.
