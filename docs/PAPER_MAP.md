# Paper map: every figure, table, and number of the paper

`R` = `results/rerun_20260804`, `TC` = `results/training_conditions`, `RS` = `experiments/role_selection`. Every script is run from the repository root. The values that no table or figure script prints are collected in `analysis/paper_numbers/compute.py` (`analysis/paper_numbers/summary.json`) and, for the role-selection experiments, printed by `analysis/role_selection_numbers.py`. `check_reproduction.py` regenerates the tables and reruns the analyses below and compares them with the included files.

Section numbers are those of the final manuscript: §VI-C and §VI-D describe the methods of §VII-C to §VII-E, and Q1 to Q5 are the research questions of §VI-A.

## Main paper

| Item | Where | Result files | Script | Status |
|---|---|---|---|---|
| Game length and winning score, standard vs AOE ablation (37.4/18.2 rounds, 60.4/44.4 VP) | §IV-G | `analysis/ablation_effect/{ava3,ppo3}_{std,abl}*/games_*.jsonl` | `analysis/ablation_effect/run.sh`, `analyze.py` | ok |
| Maximum number of legal actions (24, Builder) | §V, Table S7 | code | `env/pr_env.py` (`action_mask`) | ok (derived from code) |
| Episode length in training (237 vs 282 steps), extra terminal rewards (~19%) | §VI-F | `R/{std,abl}_sp_full_s*/training_log.csv` | `analysis/paper_numbers/compute.py` | ok |
| Headline Ξ (+0.51 VP, +0.011 win share, p, 15/16 games), selector value | §VII-A | `results/xi_full_official/xi_stage3_20260806_143202.json` | `experiments/run_xi_full.sh` (`xi_measure.py --full`); `analysis/xi_compare.py` | ok |
| Role split (Fig. 2); role values under SP-PPO-0 (Mayor +0.25, Captain +0.81) | §VII-A | official Ξ file, `results/xi_refcheck_20260916/officialbank_ppo/` | `figures_tables/make_restructure.py` (`fig_measurement`); `analysis/xi_compare.py` | ok |
| Ladder slopes, Holm, reference difference, slope without top step | §VII-B, Supp. §10 | `results/xi_ladder_rev4`, `results/xi_ladder_rev4_ppoyard` | `analysis/ladder_reanalysis/analyze.py` | ok |
| R_U, R_A, R_D (0.132, 0.074, 0.045), shares, Holm p of H1 to H3, reversal rates, noise floor, losses in reversal states, without Mayor | §VII-C, Fig. 3(b) | `RS/role_choice/results/confirm_values/`, `RS/role_choice/results/bank_confirm/`; exploratory: `TC/role_values/`, `RS/role_choice/results/e4_d1/` | `RS/role_choice/analyze.py --bank confirm` and `--bank e4` → `RS/role_choice/results/analysis/{confirm,e4}.json`; `analysis/role_selection_numbers.py` | ok |
| Example state (Fig. 3(a)) | §VII-C | `confirm.json` (`example_state`, rule A6 of the protocol) | `figures_tables/make_restructure.py` (`fig_role_choice`) | ok |
| Rollout-based selectors (0.847, 0.650, 0.237; differences) | §VII-C, Fig. 3(c), Table S33 | `RS/rollout_selector/results/games.jsonl` | `RS/rollout_selector/rollout_selector.py`; `RS/analyze_matches.py selector` | ok |
| Losses of trained policies (0.085, 36%, 0.014, 0.029, 0.007, H3), selection rates, 70% of the extra loss | §VII-D, Fig. 4(a) | `RS/role_choice/results/choices_confirm.json` with the role values | `RS/role_choice/analyze.py --bank confirm` | ok |
| Reversal-minus-other contrasts (0.022, 0.017, 0.006; exploratory, D9) | §VII-D, §VII-E | same | `RS/role_choice/analyze_extra.py` | ok |
| E4 estimands on the exploratory bank | §VII-D, Table S25 | `TC/role_values`, `TC/analysis/roles.json` | `experiments/training_conditions/analyze_roles.py` | ok |
| Role-selection learners (0.993, 0.949, 0.912, 0.884; contrasts; other opponents) | §VII-D, Fig. 4(b,c), Tables S31, S32 | `RS/rs_training/eval/*.json`, `RS/rs_training/PILOT.json` | `RS/rs_training/train_rs.py`, `RS/eval_matches.py`; `RS/analyze_matches.py rs` | ok |
| Curriculum deficits (Fig. 5(a), Table S13) | §VII-E, Supp. §11 | `R/e2_{std,abl}_stage{1,2}_s*/eval_common_ava`, `R/{std,abl}_sp_full_s*/eval_common_ava` | `figures_tables/make_tables.py`, `make_figures.py` | ok |
| H2 (VP deficits, contrast, p = 0.94) | §VII-E, Supp. §11 | same game logs | `analysis/h2_reanalysis/analyze.py` | ok |
| Co-primary endpoint (stage means and medians of Ξ_total) | §VII-E, Supp. §11 | `results/xi_full/xi_stage{1,2}_*.json`, official Ξ file | `analysis/paper_numbers/compute.py` | ok |
| Lesion and controls (0.321 → 0.071, 0.131, 0.060) | §VII-E, Table S15 | `TC/eval_final/arch_*` | `analysis/lesion_controls/analyze.py` | ok |
| Training conditions: win rates, primary contrasts, N as trained (Fig. 5(b), Table S16) | §VII-E | `TC/eval_final/new_*`, `TC/train/*/training_log.csv` | `analysis/new_training/analyze.py`, `training_stats.py`; `figures_tables/make_figures.py` | ok |
| N − O and N − R by opponent (Fig. 5(c)), intermediate pairs (Table S34), 0.5M pair | §VII-E | `TC/eval_final`, `TC/eval_champion`, `RS/opponent_ladder/results/` | `analysis/new_training/analyze.py`; `RS/champion_contrasts.py`; `RS/analyze_matches.py ladder`; `figures_tables/make_restructure.py` (`fig_learning`) | ok |
| Role selections of N, O, R (0.011, 0.019, 0.015; 0.006) | §VII-E, Table S29 | `RS/role_choice/results/choices_confirm.json` | `RS/role_choice/analyze.py --bank confirm`, `analyze_extra.py` | ok |
| Race for the Galaxy (paragraph) | §VII-E, Supp. §13 | `results/rftg/rftg_training.json`, `results/rftg/` | `experiments/rftg/analyze_e5.py` | ok |
| Budget sweep: win rates, slope −7.17, segment slopes, fitted crossing near 370 (Fig. 6) | §VII-F | `R/e1_mcts_study/summary.json`, shard game logs | `analysis/analyze_e1.py`; `figures_tables/make_restructure.py` (`fig_compute`) | ok |
| Depth comparison (0.260 vs 0.243, −0.017 [−0.086, 0.053]) | §VII-F, Supp. §12 | `R/e1_mcts_study/summary.json` | `analysis/paper_numbers/compute.py` | ok |
| Time per move (17 s, 5 ms) | §VII-F, Supp. §12 | `analysis/move_timing/summary.json` | `analysis/move_timing/measure.py` | ok |
| BR win rates with distinct-game CIs | §VII-F | `R/br_ft_s{0,1}/br_gap_eval` | `analysis/paper_numbers/compute.py` | ok |
| League generations against AVA and SP-PPO-0 | §VII-F | `R/final_matrix/leaguegen*_v_*` | `figures_tables/make_tables.py` (Table S11) | ok |

## Supplementary Material

| Item | Where | Result files | Script | Status |
|---|---|---|---|---|
| Tables S1–S3, game rules | §1–§2 | `rule/README.md`, `configs/constants.py` | — | ok (rules) |
| AOE ablation implementation | §3 | code | `env/aoe_ablation_engine.py` | ok (code) |
| Tables S4–S7, encoding | §4 | code | `env/pr_env.py` | ok (code) |
| Network and Table S8; evaluation decks | §5 | code | `agents/ppo_agent.py`, `train_ppo.py` defaults | ok (code) |
| University correction replay | §5 | `analysis/university_fix/{fixed,prefix}/*` | `analysis/university_fix/run.sh`, `analyze.py` | ok |
| Masking: 0.981 vs 0.914, head-to-head with distinct-game CIs, Table S9 | §7 | `R/std_sp_selfonly_s*/eval_common_ava`, `R/std_sp_full_s*/eval_common_ava`, `R/c2_headtohead/*` | `analysis/paper_numbers/compute.py` | ok |
| Tables S10–S11 (Plackett–Luce strengths, match results) | §8 | `R/final_matrix`, `R/final_matrix/ratings.json` | `analysis/analyze_matrix.py`; `figures_tables/make_tables.py` | ok |
| Table S12 | §9 | `R/{std,abl}_sp_full_s*/offline_eval` | `figures_tables/make_tables.py` | ok |
| Replications of Q1 (+0.41, +0.45 VP), Trader 61/84, negative frequencies, ladder strengths (Fig. S3) | §10 | `results/xi_refcheck_20260916/`, official Ξ file, `results/xi_ladder_rev4/anchors*` | `analysis/xi_compare.py`, `analysis/paper_numbers/compute.py`; `figures_tables/make_restructure.py` (`figS_ladders`) | ok |
| Tables S13–S17, skill in the AOE ablation (0.994, 0.650 and 0.924, 0.900), cross-play (≥ 0.91), transfer policy | §11 | see the rows of §VII-E; `R/ablation_anchors/*`, `R/final_matrix/{ava_v_random,mcts_v_ava}`, `R/e2_crossplay`, `R/transfer_abl2std_s0`, `analysis/new_training/training_stats.json`, `analysis/behavior/summary.json` | `figures_tables/make_tables.py`, `analysis/paper_numbers/compute.py`, `analysis/behavior/analyze.py` | ok |
| Rollout depth, computation per move, BR training, Table S18, r = 0.93 | §12 | see the rows of §VII-F; `R/roundrobin_v2/ppo_vs_ava2`, `results/outcome_analysis.json`, `R/br_vs_champion_s*/training_log.csv`, `R/br_warm_s*/training_log.csv` | `analysis/rank_table/analyze.py`, `analysis/analyze_outcomes.py`, `analysis/paper_numbers/compute.py` | ok |
| Race for the Galaxy, Table S19, Fig. S4 | §13 | `results/rftg/rftg_training.json`, `results/rftg/` | `experiments/rftg/run_e5.sh`, `analyze_e5.py`; `figures_tables/make_tables.py`, `make_restructure.py` (`fig_rftg`) | ok |
| Mode-wise losses and contrasts, Tables S20–S21 | §14 | `TC/eval_final`, `analysis/protocol_completion/training_unfinished_{lower,upper}.json` | `analysis/protocol_completion/analyze_training_unfinished.py`; `figures_tables/make_tables.py` | ok |
| Secondary outcomes, Table S22 | §14 | `TC/eval_final`, `TC/eval_champion`, `analysis/protocol_completion/training_unfinished_lower.json` | same | ok |
| Learning curves, Fig. S5 | §14 | `TC/eval_curve`, `R/{std,abl}_sp_full_s*/retro_vs_ava`, `TC/analysis/archived_curves.json` | `experiments/training_conditions/analyze_archived_curves.py`; `figures_tables/make_figures.py` | ok |
| E2 and E2b, Tables S23–S24 | §14 | `TC/bank`, `TC/contrasts`, `TC/contrasts_new`, `TC/analysis/contrasts.json`, `TC/analysis/contrasts_new.json` | `experiments/training_conditions/analyze_contrasts.py` (`--new-references` for E2b) | ok |
| E4, Table S25 | §14 | `TC/role_values`, `TC/analysis/roles.json` | `experiments/training_conditions/analyze_roles.py` | ok |
| Role selection under three versions: Tables S26–S30, Figs. S6–S7 | §15 | `RS/role_choice/results/` | `RS/role_choice/analyze.py`; `figures_tables/make_tables.py`, `make_restructure.py` (`figS_role_pairs`), `make_role_choice.py` (`figS_role_curves`) | ok |
| Role-selection learners: Tables S31–S32 | §16 | `RS/rs_training/` | `RS/analyze_matches.py rs`; `figures_tables/make_tables.py` | ok |
| Rollout-based selectors and intermediate opponents: Tables S33–S34 | §17 | `RS/rollout_selector/`, `RS/opponent_ladder/` | `RS/analyze_matches.py selector`, `ladder`; `figures_tables/make_tables.py` | ok |
| Deviations | §18 | — | `docs/DEVIATIONS_REV2.md` | ok |
| Formal statements and proofs | §19–§23 | — | — | ok (text) |
| AVA | §24 | code | `agents/action_value_agent.py`, `agents/AVA_REFERENCE.md` | ok (code) |
| Direct RftG outcomes and conditional candidate preference, Table S35 | §25; main §VII-C | `results/rftg_direct/main/` | `experiments/rftg_direct/analyze.py main`; `figures_tables/make_rftg_direct.py` | fixed protocol after separate pilot; full-state conditional scope |

## Code of the experiments

| Experiment | Training / measurement | Evaluation |
|---|---|---|
| Self-play PPO, AOE ablation, curriculum, masking, BC-PPO, transfer, league, BR | `train_ppo.py` (+ `experiments/run_*.sh`, `experiments/run_br.sh`) | `evaluate.py` |
| MCTS budget sweep | — | `evaluate.py`, `experiments/run_e1_*.sh`, `analysis/merge_e1.py` |
| Ξ measurement and ladders | `xi_measure.py`, `experiments/run_xi_*.sh` | `analysis/analyze_xi_rev4.py` |
| Training conditions (S, A, N, O, R) | `experiments/training_conditions/train_conditions.py`, `run_all.sh` | `experiments/training_conditions/eval_conditions.py` |
| Race for the Galaxy | `experiments/rftg/{fetch_engine.sh, build.py, rftg_lab.c, run_e5.sh}` (engine fetched at commit eedc94a) | same |
| Direct Race for the Galaxy measurement | `experiments/rftg_direct/{build_direct.py, rftg_direct.c, run_stage.py}`; protocols in `docs/PROTOCOL_RFTG_DIRECT*.md` | `experiments/rftg_direct/analyze.py`; no training |
| Other measurements of the training-condition protocol (E1, E2, E2b, E4) | `experiments/training_conditions/{phase_bank.py, phase_contrasts.py, role_values.py, run_other_estimands.sh}` | `experiments/training_conditions/analyze_{archived_curves,contrasts,roles}.py` |
| Role selection under three versions of a phase | `RS/role_choice/{make_bank.py, run_branch.py, record_choices.py, run_stage_a.sh}` | `RS/role_choice/analyze.py` |
| Role-selection learners | `RS/rs_training/{pilot_rs.py, train_rs.py, run_rs.sh}` | `RS/eval_matches.py`, `RS/analyze_matches.py` |
| Rollout-based selectors | `RS/rollout_selector/rollout_selector.py` | `RS/analyze_matches.py` |
| Intermediate opponents | — | `RS/eval_matches.py` with `RS/opponent_ladder/{focal_main.json, opponents.json}` |
