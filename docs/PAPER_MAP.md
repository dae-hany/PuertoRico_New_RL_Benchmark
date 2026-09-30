# Paper map: every figure, table, and number of the paper

`R` = `results/rerun_20260804`, `TC` = `results/training_conditions`. Every script is run from the repository root. The values that no table or figure script prints are collected in `analysis/paper_numbers/compute.py` (`analysis/paper_numbers/summary.json`).

## Main paper

| Item | Where | Result files | Script | Status |
|---|---|---|---|---|
| Game length and winning score, standard vs AOE ablation | §IV-G | `analysis/ablation_effect/{ava3,ppo3}_{std,abl}*/games_*.jsonl` | `analysis/ablation_effect/run.sh`, `analyze.py` | ok |
| Maximum number of legal actions (24, Builder) | §V, Table S7 | code | `env/pr_env.py` (`action_mask`) | ok (derived from code) |
| Episode length in training (237 vs 282), extra terminal rewards (~19%) | §VI-D | `R/{std,abl}_sp_full_s*/training_log.csv` | `analysis/paper_numbers/compute.py` | ok |
| Headline Ξ (+0.51 VP, p, 15/16 games), selector value | §VII-A | `results/xi_full_official/xi_stage3_20260806_143202.json` | `experiments/run_xi_full.sh` (`xi_measure.py --full`); `analysis/xi_compare.py` | ok |
| Ξ with SP-PPO-0 as reference; second state bank | §VII-A | `results/xi_refcheck_20260916/{officialbank,greedybank}_*` | same | ok |
| Role split (Fig. 1(a)) | §VII-A | official Ξ file | `figures_tables/make_figures.py` | ok |
| Negative frequencies by role, Trader 61/84, Captain 56/84, range −7.5..+4.0 VP | §VII-A | official Ξ file | `analysis/paper_numbers/compute.py` | ok |
| Ladder steps: win rates against two AVAs (0.52 … 0.90) | §VII-B | `results/xi_ladder_rev4/anchors*`, `R/e1_mcts_study` (mono cells) | `analysis/paper_numbers/compute.py`; plotted by `figures_tables/make_figures.py` | ok |
| Ladder slopes, Holm, reference difference, slope without top step | §VII-B, Fig. 2(a,b) | `results/xi_ladder_rev4`, `results/xi_ladder_rev4_ppoyard` | `analysis/ladder_reanalysis/analyze.py`; `figures_tables/make_figures.py` | ok |
| Table V (curriculum deficits) | §VII-C | `R/e2_{std,abl}_stage{1,2}_s*/eval_common_ava`, `R/{std,abl}_sp_full_s*/eval_common_ava` | `figures_tables/make_tables.py` | ok |
| H2 (VP deficits, contrast, p = 0.94) | §VII-C, supp. §10 | same game logs | `analysis/h2_reanalysis/analyze.py` | ok |
| Co-primary endpoint (stage means and medians of Ξ_total) | §VII-C, supp. §10 | `results/xi_full/xi_stage{1,2}_*.json`, official Ξ file | `analysis/paper_numbers/compute.py` | ok |
| Cross-play between the two kinds of policy (≥ 0.91) | §VII-C, Table S13 | `R/e2_crossplay` | `figures_tables/make_tables.py` | ok |
| Lesion and controls (0.321 → 0.071, 0.131, 0.060; Welch) | §VII-C, Table S14 | `TC/eval_final/arch_*` | `analysis/lesion_controls/analyze.py` | ok |
| Training conditions: win rates, contrasts, as-trained N | §VII-C, Fig. 1(b), Table S15 | `TC/eval_final/new_*`, `TC/eval_champion/new_*`, `TC/train/*/training_log.csv` | `analysis/new_training/analyze.py`, `training_stats.py`; `figures_tables/make_figures.py` | ok |
| Baselines inside the AOE ablation (0.994, 0.650 and standard 0.924, 0.900 with CIs) | §VII-D | `R/ablation_anchors/*`, `R/final_matrix/{ava_v_random,mcts_v_ava}` | `analysis/paper_numbers/compute.py` (both environments, Wilson CIs) | ok |
| League generations against AVA and SP-PPO-0 | §VII-E | `R/final_matrix/leaguegen*_v_*` | `figures_tables/make_tables.py` (Table S11) | ok |
| Plackett–Luce strengths | §VII-E, Table S10 | `R/final_matrix/ratings.json` | `analysis/analyze_matrix.py`; `figures_tables/make_tables.py` | ok |
| Budget sweep: win rates, slope −7.17, segment slopes, fitted crossing ≈370 | §VII-F, Fig. 2(c,d) | `R/e1_mcts_study/summary.json`, shard game logs | `analysis/analyze_e1.py`; `figures_tables/make_figures.py` | ok |
| Depth comparison (−0.017 [−0.086, 0.053], VP p = 0.08) | §VII-F | `R/e1_mcts_study/summary.json` | `analysis/paper_numbers/compute.py` | ok |
| Time per move (17 s, 5 ms) | §VII-F, supp. §11 | `analysis/move_timing/summary.json` | `analysis/move_timing/measure.py` | ok |
| Table VI (finishing positions) | §VII-F | `R/roundrobin_v2/ppo_vs_ava2`, `R/e1_mcts_study`, `R/br_ft_s0/br_gap_eval`, `R/abl_sp_full_s*/eval_common_ava` | `analysis/rank_table/analyze.py` | ok |
| Correlation of win rate and VP margin (r = 0.93, 40 agents) | §VII-F | `results/outcome_analysis.json` | `analysis/analyze_outcomes.py` | ok |
| BR win rates with distinct-game CIs | §VII-F | `R/br_ft_s{0,1}/br_gap_eval` | `analysis/paper_numbers/compute.py` | ok |
| BR training failures (scratch, default warm start) | §VII-F, supp. §11 | `R/br_vs_champion_s*/training_log.csv`, `R/br_warm_s*/training_log.csv` | `analysis/paper_numbers/compute.py` | ok |

## Supplementary Material

| Item | Where | Result files | Script | Status |
|---|---|---|---|---|
| Tables S1–S3, game rules | §1–§2 | `rule/README.md`, `configs/constants.py` | — | ok (rules) |
| AOE ablation implementation | §3 | code | `env/aoe_ablation_engine.py` | ok (code) |
| Tables S4–S7, encoding | §4 | code | `env/pr_env.py` | ok (code) |
| Network and Table S8 | §5 | code | `agents/ppo_agent.py`, `train_ppo.py` defaults | ok (code) |
| University correction replay | §5 | `analysis/university_fix/{fixed,prefix}/*` | `analysis/university_fix/run.sh`, `analyze.py` | ok |
| Masking: 0.981 vs 0.914, Welch, MWU, d | §7, Table S9 | `R/std_sp_selfonly_s*/eval_common_ava`, `R/std_sp_full_s*/eval_common_ava` | `analysis/paper_numbers/compute.py` | ok |
| Masking head-to-head with distinct-game CIs | §7, Table S9 | `R/c2_headtohead/*` | `analysis/paper_numbers/compute.py` | ok |
| Tables S10–S11 | §8 | `R/final_matrix` | `figures_tables/make_tables.py` | ok |
| Table S12 | §9 | `R/{std,abl}_sp_full_s*/offline_eval` | `figures_tables/make_tables.py` | ok |
| Transfer policy (0.713 vs 0.727, 0.930 vs 0.914) | §10 | `R/transfer_abl2std_s0/{retro_vs_ava,eval_common_ava}`, `R/std_sp_full_s*/{retro_vs_ava,eval_common_ava}` | `analysis/paper_numbers/compute.py` | ok |
| Tables S13–S16 | §10 | see main rows; `analysis/behavior/summary.json` | `figures_tables/make_tables.py`, `analysis/behavior/analyze.py` | ok |
| Race for the Galaxy, Table S17 | §12 | `results/rftg/rftg_training.json`, `results/rftg/` | `experiments/rftg/run_e5.sh`, `analyze_e5.py`; `figures_tables/make_tables.py` | ok |

## Code of the experiments

| Experiment | Training / measurement | Evaluation |
|---|---|---|
| Self-play PPO, AOE ablation, curriculum, masking, BC-PPO, transfer, league, BR | `train_ppo.py` (+ `experiments/run_*.sh`, `experiments/run_br.sh`) | `evaluate.py` |
| MCTS budget sweep | — | `evaluate.py`, `experiments/run_e1_*.sh`, `analysis/merge_e1.py` |
| Ξ measurement and ladders | `xi_measure.py`, `experiments/run_xi_*.sh` | `analysis/analyze_xi_rev4.py` |
| Training conditions (S, A, N, O, R) | `experiments/training_conditions/train_conditions.py`, `run_all.sh` | `experiments/training_conditions/eval_conditions.py` |
| Race for the Galaxy | `experiments/rftg/{fetch_engine.sh, build.py, rftg_lab.c, run_e5.sh}` (engine fetched at commit eedc94a) | same |
