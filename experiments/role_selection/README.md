# Role-selection measurements (main §VII-C to §VII-E, Supplementary §15 to §17)

This folder holds the code, the specifications, and the results of the four experiments that the final revision added. Their protocol (`docs/PROTOCOL_ROLE_SELECTION.md`, English translation; the original `docs/original/PROTOCOL_ROLE_SELECTION.ko.md` was fixed by its SHA-256 before any of these results existed, and every run records that hash in its `manifest.json`) defines them in four parts.

| Part | Experiment | Folder | Main programs |
|---|---|---|---|
| A | Role selection under three versions of a phase, on the exploratory and the confirmatory state bank | `role_choice/` | `make_bank.py`, `run_branch.py`, `record_choices.py`, `natural_weights.py`, `analyze.py`, `analyze_extra.py`, `test_analyze.py` |
| B | Learners trained to select roles alone (RS-S, RS-D, RS-Rnd) | `rs_training/` | `pilot_rs.py`, `train_rs.py`, `make_specs.py`, `run_rs.sh`, and `eval_matches.py` of this folder |
| C | Rollout-based selectors | `rollout_selector/` | `rollout_selector.py` |
| D | Intermediate opponents | `opponent_ladder/` | `eval_matches.py` of this folder, `focal_main.json`, `opponents.json` |
| (shared) | Paths, agents, and match analysis | this folder | `rc_common.py`, `match_lib.py`, `analyze_matches.py`, `champion_contrasts.py` |

The modules of the training-condition experiment (`experiments/training_conditions/`) and the engine are imported unchanged. Every program is run from the repository root, for example `venv/bin/python experiments/role_selection/role_choice/analyze.py --bank confirm`.

## Results in this folder

| Path | Content | Paper |
|---|---|---|
| `role_choice/results/bank_confirm/` | Confirmatory bank: 1,000 states from 250 games (snapshots and index) | §VI-C, Supp. §15 |
| `role_choice/results/confirm_values/` | Selector's outcome for each state, legal role, version (S, A, D), and reference policy, 48 rollouts each | §VII-C |
| `role_choice/results/e4_d1/` | Default version (D) on the exploratory bank; S and A come from `results/training_conditions/role_values/` | §VII-C |
| `role_choice/results/choices_*.json` | Roles selected by every trained policy on both banks (and by checkpoints, for Supplementary Fig. S7) | §VII-D |
| `role_choice/results/analysis/{confirm,e4}.json` | Output of `analyze.py` | §VII-C, §VII-D, Supp. Tables S26 to S30 |
| `role_choice/results/analysis/extra_rev_minus_non.json` | Output of `analyze_extra.py` (exploratory, `docs/DEVIATIONS_REV2.md` D9) | §VII-D, §VII-E |
| `rs_training/runs/*/` | Training logs, manifests, and final checkpoints of the 24 learners | §VI-D |
| `rs_training/eval/`, `rs_training/analysis.json` | Evaluation games and `analyze_matches.py rs` | §VII-D, Supp. Tables S31, S32 |
| `rollout_selector/results/`, `rollout_selector/analysis.json` | 900 games and `analyze_matches.py selector` | §VII-C, Supp. Table S33 |
| `opponent_ladder/results/`, `opponent_ladder/analysis.json` | Evaluation games against the intermediate pairs and `analyze_matches.py ladder` | §VII-E, Supp. Table S34 |
| `opponent_ladder/champion_contrasts.json` | `champion_contrasts.py` (exploratory, D9) | §VII-E, Fig. 5(c) |

## Re-running the analyses

```bash
venv/bin/python -m pytest experiments/role_selection/role_choice/test_analyze.py -q   # synthetic-data tests
venv/bin/python experiments/role_selection/role_choice/analyze.py --bank e4             # 10 to 15 minutes
venv/bin/python experiments/role_selection/role_choice/analyze.py --bank confirm        # 10 to 15 minutes
venv/bin/python experiments/role_selection/role_choice/analyze_extra.py
venv/bin/python experiments/role_selection/analyze_matches.py rs
venv/bin/python experiments/role_selection/analyze_matches.py ladder
venv/bin/python experiments/role_selection/analyze_matches.py selector
venv/bin/python experiments/role_selection/champion_contrasts.py
venv/bin/python analysis/role_selection_numbers.py                                     # numbers quoted in the text
```

The analyses overwrite the files listed above. The intervals are bootstrap intervals with fixed seeds, so a re-run gives the same numbers. The files also record the hashes of their inputs, whose paths are those of the original working tree.

## Re-running the experiments

The rollouts of part A and the selectors of part C take many CPU hours with 36 to 64 workers. The RS learners take about 7 hours each with two threads. `role_choice/run_stage_a.sh` and `rs_training/run_rs.sh` are the launchers that were used. The intermediate checkpoints of the RS learners and of the training-condition runs are not included, so `role_choice/policies_ckpt.json` and `rs_training/policies_rs_ckpt.json`, which record the roles selected by these checkpoints, can be re-run only after retraining.
