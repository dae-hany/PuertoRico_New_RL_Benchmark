# Protocol: role-selection analyses and diagnostic experiments (main §VI-C, §VI-D, §VII-C to §VII-E; Supplementary §15 to §17)

This is an English translation of the protocol of the four experiments that the final revision added. The original, in Korean, is `docs/original/PROTOCOL_ROLE_SELECTION.ko.md`. It was written on 2026-10-01 and fixed by a git commit and its SHA-256, `7022235c0616d4f01a0cad04bf4f8e2b3de22289b2b619dd2c1f215cc7ee2750`, before any of the experiments was run. Every run records this hash in its `manifest.json`. Changes after that point are recorded as deviations D7 to D9 in `docs/DEVIATIONS_REV2.md`. Paths are given here in the layout of this repository; the original names the folders of the working tree (`paper/rev2_role_choice/measurements/` is `experiments/role_selection/`, and `paper/revision2/claude/experiments/` is `experiments/training_conditions/` with its results in `results/training_conditions/`).

| Part | Experiment | Folder |
|---|---|---|
| A | Role-selection analysis (exploratory bank and confirmatory bank) | `experiments/role_selection/role_choice/` |
| B | Training role selection alone (RS) | `experiments/role_selection/rs_training/` |
| C | Rollout-based selectors | `experiments/role_selection/rollout_selector/` |
| D | Evaluation against intermediate opponents | `experiments/role_selection/opponent_ladder/` |

## 0. Nature of the study and what had been seen

- All four experiments are post hoc analyses, designed after the prespecified endpoints of Q1, Q2, the curriculum, the lesion, the training conditions (E3), E2, and E4 had been seen. The preregistration (`docs/PREREGISTRATION*.md`) and the protocol of the training-condition experiment (`docs/PROTOCOL_TRAINING_CONDITIONS.md`) are not changed.
- Until this document was committed, none of the following had been computed: the new endpoints of part A (cross-fitted losses, preference reversals, policy losses split by reversal states), the D version on the E4 bank, the confirmatory bank, and any result of parts B, C, and D.
- Related values that had already been computed: Adv_S, Adv_A, Sel of E4 and their contrasts (reported in the Supplementary table of E4), and the values `picks_best_by_win_S` and `picks_best_by_win_A` that `analyze_roles.py` wrote into `roles.json` (the rate at which the policy's selection agrees with the best role chosen on the same rollouts, first reference policy). Whether anyone looked at these rates is not recorded. They are subject to selection bias and are not used for any endpoint.
- The confirmatory hypotheses (§A9) apply only to the confirmatory bank. Every value on the E4 bank is labeled exploratory.

## A. Role-selection analysis

### A1. State banks

**Exploratory bank**: the E4 bank `results/training_conditions/bank/bank.pkl` (SHA-256 `5d6b83ce…`, 504 states, 125 games, stratified sample).

**Confirmatory bank** (new, `make_bank.py`):
- 250 source games, game number g = 0 to 249, deck seed = 20265000 + g.
- The policies of the seats are those of `phase_bank.seat_agents`. If g is even, the archived SP-PPO policy (standard policy of curriculum stage 3) of seed (h + i) mod 5, with h = g/2, plays seat i greedily. If g is odd, three copies of ε-AVA play (seed = deck seed × 10 + i).
- Every role-selection point of a game (the decision that selects a role in phase `END_ROUND`) is recorded as a candidate (`phase_bank.play`), and four candidates per game are drawn uniformly at random without replacement. The draws use one `random.Random(20265999)` in the order of the game numbers, calling `rng.sample(range(number of candidates), 4)` for each game.
- The states are numbered 0 to 999 in the order (game number, candidate number).
- A second replay saves the environment snapshots and checks that the state hashes of the two replays agree (as `phase_bank` does).
- The boundaries of the thirds of the game are set, for each profile, from the rounds of the states drawn into the bank (the formula of `phase_bank.sample`). They are used for descriptive statistics only.

### A2. Versions and reference policies

- Reference policy r: the archived SP-PPO policies of seeds 0 to 4 (`ppo_std_s0` to `ppo_std_s4`), greedy. r makes the selector's decisions in the phase, the non-selectors' decisions in version S, and the continuation of all three players after the phase (`phase_lib.run_phase`, `phase_lib.rollouts`).
- Version b:
  - S: the standard phase, non-selectors play r.
  - A: the selector-solo phase (one phase of the AOE ablation engine), no non-selector.
  - D: the standard phase, non-selectors take the default action d1 (`common.default_preserving`). This is `D1` of `phase_lib.BRANCHES`.
- Every version is computed with `phase_lib.branch_outcomes(snapshot, role, selector, branch, seed, K)`. The phase seed is 20264000 + state number on the exploratory bank (as in E4) and 20267000 + state number on the confirmatory bank. The rollout seed is phase seed × 1000 + k, k = 0 to 47 (K = 48). All roles and versions of a state use the same seeds.
- Exploratory bank: S and A reuse the stored scores of E4 (`results/training_conditions/role_values/ppo_std_s*.jsonl`), and only D is computed. Confirmatory bank: S, A, and D are all computed.
- The engine and the environment code are not changed.

### A3. Scales

- Primary: the selector's win indicator (ties count as wins for all tied players, `common.winners_of`). This is the scale of the training reward and of the "win rate" of the manuscript.
- Secondary: the selector's VP minus the higher VP of the two opponents (VP margin).
- Unfinished rollouts are excluded from the means, and their number is reported.

### A4. Notation

- Φ(s): the legal roles in state s. m_b^f(s, φ): the selector's mean value over the rollouts of half f in version b. Half f = 1 holds k = 0 to 23, f = 2 holds k = 24 to 47, and −f is the other half.
- T_b^f(s) = the argmax set {φ ∈ Φ(s) : m_b^f(s, φ) = max_ψ m_b^f(s, ψ)}. The comparison is exact on integer sums (if the number of finished rollouts in a half differs between roles, means are compared with a tolerance of 1e-12).
- Value of a set: m(T) = the mean value of the roles in T. A tied set stands for a uniform mixture.

### A5. Endpoints

Every state-level value is the mean over the two halves, and every bank-level value is the mean over the states (equal weights) and the reference policies.

**Primary endpoints (co-primary)**
- R_A(s) = ½ Σ_f [ m_S^{−f}(T_S^f) − m_S^{−f}(T_A^f) ]
- R_D(s) = ½ Σ_f [ m_S^{−f}(T_S^f) − m_S^{−f}(T_D^f) ]

**Scale endpoints**
- R_U(s) = ½ Σ_f [ m_S^{−f}(T_S^f) − mean_{φ∈Φ(s)} m_S^{−f}(φ) ]
- The ratios R_A/R_U and R_D/R_U (ratios of the bank-level values)

**Preference reversals (descriptive)**
- b-reversal in half f: T_b^f ∩ T_S^f = ∅. Reversal rate P_rev,b = ½ Σ_f 1[reversal].
- Noise baseline N_S = 1[T_S^1 ∩ T_S^2 = ∅]. Cross-half disagreement X_b = ½ Σ_f 1[T_b^f ∩ T_S^{−f} = ∅]. Noise-corrected index Δ_b = X_b − N_S.
- Stable reversal: C_S = T_S^1 ∩ T_S^2 and C_b = T_b^1 ∩ T_b^2 are both nonempty, and C_S ∩ C_b = ∅.
- Conditional loss in reversal states: the mean (ratio of sums) of m_S^{−f}(T_S^f) − m_S^{−f}(T_b^f) over the (s, f) with a b-reversal in half f.
- States that matter for the decision: states in which m_S^f is not constant over Φ(s) in half f. Their share, and the reversal rate among them.
- Role pairs involved in reversals: for each b-reversal of half f, weight 1/(|T_b^f| |T_S^f|) on the pair (role of T_b^f → role of T_S^f).

**Policy level**
- Selection φ_μ(s) of policy μ (one greedy call in the stored state).
- Reg_μ(s) = ½ Σ_f [ m_S^{−f}(T_S^f) − m_S^{−f}(φ_μ(s)) ].
- Loss in reversal states Reg_μ^{rev,b}: the mean (ratio of sums) of m_S^{−f}(T_S^f) − m_S^{−f}(φ_μ) over the (s, f) with a b-reversal in half f. The loss in the other states, Reg_μ^{non,b}, is defined in the same way.
- Decomposition of a group contrast: the difference of Reg between groups g1 and g2 is divided into the contribution of the reversal (s, f) and that of the other (s, f). Each contribution is the sum of the differences over its (s, f) divided by the total number of (s, f), and the two contributions add up to the total difference.
- Selection rates in reversal states: P(φ_μ ∈ T_S^f) and P(φ_μ ∈ T_b^f) over the states with a b-reversal in half f.
- Policy groups: `arch_standard` (5 archived standard policies), `arch_selector_only` (5 archived no-AOE policies), `new_standard` (S), `new_selector_only` (A), `new_nonselector_default` (N), `new_ownphase_default` (O), `new_random_phase` (R), `ava_greedy` (AVA). Labels and checkpoints are those of `experiments/training_conditions/policies_choice.json`.
- Contrasts: arch_selector_only − arch_standard, new_selector_only − new_standard, new_nonselector_default − new_standard, new_ownphase_default − new_standard, new_random_phase − new_standard, ava_greedy − arch_standard, each decomposed by A-reversals and by D-reversals.
- Learning curves: Reg, Reg^{rev,A}, Reg^{rev,D} of the 11 checkpoints of each of the 25 E3 training runs (`results/training_conditions/train/<condition>_s<k>/checkpoints/ckpt_*.pt`, the last being `ckpt_final.pt`) and of the 4 archived checkpoints of SP-PPO-0 (0.5M, 1.5M, 2.5M, final). Descriptive.
- Reg of the RS learners (part B). Descriptive.
- As a sensitivity analysis, the values without the pairs of an evaluated policy and the reference policy of the same seed (archived standard k with reference ppo_std_sk).

**Sensitivity analyses and descriptive statistics**
- R_A, R_D, R_U over the choice set Φ(s) \ {Mayor}.
- Every value of A5 on the VP-margin scale.
- R_A, R_D, R_U, P_rev by reference policy, by collection profile, and by third of the game.
- The prespecified endpoints of E4 (Adv_S, Adv_A, Sel and their contrasts), computed on the confirmatory bank with the same definitions.
- Natural-frequency reweighting of the exploratory bank: replaying the 126 source games of the E4 bank with the same seeds (`phase_bank.play`, metadata only) gives the number of candidates N_c in each cell, and R_A, R_D, R_U are computed with state weights proportional to N_c/14.

### A6. Rule for the example state of the main paper

Among the stable A-reversal states of reference policy `ppo_std_s0` on the confirmatory bank, the state whose R_A(s) is the median of these states (the lower median for an even number) is chosen. Ties go to the lowest state number. For every legal role of this state, m_S, m_A, and m_D computed from all 48 rollouts are reported. If there is no stable A-reversal state, no example is given.

### A7. Uncertainty

- Nonparametric bootstrap with 20,000 replicates, RNG seed 20261011.
- Each replicate resamples the source games with multinomial weights, carried over to the states (state weights normalized), and the 5 reference policies with replacement. Policy-level values resample the policy seeds within each group, independently for each group (the structure of `analyze_roles.py`).
- In a contrast, the two groups share the weights of the source games and the draw of the reference policies.
- Ratios and conditional means are computed in each replicate as ratios of weighted sums.
- 95% percentile intervals are reported.

### A8. Checks (if one fails, the analysis stops and the failure is recorded)

- C1, reproduction of S: on the exploratory bank, with reference `ppo_std_s0`, version S is computed again for every legal role of states 0 to 9 and must match the stored scores of E4 rollout by rollout.
- C2, Craftsman: on both banks, for every reference and state, the D and S scores of Craftsman must match rollout by rollout.
- C3, voluntary phases: on both banks, for every reference and state, the D and A scores of Settler, Builder, and Trader must match rollout by rollout. On the confirmatory bank, the hashes of the end-of-phase states are compared as well.
- C4: the number of unfinished rollouts is reported.
- C5: the point estimates of Adv_S, Adv_A, and Sel (win scale) that the new analysis program computes on the exploratory bank must equal those of `roles.json` to six decimal places.
- Before it reads the real data, the analysis program is tested on synthetic data (`test_analyze.py`: R ≈ 0 when two versions have the same value structure, recovery of a planted loss when reversals are planted, handling of ties, and the shape of the bootstrap).

### A9. Confirmatory hypotheses and decisions (confirmatory bank, win scale)

- H1: R_A > 0
- H2: R_D > 0
- H3: Reg^{rev,A}(arch_selector_only) − Reg^{rev,A}(arch_standard) > 0
- One-sided bootstrap p = (1 + #{replicates ≤ 0}) / (1 + 20,000). Holm step-down procedure, familywise error rate α = 0.025 (one-sided). Holm-adjusted p-values are reported.
- Informativeness condition: if the lower end of the 95% interval of R_U is at or below 0, the noise of the role values is too large, and no directional interpretation of H1 to H3 is reported.
- Decision categories (each hypothesis): detected (rejected after Holm adjustment); not detected (not rejected; the upper end of the 95% interval is reported as the largest value compatible with the data, and no equivalence is claimed); negative direction (upper end of the 95% interval below 0; reported with the noise diagnostics and not interpreted substantively).
- All other values are reported as descriptive statistics with intervals, without statements of significance.

(Note added in translation: these H1 to H3 are the hypotheses of this protocol and are unrelated to the hypothesis H2 of the preregistration.)

### A10. Order of execution and resources

1. This protocol, `analyze.py`, and `test_analyze.py` are committed.
2. C1 is run.
3. The D version of the exploratory bank (5 references) is computed.
4. The confirmatory bank is built, and its S, A, and D versions (5 references) are computed.
5. The policies' selections are recorded on both banks (36 policies, checkpoints, RS learners).
6. After C2 to C5 are checked, `analyze.py` is run without modification. The results of the exploratory bank may be seen before the computation of the confirmatory bank ends, and this document and the program are not changed after they are seen.

At most 64 workers are used, and the load is checked with `uptime` before a run. If the server cannot process the five references within two days because of its load, the reference policies of the confirmatory bank may be reduced to seeds 0 to 2, a decision that must be recorded as a deviation **before any result is seen**.

## B. Training role selection alone (RS)

### B1. Question

When every action within the phases is made by the same fixed policy and a learner learns only to select roles, does the role selection learned where the opponents use the opportunities normally in the phases that the learner selected, or the one learned where they take the default action, do better in the standard game?

### B2. Environment and fixed policy

- The standard three-player game (`train_ppo.make_env`, `auto_seed_base` = seed × 1,000,000 + environment number × 100,000).
- Fixed policy F: SP-PPO-0 (`results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt`), greedy.
- The learner's seat: drawn for each game from 0 to 2 by `keyed_uniform("rs-seat", seed, environment number, game number)`.
- The learner's role selection: the learning network (below). The learner's actions within the phases: F. Every decision of the two opponents: F. The replacements of the conditions below take precedence.

### B3. Conditions

- RS-S: no replacement.
- RS-D: in the phases that the learner selected, the decisions of the two opponents are replaced with d1 (`default_preserving`).
- RS-Rnd: in each phase (whoever selected it), if `keyed_uniform("rs-rnd", seed, environment number, game number, round, role name) < 1/3`, the decisions of the two opponents in that phase are replaced with d1. The expected share of replaced phases is 1/3, as in RS-D, but it is not linked to the learner's selection.
- The previous placement used by d1 is the record of occupation just before the most recent role selection (as in `train_conditions.py`).

### B4. Learner and training settings

- Network: `PPOAgent(obs_dim=293, action_dim=200)`, randomly initialized (`torch.manual_seed(seed)`). It is called only at role selections, and the legality mask leaves only the role actions.
- During training it acts stochastically and stores only the role-selection transitions (observation, action, log probability, value, mask). The reward is the learner's reward that the environment gives at the end of the game, and the rewards before that are 0.
- Hyperparameters: lr 3e-4 (linear decay), n_epochs 10, batch 512, clip 0.2, ent 0.01, vf 0.5, γ = 1, λ = 0.95, max_grad_norm 0.5, 8 environments × 256 learner transitions per update = 2,048 transitions per update. GAE and the PPO update are `train_ppo.compute_gae` and `train_ppo.ppo_update` unchanged.
- Seeds: 0 to 7 per condition (24 runs). Two threads per run.
- Checkpoints: every 10% of the budget, the last being `ckpt_final.pt`.

### B5. Pilot and rules fixed in advance

The pilot measures two things without updating a learner.
1. Baseline win rate: the win rate, against two copies of F, of an agent that selects roles uniformly at random among the legal roles and plays F within the phases (standard game, decks 20269000 to 20269099, learner seats 0 to 2, 300 games).
2. Throughput: learner transitions per hour when the training loop runs for 30 minutes in the RS-S setting (updates included, seed 0).

Rules:
- If the baseline win rate is below 0.05, the two opponents are replaced by greedy AVAs (the learner's actions within the phases remain F). In that case the primary opponents of the evaluation also become two AVAs.
- Budget (learner transitions) = min(1,000,000, throughput × 20 hours rounded down to a multiple of 50,000). If this is below 200,000, it is set to 200,000. The three conditions use the same budget.
- The results of the pilot and the budget are recorded in `experiments/role_selection/rs_training/PILOT.json` and committed before training starts.

### B6. Evaluation and endpoints

- Evaluated agent: the learner (greedy) selects the roles, and F acts within the phases.
- Primary opponents: two copies of F (two AVAs if the rule of B5 applies). Standard game, decks 20266000 to 20266165, six seatings (996 games), greedy. Because the opponents are copies of a deterministic agent, the intervals are computed over distinct games (second revision, D1).
- Secondary opponents: two AVAs, and the four opponent pairs of part D.
- Reference points: F's own role selection (three copies of F), and uniformly random role selection with F within the phases.
- **Primary endpoint**: the difference in win rate against the primary opponents, Δ1 = WR(RS-S) − WR(RS-D). Bootstrap (seeds resampled with replacement within each condition, decks shared, 20,000 replicates, seed 20261012) for the 95% interval and the two-sided p. The decision categories are the three categories of A9 (α = 0.05 two-sided, a single test).
- Prespecified secondary endpoints (intervals only): Δ2 = WR(RS-Rnd) − WR(RS-D), Δ3 = WR(RS-S) − WR(RS-Rnd), the same contrasts against the secondary opponents, Reg, Reg^{rev,A}, Reg^{rev,D} on both banks, and learning curves (bank measures only; the win rate against the primary opponents is not computed for the checkpoints).
- Rule of interpretation: if Δ1 is detected and the lower end of the interval of Δ2 is above 0, we write that "role selection learned without experiencing the opponents' response to one's own selection is costly in the standard game". If only Δ1 is detected, we write that it cannot be distinguished from the effect of learning against weaker opponents. If Δ1 is not detected, it is used, together with R_D, as evidence that the training environment of the role selection hardly explains the deficit of N. In every case, the limitation that the visited states differ is stated.

## C. Rollout-based selectors

- Selector G_b, b ∈ {S, D1, A}: at each of its role selections, it runs `phase_lib.branch_outcomes(copy, φ, seat, b, σ, 24)` on a copy of the current environment for every legal role φ. The reference policy is `ppo_std_s0` (= F). σ is the integer part of `keyed_uniform("rc-sel", deck seed, seat, round)` × 2^31. A selector selects a role only once per round, so σ differs between its role selections.
- Selection rule: the role with the highest mean win indicator of the selector. Ties go to the higher mean VP margin, then to the lower role number.
- Actions within the phases: F. Opponents: two copies of F.
- Games: decks 20268000 to 20268099, selector seats 0, 1, and 2 (the two opponents are the same deterministic policy, so the other seatings give the same games). 300 games per version.
- Reported (descriptive): win rate and VP margin per version, and the differences S − A and S − D1 paired by deck and seat (deck bootstrap 95% interval, seed 20261013).
- Run after the computations of part A.

## D. Evaluation against intermediate opponents

- Opponent pairs (fixed before any evaluation result was seen):
  - O1: two copies of `ckpt_00507904.pt` of SP-PPO-0
  - O2: `ckpt_01507328.pt`, two copies
  - O3: `ckpt_02506752.pt`, two copies
  - O4: one greedy AVA and SP-PPO-0 (`ckpt_final.pt`)
- Evaluated policies: the 25 E3 policies (`ckpt_final.pt`), the 5 archived standard policies (`std_sp_full_s*`), the 5 archived no-AOE policies (`abl_sp_full_s*`), and the 24 RS learners (as evaluated agents).
- Standard game, decks 20266000 to 20266165, six seatings (996 games), greedy, no replacement.
- Reported (exploratory): win rate and VP margin per group of policies; the contrasts S − A, S − N, N − O, N − R, archived standard − archived no-AOE, and RS-S − RS-D (for each opponent pair, 95% interval from a bootstrap over seeds and decks, seed 20261014). Seed 0 of the archived standard policies is the lineage of opponents O1 to O3, so the values without this seed are also reported.
- Win-rate intervals against copies of a deterministic agent (O1 to O3) are computed over distinct games.

## E. Common rules

- After the results are seen, the states, reference policies, K, halves, endpoints, scales, weights, opponent sets, budgets, and seeds are not changed, and no state or seed is added.
- Every run records its arguments, the git HEAD, and the SHA-256 of this document, of the sources, and of the input files in `manifest.json`, and leaves a completion marker file (`DONE`).
- Long runs fix the number of BLAS threads, progress is monitored through the files they produce, and processes are stopped only by their PID.
- `venv/bin/python -m pytest tests/ -q` (71 tests) is run before and after the runs.
