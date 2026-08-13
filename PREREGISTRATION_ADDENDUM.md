# PREREGISTRATION ADDENDUM v2 — E1–E5 (English digest of the locked original)

> This is a faithful English digest of the locked Korean original
> (`PREREGISTRATION_ADDENDUM.md`, LOCKED 2026-08-06 13:4x KST, before any
> E1–E5 result was viewed; SHA-256 of the original:
> `debf53c00463cbd768a546261ebcd096431613bf32633098051a51ca0e342aea`).
> Post-lock changes were recorded only in the A7 deviation log, translated in
> full below. The original is available to the editors on request.
> This addendum extends `PREREGISTRATION.md` (locked 2026-08-04); it governs
> the experimental program after Fork B was triggered.

**Decision authority.** The advisor delegated autonomous execution of the
revision plan (2026-08-06). The eight open decisions of the internal plan were
fixed as recommended, all before viewing the corresponding results: ① plan
approved ② two-level Ξ decomposition (Ξ_total + Ξ_choice) ③ E1 3200-sims gate
(CI-based automatic rule) ④ league 3 generations × 3 seeds + BR gap, NFSP
skipped with reasons stated in the letter ⑤ MCTS single determinization kept +
PIMC-K diagnostic cell ⑥ AVA Wharf valuation left unfixed and disclosed
⑦ cross-audit replaced by the self-audit system (change ledger + 67 pinned
tests) with open verification at the lab meeting ⑧ scripted agents subject to
the floor check (A6).

**Common protocol (Protocol v2, all newly published numbers).**
`--rotate_seats` (6 permutations) + paired-deck seeding (same deck replayed
under all 6 seatings) + `--eval_greedy` + tie = win for all tied + Wilson 95%
CI + per-agent aggregation. Game counts are multiples of 6 (n=300 standard
cells, n=996 cheap rows). **Champion selection rule (fixed before viewing
results): the final checkpoint of standard self-play seed 0**
(`std_sp_full_s0/checkpoints/ckpt_final.pt`, step 5,013,504).
Multiple comparisons: one confirmatory endpoint per experiment, Holm-corrected
within family; everything else is descriptive (CIs, no significance language).

## A1. E1 — MCTS truncation & budget sensitivity

Cells (all PPO champion + MCTS + AVA(ε-off), Protocol v2, n=300):
truncation axis sims=200 × depth ∈ {100, 200, ∞}; budget axis depth=∞ ×
sims ∈ {50, 100, 200, 800}; named diagnostics (margin leaf, AVA-heuristic
leaf, PIMC K=5) excluded from the main table; monotonicity anchors
(MCTS + 2×AVA at sims 50/800).
**H1a**: MCTS win-rate difference depth ∞ vs 100 at sims=200 (two-sided .05).
**H1b (primary)**: per-game VP margin (PPO−MCTS) has negative slope in
log₂(sims) (OLS, deck-cluster-robust SE). A crossover is declared only if the
fitted curve crosses 0.5 inside the tested range and the largest-budget cell's
95% CI excludes 0.5. **3200-sims extension gate**: run sims=3200 only if the
Wilson upper bound of PPO's win rate at (800,∞) is < 0.75 or the H1b slope CI
excludes 0 with extrapolated crossing ≤ 12,800 sims. **Baseline identity
clause**: "MCTS" in the cross-play/league tables is fixed at (sims=200,
depth=100, sign leaf, single per-move determinization); no post-hoc promotion
of diagnostic variants.

## A2. E2 — Curriculum × AOE factorial

Stages {1,2} × {standard, aoe_ablation} × 5 seeds = 20 runs (5M steps,
unmodified trainer) + stage 3 = the existing std/abl full-game runs.
**H2 (primary)**: common-opponent deficit × stage interaction on per-game VP
margin vs 2×AVA (mixed-effects, seed random effect; n=996/cell).
Joint primary (E3-linked): median Ξ_total ordered stage1 < stage2 < stage3
(Jonckheere–Terpstra, game-cluster permutation). Descriptive: two-way
cross-environment cross-play, role distributions, retrospective checkpoint
curves, fine-tuning transfer (abl-trained stage-3 seed 0 continued in the
standard environment; steps to reach the std arm's vs-AVA margin).

## A3. E3 — Direct Ξ measurement

Same-state counterfactual contrast (no before/after TD form). State bank
≥500 states after role selection, stratified by round tercile × role, source
game recorded. **One-phase deviation**: the counterfactual applies to that
phase only, dynamics restored at phase end (snapshot immediately before role
selection). Branches: selector-only (= ablation semantics) → **Ξ_total**;
non-selectors forced to a default action → **Ξ_choice**;
**Ξ_material ≡ Ξ_total − Ξ_choice**. Default action (locked): pass if legal,
else the minimum-index legal action. Rollouts: K=48 paired continuations under
common random numbers, proxy policy ε=0.1 AVA; win-probability and VP scales
both reported. **H3 (primary)**: median non-selector Ξ_total > 0 in the
standard environment (Wilcoxon, clusters = source game, α=.05).
**Null checks (gates; any failure blocks all Ξ reporting until repaired and
re-locked)**: (1) same estimator inside the ablation environment ≈ 0;
(2) same-branch contrast (standard vs standard, same CRN) exactly 0;
(3) **Craftsman placebo**: the one role whose non-selectors structurally have
no in-phase decision must give Ξ_choice ≡ 0.

## A4. E4 — Process metrics & archetypes

Per-game JSONL from Protocol v2 evaluations; engine counter extensions are
observer-only and must pass the bit-identical replay test. **Archetype
clustering uses a pre-split 50/50 discovery/confirmation partition** — cluster
count and features fixed on discovery, reported statistics from confirmation
only. All descriptive.

## A5. E5 — League + profile-restricted best response

League: population {Random, AVA, BC, BC-PPO, PPO generations}, PFSP,
3 generations × 5M × 3 seeds; MCTS evaluation-only. **BR gap (primary)**:
PPO best response trained against the frozen (champion, champion) profile
(5M, ≥2 seeds), evaluated at n=996 Protocol v2. Verdict bands: BR win rate
≥ 0.40 → "exploitation found"; ≤ 0.36 → "not found at this budget"; else
"inconclusive". The word "unexploitable" is banned (three-player,
general-sum). Ratings: Plackett–Luce with explicit tie handling + raw payoff
rows. NFSP: not run (fictitious-play convergence arguments do not apply to
three-player general-sum); re-registered separately if requested.

## A6. Scripted agents (conditional) — floor check

shipping_rush / factory_rule_based / trade_building enter the pool only if
they beat 1/3 vs 2×Random and are not 0.00 vs 2×AVA (n=300).
**Result (pre-lock smoke, `results/rerun_20260804/orphan_smoke/`)**:
trade_building admitted (0.733 / 0.100); shipping_rush and factory_rule
excluded (0.000 vs 2×Random — non-functional in the current environment).

## A3-S. Ξ strength ladder (proxy-strength) — predictions pre-registered

Motivation (first author): Ξ_choice is policy-relative; a single-proxy table
is only "value to ε-AVA". **rev 2** (after viewing the first ladder's null
result, recorded as a methodology correction): the first design swapped the
whole three-seat policy per rung, changing two roles at once — the
**yardstick** (rollout value estimator) and the **harvester** (who exercises
in-phase opportunities). Changing the yardstick changes the measuring scale,
which plausibly explains the null. Correction: fix the yardstick and vary
only the harvester — Ξ(π_harvest ; π_ref). The first run is kept on record as
"scale not fixed", not discarded.

**Reference-policy convention (rev 3, fixed after viewing both, disclosed):**
both candidates are non-learned, documented, seed-reproducible; the PPO
champion is excluded as a reference (a learned artifact would make the
benchmark quantity drift). Measured precision differed by ~2×:

| π_ref | Ξ_total VP | SE | win-prob SE | cluster p (win/VP) |
|---|---|---|---|---|
| **ε-AVA (ε=0.1)** | +0.509 | **0.094** | **0.0030** | 2.9e-4 / 3.1e-5 |
| AVA-greedy | +0.410 | 0.186 | 0.0053 | 0.013 / 0.047 |

A stochastic reference averages V̂ over a trajectory distribution and smooths
the state function. **Decision**: headline = Ξ(π_ref = ε-AVA, ε=0.1, seeded);
robustness replicate = AVA-greedy. Both pass H3 at α=.05, so no conclusion
depends on the choice; the manuscript states that the choice was made after
viewing both.

## A3-S rev4. Same-algorithm strength ladder — predictions pre-registered

Motivation: advisor feedback that (i) "Ξ_choice grows with skill" is only
warranted for improvement toward the global optimum, and (ii) a
strength knob **within one algorithm** is more convincing than comparisons
across heterogeneous algorithms. Re-examination of rev2 data showed the
ε-AVA vs AVA-greedy pair is unusable as a strength knob — the two policies
take identical in-phase actions in 93.3% of states — and the rev2
skill-dependence claim rested on a single borderline contrast between the two
most heterogeneous algorithms.

Design: state bank n=2,000 (seed 11, independent of rev2), yardstick fixed =
AVA-greedy, K=48, shared CRN. **Ladder A** (search budget): MCTS at sims
{50, 100, 300, 800}, depth ∞. **Ladder B** (training progress): std seed-0
checkpoints 0.5M/1.5M/2.5M/5M. **Rung C** (dissociation witness): the
ablation-trained final policy. **Primary endpoints (Holm family of 2)**:
β_A = slope of Ξ_choice in log₂(sims), game-cluster bootstrap 95% CI
(B=10,000); β_B likewise in log₂(training steps), with the null outcome
pre-declared as equally reportable ("strength gains need not translate into
channel competence"). Validity gate: the Craftsman placebo must be exactly 0
on every rung. **Pre-declared artifact risk**: with a weak fixed yardstick, a
strong harvester's moves whose value requires strong continuation play are
under-credited; defense = replicate top rungs under a strong (PPO) yardstick
and check order preservation.

## A7. Deviation log (post-lock; translated in full)

| When | What | Why |
|---|---|---|
| 2026-08-08 22:3x | **Reporting priority fixed (advisor): win rate primary, VP margin auxiliary.** Registered primary endpoints (VP-margin trend/deficit) are *kept*, not swapped; every headline conclusion adds the win-rate-scale test, and the text leads with win rate. Empirical basis: E2 deficits significant on the win-rate scale at all stages; lesion DiD stronger on win rate (p=.0034 vs .038); r=0.926 between the scales over 40 agent-matchup points. | Advisor feedback; a reporting convention, not an endpoint change |
| 2026-08-08 22:3x | **E2 seed audit (advisor request).** All 6 cells × 5 seeds: Grubbs and Shapiro all pass; the stage-2 drop is a shift of the whole distribution, not an outlier; leave-one-out range [+7.6,+16.1]. No extra seeds needed. | Outlier check |
| 2026-08-08 12:4x | **rev4 β_A null verdict withdrawn — yardstick artifact confirmed.** The initial defense comparison wrongly compared raw numbers across different yardsticks (the same scale error rev2 was created to fix; caught by the first author). Upgraded defense: refit β_A on the strong yardstick — β_A = +0.032 [+0.012, +0.054], p=0.0022 (vs +0.006, p=0.71 on the weak yardstick), not explainable by scale ratio. **Verdict: the registered β_A null was an artifact of a weak yardstick failing to realize a strong harvester's choice value; skill dependence of Ξ_choice is real under a strong reference.** New caveat registered: yardstick–harvester similarity bias; interpret within-ladder slopes only. | Correction of a registered verdict (yardstick dependence) |
| 2026-08-08 02:5x | rev4 yardstick-replication run on the full 2,000-state bank instead of the registered 504-state subset (same seed/CRN → fully paired; strictly more precise). | Strengthens the artifact test |
| 2026-08-06 13:50 | E3 CRN detail: proxy ε-streams split per player (selector stream identical across branches). Before viewing main results; estimator unchanged. | Variance reduction (pairing quality) |
| 2026-08-06 14:2x | E3 stage-3 first run lacked source-game IDs → cluster test impossible. Fixed and **rerun under the identical protocol**; official numbers are from the rerun. First-run viewing recorded (H3a direction passed). | Cluster specification compliance |
| 2026-08-08 05:4x | **League gen2–3 PFSP weighting f_hard → f_var.** Gen-1's hardness weighting assigned ~87% of episodes to a zero-signal opponent (champion, win rate 0). Gen 2–3 rerun with variance weighting; gen 1 reported as the pathology. | Measurability of the registered endpoint |
| 2026-08-07 22:0x | **BR third attempt: warm start also collapsed → fine-tuning hyperparameters.** BR runs only: `--ent_coef 0.0 --lr 1e-4` (CLI-only change). All other runs untouched. | Measurability of the BR gap |
| 2026-08-07 20:3x | **Scratch BR invalid → champion warm start.** Random-init BR never won a single game in 5M steps (constant −1 reward → no advantage signal). Registered thresholds presuppose a competitive BR, so re-run warm-started; the scratch run is reported as a side finding. | Precondition of the registered verdict |
| 2026-08-06 23:0x | **Builder follow-up (exploratory, outside registration)**: 400 extra states for the one role with an unstable sign; −0.47 VP, judged negative at proxy level. Marked exploratory. | Resolves an open sign question |

Pre-lock design history (transparency): the estimator's first smoke caught a
"counterfactual persists past the phase" defect via the zero checks → fixed to
one-phase deviation before locking. Smoke numbers are never cited in the
manuscript.

## A8. C2 re-measurement — policy representation (predictions pre-registered 2026-08-09)

The observation-masking question is the one original claim not yet re-measured
after the corrections (the original comparison sat on the floor because both
arms failed to learn). Design: standard environment, self-play, 5 seeds ×
{full observation, opponent-masked (`--obs_mode self_only`)}; masking zeroes
the opponent blocks and keeps the 293-dim layout, so architecture, action
space, and hyperparameters are identical. **Primary endpoint**: common
opponent (2×AVA), Protocol v2, n=996, seed-level Welch t. Registered
interpretations: masked arm significantly lower → representation requirement
confirmed; no difference → the information is unnecessary or substituted.
Either way is reported.

### A8 deviation — a third outcome, outside both registered readings (2026-08-10)

The measured direction fit neither registered scenario: the masked arm was
significantly **higher** (0.981 vs 0.914, Welch p=0.0001, complete separation,
d=−4.89). Reported exactly as returned, flagged as outside the registered
scenarios. **Exploratory addition**: head-to-head play between the two arms
(seat-wise observation modes added to the wrapper; observer-only, 70 tests
pass): masked vs 2×champion 0.347 [0.318, 0.377], champion vs 2×masked 0.303
[0.275, 0.332] — direct play is even, so the common-opponent gap reflects how
each arm handles the heuristic, not absolute strength. Verdict: the
representation requirement is not supported at this budget.
