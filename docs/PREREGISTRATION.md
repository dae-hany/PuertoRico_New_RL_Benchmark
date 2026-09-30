# Pre-Registration — Corrected-Code Rerun Suite (ToG-2026-0183 Revision)

Status: **LOCKED 2026-08-04 23:30 KST** — first-author go-ahead received
("승인합니다", 2026-08-04 evening); launch proceeding. Advisor cross-audit of
the WS0 diff (CHANGES.md) to follow post-hoc; any resulting change lands in §8
and, if it affects numbers, triggers a rerun of the affected rows.
Drafted 2026-08-04, after completion of WS0 fix packages 1–3 (see CHANGES.md).

## 1. Purpose and evidentiary rule

All quantitative results in the revised manuscript come exclusively from runs
of the corrected implementation described in CHANGES.md ("single evidentiary
basis"). Numbers from the original submission appear only in the response
letter's defect disclosure and in the appendix old-vs-new comparison table.
This document fixes the run manifest, the evaluation protocol, the statistical
analysis, and the interpretation of both possible outcomes **before** the
first run is launched.

## 2. Code state at launch

- Fix packages 1–3 applied (defects 1–12, 14 of the consolidated list):
  terminal-reward propagation, per-player GAE, egocentric observation,
  greedy evaluation, AVA ε-in-eval, MCTS determinization (per-move,
  single hypothesis), per-game engine RNG / reproducible seeding,
  unified tie rule, mask-engine assert, PBRS Φ(terminal)=0, ablation
  docstring, in-training eval 500 games.
- Unit tests: `tests/test_training_fixes.py` (7), `tests/test_eval_fixes.py`
  (9), full suite green (43 passed).
- The exact commit hash of the tree used for every run in this suite:
  `COMMIT: a33df91` ("fix: Mayor-phase deadlock"; engine rule semantics unchanged from 4685e6e — includes the reverted false-positive audit and the deadlock fix).

## 3. Run manifest (14 training runs, 5M steps each, paper hyperparameters)

| # | env      | training_mode | obs_mode  | seeds | answers |
|---|----------|---------------|-----------|-------|---------|
| 1–5   | standard | self_play    | full      | 0–4 | RQ1 learnability (C3 premise) |
| 6–10  | ablation | self_play    | full      | 0–4 | RQ3-C3 contrast cell |
| 11    | standard | fixed_random | full      | 0   | RQ1 stationary control |
| 12    | standard | fixed_random | self_only | 0   | RQ3-C2 grid |
| 13    | standard | self_play    | self_only | 0   | RQ3-C2 grid |
| 14    | ablation | fixed_random | full      | 0   | 2×2 factorial missing-cell pilot |

Common settings: `--total_timesteps 5_000_000`, defaults otherwise
(`gamma 1.0, n_steps 2048, num_envs 8, lr 3e-4, batch 512, epochs 10`),
`--eval_episodes 500`, `--eval_interval 100_000` (in-training monitoring only;
100k instead of the 50k default to bound eval overhead at 5-way GPU
concurrency), `--seed` = seed column (env deals derive from it via
`auto_seed_base`). Runs 11–14 are single-seed pilots; C2/factorial cells get
their remaining seeds (to n=5) after the pilot power analysis (§5), within the
same protocol. GPU placement: rows 1–5 on cuda:0; rows 6–10 then 11–14 on
cuda:1. Launcher scripts: `run_rerun_gpu0.sh`, `run_rerun_gpu1_batch1.sh`,
`run_rerun_gpu1_batch2.sh`.

Baseline reruns accompanying the suite (CPU): AVA row (ε off) at 1,000 games
(S3 official); determinized-MCTS anchor at 200 games, sims=200, depth=100,
8-way sharded (matches the original submission's game count; S2 official);
old checkpoints re-evaluated at 2,000 games with `--legacy_obs` (both
sampling and greedy) for the old-vs-new appendix table.

## 4. Evaluation protocol (offline, evaluate.py)

- 1,000 games per reported cell (2,000 for the old-checkpoint correction table).
- `--eval_greedy` for PPO agents (argmax over masked logits); heuristic/MCTS
  agents in eval mode (ε off; determinized).
- Per-game seeding: game *g* uses seed `seed_offset + g`; seat assignment as
  listed per row; governor drawn by the seeded engine RNG (verified uniform).
- Tie rule: every player sharing first place scores a full win (matches the
  reward definition; `tie_games` reported alongside).
- Wilson 95% CIs on game-level win rates; seed-level statistics per §5.

## 5. Statistical analysis plan

- Unit of analysis for training claims: the **seed** (run), not the game.
- Headline C3 contrast (standard-self-play vs ablation-self-play, final
  checkpoints vs 2×Random): Welch's t-test AND Mann–Whitney U on seed-level
  greedy win rates, two-sided α=0.05; Cohen's d with 95% CI reported.
- Power: after seeds 0–2 of rows 1–10 finish, compute the observed seed-level
  SD; if 5 seeds/cell give <80% power for the pilot effect, extend both cells
  to n=10 **before looking at the remaining cells' results** and note the
  extension here.
- Learnability decision statistic D (per cell): seed-mean greedy win rate vs
  2×Random at 5M steps, 1,000 games/seed. H0: mean ≤ 1/3 (chance), one-sided
  t-test α=0.05.
- No interim peeking at cross-cell contrasts; in-training eval curves are
  monitoring only.

## 6. Pre-registered narrative forks (both written before launch)

- **Fork A — corrected self-play still fails** (D not significant for rows
  1–5): the C3 claim (AOE-amplified non-stationarity impedes naive self-play)
  stands on a sound implementation; the paper reports the defect disclosure as
  a robustness strengthening, and the ablation/factorial results carry the
  attribution as before.
- **Fork B — corrected self-play learns** (D significant): the original C3
  statement is retracted in its strong form; the causal claim moves to the
  Curriculum × AOE factorial interaction and the direct Ξ measurement, and the
  paper's narrative becomes "AOE shapes *how much harder* the environment is
  for single-agent RL, quantified by Ξ and the factorial contrast," not
  "self-play cannot learn."
- Either way, the response letter states which fork obtained, with the
  pre-registration cited.

## 7. Decision log

1. Launch go-ahead: **first author, 2026-08-04 evening** (commit-then-proceed
   instruction). Advisor sign-off converts to a post-hoc cross-audit
   obligation (§8 records any resulting change).
2. Cross-audit of the WS0 diff: **OPEN** — CHANGES.md is the audit guide;
   scheduled with advisor/labmate.
3. MCTS baseline: **proceeding with per-move single determinization**
   (minimal intervention, preserves Max^N UCT). ISMCTS-style
   multi-determinization remains an open advisor decision; if adopted later,
   MCTS rows rerun and both variants are disclosed.
4. AVA Wharf-valuation fix (defect 11): **left unfixed this cycle, disclosed**
   ("AVA v2" decision open with advisor). Does not block PPO rows.

## 8. Deviations

Any deviation from this document after sign-off is logged here with date and
reason, and disclosed in the response letter if it affects a reported number.

| date | deviation | reason |
|------|-----------|--------|
| 2026-08-05 00:55 | Suite stopped at ~5% (250k/5M steps) and relaunched from scratch on commit `dbf987d`; the accompanying CPU baselines (AVA row, MCTS anchor, legacy re-eval, BC dataset) were also restarted. | The engine-rules audit (returned post-launch) found three minor rule deviations (D1 captain forced-max-ship, D2 VP credited beyond chip supply, D3 hospice/university colonist-ship fallback). D2 touches the win/loss signal and D1 the action space, so they belong in the corrected evidentiary basis rather than in a disclosure footnote. No results beyond in-training monitoring lines were examined before the decision. |
| 2026-08-05 16:05 | **Mayor-phase deadlock fixed (`a33df91`); GPU training rows stopped at ~1.2M/5M and relaunched (fourth launch). CPU baselines (MCTS anchor, legacy re-eval) left running — unaffected.** | Row `abl_sp_full_s4` crashed at ~311k steps on the WS0 mask-engine assert: with colonists in hand and every island/city slot filled, the Mayor mask legitimately empties, but `_execute_auto_actions` returned False before its Mayor auto-advance branch, deadlocking the phase and forcing the agent into an illegal nominal action. Rare under random play (0/240 games), reachable by trained policies. Under the pre-WS0 code this path silently hit the −10-and-terminate handler, so it contaminated the OLD published ablation cell — recorded for the response letter. 4 regression tests added; no cross-cell results were examined. |
| 2026-08-05 14:05 | Suite relaunched (fourth launch attempt, same commit `7294ba6`). | Third launch was killed at ~10:35 by CPU/RAM exhaustion from an unrelated experiment in another session (92 Java workers saturating 128 cores and forcing swap); no defect in this suite's code. |
| 2026-08-05 09:35 | **dbf987d reverted (`7294ba6`); all dbf987d-engine results discarded (completed 10-run std/abl batch, AVA/MCTS/BC/legacy baselines, pilot partials); suite relaunched a third time.** | The audit's D1-D3 were FALSE POSITIVES: the first author challenged them and the official rulebook (now archived in rule/RULE_CLARIFICATIONS.md with verbatim quotes) confirms the original engine was correct on all three (forced max-loading ship; VP tracked past chip exhaustion; colonist-ship fallback). Engine rule semantics of `7294ba6` are identical to `4685e6e`. Lesson recorded: no engine change without a primary-source citation in rule/. Only in-training monitoring lines and already-published-quality baseline aggregates were seen from the discarded runs; per-seed offline numbers of the discarded std batch were never computed. |
