# CHANGES — Corrected Implementation (Major Revision)

This file is the public digest of the internal change ledger for the revision
of ToG-2026-0183. It lists every **result-affecting** code change between the
original submission and the revised manuscript, with the defect it fixes and
the test that pins it. The full internal ledger (which also tracks manuscript
editing) is summarized here without omission of any code or result-affecting
item; its integrity hash is recorded in `PREREGISTRATION_ADDENDUM.md`.

All quantitative results in the revised manuscript come exclusively from the
corrected implementation described below, under the preregistered protocol
(`PREREGISTRATION.md`, locked 2026-08-04; addendum locked 2026-08-06). One
correction was made after all runs and is listed in its own section.

## Consolidated defect list (found by audit, 2026-08-04)

The audit was prompted by a reviewer observation that self-play PPO performed
no better than Random. Defects D1–D3 disproportionately handicapped self-play
training; D4–D8 affected evaluation. Every fix is pinned by a dedicated test.

### Training validity

- **D1 — Terminal-reward propagation.** The terminal ±1 reward reached only
  the game-ending actor's stored transition; the other two players' episodes
  ended with reward 0 and no done flag. The collector now patches every
  trained player's last transition on the first dead step after game end.
  (`train_ppo.py`; `tests/test_training_fixes.py`) A boundary case of this
  fix was corrected after all runs (see the second-revision section below).
- **D2 — Per-player GAE.** Self-play GAE previously ran over one interleaved
  3-player buffer (bootstrapping across players) with an episode-boundary
  off-by-one. Rollouts are now stored per (env, player); GAE runs per player
  with correct done-gating and truncation bootstraps.
  (`train_ppo.py`; `tests/test_training_fixes.py`)
- **D3 — Egocentric observation.** All seats previously received an identical
  observation vector (absolute player-block order); self-play agents had to
  decode their identity from a scalar. The wrapper now rotates player blocks
  self-first and relativizes the seat indices. `--legacy_obs` evaluates old
  checkpoints. (`env/wrappers.py`; `tests/test_training_fixes.py`)
- **D7 — Greedy evaluation path.** Deterministic argmax action selection for
  evaluation (`--eval_greedy`); previously evaluation sampled.
  (`agents/ppo_agent.py`, `evaluate.py`)

### Baselines and evaluation

- **D4 — AVA ε-exploration live in eval.** The heuristic agent's 10%
  ε-exploration was active in all originally published evaluations. Every
  agent is now put in eval mode; ε is parameterized with a private RNG.
  (`agents/action_value_agent.py`; `tests/test_eval_fixes.py`)
- **D5 — MCTS open-deck leak.** Simulation copies previously carried the
  face-down plantation deck in true order plus the engine RNG state, so
  rollouts read real future draws. The deck is now determinized once per move
  from the agent's private RNG. (`agents/mcts_agent.py`;
  `tests/test_eval_fixes.py`)
- **D6 — Seeding redesign.** Training/evaluation were effectively unseeded and
  seeding went through the global RNG. The engine now owns a per-game
  `random.Random`; `reset(seed=S)` reproduces a game; the global RNG is never
  touched. (`env/engine.py`, `env/pr_env.py`; `tests/test_eval_fixes.py`)
- **D8 — Tie rule unified.** Environment reward, offline evaluation, and
  in-training evaluation used three different tie conventions. Unified to
  tie = win for all tied players everywhere; `tie_games` is reported.
  (`evaluate.py`; `tests/test_eval_fixes.py`)

### Hygiene

- **D9 — Mask–engine mismatch is now a hard assert** (previously a silent
  −10-and-terminate path). This assert later caught two further defects (see
  below). (`env/pr_env.py`)
- **D10 — PBRS wrapper** (unused in published runs): γ aligned to the
  training discount, Φ(terminal)=0 for policy invariance. (`env/wrappers.py`)
- **D12 — Ablation docstring** corrected to state exactly what the
  within-phase ablation removes and what remains.
  (`env/aoe_ablation_engine.py`)
- **D14 — In-training eval variance**: default eval episodes 200 → 500;
  official numbers always come from the offline 996/300-game protocol.

### Found later, by the D9 assert

- **Mayor-phase deadlock (2026-08-05).** The Mayor phase is the only phase
  without a pass action; its mask legitimately empties when a player holds
  colonists with every slot filled, and phase advancement returned before its
  Mayor branch. Under the pre-audit code this path hit the silent −10 handler
  and ended the game early — concentrated in the ablation environment, i.e.
  it contaminated the originally published ablation cell.
  (`env/pr_env.py`; `tests/test_mayor_deadlock.py`)

### Audit correction (process note, 2026-08-05)

A rule-fidelity audit initially reported three engine deviations from the
official rules. All three were **false positives**: the official rulebook
confirms the original engine behavior (forced maximum-loading ship; VP paid
past chip exhaustion; Hospice/University colonist-ship fallback). The audit
commit was reverted, `tests/test_engine_rules.py` pins the official behaviors,
and every result produced on the reverted engine was discarded and rerun.
Process rule since: no engine change without a verbatim primary-source rule
citation.

## Evaluation protocol v2 (2026-08-06)

Observer-only with respect to engine trajectories, pinned by a bit-identical
replay fingerprint test (`tests/test_p0_protocol.py`). One disclosed behavior
change (last bullet).

- `--rotate_seats --paired_decks`: every match is played in all six seat
  permutations of the three agents, and the same shuffled deck is replayed
  across the six permutations (env_seed = seed + g//6, permutation = g%6);
  outcomes aggregate per agent. Games are multiples of 6 (996 standard, 300
  for MCTS matches). Wilson 95% CIs.
- `--game_log`: per-game JSONL with full provenance (commit, argv,
  checkpoints, MCTS config, seating, env_seed, outcome, episode metrics).
- `--mcts_depth <= 0` sentinel for uncapped rollouts; `--mcts_dets`,
  `--mcts_leaf {sign,margin,avah}` diagnostic cells; `--curriculum_stage`
  plumbing for offline evaluation of stage-trained policies; `bc` agent token.
- **Disclosed behavior change:** the truncation-time reward scale inside MCTS
  rollouts was unified with the terminal rule (co-leaders share +1/k,
  tiebreak consulted). The benchmark MCTS configuration from E1 onward is
  (sims 200, depth 100, sign leaf, single determinization per move).

## Correction after all runs (second revision, 2026-09-30)

- **Terminal rewards at the end of a rollout (boundary case of D1).** A
  rollout stores a fixed number of transitions (2,048 per environment). When
  the last stored transition was the action that ended the game, the loop
  stopped before the dead step that patches the terminal rewards (D1). The
  other two players kept reward 0 and no done flag on their last transition,
  with a bootstrap value of 0, and the game was missing from the logged
  outcomes. The rewards were wrong only in self-play training. The
  best-response and league runs store player_0 alone, whose reward comes from
  the real step, but they also missed the game in the log. From the episode
  lengths in the training logs we estimate that at most about 1 in 2,048
  training games was affected (8 to 19 games per run). The collector now
  patches the terminal rewards and logs the game after the loop. The reported
  runs used the code before this correction and were not repeated.
  `docs/rollout_boundary_fix.patch` is the change. Reversing it gives the
  version whose SHA-256 the run records hold.
  (`train_ppo.py`, `experiments/training_conditions/train_conditions.py`;
  `tests/test_training_fixes.py`)

## What was not changed

- The engine's rule semantics (see the audit correction above).
- Training hyperparameters (one preregistered exception: the best-response
  runs use `--ent_coef 0.0 --lr 1e-4`, recorded in the addendum deviation
  log A7 before unblinding).
- The AVA heuristic's Wharf valuation (defect 11 of the internal list) is
  **left unfixed and disclosed**: fixing it would change the baseline agent
  between submissions (addendum, locked decision ⑥).
