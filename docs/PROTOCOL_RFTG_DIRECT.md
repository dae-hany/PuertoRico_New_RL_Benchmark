# Direct measurement of granted opportunities in Race for the Galaxy

This local protocol and the analysis code are fixed after the 16-game pilot and before the main run. They are not an external preregistration. The main run manifest records their SHA-256 hashes and start time. The study asks whether an opponent's use of one granted phase changes the selector's conditional outcome and preference between Develop and Settle. It does not test a learned phase selector or estimate an information-valid agent's win-rate improvement.

## Fixed design

Retain the engine, networks, intervention, state collection, controls, and continuation rules in `PROTOCOL_RFTG_DIRECT_PILOT.md`. Use 2,048 new source games, seeds 20270000 through 20272047, with the focal player's initial seat equal to seed modulo two. Both players use the released fixed networks, with learning disabled. Collect states at rounds 3, 6, 9, and 12 when reached, after both simultaneous phase selections but before executing any phase. Keep the opponent's chosen phase fixed. Fork the entire process for each combination of candidate (Develop, Settle) and condition (S, D). S uses normal play. D replaces only the opponent's ordinary card-placement decision in the candidate phase with the legal action “place nothing,” and only when that opponent did not also select the phase. Obtain the normal proposal before replacement. Preserve the focal player's selector bonus, phase sequence, subsequent policies, and all other rules. Keep a total-game cap of 100 rounds.

The fork fixes the hidden hands, program state, and initial random-generator state. Subsequent random draws and actions may diverge after the intervention. The resulting quantities condition on the full simulator state and the opponent's sampled private phase. They are not values available to a player from its observation. Comparing two candidates does not identify the best choice among all legal phases. Replacing one placement measures a specific way of using a granted opportunity, not the removal of the entire phase or all AOE.

## Validation and pilot decision

Validation used eight released evaluation seeds, both focal seats, repeated normal continuations, original-choice continuations, and reversed branch order. All 16 source games matched every original field of the released mode-0 data. All 58 original-choice and 116 repeated-normal controls matched; reverse order was identical. Shared-phase and already-no-placement controls also matched, and network hashes remained fixed. The pilot used 16 disjoint source games, producing 57 states and 228 continuations in 8.15 seconds, with one capped continuation. No pilot record enters a main estimate.

For the pilot primary ratio, the larger cluster-influence standard deviation of its two bounds was 0.115944. At 2,048 independent source games this predicts a sampling half-width near 0.50 percentage points (1.96 times 0.115944 divided by the square root of 2,048), excluding the additional uncertainty from capped games. The fixed sample also supports less frequent candidate-preference changes at modest runtime. There is no significance-based stopping, seed extension, or outcome-based rerun. Run in batches of 32 source games, with four workers by default. Batch scheduling does not alter source seeds or process initial state.

## Endpoints and denominators

The primary endpoint is the signed mean selector win-indicator difference S minus D, across all candidate-state pairs whose candidate differs from the opponent's phase. Each eligible candidate-state pair has equal weight. A terminal tied first place counts as a win, following the engine's winner flag. Positive and negative differences are allowed; the effect is not assumed to favor either condition. Treat each capped continuation's unknown eventual win as [0,1], and form conservative paired difference bounds. Keep all eligible pairs in the primary denominator. Do not use a provisional winner or score at the cap as a terminal outcome.

Secondary descriptions are:

- The same signed difference separately for Develop and Settle, and for the opponent's win indicator.
- The fraction of eligible pairs where the selector's terminal win indicator changes (unknown pairs contribute [0,1]) and the fraction where the replacement changes the AI's proposed placement.
- The mean S-minus-D selector VP-margin difference among pairs with both continuations naturally complete; report their coverage explicitly. The margin is selector VP minus opponent VP.
- Conditional candidate preference on the subset of states where the opponent selected neither Develop nor Settle, so both candidates grant a phase the opponent did not select. Compare the two sets maximizing the selector's win indicator under S and D. A strict reversal requires disjoint maximizing sets. For resolved states, a D-based choice breaks ties uniformly and has conditional loss max(S) minus the mean S value of the D-maximizing candidates. Both strict reversal and loss have [0,1] bounds for an unresolved four-branch state. Keep those states in their respective denominators and report resolved coverage. The loss is a descriptive conditional oracle comparison; it is nonnegative by construction and is not an independently measured policy gain.

The last restriction clarifies the pilot's proposed candidate-preference analysis before any main data: shared-phase states are controls, not part of the rank endpoint. Report changed maximizing sets and a few deterministic replay examples descriptively, without tests. All secondary intervals are unadjusted descriptions; no familywise significance claims or p-values are planned.

## Analysis and audit

Use `experiments/rftg_direct/analyze.py` with NumPy. Resample the 2,048 whole source games with replacement 20,000 times, using NumPy's default generator with seed 20261004. Recompute the numerator/denominator ratio in each resample, keeping all states, candidates, and S/D branches of a source game together. The outer 95% interval uses the 2.5th percentile of lower-bound ratios and the 97.5th percentile of upper-bound ratios. If an endpoint has no unresolved outcomes, this is its ordinary percentile interval. The sampling target is the specified fixed-policy source-game distribution at the four sampled rounds.

The runner must pass its branch-scope, same-snapshot, unchanged-policy, shared-phase, and no-placement checks. Preserve raw JSONL, per-batch stderr, the run manifest, checksums, audit counts, and analysis output. Record natural termination separately from the engine's provisional score. A software or audit failure must be documented and repaired before interpreting the results; a changed protocol requires a new explicit version rather than silent replacement.

## Main execution

Build the executable as documented in the experiment README. Run `python3 experiments/rftg_direct/run_stage.py main --binary /absolute/path/to/rftg_direct`, then `python3 experiments/rftg_direct/analyze.py main`. Existing stage directories are never overwritten by the runner. The Windows bundled Python may run analysis on the same files when NumPy is not installed in WSL; the simulator itself runs in Ubuntu.
