# Validation and pilot for direct opportunity measurements in Race for the Galaxy

This document fixes the validation and pilot design before any new branch outcomes are inspected. The purpose is to check whether a single opportunity granted to an opponent changes the selector's continuation outcome and the relative value of Develop and Settle. This is a follow-up to the previously reported training study, not a preregistered replication of a predicted effect.

## Comparison and information condition

Use the released, fixed AI for both players in the two-player base game (`advanced=0`, no expansions or promotional cards). Freeze both networks with learning rates zero. The pinned upstream commit and all twelve original hashes remain unchanged.

At rounds 3, 6, 9, and 12 of normal games, after both simultaneous phase choices have been computed but before phases execute, fork the entire process. Forking preserves the simulator state, choice buffers, policy caches, and all random-generator states without shallow pointer copies. Keep the opponent's chosen phase fixed across candidates. Replace only the focal player's current phase with Develop or Settle and update the corresponding choice-log entry. Preserve the candidate's selector bonus and the normal phase sequence.

For each candidate, S uses normal play. D replaces the opponent's one ordinary card-placement decision in that candidate phase by the legal action “place nothing,” after obtaining the AI's proposal. The intervention applies only in the sampled round and only if the opponent did not also select that phase. No replacement occurs in shared-phase cases, which supply a negative control. After the target decision, both branches continue with the same frozen policies and ordinary rules, up to a total game limit of 100 rounds. The policy's internal search remains unmodified.

These are full-simulator-state conditional measurements. Hidden hands, the RNG state, and the opponent's already sampled private phase are fixed. This does not implement an information-valid phase selector or estimate its whole-game win rate. If duplicate S continuations are identical, repeated rollouts of the same state are not treated as independent samples. Candidate preference then describes exact conditional outcomes for two candidates, not the best legal choice over all phases.

## Validation before a pilot

Use seeds 20267000–20267007, both focal seats, with seven branches per sampled state: S and D for each candidate, a repeated S for each candidate, and a normal branch with the original phase choice. Also rerun this validation with branch order reversed.

Required checks are: source games equal the released mode-0 records on every original field; original-choice S branches equal their parent continuation; repeated S branches match outcomes and choice traces; reversing branch order leaves all records unchanged after sorting; shared-phase S and D agree with zero interventions; D with an unchanged no-placement proposal agrees with S; at most one opponent decision is replaced, only in the designated round and phase; state RNG and trace match within each branch family; and both network hashes remain fixed before and after every continuation. Preserve all raw records and failures. A failed check must be repaired and reported before a main run.

## Pilot

Use 16 independent source games, seeds 20269000–20269015, with focal seat equal to seed modulo two. Use four branches per sampled state. Keep games reaching the limit and record the unresolved outcomes. Inspect runtime, sampled-state counts, intervention frequency, unfinished proportions, and between-source-game variability. Pilot observations will not enter main estimates or intervals. Final sample size, source seeds, endpoints, and analysis code will be fixed in a separate main protocol before the main outcomes are inspected.

## Proposed analysis to finalize after the pilot

The primary quantity is the mean selector win-indicator difference S minus D, over candidate-state pairs where the candidate differs from the opponent's phase. Positive and negative differences are both allowed. A tied first place counts as a win, consistently with the existing evaluator. For unfinished continuations, use win bounds [0,1] and paired difference bounds; resample source games jointly for S, D, both candidates, and sampled rounds to obtain outer percentile intervals.

Secondary descriptions include opponent outcomes, VP-margin changes on pairs with both continuations finished, phase-specific differences, changed-placement rates, and conditional candidate preferences. For a fully resolved state with both candidates, compare the sets maximizing the win indicator under S and D. A strict reversal requires disjoint maximizing sets. Select uniformly among tied D maxima and evaluate that conditional choice under S; its loss relative to the S maximum is descriptive and not an independently measured agent improvement. Report unresolved-state coverage and conservative bounds rather than excluding capped states from the win analysis.

Source-game seeds are the independent resampling unit. State-count weighting and all denominators will be stated explicitly. No additional seeds will be added to obtain a desired significance result.
