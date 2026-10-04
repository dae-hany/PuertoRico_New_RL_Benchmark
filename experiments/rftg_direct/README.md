# Direct fixed-policy measurements in Race for the Galaxy

This experiment compares normal opponent placement (S) with one legal default placement (D) from the same simulator state. It answers a different question from the training experiment in `../rftg/`: whether the use of a granted phase changes the selector's conditional outcome and preference between Develop and Settle. It does not train a policy. Both conditions use the released fixed AI for subsequent decisions.

The full-state comparison fixes private hands, the initial RNG state, and the opponent's already sampled simultaneous phase. Its phase preferences are diagnostic, not decisions available from a player's observation. Do not interpret its conditional loss as a whole-game agent win-rate improvement.

## Included files

- `rftg_direct.c`: four forked continuations per sampled state; includes the unchanged released harness.
- `build_direct.py`: verifies all twelve pinned upstream hashes and instruments a generated copy of the engine with one real-state hook. It leaves the vendor source and the AI's simulated planning unchanged.
- `run_stage.py`: validation, pilot, and main runs, with manifests and paired-branch audits.
- `main_config.json`: the fixed main seeds, sample size, and batch size.
- `analyze.py`: conservative bounds for unfinished outcomes and a bootstrap over whole source games, using NumPy.
- `../../docs/PROTOCOL_RFTG_DIRECT_PILOT.md` and `PROTOCOL_RFTG_DIRECT.md`: design, validation, pilot decision, endpoints, and scope.
- `../../results/rftg_direct/{validation,pilot,main}/`: raw records, checksums, manifests, and audits; pilot and main also contain analysis outputs.

## Build and reproduce on Linux or WSL2 Ubuntu

From the repository root, with Python 3.12, GCC, Git, and NumPy available:

```bash
bash experiments/rftg/fetch_engine.sh
python3 experiments/rftg_direct/build_direct.py
python3 experiments/rftg_direct/analyze.py main
```

The engine is fetched from `bnordli/rftg` at commit `eedc94a6ae2b5b582d7989d9df74b6d4fd881d47`. The fetch script now reads that commit's `src/` directory; the previous path omitted `src/` and could not copy its files. All twelve expected engine/data/network hashes are unchanged. The fetch script recreates only its designated `experiments/rftg/vendor/rftg_src` checkout.

`analyze.py main` regenerates the included summary from the raw files without running games. For new game runs, preserve the included stage directories first (or use a separate copy of the repository with those three directories moved aside). The runner deliberately refuses to overwrite an existing stage directory. Then run:

```bash
python3 experiments/rftg_direct/run_stage.py validation --binary experiments/rftg_direct/build/rftg_direct
python3 experiments/rftg_direct/run_stage.py pilot --binary experiments/rftg_direct/build/rftg_direct
python3 experiments/rftg_direct/analyze.py pilot
python3 experiments/rftg_direct/run_stage.py main --binary experiments/rftg_direct/build/rftg_direct
python3 experiments/rftg_direct/analyze.py main
```

Do not change the sample size after seeing the main results. The recorded main analysis excludes validation and pilot observations. `--workers` changes scheduling only. A build under a different absolute path embeds a different vendor path and may have a different executable hash; compare sorted raw scientific records and upstream hashes, not binary identity across machines.

The build may emit the same three warnings from the pinned upstream source (one possibly uninitialized variable and two string-buffer warnings). No upstream game-rule fixes were made for this experiment. Validation checks the instrumented implementation against released records and controls; it does not prove every upstream rule implementation correct.

## Record format

Each JSONL file includes `state`, `branch`, and `source` records. A state is replayed from its source seed, initial focal seat, and round; the RNG and choice-trace hashes verify arrival at the same snapshot. It is not a serialized public-information state. Branch action IDs are 3 (Develop) and 5 (Settle); mode 0 is S and mode 1 is D. The `focal` index follows player rotation, whereas `initial_focal` is the initial seat. `natural_terminal` determines whether a winner is known. A `win` or score printed after a capped run is provisional and is never used as a terminal win by the analysis. `changed` records whether the default actually changed the AI's proposal; `interventions` also counts an already-no-placement proposal. Shared-phase controls have no intervention.

The experiment and its analysis were implemented with Codex assistance. Main protocol and source hashes were recorded before collecting the main outcomes. The manuscript Acknowledgment discloses assistance with the implementation, analysis, and descriptions of these measurements.
