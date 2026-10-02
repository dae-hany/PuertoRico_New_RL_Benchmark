#!/usr/bin/env python3
"""Exploratory contrast added after the confirmatory test (DEVIATIONS.md D9,
RESTRUCTURE_PLAN.md §2.3): does the extra loss of a group of trained policies
in the reversal states exceed its extra loss in the other states?

For each contrast g1 - g2 and reversal type b, every bootstrap replicate gives
    [Reg_rev_b(g1) - Reg_rev_b(g2)] - [Reg_non_b(g1) - Reg_non_b(g2)].
The replicates are those of analyze.py (same seed, same source-game weights,
same reference draws, same per-group seed streams), so the script first
reproduces the two terms stored in confirm.json and stops if they differ.
Only 95% percentile intervals are reported (no p-values).

    python analyze_extra.py          # confirmatory bank, win scale
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

CONTRASTS = [("arch_selector_only", "arch_standard", "A"),
             ("new_selector_only", "new_standard", "A"),
             ("new_nonselector_default", "new_standard", "D")]
OUT = A.RES / "analysis" / "extra_rev_minus_non.json"


def main():
    index_path, sources, choices_path = A.bank_paths("confirm")
    index = json.loads(Path(index_path).read_text())
    refs = A.C.REFS
    x, legal, raw, digests, _ = A.load(index, sources, refs)
    choices = json.loads(Path(choices_path).read_text())
    groups = A.groups_from_choices(choices)
    games = sorted({r["game"] for r in index})
    member = np.zeros((len(games), len(index)))
    for r in index:
        member[games.index(r["game"]), r["state"]] = 1.0
    boot = A.Boot(member, len(refs))

    m = A.fold_means(x["win"])
    Q = A.core(m, legal)
    stored = json.loads((A.RES / "analysis" / "confirm.json").read_text())["scales"]["win"]["contrasts"]

    out = {"bank": "confirm", "scale": "win", "replicates": A.REPLICATES, "rng_seed": A.RNG_SEED,
           "status": "exploratory, added after the confirmatory test (DEVIATIONS.md D9)",
           "definition": "[Reg_rev_b(g1) - Reg_rev_b(g2)] - [Reg_non_b(g1) - Reg_non_b(g2)]",
           "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                      cwd=HERE).stdout.strip(),
           "script_sha256": A.common.sha256_file(Path(__file__)),
           "input_sha256": {str(Path(f) / f"{r}.jsonl"): A.common.sha256_file(Path(f) / f"{r}.jsonl")
                            for f, _ in sources for r in refs},
           "reproduction": {}, "contrasts": {}}
    out["input_sha256"][str(choices_path)] = A.common.sha256_file(Path(choices_path))

    terms = {}
    for g in {g for c in CONTRASTS for g in c[:2]}:
        picks = np.array([choices[l] for l in groups[g]])
        terms[g] = A.policy_terms(Q, picks)

    worst = 0.0
    for g1, g2, b in CONTRASTS:
        rev = Q[f"rev_{b}"].astype(float).sum(-1)
        parts = {}
        for part, den in (("rev", rev), ("non", 2.0 - rev)):
            p1, r1 = boot.group_ratio(g1, terms[g1][f"{part}_num_{b}"], den)
            p2, r2 = boot.group_ratio(g2, terms[g2][f"{part}_num_{b}"], den)
            parts[part] = (p1 - p2, r1 - r2)
            mine = A.summarize(p1 - p2, r1 - r2)
            theirs = stored[f"{g1}__minus__{g2}"][f"Reg_{part}_{b}"]
            diff = max(abs(mine["estimate"] - theirs["estimate"]),
                       *(abs(a - c) for a, c in zip(mine["ci95"], theirs["ci95"])))
            worst = max(worst, diff)
            out["reproduction"][f"{g1}__minus__{g2}.Reg_{part}_{b}"] = {
                "reproduced": mine, "confirm_json": {k: theirs[k] for k in ("estimate", "ci95")}}
        point = parts["rev"][0] - parts["non"][0]
        reps = parts["rev"][1] - parts["non"][1]
        out["contrasts"][f"{g1}__minus__{g2}__{b}"] = {
            "extra_loss_rev": float(parts["rev"][0]), "extra_loss_non": float(parts["non"][0]),
            "rev_minus_non": A.summarize(point, reps)}
    out["reproduction_max_abs_difference"] = worst
    if worst > 1e-12:
        raise RuntimeError(f"bootstrap does not reproduce confirm.json (max diff {worst})")
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["contrasts"].items():
        r = v["rev_minus_non"]
        print(f"{k}: rev {v['extra_loss_rev']:.4f}  non {v['extra_loss_non']:.4f}  "
              f"rev-non {r['estimate']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")
    print(f"reproduction max abs difference {worst:.2e}; wrote {OUT}")


if __name__ == "__main__":
    main()
