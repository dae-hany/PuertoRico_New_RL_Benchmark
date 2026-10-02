#!/usr/bin/env python3
"""E4 analysis: do role selections reflect the participation of the other
players? (PROTOCOL.md section 4)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import common
from common import HERE, winners_of

import numpy as np

import stats

SRC = common.RES / "role_values"
REFS = [f"ppo_std_s{i}" for i in range(5)]
SCALES = ("joint", "share", "vp")
GROUPS = ["arch_standard", "arch_selector_only", "new_standard",
          "new_nonselector_default", "new_ownphase_default",
          "new_random_phase", "new_selector_only"]
MAIN = ("arch_standard", "arch_selector_only")


def selector_mean(scores, selector):
    done = [s for s in scores if s is not None]
    out = np.zeros(3)
    for s in done:
        win = winners_of(s)
        if selector in win:
            out[0] += 1.0
            out[1] += 1.0 / len(win)
        out[2] += s[selector][0]
    return out / len(done), len(scores) - len(done)


def main():
    partial = "--partial" in sys.argv
    refs = [r for r in REFS if (SRC / f"{r}.jsonl").exists()]
    if not partial:
        assert refs == REFS, "role values are incomplete"
    index = json.loads((common.RES / "bank" / "index.json").read_text())
    n = len(index)
    games = sorted({r["game"] for r in index})
    member = np.zeros((len(games), n))
    for r in index:
        member[games.index(r["game"]), r["state"]] = 1.0
    choices = json.loads((SRC / "choices.json").read_text())

    # values[ref][state] = {role: array [branch(S,A), scale]}
    values, unfinished = {}, 0
    for ref in refs:
        rows = {}
        for line in open(SRC / f"{ref}.jsonl"):
            r = json.loads(line)
            per_role = {}
            for role, b in r["roles"].items():
                s, m1 = selector_mean(b["S"], r["selector"])
                a, m2 = selector_mean(b["A"], r["selector"])
                unfinished += m1 + m2
                per_role[int(role)] = np.stack([s, a])
            rows[r["state"]] = per_role
        assert len(rows) == n
        values[ref] = rows

    def centered(ref, picks):
        """[state, branch, scale]: value of the picked role minus the mean over
        the legal roles of the state."""
        out = np.zeros((n, 2, 3))
        for i in range(n):
            per_role = values[ref][i]
            mean = np.mean(list(per_role.values()), axis=0)
            out[i] = per_role[picks[i]] - mean
        return out

    groups = {}
    for g in GROUPS:
        labels = [f"{g}_s{k}" for k in range(5)]
        if all(l in choices for l in labels):
            groups[g] = labels
    if "ava_greedy" in choices:
        groups["ava_greedy"] = ["ava_greedy"]

    rng = np.random.default_rng(stats.RNG_SEED)
    gw = stats.cluster_weights(rng, len(games), stats.REPLICATES)
    sw = gw @ member
    sw /= sw.sum(1, keepdims=True)
    rd = stats.seed_indices(rng, len(refs), stats.REPLICATES)
    idx = np.arange(stats.REPLICATES)

    result = {"references": refs, "unfinished_rollouts": int(unfinished),
              "states": n, "source_games": len(games),
              "replicates": stats.REPLICATES, "rng_seed": stats.RNG_SEED,
              "units": "source games, evaluated policies within a group and "
                       "reference policies are resampled",
              "groups": {}, "contrasts": {}, "descriptive": {},
              "input_sha256": {f"{r}.jsonl": common.sha256_file(SRC / f"{r}.jsonl")
                               for r in refs}}
    result["input_sha256"]["choices.json"] = common.sha256_file(SRC / "choices.json")

    reps, points = {}, {}
    for g, labels in groups.items():
        # D[ref, policy, state, branch, scale]
        D = np.stack([np.stack([centered(ref, choices[l]) for l in labels]) for ref in refs])
        point = D.mean(axis=(0, 1, 2))                      # [branch, scale]
        A = np.einsum("rpsbk,ns->rpnbk", D, sw)             # [ref, policy, rep, b, k]
        pd = stats.seed_indices(rng, len(labels), stats.REPLICATES)
        sel = A[rd[:, :, None], pd[:, None, :], idx[:, None, None]]   # [rep, r, p, b, k]
        rep = sel.mean(axis=(1, 2))                         # [rep, b, k]
        reps[g], points[g] = rep, point
        entry = {}
        for k, scale in enumerate(SCALES):
            entry[scale] = {
                "adv_S": stats.summarize(point[0, k], rep[:, 0, k]),
                "adv_A": stats.summarize(point[1, k], rep[:, 1, k]),
                "sel": stats.summarize(point[0, k] - point[1, k],
                                       rep[:, 0, k] - rep[:, 1, k])}
        result["groups"][g] = entry
        # descriptive agreement with the best role under each branch (first reference)
        agree = {}
        for b, name in enumerate(("S", "A")):
            hits = []
            for ref in refs:
                for l in labels:
                    picks = choices[l]
                    best = [max(values[ref][i], key=lambda r: values[ref][i][r][b, 0])
                            for i in range(n)]
                    hits.append(np.mean([picks[i] == best[i] for i in range(n)]))
            agree["picks_best_by_win_" + name] = float(np.mean(hits))
        result["descriptive"][g] = agree

    if len(groups.get("arch_standard", [])) == 5:
        # on-policy: policy k evaluated with itself as reference
        labels = groups["arch_standard"]
        D = np.stack([centered(f"ppo_std_s{k}", choices[labels[k]])
                      for k in range(5) if f"ppo_std_s{k}" in refs])
        if len(D) == 5:
            A = np.einsum("psbk,ns->pnbk", D, sw)
            pd = stats.seed_indices(rng, 5, stats.REPLICATES)
            rep = A[pd, idx[:, None]].mean(1)
            point = D.mean(axis=(0, 1))
            result["on_policy_arch_standard"] = {
                scale: {"adv_S": stats.summarize(point[0, k], rep[:, 0, k]),
                        "adv_A": stats.summarize(point[1, k], rep[:, 1, k]),
                        "sel": stats.summarize(point[0, k] - point[1, k],
                                               rep[:, 0, k] - rep[:, 1, k])}
                for k, scale in enumerate(SCALES)}

    pairs = [MAIN, ("new_standard", "new_selector_only"),
             ("new_standard", "new_nonselector_default"),
             ("new_standard", "new_ownphase_default"),
             ("new_standard", "new_random_phase"),
             ("arch_standard", "ava_greedy")]
    for a, b in pairs:
        if a in reps and b in reps:
            entry = {}
            for k, scale in enumerate(SCALES):
                d = reps[a] - reps[b]
                p = points[a] - points[b]
                entry[scale] = {
                    "adv_S": stats.summarize(p[0, k], d[:, 0, k]),
                    "adv_A": stats.summarize(p[1, k], d[:, 1, k]),
                    "sel": stats.summarize(p[0, k] - p[1, k], d[:, 0, k] - d[:, 1, k])}
            result["contrasts"][f"{a}__minus__{b}"] = entry

    # the selector's total contrast by role, averaged over references
    by_role = {}
    for role in range(6):
        vals = []
        for ref in refs:
            for i in range(n):
                if role in values[ref][i]:
                    v = values[ref][i][role]
                    vals.append(v[0] - v[1])
        by_role[common.ROLE_NAMES[role]] = {s: float(np.mean([v[k] for v in vals]))
                                            for k, s in enumerate(SCALES)}
    result["selector_total_contrast_by_role"] = by_role

    dest = common.RES / "analysis"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / ("roles_partial.json" if partial else "roles.json")).write_text(
        json.dumps(result, indent=1) + "\n")
    for g, e in result["groups"].items():
        print(g, {k: (round(v["estimate"], 4), [round(x, 4) for x in v["ci95"]])
                  for k, v in e["joint"].items()})
    for k, e in result["contrasts"].items():
        print(k, {q: (round(v["estimate"], 4), [round(x, 4) for x in v["ci95"]])
                  for q, v in e["joint"].items()})


if __name__ == "__main__":
    main()
