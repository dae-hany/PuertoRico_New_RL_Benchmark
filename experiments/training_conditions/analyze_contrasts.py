#!/usr/bin/env python3
"""E2 analysis: phase contrasts from saved states (PROTOCOL.md section 3.3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import common
from common import HERE, ROLE_NAMES, winners_of

import numpy as np

import stats

SRC = common.RES / "contrasts"
REFS = ["ava_eps"] + [f"ppo_std_s{i}" for i in range(5)]
OUT = "contrasts"
if "--new-references" in sys.argv:          # E2b, DEVIATIONS.md entry 4
    SRC = common.RES / "contrasts_new"
    REFS = [f"ppo_new_s{i}" for i in range(5)]
    OUT = "contrasts_new"
PPO = [r for r in REFS if r.startswith("ppo")]
SCALES = ("vp", "joint", "share")
CONTRASTS = {"total": ("S", "A"), "choice": ("S", "D1"),
             "residual": ("D1", "A"), "choice_d0": ("S", "D0")}
if "--new-references" in sys.argv:
    del CONTRASTS["choice_d0"]


def branch_means(scores):
    """Mean outcome vector per player over the rollouts of one branch."""
    done = [s for s in scores if s is not None]
    acc = {k: np.zeros(3) for k in SCALES}
    for s in done:
        win = winners_of(s)
        for p in range(3):
            acc["vp"][p] += s[p][0]
            if p in win:
                acc["joint"][p] += 1.0
                acc["share"][p] += 1.0 / len(win)
    return {k: v / len(done) for k, v in acc.items()}, len(scores) - len(done)


def load(ref):
    rows = {}
    for line in open(SRC / f"{ref}.jsonl"):
        r = json.loads(line)
        rows[r["state"]] = r
    return [rows[i] for i in range(len(rows))]


def main():
    available = [r for r in REFS if (SRC / f"{r}.jsonl").exists()]
    if "--partial" not in sys.argv:
        assert available == REFS, f"missing references: {set(REFS) - set(available)}"
    index = json.loads((common.RES / "bank" / "index.json").read_text())
    n = len(index)
    games = sorted({r["game"] for r in index})
    member = np.zeros((len(games), n))
    for r in index:
        member[games.index(r["game"]), r["state"]] = 1.0
    role = np.array([r["role"] for r in index])
    profile = np.array([r["profile"] for r in index])

    names = [f"{who}_{c}_{g}" for who in ("nonsel", "sel") for c in CONTRASTS for g in SCALES]
    X = {}
    individual = {}
    checks = {"unfinished_rollouts": 0, "craftsman_choice_nonzero": 0,
              "pass_roles_residual_nonzero": 0, "pass_roles_digest_mismatch": 0,
              "states": n, "source_games": len(games)}
    for ref in available:
        data = load(ref)
        assert len(data) == n
        arr = np.zeros((n, len(names)))
        ind = {k: [] for k in names if k.startswith("nonsel")}
        for i, row in enumerate(data):
            assert row["state"] == i and row["game"] == index[i]["game"]
            sel = row["selector"]
            others = [p for p in range(3) if p != sel]
            m = {}
            for b, value in row["branches"].items():
                m[b], missing = branch_means(value["scores"])
                checks["unfinished_rollouts"] += missing
            br = row["branches"]
            if row["role"] == 3 and any(br["S"]["scores"] != br[b]["scores"]
                                        for b in ("D1", "D0") if b in br):
                checks["craftsman_choice_nonzero"] += 1
            if row["role"] in (0, 2, 4):
                if br["A"]["scores"] != br["D1"]["scores"]:
                    checks["pass_roles_residual_nonzero"] += 1
                if br["A"]["post_phase_digest"] != br["D1"]["post_phase_digest"]:
                    checks["pass_roles_digest_mismatch"] += 1
            for j, name in enumerate(names):
                who, rest = name.split("_", 1)
                c, g = rest.rsplit("_", 1)
                hi, lo = CONTRASTS[c]
                diff = m[hi][g] - m[lo][g]
                if who == "sel":
                    arr[i, j] = diff[sel]
                else:
                    arr[i, j] = diff[others].mean()
                    ind[name].extend(float(diff[p]) for p in others)
        X[ref] = arr
        individual[ref] = {k: {"median": float(np.median(v)),
                               "fraction_positive": float(np.mean(np.array(v) > 0)),
                               "fraction_negative": float(np.mean(np.array(v) < 0))}
                           for k, v in ind.items()}

    rng = np.random.default_rng(stats.RNG_SEED)
    gw = stats.cluster_weights(rng, len(games), stats.REPLICATES)
    sw = gw @ member                                  # [rep, state]
    ppo_avail = [r for r in PPO if r in available]
    draw = stats.seed_indices(rng, len(ppo_avail), stats.REPLICATES) if ppo_avail else None

    def cell(mask):
        w = sw * mask[None, :]
        denom = w.sum(1)
        out = {}
        reps = {}
        for ref in available:
            point = X[ref][mask.astype(bool)].mean(0)
            rep = (w @ X[ref]) / denom[:, None]           # [rep, quantity]
            reps[ref] = rep
            out[ref] = {name: stats.summarize(point[j], rep[:, j])
                        for j, name in enumerate(names)}
        if ppo_avail:
            stack = np.stack([reps[r] for r in ppo_avail])    # [ref, rep, q]
            idx = np.arange(stats.REPLICATES)
            mean_rep = stack[draw, idx[:, None], :].mean(1)
            point = np.mean([X[r][mask.astype(bool)].mean(0) for r in ppo_avail], 0)
            out["ppo_mean"] = {name: stats.summarize(point[j], mean_rep[:, j])
                               for j, name in enumerate(names)}
            if "ava_eps" in available:
                d = mean_rep - reps["ava_eps"]
                p0 = point - X["ava_eps"][mask.astype(bool)].mean(0)
                out["ppo_mean_minus_ava_eps"] = {
                    name: stats.summarize(p0[j], d[:, j]) for j, name in enumerate(names)}
        return out

    result = {"references": available, "quantities": names, "checks": checks,
              "replicates": stats.REPLICATES, "rng_seed": stats.RNG_SEED,
              "units": "source games resampled; PPO mean also resamples the reference seeds",
              "all": cell(np.ones(n)), "by_role": {}, "by_profile": {},
              "individual": individual,
              "input_sha256": {f"{r}.jsonl": common.sha256_file(SRC / f"{r}.jsonl")
                               for r in available}}
    for k, name in ROLE_NAMES.items():
        result["by_role"][name] = cell((role == k).astype(float))
    for p in ("ppo", "ava_eps"):
        result["by_profile"][p] = cell((profile == p).astype(float))
    dest = common.RES / "analysis"
    dest.mkdir(parents=True, exist_ok=True)
    suffix = "" if available == REFS else "_partial"
    (dest / f"{OUT}{suffix}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(checks))
    for ref in result["all"]:
        a = result["all"][ref]
        print(ref, {k: (round(a[k]["estimate"], 4), [round(x, 4) for x in a[k]["ci95"]])
                    for k in ("nonsel_total_vp", "nonsel_choice_vp", "nonsel_choice_d0_vp",
                              "nonsel_total_joint", "sel_total_joint") if k in a})


if __name__ == "__main__":
    main()
