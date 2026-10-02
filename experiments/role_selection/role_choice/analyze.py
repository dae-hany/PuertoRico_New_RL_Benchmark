#!/usr/bin/env python3
"""Role-choice analysis (PROTOCOL.md part A).

For every bank state, reference policy and legal role, the selector's value
is estimated in three versions of the phase (S standard, A selector-solo,
D non-selectors take the default d1) from 48 continuation rollouts split into
two folds. A role is selected on one fold and evaluated on the other.

    python analyze.py --bank e4        # exploratory bank (E4 states)
    python analyze.py --bank confirm   # confirmatory bank
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rc_common as C  # noqa: E402
import common  # noqa: E402
from common import winners_of  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
N_ROLES = 6
SETTLER, MAYOR, BUILDER, CRAFTSMAN, TRADER, CAPTAIN = range(6)
VOLUNTARY = (SETTLER, BUILDER, TRADER)
BRANCHES = ("S", "A", "D")
SCALES = ("win", "margin")
REPLICATES = 20000
RNG_SEED = 20261011
FOLDS = (slice(0, 24), slice(24, 48))
GROUPS = ["arch_standard", "arch_selector_only", "new_standard", "new_selector_only",
          "new_nonselector_default", "new_ownphase_default", "new_random_phase",
          "ava_greedy"]
RS_GROUPS = ["rs_S", "rs_D", "rs_Rnd"]
CONTRASTS = [("arch_selector_only", "arch_standard"),
             ("new_selector_only", "new_standard"),
             ("new_nonselector_default", "new_standard"),
             ("new_ownphase_default", "new_standard"),
             ("new_random_phase", "new_standard"),
             ("ava_greedy", "arch_standard"),
             ("rs_D", "rs_S"), ("rs_D", "rs_Rnd"), ("rs_Rnd", "rs_S")]


# ── loading ──────────────────────────────────────────────────────────────────

def selector_outcomes(scores, selector):
    """Per-rollout win indicator (ties count as wins) and VP margin over the
    best opponent; NaN for an unfinished rollout."""
    win = np.full(len(scores), np.nan)
    margin = np.full(len(scores), np.nan)
    for k, s in enumerate(scores):
        if s is None:
            continue
        win[k] = 1.0 if selector in winners_of(s) else 0.0
        vp = [x[0] for x in s]
        margin[k] = vp[selector] - max(vp[j] for j in range(len(vp)) if j != selector)
    return win, margin


def load(index, sources, refs, K=48):
    """sources: list of (folder, {name in file: branch}). Returns per-rollout
    arrays [R, S, 6, 3, K] for both scales, the legal mask [S, 6], raw score
    strings for the checks, and post-phase digests where stored."""
    n = len(index)
    R = len(refs)
    x = {s: np.full((R, n, N_ROLES, 3, K), np.nan) for s in SCALES}
    present = np.zeros((R, n, N_ROLES, 3), bool)
    raw, digests = {}, {}
    legal = np.zeros((n, N_ROLES), bool)
    selector = np.array([r["selector"] for r in index])
    for rec in index:
        legal[rec["state"], rec["available_roles"]] = True
    unfinished = 0
    for folder, names in sources:
        for ri, ref in enumerate(refs):
            for line in open(Path(folder) / f"{ref}.jsonl"):
                row = json.loads(line)
                s = row["state"]
                assert row["selector"] == selector[s]
                for role, by_branch in row["roles"].items():
                    phi = int(role)
                    assert legal[s, phi], (ref, s, phi)
                    for name, scores in by_branch.items():
                        if name not in names:
                            continue
                        b = BRANCHES.index(names[name])
                        assert len(scores) == K
                        w, m = selector_outcomes(scores, selector[s])
                        unfinished += int(np.isnan(w).sum())
                        x["win"][ri, s, phi, b] = w
                        x["margin"][ri, s, phi, b] = m
                        present[ri, s, phi, b] = True
                        raw[(ri, s, phi, names[name])] = json.dumps(scores)
                        dg = row.get("digests", {}).get(role, {}).get(name)
                        if dg is not None:
                            digests[(ri, s, phi, names[name])] = dg
    need = legal[None, :, :, None] & np.ones((R, 1, 1, 3), bool)
    if not np.array_equal(present, need):
        raise RuntimeError(f"missing values: {int((need & ~present).sum())}")
    return x, legal, raw, digests, unfinished


def fold_means(x):
    """[..., K] -> [..., 2]"""
    with np.errstate(invalid="ignore"):
        return np.stack([np.nanmean(x[..., f], axis=-1) for f in FOLDS], axis=-1)


# ── core quantities ──────────────────────────────────────────────────────────

def best_sets(m, legal):
    """m [R, S, 6, ...] values (NaN for illegal roles); legal [S, 6].
    Returns the argmax set as a boolean array with the shape of m."""
    shape = (1, legal.shape[0], N_ROLES) + (1,) * (m.ndim - 3)
    lg = legal.reshape(shape)
    filled = np.where(lg, m, -np.inf)
    top = filled.max(axis=2, keepdims=True)
    return lg & np.isclose(filled, top, rtol=0.0, atol=1e-12)


def set_value(T, v):
    """Mean of v over the roles in T (role axis 2)."""
    v0 = np.where(T, np.nan_to_num(v), 0.0)
    return v0.sum(axis=2) / T.sum(axis=2)


def legal_mean(v, legal):
    lg = legal.reshape((1, legal.shape[0], N_ROLES) + (1,) * (v.ndim - 3))
    return np.where(lg, np.nan_to_num(v), 0.0).sum(axis=2) / lg.sum(axis=2)


def core(m, legal):
    """m [R, S, 6, 3, 2] fold means for branches S, A, D. All returned arrays
    are indexed [R, S] or [R, S, f]; 'v_S' holds the value of the fold-f S-best
    set evaluated on the other fold."""
    if np.isnan(np.where(legal[None, :, :, None, None], m, 0.0)).any():
        raise RuntimeError("a legal role has no finished rollout in a fold")
    T = {b: best_sets(m[:, :, :, i, :], legal) for i, b in enumerate(BRANCHES)}
    mS = m[:, :, :, 0, :]
    other = mS[..., ::-1]                      # fold g = 1 - f, aligned with f
    out = {"T": T, "mS": mS}
    v_S = set_value(T["S"], other)             # [R, S, 2]
    out["v_S"] = v_S
    out["R_U"] = (v_S - legal_mean(other, legal)).mean(-1)
    TS = T["S"]
    out["noise"] = (~(TS[..., 0] & TS[..., 1]).any(axis=2)).astype(float)
    out["drel"] = (np.nanmax(np.where(legal[None, :, :, None], mS, -np.inf), axis=2)
                   > np.nanmin(np.where(legal[None, :, :, None], mS, np.inf), axis=2))
    CS = TS[..., 0] & TS[..., 1]
    for b in ("A", "D"):
        Tb = T[b]
        loss_f = v_S - set_value(Tb, other)    # [R, S, 2]
        out[f"loss_{b}"] = loss_f
        out[f"R_{b}"] = loss_f.mean(-1)
        rev = ~(TS & Tb).any(axis=2)           # [R, S, 2], same fold
        out[f"rev_{b}"] = rev
        cross = ~(Tb & TS[..., ::-1]).any(axis=2)
        out[f"X_{b}"] = cross.mean(-1)
        Cb = Tb[..., 0] & Tb[..., 1]
        out[f"stable_{b}"] = (CS.any(2) & Cb.any(2) & ~(CS & Cb).any(2)).astype(float)
    return out


def role_pairs(Q, b):
    """Weight of (role best under b -> role best under S) over the b-reversals,
    summed over references, states and folds."""
    TS, Tb, rev = Q["T"]["S"], Q["T"][b], Q[f"rev_{b}"]
    w = rev / (TS.sum(2) * Tb.sum(2))          # [R, S, 2]
    return np.einsum("rsf,rsif,rsjf->ij", w, Tb.astype(float), TS.astype(float))


def policy_terms(Q, picks):
    """picks [P, S] -> per-policy arrays [R, P, S] (and [R, P, S, 2])."""
    mS = Q["mS"][..., ::-1]                    # evaluated on the other fold
    R, S = mS.shape[:2]
    idx = np.broadcast_to(picks[None, :, :, None, None], (R,) + picks.shape + (1, 2))
    val = np.take_along_axis(mS[:, None], idx, axis=3)[:, :, :, 0, :]     # [R, P, S, 2]
    regf = Q["v_S"][:, None] - val
    out = {"Reg": regf.mean(-1)}
    for b in ("A", "D"):
        rev = Q[f"rev_{b}"][:, None].astype(float)                       # [R, 1, S, 2]
        out[f"rev_num_{b}"] = (rev * regf).sum(-1)
        out[f"non_num_{b}"] = ((1 - rev) * regf).sum(-1)
        out[f"contrib_rev_{b}"] = (rev * regf).mean(-1)
        out[f"contrib_non_{b}"] = ((1 - rev) * regf).mean(-1)
        for ref_branch in ("S", b):
            T = Q["T"][ref_branch]
            tidx = np.broadcast_to(picks[None, :, :, None, None], (R,) + picks.shape + (1, 2))
            hit = np.take_along_axis(T[:, None], tidx, axis=3)[:, :, :, 0, :].astype(float)
            out[f"in{ref_branch}_num_{b}"] = (rev * hit).sum(-1)
    return out


def adv_terms(mfull, legal, picks):
    """E4 estimands from the full 48 rollouts: [R, P, S] for S and A."""
    out = {}
    for i, b in enumerate(("S", "A")):
        v = mfull[:, :, :, i]                                            # [R, S, 6]
        mean = legal_mean(v, legal)                                      # [R, S]
        pv = np.take_along_axis(v[:, None], np.broadcast_to(
            picks[None, :, :, None], (v.shape[0],) + picks.shape + (1,)), axis=3)[..., 0]
        out[f"adv_{b}"] = pv - mean[:, None]
    out["sel"] = out["adv_S"] - out["adv_A"]
    return out


# ── bootstrap ────────────────────────────────────────────────────────────────

def summarize(point, reps, test=False):
    lo, hi = np.percentile(reps, [2.5, 97.5])
    out = {"estimate": float(point), "ci95": [float(lo), float(hi)]}
    if test:
        out["p_one_sided"] = float((1 + np.sum(reps <= 0)) / (1 + len(reps)))
    return out


def holm(pvalues: dict, alpha: float) -> dict:
    names = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(names)
    adjusted, running, reject, stop = {}, 0.0, {}, False
    for i, k in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        adjusted[k] = running
        if not stop and pvalues[k] <= alpha / (m - i):
            reject[k] = True
        else:
            stop = True
            reject[k] = False
    return {k: {"p_holm": adjusted[k], "reject": reject[k]} for k in names}


class Boot:
    """Source games resampled with multinomial weights, reference policies with
    replacement, policy seeds with replacement within each group (one stream
    per group name, so adding groups leaves earlier results unchanged)."""

    def __init__(self, member, n_refs, size=REPLICATES, seed=RNG_SEED):
        rng = np.random.default_rng(seed)
        gw = rng.multinomial(member.shape[0], np.full(member.shape[0], 1.0 / member.shape[0]),
                             size=size).astype(float)
        self.sw = gw @ member                                            # [B, S]
        self.rd = rng.integers(0, n_refs, size=(size, n_refs))
        self.size = size
        self.idx = np.arange(size)
        self.seed = seed

    def _w(self, mask):
        return self.sw if mask is None else self.sw * mask[None, :]

    def ratio(self, num, den, mask=None, refs=None):
        """Pooled ratio sum(num) / sum(den) over references and states.
        num, den: [R, S]. refs: fixed list of reference indices (no resampling)."""
        w = self._w(mask)
        m = np.ones(num.shape[1]) if mask is None else mask
        nA, dA = num @ w.T, den @ w.T                                    # [R, B]
        if refs is None:
            point = (num * m).sum() / (den * m).sum()
            reps = nA[self.rd, self.idx[:, None]].sum(1) / dA[self.rd, self.idx[:, None]].sum(1)
        else:
            point = (num[refs] * m).sum() / (den[refs] * m).sum()
            reps = nA[refs].sum(0) / dA[refs].sum(0)
        return point, reps

    def mean(self, x, mask=None, refs=None):
        return self.ratio(x, np.ones_like(x), mask, refs)

    def _pd(self, name, n):
        rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
        return rng.integers(0, n, size=(self.size, n))

    def group_ratio(self, name, num, den, valid=None):
        """num [R, P, S], den [R, S] or [R, P, S]; valid [R, P] marks the
        (reference, policy) pairs that enter (sensitivity analyses)."""
        R, P, S = num.shape
        if den.ndim == 2:
            den = np.broadcast_to(den[:, None, :], num.shape)
        v = np.ones((R, P)) if valid is None else valid.astype(float)
        nA = np.einsum("rps,bs->rpb", num, self.sw) * v[:, :, None]
        dA = np.einsum("rps,bs->rpb", den, self.sw) * v[:, :, None]
        point = (num.sum(2) * v).sum() / (den.sum(2) * v).sum()
        pd = self._pd(name, P)
        sel = (self.rd[:, :, None], pd[:, None, :], self.idx[:, None, None])
        reps = nA[sel].sum((1, 2)) / dA[sel].sum((1, 2))
        return point, reps

    def group_mean(self, name, x, valid=None):
        return self.group_ratio(name, x, np.ones_like(x), valid)


# ── analysis of one bank ─────────────────────────────────────────────────────

def bank_paths(bank):
    if bank == "e4":
        return (C.E4_BANK / "index.json",
                [(C.E4_VALUES, {"S": "S", "A": "A"}), (RES / "e4_d1", {"D1": "D"})],
                RES / "choices_e4.json")
    return (RES / "bank_confirm" / "index.json",
            [(RES / "confirm_values", {"S": "S", "A": "A", "D1": "D"})],
            RES / "choices_confirm.json")


def checks(raw, digests, legal, R, bank):
    out = {"C2_craftsman_D_equals_S": 0, "C3_voluntary_D_equals_A": 0,
           "C3_voluntary_digest_D_equals_A": 0, "compared": {"C2": 0, "C3": 0, "C3_digest": 0}}
    for r in range(R):
        for s in range(legal.shape[0]):
            if legal[s, CRAFTSMAN]:
                out["compared"]["C2"] += 1
                out["C2_craftsman_D_equals_S"] += raw[(r, s, CRAFTSMAN, "D")] != raw[(r, s, CRAFTSMAN, "S")]
            for phi in VOLUNTARY:
                if legal[s, phi]:
                    out["compared"]["C3"] += 1
                    out["C3_voluntary_D_equals_A"] += raw[(r, s, phi, "D")] != raw[(r, s, phi, "A")]
                    if (r, s, phi, "A") in digests and (r, s, phi, "D") in digests:
                        out["compared"]["C3_digest"] += 1
                        out["C3_voluntary_digest_D_equals_A"] += (
                            digests[(r, s, phi, "D")] != digests[(r, s, phi, "A")])
    failed = (out["C2_craftsman_D_equals_S"] or out["C3_voluntary_D_equals_A"]
              or out["C3_voluntary_digest_D_equals_A"])
    out["passed"] = not failed
    return out


def groups_from_choices(choices):
    groups = {}
    for g in GROUPS + RS_GROUPS:
        labels = sorted(l for l in choices if l == g or (l.startswith(g + "_s") and l[len(g) + 2:].isdigit()))
        if labels:
            groups[g] = labels
    for l in choices:
        if l.startswith("ckpt__"):
            _, cond, seed, step = l.split("__")
            groups.setdefault(f"ckpt__{cond}__{step}", []).append(l)
    for g in groups:
        groups[g] = sorted(groups[g])
    return groups


def analyze_scale(Q, mfull, legal, boot, groups, choices, index, refs, scale, is_confirm,
                  natural=None, full_policy=True):
    n = legal.shape[0]
    res = {}
    one = np.ones_like(Q["R_U"])
    for k in ("R_A", "R_D", "R_U"):
        res[k] = summarize(*boot.mean(Q[k]), test=k != "R_U")
    for b in ("A", "D"):
        pt_b, rp_b = boot.mean(Q[f"R_{b}"])
        pt_u, rp_u = boot.mean(Q["R_U"])
        res[f"R_{b}_over_R_U"] = summarize(pt_b / pt_u, rp_b / rp_u)
        rev = Q[f"rev_{b}"].astype(float)
        res[f"P_rev_{b}"] = summarize(*boot.mean(rev.mean(-1)))
        res[f"X_{b}"] = summarize(*boot.mean(Q[f"X_{b}"]))
        res[f"Delta_{b}"] = summarize(*boot.mean(Q[f"X_{b}"] - Q["noise"]))
        res[f"stable_{b}"] = summarize(*boot.mean(Q[f"stable_{b}"]))
        res[f"cond_loss_{b}"] = summarize(*boot.ratio((rev * Q[f"loss_{b}"]).sum(-1), rev.sum(-1)))
        res[f"P_rev_{b}_among_relevant"] = summarize(
            *boot.ratio(rev.sum(-1), Q["drel"].astype(float).sum(-1)))
        pairs = role_pairs(Q, b)
        res[f"role_pairs_{b}"] = {
            "rows_best_under_" + b: "Settler,Mayor,Builder,Craftsman,Trader,Captain",
            "cols_best_under_S": "Settler,Mayor,Builder,Craftsman,Trader,Captain",
            "fraction_of_state_folds": (pairs / (len(refs) * n * 2)).round(6).tolist()}
    res["noise_floor"] = summarize(*boot.mean(Q["noise"]))
    res["decision_relevant"] = summarize(*boot.mean(Q["drel"].astype(float).mean(-1)))
    res["unfinished_note"] = "fold means exclude unfinished rollouts"

    # Mayor removed from the choice set
    lg = legal.copy()
    lg[:, MAYOR] = False
    Qm = core(np.where(lg[None, :, :, None, None], Q["m"], np.nan), lg)
    res["without_Mayor"] = {k: summarize(*boot.mean(Qm[k])) for k in ("R_A", "R_D", "R_U")}

    # subgroups: by reference (games resampled, reference fixed), profile, tercile
    sub = {"by_reference": {}, "by_profile": {}, "by_tercile": {}}
    keys = ("R_A", "R_D", "R_U")
    for ri, ref in enumerate(refs):
        sub["by_reference"][ref] = {k: summarize(*boot.mean(Q[k], refs=[ri])) for k in keys}
        for b in ("A", "D"):
            sub["by_reference"][ref][f"P_rev_{b}"] = summarize(
                *boot.mean(Q[f"rev_{b}"].astype(float).mean(-1), refs=[ri]))
    for field, name in (("profile", "by_profile"), ("tercile", "by_tercile")):
        for value in sorted({r[field] for r in index}):
            mask = np.array([float(r[field] == value) for r in index])
            sub[name][str(value)] = {k: summarize(*boot.mean(Q[k], mask=mask)) for k in keys}
            for b in ("A", "D"):
                sub[name][str(value)][f"P_rev_{b}"] = summarize(
                    *boot.mean(Q[f"rev_{b}"].astype(float).mean(-1), mask=mask))
            sub[name][str(value)]["states"] = int(mask.sum())
    res["subgroups"] = sub

    if natural is not None:
        res["natural_frequency"] = {
            k: summarize(*boot.mean(Q[k], mask=natural)) for k in keys}
        for b in ("A", "D"):
            res["natural_frequency"][f"P_rev_{b}"] = summarize(
                *boot.mean(Q[f"rev_{b}"].astype(float).mean(-1), mask=natural))

    # policies
    pol = {}
    terms = {}
    for g, labels in groups.items():
        picks = np.array([choices[l] for l in labels])
        t = policy_terms(Q, picks)
        terms[g] = t
        e = {"policies": len(labels), "Reg": summarize(*boot.group_mean(g, t["Reg"]))}
        for b in ("A", "D"):
            rev = Q[f"rev_{b}"].astype(float).sum(-1)
            e[f"Reg_rev_{b}"] = summarize(*boot.group_ratio(g, t[f"rev_num_{b}"], rev))
            e[f"Reg_non_{b}"] = summarize(*boot.group_ratio(g, t[f"non_num_{b}"], 2.0 - rev))
            if full_policy and not g.startswith("ckpt__"):
                e[f"choose_S_best_in_rev_{b}"] = summarize(*boot.group_ratio(g, t[f"inS_num_{b}"], rev))
                e[f"choose_{b}_best_in_rev_{b}"] = summarize(
                    *boot.group_ratio(g, t[f"in{b}_num_{b}"], rev))
        if full_policy and not g.startswith("ckpt__"):
            a = adv_terms(mfull, legal, picks)
            terms[g].update(a)
            for k in ("adv_S", "adv_A", "sel"):
                e[k] = summarize(*boot.group_mean(g, a[k]))
        pol[g] = e
    res["policies"] = pol

    # same-seed reference pairs excluded (archived standard group)
    if "arch_standard" in terms:
        valid = np.ones((len(refs), len(groups["arch_standard"])), bool)
        for pi, l in enumerate(groups["arch_standard"]):
            k = int(l[-1])
            if k < len(refs):
                valid[k, pi] = False
        t = terms["arch_standard"]
        revA = Q["rev_A"].astype(float).sum(-1)
        res["arch_standard_other_seed_references"] = {
            "Reg": summarize(*boot.group_mean("arch_standard", t["Reg"], valid)),
            "Reg_rev_A": summarize(*boot.group_ratio("arch_standard", t["rev_num_A"], revA, valid))}

    # contrasts
    con = {}
    for g1, g2 in CONTRASTS:
        if g1 not in terms or g2 not in terms:
            continue
        t1, t2 = terms[g1], terms[g2]
        e = {}
        p1, r1 = boot.group_mean(g1, t1["Reg"])
        p2, r2 = boot.group_mean(g2, t2["Reg"])
        e["Reg"] = summarize(p1 - p2, r1 - r2)
        for b in ("A", "D"):
            rev = Q[f"rev_{b}"].astype(float).sum(-1)
            for part, den in (("rev", rev), ("non", 2.0 - rev)):
                p1, r1 = boot.group_ratio(g1, t1[f"{part}_num_{b}"], den)
                p2, r2 = boot.group_ratio(g2, t2[f"{part}_num_{b}"], den)
                e[f"Reg_{part}_{b}"] = summarize(p1 - p2, r1 - r2, test=True)
                p1, r1 = boot.group_mean(g1, t1[f"contrib_{part}_{b}"])
                p2, r2 = boot.group_mean(g2, t2[f"contrib_{part}_{b}"])
                e[f"contribution_{part}_{b}"] = summarize(p1 - p2, r1 - r2)
        if "adv_S" in t1 and "adv_S" in t2:
            for k in ("adv_S", "adv_A", "sel"):
                p1, r1 = boot.group_mean(g1, t1[k])
                p2, r2 = boot.group_mean(g2, t2[k])
                e[k] = summarize(p1 - p2, r1 - r2)
        con[f"{g1}__minus__{g2}"] = e
    res["contrasts"] = con

    if is_confirm and scale == "win":
        pv = {"H1_R_A": res["R_A"]["p_one_sided"], "H2_R_D": res["R_D"]["p_one_sided"],
              "H3_noAOE_minus_standard_Reg_rev_A":
                  con["arch_selector_only__minus__arch_standard"]["Reg_rev_A"]["p_one_sided"]}
        res["hypotheses"] = {"alpha_one_sided": 0.025, "holm": holm(pv, 0.025),
                             "informative_R_U_lower_bound_positive": res["R_U"]["ci95"][0] > 0}
    return res


def example_state(Q, mfull, legal, index):
    """PROTOCOL.md A6: stable A-reversal states of reference 0, lower median of R_A."""
    stable = np.flatnonzero(Q["stable_A"][0] > 0)
    if len(stable) == 0:
        return None
    vals = Q["R_A"][0, stable]
    order = np.lexsort((stable, vals))
    pick = stable[order[(len(order) - 1) // 2]]
    names = ["Settler", "Mayor", "Builder", "Craftsman", "Trader", "Captain"]
    roles = {}
    for phi in np.flatnonzero(legal[pick]):
        roles[names[phi]] = {b: float(mfull[0, pick, phi, i]) for i, b in enumerate(BRANCHES)}
    return {"state": int(pick), "game": index[pick]["game"], "round": index[pick]["round"],
            "profile": index[pick]["profile"], "R_A_cross_fit": float(Q["R_A"][0, pick]),
            "stable_A_reversal_states": int(len(stable)), "values_48_rollouts": roles}


def run(bank, out_path, replicates=REPLICATES):
    index_path, sources, choices_path = bank_paths(bank)
    index = json.loads(Path(index_path).read_text())
    refs = C.REFS
    x, legal, raw, digests, unfinished = load(index, sources, refs)
    chk = checks(raw, digests, legal, len(refs), bank)
    if not chk["passed"]:
        raise RuntimeError(f"checks failed: {chk}")
    chk["C4_unfinished_rollouts"] = unfinished
    choices = json.loads(Path(choices_path).read_text())
    if bank == "e4":
        e4 = json.loads((C.E4_VALUES / "choices.json").read_text())
        mismatch = [l for l in e4 if choices.get(l) != e4[l]]
        chk["C6_choices_match_E4"] = {"compared": len(e4), "mismatched": mismatch}
        if mismatch:
            raise RuntimeError(f"recorded choices differ from E4: {mismatch}")
    groups = groups_from_choices(choices)
    games = sorted({r["game"] for r in index})
    member = np.zeros((len(games), len(index)))
    for r in index:
        member[games.index(r["game"]), r["state"]] = 1.0
    boot = Boot(member, len(refs), size=replicates)
    natural = None
    nat_path = RES / f"natural_weights_{bank}.json"
    if nat_path.exists():
        natural = np.array(json.loads(nat_path.read_text())["weights"], float)
    result = {"bank": bank, "states": len(index), "source_games": len(games),
              "references": refs, "replicates": replicates, "rng_seed": RNG_SEED,
              "checks": chk, "groups": {g: len(v) for g, v in groups.items()},
              "input_sha256": {}, "scales": {}}
    for folder, _ in sources:
        for ref in refs:
            p = Path(folder) / f"{ref}.jsonl"
            result["input_sha256"][str(p.relative_to(C.ROOT))] = common.sha256_file(p)
    result["input_sha256"][str(Path(choices_path).relative_to(C.ROOT))] = common.sha256_file(choices_path)
    for scale in SCALES:
        m = fold_means(x[scale])
        Q = core(m, legal)
        Q["m"] = m
        with np.errstate(invalid="ignore"):
            mfull = np.nanmean(x[scale], axis=-1)
        if scale == "win" and bank == "e4":
            result["checks"]["C5"] = check_c5(mfull, legal, choices, groups)
            if not result["checks"]["C5"]["passed"]:
                raise RuntimeError(f"C5 failed: {result['checks']['C5']}")
        result["scales"][scale] = analyze_scale(
            Q, mfull, legal, boot, groups, choices, index, refs, scale, bank == "confirm",
            natural=natural)
        if bank == "confirm" and scale == "win":
            result["example_state"] = example_state(Q, mfull, legal, index)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=1) + "\n")
    return result


def check_c5(mfull, legal, choices, groups):
    """Adv_S, Adv_A, Sel point estimates of the E4 groups against roles.json."""
    ref = json.loads((C.ROOT / "results" / "training_conditions" / "analysis" / "roles.json").read_text())
    names = {"arch_standard": "arch_standard", "arch_selector_only": "arch_selector_only",
             "new_standard": "new_standard", "new_selector_only": "new_selector_only",
             "new_nonselector_default": "new_nonselector_default",
             "new_ownphase_default": "new_ownphase_default",
             "new_random_phase": "new_random_phase", "ava_greedy": "ava_greedy"}
    out, worst = {}, 0.0
    for g, e4 in names.items():
        if g not in groups or e4 not in ref["groups"]:
            continue
        picks = np.array([choices[l] for l in groups[g]])
        a = adv_terms(mfull[:, :, :, :2], legal, picks)
        for k, key in (("adv_S", "adv_S"), ("adv_A", "adv_A"), ("sel", "sel")):
            mine = float(a[k].mean())
            theirs = ref["groups"][e4]["joint"][key]["estimate"]
            worst = max(worst, abs(mine - theirs))
            out[f"{g}.{k}"] = [mine, theirs]
    return {"max_abs_difference": worst, "passed": worst < 1e-6, "values": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", choices=["e4", "confirm"], required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--replicates", type=int, default=REPLICATES)
    args = ap.parse_args()
    out = Path(args.out) if args.out else RES / "analysis" / f"{args.bank}.json"
    res = run(args.bank, out, args.replicates)
    print(json.dumps({"out": str(out), "checks": res["checks"]["passed"]}))


if __name__ == "__main__":
    main()
