#!/usr/bin/env python3
"""Checks that the scripts of this repository reproduce the paper from the included results.

    python check_reproduction.py            # tables, figures, and the analyses that take minutes
    python check_reproduction.py --full     # also the two bootstrap analyses of the role-selection
                                            # banks (about half an hour more)
    python check_reproduction.py --tests    # also the unit tests

It runs on Linux, macOS, and Windows with the packages of requirements.txt, from the
repository root. What it checks:

1. Tables. figures_tables/make_tables.py and analysis/rank_table/analyze.py write every
   generated table into a temporary folder, and each table is compared, byte for byte, with
   the manuscript's table in figures_tables/reference/tables/.
2. Figures. The figure scripts write their PDFs into check_reproduction_output/figures/. They
   are not compared automatically, because the rasterization of a PDF depends on the fonts
   installed. Compare them with figures_tables/reference/figures/.
3. Analyses. Each analysis script rewrites its output file. The new output is compared with the
   included one, number by number (relative tolerance 1e-9), ignoring the recorded hashes and
   git revisions. If an output differs, the included file is restored and the new one is kept in
   check_reproduction_output/ for inspection.

Nothing else in the repository is changed. A summary is printed at the end.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "check_reproduction_output"
REF_TABLES = ROOT / "figures_tables" / "reference" / "tables"
META = {"git_head", "head", "script_sha256", "input_sha256", "source_sha256", "inputs_sha256"}
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

# (script and arguments, output file it rewrites); run from the repository root
QUICK = [
    (["experiments/rftg_direct/analyze.py", "main"], "results/rftg_direct/main/analysis.json"),
    (["analysis/behavior/analyze.py"], "analysis/behavior/summary.json"),
    (["analysis/h2_reanalysis/analyze.py"], "analysis/h2_reanalysis/summary.json"),
    (["analysis/ladder_reanalysis/analyze.py"], "analysis/ladder_reanalysis/summary.json"),
    (["analysis/lesion_controls/analyze.py"], "analysis/lesion_controls/summary.json"),
    (["analysis/new_training/analyze.py"], "analysis/new_training/summary.json"),
    (["analysis/new_training/training_stats.py"], "analysis/new_training/training_stats.json"),
    (["analysis/paper_numbers/compute.py"], "analysis/paper_numbers/summary.json"),
    (["analysis/university_fix/analyze.py"], "analysis/university_fix/summary.json"),
    (["analysis/ablation_effect/analyze.py"], "analysis/ablation_effect/summary.json"),
    (["analysis/protocol_completion/analyze_training_unfinished.py"],
     "analysis/protocol_completion/training_unfinished_lower.json"),
    (["analysis/protocol_completion/analyze_training_unfinished.py", "--unfinished-as-win"],
     "analysis/protocol_completion/training_unfinished_upper.json"),
    (["experiments/training_conditions/analyze_archived_curves.py"],
     "results/training_conditions/analysis/archived_curves.json"),
    (["experiments/training_conditions/analyze_contrasts.py"], "results/training_conditions/analysis/contrasts.json"),
    (["experiments/training_conditions/analyze_contrasts.py", "--new-references"],
     "results/training_conditions/analysis/contrasts_new.json"),
    (["experiments/training_conditions/analyze_roles.py"], "results/training_conditions/analysis/roles.json"),
    (["analysis/analyze_outcomes.py"], "results/outcome_analysis.json"),
    (["analysis/analyze_matrix.py"], "results/rerun_20260804/final_matrix/ratings.json"),
    (["experiments/role_selection/analyze_matches.py", "rs"], "experiments/role_selection/rs_training/analysis.json"),
    (["experiments/role_selection/analyze_matches.py", "ladder"], "experiments/role_selection/opponent_ladder/analysis.json"),
    (["experiments/role_selection/analyze_matches.py", "selector"], "experiments/role_selection/rollout_selector/analysis.json"),
    (["experiments/role_selection/champion_contrasts.py"], "experiments/role_selection/opponent_ladder/champion_contrasts.json"),
    (["experiments/role_selection/role_choice/analyze_extra.py"],
     "experiments/role_selection/role_choice/results/analysis/extra_rev_minus_non.json"),
]
# scripts that only print: (script and arguments, text that the output must contain)
PRINTED = [
    (["analysis/analyze_e1.py"], "slope=-7.170"),
    (["analysis/xi_compare.py", "official", "results/xi_full_official/xi_stage3_20260806_143202.json"], "+0.509 (0.094)"),
    (["analysis/role_selection_numbers.py"], "R_A"),
]
FULL = [
    (["experiments/role_selection/role_choice/analyze.py", "--bank", "e4"],
     "experiments/role_selection/role_choice/results/analysis/e4.json"),
    (["experiments/role_selection/role_choice/analyze.py", "--bank", "confirm"],
     "experiments/role_selection/role_choice/results/analysis/confirm.json"),
]


def run(args, cwd=ROOT, env=ENV):
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def strip(value):
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in META}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value


def first_difference(a, b, path="$"):
    """Path of the first difference, or None. Numbers within a relative tolerance count as equal."""
    if isinstance(a, bool) or isinstance(b, bool):
        return None if a == b else path
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b)):
            return None
        return None if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) else f"{path}: {a!r} != {b!r}"
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: keys differ ({sorted(set(a) ^ set(b))[:5]})"
        for k in a:
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {str(a)[:60]!r} != {str(b)[:60]!r}"


def check_analysis(args, output, results, cwd=ROOT):
    out = ROOT / output
    label = " ".join(args)
    if not out.exists():
        results.append(("FAIL", label, f"{output} is missing"))
        return
    keep = out.read_bytes()
    proc = run(args, cwd=cwd)
    if proc.returncode != 0:
        out.write_bytes(keep)
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
        results.append(("FAIL", label, f"exit {proc.returncode}: {tail[0][:150]}"))
        return
    new = out.read_bytes()
    diff = first_difference(strip(json.loads(new)), strip(json.loads(keep)))
    if diff:
        dest = OUT / output
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(new)
        out.write_bytes(keep)
        results.append(("FAIL", label, f"output differs at {diff}; new output kept in {dest.relative_to(ROOT)}"))
    else:
        out.write_bytes(keep)
        results.append(("ok", label, output))


def check_tables(results):
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(ENV, TAB_OUT=tmp)
        proc = run(["figures_tables/make_tables.py"], env=env)
        if proc.returncode != 0:
            results.append(("FAIL", "figures_tables/make_tables.py", proc.stderr.strip()[-200:]))
            return
        proc = run(["analysis/rank_table/analyze.py", str(Path(tmp) / "tab_rank.tex")])
        if proc.returncode != 0:
            results.append(("FAIL", "analysis/rank_table/analyze.py", proc.stderr.strip()[-200:]))
        proc = run(["figures_tables/make_rftg_direct.py"], env=env)
        if proc.returncode != 0:
            results.append(("FAIL", "figures_tables/make_rftg_direct.py", proc.stderr.strip()[-200:]))
        for ref in sorted(REF_TABLES.glob("*.tex")):
            new = Path(tmp) / ref.name
            if not new.exists():
                results.append(("FAIL", f"table {ref.name}", "not generated"))
                continue
            same = new.read_bytes().replace(b"\r\n", b"\n") == ref.read_bytes().replace(b"\r\n", b"\n")
            if not same:
                dest = OUT / "tables" / ref.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(new, dest)
            results.append(("ok" if same else "FAIL", f"table {ref.name}",
                             "identical" if same else f"differs; new table kept in {OUT.name}/tables/"))


def make_figures(results):
    figs = OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, FIG_OUT=str(figs), FIG_PREVIEW=str(OUT / "figure_previews"))
    for script in ("figures_tables/make_restructure.py", "figures_tables/make_figures.py",
                   "figures_tables/make_role_choice.py"):
        proc = run([script], env=env)
        results.append(("ok" if proc.returncode == 0 else "FAIL", script,
                        f"PDFs in {OUT.name}/figures/" if proc.returncode == 0 else proc.stderr.strip()[-200:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="also the bootstrap analyses of the role-selection banks")
    ap.add_argument("--tests", action="store_true", help="also run the unit tests")
    a = ap.parse_args()
    results = []
    if a.tests:
        proc = subprocess.run([sys.executable, "-m", "pytest", "tests/",
                               "experiments/role_selection/role_choice/test_analyze.py", "-q", "-p", "no:cacheprovider"],
                              cwd=ROOT, env=ENV, capture_output=True, text=True)
        last = proc.stdout.strip().splitlines()[-1:] or [""]
        results.append(("ok" if proc.returncode == 0 else "FAIL", "unit tests", last[0]))
    print("tables ...", flush=True)
    check_tables(results)
    print("figures ...", flush=True)
    make_figures(results)
    jobs = QUICK + (FULL if a.full else [])
    for i, (args, output) in enumerate(jobs, 1):
        print(f"analysis {i}/{len(jobs)}: {' '.join(args)}", flush=True)
        check_analysis(args, output, results)
    print("analysis: experiments/rftg/analyze_e5.py", flush=True)
    check_analysis(["analyze_e5.py"], "results/rftg/rftg_training.json", results, cwd=ROOT / "experiments" / "rftg")
    for args, expected in PRINTED:
        proc = run(args)
        ok = proc.returncode == 0 and expected in proc.stdout
        results.append(("ok" if ok else "FAIL", " ".join(args),
                        f"prints {expected!r}" if ok else (proc.stderr.strip().splitlines() or ["no expected output"])[-1][:150]))
    print()
    width = max(len(r[1]) for r in results)
    for status, label, note in results:
        print(f"{status:4}  {label:<{width}}  {note}")
    failed = sum(r[0] != "ok" for r in results)
    print(f"\n{len(results) - failed} passed, {failed} failed")
    if not a.full:
        print("The bootstrap analyses of the two role-selection banks were skipped (use --full).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
