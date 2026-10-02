#!/usr/bin/env python3
"""Evaluation and choice-recording specs for the RS learners (PROTOCOL.md B6).

Writes focal_rs.json (24 learners and two reference points), opponents_rs.json
(F2, AVA2 and the four ladder pairs) and policies_rs.json / policies_rs_ckpt.json
for record_choices.py.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = "experiments/role_selection/rs_training"
CHAMPION = "results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt"


def main():
    focal, pols, ckpts = [], [], []
    for cond in ("S", "D", "Rnd"):
        for k in range(8):
            run = f"{REL}/runs/{cond}_s{k}"
            final = f"{run}/checkpoints/ckpt_final.pt"
            focal.append({"label": f"rs_{cond}_s{k}",
                          "spec": {"kind": "rs", "learner": final, "inphase": CHAMPION}})
            pols.append({"label": f"rs_{cond}_s{k}", "checkpoint": final})
            for p in sorted((HERE / "runs" / f"{cond}_s{k}" / "checkpoints").glob("ckpt_*.pt")):
                step = p.stem.split("_", 1)[1]
                ckpts.append({"label": f"ckpt__rs_{cond}__s{k}__{step}",
                              "checkpoint": f"{run}/checkpoints/{p.name}"})
    focal.append({"label": "ref_sppo0", "spec": {"kind": "ppo", "checkpoint": CHAMPION}})
    focal.append({"label": "ref_random_roles", "spec": {"kind": "random_roles", "inphase": CHAMPION}})
    ladder = json.loads((HERE.parent / "opponent_ladder" / "opponents.json").read_text())
    opponents = {"F2": [{"kind": "ppo", "checkpoint": CHAMPION}] * 2,
                 "AVA2": [{"kind": "ava"}, {"kind": "ava"}], **ladder}
    (HERE / "focal_rs.json").write_text(json.dumps(focal, indent=1) + "\n")
    (HERE / "opponents_rs.json").write_text(json.dumps(opponents, indent=1) + "\n")
    (HERE / "policies_rs.json").write_text(json.dumps(pols, indent=1) + "\n")
    (HERE / "policies_rs_ckpt.json").write_text(json.dumps(ckpts, indent=1) + "\n")
    print(len(focal), len(opponents), len(pols), len(ckpts))


if __name__ == "__main__":
    main()
