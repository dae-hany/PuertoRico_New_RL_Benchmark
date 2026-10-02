"""Paths and helpers shared by the role-choice measurements (PROTOCOL.md).

The engine, the agents and the revision-2 experiment modules
(experiments/training_conditions) are imported unchanged.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

MEAS = Path(__file__).resolve().parent
ROOT = MEAS.parents[1]
EXP = ROOT / "experiments" / "training_conditions"
PROTOCOL = ROOT / "docs" / "original" / "PROTOCOL_ROLE_SELECTION.ko.md"
for _p in (str(MEAS), str(EXP), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402  (revision-2 helpers; also puts ROOT on sys.path)

E4_BANK = ROOT / "results" / "training_conditions" / "bank"
E4_VALUES = ROOT / "results" / "training_conditions" / "role_values"
REFS = [f"ppo_std_s{i}" for i in range(5)]
CHAMPION = "results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt"


def source_hashes() -> dict:
    """Hashes of the engine, agents, revision-2 modules and these scripts."""
    out = common.source_hashes()
    for p in sorted(MEAS.rglob("*.py")):
        out[str(p.relative_to(ROOT))] = common.sha256_file(p)
    return out


def write_manifest(out: Path, args, **extra) -> dict:
    value = {"args": vars(args) if args is not None else None,
             "head": common.git_head(),
             "protocol_sha256": common.sha256_file(PROTOCOL),
             "source_sha256": source_hashes(), **extra}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(value, indent=2) + "\n")
    return value


def load_ppo(path):
    import torch
    from agents.ppo_agent import PPOAgent
    state = torch.load(ROOT / path, map_location="cpu", weights_only=False)["model_state"]
    agent = PPOAgent(obs_dim=293, action_dim=200)
    agent.load_state_dict(state)
    return agent.eval()
