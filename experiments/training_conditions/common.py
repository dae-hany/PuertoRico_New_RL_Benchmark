"""Shared helpers for the revision-2 follow-up experiments (Claude stage).

The engine, environment, agents and the archived training/evaluation scripts
are imported unchanged. Nothing in this module modifies files outside
experiments/.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES = ROOT / "results" / "training_conditions"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from configs.constants import Phase  # noqa: E402

N_PLAYERS = 3
PASS = 15
ROLE_NAMES = {0: "Settler", 1: "Mayor", 2: "Builder",
              3: "Craftsman", 4: "Trader", 5: "Captain"}


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def source_hashes() -> dict:
    """SHA-256 of every source file a run depends on."""
    files = [*sorted((ROOT / "env").glob("*.py")),
             *sorted((ROOT / "agents").glob("*.py")),
             *sorted((ROOT / "configs").glob("*.py")),
             ROOT / "train_ppo.py", ROOT / "evaluate.py",
             *sorted(HERE.glob("*.py"))]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in files}


# ── worker occupancy and default actions ──────────────────────────────────────

def occupancy(game) -> list[dict]:
    """Occupied island tiles and building workers by type, for every player."""
    out = []
    for p in game.players:
        island = [0] * 6
        city = [0] * 23
        for t in p.island_board:
            if t.is_occupied and t.tile_type.value < 6:
                island[t.tile_type.value] += 1
        for b in p.city_board:
            if b.building_type.value < 23:
                city[b.building_type.value] += b.colonists
        out.append({"island": island, "city": city})
    return out


def default_lowest(mask) -> int:
    """Archived default: pass if legal, otherwise the lowest legal index."""
    if mask[PASS] > 0.5:
        return PASS
    return int(np.flatnonzero(mask > 0.5)[0])


def default_preserving(mask, game, player_idx: int, previous: list[dict] | None) -> int:
    """Pass if legal. In Mayor, first restore the player's previous worker
    positions by type, then use the lowest legal index. Elsewhere the lowest
    legal index.

    `previous` is occupancy(game) recorded immediately before the current role
    was selected. The engine recalls all of a player's workers when that
    player's Mayor turn starts, so the previous positions must come from that
    earlier record.
    """
    if mask[PASS] > 0.5:
        return PASS
    valid = np.flatnonzero(mask > 0.5)
    if game.current_phase == Phase.MAYOR and previous is not None:
        player = game.players[player_idx]
        before = previous[player_idx]
        for action in valid:
            action = int(action)
            if 120 <= action <= 125:
                kind = action - 120
                now = sum(1 for t in player.island_board
                          if t.tile_type.value == kind and t.is_occupied)
                if now < before["island"][kind]:
                    return action
            elif 140 <= action <= 162:
                kind = action - 140
                now = sum(b.colonists for b in player.city_board
                          if b.building_type.value == kind)
                if now < before["city"][kind]:
                    return action
    return int(valid[0])


def keyed_uniform(*parts) -> float:
    """Deterministic uniform draw in [0, 1) from a key; independent of call order."""
    key = ":".join(str(p) for p in parts).encode()
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return value / float(1 << 64)


# ── terminal outcomes ─────────────────────────────────────────────────────────

def winners_of(scores) -> list[int]:
    """Winner set after the lexicographic (VP, doubloons + goods) comparison."""
    best = max((s[0], s[1]) for s in scores)
    return [i for i, s in enumerate(scores) if (s[0], s[1]) == best]


def outcome_vectors(scores) -> dict:
    """Joint-win indicator, split win share and VP for every player."""
    win = winners_of(scores)
    joint = [1.0 if i in win else 0.0 for i in range(len(scores))]
    share = [j / len(win) for j in joint]
    vp = [float(s[0]) for s in scores]
    return {"joint": joint, "share": share, "vp": vp}
