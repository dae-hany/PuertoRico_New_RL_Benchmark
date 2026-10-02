#!/usr/bin/env python3
"""Rollout-based role selectors (PROTOCOL.md part C).

At each of its role selections, selector G_b plays every legal role in
version b of the phase (S, D1 or A) from a copy of the current state and
estimates its own value from 24 continuation rollouts by SP-PPO-0. It selects
the role with the highest mean win indicator, then the highest mean VP margin
over the best opponent, then the lowest role index. Its in-phase decisions
and both opponents are SP-PPO-0 (greedy). Decks 20268000-20268099, selector
seats 0, 1, 2.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rc_common as C  # noqa: E402
import common  # noqa: E402
from common import keyed_uniform, winners_of  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import match_lib as M  # noqa: E402
import phase_lib as L  # noqa: E402
import xi_measure as X  # noqa: E402
from configs.constants import Phase  # noqa: E402

K = 24


class RolloutSelector:
    def __init__(self, branch: str):
        self.branch = branch
        self.inphase = M._ppo(C.CHAMPION)
        self.log = []

    def act(self, env, ctx) -> int:
        game = env.unwrapped.game
        if game.current_phase != Phase.END_ROUND:
            return X._proxy_action(env, self.inphase)
        seat = ctx["seat"]
        mask = env.observe(env.agent_selection)["action_mask"]
        legal = [a for a in range(6) if mask[a] > 0.5]
        sigma = int(keyed_uniform("rc-sel", ctx["deck"], seat, game.round_number) * 2 ** 31)
        best, values = None, {}
        for phi in legal:
            res = L.branch_outcomes(env, phi, seat, self.branch, sigma, K)
            done = [s for s in res["scores"] if s is not None]
            win = np.mean([1.0 if seat in winners_of(s) else 0.0 for s in done])
            margin = np.mean([s[seat][0] - max(s[j][0] for j in range(3) if j != seat)
                              for s in done])
            values[phi] = [float(win), float(margin), len(res["scores"]) - len(done)]
            key = (win, margin, -phi)
            if best is None or key > best[0]:
                best = (key, phi)
        self.log.append({"round": game.round_number, "values": values, "choice": best[1]})
        return best[1]


def _game(job):
    torch.set_num_threads(1)
    branch, deck, seat = job
    tok = L.reference_token("ppo_std_s0")
    X.set_rollout_policy(tok, None)
    X._AGENT_CACHE[tok] = M._ppo(C.CHAMPION)   # built in the parent, shared after fork
    perm = next(i for i, s in enumerate(M.SEATINGS) if s.index(0) == seat)
    focal = RolloutSelector(branch)
    opponents = [M.Agent({"kind": "ppo", "checkpoint": C.CHAMPION}) for _ in range(2)]
    started = time.perf_counter()
    row = M.play(focal, opponents, deck, perm)
    row.update({"branch": branch, "seat": seat, "decisions": focal.log,
                "elapsed_s": round(time.perf_counter() - started, 1)})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branches", default="S,D1,A")
    ap.add_argument("--decks", default="20268000:20268100")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in args.decks.split(":"))
    C.write_manifest(out, args, champion_sha256=common.sha256_file(C.ROOT / C.CHAMPION),
                     torch=torch.__version__)
    path = out / "games.jsonl"
    done = set()
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            done.add((r["branch"], r["deck"], r["seat"]))
    jobs = [(b, d, s) for d in range(lo, hi) for s in range(3) for b in args.branches.split(",")
            if (b, d, s) not in done]
    print(json.dumps({"tasks": len(jobs)}), flush=True)
    assert L.reference_token("ppo_std_s0") == "ppo:" + C.CHAMPION
    M._ppo(C.CHAMPION)
    with mp.get_context("fork").Pool(args.workers) as pool, open(path, "a") as f:
        for n, row in enumerate(pool.imap_unordered(_game, jobs), 1):
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"{n}/{len(jobs)} games", flush=True)
    rows = [json.loads(line) for line in open(path)]
    if len({(r["branch"], r["deck"], r["seat"]) for r in rows}) == 3 * (hi - lo) * len(args.branches.split(",")):
        (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


if __name__ == "__main__":
    os.chdir(C.ROOT)
    main()
