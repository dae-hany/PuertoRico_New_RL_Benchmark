"""
bc_train.py — behavior cloning on AVA demonstrations (WS1: BC → BC+PPO).

Trains the PPOAgent architecture with masked cross-entropy on the expert
action; the value head is left at initialization (the PPO fine-tune re-fits
it). Saves a checkpoint loadable by evaluate.py ('ppo' token) and by
train_ppo.py --init_from.

Usage:
  python bc_train.py --data 'results/bc_dataset/shard_*.npz' \
      --out results/bc/bc_ava.pt --epochs 3
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from agents.ppo_agent import PPOAgent

OBS_DIM = 293
ACT_DIM = 200


def load_shards(pattern: str):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no shards match {pattern}")
    obs, act, mask, shard_of = [], [], [], []
    for si, f in enumerate(files):
        d = np.load(f)
        obs.append(d["obs"])
        act.append(d["action"])
        mask.append(d["mask"])
        shard_of.append(np.full(len(d["action"]), si, dtype=np.int16))
    return (np.concatenate(obs), np.concatenate(act),
            np.concatenate(mask), np.concatenate(shard_of), files)


def main():
    p = argparse.ArgumentParser(description="Behavior cloning from AVA demos")
    p.add_argument("--data",   type=str, default="results/bc_dataset/shard_*.npz")
    p.add_argument("--out",    type=str, default="results/bc/bc_ava.pt")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr",     type=float, default=3e-4)
    p.add_argument("--seed",   type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--val_shard", type=int, default=-1,
                   help="shard index held out for validation (-1 = last)")
    args = p.parse_args()
    os.chdir(ROOT)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    obs, act, mask, shard_of, files = load_shards(args.data)
    n_shards = shard_of.max() + 1
    val_shard = args.val_shard if args.val_shard >= 0 else n_shards - 1
    val_idx = np.where(shard_of == val_shard)[0]
    train_idx = np.where(shard_of != val_shard)[0]
    print(f"{len(files)} shards | train {len(train_idx):,} pairs | "
          f"val {len(val_idx):,} pairs (shard {val_shard}) | device {device}")

    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)
    neg = torch.tensor(-1e8, device=device)

    def masked_logits(o_t, m_t):
        logits = agent.actor_head(agent._shared_features(o_t))
        return torch.where(m_t > 0.5, logits, neg)

    def evaluate_val():
        agent.eval()
        correct, tot, ce = 0, 0, 0.0
        with torch.no_grad():
            for s in range(0, len(val_idx), args.batch_size):
                b = val_idx[s:s + args.batch_size]
                o_t = torch.from_numpy(obs[b].astype(np.float32)).to(device)
                m_t = torch.from_numpy(mask[b].astype(np.float32)).to(device)
                a_t = torch.from_numpy(act[b].astype(np.int64)).to(device)
                ml = masked_logits(o_t, m_t)
                ce += nn.functional.cross_entropy(ml, a_t, reduction="sum").item()
                correct += (ml.argmax(-1) == a_t).sum().item()
                tot += len(b)
        agent.train()
        return correct / tot, ce / tot

    t0 = time.time()
    agent.train()
    for ep in range(args.epochs):
        perm = np.random.permutation(train_idx)
        losses = []
        for s in range(0, len(perm), args.batch_size):
            b = perm[s:s + args.batch_size]
            o_t = torch.from_numpy(obs[b].astype(np.float32)).to(device)
            m_t = torch.from_numpy(mask[b].astype(np.float32)).to(device)
            a_t = torch.from_numpy(act[b].astype(np.int64)).to(device)
            loss = nn.functional.cross_entropy(masked_logits(o_t, m_t), a_t)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()
            losses.append(loss.item())
        acc, vce = evaluate_val()
        print(f"epoch {ep+1}/{args.epochs} | train CE {np.mean(losses):.4f} | "
              f"val CE {vce:.4f} | val top-1 {acc:.4f} | {time.time()-t0:.0f}s",
              flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    acc, vce = evaluate_val()
    torch.save({
        "step": 0,
        "model_state": agent.state_dict(),
        "args": {"bc": True, "data": args.data, "epochs": args.epochs,
                 "val_top1": acc, "val_ce": vce,
                 "expert": "ActionValueAgent(eval)", "egocentric_obs": True},
    }, args.out)
    print(f"saved {args.out} | final val top-1 {acc:.4f}")


if __name__ == "__main__":
    main()
