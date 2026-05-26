"""
Double DQN Agent for Puerto Rico self-play benchmark.

Architecture: ResidualMLP (identical backbone to PPOAgent)
  obs(D) → Embed(LayerNorm+ReLU) → N×ResidualBlock → Q-values(200)

References:
  - Double DQN: van Hasselt et al. (2016)
  - Backbone: identical to agents/ppo_agent.py
"""

import numpy as np
import torch
import torch.nn as nn


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualBlock(nn.Module):
    """Pre-norm residual block: x + MLP(LayerNorm(x))"""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DoubleDQNAgent(nn.Module):
    """
    Double DQN Agent for Puerto Rico.

    Outputs Q(s, a) for all 200 actions simultaneously.
    Invalid actions are masked with -1e8 during action selection.
    Standard configuration: hidden_dim=512, num_res_blocks=3 (~2.3M params).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 200,
        hidden_dim: int = 512,
        num_res_blocks: int = 3,
    ):
        super().__init__()
        self.action_dim = action_dim

        self.embed = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            *[ResidualBlock(hidden_dim) for _ in range(num_res_blocks)]
        )
        self.q_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, action_dim), std=0.01),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns Q(s, a) for all actions. Shape: (B, action_dim)."""
        return self.q_head(self.trunk(self.embed(x)))

    def get_action(
        self,
        x: torch.Tensor,
        action_mask: torch.Tensor,
        epsilon: float = 0.0,
    ) -> torch.Tensor:
        """
        Epsilon-greedy action selection with invalid action masking.

        Args:
            x: Observation tensor, shape (B, obs_dim)
            action_mask: Binary mask 1=valid, shape (B, action_dim)
            epsilon: Exploration probability

        Returns:
            actions: shape (B,)
        """
        B = x.shape[0]
        actions = torch.zeros(B, dtype=torch.long, device=x.device)

        with torch.no_grad():
            q_all = self.forward(x)  # (B, action_dim)

        for b in range(B):
            mask_np = action_mask[b].cpu().numpy()
            valid = np.where(mask_np > 0.5)[0]
            if len(valid) == 0:
                actions[b] = 15  # fallback: Pass
                continue
            if np.random.rand() < epsilon:
                actions[b] = int(np.random.choice(valid))
            else:
                huge_neg = torch.tensor(-1e8, dtype=q_all.dtype, device=q_all.device)
                masked_q = torch.where(action_mask[b] > 0.5, q_all[b], huge_neg)
                actions[b] = masked_q.argmax()

        return actions

    # Provide same interface as PPOAgent for eval compatibility
    def get_action_and_value(self, x: torch.Tensor, action_mask: torch.Tensor,
                              epsilon: float = 0.0, action=None, **kwargs):
        """Compatibility interface with PPOAgent. Returns (action, logp=0, entropy=0, value=0)."""
        act = self.get_action(x, action_mask, epsilon=epsilon)
        dummy = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
        return act, dummy, dummy, dummy


class ReplayBuffer:
    """
    Circular replay buffer for Double DQN self-play.

    All 3 agents' transitions are stored in a single shared buffer.
    Stores: (obs, next_obs, action, reward, done, mask, next_mask)
    """

    def __init__(self, capacity: int, obs_dim: int, action_dim: int = 200):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.pos = 0
        self.size = 0

        self.obs       = np.zeros((capacity, obs_dim),    dtype=np.float32)
        self.next_obs  = np.zeros((capacity, obs_dim),    dtype=np.float32)
        self.actions   = np.zeros(capacity,               dtype=np.int64)
        self.rewards   = np.zeros(capacity,               dtype=np.float32)
        self.dones     = np.zeros(capacity,               dtype=np.float32)
        self.masks     = np.zeros((capacity, action_dim), dtype=np.float32)
        self.next_masks= np.zeros((capacity, action_dim), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, mask, next_mask):
        self.obs[self.pos]        = obs
        self.next_obs[self.pos]   = next_obs
        self.actions[self.pos]    = action
        self.rewards[self.pos]    = reward
        self.dones[self.pos]      = float(done)
        self.masks[self.pos]      = mask
        self.next_masks[self.pos] = next_mask
        self.pos  = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: str = "cpu"):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.obs[idx]).to(device),
            torch.FloatTensor(self.next_obs[idx]).to(device),
            torch.LongTensor(self.actions[idx]).to(device),
            torch.FloatTensor(self.rewards[idx]).to(device),
            torch.FloatTensor(self.dones[idx]).to(device),
            torch.FloatTensor(self.masks[idx]).to(device),
            torch.FloatTensor(self.next_masks[idx]).to(device),
        )

    def __len__(self):
        return self.size
