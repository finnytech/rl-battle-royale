"""Custom Designed RL Engine (Agent #000) in PyTorch — `training.py`.

Competes against the 249 premade PPO agents with:
- Spatial Danger Attention Head (Self, Ring, Cars, Disaster)
- Residual Limb-Coordinator MLP
- Intrinsic Tactical Reward Shaping (ring safety, car dodging, edge throws)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialDangerAttention(nn.Module):
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.embed_dim = embed_dim
        self.self_proj = nn.Linear(26, embed_dim)
        self.ring_proj = nn.Linear(4, embed_dim)
        self.car_proj = nn.Linear(6, embed_dim)
        self.dis_proj = nn.Linear(9, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.self_proj(obs[..., :26])
        r = self.ring_proj(obs[..., 26:30])
        c = self.car_proj(obs[..., 30:36])
        d = self.dis_proj(obs[..., 36:45])
        tokens = torch.stack([s, r, c, d], dim=-2)  # [..., 4, D]
        q = self.q_proj(s).unsqueeze(-2)            # [..., 1, D]
        k = self.k_proj(tokens)
        v = self.v_proj(tokens)
        scores = torch.sum(q * k, dim=-1) / math.sqrt(float(self.embed_dim))
        attn = F.softmax(scores, dim=-1)            # [..., 4]
        ctx = torch.sum(attn.unsqueeze(-1) * v, dim=-2)
        return self.norm(s + ctx), attn


class CustomApexEngine(nn.Module):
    def __init__(self, obs_dim: int = 64, action_dim: int = 11, hidden_dim: int = 128):
        super().__init__()
        self.attn = SpatialDangerAttention(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.limb_head = nn.Linear(hidden_dim, 8)
        self.tactic_head = nn.Linear(hidden_dim, 3)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.4))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx, attn_weights = self.attn(obs)
        h1 = F.silu(self.fc1(ctx))
        h2 = F.silu(self.fc2(h1)) + h1
        mean = torch.cat([torch.tanh(self.limb_head(h2)), torch.tanh(self.tactic_head(h2))], dim=-1)
        val = self.value_head(h2).squeeze(-1)
        return mean, self.log_std, val, attn_weights

    @torch.no_grad()
    def step_policy(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, val, attn = self.forward(obs)
        std = torch.exp(torch.clamp(log_std, -3.0, 0.4))
        action = torch.clamp(mean + std * torch.randn_like(mean), -1.0, 1.0)
        log_prob = -0.5 * torch.sum(
            ((action - mean) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi),
            dim=-1,
        )
        return action, log_prob, val, attn


@torch.no_grad()
def compute_custom_intrinsic_reward(obs: torch.Tensor, action: torch.Tensor, base_reward: torch.Tensor) -> torch.Tensor:
    dist_to_edge = float(obs[25].item()) * 210.0
    car_dist = float(torch.linalg.norm(obs[30:32] * 100.0).item())
    is_grabbing = float(obs[36].item()) > 0.5

    ring_safety = 0.04 if dist_to_edge > 18.0 else -0.15
    car_dodge = 0.12 if (car_dist < 14.0 and float(torch.linalg.norm(action[:8]).item()) > 0.4) else 0.0
    edge_throw = 1.5 if (is_grabbing and dist_to_edge < 35.0 and float(action[9].item()) < -0.35) else 0.0
    return base_reward + ring_safety + car_dodge + edge_throw


def update_custom_engine(
    model: CustomApexEngine,
    optimizer: torch.optim.Optimizer,
    obs_batch: torch.Tensor,     # [T, obs_dim]
    act_batch: torch.Tensor,     # [T, action_dim]
    old_lp_batch: torch.Tensor,  # [T]
    adv_batch: torch.Tensor,     # [T]
    ret_batch: torch.Tensor,     # [T]
    mark_step_fn=None,
) -> float:
    mean, log_std, values, _ = model(obs_batch)
    std = torch.exp(torch.clamp(log_std, -3.0, 0.4))
    new_lp = -0.5 * torch.sum(
        ((act_batch - mean) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi),
        dim=-1,
    )
    ratio = torch.exp(new_lp - old_lp_batch)
    adv_norm = (adv_batch - adv_batch.mean()) / (adv_batch.std() + 1e-6)
    clip_loss = -torch.mean(torch.minimum(ratio * adv_norm, torch.clamp(ratio, 0.8, 1.2) * adv_norm))
    val_loss = 0.5 * torch.mean((values - ret_batch) ** 2)
    entropy = torch.mean(torch.sum(log_std + 0.5 * math.log(2.0 * math.pi * math.e), dim=-1))
    loss = clip_loss + 0.5 * val_loss - 0.015 * entropy

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    optimizer.step()
    if mark_step_fn is not None:
        mark_step_fn()
    return float(loss.item())
