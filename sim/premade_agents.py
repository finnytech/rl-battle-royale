"""249 Premade Batched PyTorch PPO Agents (runs in parallel on TPU/XLA, CUDA, CPU).

Uses batched weight tensors [249, in_dim, out_dim] so all 249 independent
policies execute and update in a single vectorized forward/backward pass.
"""

import math
import torch
import torch.nn as nn


class BatchedPremadePopulation(nn.Module):
    def __init__(self, num_agents: int = 249, obs_dim: int = 64, action_dim: int = 11, hidden_dim: int = 64):
        super().__init__()
        self.num_agents = num_agents
        self.action_dim = action_dim

        def _init_w(in_d: int, out_d: int) -> nn.Parameter:
            scale = math.sqrt(2.0 / in_d)
            return nn.Parameter(torch.randn(num_agents, in_d, out_d) * scale)

        self.w1 = _init_w(obs_dim, hidden_dim)
        self.b1 = nn.Parameter(torch.zeros(num_agents, hidden_dim))
        self.w2 = _init_w(hidden_dim, hidden_dim)
        self.b2 = nn.Parameter(torch.zeros(num_agents, hidden_dim))
        self.w_act = _init_w(hidden_dim, action_dim)
        self.b_act = nn.Parameter(torch.zeros(num_agents, action_dim))
        self.w_val = _init_w(hidden_dim, 1)
        self.b_val = nn.Parameter(torch.zeros(num_agents, 1))
        self.log_std = nn.Parameter(torch.full((num_agents, action_dim), -0.5))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """obs: [249, obs_dim] or [T, 249, obs_dim]."""
        if obs.dim() == 2:
            h = torch.tanh(torch.einsum("ni,nio->no", obs, self.w1) + self.b1)
            h = torch.tanh(torch.einsum("ni,nio->no", h, self.w2) + self.b2)
            mean = torch.tanh(torch.einsum("ni,nio->no", h, self.w_act) + self.b_act)
            val = (torch.einsum("ni,nio->no", h, self.w_val) + self.b_val).squeeze(-1)
            return mean, self.log_std, val

        # [T, 249, obs_dim]
        h = torch.tanh(torch.einsum("tni,nio->tno", obs, self.w1) + self.b1.unsqueeze(0))
        h = torch.tanh(torch.einsum("tni,nio->tno", h, self.w2) + self.b2.unsqueeze(0))
        mean = torch.tanh(torch.einsum("tni,nio->tno", h, self.w_act) + self.b_act.unsqueeze(0))
        val = (torch.einsum("tni,nio->tno", h, self.w_val) + self.b_val.unsqueeze(0)).squeeze(-1)
        return mean, self.log_std.unsqueeze(0), val

    @torch.no_grad()
    def sample_actions(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, val = self.forward(obs)
        std = torch.exp(torch.clamp(log_std, -3.0, 0.5))
        actions = torch.clamp(mean + std * torch.randn_like(mean), -1.0, 1.0)
        log_prob = -0.5 * torch.sum(
            ((actions - mean) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi),
            dim=-1,
        )
        return actions, log_prob, val


def update_premade_population(
    pop: BatchedPremadePopulation,
    optimizer: torch.optim.Optimizer,
    obs_batch: torch.Tensor,     # [T, 249, obs_dim]
    act_batch: torch.Tensor,     # [T, 249, action_dim]
    old_lp_batch: torch.Tensor,  # [T, 249]
    adv_batch: torch.Tensor,     # [T, 249]
    ret_batch: torch.Tensor,     # [T, 249]
    mark_step_fn=None,
) -> float:
    mean, log_std, values = pop(obs_batch)
    std = torch.exp(torch.clamp(log_std, -3.0, 0.5))
    new_lp = -0.5 * torch.sum(
        ((act_batch - mean) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi),
        dim=-1,
    )
    ratio = torch.exp(new_lp - old_lp_batch)
    adv_norm = (adv_batch - adv_batch.mean(dim=0, keepdim=True)) / (adv_batch.std(dim=0, keepdim=True) + 1e-6)
    clip_loss = -torch.mean(torch.minimum(ratio * adv_norm, torch.clamp(ratio, 0.8, 1.2) * adv_norm))
    val_loss = 0.5 * torch.mean((values - ret_batch) ** 2)
    entropy = torch.mean(torch.sum(log_std + 0.5 * math.log(2.0 * math.pi * math.e), dim=-1))
    loss = clip_loss + 0.5 * val_loss - 0.01 * entropy

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(pop.parameters(), 0.5)
    optimizer.step()
    if mark_step_fn is not None:
        mark_step_fn()
    return float(loss.item())
