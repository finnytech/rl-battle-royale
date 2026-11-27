"""Custom Designed RL Engine (Agent #000) — `training.py`.

Our custom architecture that competes against the 249 premade Flax PPO agents:
- Spatial Danger Attention Head: weighs incoming threats (NPC cars, disaster origin, ring border)
- Residual Limb-Coordinator MLP: coordinates 4-limb locomotion + grab/throw timing
- Intrinsic Tactical Reward Shaping:
  * Bonus for staying safe inside shrinking ring margin
  * Bonus for dodging fast-approaching NPC cars
  * Bonus for grabbing/throwing opponents near the red ring border
"""

from typing import Any
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax


class SpatialDangerAttention(nn.Module):
    embed_dim: int = 64

    @nn.compact
    def __call__(self, obs: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        # Split observation into self-state, ring-state, car-threat, and disaster-threat tokens
        self_tok = nn.Dense(self.embed_dim)(obs[..., :26])
        ring_tok = nn.Dense(self.embed_dim)(obs[..., 26:30])
        car_tok = nn.Dense(self.embed_dim)(obs[..., 30:36])
        dis_tok = nn.Dense(self.embed_dim)(obs[..., 36:45])

        tokens = jnp.stack([self_tok, ring_tok, car_tok, dis_tok], axis=-2)  # [..., 4, D]
        q = nn.Dense(self.embed_dim)(self_tok)[..., None, :]                  # [..., 1, D]
        k = nn.Dense(self.embed_dim)(tokens)
        v = nn.Dense(self.embed_dim)(tokens)

        scores = jnp.sum(q * k, axis=-1) / jnp.sqrt(float(self.embed_dim))
        attn_weights = jax.nn.softmax(scores, axis=-1)                        # [..., 4]
        context = jnp.sum(attn_weights[..., None] * v, axis=-2)               # [..., D]
        return nn.LayerNorm()(self_tok + context), attn_weights


class CustomApexEngine(nn.Module):
    """Custom Actor-Critic with Spatial Danger Attention + Residual Limb Policy."""
    action_dim: int = 11
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, obs: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        ctx, attn_weights = SpatialDangerAttention(embed_dim=self.hidden_dim)(obs)
        h1 = nn.silu(nn.Dense(self.hidden_dim)(ctx))
        h2 = nn.silu(nn.Dense(self.hidden_dim)(h1)) + h1  # Residual block

        # Separate specialized heads: locomotion (8), steering/grab/jump (3)
        limb_mean = nn.tanh(nn.Dense(8)(h2))
        tactic_mean = nn.tanh(nn.Dense(3)(h2))
        mean = jnp.concatenate([limb_mean, tactic_mean], axis=-1)

        log_std = self.param("log_std", nn.initializers.constant(-0.4), (self.action_dim,))
        value = nn.Dense(1)(h2)[..., 0]
        return mean, log_std, value, attn_weights


def compute_custom_intrinsic_reward(obs: jnp.ndarray, action: jnp.ndarray, base_reward: jnp.ndarray) -> jnp.ndarray:
    """Shape rewards for Agent #000 to master ring safety, car dodging, and edge throws."""
    dist_to_edge = obs[25] * 210.0
    car_dist = jnp.linalg.norm(obs[30:32] * 100.0)
    is_grabbing = obs[36] > 0.5

    # Reward staying at least 18m inside the red ring
    ring_safety = jnp.where(dist_to_edge > 18.0, 0.04, -0.15)
    # Reward dodging close NPC cars
    car_dodge = jnp.where((car_dist < 14.0) & (jnp.linalg.norm(action[:8]) > 0.4), 0.12, 0.0)
    # Reward throwing when near the ring border
    edge_throw = jnp.where(is_grabbing & (dist_to_edge < 35.0) & (action[9] < -0.35), 1.5, 0.0)

    return base_reward + ring_safety + car_dodge + edge_throw


def init_custom_engine(key: jax.Array, obs_dim: int = 64, action_dim: int = 11, lr: float = 4e-4):
    model = CustomApexEngine(action_dim=action_dim)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr))
    params = model.init(key, jnp.zeros((obs_dim,), dtype=jnp.float32))
    opt_state = tx.init(params)
    return model, params, tx, opt_state


def step_custom_policy(model: CustomApexEngine, params: Any, obs: jnp.ndarray, key: jax.Array):
    mean, log_std, value, attn_weights = model.apply(params, obs)
    std = jnp.exp(jnp.clip(log_std, -3.0, 0.4))
    action = jnp.clip(mean + std * jax.random.normal(key, mean.shape), -1.0, 1.0)
    log_prob = -0.5 * jnp.sum(((action - mean) / (std + 1e-6)) ** 2 + 2 * log_std + jnp.log(2 * jnp.pi), axis=-1)
    return action, log_prob, value, attn_weights


def update_custom_engine(
    model: CustomApexEngine,
    params: Any,
    opt_state: Any,
    tx: optax.GradientTransformation,
    obs_batch: jnp.ndarray,     # [T, obs_dim]
    act_batch: jnp.ndarray,     # [T, action_dim]
    old_lp_batch: jnp.ndarray,  # [T]
    adv_batch: jnp.ndarray,     # [T]
    ret_batch: jnp.ndarray,     # [T]
):
    def loss_fn(p):
        means, log_stds, values, _ = jax.vmap(lambda x: model.apply(p, x))(obs_batch)
        stds = jnp.exp(jnp.clip(log_stds, -3.0, 0.4))
        new_lp = -0.5 * jnp.sum(((act_batch - means) / (stds + 1e-6)) ** 2 + 2 * log_stds + jnp.log(2 * jnp.pi), axis=-1)
        ratio = jnp.exp(new_lp - old_lp_batch)
        adv_norm = (adv_batch - jnp.mean(adv_batch)) / (jnp.std(adv_batch) + 1e-6)
        clip_loss = -jnp.mean(jnp.minimum(ratio * adv_norm, jnp.clip(ratio, 0.8, 1.2) * adv_norm))
        val_loss = 0.5 * jnp.mean((values - ret_batch) ** 2)
        entropy = jnp.mean(jnp.sum(log_stds + 0.5 * jnp.log(2 * jnp.pi * jnp.e), axis=-1))
        return clip_loss + 0.5 * val_loss - 0.015 * entropy

    loss, grads = jax.value_and_grad(loss_fn)(params)
    updates, new_opt_state = tx.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), new_opt_state, loss
