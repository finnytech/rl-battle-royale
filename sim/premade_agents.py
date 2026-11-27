"""249 Premade JAX/Flax PPO Agents (vmapped on TPU v5e).

Each of the 249 agents (#001..#249) has its own independent parameter tree,
updated in parallel via `jax.vmap` so all 249 policies run in < 1 ms on TPU v5e.
"""

from typing import Any
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax


class PremadeActorCritic(nn.Module):
    action_dim: int = 11
    hidden_dim: int = 64

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        h = nn.tanh(nn.Dense(self.hidden_dim)(x))
        h = nn.tanh(nn.Dense(self.hidden_dim)(h))
        mean = nn.tanh(nn.Dense(self.action_dim)(h))
        log_std = self.param("log_std", nn.initializers.constant(-0.5), (self.action_dim,))
        value = nn.Dense(1)(h)[..., 0]
        return mean, log_std, value


def init_premade_population(
    key: jax.Array,
    num_premade: int = 249,
    obs_dim: int = 64,
    action_dim: int = 11,
    lr: float = 3e-4,
) -> tuple[PremadeActorCritic, Any, optax.GradientTransformation, Any]:
    """Initialize 249 independent Flax parameter trees and optimizer states via vmap."""
    model = PremadeActorCritic(action_dim=action_dim)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr))

    dummy_obs = jnp.zeros((obs_dim,), dtype=jnp.float32)
    keys = jax.random.split(key, num_premade)
    params = jax.vmap(lambda k: model.init(k, dummy_obs))(keys)
    opt_state = jax.vmap(tx.init)(params)
    return model, params, tx, opt_state


def sample_premade_actions(
    model: PremadeActorCritic,
    params: Any,
    obs: jnp.ndarray,
    key: jax.Array,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample actions for all 249 premade agents in parallel. obs: [249, obs_dim]."""
    means, log_stds, values = jax.vmap(model.apply)(params, obs)
    stds = jnp.exp(jnp.clip(log_stds, -3.0, 0.5))
    eps = jax.random.normal(key, means.shape)
    actions = jnp.clip(means + stds * eps, -1.0, 1.0)
    log_probs = -0.5 * jnp.sum(((actions - means) / (stds + 1e-6)) ** 2 + 2 * log_stds + jnp.log(2 * jnp.pi), axis=-1)
    return actions, log_probs, values


def update_premade_population(
    model: PremadeActorCritic,
    params: Any,
    opt_state: Any,
    tx: optax.GradientTransformation,
    obs_batch: jnp.ndarray,       # [T, 249, obs_dim]
    act_batch: jnp.ndarray,       # [T, 249, action_dim]
    old_lp_batch: jnp.ndarray,    # [T, 249]
    adv_batch: jnp.ndarray,       # [T, 249]
    ret_batch: jnp.ndarray,       # [T, 249]
) -> tuple[Any, Any, jnp.ndarray]:
    """Single-step vectorized PPO update across all 249 independent agents."""

    def loss_single(p, o, a, old_lp, adv, ret):
        means, log_stds, values = jax.vmap(lambda x: model.apply(p, x))(o)
        stds = jnp.exp(jnp.clip(log_stds, -3.0, 0.5))
        new_lp = -0.5 * jnp.sum(((a - means) / (stds + 1e-6)) ** 2 + 2 * log_stds + jnp.log(2 * jnp.pi), axis=-1)
        ratio = jnp.exp(new_lp - old_lp)
        adv_norm = (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-6)
        clip_loss = -jnp.mean(jnp.minimum(ratio * adv_norm, jnp.clip(ratio, 0.8, 1.2) * adv_norm))
        val_loss = 0.5 * jnp.mean((values - ret) ** 2)
        entropy = jnp.mean(jnp.sum(log_stds + 0.5 * jnp.log(2 * jnp.pi * jnp.e), axis=-1))
        return clip_loss + 0.5 * val_loss - 0.01 * entropy

    def update_one(p, opt_s, o, a, lp, adv, ret):
        loss, grads = jax.value_and_grad(loss_single)(p, o, a, lp, adv, ret)
        updates, new_opt_s = tx.update(grads, opt_s, p)
        return optax.apply_updates(p, updates), new_opt_s, loss

    # Transpose [T, 249, ...] -> [249, T, ...] for vmap over agents
    new_params, new_opt_state, losses = jax.vmap(update_one)(
        params,
        opt_state,
        jnp.swapaxes(obs_batch, 0, 1),
        jnp.swapaxes(act_batch, 0, 1),
        jnp.swapaxes(old_lp_batch, 0, 1),
        jnp.swapaxes(adv_batch, 0, 1),
        jnp.swapaxes(ret_batch, 0, 1),
    )
    return new_params, new_opt_state, jnp.mean(losses)
