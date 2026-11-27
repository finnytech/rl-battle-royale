"""Main TPU v5e Runner for 250-Agent 410m Ring RL Battle Royale.

Usage in Google Colab (TPU v5e-1):
  1. Set Colab Secret `SIM_INGEST_KEY` and `WORKER_INGEST_URL` (https://<your-worker>.workers.dev/api/ingest)
  2. Run `python -m sim.run_colab`
"""

import os
import time
import numpy as np
import jax
import jax.numpy as jnp

from sim.config import SimConfig
from sim.disasters import get_disaster_label
from sim.sim_core import get_observations, reset_sim, step_sim
from sim.premade_agents import init_premade_population, sample_premade_actions, update_premade_population
from sim.training import (
    compute_custom_intrinsic_reward,
    init_custom_engine,
    step_custom_policy,
    update_custom_engine,
)
from sim.telemetry_client import TelemetryClient, get_ingest_key


def _pack_frame(state, attn_weights, round_wins, cfg: SimConfig, events: list[str]) -> dict:
    """Pack compact JSON telemetry frame for the Cloudflare Worker -> Three.js Web Dashboard."""
    pos_np = np.asarray(state.pos)
    hp_np = np.asarray(state.hp)
    alive_np = np.asarray(state.alive)
    yaw_np = np.asarray(state.yaw)
    limb_np = np.asarray(state.limb_angles)
    grab_np = np.asarray(state.grab_target)
    car_pos_np = np.asarray(state.car_pos)
    car_active_np = np.asarray(state.car_active)

    agents_compact = []
    for i in range(cfg.num_agents):
        agents_compact.append([
            round(float(pos_np[i, 0]), 2),
            round(float(pos_np[i, 1]), 2),
            round(float(pos_np[i, 2]), 2),
            round(float(yaw_np[i]), 2),
            round(float(hp_np[i]), 1),
            1 if alive_np[i] else 0,
            int(grab_np[i]),
            round(float(limb_np[i, 0, 0]), 2),
            round(float(limb_np[i, 1, 0]), 2),
        ])

    cars_compact = [
        [round(float(car_pos_np[c, 0]), 2), round(float(car_pos_np[c, 2]), 2)]
        for c in range(cfg.max_npc_cars)
        if car_active_np[c]
    ]

    dis_id = int(state.disaster.disaster_id)
    alive_count = int(np.sum(alive_np))

    # Top 10 leaderboard by HP + survival + round wins
    top_indices = np.argsort(-(alive_np * 1000.0 + hp_np + np.array(round_wins) * 200.0))[:10]
    leaderboard = [
        {
            "id": int(idx),
            "isCustom": idx == cfg.custom_agent_id,
            "hp": round(float(hp_np[idx]), 1),
            "alive": bool(alive_np[idx]),
            "wins": int(round_wins[idx]),
        }
        for idx in top_indices
    ]

    return {
        "ts": int(time.time() * 1000),
        "round": int(state.round_num),
        "matchTime": round(float(state.match_time), 1),
        "aliveCount": alive_count,
        "ringRadius": round(float(state.ring_radius), 2),
        "shrinkTimer": round(float(state.shrink_timer), 1),
        "shrinkCount": int(state.shrink_count),
        "disaster": {
            "id": dis_id,
            "name": get_disaster_label(dis_id),
            "category": int(state.disaster.category),
            "origin": [round(float(x), 1) for x in np.asarray(state.disaster.origin)],
            "intensity": round(float(state.disaster.intensity), 2),
            "timer": round(float(state.disaster.timer), 1),
        },
        "customAgent": {
            "id": cfg.custom_agent_id,
            "alive": bool(alive_np[cfg.custom_agent_id]),
            "hp": round(float(hp_np[cfg.custom_agent_id]), 1),
            "wins": int(round_wins[cfg.custom_agent_id]),
            "attn": [round(float(x), 3) for x in np.asarray(attn_weights)],
        },
        "cars": cars_compact,
        "agents": agents_compact,
        "leaderboard": leaderboard,
        "events": events[-5:],
    }


def main() -> None:
    cfg = SimConfig()
    print(f"[TPU-Sim] JAX devices: {jax.devices()}")
    worker_url = os.environ.get("WORKER_INGEST_URL", "http://127.0.0.1:8787/api/ingest")
    telemetry = TelemetryClient(worker_url, get_ingest_key())

    key = jax.random.PRNGKey(42)
    k_sim, k_cust, k_prem = jax.random.split(key, 3)

    state = reset_sim(k_sim, cfg, round_num=1)
    cust_model, cust_params, cust_tx, cust_opt = init_custom_engine(k_cust, cfg.obs_dim, cfg.action_dim)
    prem_model, prem_params, prem_tx, prem_opt = init_premade_population(
        k_prem, cfg.num_agents - 1, cfg.obs_dim, cfg.action_dim
    )

    @jax.jit
    def jit_rollout_step(st, cp, pp, rng):
        k1, k2 = jax.random.split(rng)
        obs = get_observations(st, cfg)
        c_act, c_lp, c_val, attn = step_custom_policy(cust_model, cp, obs[0], k1)
        p_act, p_lp, p_val = sample_premade_actions(prem_model, pp, obs[1:], k2)
        actions = jnp.concatenate([c_act[None, :], p_act], axis=0)
        next_st, rewards, done = step_sim(st, actions, cfg)
        c_rew = compute_custom_intrinsic_reward(obs[0], c_act, rewards[0])
        rewards = rewards.at[0].set(c_rew)
        return next_st, obs, actions, rewards, c_lp, c_val, p_lp, p_val, attn, done

    jit_update_custom = jax.jit(lambda p, o, obs, act, lp, adv, ret: update_custom_engine(cust_model, p, o, cust_tx, obs, act, lp, adv, ret))
    jit_update_premade = jax.jit(lambda p, o, obs, act, lp, adv, ret: update_premade_population(prem_model, p, o, prem_tx, obs, act, lp, adv, ret))

    rollout_len = 64
    round_wins = [0] * cfg.num_agents
    events: list[str] = ["Simulation initialized on TPU! 410m Red Ring active."]
    prev_alive = np.ones(cfg.num_agents, dtype=bool)
    prev_dis_id = int(state.disaster.disaster_id)

    while True:
        obs_buf, act_buf, rew_buf = [], [], []
        clp_buf, cval_buf, plp_buf, pval_buf = [], [], [], []
        last_attn = jnp.array([0.25, 0.25, 0.25, 0.25])

        for _ in range(rollout_len):
            key, step_key = jax.random.split(key)
            state, obs, actions, rewards, c_lp, c_val, p_lp, p_val, last_attn, done = jit_rollout_step(
                state, cust_params, prem_params, step_key
            )
            obs_buf.append(obs)
            act_buf.append(actions)
            rew_buf.append(rewards)
            clp_buf.append(c_lp)
            cval_buf.append(c_val)
            plp_buf.append(p_lp)
            pval_buf.append(p_val)

            # Event tracking for live Kill-Feed
            cur_alive = np.asarray(state.alive)
            eliminated = np.where(prev_alive & (~cur_alive))[0]
            for eid in eliminated[:3]:
                tag = "CUSTOM #000" if eid == 0 else f"Agent #{eid:03d}"
                reason = "0 HP" if float(state.hp[eid]) <= 0.0 else "RING OUT"
                events.append(f"{tag} eliminated ({reason})")
            prev_alive = cur_alive

            cur_dis_id = int(state.disaster.disaster_id)
            if cur_dis_id != prev_dis_id:
                events.append(f"DISASTER: {get_disaster_label(cur_dis_id)}")
                prev_dis_id = cur_dis_id

            # Push telemetry frame
            telemetry.push_frame(_pack_frame(state, last_attn, round_wins, cfg, events))

            if bool(done):
                winners = np.where(cur_alive)[0]
                if len(winners) > 0:
                    w = int(winners[0])
                    round_wins[w] += 1
                    w_name = "CUSTOM #000" if w == 0 else f"Agent #{w:03d}"
                    events.append(f"WINNER Round #{int(state.round_num)}: {w_name}!")
                key, r_key = jax.random.split(key)
                state = reset_sim(r_key, cfg, round_num=int(state.round_num) + 1)
                prev_alive = np.ones(cfg.num_agents, dtype=bool)
                break

            time.sleep(0.015)

        if len(obs_buf) >= 16:
            obs_t = jnp.stack(obs_buf)
            act_t = jnp.stack(act_buf)
            rew_t = jnp.stack(rew_buf)
            clp_t = jnp.stack(clp_buf)
            cval_t = jnp.stack(cval_buf)
            plp_t = jnp.stack(plp_buf)
            pval_t = jnp.stack(pval_buf)

            # Simple discounted returns
            gamma = 0.99
            rets = np.zeros_like(np.asarray(rew_t))
            running = np.zeros((cfg.num_agents,), dtype=np.float32)
            rew_np = np.asarray(rew_t)
            for t_idx in reversed(range(len(obs_buf))):
                running = rew_np[t_idx] + gamma * running
                rets[t_idx] = running
            rets_j = jnp.asarray(rets)

            c_adv = rets_j[:, 0] - cval_t
            cust_params, cust_opt, _ = jit_update_custom(
                cust_params, cust_opt, obs_t[:, 0], act_t[:, 0], clp_t, c_adv, rets_j[:, 0]
            )
            p_adv = rets_j[:, 1:] - pval_t
            prem_params, prem_opt, _ = jit_update_premade(
                prem_params, prem_opt, obs_t[:, 1:], act_t[:, 1:], plp_t, p_adv, rets_j[:, 1:]
            )


if __name__ == "__main__":
    main()
