"""JAX TPU v5e Simulation Core for 250-Agent 410m Ring Battle Royale.

Features:
- 410m diameter red ring on green grass baseplate
- Dynamic escalating ring shrink: 20s (-2m) -> 40s (-5m) -> 40s (-6m) -> reset to 35s (-5m+ escalating)
- 250 articulated agents with full limb control (4 limbs x 2 DOF) + grabbing/throwing
- 3+ NPC Chaos Cars crashing through the crowd
- Dual elimination: 0 HP (damage) OR Ring-Out (outside red ring)
- Automatic match reset when <= 1 survivor remains, awarding big win reward
"""

from typing import NamedTuple
import jax
import jax.numpy as jnp

from sim.config import SimConfig
from sim.disasters import DisasterParams, compute_disaster_forces_and_damage, sample_disaster


class SimState(NamedTuple):
    # Agent states [N = 250]
    pos: jnp.ndarray              # [N, 3] (x, y, z)
    vel: jnp.ndarray              # [N, 3]
    yaw: jnp.ndarray              # [N] facing angle
    limb_angles: jnp.ndarray      # [N, 4, 2] (L_Leg, R_Leg, L_Arm, R_Arm)
    limb_vels: jnp.ndarray        # [N, 4, 2]
    hp: jnp.ndarray               # [N] 0..100
    alive: jnp.ndarray            # [N] bool
    grab_target: jnp.ndarray      # [N] int32 (-1 = none, 0..249 = grabbed agent)
    kills: jnp.ndarray            # [N] int32
    damage_dealt: jnp.ndarray     # [N] float32

    # NPC Chaos Cars [C = 6]
    car_pos: jnp.ndarray          # [C, 3]
    car_vel: jnp.ndarray          # [C, 3]
    car_hp: jnp.ndarray           # [C]
    car_active: jnp.ndarray       # [C] bool

    # Ring & Match state
    ring_radius: jnp.ndarray      # float32 (starts 205.0 -> 410m diameter)
    target_ring_radius: jnp.ndarray
    shrink_count: jnp.ndarray     # int32
    shrink_timer: jnp.ndarray     # float32 countdown to next shrink
    match_time: jnp.ndarray       # float32
    round_num: jnp.ndarray        # int32

    # Active Disaster
    disaster: DisasterParams
    disaster_cooldown: jnp.ndarray
    rng: jax.Array


def _spawn_agents(key: jax.Array, cfg: SimConfig) -> tuple[jnp.ndarray, jnp.ndarray]:
    k1, k2 = jax.random.split(key)
    angles = jax.random.uniform(k1, (cfg.num_agents,), minval=0.0, maxval=2.0 * jnp.pi)
    radii = jnp.sqrt(jax.random.uniform(k2, (cfg.num_agents,), minval=0.0, maxval=1.0)) * (cfg.ring_start_radius * 0.85)
    pos = jnp.stack([radii * jnp.cos(angles), jnp.ones(cfg.num_agents) * 1.1, radii * jnp.sin(angles)], axis=-1)
    return pos, angles


def _spawn_cars(key: jax.Array, ring_radius: jnp.ndarray, cfg: SimConfig) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    c = cfg.max_npc_cars
    angles = jnp.linspace(0.0, 2.0 * jnp.pi, c, endpoint=False)
    r = ring_radius * 0.9
    car_pos = jnp.stack([r * jnp.cos(angles), jnp.ones(c) * 0.8, r * jnp.sin(angles)], axis=-1)
    speed = 38.0
    car_vel = jnp.stack([-speed * jnp.cos(angles), jnp.zeros(c), -speed * jnp.sin(angles)], axis=-1)
    car_hp = jnp.ones(c) * 300.0
    # Default: 3 NPC cars active, up to 6 during vehicle events
    car_active = jnp.arange(c) < 3
    return car_pos, car_vel, car_hp, car_active


def reset_sim(key: jax.Array, cfg: SimConfig, round_num: int = 1) -> SimState:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    pos, yaw = _spawn_agents(k1, cfg)
    ring_r = jnp.array(cfg.ring_start_radius, dtype=jnp.float32)
    car_pos, car_vel, car_hp, car_active = _spawn_cars(k2, ring_r, cfg)
    disaster = sample_disaster(k3, ring_r, jnp.array(False))

    return SimState(
        pos=pos,
        vel=jnp.zeros((cfg.num_agents, 3), dtype=jnp.float32),
        yaw=yaw,
        limb_angles=jnp.zeros((cfg.num_agents, 4, 2), dtype=jnp.float32),
        limb_vels=jnp.zeros((cfg.num_agents, 4, 2), dtype=jnp.float32),
        hp=jnp.ones(cfg.num_agents, dtype=jnp.float32) * cfg.max_hp,
        alive=jnp.ones(cfg.num_agents, dtype=jnp.bool_),
        grab_target=jnp.full(cfg.num_agents, -1, dtype=jnp.int32),
        kills=jnp.zeros(cfg.num_agents, dtype=jnp.int32),
        damage_dealt=jnp.zeros(cfg.num_agents, dtype=jnp.float32),
        car_pos=car_pos,
        car_vel=car_vel,
        car_hp=car_hp,
        car_active=car_active,
        ring_radius=ring_r,
        target_ring_radius=ring_r - (cfg.shrink_first_diameter * 0.5),
        shrink_count=jnp.array(0, dtype=jnp.int32),
        shrink_timer=jnp.array(cfg.shrink_first_interval, dtype=jnp.float32),
        match_time=jnp.array(0.0, dtype=jnp.float32),
        round_num=jnp.array(round_num, dtype=jnp.int32),
        disaster=disaster,
        disaster_cooldown=jnp.array(cfg.disaster_interval_sec, dtype=jnp.float32),
        rng=k4,
    )


def get_observations(state: SimState, cfg: SimConfig) -> jnp.ndarray:
    """Build [N, 64] observation tensor for all 250 agents."""
    n = cfg.num_agents
    dist_center = jnp.sqrt(state.pos[:, 0] ** 2 + state.pos[:, 2] ** 2 + 1e-5)
    dist_to_edge = state.ring_radius - dist_center
    dir_to_center = -state.pos[:, [0, 2]] / dist_center[:, None]

    # Nearest NPC car relative vector [N, 2] and distance
    car_diffs = state.car_pos[None, :, [0, 2]] - state.pos[:, None, [0, 2]]  # [N, C, 2]
    car_dists = jnp.linalg.norm(car_diffs, axis=-1) + jnp.where(state.car_active[None, :], 0.0, 1e4)
    nearest_car_idx = jnp.argmin(car_dists, axis=-1)
    nearest_car_rel = car_diffs[jnp.arange(n), nearest_car_idx] / 100.0
    nearest_car_vel = state.car_vel[nearest_car_idx][:, [0, 2]] / 50.0

    # Nearest alive other agent relative vector [N, 2]
    ag_diffs = state.pos[None, :, [0, 2]] - state.pos[:, None, [0, 2]]
    ag_dists = jnp.linalg.norm(ag_diffs, axis=-1) + jnp.eye(n) * 1e4 + jnp.where(state.alive[None, :], 0.0, 1e4)
    nearest_ag_idx = jnp.argmin(ag_dists, axis=-1)
    nearest_ag_rel = ag_diffs[jnp.arange(n), nearest_ag_idx] / 50.0

    obs = jnp.concatenate([
        state.pos / 210.0,                                          # 3
        state.vel / 40.0,                                           # 3
        jnp.stack([jnp.sin(state.yaw), jnp.cos(state.yaw)], -1),    # 2
        state.limb_angles.reshape(n, 8) / jnp.pi,                   # 8
        state.limb_vels.reshape(n, 8) / 10.0,                       # 8
        (state.hp / cfg.max_hp)[:, None],                           # 1
        (dist_to_edge / 210.0)[:, None],                            # 1
        dir_to_center,                                              # 2
        jnp.broadcast_to(state.ring_radius / 210.0, (n, 1)),        # 1
        jnp.broadcast_to(state.shrink_timer / 40.0, (n, 1)),        # 1
        nearest_car_rel,                                            # 2
        nearest_car_vel,                                            # 2
        nearest_ag_rel,                                             # 2
        (state.grab_target >= 0).astype(jnp.float32)[:, None],      # 1
        jnp.broadcast_to(state.disaster.origin / 210.0, (n, 3)),    # 3
        jnp.broadcast_to(state.disaster.direction, (n, 3)),         # 3
        jnp.broadcast_to((state.disaster.category / 5.0)[None], (n, 1)),  # 1
        jnp.broadcast_to((state.disaster.intensity / 2.5)[None], (n, 1)), # 1
        jnp.zeros((n, cfg.obs_dim - 45), dtype=jnp.float32),        # padding to 64
    ], axis=-1)
    return obs


def step_sim(state: SimState, actions: jnp.ndarray, cfg: SimConfig) -> tuple[SimState, jnp.ndarray, jnp.ndarray]:
    """Advance physics, limbs, grabbing, NPC cars, 210 disasters, and ring shrink by dt.

    Returns: (next_state, rewards [250], done_match bool)
    """
    dt = cfg.dt
    n = cfg.num_agents
    actions = jnp.clip(actions, -1.0, 1.0)

    # 1. Articulated limb control (8 joint torques -> limb angles + locomotion force)
    joint_targets = actions[:, :8].reshape(n, 4, 2) * 1.4
    limb_acc = (joint_targets - state.limb_angles) * 35.0 - state.limb_vels * 4.5
    new_limb_vels = state.limb_vels + limb_acc * dt
    new_limb_angles = jnp.clip(state.limb_angles + new_limb_vels * dt, -1.5, 1.5)

    # Locomotion thrust from coordinated leg swing (L_Leg + R_Leg)
    leg_energy = jnp.mean(jnp.abs(new_limb_vels[:, :2, :]), axis=(1, 2))
    leg_dir_x = jnp.sin(state.yaw) * (new_limb_angles[:, 0, 0] - new_limb_angles[:, 1, 0])
    leg_dir_z = jnp.cos(state.yaw) * (new_limb_angles[:, 0, 1] + new_limb_angles[:, 1, 1])
    move_force = jnp.stack([leg_dir_x * 26.0, jnp.zeros(n), leg_dir_z * 26.0], axis=-1) * (1.0 + 0.15 * leg_energy[:, None])

    # Jump impulse when grounded
    grounded = state.pos[:, 1] <= 1.18
    jump_force = jnp.where((actions[:, 10] > 0.4) & grounded, 13.5, 0.0)

    # Yaw steering from arm/torso twist
    new_yaw = state.yaw + actions[:, 8] * 3.2 * dt

    # 2. Grabbing & Throwing mechanic (action[9] > 0.35 = grab nearest, < -0.35 = throw!)
    ag_diffs = state.pos[None, :, :] - state.pos[:, None, :]
    ag_dists = jnp.linalg.norm(ag_diffs, axis=-1) + jnp.eye(n) * 1e4 + jnp.where(state.alive[None, :], 0.0, 1e4)
    nearest_idx = jnp.argmin(ag_dists, axis=-1)
    nearest_dist = ag_dists[jnp.arange(n), nearest_idx]

    wants_grab = (actions[:, 9] > 0.35) & state.alive
    wants_throw = (actions[:, 9] < -0.35) & (state.grab_target >= 0) & state.alive
    can_new_grab = wants_grab & (state.grab_target < 0) & (nearest_dist < cfg.grab_range)
    new_grab_target = jnp.where(can_new_grab, nearest_idx, state.grab_target)
    new_grab_target = jnp.where(wants_throw | (~state.alive), -1, new_grab_target)

    # Apply throw impulse to thrown targets (vectorized scatter)
    throw_dir = jnp.stack([jnp.sin(new_yaw), jnp.full(n, 0.45), jnp.cos(new_yaw)], axis=-1)
    throw_impulses = jnp.zeros((n, 3)).at[jnp.maximum(state.grab_target, 0)].add(
        jnp.where(wants_throw[:, None], throw_dir * cfg.grab_throw_impulse, 0.0)
    )
    throw_dmg = jnp.zeros(n).at[jnp.maximum(state.grab_target, 0)].add(
        jnp.where(wants_throw, 12.0, 0.0)
    )

    # 3. Disaster forces & damage
    dis_force, dis_dmg = compute_disaster_forces_and_damage(
        state.pos, state.vel, state.alive, state.disaster, state.ring_radius, state.match_time
    )

    # 4. NPC Chaos Cars (3+ cars steering toward agent clusters and crashing through)
    k_car, next_rng = jax.random.split(state.rng)
    c = cfg.max_npc_cars
    # Target center-ish or random alive agent
    target_idx = jax.random.randint(k_car, (c,), 0, n)
    car_targets = state.pos[target_idx]
    to_target = car_targets - state.car_pos
    to_target_xz = to_target.at[:, 1].set(0.0)
    to_target_norm = to_target_xz / (jnp.linalg.norm(to_target_xz, axis=-1, keepdims=True) + 1e-5)
    new_car_vel = state.car_vel * 0.96 + to_target_norm * 2.2
    new_car_pos = state.car_pos + new_car_vel * dt
    # Keep cars patrolling inside/around the ring
    car_r = jnp.sqrt(new_car_pos[:, 0] ** 2 + new_car_pos[:, 2] ** 2 + 1e-5)
    car_out = car_r > (state.ring_radius + 15.0)
    new_car_vel = jnp.where(car_out[:, None], -new_car_vel * 0.9, new_car_vel)

    # Car-Agent collisions -> launch agents + impact damage
    ca_diff = state.pos[:, None, :] - new_car_pos[None, :, :]  # [N, C, 3]
    ca_dist = jnp.linalg.norm(ca_diff, axis=-1)
    hit_car = (ca_dist < 3.4) & state.car_active[None, :] & state.alive[:, None]
    hit_any_car = jnp.any(hit_car, axis=-1)
    car_launch = jnp.sum(
        jnp.where(hit_car[:, :, None], new_car_vel[None, :, :] * 1.45 + jnp.array([[[0.0, 16.0, 0.0]]]), 0.0),
        axis=1,
    )
    car_dmg = jnp.where(hit_any_car, 34.0, 0.0)

    # 5. Integrate agent physics
    grav = jnp.array([0.0, cfg.gravity * state.disaster.gravity_mult, 0.0])
    total_acc = (move_force + dis_force) / 1.0 + grav
    new_vel = state.vel + total_acc * dt + throw_impulses + car_launch
    new_vel = new_vel.at[:, 1].add(jump_force)

    # Ground friction
    fric = jnp.where(grounded, 1.0 - (0.14 * state.disaster.friction_mult), 0.995)
    new_vel = new_vel.at[:, 0].multiply(fric).at[:, 2].multiply(fric)

    new_pos = state.pos + new_vel * dt
    hit_floor = new_pos[:, 1] < 1.1
    impact_speed = jnp.where(hit_floor, jnp.maximum(-new_vel[:, 1] - cfg.impact_damage_threshold, 0.0), 0.0)
    fall_dmg = impact_speed * cfg.impact_damage_scale * 2.5

    new_pos = new_pos.at[:, 1].set(jnp.maximum(new_pos[:, 1], 1.1))
    new_vel = new_vel.at[:, 1].set(jnp.where(hit_floor, jnp.maximum(new_vel[:, 1], 0.0), new_vel[:, 1]))

    # 6. Dual Elimination: HP <= 0 OR Ring-Out (outside red ring)
    total_dmg = (dis_dmg * dt) + throw_dmg + car_dmg + fall_dmg
    new_hp = jnp.maximum(state.hp - total_dmg, 0.0)
    dist_from_center = jnp.sqrt(new_pos[:, 0] ** 2 + new_pos[:, 2] ** 2)
    ring_out = dist_from_center > state.ring_radius

    newly_eliminated = state.alive & ((new_hp <= 0.0) | ring_out)
    new_alive = state.alive & (~newly_eliminated)

    # 7. Dynamic Ring Shrink Schedule:
    #    #1 at 20s (-2m), #2 at +40s (-5m), #3 at +40s (-6m), then reset to 35s (-5m+ escalating)
    new_shrink_timer = state.shrink_timer - dt
    do_shrink = new_shrink_timer <= 0.0
    next_shrink_count = jnp.where(do_shrink, state.shrink_count + 1, state.shrink_count)

    shrink_diam = jnp.where(
        state.shrink_count == 0,
        cfg.shrink_first_diameter,
        jnp.where(
            state.shrink_count == 1,
            cfg.shrink_second_diameter,
            cfg.shrink_reset_base_diameter + cfg.shrink_escalation_step * jnp.maximum(state.shrink_count - 1, 0),
        ),
    )
    new_ring_radius = jnp.where(
        do_shrink,
        jnp.maximum(state.ring_radius - (shrink_diam * 0.5), cfg.ring_min_radius),
        state.ring_radius,
    )
    next_interval = jnp.where(
        next_shrink_count < 3,
        cfg.shrink_second_interval,
        cfg.shrink_reset_interval,
    )
    new_shrink_timer = jnp.where(do_shrink, next_interval, new_shrink_timer)

    # 8. Disaster progression
    alive_count = jnp.sum(new_alive)
    sudden_death = alive_count <= cfg.sudden_death_alive_threshold
    new_dis_timer = jnp.maximum(state.disaster.timer - dt, 0.0)
    new_dis_cd = state.disaster_cooldown - dt
    spawn_new_dis = new_dis_cd <= 0.0
    k_dis, next_rng = jax.random.split(next_rng)
    next_disaster = jax.lax.cond(
        spawn_new_dis,
        lambda _: sample_disaster(k_dis, new_ring_radius, sudden_death),
        lambda _: state.disaster._replace(timer=new_dis_timer),
        operand=None,
    )
    next_dis_cd = jnp.where(
        spawn_new_dis,
        jnp.where(sudden_death, cfg.sudden_death_disaster_interval, cfg.disaster_interval_sec),
        new_dis_cd,
    )

    # Extra NPC cars during Vehicle Chaos category (category == 1)
    new_car_active = jnp.where(next_disaster.category == 1, jnp.ones(c, dtype=jnp.bool_), jnp.arange(c) < 3)

    # 9. Rewards & Match End (Last 1 remaining wins!)
    done_match = alive_count <= 1
    winner_bonus = jnp.where(done_match & new_alive, cfg.reward_win_match, 0.0)
    rewards = (
        jnp.where(new_alive, cfg.reward_alive_per_step, 0.0)
        + jnp.where(newly_eliminated, cfg.reward_death_penalty, 0.0)
        + jnp.where(wants_throw, 2.5, 0.0)
        + winner_bonus
    )

    next_state = state._replace(
        pos=new_pos,
        vel=new_vel,
        yaw=new_yaw,
        limb_angles=new_limb_angles,
        limb_vels=new_limb_vels,
        hp=new_hp,
        alive=new_alive,
        grab_target=new_grab_target,
        damage_dealt=state.damage_dealt + jnp.where(wants_throw, 12.0, 0.0),
        car_pos=new_car_pos,
        car_vel=new_car_vel,
        car_active=new_car_active,
        ring_radius=new_ring_radius,
        shrink_count=next_shrink_count,
        shrink_timer=new_shrink_timer,
        match_time=state.match_time + dt,
        disaster=next_disaster,
        disaster_cooldown=next_dis_cd,
        rng=next_rng,
    )
    return next_state, rewards, done_match
