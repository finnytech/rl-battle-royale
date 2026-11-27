"""PyTorch (TPU/XLA, CUDA, CPU) Simulation Core for 250-Agent 410m Ring Battle Royale."""

from dataclasses import dataclass
import math
import torch

from sim.config import SimConfig
from sim.disasters import DisasterParams, compute_disaster_forces_and_damage, sample_disaster


@dataclass
class SimState:
    pos: torch.Tensor            # [N, 3]
    vel: torch.Tensor            # [N, 3]
    yaw: torch.Tensor            # [N]
    limb_angles: torch.Tensor    # [N, 4, 2]
    limb_vels: torch.Tensor      # [N, 4, 2]
    hp: torch.Tensor             # [N]
    alive: torch.Tensor          # [N] bool
    grab_target: torch.Tensor    # [N] int64 (-1 = none)
    kills: torch.Tensor          # [N] int64
    damage_dealt: torch.Tensor   # [N] float32

    car_pos: torch.Tensor        # [C, 3]
    car_vel: torch.Tensor        # [C, 3]
    car_active: torch.Tensor     # [C] bool

    ring_radius: float
    shrink_count: int
    shrink_timer: float
    match_time: float
    round_num: int

    disaster: DisasterParams
    disaster_cooldown: float


def reset_sim(cfg: SimConfig, device: torch.device, round_num: int = 1) -> SimState:
    n = cfg.num_agents
    angles = torch.rand(n, device=device) * (2.0 * math.pi)
    radii = torch.sqrt(torch.rand(n, device=device)) * (cfg.ring_start_radius * 0.85)
    pos = torch.stack([radii * torch.cos(angles), torch.full((n,), 1.1, device=device), radii * torch.sin(angles)], dim=-1)

    c = cfg.max_npc_cars
    c_ang = torch.linspace(0.0, 2.0 * math.pi, c + 1, device=device)[:c]
    r = cfg.ring_start_radius * 0.9
    car_pos = torch.stack([r * torch.cos(c_ang), torch.full((c,), 0.8, device=device), r * torch.sin(c_ang)], dim=-1)
    car_vel = torch.stack([-38.0 * torch.cos(c_ang), torch.zeros(c, device=device), -38.0 * torch.sin(c_ang)], dim=-1)
    car_active = torch.arange(c, device=device) < 3

    return SimState(
        pos=pos,
        vel=torch.zeros((n, 3), device=device),
        yaw=angles,
        limb_angles=torch.zeros((n, 4, 2), device=device),
        limb_vels=torch.zeros((n, 4, 2), device=device),
        hp=torch.full((n,), cfg.max_hp, device=device),
        alive=torch.ones(n, device=device, dtype=torch.bool),
        grab_target=torch.full((n,), -1, device=device, dtype=torch.long),
        kills=torch.zeros(n, device=device, dtype=torch.long),
        damage_dealt=torch.zeros(n, device=device),
        car_pos=car_pos,
        car_vel=car_vel,
        car_active=car_active,
        ring_radius=cfg.ring_start_radius,
        shrink_count=0,
        shrink_timer=cfg.shrink_first_interval,
        match_time=0.0,
        round_num=round_num,
        disaster=sample_disaster(cfg.ring_start_radius, False, device),
        disaster_cooldown=cfg.disaster_interval_sec,
    )


@torch.no_grad()
def get_observations(state: SimState, cfg: SimConfig) -> torch.Tensor:
    n = cfg.num_agents
    device = state.pos.device
    dist_center = torch.sqrt(state.pos[:, 0] ** 2 + state.pos[:, 2] ** 2 + 1e-5)
    dist_to_edge = state.ring_radius - dist_center
    dir_to_center = -state.pos[:, [0, 2]] / dist_center.unsqueeze(-1)

    # Nearest NPC car
    car_diffs = state.car_pos[:, [0, 2]].unsqueeze(0) - state.pos[:, [0, 2]].unsqueeze(1)
    car_dists = torch.linalg.norm(car_diffs, dim=-1) + torch.where(state.car_active.unsqueeze(0), 0.0, 1e4)
    nearest_car_idx = torch.argmin(car_dists, dim=-1)
    idx_ar = torch.arange(n, device=device)
    nearest_car_rel = car_diffs[idx_ar, nearest_car_idx] / 100.0
    nearest_car_vel = state.car_vel[nearest_car_idx][:, [0, 2]] / 50.0

    # Nearest alive agent
    ag_diffs = state.pos[:, [0, 2]].unsqueeze(0) - state.pos[:, [0, 2]].unsqueeze(1)
    ag_dists = (
        torch.linalg.norm(ag_diffs, dim=-1)
        + torch.eye(n, device=device) * 1e4
        + torch.where(state.alive.unsqueeze(0), 0.0, 1e4)
    )
    nearest_ag_idx = torch.argmin(ag_dists, dim=-1)
    nearest_ag_rel = ag_diffs[idx_ar, nearest_ag_idx] / 50.0

    obs = torch.cat([
        state.pos / 210.0,                                                      # 3
        state.vel / 40.0,                                                       # 3
        torch.stack([torch.sin(state.yaw), torch.cos(state.yaw)], dim=-1),      # 2
        state.limb_angles.reshape(n, 8) / math.pi,                              # 8
        state.limb_vels.reshape(n, 8) / 10.0,                                   # 8
        (state.hp / cfg.max_hp).unsqueeze(-1),                                  # 1
        (dist_to_edge / 210.0).unsqueeze(-1),                                   # 1
        dir_to_center,                                                          # 2
        torch.full((n, 1), state.ring_radius / 210.0, device=device),           # 1
        torch.full((n, 1), state.shrink_timer / 40.0, device=device),           # 1
        nearest_car_rel,                                                        # 2
        nearest_car_vel,                                                        # 2
        nearest_ag_rel,                                                         # 2
        (state.grab_target >= 0).float().unsqueeze(-1),                         # 1
        (state.disaster.origin / 210.0).unsqueeze(0).expand(n, 3),              # 3
        state.disaster.direction.unsqueeze(0).expand(n, 3),                     # 3
        torch.full((n, 1), state.disaster.category / 5.0, device=device),       # 1
        torch.full((n, 1), state.disaster.intensity / 2.5, device=device),      # 1
        torch.zeros((n, cfg.obs_dim - 45), device=device),                      # 19 -> 64
    ], dim=-1)
    return obs


@torch.no_grad()
def step_sim(state: SimState, actions: torch.Tensor, cfg: SimConfig) -> tuple[SimState, torch.Tensor, bool]:
    dt = cfg.dt
    n = cfg.num_agents
    device = state.pos.device
    actions = torch.clamp(actions, -1.0, 1.0)

    # 1. Articulated limb control
    joint_targets = actions[:, :8].reshape(n, 4, 2) * 1.4
    limb_acc = (joint_targets - state.limb_angles) * 35.0 - state.limb_vels * 4.5
    new_limb_vels = state.limb_vels + limb_acc * dt
    new_limb_angles = torch.clamp(state.limb_angles + new_limb_vels * dt, -1.5, 1.5)

    leg_energy = torch.mean(torch.abs(new_limb_vels[:, :2, :]), dim=(1, 2))
    leg_dir_x = torch.sin(state.yaw) * (new_limb_angles[:, 0, 0] - new_limb_angles[:, 1, 0])
    leg_dir_z = torch.cos(state.yaw) * (new_limb_angles[:, 0, 1] + new_limb_angles[:, 1, 1])
    move_force = torch.stack([leg_dir_x * 26.0, torch.zeros(n, device=device), leg_dir_z * 26.0], dim=-1) * (
        1.0 + 0.15 * leg_energy.unsqueeze(-1)
    )

    grounded = state.pos[:, 1] <= 1.18
    jump_force = torch.where((actions[:, 10] > 0.4) & grounded, 13.5, 0.0)
    new_yaw = state.yaw + actions[:, 8] * 3.2 * dt

    # 2. Grabbing & Throwing
    ag_diffs = state.pos.unsqueeze(0) - state.pos.unsqueeze(1)
    ag_dists = (
        torch.linalg.norm(ag_diffs, dim=-1)
        + torch.eye(n, device=device) * 1e4
        + torch.where(state.alive.unsqueeze(0), 0.0, 1e4)
    )
    nearest_idx = torch.argmin(ag_dists, dim=-1)
    nearest_dist = ag_dists[torch.arange(n, device=device), nearest_idx]

    wants_grab = (actions[:, 9] > 0.35) & state.alive
    wants_throw = (actions[:, 9] < -0.35) & (state.grab_target >= 0) & state.alive
    can_new_grab = wants_grab & (state.grab_target < 0) & (nearest_dist < cfg.grab_range)
    new_grab_target = torch.where(can_new_grab, nearest_idx, state.grab_target)
    new_grab_target = torch.where(wants_throw | (~state.alive), torch.tensor(-1, device=device), new_grab_target)

    throw_dir = torch.stack([torch.sin(new_yaw), torch.full((n,), 0.45, device=device), torch.cos(new_yaw)], dim=-1)
    throw_impulses = torch.zeros((n, 3), device=device)
    throw_dmg = torch.zeros(n, device=device)
    safe_targets = torch.clamp(state.grab_target, min=0)
    throw_impulses.index_add_(0, safe_targets, torch.where(wants_throw.unsqueeze(-1), throw_dir * cfg.grab_throw_impulse, 0.0))
    throw_dmg.index_add_(0, safe_targets, torch.where(wants_throw, 12.0, 0.0))

    # 3. Disaster forces & damage
    dis_force, dis_dmg = compute_disaster_forces_and_damage(
        state.pos, state.alive, state.disaster, state.ring_radius, state.match_time
    )

    # 4. NPC Chaos Cars
    c = cfg.max_npc_cars
    target_idx = torch.randint(0, n, (c,), device=device)
    to_target = state.pos[target_idx] - state.car_pos
    to_target[:, 1] = 0.0
    to_target_norm = to_target / (torch.linalg.norm(to_target, dim=-1, keepdim=True) + 1e-5)
    new_car_vel = state.car_vel * 0.96 + to_target_norm * 2.2
    new_car_pos = state.car_pos + new_car_vel * dt
    car_r = torch.sqrt(new_car_pos[:, 0] ** 2 + new_car_pos[:, 2] ** 2 + 1e-5)
    car_out = car_r > (state.ring_radius + 15.0)
    new_car_vel = torch.where(car_out.unsqueeze(-1), -new_car_vel * 0.9, new_car_vel)

    ca_diff = state.pos.unsqueeze(1) - new_car_pos.unsqueeze(0)
    ca_dist = torch.linalg.norm(ca_diff, dim=-1)
    hit_car = (ca_dist < 3.4) & state.car_active.unsqueeze(0) & state.alive.unsqueeze(-1)
    hit_any_car = torch.any(hit_car, dim=-1)
    car_launch_vec = new_car_vel.unsqueeze(0) * 1.45 + torch.tensor([[[0.0, 16.0, 0.0]]], device=device)
    car_launch = torch.sum(torch.where(hit_car.unsqueeze(-1), car_launch_vec, 0.0), dim=1)
    car_dmg = torch.where(hit_any_car, 34.0, 0.0)

    # 5. Physics integration
    grav = torch.tensor([0.0, cfg.gravity * state.disaster.gravity_mult, 0.0], device=device)
    new_vel = state.vel + (move_force + dis_force + grav) * dt + throw_impulses + car_launch
    new_vel[:, 1] += jump_force

    fric = torch.where(grounded, 1.0 - (0.14 * state.disaster.friction_mult), 0.995)
    new_vel[:, 0] *= fric
    new_vel[:, 2] *= fric

    new_pos = state.pos + new_vel * dt
    hit_floor = new_pos[:, 1] < 1.1
    impact_speed = torch.where(hit_floor, torch.clamp(-new_vel[:, 1] - cfg.impact_damage_threshold, min=0.0), 0.0)
    fall_dmg = impact_speed * cfg.impact_damage_scale * 2.5

    new_pos[:, 1] = torch.clamp(new_pos[:, 1], min=1.1)
    new_vel[:, 1] = torch.where(hit_floor, torch.clamp(new_vel[:, 1], min=0.0), new_vel[:, 1])

    # 6. Dual Elimination: 0 HP OR Ring-Out
    total_dmg = (dis_dmg * dt) + throw_dmg + car_dmg + fall_dmg
    new_hp = torch.clamp(state.hp - total_dmg, min=0.0)
    dist_from_center = torch.sqrt(new_pos[:, 0] ** 2 + new_pos[:, 2] ** 2)
    ring_out = dist_from_center > state.ring_radius

    newly_eliminated = state.alive & ((new_hp <= 0.0) | ring_out)
    new_alive = state.alive & (~newly_eliminated)

    # 7. Dynamic Ring Shrink Schedule (20s -> 40s -> 40s -> 35s reset)
    new_shrink_timer = state.shrink_timer - dt
    new_shrink_count = state.shrink_count
    new_ring_radius = state.ring_radius
    if new_shrink_timer <= 0.0:
        if state.shrink_count == 0:
            shrink_diam = cfg.shrink_first_diameter
        elif state.shrink_count == 1:
            shrink_diam = cfg.shrink_second_diameter
        else:
            shrink_diam = cfg.shrink_reset_base_diameter + cfg.shrink_escalation_step * max(state.shrink_count - 1, 0)
        new_ring_radius = max(state.ring_radius - (shrink_diam * 0.5), cfg.ring_min_radius)
        new_shrink_count += 1
        new_shrink_timer = cfg.shrink_second_interval if new_shrink_count < 3 else cfg.shrink_reset_interval

    # 8. Disaster progression
    alive_count = int(torch.sum(new_alive).item())
    sudden_death = alive_count <= cfg.sudden_death_alive_threshold
    new_dis_cd = state.disaster_cooldown - dt
    if new_dis_cd <= 0.0:
        next_disaster = sample_disaster(new_ring_radius, sudden_death, device)
        new_dis_cd = cfg.sudden_death_disaster_interval if sudden_death else cfg.disaster_interval_sec
    else:
        state.disaster.timer = max(state.disaster.timer - dt, 0.0)
        next_disaster = state.disaster

    new_car_active = torch.ones(c, device=device, dtype=torch.bool) if next_disaster.category == 1 else (torch.arange(c, device=device) < 3)

    # 9. Rewards & Match End
    done_match = alive_count <= 1
    rewards = (
        torch.where(new_alive, cfg.reward_alive_per_step, 0.0)
        + torch.where(newly_eliminated, cfg.reward_death_penalty, 0.0)
        + torch.where(wants_throw, 2.5, 0.0)
    )
    if done_match:
        rewards = rewards + torch.where(new_alive, cfg.reward_win_match, 0.0)

    next_state = SimState(
        pos=new_pos,
        vel=new_vel,
        yaw=new_yaw,
        limb_angles=new_limb_angles,
        limb_vels=new_limb_vels,
        hp=new_hp,
        alive=new_alive,
        grab_target=new_grab_target,
        kills=state.kills,
        damage_dealt=state.damage_dealt + torch.where(wants_throw, 12.0, 0.0),
        car_pos=new_car_pos,
        car_vel=new_car_vel,
        car_active=new_car_active,
        ring_radius=new_ring_radius,
        shrink_count=new_shrink_count,
        shrink_timer=new_shrink_timer,
        match_time=state.match_time + dt,
        round_num=state.round_num,
        disaster=next_disaster,
        disaster_cooldown=new_dis_cd,
    )
    return next_state, rewards, done_match
