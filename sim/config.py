"""Global configuration for the 250-Agent 410m Ring RL Battle Royale simulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    # Population
    num_agents: int = 250
    custom_agent_id: int = 0  # Agent #000 uses our custom training.py engine; #001..#249 use premade Flax PPO

    # Arena: 410m diameter red ring on green grass baseplate
    ring_start_diameter: float = 410.0
    ring_start_radius: float = 205.0
    ring_min_radius: float = 10.0
    baseplate_half_size: float = 260.0

    # Ring shrink schedule:
    # Shrink 1: at 20s -> -2m diameter (-1.0m radius)
    # Shrink 2: +40s (t=60s) -> -5m diameter (-2.5m radius)
    # Shrink 3: +40s (t=100s) -> -6m diameter (-3.0m radius)
    # After 3 shrinks: timer resets to every 35s, -5m+ escalating diameter each time
    shrink_first_interval: float = 20.0
    shrink_second_interval: float = 40.0
    shrink_reset_interval: float = 35.0
    shrink_first_diameter: float = 2.0
    shrink_second_diameter: float = 5.0
    shrink_reset_base_diameter: float = 5.0
    shrink_escalation_step: float = 1.0

    # Physics & Timing
    dt: float = 0.05  # 20 Hz physics step (fast for TPU v5e + matches 20 Hz telemetry)
    gravity: float = -18.0
    base_friction: float = 0.85

    # Articulated Agent Body (Torso + 4 Limbs: L_Leg, R_Leg, L_Arm, R_Arm)
    # Action space per agent: 8 limb joint torques/targets + 2 grab controls (left/right hand) + 1 jump impulse = 11 floats
    num_limbs: int = 4
    action_dim: int = 11
    obs_dim: int = 64

    # Health & Damage
    max_hp: float = 100.0
    impact_damage_threshold: float = 14.0
    impact_damage_scale: float = 0.45
    grab_range: float = 3.2
    grab_throw_impulse: float = 18.0

    # NPC Chaos Vehicles (3 cars default, more in convoy events)
    max_npc_cars: int = 6
    max_npc_entities: int = 24  # Bulls, zombies, boulders, anchors, etc.

    # Disasters
    num_total_disasters: int = 210
    disaster_interval_sec: float = 14.0
    sudden_death_alive_threshold: int = 10
    sudden_death_disaster_interval: float = 7.0

    # Rewards
    reward_alive_per_step: float = 0.05
    reward_kill_or_ringout: float = 25.0
    reward_win_match: float = 250.0
    reward_death_penalty: float = -50.0
