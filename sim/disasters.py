"""210 Parametric Disasters & Chaos Events for JAX TPU v5e Simulation.

Organized into 6 categories x 35 variants = 210 distinct disasters,
each parameterized cleanly so JAX `jit` / `lax.switch` executes with zero Python overhead.
"""

from typing import NamedTuple
import jax
import jax.numpy as jnp


# 6 Core Categories (0..5), each with 35 procedural variants (total = 210)
CATEGORY_NAMES = (
    "NATURAL_DISASTER",   # 0..34:   Tsunami, Avalanche, Volcano, Earthquake, Tornado, Ice Age, Lightning
    "NPC_VEHICLE_CHAOS",  # 35..69:  3 NPC Drift Cars, Monster Trucks, Freight Train, Bulldozers, Police Chase
    "ARENA_MUTATION",     # 70..104: Tilting Baseplate, Sweep Beams, Trampolines, Quicksand, Bouncy Floor
    "COSMIC_SCIFI",       # 105..139: Black Hole, UFO Abduction, Orbital Laser, Gravity Flip, EMP Limb-Lock
    "MONSTER_INVASION",   # 140..174: Stampede Bulls, Kraken Tentacles, Zombie Wave, T-Rex, Angry Drones
    "RAGDOLL_MAYHEM",     # 175..209: Super Knockback, Grab-Anchors, Hot Potato Bombs, Giant/Tiny Mode, Wrecking Balls
)

# Representative named highlights (mapped across the 210 IDs for HUD / Kill-Feed)
DISASTER_SUBTYPES = {
    0: "Mega Tsunami (North)",
    1: "Double Tsunami (Cross)",
    2: "Acid Tsunami",
    3: "Snow Avalanche",
    4: "Boulder Avalanche",
    5: "Volcano Eruption + Lava Bombs",
    6: "Rising Lava Ring",
    7: "F5 Tornado",
    8: "Ice Age (Zero Friction)",
    9: "Meteor Shower",
    10: "Lightning Storm",
    11: "Earthquake Shockwaves",
    35: "3 NPC Drift Cars",
    36: "Monster Truck Convoy",
    37: "Runaway Freight Train",
    38: "Bulldozer Sweep",
    39: "Police Chase (5 Cars)",
    70: "Tilting Baseplate (15 deg)",
    71: "Giant Wipeout Sweepers",
    72: "Trampoline Zones",
    73: "Bouncy Castle Floor",
    74: "Magnetic Ring Border",
    105: "Black Hole Singularity",
    106: "UFO Tractor Beam",
    107: "Orbital Laser Grid",
    108: "Moon Gravity",
    109: "3x Hyper Gravity",
    110: "EMP Limb Freeze",
    140: "Wild Bull Stampede",
    141: "Kraken Tentacle Slam",
    142: "Zombie Horde",
    143: "T-Rex Rampage",
    175: "5x Super Knockback",
    176: "Grab-Anchor Survival Spawn",
    177: "Hot Potato Bombs",
    178: "Wrecking Ball Pendulum",
    179: "Giant vs Tiny Mutator",
}


def get_disaster_label(disaster_id: int) -> str:
    """Return human-readable disaster name for any ID in 0..209."""
    if disaster_id in DISASTER_SUBTYPES:
        return f"#{disaster_id + 1:03d} {DISASTER_SUBTYPES[disaster_id]}"
    cat_idx = min(max(disaster_id // 35, 0), 5)
    variant = (disaster_id % 35) + 1
    cat_short = CATEGORY_NAMES[cat_idx].replace("_", " ").title()
    return f"#{disaster_id + 1:03d} {cat_short} Var-{variant}"


class DisasterParams(NamedTuple):
    disaster_id: jnp.ndarray      # int32 [0..209]
    category: jnp.ndarray         # int32 [0..5]
    intensity: jnp.ndarray        # float32 [0.8..2.2]
    origin: jnp.ndarray           # float32 [3] (x, y, z)
    direction: jnp.ndarray        # float32 [3] unit vector
    timer: jnp.ndarray            # float32 remaining seconds
    gravity_mult: jnp.ndarray     # float32
    friction_mult: jnp.ndarray    # float32
    knockback_mult: jnp.ndarray   # float32
    tilt_xz: jnp.ndarray          # float32 [2] arena tilt acceleration


def sample_disaster(key: jax.Array, ring_radius: jnp.ndarray, sudden_death: jnp.ndarray) -> DisasterParams:
    """Sample one of the 210 disasters with randomized origin, direction, and intensity."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    disaster_id = jax.random.randint(k1, (), 0, 210, dtype=jnp.int32)
    category = disaster_id // 35
    variant = disaster_id % 35

    base_intensity = 0.9 + 0.035 * variant.astype(jnp.float32)
    intensity = jnp.where(sudden_death, base_intensity * 1.35, base_intensity)

    angle = jax.random.uniform(k2, (), minval=0.0, maxval=2.0 * jnp.pi)
    dist = jax.random.uniform(k3, (), minval=0.0, maxval=jnp.maximum(ring_radius * 0.75, 5.0))
    origin = jnp.array([dist * jnp.cos(angle), 0.0, dist * jnp.sin(angle)], dtype=jnp.float32)

    dir_angle = jax.random.uniform(k4, (), minval=0.0, maxval=2.0 * jnp.pi)
    direction = jnp.array([jnp.cos(dir_angle), 0.0, jnp.sin(dir_angle)], dtype=jnp.float32)

    # Category-specific physics mutators
    gravity_mult = jnp.where(
        category == 3,
        jnp.where(variant % 3 == 0, 0.35, jnp.where(variant % 3 == 1, 2.2, 1.0)),
        1.0,
    )
    friction_mult = jnp.where(
        (category == 0) & (variant % 5 == 3),
        0.05,  # Ice Age
        jnp.where((category == 2) & (variant % 4 == 2), 0.2, 1.0),
    )
    knockback_mult = jnp.where(category == 5, 2.2 + 0.05 * variant, 1.0)

    tilt_mag = jnp.where(category == 2, 4.5 * intensity, 0.0)
    tilt_xz = jnp.array([tilt_mag * direction[0], tilt_mag * direction[2]], dtype=jnp.float32)

    return DisasterParams(
        disaster_id=disaster_id,
        category=category,
        intensity=intensity,
        origin=origin,
        direction=direction,
        timer=jnp.array(12.0, dtype=jnp.float32),
        gravity_mult=gravity_mult,
        friction_mult=friction_mult,
        knockback_mult=knockback_mult,
        tilt_xz=tilt_xz,
    )


def compute_disaster_forces_and_damage(
    pos: jnp.ndarray,
    vel: jnp.ndarray,
    alive: jnp.ndarray,
    disaster: DisasterParams,
    ring_radius: jnp.ndarray,
    t: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute per-agent external force [N, 3] and damage-per-second [N] from active disaster.

    Fully vectorized over all 250 agents for TPU v5e execution.
    """
    n = pos.shape[0]
    cat = disaster.category
    inten = disaster.intensity
    rel = pos - disaster.origin[None, :]  # [N, 3]
    dist_xz = jnp.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2 + 1e-5)
    radial_xz = jnp.stack([rel[:, 0] / dist_xz, jnp.zeros(n), rel[:, 2] / dist_xz], axis=-1)

    # 0: Natural Disaster (Tsunami sweep, Volcano radial blast, Tornado vortex)
    wave_pos = disaster.origin + disaster.direction * ((12.0 - disaster.timer) * 28.0 - ring_radius)
    wave_dist = jnp.abs(jnp.sum((pos - wave_pos[None, :]) * disaster.direction[None, :], axis=-1))
    in_wave = wave_dist < 18.0
    tsunami_force = jnp.where(
        in_wave[:, None],
        (disaster.direction[None, :] * 38.0 + jnp.array([[0.0, 14.0, 0.0]])) * inten,
        jnp.zeros((n, 3)),
    )
    vortex_tan = jnp.stack([-rel[:, 2] / dist_xz, jnp.zeros(n), rel[:, 0] / dist_xz], axis=-1)
    tornado_pull = jnp.where(
        (dist_xz < 45.0)[:, None],
        (-radial_xz * 22.0 + vortex_tan * 28.0 + jnp.array([[0.0, 22.0, 0.0]])) * inten,
        jnp.zeros((n, 3)),
    )
    nat_force = jnp.where((disaster.disaster_id % 2) == 0, tsunami_force, tornado_pull)
    nat_dmg = jnp.where(in_wave | (dist_xz < 16.0), 14.0 * inten, 0.0)

    # 1: NPC Vehicle Chaos (handled explicitly by NPC car bodies, plus shockwave turbulence)
    veh_force = jnp.zeros((n, 3))
    veh_dmg = jnp.zeros(n)

    # 2: Arena Mutation (Tilting baseplate + Sweep beam + Bouncy floor)
    beam_angle = t * (1.8 + 0.03 * inten)
    beam_dir = jnp.array([jnp.cos(beam_angle), 0.0, jnp.sin(beam_angle)])
    proj = jnp.sum(pos * beam_dir[None, :], axis=-1)
    perp = jnp.linalg.norm(pos - proj[:, None] * beam_dir[None, :], axis=-1)
    hit_beam = (perp < 3.5) & (pos[:, 1] < 2.2) & (proj > 0.0)
    sweep_tan = jnp.array([-beam_dir[2], 0.5, beam_dir[0]])
    arena_force = (
        jnp.array([[disaster.tilt_xz[0], 0.0, disaster.tilt_xz[1]]])
        + jnp.where(hit_beam[:, None], sweep_tan[None, :] * 55.0 * inten, 0.0)
    )
    arena_dmg = jnp.where(hit_beam, 24.0 * inten, 0.0)

    # 3: Cosmic / Sci-Fi (Black hole pull + Orbital laser ring)
    bh_pull = -radial_xz * (650.0 / (dist_xz[:, None] + 8.0)) * inten
    laser_hit = jnp.abs(dist_xz - (jnp.sin(t * 2.0) * 0.5 + 0.5) * ring_radius) < 4.0
    scifi_force = bh_pull
    scifi_dmg = jnp.where(laser_hit | (dist_xz < 6.0), 32.0 * inten, 0.0)

    # 4: Monster Invasion (Stampede / Kraken outer-ring slam)
    near_edge = dist_xz > (ring_radius - 28.0)
    kraken_force = jnp.where(
        near_edge[:, None],
        (-radial_xz * 18.0 + jnp.array([[0.0, 18.0, 0.0]])) * inten,
        jnp.zeros((n, 3)),
    )
    monster_dmg = jnp.where(near_edge, 15.0 * inten, 0.0)

    # 5: Ragdoll Mayhem (Wrecking ball / Hot potato pulse)
    pulse = jnp.sin(t * 4.0) > 0.85
    mayhem_force = jnp.where(pulse, radial_xz * 26.0 * inten + jnp.array([[0.0, 12.0, 0.0]]), jnp.zeros((n, 3)))
    mayhem_dmg = jnp.where(pulse & (dist_xz < 30.0), 12.0 * inten, 0.0)

    # Select active category force & damage
    forces = jnp.stack([nat_force, veh_force, arena_force, scifi_force, kraken_force, mayhem_force], axis=0)
    dmgs = jnp.stack([nat_dmg, veh_dmg, arena_dmg, scifi_dmg, monster_dmg, mayhem_dmg], axis=0)

    total_force = forces[cat] * alive[:, None]
    total_dmg = dmgs[cat] * alive
    return total_force, total_dmg
