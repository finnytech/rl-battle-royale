"""210 Parametric Disasters & Chaos Events for PyTorch (TPU/XLA, CUDA, CPU)."""

from dataclasses import dataclass
import math
import torch


CATEGORY_NAMES = (
    "NATURAL_DISASTER",   # 0..34
    "NPC_VEHICLE_CHAOS",  # 35..69
    "ARENA_MUTATION",     # 70..104
    "COSMIC_SCIFI",       # 105..139
    "MONSTER_INVASION",   # 140..174
    "RAGDOLL_MAYHEM",     # 175..209
)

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
    if disaster_id in DISASTER_SUBTYPES:
        return f"#{disaster_id + 1:03d} {DISASTER_SUBTYPES[disaster_id]}"
    cat_idx = min(max(disaster_id // 35, 0), 5)
    variant = (disaster_id % 35) + 1
    cat_short = CATEGORY_NAMES[cat_idx].replace("_", " ").title()
    return f"#{disaster_id + 1:03d} {cat_short} Var-{variant}"


@dataclass
class DisasterParams:
    disaster_id: int
    category: int
    intensity: float
    origin: torch.Tensor       # [3]
    direction: torch.Tensor    # [3]
    timer: float
    gravity_mult: float
    friction_mult: float
    knockback_mult: float
    tilt_xz: torch.Tensor      # [2]


def sample_disaster(ring_radius: float, sudden_death: bool, device: torch.device) -> DisasterParams:
    disaster_id = int(torch.randint(0, 210, (1,)).item())
    category = disaster_id // 35
    variant = disaster_id % 35

    base_intensity = 0.9 + 0.035 * variant
    intensity = base_intensity * (1.35 if sudden_death else 1.0)

    angle = float(torch.rand(1).item() * 2.0 * math.pi)
    dist = float(torch.rand(1).item() * max(ring_radius * 0.75, 5.0))
    origin = torch.tensor([dist * math.cos(angle), 0.0, dist * math.sin(angle)], device=device, dtype=torch.float32)

    dir_angle = float(torch.rand(1).item() * 2.0 * math.pi)
    direction = torch.tensor([math.cos(dir_angle), 0.0, math.sin(dir_angle)], device=device, dtype=torch.float32)

    gravity_mult = 1.0
    if category == 3:
        gravity_mult = 0.35 if (variant % 3 == 0) else (2.2 if (variant % 3 == 1) else 1.0)

    friction_mult = 1.0
    if category == 0 and (variant % 5 == 3):
        friction_mult = 0.05  # Ice Age
    elif category == 2 and (variant % 4 == 2):
        friction_mult = 0.2

    knockback_mult = (2.2 + 0.05 * variant) if category == 5 else 1.0
    tilt_mag = 4.5 * intensity if category == 2 else 0.0
    tilt_xz = torch.tensor([tilt_mag * float(direction[0]), tilt_mag * float(direction[2])], device=device, dtype=torch.float32)

    return DisasterParams(
        disaster_id=disaster_id,
        category=category,
        intensity=intensity,
        origin=origin,
        direction=direction,
        timer=12.0,
        gravity_mult=gravity_mult,
        friction_mult=friction_mult,
        knockback_mult=knockback_mult,
        tilt_xz=tilt_xz,
    )


def compute_disaster_forces_and_damage(
    pos: torch.Tensor,
    alive: torch.Tensor,
    disaster: DisasterParams,
    ring_radius: float,
    t: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = pos.shape[0]
    device = pos.device
    cat = disaster.category
    inten = disaster.intensity
    rel = pos - disaster.origin.unsqueeze(0)
    dist_xz = torch.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2 + 1e-5)
    zeros_n = torch.zeros(n, device=device, dtype=torch.float32)
    radial_xz = torch.stack([rel[:, 0] / dist_xz, zeros_n, rel[:, 2] / dist_xz], dim=-1)

    force = torch.zeros((n, 3), device=device, dtype=torch.float32)
    dmg = torch.zeros(n, device=device, dtype=torch.float32)

    if cat == 0:  # Natural Disaster (Tsunami, Tornado, Volcano)
        if disaster.disaster_id % 2 == 0:
            wave_pos = disaster.origin + disaster.direction * ((12.0 - disaster.timer) * 28.0 - ring_radius)
            wave_dist = torch.abs(torch.sum((pos - wave_pos.unsqueeze(0)) * disaster.direction.unsqueeze(0), dim=-1))
            in_wave = wave_dist < 18.0
            push = (disaster.direction.unsqueeze(0) * 38.0 + torch.tensor([[0.0, 14.0, 0.0]], device=device)) * inten
            force = torch.where(in_wave.unsqueeze(-1), push, force)
            dmg = torch.where(in_wave | (dist_xz < 16.0), torch.full_like(dmg, 14.0 * inten), dmg)
        else:
            vortex_tan = torch.stack([-rel[:, 2] / dist_xz, zeros_n, rel[:, 0] / dist_xz], dim=-1)
            in_vortex = dist_xz < 45.0
            pull = (-radial_xz * 22.0 + vortex_tan * 28.0 + torch.tensor([[0.0, 22.0, 0.0]], device=device)) * inten
            force = torch.where(in_vortex.unsqueeze(-1), pull, force)
            dmg = torch.where(dist_xz < 16.0, torch.full_like(dmg, 14.0 * inten), dmg)

    elif cat == 2:  # Arena Mutation (Tilting + Sweep Beam)
        beam_angle = t * (1.8 + 0.03 * inten)
        beam_dir = torch.tensor([math.cos(beam_angle), 0.0, math.sin(beam_angle)], device=device)
        proj = torch.sum(pos * beam_dir.unsqueeze(0), dim=-1)
        perp = torch.linalg.norm(pos - proj.unsqueeze(-1) * beam_dir.unsqueeze(0), dim=-1)
        hit_beam = (perp < 3.5) & (pos[:, 1] < 2.2) & (proj > 0.0)
        sweep_tan = torch.tensor([[-beam_dir[2], 0.5, beam_dir[0]]], device=device)
        tilt_f = torch.tensor([[float(disaster.tilt_xz[0]), 0.0, float(disaster.tilt_xz[1])]], device=device)
        force = tilt_f + torch.where(hit_beam.unsqueeze(-1), sweep_tan * 55.0 * inten, torch.zeros_like(force))
        dmg = torch.where(hit_beam, torch.full_like(dmg, 24.0 * inten), dmg)

    elif cat == 3:  # Cosmic / Sci-Fi (Black Hole + Orbital Laser)
        force = -radial_xz * (650.0 / (dist_xz.unsqueeze(-1) + 8.0)) * inten
        laser_r = (math.sin(t * 2.0) * 0.5 + 0.5) * ring_radius
        laser_hit = torch.abs(dist_xz - laser_r) < 4.0
        dmg = torch.where(laser_hit | (dist_xz < 6.0), torch.full_like(dmg, 32.0 * inten), dmg)

    elif cat == 4:  # Monster Invasion (Kraken / Stampede outer ring)
        near_edge = dist_xz > (ring_radius - 28.0)
        push = (-radial_xz * 18.0 + torch.tensor([[0.0, 18.0, 0.0]], device=device)) * inten
        force = torch.where(near_edge.unsqueeze(-1), push, force)
        dmg = torch.where(near_edge, torch.full_like(dmg, 15.0 * inten), dmg)

    elif cat == 5:  # Ragdoll Mayhem (Pulse)
        if math.sin(t * 4.0) > 0.85:
            force = radial_xz * 26.0 * inten + torch.tensor([[0.0, 12.0, 0.0]], device=device)
            dmg = torch.where(dist_xz < 30.0, torch.full_like(dmg, 12.0 * inten), dmg)

    alive_f = alive.float()
    return force * alive_f.unsqueeze(-1), dmg * alive_f
