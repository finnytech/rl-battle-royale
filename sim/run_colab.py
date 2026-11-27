"""Main PyTorch Runner (TPU v5e via native torch.tpu / torch_xla, CUDA GPU, or CPU) with Google Drive Checkpointing.

Saves & auto-resumes RL training state (`CustomApexEngine`, `BatchedPremadePopulation`,
optimizers, `round_num`, and `round_wins`) to Google Drive when mounted at `/content/drive/MyDrive`.
"""

import os
import time
import numpy as np
import torch

from sim.config import SimConfig
from sim.disasters import get_disaster_label
from sim.sim_core import get_observations, reset_sim, step_sim
from sim.premade_agents import BatchedPremadePopulation, update_premade_population
from sim.training import CustomApexEngine, compute_custom_intrinsic_reward, update_custom_engine
from sim.telemetry_client import TelemetryClient, get_ingest_key


def _get_device_and_mark_step():
    # 1. Native PyTorch TPU backend (PrivateUse1 'tpu' on modern Colab TPU v5e)
    try:
        if hasattr(torch, "tpu") and torch.tpu.is_available():
            dev = torch.device("tpu")
            print(f"[TPU-Sim] Using native PyTorch TPU device: {dev}")
            return dev, None
    except Exception:
        pass

    # 2. Legacy torch_xla TPU backend
    try:
        import torch_xla.core.xla_model as xm  # type: ignore
        dev = xm.xla_device()
        print(f"[TPU-Sim] Using PyTorch/XLA TPU device: {dev}")
        return dev, xm.mark_step
    except Exception:
        pass

    # 3. CUDA GPU or CPU fallback
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"[GPU-Sim] Using CUDA device: {torch.cuda.get_device_name(0)}")
        return dev, None
    print("[CPU-Sim] Using CPU device")
    return torch.device("cpu"), None


def _get_checkpoint_path() -> str:
    drive_root = "/content/drive/MyDrive"
    if os.path.isdir(drive_root):
        ckpt_dir = os.path.join(drive_root, "rl_battle_royale_checkpoints")
    else:
        ckpt_dir = os.path.join(os.getcwd(), "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    return os.path.join(ckpt_dir, "checkpoint_latest.pt")


def _save_checkpoint(path: str, cust_model, cust_opt, prem_pop, prem_opt, round_num: int, round_wins: list[int]) -> None:
    tmp_path = path + ".tmp"
    torch.save(
        {
            "round_num": round_num,
            "round_wins": round_wins,
            "custom_model": cust_model.state_dict(),
            "custom_opt": cust_opt.state_dict(),
            "premade_pop": prem_pop.state_dict(),
            "premade_opt": prem_opt.state_dict(),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)
    print(f"[Checkpoint] Saved RL training state (Round #{round_num}) -> {path}")


def _load_checkpoint(path: str, cust_model, cust_opt, prem_pop, prem_opt, device: torch.device) -> tuple[int, list[int]]:
    if not os.path.isfile(path):
        return 1, [0] * 250
    try:
        data = torch.load(path, map_location=device)
        cust_model.load_state_dict(data["custom_model"])
        cust_opt.load_state_dict(data["custom_opt"])
        prem_pop.load_state_dict(data["premade_pop"])
        prem_opt.load_state_dict(data["premade_opt"])
        r_num = int(data.get("round_num", 1))
        r_wins = list(data.get("round_wins", [0] * 250))
        print(f"[Checkpoint] Resumed RL training from Round #{r_num} ({path})")
        return r_num, r_wins
    except Exception as exc:
        print(f"[Checkpoint] Could not load {path}: {exc}")
        return 1, [0] * 250


def _pack_frame(state, attn_weights: torch.Tensor, round_wins: list[int], cfg: SimConfig, events: list[str]) -> dict:
    pos_np = state.pos.detach().cpu().numpy()
    hp_np = state.hp.detach().cpu().numpy()
    alive_np = state.alive.detach().cpu().numpy()
    yaw_np = state.yaw.detach().cpu().numpy()
    limb_np = state.limb_angles.detach().cpu().numpy()
    grab_np = state.grab_target.detach().cpu().numpy()
    car_pos_np = state.car_pos.detach().cpu().numpy()
    car_active_np = state.car_active.detach().cpu().numpy()
    attn_np = attn_weights.detach().cpu().numpy()

    agents_compact = [
        [
            round(float(pos_np[i, 0]), 2),
            round(float(pos_np[i, 1]), 2),
            round(float(pos_np[i, 2]), 2),
            round(float(yaw_np[i]), 2),
            round(float(hp_np[i]), 1),
            1 if alive_np[i] else 0,
            int(grab_np[i]),
            round(float(limb_np[i, 0, 0]), 2),
            round(float(limb_np[i, 1, 0]), 2),
        ]
        for i in range(cfg.num_agents)
    ]

    cars_compact = [
        [round(float(car_pos_np[c, 0]), 2), round(float(car_pos_np[c, 2]), 2)]
        for c in range(cfg.max_npc_cars)
        if car_active_np[c]
    ]

    dis_id = int(state.disaster.disaster_id)
    alive_count = int(np.sum(alive_np))
    top_indices = np.argsort(-(alive_np * 1000.0 + hp_np + np.array(round_wins) * 200.0))[:10]
    leaderboard = [
        {
            "id": int(idx),
            "isCustom": int(idx) == cfg.custom_agent_id,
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
            "origin": [round(float(x), 1) for x in state.disaster.origin.detach().cpu().numpy()],
            "intensity": round(float(state.disaster.intensity), 2),
            "timer": round(float(state.disaster.timer), 1),
        },
        "customAgent": {
            "id": cfg.custom_agent_id,
            "alive": bool(alive_np[cfg.custom_agent_id]),
            "hp": round(float(hp_np[cfg.custom_agent_id]), 1),
            "wins": int(round_wins[cfg.custom_agent_id]),
            "attn": [round(float(x), 3) for x in attn_np],
        },
        "cars": cars_compact,
        "agents": agents_compact,
        "leaderboard": leaderboard,
        "events": events[-5:],
    }


def main() -> None:
    cfg = SimConfig()
    device, mark_step = _get_device_and_mark_step()

    worker_url = os.environ.get("WORKER_INGEST_URL", "http://127.0.0.1:8787/api/ingest")
    telemetry = TelemetryClient(worker_url, get_ingest_key())

    cust_model = CustomApexEngine(cfg.obs_dim, cfg.action_dim).to(device)
    cust_opt = torch.optim.Adam(cust_model.parameters(), lr=4e-4)
    prem_pop = BatchedPremadePopulation(cfg.num_agents - 1, cfg.obs_dim, cfg.action_dim).to(device)
    prem_opt = torch.optim.Adam(prem_pop.parameters(), lr=3e-4)

    ckpt_path = _get_checkpoint_path()
    round_num, round_wins = _load_checkpoint(ckpt_path, cust_model, cust_opt, prem_pop, prem_opt, device)

    state = reset_sim(cfg, device, round_num=round_num)
    events: list[str] = [f"Simulation live on {device}! 410m Red Ring active."]
    prev_alive = np.ones(cfg.num_agents, dtype=bool)
    prev_dis_id = int(state.disaster.disaster_id)
    rollout_len = 64
    last_status_log = time.time()

    try:
        while True:
            obs_buf, act_buf, rew_buf = [], [], []
            clp_buf, cval_buf, plp_buf, pval_buf = [], [], [], []
            last_attn = torch.full((4,), 0.25, device=device)

            for _ in range(rollout_len):
                obs = get_observations(state, cfg)
                c_act, c_lp, c_val, last_attn = cust_model.step_policy(obs[0])
                p_act, p_lp, p_val = prem_pop.sample_actions(obs[1:])
                actions = torch.cat([c_act.unsqueeze(0), p_act], dim=0)

                state, rewards, done = step_sim(state, actions, cfg)
                rewards[0] = compute_custom_intrinsic_reward(obs[0], c_act, rewards[0])
                if mark_step is not None:
                    mark_step()

                obs_buf.append(obs)
                act_buf.append(actions)
                rew_buf.append(rewards)
                clp_buf.append(c_lp)
                cval_buf.append(c_val)
                plp_buf.append(p_lp)
                pval_buf.append(p_val)

                cur_alive = state.alive.detach().cpu().numpy()
                eliminated = np.where(prev_alive & (~cur_alive))[0]
                for eid in eliminated[:3]:
                    tag = "CUSTOM #000" if eid == 0 else f"Agent #{eid:03d}"
                    reason = "0 HP" if float(state.hp[eid].item()) <= 0.0 else "RING OUT"
                    events.append(f"{tag} eliminated ({reason})")
                prev_alive = cur_alive

                cur_dis_id = int(state.disaster.disaster_id)
                if cur_dis_id != prev_dis_id:
                    events.append(f"DISASTER: {get_disaster_label(cur_dis_id)}")
                    prev_dis_id = cur_dis_id

                telemetry.push_frame(_pack_frame(state, last_attn, round_wins, cfg, events))

                now = time.time()
                if now - last_status_log >= 5.0:
                    print(
                        f"[Sim] Round #{state.round_num} | Alive: {int(np.sum(cur_alive))}/250 | "
                        f"Ring: {state.ring_radius * 2:.1f}m | Frames sent: {telemetry._sent_count} | Err: {telemetry._error_count}",
                        flush=True,
                    )
                    last_status_log = now

                if done:
                    winners = np.where(cur_alive)[0]
                    if len(winners) > 0:
                        w = int(winners[0])
                        round_wins[w] += 1
                        w_name = "CUSTOM #000" if w == 0 else f"Agent #{w:03d}"
                        events.append(f"WINNER Round #{state.round_num}: {w_name}!")
                    round_num = state.round_num + 1
                    _save_checkpoint(ckpt_path, cust_model, cust_opt, prem_pop, prem_opt, round_num, round_wins)
                    state = reset_sim(cfg, device, round_num=round_num)
                    prev_alive = np.ones(cfg.num_agents, dtype=bool)
                    break

                time.sleep(0.015)

            if len(obs_buf) >= 16:
                obs_t = torch.stack(obs_buf)
                act_t = torch.stack(act_buf)
                rew_t = torch.stack(rew_buf)
                clp_t = torch.stack(clp_buf)
                cval_t = torch.stack(cval_buf)
                plp_t = torch.stack(plp_buf)
                pval_t = torch.stack(pval_buf)

                rets = torch.zeros_like(rew_t)
                running = torch.zeros(cfg.num_agents, device=device)
                for t_idx in reversed(range(len(obs_buf))):
                    running = rew_t[t_idx] + 0.99 * running
                    rets[t_idx] = running

                update_custom_engine(cust_model, cust_opt, obs_t[:, 0], act_t[:, 0], clp_t, rets[:, 0] - cval_t, rets[:, 0], mark_step)
                update_premade_population(prem_pop, prem_opt, obs_t[:, 1:], act_t[:, 1:], plp_t, rets[:, 1:] - pval_t, rets[:, 1:], mark_step)
    except KeyboardInterrupt:
        _save_checkpoint(ckpt_path, cust_model, cust_opt, prem_pop, prem_opt, state.round_num, round_wins)
        telemetry.close()


if __name__ == "__main__":
    main()
