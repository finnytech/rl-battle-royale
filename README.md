# RL Battle Royale — 250 Agents | 410m Red Ring (TPU v5e -> Cloudflare Worker -> Web)

A secure, Colab-ToS-compliant Reinforcement Learning Battle Royale simulation:
- **250 Articulated RL Agents** (`Agent #000` Custom Spatial-Attention Engine in `sim/training.py` vs. `249` Premade JAX/Flax PPO Agents in `sim/premade_agents.py`)
- **410m Red Ring** on a green grass baseplate with escalating shrink schedule (`20s -> -2m`, `40s -> -5m`, `40s -> -6m`, then reset to `35s` interval)
- **210 Parametric Disasters** (`sim/disasters.py`) + **3+ NPC Chaos Cars**
- **Dual Elimination**: `0 HP` (impact/disaster/combat damage) OR `Ring-Out`
- **Safe & Legal Telemetry**: Colab TPU v5e pushes lightweight JSON telemetry frames via `X-Sim-Key` to a Cloudflare Worker + Durable Object (no video streaming from Colab).

## 1. Deploy Cloudflare Worker
```powershell
cd D:\projects\rl-battle-royale\worker
npm install
npx wrangler secret put SIM_INGEST_KEY
npx wrangler deploy
```

## 2. Run on Google Colab (TPU v5e-1)
1. In Colab **Secrets** (key icon on the left), add:
   - `SIM_INGEST_KEY` = same secret you set in `wrangler secret put`
2. Set `WORKER_INGEST_URL`:
   ```python
   import os
   os.environ["WORKER_INGEST_URL"] = "https://rl-battle-royale-stream.fuchsdany1984.workers.dev/api/ingest"
   ```
3. Run:
   ```bash
   python -m sim.run_colab
   ```

## 3. Open the Live Dashboard
Open `https://rl-battle-royale-stream.fuchsdany1984.workers.dev` (auto-connects to `/ws`, or click **Demo Mode** to preview locally).
