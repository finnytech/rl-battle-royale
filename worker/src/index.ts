/**
 * Cloudflare Worker + Durable Object for RL Battle Royale Telemetry Stream.
 *
 * Security model:
 * - POST /api/ingest requires `X-Sim-Key` matching `env.SIM_INGEST_KEY` (set via `wrangler secret put SIM_INGEST_KEY`)
 * - Public viewers connect via read-only WebSocket (/ws) or GET (/api/status, /api/leaderboard)
 * - No video streaming from Colab: pure lightweight JSON state telemetry.
 */

export interface Env {
  SIM_ROOM: DurableObjectNamespace;
  ASSETS: Fetcher;
  SIM_INGEST_KEY: string;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, X-Sim-Key",
};

function timingSafeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);
    const roomId = env.SIM_ROOM.idFromName("global-arena");
    const room = env.SIM_ROOM.get(roomId);

    if (url.pathname === "/api/ingest" && request.method === "POST") {
      const providedKey = (request.headers.get("X-Sim-Key") ?? "").trim();
      const expectedKey = (env.SIM_INGEST_KEY ?? "").trim();
      if (!expectedKey || !timingSafeEqual(providedKey, expectedKey)) {
        return new Response(JSON.stringify({ error: "Unauthorized" }), {
          status: 401,
          headers: { ...CORS_HEADERS, "Content-Type": "application/json" },
        });
      }

      const contentLength = Number(request.headers.get("Content-Length") ?? "0");
      if (contentLength > 512_000) {
        return new Response(JSON.stringify({ error: "Payload too large" }), {
          status: 413,
          headers: { ...CORS_HEADERS, "Content-Type": "application/json" },
        });
      }

      return room.fetch(request);
    }

    if (url.pathname === "/ws" || url.pathname === "/api/status" || url.pathname === "/api/leaderboard") {
      return room.fetch(request);
    }

    return env.ASSETS.fetch(request);
  },
};

export class SimRoom implements DurableObject {
  private latestFrame: string | null = null;
  private lastIngestMs = 0;

  constructor(private state: DurableObjectState) {}

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);

    // Public read-only WebSocket upgrade
    if (url.pathname === "/ws") {
      if (request.headers.get("Upgrade") !== "websocket") {
        return new Response("Expected WebSocket", { status: 426 });
      }
      const pair = new WebSocketPair();
      const [client, server] = Object.values(pair);
      this.state.acceptWebSocket(server);
      if (this.latestFrame) {
        server.send(this.latestFrame);
      }
      return new Response(null, { status: 101, webSocket: client });
    }

    // Authenticated telemetry ingest from Colab TPU
    if (url.pathname === "/api/ingest" && request.method === "POST") {
      const text = await request.text();
      this.latestFrame = text;
      this.lastIngestMs = Date.now();

      for (const ws of this.state.getWebSockets()) {
        try {
          ws.send(text);
        } catch {
          try {
            ws.close(1011, "Send failed");
          } catch {}
        }
      }
      return new Response(JSON.stringify({ ok: true, viewers: this.state.getWebSockets().length }), {
        headers: { ...CORS_HEADERS, "Content-Type": "application/json" },
      });
    }

    if (url.pathname === "/api/status") {
      const live = Date.now() - this.lastIngestMs < 5000;
      return new Response(
        JSON.stringify({ live, viewers: this.state.getWebSockets().length, lastIngestMs: this.lastIngestMs }),
        { headers: { ...CORS_HEADERS, "Content-Type": "application/json" } }
      );
    }

    if (url.pathname === "/api/leaderboard") {
      const parsed = this.latestFrame ? JSON.parse(this.latestFrame) : null;
      return new Response(
        JSON.stringify({
          round: parsed?.round ?? 0,
          aliveCount: parsed?.aliveCount ?? 0,
          leaderboard: parsed?.leaderboard ?? [],
          customAgent: parsed?.customAgent ?? null,
        }),
        { headers: { ...CORS_HEADERS, "Content-Type": "application/json" } }
      );
    }

    return new Response("Not found", { status: 404, headers: CORS_HEADERS });
  }

  webSocketClose(ws: WebSocket): void {
    try {
      ws.close();
    } catch {}
  }
}
