"""Secure, Colab-ToS-compliant Outbound Telemetry Client.

Pushes lightweight JSON simulation state (positions, HP, ring radius, disaster ID,
leaderboard, custom agent attention) to the Cloudflare Worker `/api/ingest` endpoint.
NO video streaming, NO inbound server/tunnel on Colab.
"""

import json
import os
import queue
import threading
import time
import urllib.request
import urllib.error
from typing import Any


def get_ingest_key() -> str:
    """Read SIM_INGEST_KEY from Colab Secrets first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore
        key = userdata.get("SIM_INGEST_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass
    return os.environ.get("SIM_INGEST_KEY", "").strip()


class TelemetryClient:
    """Non-blocking background HTTP/HTTPS telemetry pusher with API-key auth."""

    def __init__(self, worker_ingest_url: str, api_key: str | None = None, max_queue: int = 4):
        self.url = worker_ingest_url.rstrip("/")
        self.api_key = (api_key if api_key is not None else get_ingest_key()).strip()
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._sent_count = 0
        self._error_count = 0
        self._connected_logged = False
        self._last_err_log = 0.0

        if not self.api_key:
            print("[Telemetry] WARNING: SIM_INGEST_KEY is empty! Telemetry will not be sent.")
        else:
            print(f"[Telemetry] Target: {self.url} (key len={len(self.api_key)})")

        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def push_frame(self, payload: dict[str, Any]) -> None:
        """Queue a telemetry frame; drops oldest frame if network lags so TPU never stalls."""
        if not self.api_key or not self.url:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            pass

    def _log_error(self, msg: str) -> None:
        now = time.time()
        if now - self._last_err_log > 5.0:
            print(f"[Telemetry] ERROR: {msg}")
            self._last_err_log = now

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            req = urllib.request.Request(
                self.url,
                data=body,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "X-Sim-Key": self.api_key,
                    "User-Agent": "RL-BattleRoyale-TPU-Telemetry/1.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    if 200 <= resp.status < 300:
                        self._sent_count += 1
                        if not self._connected_logged:
                            print(f"[Telemetry] LIVE! Connected to {self.url} (HTTP {resp.status})")
                            self._connected_logged = True
                    else:
                        self._error_count += 1
                        self._log_error(f"Unexpected HTTP {resp.status}")
            except urllib.error.HTTPError as e:
                self._error_count += 1
                self._log_error(f"HTTP {e.code} {e.reason} (check SIM_INGEST_KEY)")
                time.sleep(0.5)
            except urllib.error.URLError as e:
                self._error_count += 1
                self._log_error(f"Network error: {e.reason}")
                time.sleep(0.5)
            except Exception as e:
                self._error_count += 1
                self._log_error(str(e))
                time.sleep(0.5)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.5)
