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
        self.api_key = api_key if api_key is not None else get_ingest_key()
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._sent_count = 0
        self._error_count = 0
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
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    if 200 <= resp.status < 300:
                        self._sent_count += 1
                    else:
                        self._error_count += 1
            except urllib.error.URLError:
                self._error_count += 1
                time.sleep(0.2)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.5)
