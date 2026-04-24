"""Example: how to wrap a long-running persistent service (e.g. TTS).

Persistent services announce a `never`-eviction reservation at startup and
hold it for the lifetime of the process. The heartbeat thread keeps the
broker's view of the reservation fresh; on process exit the reservation is
released automatically.
"""
from __future__ import annotations

import logging
import signal
import threading
import time

from gpubroker import Client, EvictionPolicy, Priority

logging.basicConfig(level=logging.INFO)


def main() -> None:
    client = Client()
    stop = threading.Event()

    def _on_signal(signum, _frame):  # noqa: ARG001
        stop.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    with client.reserve(
        task="f5-tts-service",
        client_id="video-repurpose-tts",
        vram_gb=5.0,
        priority=Priority.HIGH,           # user-facing latency matters
        eviction=EvictionPolicy.NEVER,    # service must not be evicted
        estimated_duration_s=24 * 3600,
        wait_timeout_s=30,
    ) as slot:
        print(f"TTS service on GPU {slot.gpu_indices[0]} (reservation {slot.id})")
        # Normally you'd start your HTTP server here.
        while not stop.is_set():
            time.sleep(1.0)
        print("shutting down…")


if __name__ == "__main__":
    main()
