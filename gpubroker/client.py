"""Python client for the gpubroker daemon.

Primary usage pattern::

    from gpubroker import Client

    with Client().reserve(
        task="sdxl-ch12",
        client_id="manhua-pipeline",
        vram_gb=6.0,
        priority="low",
    ) as slot:
        # slot.gpu_indices is a list of GPU indices granted to you
        # A background thread keeps the reservation alive with heartbeats.
        torch.cuda.set_device(slot.gpu_indices[0])
        run_inference()
        # Auto-release on context exit (even on exceptions).

Configuration:
    - `GPUBROKER_URL` env var (default: http://127.0.0.1:9901)
    - Optionally pass `base_url` to `Client(base_url=...)`.

Failure modes:
    - If the daemon is unreachable, the client raises `BrokerConnectionError`.
      Callers can choose to `.run_unmanaged()` in that case (no reservation;
      caller accepts OOM risk).
    - If the reservation cannot be granted within `wait_timeout_s`, the
      context manager raises `CapacityUnavailableError`.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator
from uuid import UUID

import httpx

from gpubroker.models import (
    EvictionPolicy,
    Priority,
    Reservation as ReservationModel,
    ReserveRequest,
)

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = os.environ.get("GPUBROKER_URL", "http://127.0.0.1:9901")


class BrokerConnectionError(RuntimeError):
    """The broker daemon is unreachable."""


class CapacityUnavailableError(RuntimeError):
    """Reservation could not be granted within the wait window."""


class Reservation:
    """An active reservation; keeps sending heartbeats until released."""

    def __init__(self, client: "Client", data: dict[str, Any]):
        self.client = client
        self.id = UUID(data["id"])
        self.task_name: str = data["task_name"]
        self.client_id: str = data["client_id"]
        self.gpu_indices: list[int] = list(data["gpu_indices"])
        self.vram_gb: float = data["vram_gb"]
        self.priority: str = data["priority"]
        self.eviction: str = data["eviction"]
        self._stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    def __repr__(self) -> str:
        return (
            f"<Reservation id={self.id} task={self.task_name} "
            f"gpus={self.gpu_indices} vram={self.vram_gb:.1f}GB>"
        )

    def start_heartbeat(self, interval_s: float = 20.0) -> None:
        if self._heartbeat_thread is not None:
            return
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, args=(interval_s,), daemon=True
        )
        self._heartbeat_thread.start()

    def release(self, reason: str = "client-release") -> None:
        self._stop.set()
        try:
            self.client._post("/v1/release", {"reservation_id": str(self.id)})
        except Exception as e:
            log.warning("release call failed for %s: %s", self.id, e)

    # ---- internal
    def _heartbeat_loop(self, interval_s: float) -> None:
        while not self._stop.wait(interval_s):
            try:
                self.client._post("/v1/heartbeat", {"reservation_id": str(self.id)})
            except Exception as e:
                log.warning("heartbeat failed for %s: %s", self.id, e)


class Client:
    """HTTP client talking to the gpubroker daemon.

    Thread-safe for concurrent reservations; each reservation keeps its own
    heartbeat thread.
    """

    def __init__(self, base_url: str | None = None, timeout_s: float = 5.0) -> None:
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout_s = timeout_s
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout_s)

    # ------------------------------------------------------------ reservations
    @contextmanager
    def reserve(
        self,
        task: str,
        client_id: str = "gpubroker-client",
        vram_gb: float = 1.0,
        gpu_count: int = 1,
        priority: Priority | str = Priority.NORMAL,
        eviction: EvictionPolicy | str = EvictionPolicy.GRACEFUL,
        estimated_duration_s: int = 600,
        wait_timeout_s: int = 300,
        heartbeat_interval_s: float = 20.0,
        poll_interval_s: float = 2.0,
    ) -> Iterator[Reservation]:
        """Acquire a reservation, yield it, and release on exit.

        If the daemon cannot grant immediately, the client polls the broker
        until the reservation is granted or `wait_timeout_s` is reached.
        """
        req = ReserveRequest(
            task_name=task,
            client_id=client_id,
            gpu_count=gpu_count,
            vram_gb=vram_gb,
            priority=Priority(priority),
            eviction=EvictionPolicy(eviction),
            estimated_duration_s=estimated_duration_s,
            wait_timeout_s=wait_timeout_s,
        )
        reservation = self._reserve(req, poll_interval_s=poll_interval_s)
        reservation.start_heartbeat(interval_s=heartbeat_interval_s)
        try:
            yield reservation
        finally:
            reservation.release()

    def _reserve(self, req: ReserveRequest, poll_interval_s: float) -> Reservation:
        try:
            resp = self._post("/v1/reserve", req.model_dump(mode="json"))
        except BrokerConnectionError:
            raise
        if resp.get("kind") == "reservation":
            return Reservation(self, resp["reservation"])

        # Queued: poll until granted or timeout.
        queued = resp["queued"]
        queued_id = queued["id"]
        deadline = time.monotonic() + req.wait_timeout_s
        log.info(
            "queued for GPU (task=%s) — will poll for up to %ds",
            req.task_name,
            req.wait_timeout_s,
        )
        while time.monotonic() < deadline:
            time.sleep(poll_interval_s)
            # Re-issue the same reserve request; if the scheduler can grant
            # now, it returns a fresh reservation.
            try:
                resp = self._post("/v1/reserve", req.model_dump(mode="json"))
            except BrokerConnectionError:
                raise
            if resp.get("kind") == "reservation":
                return Reservation(self, resp["reservation"])
        raise CapacityUnavailableError(
            f"could not acquire reservation for task={req.task_name} within {req.wait_timeout_s}s"
        )

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        r = self._http.get("/v1/status")
        r.raise_for_status()
        return r.json()

    def healthz(self) -> bool:
        try:
            r = self._http.get("/v1/healthz", timeout=1.0)
            return r.status_code == 200
        except Exception:
            return False

    # ------------------------------------------------------------ internal
    def _post(self, path: str, body: dict) -> dict:
        try:
            r = self._http.post(path, json=body)
        except httpx.RequestError as e:
            raise BrokerConnectionError(f"{self.base_url}{path} unreachable: {e}") from e
        if r.status_code >= 400:
            raise RuntimeError(f"broker error {r.status_code}: {r.text}")
        return r.json()
