"""Core scheduler: tracks reservations, matches requests against real free VRAM.

Scheduling model (v0):

- One scheduler instance per host, protected by an internal lock.
- A reservation commits a soft VRAM budget on one or more GPUs. The broker
  does not enforce the budget at the CUDA level (no MIG on consumer cards).
  It trusts clients to stay within their budget; over-committing is detected
  post-hoc through the monitor thread.
- New requests are granted if the best-fit GPU has enough *observed-free
  VRAM minus the sum of active reservations on that GPU*, plus a safety
  margin. This conservative accounting prevents double-booking even if a
  newly-started client hasn't yet loaded its model.
- Requests that can't be granted immediately go to a priority queue; the
  scheduler re-evaluates the head of the queue on each release / heartbeat
  timeout / monitor tick.
- Eviction (v0.2) will allow higher-priority requests to bump lower ones
  whose `eviction` policy allows it. In this initial cut we only queue.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from uuid import UUID

from gpubroker.models import (
    PRIORITY_RANK,
    EvictionPolicy,
    GpuState,
    Priority,
    QueuedRequest,
    Reservation,
    ReserveRequest,
    SystemStatus,
)
from gpubroker.monitor import GpuMonitor

log = logging.getLogger(__name__)


class SchedulerError(Exception):
    pass


class CapacityUnavailable(SchedulerError):
    """Raised when a reservation cannot be granted even after waiting."""


class Scheduler:
    """Core allocation engine.

    Thread-safe: all mutating operations take an internal lock.
    """

    def __init__(
        self,
        monitor: GpuMonitor,
        safety_margin_gb: float = 1.0,
        heartbeat_timeout_s: int = 60,
    ) -> None:
        self.monitor = monitor
        self.safety_margin_gb = safety_margin_gb
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self._lock = threading.Lock()
        self._reservations: dict[UUID, Reservation] = {}
        self._queue: deque[QueuedRequest] = deque()
        self._start_ts = time.monotonic()

    # ---------------------------------------------------------------- public
    def request_reservation(self, req: ReserveRequest) -> Reservation | QueuedRequest:
        """Try to grant immediately, else enqueue and return a QueuedRequest."""
        with self._lock:
            self._prune_expired_locked()
            reservation = self._try_grant_locked(req)
            if reservation is not None:
                return reservation
            queued = QueuedRequest(
                request=req,
                deadline=datetime.now(timezone.utc) + timedelta(seconds=req.wait_timeout_s),
            )
            self._queue.append(queued)
            log.info(
                "queued request task=%s client=%s vram_gb=%.2f (queue depth=%d)",
                req.task_name,
                req.client_id,
                req.vram_gb,
                len(self._queue),
            )
            return queued

    def poll_queued(self, queued_id: UUID) -> Reservation | QueuedRequest | None:
        """Advance the queue; if the caller's request was granted, return the reservation.

        Returns None if the request has expired / been canceled.
        """
        with self._lock:
            self._advance_queue_locked()
            for r in self._reservations.values():
                if r.task_name and r.id == queued_id:
                    # direct reservation id match
                    return r
            # else — still queued?
            for q in self._queue:
                if q.id == queued_id:
                    return q
            return None

    def release(self, reservation_id: UUID, reason: str = "client-release") -> bool:
        with self._lock:
            r = self._reservations.pop(reservation_id, None)
            if r is None:
                return False
            r.status = "released"
            log.info(
                "released reservation %s (task=%s reason=%s)", reservation_id, r.task_name, reason
            )
            self._advance_queue_locked()
            return True

    def heartbeat(self, reservation_id: UUID) -> bool:
        with self._lock:
            r = self._reservations.get(reservation_id)
            if r is None:
                return False
            now = datetime.now(timezone.utc)
            r.heartbeat_at = now
            r.expires_at = now + timedelta(seconds=self.heartbeat_timeout_s)
            return True

    def status(self) -> SystemStatus:
        with self._lock:
            self._prune_expired_locked()
            samples = self.monitor.snapshot()
            gpu_states: list[GpuState] = []
            for s in samples:
                reservations = [
                    r for r in self._reservations.values() if s.index in r.gpu_indices
                ]
                gpu_states.append(
                    GpuState(
                        index=s.index,
                        name=s.name,
                        total_vram_gb=s.total_vram_gb,
                        free_vram_gb=s.free_vram_gb,
                        used_vram_gb=s.used_vram_gb,
                        temperature_c=s.temperature_c,
                        utilization_pct=s.utilization_pct,
                        reservations=reservations,
                    )
                )
            return SystemStatus(
                version="0.1.0",
                uptime_s=time.monotonic() - self._start_ts,
                gpus=gpu_states,
                active_reservations=len(self._reservations),
                queued_requests=len(self._queue),
            )

    # ---------------------------------------------------------------- core
    def _try_grant_locked(self, req: ReserveRequest) -> Reservation | None:
        samples = self.monitor.snapshot()
        if not samples:
            return None

        # Compute effective-free = observed_free − sum(active reservations on this gpu)
        reservations_by_gpu: dict[int, float] = {}
        for r in self._reservations.values():
            for gi in r.gpu_indices:
                reservations_by_gpu[gi] = reservations_by_gpu.get(gi, 0.0) + r.vram_gb

        # Sort candidate GPUs by effective-free descending; pick N GPUs that fit.
        scored = []
        for s in samples:
            committed = reservations_by_gpu.get(s.index, 0.0)
            effective_free = max(0.0, s.free_vram_gb - committed * 0.0 + 0.0)
            # Actually the safest accounting is:
            #   effective_free = total - (used_observed || committed) whichever larger
            effective_free = s.total_vram_gb - max(s.used_vram_gb, committed) - self.safety_margin_gb
            scored.append((effective_free, s))
        scored.sort(key=lambda x: -x[0])

        # Pick gpu_count GPUs that each can hold vram_gb
        needed = req.gpu_count
        picked: list[int] = []
        for eff, s in scored:
            if len(picked) >= needed:
                break
            if eff >= req.vram_gb:
                picked.append(s.index)
        if len(picked) < needed:
            return None

        now = datetime.now(timezone.utc)
        reservation = Reservation(
            task_name=req.task_name,
            client_id=req.client_id,
            gpu_indices=picked,
            vram_gb=req.vram_gb,
            priority=req.priority,
            eviction=req.eviction,
            granted_at=now,
            heartbeat_at=now,
            expires_at=now + timedelta(seconds=self.heartbeat_timeout_s),
        )
        self._reservations[reservation.id] = reservation
        log.info(
            "granted reservation %s task=%s client=%s gpus=%s vram_gb=%.2f priority=%s",
            reservation.id,
            reservation.task_name,
            reservation.client_id,
            picked,
            req.vram_gb,
            req.priority.value,
        )
        return reservation

    def _advance_queue_locked(self) -> None:
        """Try to promote queued requests to reservations, in priority order."""
        if not self._queue:
            return
        # Sort queue: by priority desc, then enqueue time asc (stable)
        pending = sorted(
            self._queue,
            key=lambda q: (-PRIORITY_RANK[q.request.priority], q.enqueued_at),
        )
        now = datetime.now(timezone.utc)
        survivors: deque[QueuedRequest] = deque()
        for q in pending:
            if now >= q.deadline:
                log.info(
                    "queued request %s expired (task=%s)", q.id, q.request.task_name
                )
                continue
            granted = self._try_grant_locked(q.request)
            if granted is None:
                survivors.append(q)
        self._queue = survivors

    def _prune_expired_locked(self) -> None:
        now = datetime.now(timezone.utc)
        expired = [rid for rid, r in self._reservations.items() if r.expires_at < now]
        for rid in expired:
            r = self._reservations.pop(rid)
            log.warning(
                "reservation %s expired (last heartbeat %.1fs ago; task=%s client=%s)",
                rid,
                (now - r.heartbeat_at).total_seconds(),
                r.task_name,
                r.client_id,
            )
