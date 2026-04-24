"""Shared data models (request / response schemas and internal state types).

All Pydantic models here are public API contracts: clients and the daemon
must agree on these shapes.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class Priority(str, Enum):
    """Reservation priority.

    Higher priority requests can evict lower priority ones (when the requesting
    task's `eviction` policy allows). The ordering is:

        critical > high > normal > low > background

    Use `critical` only for user-facing latency-sensitive workloads (e.g. live
    inference behind a UI). Use `background` for experimental jobs that must
    never disrupt production.
    """

    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"
    BACKGROUND = "background"


PRIORITY_RANK: dict[Priority, int] = {
    Priority.CRITICAL: 100,
    Priority.HIGH: 80,
    Priority.NORMAL: 50,
    Priority.LOW: 20,
    Priority.BACKGROUND: 5,
}


class EvictionPolicy(str, Enum):
    """How the broker may reclaim this reservation when capacity is tight.

    - `never`: reservation is sticky; broker will never ask it to release. Use
      for long-lived services you want always resident (e.g. UI-facing TTS).
    - `graceful`: broker may call the client's eviction hook; the client
      promises to release within a timeout.
    - `force`: the broker may forcibly revoke the reservation without a hook.
      The client is responsible for tolerating sudden CUDA failures.
    """

    NEVER = "never"
    GRACEFUL = "graceful"
    FORCE = "force"


class ReserveRequest(BaseModel):
    """Input payload for `POST /v1/reserve`.

    `vram_gb` is the commit the client makes. The broker uses it for
    scheduling, not a hard runtime cap (CUDA does not provide hard caps
    without MIG). Clients SHOULD stay within their committed budget.
    """

    task_name: str = Field(..., description="Short label for this workload, e.g. 'sdxl-ch12'.")
    client_id: str = Field(
        ..., description="Stable identifier for the requesting project, e.g. 'manhua-pipeline'."
    )
    gpu_count: int = Field(1, ge=1, description="Number of GPUs required.")
    vram_gb: float = Field(..., gt=0, description="VRAM budget per GPU (gigabytes).")
    priority: Priority = Priority.NORMAL
    eviction: EvictionPolicy = EvictionPolicy.GRACEFUL
    estimated_duration_s: int = Field(
        600,
        gt=0,
        description="Approximate lifetime in seconds; drives queue ordering.",
    )
    wait_timeout_s: int = Field(
        300,
        ge=0,
        description="If the reservation cannot be granted immediately, how long to wait in-queue.",
    )


class ReserveDenied(BaseModel):
    reason: str
    retry_after_s: int = 0


class Reservation(BaseModel):
    """Active reservation record."""

    id: UUID = Field(default_factory=uuid4)
    task_name: str
    client_id: str
    gpu_indices: list[int]
    vram_gb: float
    priority: Priority
    eviction: EvictionPolicy
    granted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    heartbeat_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime
    status: Literal["active", "expiring", "released", "evicted"] = "active"
    eviction_hook_url: str | None = Field(
        None,
        description=(
            "If set, the broker will POST an eviction request here before revoking. "
            "The client should release resources and acknowledge with HTTP 200."
        ),
    )


class GpuState(BaseModel):
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float
    used_vram_gb: float
    temperature_c: int | None = None
    utilization_pct: int | None = None
    reservations: list[Reservation] = Field(default_factory=list)


class SystemStatus(BaseModel):
    version: str
    uptime_s: float
    gpus: list[GpuState]
    active_reservations: int
    queued_requests: int


class QueuedRequest(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    request: ReserveRequest
    enqueued_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    deadline: datetime


class HeartbeatRequest(BaseModel):
    reservation_id: UUID


class ReleaseRequest(BaseModel):
    reservation_id: UUID


class EvictionAck(BaseModel):
    reservation_id: UUID
    released: bool
    detail: str | None = None
