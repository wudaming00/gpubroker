"""FastAPI HTTP surface.

Endpoints (v1):

    POST /v1/reserve       -> Reservation | QueuedRequest
    POST /v1/release       -> {ok: bool}
    POST /v1/heartbeat     -> {ok: bool}
    GET  /v1/status        -> SystemStatus
    GET  /v1/healthz       -> {"ok": true}

All payloads use the Pydantic models in `gpubroker.models`.
"""
from __future__ import annotations

import logging
from uuid import UUID

from fastapi import FastAPI, HTTPException

from gpubroker.models import (
    HeartbeatRequest,
    QueuedRequest,
    ReleaseRequest,
    Reservation,
    ReserveRequest,
    SystemStatus,
)
from gpubroker.scheduler import Scheduler

log = logging.getLogger(__name__)


def build_app(scheduler: Scheduler) -> FastAPI:
    app = FastAPI(
        title="gpubroker",
        version="0.1.0",
        description=(
            "Lightweight GPU resource broker. Use the Python client from the "
            "`gpubroker` package, or speak HTTP directly to `/v1/*`."
        ),
    )

    @app.get("/v1/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/v1/status", response_model=SystemStatus)
    def status() -> SystemStatus:
        return scheduler.status()

    @app.post("/v1/reserve")
    def reserve(req: ReserveRequest) -> dict:
        result = scheduler.request_reservation(req)
        if isinstance(result, Reservation):
            return {"kind": "reservation", "reservation": result.model_dump(mode="json")}
        assert isinstance(result, QueuedRequest)
        return {"kind": "queued", "queued": result.model_dump(mode="json")}

    @app.post("/v1/release")
    def release(req: ReleaseRequest) -> dict:
        ok = scheduler.release(req.reservation_id)
        if not ok:
            raise HTTPException(404, "reservation not found")
        return {"ok": True}

    @app.post("/v1/heartbeat")
    def heartbeat(req: HeartbeatRequest) -> dict:
        ok = scheduler.heartbeat(req.reservation_id)
        if not ok:
            raise HTTPException(404, "reservation not found")
        return {"ok": True}

    @app.get("/v1/reservations/{reservation_id}")
    def get_reservation(reservation_id: UUID) -> dict:
        # Look up via scheduler.status (simpler than exposing internals)
        st = scheduler.status()
        for gpu in st.gpus:
            for r in gpu.reservations:
                if r.id == reservation_id:
                    return r.model_dump(mode="json")
        raise HTTPException(404, "reservation not found")

    return app
