"""Daemon entry point: starts the GPU monitor and serves the HTTP API.

Invoked as `gpubroker-daemon` or `python -m gpubroker.daemon`.
"""
from __future__ import annotations

import logging
import signal
import sys

import uvicorn

from gpubroker.api import build_app
from gpubroker.config import load_settings
from gpubroker.monitor import GpuMonitor
from gpubroker.scheduler import Scheduler


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def main() -> int:
    _configure_logging()
    settings = load_settings()
    log = logging.getLogger("gpubroker.daemon")
    log.info("starting gpubroker-daemon on %s:%d", settings.listen_host, settings.listen_port)

    monitor = GpuMonitor(
        poll_interval_s=settings.poll_interval_s,
        synthetic_total_gb=settings.synthetic_total_gb,
    )
    monitor.start()
    scheduler = Scheduler(
        monitor,
        safety_margin_gb=settings.safety_margin_gb,
        heartbeat_timeout_s=settings.heartbeat_timeout_s,
    )
    app = build_app(scheduler)

    def _shutdown(signum, _frame):  # noqa: ARG001
        log.info("shutdown signal %d received", signum)
        monitor.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    uvicorn.run(
        app,
        host=settings.listen_host,
        port=settings.listen_port,
        access_log=False,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
