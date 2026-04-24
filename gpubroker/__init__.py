"""gpubroker: a lightweight GPU resource broker for multi-project single-host ML workloads.

Exports the Python client. Import and use it to request and release GPU
reservations from the gpubroker daemon.

Quick start (client side)::

    from gpubroker import Client

    with Client().reserve(
        task="sdxl-inference",
        vram_gb=6.0,
        priority="low",
    ) as slot:
        # slot.gpu_indices lists the GPUs granted to your task
        ...

Run the daemon with::

    gpubroker-daemon
"""
from gpubroker.client import Client, Reservation
from gpubroker.models import (
    EvictionPolicy,
    Priority,
    ReserveRequest,
)

__version__ = "0.1.0"
__all__ = [
    "Client",
    "EvictionPolicy",
    "Priority",
    "Reservation",
    "ReserveRequest",
]
