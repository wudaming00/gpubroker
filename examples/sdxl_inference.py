"""Example: request a GPU before loading SDXL, release on exit.

Prerequisites::

    gpubroker-daemon &    # in another shell
    pip install gpubroker diffusers torch

Run::

    python examples/sdxl_inference.py
"""
from __future__ import annotations

import logging
import os

from gpubroker import Client, EvictionPolicy, Priority

logging.basicConfig(level=logging.INFO)


def main() -> None:
    client = Client()  # honors GPUBROKER_URL env var

    with client.reserve(
        task="sdxl-demo",
        client_id="sdxl-inference-example",
        vram_gb=6.0,
        gpu_count=1,
        priority=Priority.LOW,
        eviction=EvictionPolicy.GRACEFUL,
        estimated_duration_s=120,
        wait_timeout_s=60,
    ) as slot:
        gpu_idx = slot.gpu_indices[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"granted GPU {gpu_idx}; loading SDXL…")

        # ---- your heavy work here ----
        # from diffusers import DiffusionPipeline
        # pipe = DiffusionPipeline.from_pretrained(
        #     "cagliostrolab/animagine-xl-3.1", torch_dtype=torch.float16
        # ).to(f"cuda:{gpu_idx}")
        # pipe.enable_model_cpu_offload()
        # image = pipe(prompt="a cat on a rooftop").images[0]
        # image.save("out.png")
        # ------------------------------

        print("done; exiting context to release.")


if __name__ == "__main__":
    main()
