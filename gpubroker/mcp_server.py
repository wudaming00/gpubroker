"""MCP (Model Context Protocol) server for gpubroker.

Exposes GPU state and reservation operations as MCP tools so AI agents
(Claude Code, Cursor, Cline, etc.) can query and manage GPU resources
natively.

Installation (Claude Code example)::

    pip install 'gpubroker[mcp]'

Then add to `~/.claude/claude_desktop_config.json` (or per-project
`.mcp.json`)::

    {
      "mcpServers": {
        "gpubroker": {
          "command": "gpubroker-mcp",
          "env": {"GPUBROKER_URL": "http://127.0.0.1:9901"}
        }
      }
    }

Tools exposed:
  - get_gpu_status         : summary of GPUs + reservations
  - list_reservations      : all active reservations (filterable)
  - wait_for_free_vram     : block until N GB free (or timeout)
  - reserve_gpu            : acquire a reservation (agent-driven workloads)
  - release_reservation    : release by id
  - request_eviction       : ask a reservation to release
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from uuid import UUID

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "MCP support requires the `mcp` package. "
        "Install with `pip install 'gpubroker[mcp]'`."
    ) from e

from gpubroker.client import Client

log = logging.getLogger("gpubroker.mcp")


def _summarize_status(status: dict) -> str:
    """Compact human-readable GPU summary for agent context."""
    lines = [
        f"gpubroker v{status.get('version', '?')} "
        f"| active_reservations={status['active_reservations']} "
        f"| queued={status['queued_requests']}"
    ]
    for gpu in status["gpus"]:
        pct = 100 * gpu["used_vram_gb"] / max(1, gpu["total_vram_gb"])
        lines.append(
            f"GPU{gpu['index']} [{gpu['name']}]  "
            f"used {gpu['used_vram_gb']:.1f}/{gpu['total_vram_gb']:.1f} GB ({pct:.0f}%)  "
            f"free {gpu['free_vram_gb']:.1f} GB  "
            f"util {gpu.get('utilization_pct') or 0}% "
            f"temp {gpu.get('temperature_c') or '?'}°C"
        )
        for r in gpu.get("reservations", []):
            lines.append(
                f"  ↳ {r['task_name']}  client={r['client_id']}  "
                f"vram={r['vram_gb']:.1f}GB  prio={r['priority']}  "
                f"eviction={r['eviction']}  id={r['id'][:8]}"
            )
    return "\n".join(lines)


def _build_tools() -> list[Tool]:
    return [
        Tool(
            name="get_gpu_status",
            description=(
                "Return a concise human-readable summary of all GPUs on this host: "
                "total / used / free VRAM, utilization, temperature, and every "
                "active reservation (task name, client, VRAM budget, priority). "
                "Use this to answer 'do I have enough GPU?' or 'who is using the GPU?'."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "raw_json": {
                        "type": "boolean",
                        "default": False,
                        "description": "If true, return the raw JSON payload instead of prose.",
                    }
                },
                "required": [],
            },
        ),
        Tool(
            name="list_reservations",
            description=(
                "List all currently-active GPU reservations. Optionally filter by "
                "client_id (e.g. only reservations from 'video-repurpose-tts')."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "client_id": {
                        "type": "string",
                        "description": "Filter to reservations from this client_id",
                    }
                },
                "required": [],
            },
        ),
        Tool(
            name="wait_for_free_vram",
            description=(
                "Block for up to `timeout_s` seconds until at least `min_free_gb` "
                "of VRAM is free on any GPU. Returns the GPU index that became "
                "available, or a timeout message. Useful for agents that need to "
                "schedule a heavy job after current work finishes."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "min_free_gb": {"type": "number"},
                    "timeout_s": {"type": "number", "default": 300},
                    "poll_interval_s": {"type": "number", "default": 5},
                },
                "required": ["min_free_gb"],
            },
        ),
        Tool(
            name="reserve_gpu",
            description=(
                "Acquire a GPU reservation for agent-driven work. Returns the "
                "reservation id. The caller MUST release via `release_reservation` "
                "or the reservation will expire when heartbeats stop. "
                "For persistent services or long-running inference, prefer the "
                "Python client's `with Client().reserve(...):` context manager "
                "which handles heartbeats + release automatically — this MCP tool "
                "is for short-lived agent actions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "client_id": {"type": "string"},
                    "vram_gb": {"type": "number"},
                    "gpu_count": {"type": "integer", "default": 1},
                    "priority": {
                        "type": "string",
                        "enum": ["critical", "high", "normal", "low", "background"],
                        "default": "normal",
                    },
                    "eviction": {
                        "type": "string",
                        "enum": ["never", "graceful", "force"],
                        "default": "graceful",
                    },
                    "wait_timeout_s": {"type": "integer", "default": 60},
                },
                "required": ["task", "client_id", "vram_gb"],
            },
        ),
        Tool(
            name="release_reservation",
            description="Release a GPU reservation by its id (UUID string).",
            inputSchema={
                "type": "object",
                "properties": {
                    "reservation_id": {"type": "string"},
                },
                "required": ["reservation_id"],
            },
        ),
    ]


def build_server(client: Client) -> Server:
    server: Server = Server("gpubroker")

    @server.list_tools()
    async def list_tools() -> list[Tool]:  # noqa: RUF029
        return _build_tools()

    @server.call_tool()
    async def call_tool(name: str, arguments: dict | None):
        arguments = arguments or {}
        try:
            if name == "get_gpu_status":
                status = await asyncio.to_thread(client.status)
                if arguments.get("raw_json"):
                    text = json.dumps(status, indent=2, default=str)
                else:
                    text = _summarize_status(status)
                return [TextContent(type="text", text=text)]

            if name == "list_reservations":
                status = await asyncio.to_thread(client.status)
                filter_cid = arguments.get("client_id")
                rows = []
                for gpu in status["gpus"]:
                    for r in gpu.get("reservations", []):
                        if filter_cid and r["client_id"] != filter_cid:
                            continue
                        rows.append(r)
                return [
                    TextContent(
                        type="text",
                        text=json.dumps(rows, indent=2, default=str) or "[]",
                    )
                ]

            if name == "wait_for_free_vram":
                min_free = float(arguments["min_free_gb"])
                timeout = float(arguments.get("timeout_s", 300))
                poll = float(arguments.get("poll_interval_s", 5))
                start = asyncio.get_event_loop().time()
                while True:
                    status = await asyncio.to_thread(client.status)
                    for gpu in status["gpus"]:
                        if gpu["free_vram_gb"] >= min_free:
                            return [
                                TextContent(
                                    type="text",
                                    text=(
                                        f"GPU{gpu['index']} has {gpu['free_vram_gb']:.1f} GB free "
                                        f"(>= {min_free:.1f} requested)."
                                    ),
                                )
                            ]
                    if asyncio.get_event_loop().time() - start >= timeout:
                        return [
                            TextContent(
                                type="text",
                                text=f"timeout after {timeout:.0f}s; no GPU reached {min_free:.1f} GB free",
                            )
                        ]
                    await asyncio.sleep(poll)

            if name == "reserve_gpu":
                from gpubroker.models import EvictionPolicy, Priority, ReserveRequest

                req = ReserveRequest(
                    task_name=arguments["task"],
                    client_id=arguments["client_id"],
                    vram_gb=float(arguments["vram_gb"]),
                    gpu_count=int(arguments.get("gpu_count", 1)),
                    priority=Priority(arguments.get("priority", "normal")),
                    eviction=EvictionPolicy(arguments.get("eviction", "graceful")),
                    wait_timeout_s=int(arguments.get("wait_timeout_s", 60)),
                )
                resp = await asyncio.to_thread(
                    client._post, "/v1/reserve", req.model_dump(mode="json")
                )
                return [
                    TextContent(type="text", text=json.dumps(resp, indent=2, default=str))
                ]

            if name == "release_reservation":
                rid = UUID(arguments["reservation_id"])
                resp = await asyncio.to_thread(
                    client._post, "/v1/release", {"reservation_id": str(rid)}
                )
                return [TextContent(type="text", text=json.dumps(resp))]

            return [TextContent(type="text", text=f"unknown tool: {name}")]
        except Exception as e:
            log.exception("tool error: %s", name)
            return [TextContent(type="text", text=f"error in {name}: {e}")]

    return server


async def _run() -> None:
    base_url = os.environ.get("GPUBROKER_URL", "http://127.0.0.1:9901")
    client = Client(base_url=base_url)
    server = build_server(client)
    async with stdio_server() as (read, write):
        await server.run(
            read,
            write,
            server.create_initialization_options(),
        )


def main() -> int:  # entry point for `gpubroker-mcp`
    logging.basicConfig(
        level=os.environ.get("GPUBROKER_MCP_LOG", "INFO").upper(),
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
    )
    asyncio.run(_run())
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
