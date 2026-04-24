"""Export tool schemas in multiple agent framework formats.

Lets any non-MCP agent framework (OpenAI function calling, LangChain,
LlamaIndex, Anthropic function calling, Cursor YAML, ...) consume
gpubroker without bespoke adapters.

Usage::

    from gpubroker.agent_schemas import as_openai_tools, as_anthropic_tools
    tools = as_openai_tools()   # pass to OpenAI chat.completions.create(tools=...)

CLI::

    gpubroker export-tools --format openai    # JSON on stdout
    gpubroker export-tools --format anthropic
"""
from __future__ import annotations

from copy import deepcopy


_TOOL_SPECS: list[dict] = [
    {
        "name": "gpubroker_get_gpu_status",
        "description": (
            "Return a concise summary of all GPUs on this host: total/used/free VRAM, "
            "utilization, temperature, and every active reservation. "
            "Use this to answer 'do I have enough GPU?' or 'who is using the GPU?'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "raw_json": {
                    "type": "boolean",
                    "description": "If true, return raw JSON instead of prose.",
                }
            },
            "required": [],
        },
    },
    {
        "name": "gpubroker_list_reservations",
        "description": "List all active GPU reservations. Optionally filter by client_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "client_id": {
                    "type": "string",
                    "description": "Filter to reservations from this client_id",
                }
            },
            "required": [],
        },
    },
    {
        "name": "gpubroker_wait_for_free_vram",
        "description": (
            "Block until at least min_free_gb of VRAM is free on any GPU, or timeout. "
            "Returns the available GPU index or timeout message."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "min_free_gb": {"type": "number"},
                "timeout_s": {"type": "number", "default": 300},
                "poll_interval_s": {"type": "number", "default": 5},
            },
            "required": ["min_free_gb"],
        },
    },
    {
        "name": "gpubroker_reserve_gpu",
        "description": (
            "Acquire a GPU reservation. Returns reservation id. Caller is responsible "
            "for calling release_reservation or sending heartbeats to avoid expiry."
        ),
        "parameters": {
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
    },
    {
        "name": "gpubroker_release_reservation",
        "description": "Release a GPU reservation by UUID string.",
        "parameters": {
            "type": "object",
            "properties": {"reservation_id": {"type": "string"}},
            "required": ["reservation_id"],
        },
    },
]


def as_openai_tools() -> list[dict]:
    """Shape: [{"type": "function", "function": {...}}]."""
    return [{"type": "function", "function": deepcopy(s)} for s in _TOOL_SPECS]


def as_anthropic_tools() -> list[dict]:
    """Shape: Anthropic Messages API tools (top-level name / input_schema)."""
    out = []
    for s in _TOOL_SPECS:
        out.append(
            {
                "name": s["name"],
                "description": s["description"],
                "input_schema": deepcopy(s["parameters"]),
            }
        )
    return out


def as_raw() -> list[dict]:
    """Framework-neutral list (name / description / parameters JSON-Schema)."""
    return deepcopy(_TOOL_SPECS)
