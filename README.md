# gpubroker

A lightweight GPU resource broker for multi-project single-host ML workloads.

Run multiple GPU-hungry projects on one machine without fighting each other
for VRAM. `gpubroker` is a small daemon + Python client library that lets
each project **reserve**, **heartbeat**, and **release** GPU budgets, with
priorities and an eviction policy.

> **Status**: early alpha. Single-host only. Eviction is not yet enforced
> (v0.1 queues instead). See [Roadmap](#roadmap).

## Why

A workstation with a single GPU often runs several Python services: a TTS
daemon, a local LLM, an image generator, a Whisper transcriber, and so on.
Left alone, they either over-allocate VRAM (OOM crashes) or sit pinned
forever (wasting GB of idle residency). Heavier frameworks
(Triton, Ray, BentoML, …) solve this elegantly but demand that every
service be rewritten to fit their programming model.

`gpubroker` takes a lighter path: each project imports a ~100-line Python
client and surrounds its GPU-using block with a `with client.reserve(...):`
context. The daemon tracks who holds how much VRAM, grants or queues new
requests, and (eventually) asks low-priority holders to step aside when a
high-priority request comes in.

## Quickstart

### 1. Install

```bash
pip install gpubroker   # once published
# or, from source:
pip install -e .
```

### 2. Start the daemon

```bash
gpubroker-daemon
# logs to stderr; listens on 127.0.0.1:9901 by default
```

Run under systemd for production:

```bash
sudo cp deploy/systemd/gpubroker.service /etc/systemd/system/gpubroker@youruser.service
sudo systemctl enable --now gpubroker@youruser.service
```

### 3. Use from your project

```python
from gpubroker import Client, Priority, EvictionPolicy

client = Client()  # honors GPUBROKER_URL, default http://127.0.0.1:9901

with client.reserve(
    task="sdxl-inference",
    client_id="my-art-pipeline",
    vram_gb=6.0,
    priority=Priority.LOW,
    eviction=EvictionPolicy.GRACEFUL,
) as slot:
    # slot.gpu_indices is a list of GPU indices granted to you
    import torch
    torch.cuda.set_device(slot.gpu_indices[0])
    run_my_inference()
```

Heartbeats run in a background thread. The reservation is released on
context exit, including on exceptions.

### 4. Observe

```bash
gpubroker status           # one-shot table
gpubroker watch            # live, refreshes every 2s
curl http://localhost:9901/v1/status | jq
```

## Concepts

### Priority

```
critical > high > normal > low > background
```

The scheduler grants requests in priority-then-age order. In v0.1,
priority only affects queueing; in v0.2 it will also drive eviction.

### Eviction policy

Clients declare how the broker may reclaim their reservation:

| Policy     | Behavior                                                                 |
|------------|--------------------------------------------------------------------------|
| `never`    | Reservation is sticky (use for long-lived user-facing services).         |
| `graceful` | Broker may call a client-provided eviction hook; client releases nicely. |
| `force`    | Broker may revoke without a hook. Client tolerates sudden CUDA errors.   |

### VRAM accounting

The broker tracks a *committed* budget per reservation and compares it to
the *observed* free VRAM read from NVML. It denies new reservations when
either budget or observed-free falls below the new request + safety margin.
Because consumer GPUs don't offer hard VRAM isolation, this is advisory —
clients are expected to stay within their committed budget.

### Reservations vs heartbeats

The client library launches a background thread that sends
`POST /v1/heartbeat` every ~20 seconds. If the daemon sees no heartbeat
for `heartbeat_timeout_s` (default 60s), the reservation is pruned and its
VRAM is returned to the pool. This prevents crashed clients from holding
ghost reservations.

## HTTP API

| Method | Path                                 | Purpose                            |
|--------|--------------------------------------|------------------------------------|
| POST   | `/v1/reserve`                        | Request a reservation              |
| POST   | `/v1/heartbeat`                      | Keep a reservation alive           |
| POST   | `/v1/release`                        | Release a reservation              |
| GET    | `/v1/status`                         | Pool + reservation snapshot        |
| GET    | `/v1/reservations/{id}`              | Fetch a single reservation         |
| GET    | `/v1/healthz`                        | Liveness probe                     |

Payloads use the Pydantic schemas in `gpubroker.models`.

## AI Agent Integration

`gpubroker` ships with a Model Context Protocol (MCP) server so AI agents
(Claude Code, Claude Desktop, Cursor, Cline, …) can query GPU state and
manage reservations directly via tool calls.

### Install the MCP extra

```bash
pip install 'gpubroker[mcp]'
```

### Register with Claude Code

Add to `~/.config/claude-code/mcp.json` (or a project-local `.mcp.json`):

```json
{
  "mcpServers": {
    "gpubroker": {
      "command": "gpubroker-mcp",
      "env": { "GPUBROKER_URL": "http://127.0.0.1:9901" }
    }
  }
}
```

The agent will gain these tools:

| Tool                       | Purpose                                        |
|----------------------------|------------------------------------------------|
| `get_gpu_status`           | Read GPUs + reservations in one call           |
| `list_reservations`        | Filter reservations by `client_id`             |
| `wait_for_free_vram`       | Block until N GB free (or timeout)             |
| `reserve_gpu`              | Acquire a reservation (agent-driven workloads) |
| `release_reservation`      | Release by id                                  |

### Register with Claude Desktop

```json
// ~/.config/Claude/claude_desktop_config.json  (Linux)
// ~/Library/Application Support/Claude/claude_desktop_config.json  (macOS)
{
  "mcpServers": {
    "gpubroker": {
      "command": "/absolute/path/to/gpubroker-mcp"
    }
  }
}
```

### Non-MCP agents (OpenAI / Anthropic function calling, LangChain, …)

Export tool schemas in the native format:

```bash
gpubroker export-tools --format openai     > gpubroker_tools_openai.json
gpubroker export-tools --format anthropic  > gpubroker_tools_anthropic.json
```

Each tool name is prefixed `gpubroker_*`. Your agent framework needs a
thin adapter that forwards calls to `POST /v1/*` on the daemon.

## Configuration

Order of precedence (highest first):

1. Environment variables prefixed `GPUBROKER_` (e.g. `GPUBROKER_LISTEN_PORT`).
2. YAML file at `~/.config/gpubroker/config.yaml`.
3. Built-in defaults.

Example YAML:

```yaml
listen_host: 0.0.0.0
listen_port: 9901
poll_interval_s: 1.5
heartbeat_timeout_s: 45
safety_margin_gb: 1.5
```

## Roadmap

- **v0.1 (current)** — reserve / release / heartbeat / status; FIFO by priority.
- **v0.2** — graceful eviction via client hooks; priority preemption.
- **v0.3** — multi-GPU fractional allocation; persistent reservation ledger.
- **v0.4** — authentication tokens; per-client quotas.
- **v0.5** — Prometheus metrics endpoint; dashboard UI.
- **v1.0** — stable API; distributed mode via gossip.

Not in scope: hard VRAM isolation (that needs NVIDIA MIG / sandboxing),
cluster-level scheduling (use Kubernetes / Ray / Triton for that).

## License

Apache 2.0. Contributions welcome.
