"""Command-line interface for administrators and debugging.

Examples::

    gpubroker status                  # pretty-print current allocation
    gpubroker watch                   # live updates every 2s
    gpubroker reserve --vram 6 --task test --client test-client
    gpubroker release <reservation-id>
"""
from __future__ import annotations

import json
import sys
import time
from uuid import UUID

import click

from gpubroker.client import Client
from gpubroker.models import EvictionPolicy, Priority


@click.group(help="gpubroker CLI")
@click.option("--url", default=None, envvar="GPUBROKER_URL", help="Daemon base URL")
@click.pass_context
def main(ctx: click.Context, url: str | None) -> None:
    ctx.obj = Client(base_url=url)


def _render_status(status: dict) -> str:
    lines = []
    lines.append(
        f"gpubroker  v{status.get('version', '?')}  uptime={status['uptime_s']:.0f}s"
    )
    lines.append(
        f"active reservations: {status['active_reservations']}   "
        f"queued: {status['queued_requests']}"
    )
    lines.append("")
    for gpu in status["gpus"]:
        bar_len = 30
        used = min(gpu["used_vram_gb"], gpu["total_vram_gb"])
        filled = int(bar_len * used / max(1, gpu["total_vram_gb"]))
        bar = "█" * filled + "░" * (bar_len - filled)
        lines.append(
            f"GPU{gpu['index']}  {gpu['name'][:30]:30s}  "
            f"[{bar}]  {used:.1f}/{gpu['total_vram_gb']:.1f} GB  "
            f"free {gpu['free_vram_gb']:.1f}"
        )
        for r in gpu["reservations"]:
            lines.append(
                f"    ↳ {r['task_name'][:28]:28s} "
                f"client={r['client_id'][:16]:16s} "
                f"vram={r['vram_gb']:.1f}  "
                f"prio={r['priority']}  "
                f"id={r['id'][:8]}"
            )
    return "\n".join(lines)


@main.command()
@click.option("--json", "as_json", is_flag=True)
@click.pass_obj
def status(client: Client, as_json: bool) -> None:
    """Show current GPU usage and active reservations."""
    st = client.status()
    if as_json:
        click.echo(json.dumps(st, indent=2, default=str))
    else:
        click.echo(_render_status(st))


@main.command()
@click.option("--interval", default=2.0, help="Seconds between refreshes")
@click.pass_obj
def watch(client: Client, interval: float) -> None:
    """Live-refresh status display. Exit with Ctrl-C."""
    try:
        while True:
            click.clear()
            try:
                st = client.status()
                click.echo(_render_status(st))
            except Exception as e:
                click.echo(f"broker unreachable: {e}")
            time.sleep(interval)
    except KeyboardInterrupt:
        pass


@main.command()
@click.option("--task", required=True)
@click.option("--client", "client_id", required=True)
@click.option("--vram", type=float, required=True, help="VRAM gigabytes")
@click.option("--gpus", type=int, default=1)
@click.option(
    "--priority", type=click.Choice([p.value for p in Priority]), default="normal"
)
@click.option(
    "--eviction", type=click.Choice([e.value for e in EvictionPolicy]), default="graceful"
)
@click.option("--duration", type=int, default=600)
@click.option("--wait", type=int, default=60)
@click.pass_obj
def reserve(
    broker: Client,
    task: str,
    client_id: str,
    vram: float,
    gpus: int,
    priority: str,
    eviction: str,
    duration: int,
    wait: int,
) -> None:
    """Reserve a GPU slot (demo; holds until Ctrl-C)."""
    try:
        with broker.reserve(
            task=task,
            client_id=client_id,
            vram_gb=vram,
            gpu_count=gpus,
            priority=priority,
            eviction=eviction,
            estimated_duration_s=duration,
            wait_timeout_s=wait,
        ) as r:
            click.echo(f"reserved: {r}")
            click.echo("(holding — press Ctrl-C to release)")
            while True:
                time.sleep(5)
    except KeyboardInterrupt:
        click.echo("released.")


@main.command("export-tools")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["openai", "anthropic", "raw"]),
    default="raw",
    help="Agent framework format for the tool schemas.",
)
def export_tools(fmt: str) -> None:
    """Print the MCP tool schemas in the chosen agent format (JSON to stdout).

    Useful for wiring gpubroker into agents that don't speak MCP natively:
    \b
        gpubroker export-tools --format openai     > gpubroker_tools.json
        gpubroker export-tools --format anthropic  > gpubroker_tools_anthropic.json
    """
    from gpubroker.agent_schemas import as_anthropic_tools, as_openai_tools, as_raw

    data = {
        "openai": as_openai_tools,
        "anthropic": as_anthropic_tools,
        "raw": as_raw,
    }[fmt]()
    click.echo(json.dumps(data, indent=2, ensure_ascii=False))


@main.command()
@click.argument("reservation_id", type=click.UUID)
@click.pass_obj
def release(client: Client, reservation_id: UUID) -> None:
    """Manually release a reservation by id."""
    from httpx import RequestError

    try:
        result = client._post(
            "/v1/release", {"reservation_id": str(reservation_id)}
        )
    except RequestError as e:
        click.echo(f"failed: {e}")
        sys.exit(1)
    click.echo(json.dumps(result))


if __name__ == "__main__":
    main()
