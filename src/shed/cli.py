"""Command-line interface for shed."""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

import click
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shed.client import ShedClient, ShedClientError, daemon_pid, ensure_daemon_running
from shed.config import get_shed_home, load_config
from shed.launchd import install_launch_agent, uninstall_launch_agent
from shed.models import iso_to_dt
from shed.timeparse import format_clock, format_duration_short, now_local

console = Console()


def _client(auto_start: bool = True) -> ShedClient:
    return ShedClient(auto_start=auto_start)


_SRC_SHORT = {
    "antigravity": "AGY",
    "claude-code": "CC",
    "cli": "CLI",
    "manual": "MAN",
}

_PRIO_COLOR = {
    "urgent": "bold red",
    "high": "bold yellow",
    "normal": "cyan",
    "low": "dim",
}

_DL_COLOR = {
    "on_time": "green",
    "tight": "yellow",
    "at_risk": "dark_orange",
    "will_miss": "bold red",
    "deferred": "magenta",
    "no_deadline": "dim",
}


def _short_src(src: str) -> str:
    return _SRC_SHORT.get(src, src[:4].upper())


def _print_status(data: dict) -> None:
    snap = data["snapshot"]
    cfg = data["config"]
    running = data["running"]
    queue = data["queue"]
    os_blocked = data.get("os_memory_blocked", False)
    now = now_local()
    width = console.width

    state = "[bold yellow]PAUSED[/]" if snap["paused"] else (
        "[bold red]OS MEM WAIT[/]" if os_blocked else "[bold green]ACTIVE[/]"
    )
    pressure = snap["memory_pressure_level"].upper()
    p_color = {"NORMAL": "green", "WARN": "yellow", "CRITICAL": "red"}.get(pressure, "white")
    colab_summary = ""
    if snap.get("colab_enabled"):
        colab_summary = (
            f"  ·  Colab [bold magenta]{snap.get('colab_slots_used', 0)}/{snap.get('colab_slots_total', 1)}[/] "
            f"[dim]({snap.get('colab_default_gpu', 'T4')})[/]"
        )
    summary = (
        f"{state}  ·  "
        f"RAM [bold]{snap['reserved_memory_gb']:g}/{snap['schedulable_memory_gb']:g}G[/] "
        f"[dim]({snap['total_memory_gb']:g}G)[/]  ·  "
        f"OS Free [{p_color}]{snap['memory_free_pct']}% {pressure}[/]  ·  "
        f"GPU [bold]{snap['gpu_slots_used']}/{snap['gpu_slots_total']}[/]"
        f"{colab_summary}  ·  "
        f"[dim]Night {cfg['night_window_start']}→{cfg['night_window_end']}[/]"
    )
    console.print(Panel(summary, title="shed", border_style="cyan"))

    # Compact card layout for narrow/split terminals (<110 cols) — zero "..." truncation!
    if width < 110:
        console.print(f"[bold cyan]Active Runs ({len(running)})[/]")
        if not running:
            console.print("  [dim](none)[/]")
        for j in running:
            started = iso_to_dt(j.get("started_at"))
            elap = (now - started).total_seconds() / 60.0 if started else 0.0
            rss = j.get("actual_rss_gb", 0.0)
            dev = (j.get("assigned_target") or j.get("target") or "local").upper()
            ram = "cloud" if dev == "COLAB" else (f"{rss:.1f}/{j['memory_gb']:g}G" if rss > 0 else f"{j['memory_gb']:g}G")
            prio = j["priority"]
            p_sty = _PRIO_COLOR.get(prio, "white")
            gpu_label = j.get("colab_gpu") or (cfg.get("colab_default_gpu", "T4") if dev == "COLAB" else "GPU")
            gpu_tag = f" · [bold yellow]{gpu_label}[/]" if j["gpu"] else ""
            dev_tag = f" · [bold magenta]{dev}[/]" if dev == "COLAB" else ""
            reloc_req = j.get("relocate_requested_target")
            reloc_tag = f" · [bold yellow]MOVE→{reloc_req.upper()}[/]" if reloc_req else ""
            dl = format_clock(iso_to_dt(j.get("deadline")), now)
            console.print(
                f"  [bold]{j['id']}[/]  {j['name']}  [{p_sty}]{prio.upper()}[/]{dev_tag}{gpu_tag}{reloc_tag}"
            )
            console.print(
                f"    [dim]{j['mode']} · {_short_src(j['source'])} · {ram} RAM · "
                f"{format_duration_short(elap)}/{format_duration_short(j['est_minutes'])} · due {dl}[/]"
            )

        console.print(f"\n[bold cyan]Ordered Queue ({len(queue)})[/]")
        if not queue:
            console.print("  [dim](empty)[/]")
        for e in queue:
            j = e["job"]
            prio = j["priority"]
            p_sty = _PRIO_COLOR.get(prio, "white")
            ds = e["deadline_status"]
            ds_sty = _DL_COLOR.get(ds, "white")
            eta_s = format_clock(iso_to_dt(e.get("eta_start")), now)
            eta_e = format_clock(iso_to_dt(e.get("eta_finish")), now)
            dl = format_clock(iso_to_dt(j.get("deadline")), now)
            gpu_tag = "+GPU" if j["gpu"] else ""
            console.print(
                f"  [bold]#{e['rank']}[/] [bold]{j['id']}[/]  {j['name']}  "
                f"[{p_sty}]{prio.upper()}[/] · [{ds_sty}]{ds.replace('_', ' ').upper()}[/]"
            )
            console.print(
                f"    [dim]{j['mode']} · {_short_src(j['source'])} · {j['memory_gb']:g}G{gpu_tag} · "
                f"est {format_duration_short(j['est_minutes'])} · due {dl} · ETA {eta_s}→{eta_e} · "
                f"score {e['score']:.0f} ({e['score_reason']})[/]"
            )
        return

    # Wide table layout (>=110 cols)
    console.print(f"[bold cyan]Active Runs ({len(running)})[/]")
    if not running:
        console.print("  [dim](none)[/]")
    else:
        rt = Table(box=box.SIMPLE_HEAVY, pad_edge=False, expand=True)
        rt.add_column("ID", no_wrap=True)
        rt.add_column("Name")
        rt.add_column("Dev", no_wrap=True)
        rt.add_column("Src", no_wrap=True)
        rt.add_column("Mode", no_wrap=True)
        rt.add_column("Prio", no_wrap=True)
        rt.add_column("RAM", no_wrap=True)
        rt.add_column("GPU", no_wrap=True)
        rt.add_column("Elapsed/Est", no_wrap=True)
        rt.add_column("Deadline", no_wrap=True)
        for j in running:
            started = iso_to_dt(j.get("started_at"))
            elap = (now - started).total_seconds() / 60.0 if started else 0.0
            rss = j.get("actual_rss_gb", 0.0)
            dev = (j.get("assigned_target") or j.get("target") or "local").upper()
            ram = "[dim]cloud[/]" if dev == "COLAB" else (f"{rss:.1f}/{j['memory_gb']:g}G" if rss > 0 else f"-/{j['memory_gb']:g}G")
            prio = j["priority"]
            gpu_label = j.get("colab_gpu") or (cfg.get("colab_default_gpu", "T4") if dev == "COLAB" else "GPU")
            reloc_req = j.get("relocate_requested_target")
            if reloc_req:
                dev_str = f"[bold yellow]{dev}→{reloc_req.upper()}?[/]"
            elif dev == "COLAB":
                dev_str = "[bold magenta]COLAB[/]"
            else:
                dev_str = "[dim]LOCAL[/]"
            rt.add_row(
                j["id"],
                j["name"],
                dev_str,
                _short_src(j["source"]),
                j["mode"],
                f"[{_PRIO_COLOR.get(prio, 'white')}]{prio.upper()}[/]",
                ram,
                f"[bold yellow]{gpu_label}[/]" if j["gpu"] else "[dim]-[/]",
                f"{format_duration_short(elap)}/{format_duration_short(j['est_minutes'])}",
                format_clock(iso_to_dt(j.get("deadline")), now),
            )
        console.print(rt)

    console.print(f"\n[bold cyan]Ordered Queue ({len(queue)})[/]")
    if not queue:
        console.print("  [dim](empty)[/]")
    else:
        qt = Table(box=box.SIMPLE_HEAVY, pad_edge=False, expand=True)
        qt.add_column("#", no_wrap=True)
        qt.add_column("ID", no_wrap=True)
        qt.add_column("Name")
        qt.add_column("Dev", no_wrap=True)
        qt.add_column("Src", no_wrap=True)
        qt.add_column("Mode", no_wrap=True)
        qt.add_column("Prio", no_wrap=True)
        qt.add_column("RAM", no_wrap=True)
        qt.add_column("Est", no_wrap=True)
        qt.add_column("Due", no_wrap=True)
        qt.add_column("ETA", no_wrap=True)
        qt.add_column("Status", no_wrap=True)
        qt.add_column("Score & Why")
        for e in queue:
            j = e["job"]
            prio = j["priority"]
            ds = e["deadline_status"]
            req_t = (j.get("target") or "local").upper()
            plan_t = (e.get("planned_target") or "local").upper()
            if req_t == "AUTO":
                dev_str = f"[magenta]AUTO→{plan_t}[/]" if plan_t == "COLAB" else f"[dim]AUTO→{plan_t}[/]"
            else:
                dev_str = "[bold magenta]COLAB[/]" if plan_t == "COLAB" else "[dim]LOCAL[/]"
            eta_s = format_clock(iso_to_dt(e.get("eta_start")), now)
            eta_e = format_clock(iso_to_dt(e.get("eta_finish")), now)
            qt.add_row(
                f"#{e['rank']}",
                j["id"],
                j["name"],
                dev_str,
                _short_src(j["source"]),
                j["mode"],
                f"[{_PRIO_COLOR.get(prio, 'white')}]{prio.upper()}[/]",
                f"{j['memory_gb']:g}G{'+G' if j['gpu'] else ''}",
                format_duration_short(j["est_minutes"]),
                format_clock(iso_to_dt(j.get("deadline")), now),
                f"{eta_s}→{eta_e}",
                f"[{_DL_COLOR.get(ds, 'white')}]{ds.replace('_', ' ').upper()}[/]",
                f"{e['score']:.0f} · {e['score_reason']}",
            )
        console.print(qt)


@click.group(invoke_without_command=True)
@click.pass_context
def main(ctx: click.Context) -> None:
    """shed — Local resource scheduler, lease broker & dashboard for AI agents.

    Run `shed` with no subcommand to open the live terminal dashboard.
    """
    if ctx.invoked_subcommand is None:
        from shed.tui import run_dashboard

        run_dashboard()


@main.command()
def dash() -> None:
    """Open the live interactive terminal dashboard."""
    from shed.tui import run_dashboard

    run_dashboard()


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Output raw JSON")
def status(as_json: bool) -> None:
    """Show current system resources, active runs, and ordered queue."""
    try:
        data = _client().status()
    except ShedClientError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)
    if as_json:
        click.echo(json.dumps(data, indent=2))
    else:
        _print_status(data)


@main.command()
@click.option("--name", "-n", required=True, help="Short descriptive name for this run")
@click.option("--mem", "-m", "memory_gb", type=float, default=4.0, show_default=True, help="Estimated RAM in GB")
@click.option("--est", "-e", "est_minutes", default="15m", show_default=True, help="Estimated time (e.g. 20m, 1.5h)")
@click.option("--priority", "-p", type=click.Choice(["urgent", "high", "normal", "low"], case_sensitive=False), default="normal", show_default=True)
@click.option("--deadline", "-d", default=None, help="Finish-by deadline (e.g. tonight, +2h, 07:00)")
@click.option("--gpu/--no-gpu", default=False, help="Reserve exclusive GPU / local-model slot")
@click.option("--target", "-t", type=click.Choice(["local", "colab", "auto"], case_sensitive=False), default="local", show_default=True, help="Compute device: local, colab, or auto spillover")
@click.option("--colab-gpu", type=click.Choice(["T4", "L4", "G4", "A100", "H100"], case_sensitive=False), default=None, help="Colab GPU tier (defaults to config colab_default_gpu when --gpu)")
@click.option("--source", "-s", default="cli", show_default=True, help="Caller: antigravity, claude-code, cli")
@click.option("--deferrable/--no-deferrable", default=None, help="Allow pushing to tomorrow night if tonight is full")
@click.option("--ttl", "ttl_minutes", type=float, default=None, help="Safety lease TTL in minutes")
@click.option("--pid", type=int, default=None, help="Owner PID to monitor for crash auto-release")
@click.option("--timeout", "wait_seconds", type=float, default=None, help="Max seconds to wait (default: wait until granted)")
@click.option("--no-wait", is_flag=True, help="Register and return immediately without waiting")
@click.option("--notes", default="", help="Optional notes")
@click.option("--json", "as_json", is_flag=True, help="Output JSON")
def acquire(
    name: str,
    memory_gb: float,
    est_minutes: str,
    priority: str,
    deadline: str | None,
    gpu: bool,
    target: str,
    colab_gpu: str | None,
    source: str,
    deferrable: bool | None,
    ttl_minutes: float | None,
    pid: int | None,
    wait_seconds: float | None,
    no_wait: bool,
    notes: str,
    as_json: bool,
) -> None:
    """Acquire a resource lease (blocks until granted unless --no-wait/--timeout)."""
    w = 0.0 if no_wait else wait_seconds

    def on_queued(msg: dict) -> None:
        if not as_json and not no_wait:
            click.echo(msg.get("message", "Waiting in queue..."), err=True)

    res = _client().acquire_nonblocking_or_wait(
        name=name,
        source=source,
        priority=priority.lower(),
        memory_gb=memory_gb,
        gpu=gpu,
        target=target.lower(),
        colab_gpu=colab_gpu.upper() if colab_gpu else None,
        est_minutes=est_minutes,
        deadline=deadline,
        deferrable=deferrable,
        ttl_minutes=ttl_minutes,
        pid=pid,
        notes=notes,
        wait_seconds=w,
        on_queued=on_queued,
    )
    if as_json:
        click.echo(json.dumps(res, indent=2))
    else:
        click.echo(res.get("message") or res.get("error") or json.dumps(res))
    if not res.get("ok"):
        sys.exit(1)
    if res.get("event") != "granted" and not no_wait:
        sys.exit(2)


@main.command()
@click.argument("job_id")
@click.option("--timeout", "wait_seconds", type=float, default=None, help="Max seconds to wait")
@click.option("--json", "as_json", is_flag=True)
def wait(job_id: str, wait_seconds: float | None, as_json: bool) -> None:
    """Wait until a queued lease is granted."""
    res = _client().wait_for_lease(job_id, wait_seconds=wait_seconds)
    if as_json:
        click.echo(json.dumps(res, indent=2))
    else:
        click.echo(res.get("message") or res.get("error") or json.dumps(res))
    if not res.get("ok"):
        sys.exit(1)
    if res.get("event") != "granted":
        sys.exit(2)


@main.command()
@click.argument("job_id", required=False)
@click.option("--all", "all_leases", is_flag=True, help="Release all active leases")
@click.option("--failed", is_flag=True, help="Mark lease as failed instead of completed")
@click.option("--reason", default="released", help="Optional completion note")
def release(job_id: str | None, all_leases: bool, failed: bool, reason: str) -> None:
    """Release an active resource lease and wake the next waiter."""
    if not job_id and not all_leases:
        click.echo("Provide a JOB_ID or --all", err=True)
        sys.exit(1)
    res = _client().release(
        job_id,
        all_leases=all_leases,
        status="failed" if failed else "completed",
        reason=reason,
    )
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    if all_leases:
        click.echo(f"Released leases: {', '.join(res.get('released', [])) or 'none'}")
    else:
        click.echo(f"Released {res['job']['id']} ({res['job']['name']}). Next in line notified.")


@main.command(context_settings={"ignore_unknown_options": True})
@click.option("--name", "-n", default=None, help="Run name (defaults to command)")
@click.option("--mem", "-m", "memory_gb", type=float, default=4.0, show_default=True)
@click.option("--est", "-e", "est_minutes", default="15m", show_default=True)
@click.option("--priority", "-p", type=click.Choice(["urgent", "high", "normal", "low"], case_sensitive=False), default="normal", show_default=True)
@click.option("--deadline", "-d", default=None)
@click.option("--gpu/--no-gpu", default=False)
@click.option("--target", "-t", type=click.Choice(["local", "colab", "auto"], case_sensitive=False), default="local", show_default=True)
@click.option("--colab-gpu", type=click.Choice(["T4", "L4", "G4", "A100", "H100"], case_sensitive=False), default=None)
@click.option("--source", "-s", default="cli", show_default=True)
@click.option("--deferrable/--no-deferrable", default=None)
@click.option("--notes", default="")
@click.argument("command", nargs=-1, required=True, type=click.UNPROCESSED)
def run(
    name: str | None,
    memory_gb: float,
    est_minutes: str,
    priority: str,
    deadline: str | None,
    gpu: bool,
    target: str,
    colab_gpu: str | None,
    source: str,
    deferrable: bool | None,
    notes: str,
    command: tuple[str, ...],
) -> None:
    """Wait for a crash-safe lease, run COMMAND, and auto-release on exit.

    Example: shed run -n "mlx-embed" -m 12 -e 20m --gpu -d tonight -- python embed.py
    """
    cmd_list = list(command)
    run_name = name or " ".join(cmd_list)[:40]

    try:
        rc = _client().run_with_lease(
            name=run_name,
            command=cmd_list,
            source=source,
            priority=priority.lower(),
            memory_gb=memory_gb,
            gpu=gpu,
            target=target.lower(),
            colab_gpu=colab_gpu.upper() if colab_gpu else None,
            est_minutes=est_minutes,
            deadline=deadline,
            deferrable=deferrable,
            notes=notes,
            on_queued=lambda m: click.echo(f"[shed] {m.get('message')}", err=True),
            on_granted=lambda m: click.echo(f"[shed] {m.get('message')}", err=True),
        )
    except ShedClientError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)
    sys.exit(rc)


@main.command(context_settings={"ignore_unknown_options": True})
@click.option("--name", "-n", required=True, help="Descriptive job name")
@click.option("--mem", "-m", "memory_gb", type=float, default=6.0, show_default=True)
@click.option("--est", "-e", "est_minutes", default="30m", show_default=True)
@click.option("--priority", "-p", type=click.Choice(["urgent", "high", "normal", "low"], case_sensitive=False), default="normal", show_default=True)
@click.option("--deadline", "-d", default="tonight", show_default=True, help="e.g. tonight, tomorrow, +3h, 07:00, none")
@click.option("--not-before", default=None, help="Do not run before this time (e.g. 22:00)")
@click.option("--gpu/--no-gpu", default=False)
@click.option("--target", "-t", type=click.Choice(["local", "colab", "auto"], case_sensitive=False), default="local", show_default=True, help="Compute device: local, colab, or auto spillover")
@click.option("--colab-gpu", type=click.Choice(["T4", "L4", "G4", "A100", "H100"], case_sensitive=False), default=None, help="Colab GPU tier (default T4 when --gpu)")
@click.option("--source", "-s", default="cli", show_default=True)
@click.option("--deferrable/--no-deferrable", default=None, help="Defaults to true for low priority")
@click.option("--migratable/--no-migratable", default=False, show_default=True, help="Allow safe stop-and-restart relocation between local and Colab (checkpoint-safe scripts)")
@click.option("--cwd", default=None, help="Working directory (defaults to current dir)")
@click.option("--notes", default="")
@click.option("--json", "as_json", is_flag=True)
@click.argument("command", nargs=-1, required=True, type=click.UNPROCESSED)
def submit(
    name: str,
    memory_gb: float,
    est_minutes: str,
    priority: str,
    deadline: str | None,
    not_before: str | None,
    gpu: bool,
    target: str,
    colab_gpu: str | None,
    source: str,
    deferrable: bool | None,
    migratable: bool,
    cwd: str | None,
    notes: str,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Submit a fire-and-forget overnight/background job managed by the shed daemon.

    Low-priority deferrable jobs automatically get pushed to tomorrow night if tonight is full.
    """
    cmd_str = command[0] if len(command) == 1 else shlex.join(command)
    res = _client().submit(
        name=name,
        command=cmd_str,
        cwd=cwd or os.getcwd(),
        source=source,
        priority=priority.lower(),
        memory_gb=memory_gb,
        gpu=gpu,
        target=target.lower(),
        colab_gpu=colab_gpu.upper() if colab_gpu else None,
        est_minutes=est_minutes,
        deadline=deadline,
        not_before=not_before,
        deferrable=deferrable,
        migratable=migratable,
        notes=notes,
    )
    if as_json:
        click.echo(json.dumps(res, indent=2))
        return
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    j = res["job"]
    entry = res.get("entry")
    msg = f"Scheduled job {j['id']} ({j['name']}) [{j['status'].upper()}]"
    if entry:
        msg += f" · rank #{entry['rank']} · {entry['score_reason']}"
    click.echo(msg)


@main.command()
@click.argument("job_id")
@click.option("--reason", default="cancelled via cli")
def cancel(job_id: str, reason: str) -> None:
    """Cancel a queued/deferred job or terminate a running job."""
    res = _client().cancel(job_id, reason=reason)
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    click.echo(f"Cancelled {res['job']['id']} ({res['job']['name']}).")


@main.command()
@click.argument("job_id")
@click.argument("priority", type=click.Choice(["urgent", "high", "normal", "low", "up", "down"], case_sensitive=False))
def bump(job_id: str, priority: str) -> None:
    """Change a job's priority (urgent/high/normal/low/up/down)."""
    res = _client().update(job_id, priority=priority.lower())
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    j = res["job"]
    click.echo(f"Updated {j['id']} priority → {j['priority'].upper()}")


@main.command("deadline")
@click.argument("job_id")
@click.argument("spec")
def set_deadline(job_id: str, spec: str) -> None:
    """Update a job's finish-by deadline (e.g. tonight, +2h, 07:00, none)."""
    res = _client().update(job_id, deadline=spec)
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    j = res["job"]
    click.echo(f"Updated {j['id']} deadline → {j.get('deadline') or 'none'}")


@main.command()
@click.argument("target_or_job_id")
@click.argument("maybe_target", required=False)
@click.option("--force", is_flag=True, help="Force stop-and-restart of non-migratable job or reassign detached lease")
@click.option("--reason", default="", help="Reason for moving (shown to owning session)")
@click.option("--json", "as_json", is_flag=True)
def move(
    target_or_job_id: str,
    maybe_target: str | None,
    force: bool,
    reason: str,
    as_json: bool,
) -> None:
    """Move a job/lease between local Mac and Google Colab.

    Examples:
      shed move sh-abc123 local          # move specific job off Colab to Mac
      shed move sh-abc123 colab --force  # move specific job to Colab
      shed move local                    # auto-pick a flexible job on Colab and move it to Mac
      shed move colab                    # auto-pick a flexible job on Mac and move it to Colab
    """
    if maybe_target is None:
        if target_or_job_id.lower() not in {"local", "colab"}:
            click.echo(
                "Usage: shed move [JOB_ID] <local|colab> (e.g. `shed move local` or `shed move sh-abc123 local`)",
                err=True,
            )
            sys.exit(2)
        job_id = None
        target = target_or_job_id.lower()
    else:
        job_id = target_or_job_id
        target = maybe_target.lower()
        if target not in {"local", "colab"}:
            click.echo("Target must be 'local' or 'colab'.", err=True)
            sys.exit(2)

    res = _client().move(job_id, target=target, force=force, reason=reason)
    if as_json:
        click.echo(json.dumps(res, indent=2))
        if not res.get("ok"):
            sys.exit(1)
        return
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    click.echo(res.get("message") or f"Moved {res['job']['id']} → {target}.")


@main.command()
@click.argument("job_id")
def defer(job_id: str) -> None:
    """Push a queued job to tomorrow night's window."""
    res = _client().defer(job_id)
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    j = res["job"]
    click.echo(f"Deferred {j['id']} ({j['name']}) → not before {j.get('not_before')}")


@main.command()
@click.argument("job_id")
def undefer(job_id: str) -> None:
    """Pull a deferred job back into tonight's active queue."""
    res = _client().undefer(job_id)
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    j = res["job"]
    click.echo(f"Woke {j['id']} ({j['name']}) → status={j['status']}")


@main.command()
def pause() -> None:
    """Pause dispatching new jobs (active runs keep running)."""
    _client().pause()
    click.echo("shed paused.")


@main.command()
def resume() -> None:
    """Resume dispatching queued jobs."""
    _client().resume()
    click.echo("shed resumed.")


@main.command()
@click.argument("job_id")
@click.option("--tail", default=100, show_default=True)
def logs(job_id: str, tail: int) -> None:
    """Show captured output logs for a submitted job."""
    res = _client().logs(job_id, tail=tail)
    if not res.get("ok"):
        click.echo(f"error: {res.get('error')}", err=True)
        sys.exit(1)
    out = res.get("logs", "")
    click.echo(out if out else "(no logs recorded for this item)")


@main.command()
@click.option("--reserve-gb", type=float, default=None, help="RAM reserved for macOS/headroom in GB")
@click.option("--gpu-slots", type=int, default=None, help="Concurrent GPU/local-model slots")
@click.option("--min-free-pct", type=int, default=None, help="Min macOS memory_pressure free % to dispatch")
@click.option("--night-start", default=None, help="Overnight window start (HH:MM, e.g. 22:00)")
@click.option("--night-end", default=None, help="Overnight window end (HH:MM, e.g. 07:00)")
@click.option("--auto-defer/--no-auto-defer", default=None, help="Auto-defer overflowing low-priority jobs")
@click.option("--max-cutin-min", type=float, default=None, help="Max total minutes shorter jobs can cut ahead of a waiting job")
@click.option("--colab/--no-colab", "colab_enabled", default=None, help="Enable or disable Google Colab second device pool")
@click.option("--colab-slots", type=int, default=None, help="Max concurrent Google Colab runtimes")
@click.option("--colab-gpu", type=click.Choice(["T4", "L4", "G4", "A100", "H100"], case_sensitive=False), default=None, help="Default Colab GPU tier")
@click.option("--prefer-colab-gpu/--no-prefer-colab-gpu", default=None, help="Prioritize Google Colab GPU over local Mac for --target auto GPU jobs")
def config(
    reserve_gb: float | None,
    gpu_slots: int | None,
    min_free_pct: int | None,
    night_start: str | None,
    night_end: str | None,
    auto_defer: bool | None,
    max_cutin_min: float | None,
    colab_enabled: bool | None,
    colab_slots: int | None,
    colab_gpu: str | None,
    prefer_colab_gpu: bool | None,
) -> None:
    """View or update shed resource budgets and night window."""
    updates = {}
    if reserve_gb is not None:
        updates["reserve_memory_gb"] = reserve_gb
    if gpu_slots is not None:
        updates["gpu_slots"] = gpu_slots
    if min_free_pct is not None:
        updates["min_free_memory_pct"] = min_free_pct
    if night_start is not None:
        updates["night_window_start"] = night_start
    if night_end is not None:
        updates["night_window_end"] = night_end
    if auto_defer is not None:
        updates["auto_defer_low_priority"] = auto_defer
    if max_cutin_min is not None:
        updates["max_short_cutin_minutes"] = max(0.0, max_cutin_min)
    if colab_enabled is not None:
        updates["colab_enabled"] = colab_enabled
    if colab_slots is not None:
        updates["colab_slots"] = max(0, colab_slots)
    if colab_gpu is not None:
        updates["colab_default_gpu"] = colab_gpu.upper()
    if prefer_colab_gpu is not None:
        updates["colab_prefer_for_gpu"] = prefer_colab_gpu

    res = _client().config(updates=updates)
    click.echo(json.dumps(res["config"], indent=2))


@main.group()
def daemon() -> None:
    """Manage the background shed daemon and macOS LaunchAgent."""


@daemon.command("start")
def daemon_start() -> None:
    ensure_daemon_running()
    click.echo(f"shed daemon running (pid {daemon_pid()}).")


@daemon.command("stop")
def daemon_stop() -> None:
    c = _client(auto_start=False)
    if not c.ping():
        click.echo("shed daemon is not running.")
        return
    c.shutdown()
    click.echo("shed daemon stopped.")


@daemon.command("status")
def daemon_status() -> None:
    c = _client(auto_start=False)
    if c.ping():
        click.echo(f"shed daemon is RUNNING (pid {daemon_pid()}, home {get_shed_home()}).")
    else:
        click.echo(f"shed daemon is STOPPED (home {get_shed_home()}).")


@daemon.command("run")
def daemon_run() -> None:
    """Run the shed daemon in the foreground."""
    from shed.daemon import run_daemon_foreground

    run_daemon_foreground()


@daemon.command("install")
def daemon_install() -> None:
    """Install a macOS LaunchAgent so shed starts automatically on login."""
    path = install_launch_agent()
    click.echo(f"Installed LaunchAgent: {path}")


@daemon.command("uninstall")
def daemon_uninstall() -> None:
    """Remove the macOS LaunchAgent."""
    removed = uninstall_launch_agent()
    click.echo("Uninstalled LaunchAgent." if removed else "LaunchAgent was not installed.")


@main.command()
def mcp() -> None:
    """Run the shed stdio MCP server (for Antigravity & Claude Code)."""
    from shed.mcp_server import run_mcp_server

    run_mcp_server()


@main.command("setup-agents")
@click.option("--install-skill", is_flag=True, help="Write ~/.agents/skills/shed/SKILL.md for Antigravity & Claude Code")
def setup_agents(install_skill: bool) -> None:
    """Show MCP config snippets and optionally install the shed agent skill."""
    from shed.agent_setup import AGENT_SKILL_MD, print_setup_instructions, write_agent_skill

    if install_skill:
        p = write_agent_skill()
        click.echo(f"Installed agent skill: {p}")
    print_setup_instructions()
