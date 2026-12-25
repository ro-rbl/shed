"""Stdio MCP server exposing shed resource leases & overnight scheduling to Antigravity and Claude Code."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from shed.client import ShedClient

INSTRUCTIONS = """\
shed coordinates heavy compute across two device pools — Google Colab cloud GPUs (prioritized
for portable GPU workloads via `google-colab-cli`) and your local Mac (RAM + Apple Silicon GPU) —
for concurrent Antigravity and Claude Code sessions so jobs finish faster without memory thrashing.

Workflow for heavy work in an active session:
1. Call `shed_acquire_lease` with realistic `memory_gb`, `est_minutes`, `priority`, `deadline`, `gpu`,
   and `target` ('auto' for portable Python/GPU jobs so Colab GPU is prioritized first, 'colab' for
   Colab-only, or 'local' for Mac-only tools like MLX/Xcode).
2. If Colab is down or unavailable, `shed` returns `ok=false`, `event='colab_error'`, and the exact
   `colab_error` message directly so you can report it or explicitly retry with `target='local'`.
3. If status is `granted`, check `assigned_target` ('colab' or 'local') and proceed. Always call `shed_release_lease(job_id)` when finished!
4. If status is `waiting`, call `shed_wait_lease(job_id)` until granted — your spot in line is preserved.
5. For overnight / batch / Colab jobs, call `shed_submit_job` with a runnable command (`target='auto'` or `'colab'`).
"""


def create_mcp_server(home: Path | None = None, auto_start: bool = True) -> MCPServer:
    server = MCPServer(
        name="shed",
        title="shed Resource Scheduler",
        instructions=INSTRUCTIONS,
    )

    def _client() -> ShedClient:
        return ShedClient(home=home, auto_start=auto_start)

    @server.tool()
    def shed_status() -> str:
        """Inspect current system RAM/GPU usage, active runs, and the ordered queue with ETAs."""
        data = _client().status()
        snap = data["snapshot"]
        summary = {
            "paused": snap["paused"],
            "os_memory_blocked": data.get("os_memory_blocked", False),
            "ram_reserved_gb": snap["reserved_memory_gb"],
            "ram_schedulable_gb": snap["schedulable_memory_gb"],
            "ram_total_gb": snap["total_memory_gb"],
            "os_memory_free_pct": snap["memory_free_pct"],
            "memory_pressure": snap["memory_pressure_level"],
            "gpu_slots_used": snap["gpu_slots_used"],
            "gpu_slots_total": snap["gpu_slots_total"],
            "colab_enabled": snap.get("colab_enabled", False),
            "colab_slots_used": snap.get("colab_slots_used", 0),
            "colab_slots_total": snap.get("colab_slots_total", 0),
            "colab_default_gpu": snap.get("colab_default_gpu", "T4"),
            "running": [
                {
                    "id": j["id"],
                    "name": j["name"],
                    "source": j["source"],
                    "mode": j["mode"],
                    "target": j.get("target", "local"),
                    "assigned_target": j.get("assigned_target") or "local",
                    "colab_gpu": j.get("colab_gpu"),
                    "priority": j["priority"],
                    "memory_gb": j["memory_gb"],
                    "gpu": j["gpu"],
                    "est_minutes": j["est_minutes"],
                    "deadline": j["deadline"],
                }
                for j in data["running"]
            ],
            "queue": [
                {
                    "rank": e["rank"],
                    "id": e["job"]["id"],
                    "name": e["job"]["name"],
                    "source": e["job"]["source"],
                    "mode": e["job"]["mode"],
                    "target": e["job"].get("target", "local"),
                    "planned_target": e.get("planned_target", "local"),
                    "colab_gpu": e["job"].get("colab_gpu"),
                    "priority": e["job"]["priority"],
                    "memory_gb": e["job"]["memory_gb"],
                    "gpu": e["job"]["gpu"],
                    "est_minutes": e["job"]["est_minutes"],
                    "deadline": e["job"]["deadline"],
                    "eta_start": e["eta_start"],
                    "eta_finish": e["eta_finish"],
                    "deadline_status": e["deadline_status"],
                    "score": e["score"],
                    "score_reason": e["score_reason"],
                }
                for e in data["queue"]
            ],
            "recent_failures": [
                {
                    "id": j["id"],
                    "name": j["name"],
                    "target": j.get("target", "local"),
                    "assigned_target": j.get("assigned_target") or "local",
                    "status": j["status"],
                    "status_reason": j.get("status_reason", ""),
                    "finished_at": j.get("finished_at"),
                }
                for j in data.get("history", [])[:10]
                if j.get("status") == "failed"
            ],
        }
        return json.dumps(summary, indent=2)

    @server.tool()
    def shed_acquire_lease(
        name: str,
        memory_gb: float = 6.0,
        est_minutes: float = 15.0,
        priority: str = "normal",
        deadline: str | None = None,
        gpu: bool = False,
        target: str = "local",
        colab_gpu: str | None = None,
        source: str = "agent",
        deferrable: bool | None = None,
        wait_seconds: float = 30.0,
        notes: str = "",
    ) -> str:
        """Lobby for a resource slot in shed for an active agent session.

        Args:
            name: Short descriptive name for this run (e.g. 'ollama-eval', 'xcode-build').
            memory_gb: Estimated local RAM required in GB (ignored on Colab).
            est_minutes: Estimated runtime in minutes.
            priority: One of 'urgent', 'high', 'normal', 'low'.
            deadline: Finish-by target such as 'tonight', 'tomorrow', '+2h', '07:00', or None.
            gpu: Set True if running a local LLM, MLX, Ollama, CUDA, or heavy GPU job.
            target: Compute pool: 'local' (Mac), 'colab' (Google Colab VM), or 'auto' (spillover).
            colab_gpu: Optional Colab GPU tier ('T4', 'L4', 'G4', 'A100', 'H100'; defaults to 'T4' when gpu=True).
            source: Caller identifier ('antigravity' or 'claude-code').
            deferrable: Whether low-priority work may be pushed to another night if tonight is full.
            wait_seconds: How long to wait in this tool call before returning queue status (default 30s).
            notes: Optional notes visible in the dashboard.
        """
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
            wait_seconds=wait_seconds,
            notes=notes,
        )
        return json.dumps(res, indent=2)

    @server.tool()
    def shed_wait_lease(job_id: str, wait_seconds: float = 45.0) -> str:
        """Continue waiting for an already-queued lease ID until granted or timeout."""
        res = _client().wait_for_lease(job_id, wait_seconds=wait_seconds)
        return json.dumps(res, indent=2)

    @server.tool()
    def shed_release_lease(
        job_id: str,
        status: str = "completed",
        reason: str = "released by agent",
    ) -> str:
        """Release a held resource lease so the next waiting agent immediately gets resources."""
        res = _client().release(job_id, status=status, reason=reason)
        return json.dumps(res, indent=2)

    @server.tool()
    def shed_submit_job(
        name: str,
        command: str,
        cwd: str | None = None,
        memory_gb: float = 6.0,
        est_minutes: float = 30.0,
        priority: str = "normal",
        deadline: str | None = "tonight",
        gpu: bool = False,
        target: str = "local",
        colab_gpu: str | None = None,
        source: str = "agent",
        deferrable: bool | None = None,
        not_before: str | None = None,
        notes: str = "",
    ) -> str:
        """Submit a daemon-managed job on local Mac or Google Colab (`target='local'|'colab'|'auto'`)."""
        res = _client().submit(
            name=name,
            command=command,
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
            notes=notes,
        )
        return json.dumps(res, indent=2)

    @server.tool()
    def shed_update_job(
        job_id: str,
        priority: str | None = None,
        deadline: str | None = None,
        deferrable: bool | None = None,
        target: str | None = None,
        colab_gpu: str | None = None,
    ) -> str:
        """Update priority, deadline, target ('local'/'colab'/'auto'), or colab_gpu of a queued job."""
        fields: dict[str, Any] = {}
        if priority is not None:
            fields["priority"] = priority
        if deadline is not None:
            fields["deadline"] = deadline
        if deferrable is not None:
            fields["deferrable"] = deferrable
        if target is not None:
            fields["target"] = target.lower()
        if colab_gpu is not None:
            fields["colab_gpu"] = colab_gpu.upper()
        res = _client().update(job_id, **fields)
        return json.dumps(res, indent=2)

    @server.tool()
    def shed_defer_job(job_id: str) -> str:
        """Defer a queued job to tomorrow night's overnight window."""
        return json.dumps(_client().defer(job_id), indent=2)

    @server.tool()
    def shed_cancel_job(job_id: str, reason: str = "cancelled by agent") -> str:
        """Cancel a queued/deferred job or terminate a running job."""
        return json.dumps(_client().cancel(job_id, reason=reason), indent=2)

    return server


def run_mcp_server(home: Path | None = None) -> None:
    server = create_mcp_server(home=home)
    server.run(transport="stdio")
