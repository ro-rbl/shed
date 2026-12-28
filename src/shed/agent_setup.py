"""Agent skill & MCP integration helpers for Antigravity and Claude Code."""

from __future__ import annotations

import shutil
from pathlib import Path

import click

AGENT_SKILL_MD = """\
---
name: shed
description: Coordinate heavy local compute (local models, builds, tests, scraping, training) using the `shed` resource scheduler so concurrent Antigravity and Claude Code sessions take turns cleanly instead of thrashing RAM/GPU. Activate whenever the user says "allocate a time in shed", "queue this in shed", "finish tonight", or before running heavy local models / memory-intensive commands.
---

# Using `shed` for Resource Coordination

`shed` is a local resource scheduler & queue daemon running on this Mac. It balances **priority**, **estimated runtime**, **memory allocation (GB)**, and **finish-by deadline** across all Antigravity and Claude Code sessions.

## Mode 1 — Active Session Lease (Wait for Your Turn, Then Run)
Use this when the user wants you to run heavy work in this live session (or wrap a single heavy command):

- **Single command (safest, auto-releases even on crash):**
  ```bash
  shed run -n "<short-name>" -m <GB> -e <est, e.g. 20m> -p <urgent|high|normal|low> -d <tonight|+2h|none> --source <antigravity|claude-code> [--gpu] -- <command...>
  ```
- **Multi-step work in this session (via CLI or MCP tools):**
  1. Request a lease with `shed_acquire_lease` (MCP) or:
     ```bash
     shed acquire -n "<short-name>" -m <GB> -e <est> -p <priority> -d <deadline> --source <antigravity|claude-code> [--gpu]
     ```
     *(In Antigravity, if the command waits in queue, let it run in the background — it exits 0 with `"GRANTED: You have system resources, go ahead."` the instant it is your turn.)*
  2. Do the heavy work.
  3. **Always release when finished** via `shed_release_lease(job_id)` or `shed release <job_id>` so the next waiting session starts immediately!

## Mode 2 — Overnight / Deferrable / Cloud GPU Job
Use this when the user asks to schedule work for tonight, offload Python/CUDA work to Google Colab, or spill over when the Mac is busy:

```bash
shed submit -n "<short-name>" -m <GB> -e <est> -p <low|normal|high> -d tonight --source <antigravity|claude-code> [--gpu] [--target local|colab|auto] [--colab-gpu T4] [--deferrable] -- <command...>
```
Or call the MCP tool `shed_submit_job` (`target="local" | "colab" | "auto"`).

## Device Pools (`--target`)
- **`colab`**: Google Colab cloud VM via `google-colab-cli` (`T4` 14.6 GB VRAM default when `--gpu`, or CPU when `--no-gpu`). Uses **0 local RAM / 0 local GPU** so it runs completely in parallel with Mac workloads.
- **`auto`**: Portable Python/GPU jobs — **prioritizes Google Colab GPU first** when `--gpu` is set (spilling over to local Mac only when Colab is already busy with another job, and automatically yielding the T4 or Mac if a pinned job behind it strictly needs that device). If Colab is down, unauthenticated, or rejects the GPU, `shed` reports the exact `colab_error` directly back to the caller instead of hiding it.
- **`local`** (default): Your local Mac (auto-detected schedulable RAM + `1` local GPU slot by default). Best for Mac-only builds, tests, MLX, Ollama, and quick local tasks.

## Moving Jobs Between Colab T4 and Local Mac
- **Queued jobs:** `shed` automatically matches flexible (`--target auto`) jobs onto whichever device is not strictly needed by a pinned (`colab` or `local`) job in the queue.
- **Checkpoint-safe background jobs (`--migratable`):** Pass `--migratable` to `shed submit --target auto` (or `migratable=True` in `shed_submit_job`) so `shed` can gracefully stop (`SIGTERM`) and restart it on the opposite device whenever a pinned job needs the T4 or Mac.
- **Session-to-session relocation:** Call `shed_move_job(target="local"|"colab", job_id=None)` (or `shed move [JOB_ID] <local|colab>`) to move a flexible job off the device you need. Running live leases receive a `relocate_requested_target` signal visible in `shed_status` / `shed_heartbeat` and can accept the transfer with `shed_move_job(..., force=True)`.

## Quick Reference for Estimating Resources (Example 24 GB Mac)
- Light build / test suite: `-m 3 -e 10m` (`--no-gpu`)
- Heavy build / Xcode / Docker / large pytest: `-m 6 -e 20m`
- Small local LLM (7B–8B quantized, Ollama/MLX): `-m 8 -e 15m --gpu`
- Medium local LLM (14B–32B quantized) / fine-tuning / image gen: `-m 14 -e 45m --gpu`
"""


def write_agent_skill() -> Path:
    dest = Path.home() / ".agents" / "skills" / "shed" / "SKILL.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(AGENT_SKILL_MD)

    claude_skills = Path.home() / ".claude" / "skills"
    if claude_skills.is_dir():
        link = claude_skills / "shed"
        if not link.exists() and not link.is_symlink():
            link.symlink_to(dest.parent)
    return dest


def print_setup_instructions() -> None:
    shed_bin = shutil.which("shed") or "shed"
    click.echo("\n=== Claude Code MCP Setup (User-Wide) ===")
    click.echo(f"  claude mcp add -s user shed {shed_bin} mcp")
    click.echo("  ln -s ~/.agents/skills/shed ~/.claude/skills/shed")
    click.echo("\n=== Antigravity MCP Config (~/.gemini/config/mcp_config.json) ===")
    click.echo(
        f"""  {{
    "mcpServers": {{
      "shed": {{
        "command": "{shed_bin}",
        "args": ["mcp"]
      }}
    }}
  }}"""
    )
    click.echo("\n=== Auto-Start Daemon on Login (macOS LaunchAgent) ===")
    click.echo("  shed daemon install")
    click.echo("\n=== Live Terminal Dashboard ===")
    click.echo("  shed")
