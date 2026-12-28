# shed

Local resource scheduler, crash-safe lease broker, overnight job runner, MCP server, and live terminal dashboard for coordinating concurrent **Antigravity** and **Claude Code** sessions on macOS.

> **Platform note:** `shed` is macOS-first (`launchd`, `memory_pressure`, `osascript`) and auto-detects your Mac's total RAM on first launch. Optional Google Colab GPU offloading requires [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) and can be enabled with `shed config --colab`.

## What It Does
- **Smart Scheduling Algorithm:** Priority-tiered (`urgent` > `high` > `normal` > `low`), **EDF + deadline-safe Shortest-Job-First** (shorter same-priority jobs cut ahead only when all deadlines stay met), **interval-based memory bin-packing & deadline-safe parallel backfilling** (uses idle RAM/GPU without breaking deadlines), and a **bounded cut-in cap** (`max_short_cutin_minutes`, default `20m`) so long jobs never starve.
- **Multi-Device Compute (`local` + optional Google `colab`):** Schedule jobs across your local Mac (auto-detected schedulable RAM + `1` local GPU slot) and optional remote **Google Colab** VMs (`--target colab | auto`, `--colab-gpu T4`) once enabled with `shed config --colab` (requires `uv tool install google-colab-cli`). Colab runs use **0 local RAM / 0 local GPU** so they run in parallel with Mac workloads. `--target auto --gpu` **prioritizes Google Colab GPU first** (spilling to Mac when Colab is busy, and automatically yielding the T4 or Mac when a pinned job strictly needs that device). Checkpoint-safe `--migratable` jobs can also stop and restart across devices automatically, and live sessions can coordinate swaps with `shed move` / `shed_move_job`. If Colab is down or unavailable, `shed` returns the exact Colab error directly to the caller.
- **Two Modes in One:**
  1. **Active Session Leases (`shed run`, `shed acquire`, MCP):** Concurrent Antigravity & Claude Code sessions lobby for a turn, get told *"GRANTED: You have system resources, go ahead"*, and automatically wake the next session on release (or crash!).
  2. **Overnight / Deferrable Jobs (`shed submit`, MCP):** Fire-and-forget commands managed by the background daemon (`shlex.join` preserves quotes/pipes/spaces). If tonight's window (`22:00 → 07:00`) is full, `low`-priority deferrable jobs are automatically pushed to tomorrow night.
- **Live Terminal Dashboard (`shed` / `shed dash`):** Real-time RAM/GPU/macOS `memory_pressure` gauges, active runs, ordered queue with scores & ETAs, log viewer, and interactive hotkeys.
- **Crash-Safe & Restart-Resilient Daemon:** Adopts live running job PIDs across daemon restarts, auto-reaps crashed leases, and stores state/logs in `~/.local/share/shed/` (overridable via `SHED_HOME`).

## Install / Update

Install non-editably so other projects' macOS sandboxes can import `shed`:

```bash
uv tool install --force --python 3.13 .
```

## Quick Start

```bash
# Open the live terminal dashboard (auto-starts the daemon if needed)
shed

# Quick snapshot in any terminal
shed status

# Wrap a heavy command with a crash-safe lease
shed run -n "mlx-embed" -m 12 -e 20m -p high -d tonight --gpu -- python embed.py

# Acquire / release manually (or let Antigravity / Claude Code do it via MCP)
shed acquire -n "local-eval" -m 10 -e 15m -p normal -d tonight --gpu --source claude-code
shed release <job-id>

# Submit an overnight job (low priority auto-defers to tomorrow night if tonight is full)
shed submit -n "nightly-scrape" -m 6 -e 1h -p low -d tonight --deferrable -- python scrape.py

# Submit a Google Colab GPU job (runs completely in parallel with local Mac jobs!)
shed submit -n "colab-train" -e 20m --gpu --target colab --colab-gpu T4 -- python train.py

# Portable checkpoint-safe GPU job: auto-moves between Colab & Mac if a pinned job needs that device
shed submit -n "eval-sweep" -m 10 -e 30m --gpu --target auto --migratable -- python eval.py

# Move a flexible job between Colab T4 and local Mac (omit JOB_ID to auto-pick)
shed move local                    # free Colab T4 by moving a flexible job to Mac
shed move colab                    # free Mac by moving a flexible job to Colab T4
shed move <job-id> local --force   # force stop-and-restart or transfer a detached lease

# View logs, reprioritize, defer, or configure budgets
shed logs <job-id>
shed bump <job-id> high
shed defer <job-id>
shed config --max-cutin-min 20 --colab-slots 1 --colab-gpu T4
```

## Dashboard Hotkeys
| Key | Action |
|---|---|
| `a` | Add / schedule a new Lease or Overnight Job |
| `u` / `d` | Bump selected item's priority Up / Down |
| `m` | Move selected item between local Mac and Google Colab |
| `n` | Defer selected item to tomorrow night (or wake it back up) |
| `k` | Release active lease or cancel queued/running job |
| `p` | Pause / resume dispatching new runs |
| `l` | Inspect full metadata & captured logs |
| `h` | Toggle recent history panel |
| `r` | Refresh now |
| `q` | Quit dashboard (background daemon keeps running) |

## Agent Integration (Antigravity & Claude Code)

`shed mcp` exposes 10 stdio MCP tools: `shed_status`, `shed_acquire_lease`, `shed_wait_lease`, `shed_release_lease`, `shed_heartbeat`, `shed_submit_job`, `shed_move_job`, `shed_update_job`, `shed_defer_job`, and `shed_cancel_job`.

### 1. Install Skill & LaunchAgent
```bash
# Writes ~/.agents/skills/shed/SKILL.md and symlinks ~/.claude/skills/shed
shed setup-agents --install-skill

# Install macOS LaunchAgent (~/Library/LaunchAgents/com.shed.daemon.plist)
shed daemon install
```

### 2. Claude Code (User-Wide)
```bash
claude mcp add -s user shed "$(which shed)" mcp
```

### 3. Antigravity (`~/.gemini/config/mcp_config.json`)
Use the full path printed by `which shed` (typically `~/.local/bin/shed`):
```json
{
  "mcpServers": {
    "shed": {
      "command": "/path/to/.local/bin/shed",
      "args": ["mcp"]
    }
  }
}
```

## Development & Tests

```bash
uv sync --python 3.13 --extra dev
.venv/bin/pytest -v
```
