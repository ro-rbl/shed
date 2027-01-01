# shed

**Local RAM/GPU scheduler, lease broker, and Colab offloader for macOS AI agent sessions.**

`shed` keeps concurrent **Antigravity** and **Claude Code** sessions from thrashing your Mac's RAM and GPU. Agents take turns via crash-safe leases, heavy overnight commands queue cleanly in the background, and optional Google Colab GPU jobs run completely in parallel.

## Why shed?

- **Smart scheduling without starvation** — Priority tiers (`urgent` → `low`) with deadline-safe Shortest-Job-First, memory bin-packing, parallel backfilling, and a bounded cut-in cap (`20m` default).
- **Mac + Google Colab GPUs** — Offload GPU jobs to Colab (`--target colab | auto`) using 0 local RAM/GPU once enabled via `shed config --colab`. Checkpoint-safe `--migratable` jobs move between Colab and Mac automatically.
- **Active leases + overnight jobs** — Coordinate interactive agent sessions (`shed run`, `shed acquire`, MCP) alongside fire-and-forget background runs (`shed submit`) that auto-defer `low`-priority work when tonight's `22:00–07:00` window is full.
- **Crash-safe daemon & live TUI** — Adopts live PIDs across restarts, auto-reaps crashed leases, and gives you a live terminal dashboard (`shed`) showing RAM, GPU, `memory_pressure`, and queue ETAs.

## Installation

Requires macOS and Python 3.13 (`uv`). Optional Colab offloading requires `uv tool install google-colab-cli`.

```bash
uv tool install --force --python 3.13 .
```

## Quick Start

```bash
# Open the live dashboard (auto-starts the daemon)
shed

# Check current RAM, GPU, and queue
shed status

# Run a heavy command under a crash-safe lease
shed run -n "mlx-embed" -m 12 -e 20m -p high -d tonight --gpu -- python embed.py

# Queue a background overnight job
shed submit -n "nightly-scrape" -m 6 -e 1h -p low -d tonight --deferrable -- python scrape.py

# Offload a GPU job to Google Colab (runs in parallel with local Mac jobs)
shed submit -n "colab-train" -e 20m --gpu --target colab --colab-gpu T4 -- python train.py
```

## Agent Integration (MCP)

`shed mcp` exposes 10 stdio MCP tools (`shed_status`, `shed_acquire_lease`, `shed_wait_lease`, `shed_release_lease`, `shed_heartbeat`, `shed_submit_job`, `shed_move_job`, `shed_update_job`, `shed_defer_job`, `shed_cancel_job`).

```bash
# Install agent skill and macOS LaunchAgent
shed setup-agents --install-skill
shed daemon install

# Add to Claude Code (user-wide)
claude mcp add -s user shed "$(which shed)" mcp
```

<details>
<summary><strong>Antigravity MCP config</strong></summary>

Add the full path from `which shed` (typically `~/.local/bin/shed`) to `~/.gemini/config/mcp_config.json`:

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

</details>

<details>
<summary><strong>More CLI commands, dashboard hotkeys & development</strong></summary>

**Manual leases & job control:**
```bash
shed acquire -n "local-eval" -m 10 -e 15m -p normal -d tonight --gpu --source claude-code
shed release <job-id>
shed move local                         # move a flexible job off Colab T4 to Mac
shed move colab                         # move a flexible job off Mac to Colab T4
shed move <job-id> local --force        # force stop-and-restart or transfer lease
shed logs <job-id>
shed bump <job-id> high
shed defer <job-id>
shed config --max-cutin-min 20 --colab-slots 1 --colab-gpu T4
```

**Dashboard hotkeys:** `a` add · `u`/`d` priority up/down · `m` move Mac↔Colab · `n` defer/wake · `k` cancel/release · `p` pause/resume · `l` logs · `h` history · `r` refresh · `q` quit (daemon keeps running).

State and logs live in `~/.local/share/shed/` (override with `SHED_HOME`).

**Tests:**
```bash
uv sync --python 3.13 --extra dev
.venv/bin/pytest -v
```

</details>

## License

[MIT](LICENSE)
