"""Tests for the Textual dashboard, MCP server tools, and CLI commands."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest
from click.testing import CliRunner

from shed.cli import main as cli_main
from shed.client import ShedClient
from shed.config import ShedConfig
from shed.daemon import ShedDaemon
from shed.mcp_server import create_mcp_server
from shed.tui import ShedDashboard


@pytest.fixture
def live_daemon(tmp_path_factory):
    home = tmp_path_factory.mktemp("s")
    cfg = ShedConfig(
        total_memory_gb=24.0,
        reserve_memory_gb=6.0,
        gpu_slots=1,
        min_free_memory_pct=0,
        tick_interval_seconds=0.2,
        notify_on_complete=False,
    )
    daemon = ShedDaemon(home=home, config=cfg, use_macos_pressure=False)
    ready = threading.Event()
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}

    def runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder["loop"] = loop

        async def main():
            await daemon.start()
            ready.set()
            await daemon._stop_event.wait()
            await daemon.stop()

        loop.run_until_complete(main())
        loop.close()

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)
    yield home, daemon
    loop_holder["loop"].call_soon_threadsafe(daemon.request_stop)
    t.join(timeout=5.0)


@pytest.mark.asyncio
async def test_tui_dashboard_renders_and_handles_hotkeys(live_daemon):
    home, _ = live_daemon
    client = ShedClient(home=home, auto_start=False)

    # Seed one running GPU lease and one queued GPU lease
    r1 = client.acquire_nonblocking_or_wait(
        name="active-mlx",
        source="antigravity",
        priority="high",
        memory_gb=12.0,
        gpu=True,
        est_minutes=30.0,
        deadline="tonight",
        wait_seconds=2.0,
    )
    assert r1["event"] == "granted"
    r2 = client.acquire_nonblocking_or_wait(
        name="queued-claude",
        source="claude-code",
        priority="low",
        memory_gb=10.0,
        gpu=True,
        est_minutes=45.0,
        deadline="tonight",
        wait_seconds=0.0,
    )
    assert r2["event"] == "queued"

    app = ShedDashboard(home=home, auto_start=False)
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause(0.5)
        rt = app.query_one("#running-table")
        qt = app.query_one("#queue-table")
        assert rt.row_count == 1
        assert qt.row_count == 1

        # Press 'p' to pause scheduler, verify state updates
        await pilot.press("p")
        await pilot.pause(0.3)
        assert client.status()["snapshot"]["paused"] is True

        # Press 'p' again to resume
        await pilot.press("p")
        await pilot.pause(0.3)
        assert client.status()["snapshot"]["paused"] is False

    client.release(all_leases=True)


@pytest.mark.asyncio
async def test_mcp_server_tools_end_to_end(live_daemon):
    home, _ = live_daemon
    server = create_mcp_server(home=home, auto_start=False)

    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert {
        "shed_status",
        "shed_acquire_lease",
        "shed_wait_lease",
        "shed_release_lease",
        "shed_submit_job",
        "shed_update_job",
        "shed_defer_job",
        "shed_cancel_job",
    }.issubset(tool_names)

    # Acquire a lease through MCP
    raw = await server.call_tool(
        "shed_acquire_lease",
        {
            "name": "mcp-test-run",
            "memory_gb": 8.0,
            "est_minutes": 10.0,
            "priority": "high",
            "deadline": "tonight",
            "gpu": True,
            "source": "antigravity",
            "wait_seconds": 3.0,
        },
    )
    # Extract text from MCP CallToolResult / tuple
    text = raw[0][0].text if isinstance(raw, tuple) else raw.content[0].text
    payload = json.loads(text)
    assert payload["event"] == "granted"
    jid = payload["job"]["id"]

    # Check status via MCP
    st_raw = await server.call_tool("shed_status", {})
    st_text = st_raw[0][0].text if isinstance(st_raw, tuple) else st_raw.content[0].text
    st = json.loads(st_text)
    assert len(st["running"]) == 1
    assert st["running"][0]["id"] == jid

    # Release via MCP
    rel_raw = await server.call_tool("shed_release_lease", {"job_id": jid})
    rel_text = rel_raw[0][0].text if isinstance(rel_raw, tuple) else rel_raw.content[0].text
    assert json.loads(rel_text)["ok"] is True


def test_cli_status_acquire_and_release(live_daemon, monkeypatch):
    home, _ = live_daemon
    monkeypatch.setenv("SHED_HOME", str(home))
    runner = CliRunner()

    res = runner.invoke(
        cli_main,
        ["acquire", "-n", "cli-test", "-m", "4", "-e", "10m", "-p", "high", "-d", "tonight", "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["event"] == "granted"
    jid = data["job"]["id"]

    st = runner.invoke(cli_main, ["status", "--json"])
    assert st.exit_code == 0
    assert len(json.loads(st.output)["running"]) == 1

    rel = runner.invoke(cli_main, ["release", jid])
    assert rel.exit_code == 0
    assert "Released" in rel.output


def test_cli_submit_preserves_pipes_and_spaces_in_args(live_daemon, monkeypatch):
    import sys
    import time

    home, _ = live_daemon
    monkeypatch.setenv("SHED_HOME", str(home))
    runner = CliRunner()

    res = runner.invoke(
        cli_main,
        [
            "submit",
            "-n",
            "pipe-label-test",
            "-m",
            "2",
            "-e",
            "1m",
            "--json",
            "--",
            sys.executable,
            "-c",
            "import sys; print('GOT:', sys.argv[1])",
            "8b-fast | hybrid-4",
        ],
    )
    assert res.exit_code == 0, res.output
    jid = json.loads(res.output)["job"]["id"]

    client = ShedClient(home=home, auto_start=False)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = client.status()
        hist = [j for j in st["history"] if j["id"] == jid]
        if hist:
            assert hist[0]["status"] == "completed", hist[0]
            assert hist[0]["exit_code"] == 0
            break
        time.sleep(0.1)
    else:
        pytest.fail("job did not finish")

    logs = client.logs(jid)["logs"]
    assert "GOT: 8b-fast | hybrid-4" in logs
