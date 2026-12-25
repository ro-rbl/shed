"""Integration tests for ShedDaemon: leases, auto-handoff, crash cleanup, and overnight jobs."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

from shed.client import ShedClient
from shed.config import ShedConfig
from shed.daemon import ShedDaemon


@pytest.fixture
def running_daemon(tmp_path_factory):
    """Run a real ShedDaemon in a background thread against an isolated short temp dir."""
    home = tmp_path_factory.mktemp("s")
    cfg = ShedConfig(
        total_memory_gb=24.0,
        reserve_memory_gb=6.0,  # 18 GB schedulable
        gpu_slots=1,
        min_free_memory_pct=0,  # deterministic in tests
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
    assert ready.wait(timeout=5.0), "daemon did not start in time"
    yield home, daemon
    loop_holder["loop"].call_soon_threadsafe(daemon.request_stop)
    t.join(timeout=5.0)


def test_lease_acquire_queue_and_automatic_handoff(running_daemon):
    home, _ = running_daemon
    client = ShedClient(home=home, auto_start=False)

    # Session A acquires the only GPU slot (12 GB)
    r1 = client.acquire_nonblocking_or_wait(
        name="agent-A-mlx",
        source="antigravity",
        priority="normal",
        memory_gb=12.0,
        gpu=True,
        est_minutes=10.0,
        wait_seconds=5.0,
    )
    assert r1["event"] == "granted"
    id_a = r1["job"]["id"]

    # Session B lobbies for GPU in another thread — must wait until A releases
    events_b: list[str] = []
    result_b: dict = {}

    def run_b():
        res = client.acquire_nonblocking_or_wait(
            name="agent-B-ollama",
            source="claude-code",
            priority="high",
            memory_gb=12.0,
            gpu=True,
            est_minutes=5.0,
            wait_seconds=5.0,
            on_queued=lambda m: events_b.append(m["event"]),
        )
        result_b.update(res)

    tb = threading.Thread(target=run_b)
    tb.start()
    time.sleep(0.3)

    # Verify B is queued while A is running
    st = client.status()
    assert len(st["running"]) == 1
    assert st["running"][0]["id"] == id_a
    assert len(st["queue"]) == 1
    assert st["queue"][0]["job"]["name"] == "agent-B-ollama"

    # A releases -> B should immediately get granted!
    rel = client.release(id_a)
    assert rel["ok"] is True

    tb.join(timeout=3.0)
    assert events_b == ["queued"]
    assert result_b["event"] == "granted"
    assert "Go ahead" in result_b["message"]

    client.release(result_b["job"]["id"])


def test_crash_safe_socket_release_on_disconnect(running_daemon):
    home, _ = running_daemon
    client = ShedClient(home=home, auto_start=False)

    # Open a raw hold_socket lease and drop the socket without sending release
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(str(home / "shed.sock"))
    sock.sendall(
        (
            json.dumps(
                {
                    "op": "acquire",
                    "name": "crashy-session",
                    "memory_gb": 16.0,
                    "gpu": True,
                    "hold_socket": True,
                }
            )
            + "\n"
        ).encode()
    )
    msg = json.loads(sock.makefile("r").readline())
    assert msg["event"] == "granted"
    assert len(client.status()["running"]) == 1

    # Simulate abrupt crash (close socket)
    sock.close()
    time.sleep(0.3)

    # Daemon must have auto-released the slot!
    st = client.status()
    assert len(st["running"]) == 0
    assert st["history"][0]["name"] == "crashy-session"


def test_run_with_lease_executes_command_and_releases(running_daemon):
    home, _ = running_daemon
    client = ShedClient(home=home, auto_start=False)
    granted_seen = []

    rc = client.run_with_lease(
        name="quick-python",
        command=[sys.executable, "-c", "print('hello from shed')"],
        memory_gb=2.0,
        est_minutes=1.0,
        on_granted=lambda m: granted_seen.append(m),
    )
    assert rc == 0
    assert len(granted_seen) == 1
    st = client.status()
    assert len(st["running"]) == 0
    assert st["history"][0]["status"] == "completed"
    assert st["history"][0]["exit_code"] == 0


def test_submit_managed_job_runs_and_captures_logs(running_daemon):
    home, _ = running_daemon
    client = ShedClient(home=home, auto_start=False)

    resp = client.submit(
        name="overnight-script",
        command=f"{sys.executable} -c \"print('overnight success 42')\"",
        cwd=str(home),
        priority="normal",
        memory_gb=4.0,
        est_minutes=1.0,
        deadline="tonight",
    )
    assert resp["ok"] is True
    jid = resp["job"]["id"]

    # Wait briefly for daemon to execute it
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = client.status()
        hist = [j for j in st["history"] if j["id"] == jid]
        if hist:
            assert hist[0]["status"] == "completed"
            assert hist[0]["exit_code"] == 0
            break
        time.sleep(0.1)
    else:
        pytest.fail("submitted job did not complete in time")

    logs = client.logs(jid)
    assert "overnight success 42" in logs["logs"]


def test_defer_and_undefer_job(running_daemon):
    home, _ = running_daemon
    client = ShedClient(home=home, auto_start=False)

    # Pause queue so submitted job stays queued
    client.pause()
    resp = client.submit(
        name="low-prio-job",
        command="echo hi",
        cwd=str(home),
        priority="low",
        memory_gb=8.0,
        est_minutes=30.0,
        deadline="tonight",
    )
    jid = resp["job"]["id"]

    d = client.defer(jid)
    assert d["ok"] is True
    assert d["job"]["status"] == "deferred"
    assert d["job"]["not_before"] is not None

    u = client.undefer(jid)
    assert u["ok"] is True
    assert u["job"]["status"] == "queued"
    assert u["job"]["not_before"] is None
    client.cancel(jid)
    client.resume()


def test_db_does_not_leak_file_descriptors(tmp_path: Path):
    import os
    from shed.db import ShedDB

    db = ShedDB(tmp_path / "fdtest.db")
    baseline = len(os.listdir("/dev/fd"))
    for i in range(120):
        db.set_meta("counter", str(i))
        db.list_active()
    after = len(os.listdir("/dev/fd"))
    # Must not leak sqlite3 connections (previously leaked 120+ fds)
    assert after - baseline <= 4, f"FD leak detected: baseline={baseline}, after={after}"


def test_db_migrates_legacy_schema_without_bypassed_minutes(tmp_path: Path):
    import sqlite3
    from shed.db import ShedDB

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'cli',
            mode TEXT NOT NULL DEFAULT 'lease',
            priority TEXT NOT NULL DEFAULT 'normal',
            memory_gb REAL NOT NULL DEFAULT 4.0,
            gpu INTEGER NOT NULL DEFAULT 0,
            est_minutes REAL NOT NULL DEFAULT 15.0,
            deadline TEXT,
            not_before TEXT,
            is_deferrable INTEGER NOT NULL DEFAULT 0,
            deferred_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'queued',
            command TEXT,
            cwd TEXT,
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            last_heartbeat TEXT,
            ttl_minutes REAL NOT NULL DEFAULT 180.0,
            pid INTEGER,
            actual_rss_gb REAL NOT NULL DEFAULT 0.0,
            peak_rss_gb REAL NOT NULL DEFAULT 0.0,
            exit_code INTEGER,
            log_path TEXT,
            status_reason TEXT NOT NULL DEFAULT ''
        );
        INSERT INTO jobs (id, name, created_at) VALUES ('sh-old001', 'legacy-job', '2026-12-19T01:00:00+00:00');
        """
    )
    conn.commit()
    conn.close()

    db = ShedDB(db_path)
    loaded = db.get_job("sh-old001")
    assert loaded is not None
    assert loaded.bypassed_minutes == 0.0
    loaded.bypassed_minutes = 12.5
    db.update_job(loaded)
    reloaded = db.get_job("sh-old001")
    assert reloaded is not None
    assert reloaded.bypassed_minutes == 12.5


def test_live_daemon_short_drain_and_cutin_cap_across_handoffs(running_daemon):
    home, _ = running_daemon
    client = ShedClient(home=home, auto_start=False)
    # Set cut-in cap to 15 minutes
    client.config(updates={"max_short_cutin_minutes": 15.0})

    # Long 1 starts immediately (12 GB, 60m)
    r_long1 = client.acquire_nonblocking_or_wait(
        name="long-1",
        priority="normal",
        memory_gb=12.0,
        est_minutes=60.0,
        wait_seconds=2.0,
    )
    assert r_long1["event"] == "granted"
    id_long1 = r_long1["job"]["id"]

    # Queue Long 2 (12 GB, 60m) first, then three 7m short jobs sequentially
    r_long2 = client.acquire_nonblocking_or_wait(
        name="long-2",
        priority="normal",
        memory_gb=12.0,
        est_minutes=60.0,
        wait_seconds=0.0,
    )
    assert r_long2["event"] == "queued"
    id_long2 = r_long2["job"]["id"]
    time.sleep(0.02)

    short_ids = []
    for idx in (1, 2, 3):
        rs = client.acquire_nonblocking_or_wait(
            name=f"short-{idx}",
            priority="normal",
            memory_gb=12.0,
            est_minutes=7.0,
            wait_seconds=0.0,
        )
        assert rs["event"] == "queued"
        short_ids.append(rs["job"]["id"])
        time.sleep(0.02)

    # Release Long 1 -> Short 1 runs first (7m <= 15m), Long 2 bypassed_minutes becomes 7.0
    client.release(id_long1)
    st1 = client.status()
    assert [j["id"] for j in st1["running"]] == [short_ids[0]]
    q_long2 = next(e["job"] for e in st1["queue"] if e["job"]["id"] == id_long2)
    assert q_long2["bypassed_minutes"] == 7.0

    # Release Short 1 -> Short 2 runs next (7+7=14m <= 15m), Long 2 bypassed_minutes becomes 14.0
    client.release(short_ids[0])
    st2 = client.status()
    assert [j["id"] for j in st2["running"]] == [short_ids[1]]
    q_long2 = next(e["job"] for e in st2["queue"] if e["job"]["id"] == id_long2)
    assert q_long2["bypassed_minutes"] == 14.0

    # Release Short 2 -> Short 3 would push bypass to 21m > 15m, so Long 2 MUST run now!
    client.release(short_ids[1])
    st3 = client.status()
    assert [j["id"] for j in st3["running"]] == [id_long2]

    # Release Long 2 -> Short 3 runs last!
    client.release(id_long2)
    st4 = client.status()
    assert [j["id"] for j in st4["running"]] == [short_ids[2]]
    client.release(short_ids[2])


def test_macos_notification_passes_strings_via_argv(monkeypatch):
    from shed.daemon import _send_macos_notification

    captured: list[list[str]] = []

    def fake_popen(cmd, **kwargs):
        captured.append(cmd)

    monkeypatch.setattr("shed.daemon.subprocess.Popen", fake_popen)
    weird_title = 'shed: "done" \\ \\n'
    weird_msg = 'job "foo" & $(whoami) \\ done'
    _send_macos_notification(weird_title, weird_msg)

    assert len(captured) == 1
    cmd = captured[0]
    assert cmd[0] == "osascript"
    assert cmd[-3:] == ["--", weird_title, weird_msg]
    assert weird_title not in " ".join(cmd[:-3])
    assert weird_msg not in " ".join(cmd[:-3])

