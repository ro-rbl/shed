"""Tests for bidirectional smart device matching, live migration, and lease relocation."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import stat
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from click.testing import CliRunner

from shed.cli import main as cli_main
from shed.client import ShedClient
from shed.colab_runner import clear_colab_health_cache
from shed.config import ShedConfig
from shed.daemon import ShedDaemon
from shed.db import ShedDB
from shed.mcp_server import create_mcp_server
from shed.models import ComputeTarget, Job, JobMode, JobStatus, Priority
from shed.scheduler import plan_schedule


def _now() -> datetime:
    return datetime(2026, 12, 27, 20, 0, tzinfo=timezone.utc)


def _cfg(**kwargs) -> ShedConfig:
    defaults = dict(
        total_memory_gb=24.0,
        reserve_memory_gb=6.0,
        gpu_slots=1,
        min_free_memory_pct=0,
        colab_enabled=True,
        colab_slots=1,
        colab_default_gpu="T4",
        colab_prefer_for_gpu=True,
        colab_health_check=True,
    )
    defaults.update(kwargs)
    return ShedConfig(**defaults)


def _job(
    jid: str,
    *,
    priority: Priority = Priority.NORMAL,
    mem: float = 12.0,
    est: float = 30.0,
    gpu: bool = False,
    mode: JobMode = JobMode.JOB,
    target: ComputeTarget = ComputeTarget.LOCAL,
    assigned_target: str | None = None,
    migratable: bool = False,
    migration_count: int = 0,
    status: JobStatus = JobStatus.QUEUED,
    started_ago_min: float | None = None,
    created_ago_min: float = 0.0,
) -> Job:
    now = _now()
    sa = now - timedelta(minutes=started_ago_min) if started_ago_min is not None else None
    ca = now - timedelta(minutes=created_ago_min)
    return Job(
        id=jid,
        name=f"job-{jid}",
        mode=mode,
        priority=priority,
        memory_gb=mem,
        gpu=gpu,
        target=target,
        assigned_target=assigned_target,
        migratable=migratable,
        migration_count=migration_count,
        est_minutes=est,
        status=status,
        created_at=ca,
        started_at=sa,
    )


def _make_mock_colab(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _start_daemon(home: Path, cfg: ShedConfig):
    loop_holder: list[asyncio.AbstractEventLoop] = []
    ready = threading.Event()
    daemon = ShedDaemon(home=home, config=cfg, use_macos_pressure=False)

    def _run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder.append(loop)

        async def _main():
            await daemon.start()
            ready.set()
            await daemon._stop_event.wait()
            await daemon.stop()

        loop.run_until_complete(_main())
        loop.close()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0), "daemon did not start"
    return daemon, loop_holder, t


def _stop_daemon(daemon: ShedDaemon, loop_holder: list[asyncio.AbstractEventLoop], t: threading.Thread):
    if loop_holder:
        loop_holder[0].call_soon_threadsafe(daemon.request_stop)
    t.join(timeout=5.0)


# ------------------------------------------------------------------
# 1. Smart Queue Device Matching (Unit Tests)
# ------------------------------------------------------------------


def test_smart_queue_matching_auto_yields_colab_to_colab_only():
    now = _now()
    # a1 is flexible (AUTO + GPU, normally prefers Colab), c1 strictly needs Colab T4
    a1 = _job("a1", mem=10, gpu=True, est=30, target=ComputeTarget.AUTO, created_ago_min=5)
    c1 = _job("c1", mem=10, gpu=True, est=30, target=ComputeTarget.COLAB, created_ago_min=1)

    plan = plan_schedule([], [a1, c1], _cfg(), now)
    assert set(j.id for j in plan.to_start) == {"a1", "c1"}
    assert plan.assigned_targets == {"a1": "local", "c1": "colab"}
    entry_a1 = next(e for e in plan.ordered_entries if e.job.id == "a1")
    assert "yielded colab" in entry_a1.score_reason


def test_smart_queue_matching_auto_yields_local_to_local_only():
    now = _now()
    # a1 is flexible (AUTO non-GPU, normally prefers Local), l1 strictly needs Local Mac (12 GB + GPU)
    a1 = _job("a1", mem=12, gpu=False, est=30, target=ComputeTarget.AUTO, created_ago_min=5)
    l1 = _job("l1", mem=12, gpu=True, est=30, target=ComputeTarget.LOCAL, created_ago_min=1)

    plan = plan_schedule([], [a1, l1], _cfg(), now)
    assert set(j.id for j in plan.to_start) == {"a1", "l1"}
    assert plan.assigned_targets == {"a1": "colab", "l1": "local"}
    entry_a1 = next(e for e in plan.ordered_entries if e.job.id == "a1")
    assert "yielded local" in entry_a1.score_reason


def test_smart_queue_matching_protects_higher_priority_local_needer():
    now = _now()
    # Both devices are contested, but the LOCAL-only job is HIGH while COLAB-only is LOW.
    # a1 (NORMAL, AUTO+GPU) should keep Colab so HIGH-priority l1 can run on Local!
    a1 = _job("a1", priority=Priority.NORMAL, mem=12, gpu=True, target=ComputeTarget.AUTO, created_ago_min=5)
    l1 = _job("l1", priority=Priority.HIGH, mem=12, gpu=True, target=ComputeTarget.LOCAL, created_ago_min=2)
    c1 = _job("c1", priority=Priority.LOW, mem=12, gpu=True, target=ComputeTarget.COLAB, created_ago_min=1)

    plan = plan_schedule([], [a1, l1, c1], _cfg(), now)
    assert set(j.id for j in plan.to_start) == {"l1", "a1"}
    assert plan.assigned_targets == {"l1": "local", "a1": "colab"}


def test_scheduler_plans_bidirectional_auto_migration_only_for_migratable_jobs():
    now = _now()
    # Colab -> Local auto-migration when a COLAB-only job arrives
    r_col = _job(
        "r_col",
        mode=JobMode.JOB,
        mem=10,
        gpu=True,
        target=ComputeTarget.AUTO,
        assigned_target="colab",
        migratable=True,
        status=JobStatus.RUNNING,
        started_ago_min=5,
    )
    c_need = _job("c_need", mem=10, gpu=True, target=ComputeTarget.COLAB)
    plan1 = plan_schedule([r_col], [c_need], _cfg(), now)
    assert len(plan1.to_migrate) == 1
    assert plan1.to_migrate[0][0].id == "r_col"
    assert plan1.to_migrate[0][1] == "local"

    # Non-migratable running job is NOT auto-migrated
    r_col_nomig = _job(
        "r_col_nomig",
        mode=JobMode.JOB,
        mem=10,
        gpu=True,
        target=ComputeTarget.AUTO,
        assigned_target="colab",
        migratable=False,
        status=JobStatus.RUNNING,
        started_ago_min=5,
    )
    plan_nomig = plan_schedule([r_col_nomig], [c_need], _cfg(), now)
    assert plan_nomig.to_migrate == []

    # Local -> Colab auto-migration when a LOCAL-only job arrives
    r_loc = _job(
        "r_loc",
        mode=JobMode.JOB,
        mem=14,
        gpu=False,
        target=ComputeTarget.AUTO,
        assigned_target="local",
        migratable=True,
        status=JobStatus.RUNNING,
        started_ago_min=3,
    )
    l_need = _job("l_need", mem=14, gpu=True, target=ComputeTarget.LOCAL)
    plan2 = plan_schedule([r_loc], [l_need], _cfg(), now)
    assert len(plan2.to_migrate) == 1
    assert plan2.to_migrate[0][0].id == "r_loc"
    assert plan2.to_migrate[0][1] == "colab"

    # Anti-ping-pong cap: migration_count >= 2 stops automatic migration
    r_loc.migration_count = 2
    plan_capped = plan_schedule([r_loc], [l_need], _cfg(), now)
    assert plan_capped.to_migrate == []


def test_db_migrates_legacy_schema_for_relocation_columns(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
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
        )
        """
    )
    conn.commit()
    conn.close()

    db = ShedDB(db_path)
    j = Job(
        id="sh-mig1",
        name="mig-test",
        target=ComputeTarget.AUTO,
        migratable=True,
        migration_count=1,
        relocate_requested_target="local",
        relocate_reason="need T4",
    )
    db.create_job(j)
    loaded = db.get_job("sh-mig1")
    assert loaded is not None
    assert loaded.migratable is True
    assert loaded.migration_count == 1
    assert loaded.relocate_requested_target == "local"
    assert loaded.relocate_reason == "need T4"


# ------------------------------------------------------------------
# 2. Live Daemon Bidirectional Migration & Relocation Tests
# ------------------------------------------------------------------


MOCK_COLAB_OK = """
import os, subprocess, sys
args = sys.argv[1:]
if "sessions" in args:
    print("[colab] No active sessions found on server.")
    sys.exit(0)
if "run" in args:
    idx = args.index("run") + 1
    while idx < len(args) and args[idx].startswith("-"):
        idx += 2 if args[idx] in ("--gpu", "--tpu", "-s") else 1
    script = args[idx]
    rest = args[idx + 1:]
    env = os.environ.copy()
    env["SHED_MOCK_ON_COLAB"] = "1"
    sys.exit(subprocess.call([sys.executable, script, *rest], env=env))
sys.exit(0)
"""


def test_live_daemon_auto_migrates_migratable_job_colab_to_local(tmp_path_factory):
    clear_colab_health_cache()
    home = tmp_path_factory.mktemp("m1")
    mock_colab = _make_mock_colab(home / "mock_colab", MOCK_COLAB_OK)

    # Checkpoint-aware worker: if running on mock Colab, save checkpoint & sleep waiting for SIGTERM;
    # once restarted on local (no SHED_MOCK_ON_COLAB), verify checkpoint exists and finish!
    ckpt = home / "ckpt.txt"
    done_marker = home / "done_local.txt"
    worker = home / "worker.py"
    worker.write_text(
        f"""
import os, signal, sys, time
from pathlib import Path
ckpt = Path({str(ckpt)!r})
done = Path({str(done_marker)!r})
if os.environ.get("SHED_MOCK_ON_COLAB") == "1":
    ckpt.write_text("saved-on-colab")
    def _handle(_sig, _frame):
        ckpt.write_text("checkpoint-flushed-on-sigterm")
        sys.exit(0)
    signal.signal(signal.SIGTERM, _handle)
    time.sleep(30)
else:
    done.write_text("resumed:" + (ckpt.read_text() if ckpt.exists() else "none"))
    print("RESUMED_ON_LOCAL")
"""
    )

    cfg = _cfg(tick_interval_seconds=0.15, notify_on_complete=False, colab_bin=str(mock_colab))
    daemon, loop_holder, t = _start_daemon(home, cfg)
    try:
        client = ShedClient(home=home, auto_start=False)

        # 1. Submit flexible checkpoint-safe GPU job -> starts on Colab first
        sub_auto = client.submit(
            name="auto-ckpt",
            command=f"{sys.executable} {worker}",
            memory_gb=8.0,
            gpu=True,
            target="auto",
            migratable=True,
            est_minutes=20,
        )
        assert sub_auto["ok"] is True
        auto_id = sub_auto["job"]["id"]
        assert sub_auto["job"]["assigned_target"] == "colab"

        # Wait for worker to write its initial checkpoint on Colab
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not ckpt.exists():
            time.sleep(0.05)
        assert ckpt.exists(), "worker never started on mock Colab"

        # 2. Submit a strictly COLAB-only job -> triggers automatic migration of auto-ckpt to local!
        sub_col = client.submit(
            name="needs-t4",
            command=f"{sys.executable} -c \"print('RAN_ON_T4')\"",
            memory_gb=8.0,
            gpu=True,
            target="colab",
            colab_gpu="T4",
            est_minutes=10,
        )
        assert sub_col["ok"] is True
        col_id = sub_col["job"]["id"]

        # Wait for both jobs to complete
        deadline = time.monotonic() + 10.0
        hist_by_id = {}
        while time.monotonic() < deadline:
            st = client.status()
            hist_by_id = {j["id"]: j for j in st["history"]}
            if auto_id in hist_by_id and col_id in hist_by_id:
                break
            time.sleep(0.1)

        assert auto_id in hist_by_id and col_id in hist_by_id
        assert hist_by_id[auto_id]["status"] == "completed"
        assert hist_by_id[auto_id]["assigned_target"] == "local"
        assert hist_by_id[auto_id]["migration_count"] == 1
        assert hist_by_id[col_id]["status"] == "completed"
        assert hist_by_id[col_id]["assigned_target"] == "colab"
        assert done_marker.exists()
        assert "resumed:" in done_marker.read_text()

        logs_auto = client.logs(auto_id)["logs"]
        assert "relocated" in logs_auto.lower()
        assert "RESUMED_ON_LOCAL" in logs_auto
    finally:
        _stop_daemon(daemon, loop_holder, t)


def test_live_daemon_auto_migrates_migratable_job_local_to_colab(tmp_path_factory):
    clear_colab_health_cache()
    home = tmp_path_factory.mktemp("m2")
    mock_colab = _make_mock_colab(home / "mock_colab", MOCK_COLAB_OK)

    started_local = home / "started_local.txt"
    finished_colab = home / "finished_colab.txt"
    worker = home / "worker_rev.py"
    worker.write_text(
        f"""
import os, signal, sys, time
from pathlib import Path
if os.environ.get("SHED_MOCK_ON_COLAB") == "1":
    Path({str(finished_colab)!r}).write_text("ok-on-colab")
    print("FINISHED_ON_COLAB")
else:
    Path({str(started_local)!r}).write_text("running-local")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    time.sleep(30)
"""
    )

    cfg = _cfg(tick_interval_seconds=0.15, notify_on_complete=False, colab_bin=str(mock_colab))
    daemon, loop_holder, t = _start_daemon(home, cfg)
    try:
        client = ShedClient(home=home, auto_start=False)

        # 1. Submit flexible non-GPU heavy-RAM job -> starts on Local first
        sub_auto = client.submit(
            name="auto-cpu",
            command=f"{sys.executable} {worker}",
            memory_gb=14.0,
            gpu=False,
            target="auto",
            migratable=True,
            est_minutes=20,
        )
        assert sub_auto["ok"] is True
        auto_id = sub_auto["job"]["id"]
        assert sub_auto["job"]["assigned_target"] == "local"

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not started_local.exists():
            time.sleep(0.05)
        assert started_local.exists()

        # 2. Submit strictly LOCAL-only job needing 14 GB -> triggers Local -> Colab migration!
        sub_loc = client.submit(
            name="needs-mac",
            command=f"{sys.executable} -c \"print('RAN_ON_MAC')\"",
            memory_gb=14.0,
            gpu=True,
            target="local",
            est_minutes=10,
        )
        assert sub_loc["ok"] is True
        loc_id = sub_loc["job"]["id"]

        deadline = time.monotonic() + 10.0
        hist_by_id = {}
        while time.monotonic() < deadline:
            st = client.status()
            hist_by_id = {j["id"]: j for j in st["history"]}
            if auto_id in hist_by_id and loc_id in hist_by_id:
                break
            time.sleep(0.1)

        assert auto_id in hist_by_id and loc_id in hist_by_id
        assert hist_by_id[auto_id]["status"] == "completed"
        assert hist_by_id[auto_id]["assigned_target"] == "colab"
        assert hist_by_id[auto_id]["migration_count"] == 1
        assert hist_by_id[loc_id]["status"] == "completed"
        assert hist_by_id[loc_id]["assigned_target"] == "local"
        assert finished_colab.exists()
    finally:
        _stop_daemon(daemon, loop_holder, t)


@pytest.mark.asyncio
async def test_session_to_session_lease_relocation_via_mcp_and_cli(tmp_path_factory, monkeypatch):
    clear_colab_health_cache()
    home = tmp_path_factory.mktemp("m3")
    mock_colab = _make_mock_colab(home / "mock_colab", MOCK_COLAB_OK)
    cfg = _cfg(tick_interval_seconds=0.15, notify_on_complete=False, colab_bin=str(mock_colab))
    daemon, loop_holder, t = _start_daemon(home, cfg)
    try:
        server = create_mcp_server(home=home, auto_start=False)

        async def _call(tool: str, args: dict):
            res = await server.call_tool(tool, args)
            text = res.content[0].text if hasattr(res, "content") else res[0][0].text
            return json.loads(text)

        # 1. Session A acquires a flexible AUTO+GPU lease -> lands on Colab
        a = await _call(
            "shed_acquire_lease",
            {
                "name": "session-a-flex",
                "memory_gb": 8.0,
                "gpu": True,
                "target": "auto",
                "source": "claude-code",
                "wait_seconds": 2.0,
            },
        )
        assert a["event"] == "granted"
        assert a["assigned_target"] == "colab"
        a_id = a["job"]["id"]

        # 2. Session B strictly needs Colab T4 -> queued, with movable_jobs pointing to Session A!
        b = await _call(
            "shed_acquire_lease",
            {
                "name": "session-b-cuda",
                "memory_gb": 8.0,
                "gpu": True,
                "target": "colab",
                "source": "antigravity",
                "wait_seconds": 0.0,
            },
        )
        assert b["event"] == "queued"
        assert b.get("movable_jobs") and b["movable_jobs"][0]["id"] == a_id
        b_id = b["job"]["id"]

        # 3. Session B calls shed_move_job(target='local') with NO job_id -> auto-picks Session A
        #    and sends a polite relocate request (since A is a live lease)!
        mv1 = await _call(
            "shed_move_job",
            {"target": "local", "reason": "Session B strictly needs T4"},
        )
        assert mv1["ok"] is True
        assert mv1["action"] == "relocate_requested"
        assert mv1["job"]["id"] == a_id
        assert mv1["job"]["relocate_requested_target"] == "local"

        # 4. Session A checks heartbeat & status -> sees relocate_requested!
        hb = await _call("shed_heartbeat", {"job_id": a_id})
        assert hb["relocate_requested"] is True
        assert hb["relocate_requested_target"] == "local"
        assert "Session B" in hb["relocate_reason"]

        st = await _call("shed_status", {})
        a_run = next(j for j in st["running"] if j["id"] == a_id)
        assert a_run["relocate_requested_target"] == "local"

        # 5. Session A accepts relocation -> moves to Local, Session B immediately gets Colab!
        mv2 = await _call(
            "shed_move_job",
            {"job_id": a_id, "target": "local", "force": True, "reason": "accepted yield"},
        )
        assert mv2["ok"] is True
        assert mv2["action"] == "relocated_lease"
        assert mv2["job"]["status"] == "running"
        assert mv2["job"]["assigned_target"] == "local"

        st2 = await _call("shed_status", {})
        running_map = {j["id"]: j["assigned_target"] for j in st2["running"]}
        assert running_map == {a_id: "local", b_id: "colab"}

        # 6. Now test CLI `shed move` in reverse: release B, make A flexible again, move A back to Colab!
        await _call("shed_release_lease", {"job_id": b_id})
        await _call("shed_update_job", {"job_id": a_id, "target": "auto"})

        monkeypatch.setenv("SHED_HOME", str(home))
        runner = CliRunner()
        res_cli = runner.invoke(cli_main, ["move", "colab", "--force", "--json"])
        assert res_cli.exit_code == 0, res_cli.output
        cli_data = json.loads(res_cli.output)
        assert cli_data["ok"] is True
        assert cli_data["action"] == "relocated_lease"
        assert cli_data["job"]["assigned_target"] == "colab"

        await _call("shed_release_lease", {"job_id": a_id})
    finally:
        _stop_daemon(daemon, loop_holder, t)


def test_live_daemon_move_safety_guards(tmp_path_factory):
    clear_colab_health_cache()
    home = tmp_path_factory.mktemp("m4")
    mock_colab_down = _make_mock_colab(
        home / "mock_colab_down",
        """
import sys
print("[colab] ConnectionError: Could not connect to Colab backend", file=sys.stderr)
sys.exit(1)
""",
    )
    cfg = _cfg(
        tick_interval_seconds=0.15,
        notify_on_complete=False,
        colab_bin=str(mock_colab_down),
        colab_health_check=True,
    )
    daemon, loop_holder, t = _start_daemon(home, cfg)
    try:
        client = ShedClient(home=home, auto_start=False)

        # Acquire a pinned local lease
        r_loc = client.acquire_nonblocking_or_wait(
            name="pinned-mac",
            memory_gb=6.0,
            gpu=False,
            target="local",
            wait_seconds=2.0,
        )
        assert r_loc["event"] == "granted"
        loc_id = r_loc["job"]["id"]

        # 1. Refuses moving a pinned `local` job to `colab` without force=True
        bad_pin = client.move(loc_id, target="colab")
        assert bad_pin["ok"] is False
        assert "not 'auto'" in bad_pin["error"]

        # 2. Even with force=True, moving to Colab when Colab is DOWN fails safely without killing job!
        bad_down = client.move(loc_id, target="colab", force=True)
        assert bad_down["ok"] is False
        assert bad_down.get("event") == "colab_error"
        assert "Could not connect to Colab backend" in bad_down.get("colab_error", "")

        # Job is still safely running on local!
        st = client.status()
        assert [j["id"] for j in st["running"]] == [loc_id]

        # 3. Non-migratable running managed job: move without force records request instead of killing
        sub = client.submit(
            name="long-no-ckpt",
            command=f"{sys.executable} -c 'import time; time.sleep(20)'",
            memory_gb=4.0,
            target="auto",
            migratable=False,
        )
        assert sub["ok"] is True
        job_id = sub["job"]["id"]
        assert sub["job"]["status"] == "running"

        # Temporarily disable Colab health check to test the non-migratable guard on local->colab
        client.config({"colab_health_check": False})
        req_only = client.move(job_id, target="colab", force=False, reason="please yield")
        assert req_only["ok"] is True
        assert req_only["action"] == "relocate_requested"
        assert req_only["job"]["status"] == "running"
        assert req_only["job"]["relocate_requested_target"] == "colab"

        client.cancel(job_id)
        client.release(loc_id)
    finally:
        _stop_daemon(daemon, loop_holder, t)


def test_queued_retarget_and_forced_managed_migration(tmp_path_factory):
    clear_colab_health_cache()
    home = tmp_path_factory.mktemp("m5")
    mock_colab = _make_mock_colab(home / "mock_colab", MOCK_COLAB_OK)
    cfg = _cfg(tick_interval_seconds=0.15, notify_on_complete=False, colab_bin=str(mock_colab))
    daemon, loop_holder, t = _start_daemon(home, cfg)
    try:
        client = ShedClient(home=home, auto_start=False)

        # Pause so we can test instant retargeting of a queued job
        client.pause()
        sub_q = client.submit(
            name="queued-auto",
            command=f"{sys.executable} -c \"print('QUEUED_OK')\"",
            memory_gb=4.0,
            gpu=True,
            target="auto",
        )
        q_id = sub_q["job"]["id"]
        assert sub_q["job"]["status"] == "queued"

        mv_q = client.move(q_id, target="local", reason="keep on Mac")
        assert mv_q["ok"] is True
        assert mv_q["action"] == "retargeted"
        assert mv_q["job"]["target"] == "local"

        # Resume and verify queued-auto runs and completes on local
        client.resume()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            hist = {j["id"]: j for j in client.status()["history"]}
            if q_id in hist:
                assert hist[q_id]["status"] == "completed"
                assert hist[q_id]["assigned_target"] == "local"
                break
            time.sleep(0.1)
        else:
            pytest.fail("retargeted queued job did not complete on local")

        # Now test force=True migrating a non-migratable running managed job Colab -> Local
        marker = home / "force_local_done.txt"
        worker = home / "force_worker.py"
        worker.write_text(
            f"""
import os, signal, sys, time
from pathlib import Path
if os.environ.get("SHED_MOCK_ON_COLAB") == "1":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    time.sleep(30)
else:
    Path({str(marker)!r}).write_text("ran-local-after-force")
"""
        )
        sub_nm = client.submit(
            name="non-mig-auto",
            command=f"{sys.executable} {worker}",
            memory_gb=4.0,
            gpu=True,
            target="auto",
            migratable=False,
        )
        nm_id = sub_nm["job"]["id"]
        assert sub_nm["job"]["assigned_target"] == "colab"

        mv_force = client.move(nm_id, target="local", force=True, reason="user forced move")
        assert mv_force["ok"] is True
        assert mv_force["action"] == "migrated"
        assert mv_force["job"]["migration_count"] == 1

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            hist = {j["id"]: j for j in client.status()["history"]}
            if nm_id in hist:
                assert hist[nm_id]["status"] == "completed"
                assert hist[nm_id]["assigned_target"] == "local"
                break
            time.sleep(0.1)
        else:
            pytest.fail("force-migrated job did not finish on local")
        assert marker.exists()
    finally:
        _stop_daemon(daemon, loop_holder, t)

