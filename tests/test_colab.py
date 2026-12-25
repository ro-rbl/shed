"""Tests for Google Colab second-device scheduling, command translation, and fallback."""

from __future__ import annotations

import asyncio
import os
import stat
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from shed.client import ShedClient, ShedClientError
from shed.colab_runner import (
    build_colab_exec_argv,
    clear_colab_health_cache,
    validate_colab_gpu,
)
from shed.config import ShedConfig
from shed.daemon import ShedDaemon
from shed.mcp_server import create_mcp_server
from shed.models import ComputeTarget, Job, JobMode, JobStatus, Priority
from shed.scheduler import plan_schedule
from shed.sysmon import get_system_snapshot


def _now() -> datetime:
    return datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)


def _cfg(**kwargs) -> ShedConfig:
    defaults = dict(
        total_memory_gb=24.0,
        reserve_memory_gb=6.0,
        gpu_slots=1,
        min_free_memory_pct=0,
        colab_enabled=True,
        colab_slots=1,
        colab_default_gpu="T4",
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
    target: ComputeTarget = ComputeTarget.LOCAL,
    assigned_target: str | None = None,
    colab_gpu: str | None = None,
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
        priority=priority,
        memory_gb=mem,
        gpu=gpu,
        target=target,
        assigned_target=assigned_target,
        colab_gpu=colab_gpu,
        est_minutes=est,
        status=status,
        created_at=ca,
        started_at=sa,
    )


def test_validate_colab_gpu_rejects_invalid_names():
    assert validate_colab_gpu("t4") == "T4"
    assert validate_colab_gpu("L4") == "L4"
    assert validate_colab_gpu("cpu") is None
    assert validate_colab_gpu(None) is None
    with pytest.raises(ValueError, match="Invalid colab_gpu"):
        validate_colab_gpu("RTX4090")


def test_colab_and_local_run_completely_in_parallel():
    now = _now()
    # Local Mac is 100% full (16 GB + GPU)
    local_run = _job(
        "loc1",
        mem=16,
        gpu=True,
        est=60,
        target=ComputeTarget.LOCAL,
        assigned_target="local",
        status=JobStatus.RUNNING,
        started_ago_min=5,
    )
    local_wait = _job("loc2", mem=12, gpu=True, est=30, target=ComputeTarget.LOCAL)
    colab_job = _job("col1", mem=16, gpu=True, est=45, target=ComputeTarget.COLAB, colab_gpu="T4")

    plan = plan_schedule([local_run], [local_wait, colab_job], _cfg(), now)
    assert [j.id for j in plan.to_start] == ["col1"]
    assert plan.assigned_targets["col1"] == "colab"
    assert plan.bypass_increments == {}

    # Snapshot must report 0 local RAM/GPU used by Colab jobs
    colab_running = _job(
        "col1",
        mem=16,
        gpu=True,
        target=ComputeTarget.COLAB,
        assigned_target="colab",
        status=JobStatus.RUNNING,
    )
    snap = get_system_snapshot(_cfg(), [local_run, colab_running], use_macos_pressure=False)
    assert snap.reserved_memory_gb == 16.0
    assert snap.gpu_slots_used == 1
    assert snap.colab_slots_used == 1
    assert snap.colab_slots_total == 1


def test_auto_gpu_prioritizes_colab_first_and_spills_to_local_when_colab_busy():
    now = _now()
    a1 = _job("a1", mem=12, gpu=True, est=30, target=ComputeTarget.AUTO, created_ago_min=2)
    a2 = _job("a2", mem=12, gpu=True, est=30, target=ComputeTarget.AUTO, created_ago_min=1)

    # Empty machine: GPU `auto` prioritizes Colab FIRST, second GPU job spills to local in parallel!
    plan = plan_schedule([], [a1, a2], _cfg(), now)
    assert [j.id for j in plan.to_start] == ["a1", "a2"]
    assert plan.assigned_targets == {"a1": "colab", "a2": "local"}

    # Non-GPU `auto` still prefers local on tie (avoiding unnecessary cloud cold-start)
    c1 = _job("c1", mem=4, gpu=False, est=10, target=ComputeTarget.AUTO, created_ago_min=1)
    plan_cpu = plan_schedule([], [c1], _cfg(), now)
    assert plan_cpu.assigned_targets == {"c1": "local"}


def test_auto_target_spills_to_colab_when_local_os_memory_blocked():
    now = _now()
    local_run = _job("r1", mem=6, status=JobStatus.RUNNING, assigned_target="local")
    auto_job = _job("a1", mem=8, gpu=True, est=20, target=ComputeTarget.AUTO)
    local_job = _job("l1", mem=4, est=10, target=ComputeTarget.LOCAL)

    # Local OS memory pressure blocks local dispatches, but Colab is unaffected!
    plan = plan_schedule(
        [local_run],
        [local_job, auto_job],
        _cfg(min_free_memory_pct=15),
        now,
        system_free_pct=8,
    )
    assert plan.os_memory_blocked is True
    assert [j.id for j in plan.to_start] == ["a1"]
    assert plan.assigned_targets["a1"] == "colab"


def test_colab_slots_limit_queues_second_colab_job_with_sjf_ordering():
    now = _now()
    c_run = _job(
        "c_run",
        est=60,
        target=ComputeTarget.COLAB,
        assigned_target="colab",
        status=JobStatus.RUNNING,
        started_ago_min=10,
    )
    c_long = _job("c_long", est=90, target=ComputeTarget.COLAB, created_ago_min=10)
    c_short = _job("c_short", est=5, target=ComputeTarget.COLAB, created_ago_min=1)

    plan = plan_schedule([c_run], [c_long, c_short], _cfg(colab_slots=1), now)
    assert plan.to_start == []
    assert [e.job.id for e in plan.ordered_entries] == ["c_short", "c_long"]
    assert all(e.planned_target == "colab" for e in plan.ordered_entries)


def test_build_colab_exec_argv_script_inline_shell_and_passthrough(tmp_path: Path):
    fake_colab = tmp_path / "colab"
    fake_colab.write_text("#!/bin/sh\necho ok\n")
    fake_colab.chmod(0o755)
    cfg = _cfg(colab_bin=str(fake_colab))

    # 1. Local Python script
    script = tmp_path / "train.py"
    script.write_text("print('train')\n")
    j_script = Job(
        id="sh-111111",
        name="train",
        mode=JobMode.JOB,
        gpu=True,
        target=ComputeTarget.COLAB,
        command="python3 train.py --epochs 5",
        cwd=str(tmp_path),
    )
    argv, wrapper = build_colab_exec_argv(j_script, cfg, tmp_path)
    assert wrapper is None
    assert argv[0] == str(fake_colab)
    assert "--config" in argv
    assert "run" in argv
    assert "--gpu" in argv and "T4" in argv
    assert str(script.resolve()) in argv
    assert argv[-2:] == ["--epochs", "5"]

    # 2. Inline `python -c`
    j_inline = Job(
        id="sh-222222",
        name="inline",
        mode=JobMode.JOB,
        gpu=False,
        target=ComputeTarget.COLAB,
        command='python3 -c "print(123)"',
        cwd=str(tmp_path),
    )
    argv2, wrapper2 = build_colab_exec_argv(j_inline, cfg, tmp_path)
    assert wrapper2 is not None and wrapper2.exists()
    assert "--gpu" not in argv2
    assert "print(123)" in wrapper2.read_text()

    # 3. Direct `colab` pass-through injects `--config`
    j_pass = Job(
        id="sh-333333",
        name="pass",
        mode=JobMode.JOB,
        target=ComputeTarget.COLAB,
        command="colab usage",
        cwd=str(tmp_path),
    )
    argv3, wrapper3 = build_colab_exec_argv(j_pass, cfg, tmp_path)
    assert wrapper3 is None
    assert argv3[0] == str(fake_colab)
    assert argv3[1] == "--config"
    assert argv3[-1] == "usage"


def _make_mock_colab(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _start_daemon(home: Path, cfg: ShedConfig):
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
    return daemon, loop_holder, t


def _stop_daemon(daemon, loop_holder, t):
    loop_holder["loop"].call_soon_threadsafe(daemon.request_stop)
    t.join(timeout=5.0)


def test_live_daemon_colab_lease_and_job_execution_with_mock_cli(tmp_path_factory):
    clear_colab_health_cache()
    home = tmp_path_factory.mktemp("c")
    mock_colab = _make_mock_colab(
        home / "mock_colab",
        """
import sys, subprocess
args = sys.argv[1:]
if "sessions" in args:
    print("[colab] No active sessions found on server.")
    sys.exit(0)
print("MOCK_COLAB_ARGS:", " ".join(args))
if "run" in args:
    idx = args.index("run") + 1
    while idx < len(args) and args[idx].startswith("-"):
        idx += 2 if args[idx] in ("--gpu", "--tpu", "-s") else 1
    script = args[idx]
    rest = args[idx + 1:]
    sys.exit(subprocess.call([sys.executable, script, *rest]))
""",
    )
    cfg = _cfg(
        tick_interval_seconds=0.15,
        notify_on_complete=False,
        colab_bin=str(mock_colab),
    )
    daemon, loop_holder, t = _start_daemon(home, cfg)
    try:
        client = ShedClient(home=home, auto_start=False)

        # Fill local GPU + 16 GB RAM
        r_loc = client.acquire_nonblocking_or_wait(
            name="local-heavy",
            memory_gb=16.0,
            gpu=True,
            target="local",
            wait_seconds=2.0,
        )
        assert r_loc["event"] == "granted"
        assert r_loc["assigned_target"] == "local"

        # Submit a Colab GPU job while local is full — must run immediately on Colab!
        script = home / "hello_gpu.py"
        script.write_text("import sys; print('RAN_ON_COLAB:', sys.argv[1:])\n")
        sub = client.submit(
            name="colab-train",
            command=f"{sys.executable} {script} --epoch 3",
            cwd=str(home),
            gpu=True,
            target="colab",
            colab_gpu="T4",
            est_minutes=5.0,
            deadline="tonight",
        )
        assert sub["ok"] is True
        jid = sub["job"]["id"]

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = client.status()
            hist = [j for j in st["history"] if j["id"] == jid]
            if hist:
                assert hist[0]["status"] == "completed", hist[0]
                assert hist[0]["assigned_target"] == "colab"
                break
            time.sleep(0.1)
        else:
            pytest.fail("Colab job did not finish")

        logs = client.logs(jid)["logs"]
        assert "MOCK_COLAB_ARGS:" in logs
        assert "--gpu T4" in logs
        assert "RAN_ON_COLAB: ['--epoch', '3']" in logs
        client.release(r_loc["job"]["id"])
    finally:
        _stop_daemon(daemon, loop_holder, t)


def test_live_daemon_colab_down_sends_error_directly_to_caller(tmp_path_factory):
    clear_colab_health_cache()
    home = tmp_path_factory.mktemp("down")
    mock_colab = _make_mock_colab(
        home / "mock_colab_down",
        """
import sys
print("ConnectionError: Could not connect to Colab backend (503 Service Unavailable)", file=sys.stderr)
sys.exit(1)
""",
    )
    cfg = _cfg(
        tick_interval_seconds=0.15,
        notify_on_complete=False,
        colab_bin=str(mock_colab),
        colab_health_check=True,
    )
    daemon, loop_holder, t = _start_daemon(home, cfg)
    try:
        client = ShedClient(home=home, auto_start=False)

        # 1. `acquire` for `auto` GPU gets the exact Colab error directly
        acq = client.acquire_nonblocking_or_wait(
            name="want-gpu",
            gpu=True,
            target="auto",
            wait_seconds=2.0,
        )
        assert acq["ok"] is False
        assert acq["event"] == "colab_error"
        assert "Could not connect to Colab backend" in acq["error"]
        assert "Could not connect to Colab backend" in acq["colab_error"]

        # 2. `submit` for `colab` gets the exact Colab error directly
        sub = client.submit(
            name="want-colab-job",
            command="echo hi",
            cwd=str(home),
            gpu=True,
            target="colab",
        )
        assert sub["ok"] is False
        assert sub["event"] == "colab_error"
        assert "Could not connect to Colab backend" in sub["error"]

        # 3. `run_with_lease` raises ShedClientError with the exact Colab error
        with pytest.raises(ShedClientError, match="Could not connect to Colab backend"):
            client.run_with_lease(
                name="want-colab-run",
                command=[sys.executable, "-c", "print(1)"],
                gpu=True,
                target="colab",
            )
    finally:
        _stop_daemon(daemon, loop_holder, t)


@pytest.mark.asyncio
async def test_live_daemon_colab_runtime_rejection_reports_exact_error(tmp_path_factory):
    import json

    clear_colab_health_cache()
    home = tmp_path_factory.mktemp("rej")
    mock_colab = _make_mock_colab(
        home / "mock_colab_reject",
        """
import sys
if "sessions" in sys.argv[1:]:
    print("[colab] No active sessions found on server.")
    sys.exit(0)
print("[colab] Backend rejected accelerator 'L4'. You may not have quota or entitlement.", file=sys.stderr)
sys.exit(1)
""",
    )
    cfg = _cfg(
        tick_interval_seconds=0.15,
        notify_on_complete=False,
        colab_bin=str(mock_colab),
        colab_health_check=True,
    )
    daemon, loop_holder, t = _start_daemon(home, cfg)
    try:
        client = ShedClient(home=home, auto_start=False)

        # Submit `auto` GPU job requesting L4: prioritizes Colab, fails with exact error (no silent fallback)
        sub = client.submit(
            name="l4-train",
            command=f"{sys.executable} -c \"print('never')\"",
            cwd=str(home),
            memory_gb=4.0,
            gpu=True,
            target="auto",
            colab_gpu="L4",
            est_minutes=2.0,
            deadline="tonight",
        )
        assert sub["ok"] is True
        jid = sub["job"]["id"]

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = client.status()
            hist = [j for j in st["history"] if j["id"] == jid]
            if hist:
                assert hist[0]["status"] == "failed", hist[0]
                assert hist[0]["assigned_target"] == "colab"
                assert "Backend rejected accelerator 'L4'" in hist[0]["status_reason"]
                break
            time.sleep(0.1)
        else:
            pytest.fail("rejected Colab job did not record failure")

        # Verify MCP shed_status surfaces the failure in recent_failures
        server = create_mcp_server(home=home, auto_start=False)
        st_raw = await server.call_tool("shed_status", {})
        st_text = st_raw[0][0].text if isinstance(st_raw, tuple) else st_raw.content[0].text
        mcp_st = json.loads(st_text)
        assert any(
            f["id"] == jid and "Backend rejected accelerator 'L4'" in f["status_reason"]
            for f in mcp_st["recent_failures"]
        )
    finally:
        _stop_daemon(daemon, loop_holder, t)
