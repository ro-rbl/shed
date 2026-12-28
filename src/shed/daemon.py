"""Async Unix-socket daemon for shed: crash-safe leases + overnight job runner."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import resource
import signal
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from shed.colab_runner import (
    async_check_colab_health,
    build_colab_exec_argv,
    clear_colab_health_cache,
    effective_colab_gpu,
    extract_colab_error,
    is_colab_infra_error,
    validate_colab_gpu,
)
from shed.config import (
    ShedConfig,
    get_db_path,
    get_logs_dir,
    get_pid_path,
    get_shed_home,
    get_socket_path,
    load_config,
    save_config,
)
from shed.db import ShedDB, generate_job_id
from shed.models import (
    ComputeTarget,
    Job,
    JobMode,
    JobStatus,
    Priority,
)
from shed.scheduler import SchedulePlan, plan_schedule
from shed.sysmon import get_process_tree_rss_gb, get_system_snapshot, is_pid_alive
from shed.timeparse import next_night_window, now_local, parse_deadline, parse_duration_minutes


def _send_macos_notification(title: str, message: str) -> None:
    """Best-effort non-blocking macOS notification."""
    try:
        subprocess.Popen(
            [
                "osascript",
                "-e",
                "on run argv",
                "-e",
                "display notification (item 2 of argv) with title (item 1 of argv)",
                "-e",
                "end run",
                "--",
                title,
                message,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


class ShedDaemon:
    def __init__(
        self,
        home: Path | None = None,
        config: ShedConfig | None = None,
        use_macos_pressure: bool = True,
    ):
        self.home = home or get_shed_home()
        self.home.mkdir(parents=True, exist_ok=True)
        self.socket_path = get_socket_path(self.home)
        self.pid_path = get_pid_path(self.home)
        self.logs_dir = get_logs_dir(self.home)
        self.config = config or load_config(self.home)
        self.db = ShedDB(get_db_path(self.home))
        self.use_macos_pressure = use_macos_pressure

        self._server: asyncio.AbstractServer | None = None
        self._tick_task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._lock = asyncio.Lock()

        # job_id -> Event signaled when job transitions to RUNNING or terminal
        self._waiters: dict[str, list[asyncio.Event]] = {}
        # job_id -> running subprocess (for mode=JOB)
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        # job_id -> background supervision task
        self._job_tasks: dict[str, asyncio.Task] = {}
        # job_ids currently bound to a live hold_socket client
        self._socket_held: set[str] = set()
        # job_ids currently undergoing live device relocation (prevents race with runner exit)
        self._relocating: set[str] = set()
        self._last_plan: SchedulePlan = SchedulePlan()

    async def start(self) -> None:
        """Start the Unix socket server and background scheduler tick."""
        # Raise soft FD limit so launchd's default 256 limit never causes EMFILE
        with contextlib.suppress(Exception):
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(4096, hard) if hard != resource.RLIM_INFINITY else 4096
            if soft < target:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))

        adopted_jobs = self._recover_on_startup()

        if self.socket_path.exists():
            with contextlib.suppress(OSError):
                self.socket_path.unlink()

        self.pid_path.write_text(str(os.getpid()))
        self._server = await asyncio.start_unix_server(
            self._handle_client,
            path=str(self.socket_path),
        )
        os.chmod(self.socket_path, 0o600)

        for job in adopted_jobs:
            if job.pid:
                self._job_tasks[job.id] = asyncio.create_task(
                    self._watch_adopted_job(job.id, job.pid)
                )

        await self._schedule_tick()
        self._tick_task = asyncio.create_task(self._tick_loop())

    async def serve_forever(self) -> None:
        await self.start()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, self.request_stop)
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    def request_stop(self) -> None:
        self._stop_event.set()

    async def stop(self) -> None:
        self._stop_event.set()
        if self._tick_task is not None:
            self._tick_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._tick_task

        # Wake any waiting clients cleanly
        for events in list(self._waiters.values()):
            for ev in events:
                ev.set()

        # Terminate daemon-owned job subprocesses on explicit shutdown
        for jid, proc in list(self._procs.items()):
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        for task in list(self._job_tasks.values()):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

        with contextlib.suppress(OSError):
            if self.socket_path.exists():
                self.socket_path.unlink()
        with contextlib.suppress(OSError):
            if self.pid_path.exists() and self.pid_path.read_text().strip() == str(os.getpid()):
                self.pid_path.unlink()

    def _recover_on_startup(self) -> list[Job]:
        """Reconcile stale running jobs/leases left over from a previous daemon restart."""
        now = now_local()
        adopted: list[Job] = []
        for job in self.db.list_jobs(statuses={JobStatus.RUNNING}):
            if job.mode == JobMode.JOB:
                if is_pid_alive(job.pid):
                    adopted.append(job)
                else:
                    job.status = JobStatus.FAILED
                    job.finished_at = now
                    job.status_reason = "daemon restarted while job was running"
                    self.db.update_job(job)
            else:
                # Lease: keep alive if PID is still alive and within TTL; else expire
                expired = self._is_lease_expired(job, now)
                dead_pid = job.pid is not None and not is_pid_alive(job.pid)
                if expired or dead_pid:
                    job.status = JobStatus.EXPIRED
                    job.finished_at = now
                    job.status_reason = "lease owner gone on daemon restart"
                    self.db.update_job(job)
        return adopted

    async def _watch_adopted_job(self, job_id: str, pid: int) -> None:
        """Monitor a still-running JOB PID inherited across a daemon restart."""
        try:
            while not self._stop_event.is_set() and is_pid_alive(pid):
                await asyncio.sleep(1.5)
            if self._stop_event.is_set() or job_id in self._relocating:
                return
            async with self._lock:
                if job_id in self._relocating:
                    return
                cur = self.db.get_job(job_id)
                if cur and cur.status == JobStatus.RUNNING:
                    cur.finished_at = now_local()
                    cur.status = JobStatus.COMPLETED
                    cur.relocate_requested_target = None
                    cur.relocate_reason = ""
                    cur.status_reason = "completed (adopted across daemon restart)"
                    self.db.update_job(cur)
                    if self.config.notify_on_complete:
                        _send_macos_notification("shed", f"{cur.name} finished")
        except asyncio.CancelledError:
            raise
        finally:
            if self._job_tasks.get(job_id) is asyncio.current_task():
                self._job_tasks.pop(job_id, None)
            if job_id not in self._relocating:
                self._notify_waiters(job_id)
                await self._schedule_tick()

    def _is_lease_expired(self, job: Job, now: datetime) -> bool:
        if job.id in self._socket_held:
            return False
        ref = job.last_heartbeat or job.started_at or job.created_at
        if ref is None:
            return False
        return (now - ref) > timedelta(minutes=max(1.0, job.ttl_minutes))

    def _notify_waiters(self, job_id: str) -> None:
        for ev in self._waiters.get(job_id, []):
            ev.set()

    async def _tick_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(max(0.2, self.config.tick_interval_seconds))
                await self._reap_and_telemetry()
                await self._schedule_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Never let a transient telemetry error kill the daemon loop
                await asyncio.sleep(1.0)

    async def _reap_and_telemetry(self) -> None:
        """Update live RSS memory for running jobs and reap dead/expired leases."""
        async with self._lock:
            now = now_local()
            for job in self.db.list_jobs(statuses={JobStatus.RUNNING}):
                changed = False
                if job.pid:
                    if is_pid_alive(job.pid):
                        rss = get_process_tree_rss_gb(job.pid)
                        if rss != job.actual_rss_gb:
                            job.actual_rss_gb = rss
                            if rss > job.peak_rss_gb:
                                job.peak_rss_gb = rss
                            changed = True
                    elif job.mode == JobMode.LEASE and job.id not in self._socket_held:
                        job.status = JobStatus.EXPIRED
                        job.finished_at = now
                        job.status_reason = f"owner PID {job.pid} exited"
                        changed = True

                if job.mode == JobMode.LEASE and job.status == JobStatus.RUNNING:
                    if self._is_lease_expired(job, now):
                        job.status = JobStatus.EXPIRED
                        job.finished_at = now
                        job.status_reason = f"lease TTL ({job.ttl_minutes:.0f}m) expired"
                        changed = True

                if changed:
                    self.db.update_job(job)
                    if job.status != JobStatus.RUNNING:
                        self._notify_waiters(job.id)

    async def _schedule_tick(self) -> SchedulePlan:
        """Run the scheduling algorithm, wake/defer jobs, and start fitting items."""
        async with self._lock:
            now = now_local()
            running = self.db.list_jobs(statuses={JobStatus.RUNNING})
            waiting = self.db.list_jobs(statuses={JobStatus.QUEUED, JobStatus.DEFERRED})
            paused = self.db.is_paused()

            snap = get_system_snapshot(
                self.config,
                running,
                paused=paused,
                daemon_pid=os.getpid(),
                use_macos_pressure=self.use_macos_pressure,
            )

            plan = plan_schedule(
                running_jobs=running,
                waiting_jobs=waiting,
                config=self.config,
                now=now,
                system_free_pct=snap.memory_free_pct,
                paused=paused,
            )

            # 1. Wake deferred jobs whose window opened
            for job in plan.to_wake:
                job.status = JobStatus.QUEUED
                job.not_before = None
                job.status_reason = "window opened"
                self.db.update_job(job)

            # 2. Auto-defer overflowing low-priority overnight jobs to tomorrow night
            for job, next_start, next_end in plan.to_defer:
                job.status = JobStatus.DEFERRED
                job.not_before = next_start
                job.deadline = next_end
                job.deferred_count += 1
                job.status_reason = f"tonight full → pushed to {next_start.strftime('%m/%d %H:%M')}"
                self.db.update_job(job)
                self._notify_waiters(job.id)

            # 3. Dispatch jobs/leases selected to start now
            for job in plan.to_start:
                assigned = plan.assigned_targets.get(job.id, "local")
                job.status = JobStatus.RUNNING
                job.assigned_target = assigned
                job.started_at = now
                job.last_heartbeat = now
                job.status_reason = f"granted ({assigned})"
                if job.mode == JobMode.JOB:
                    log_file = self.logs_dir / f"{job.id}.log"
                    job.log_path = str(log_file)
                self.db.update_job(job)
                self._notify_waiters(job.id)

                if job.mode == JobMode.JOB:
                    task = asyncio.create_task(self._run_managed_job(job.id))
                    self._job_tasks[job.id] = task

            # 3b. Record cut-in/backfill delay accumulated on still-waiting jobs
            if plan.bypass_increments:
                waiting_by_id = {j.id: j for j in waiting}
                for jid, delta_min in plan.bypass_increments.items():
                    wjob = waiting_by_id.get(jid)
                    if wjob and wjob.status == JobStatus.QUEUED and delta_min > 0:
                        wjob.bypassed_minutes = round(wjob.bypassed_minutes + delta_min, 2)
                        self.db.update_job(wjob)

            # 3c. Trigger safe automatic migrations for blocked pinned jobs
            migrations_to_run: list[tuple[str, str, str]] = []
            for mjob, dest_dev, mreason in plan.to_migrate:
                if mjob.id not in self._relocating:
                    self._relocating.add(mjob.id)
                    migrations_to_run.append((mjob.id, dest_dev, mreason))

            # Recompute clean post-dispatch plan for status queries
            running_after = self.db.list_jobs(statuses={JobStatus.RUNNING})
            waiting_after = self.db.list_jobs(statuses={JobStatus.QUEUED, JobStatus.DEFERRED})
            self._last_plan = plan_schedule(
                running_jobs=running_after,
                waiting_jobs=waiting_after,
                config=self.config,
                now=now,
                system_free_pct=snap.memory_free_pct,
                paused=paused,
            )
            result_plan = self._last_plan

        for m_id, m_dest, m_reason in migrations_to_run:
            asyncio.create_task(self._auto_migrate_job(m_id, m_dest, m_reason))

        return result_plan

    async def _auto_migrate_job(self, job_id: str, dest: str, reason: str) -> None:
        """Background wrapper for automatic scheduler-triggered migrations."""
        try:
            if dest == "colab":
                ok, _err = await async_check_colab_health(self.config)
                if not ok:
                    return
            await self._execute_managed_job_relocation(job_id, dest, reason, already_marked=True)
        except Exception:
            pass
        finally:
            self._relocating.discard(job_id)

    async def _execute_managed_job_relocation(
        self,
        job_id: str,
        dest: str,
        reason: str,
        *,
        already_marked: bool = False,
    ) -> Job | None:
        """Gracefully stop a running managed JOB, pin it to `dest`, and re-queue it."""
        if not already_marked:
            self._relocating.add(job_id)
        try:
            job = self.db.get_job(job_id)
            if not job or job.status != JobStatus.RUNNING or job.mode != JobMode.JOB:
                return job

            old_dev = job.assigned_target or "local"
            proc = self._procs.get(job_id)
            old_task = self._job_tasks.get(job_id)

            # Gracefully SIGTERM process group so checkpoint-aware scripts can flush state
            pid_to_signal: int | None = None
            if proc and proc.returncode is None:
                pid_to_signal = proc.pid
            elif job.pid and is_pid_alive(job.pid):
                pid_to_signal = job.pid

            if pid_to_signal is not None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(os.getpgid(pid_to_signal), signal.SIGTERM)

            if proc and proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
            elif pid_to_signal is not None:
                for _ in range(15):
                    if not is_pid_alive(pid_to_signal):
                        break
                    await asyncio.sleep(0.2)

            if old_task is not None and not old_task.done():
                old_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await old_task

            self._procs.pop(job_id, None)
            self._job_tasks.pop(job_id, None)

            # Append relocation handoff marker to log file
            if job.log_path:
                log_path = Path(job.log_path)
                with contextlib.suppress(OSError):
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("ab") as lf:
                        marker = (
                            f"\n{'=' * 60}\n"
                            f"[shed] relocated {job.id} from {old_dev.upper()} -> {dest.upper()}: {reason}\n"
                            f"[shed] re-queued at {now_local().isoformat()}\n"
                            f"{'=' * 60}\n"
                        ).encode()
                        lf.write(marker)

            async with self._lock:
                cur = self.db.get_job(job_id)
                if not cur:
                    return None
                cur.target = ComputeTarget(dest)
                cur.assigned_target = None
                cur.status = JobStatus.QUEUED
                cur.started_at = None
                cur.finished_at = None
                cur.pid = None
                cur.exit_code = None
                cur.relocate_requested_target = None
                cur.relocate_reason = ""
                cur.migration_count += 1
                cur.status_reason = f"relocated {old_dev}→{dest}" + (f" ({reason})" if reason else "")
                self.db.update_job(cur)
        finally:
            if not already_marked:
                self._relocating.discard(job_id)

        self._relocating.discard(job_id)
        await self._schedule_tick()
        self._notify_waiters(job_id)
        return self.db.get_job(job_id)

    async def _run_managed_job(self, job_id: str) -> None:
        """Launch and supervise a daemon-owned JOB (local or Google Colab)."""
        job = self.db.get_job(job_id)
        if not job or not job.command:
            return

        log_path = Path(job.log_path or (self.logs_dir / f"{job.id}.log"))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cwd = job.cwd if (job.cwd and Path(job.cwd).exists()) else str(Path.home())
        assigned = job.assigned_target or "local"
        temp_wrapper: Path | None = None
        proc: asyncio.subprocess.Process | None = None

        try:
            colab_argv: list[str] | None = None
            if assigned == "colab":
                colab_argv, temp_wrapper = build_colab_exec_argv(
                    job, self.config, self.home
                )

            with log_path.open("ab") as lf:
                accel_info = ""
                if assigned == "colab":
                    gpu_tier = effective_colab_gpu(job, self.config)
                    accel_info = f" ({gpu_tier or 'CPU'})"
                header = (
                    f"[shed] starting job {job.id} ({job.name}) on {assigned.upper()}{accel_info}\n"
                    f"[shed] cwd: {cwd}\n"
                    f"[shed] cmd: {job.command}\n"
                    f"[shed] started: {now_local().isoformat()}\n"
                    f"{'-' * 60}\n"
                ).encode()
                lf.write(header)
                lf.flush()

                if colab_argv is not None:
                    proc = await asyncio.create_subprocess_exec(
                        *colab_argv,
                        cwd=cwd,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                else:
                    proc = await asyncio.create_subprocess_shell(
                        job.command,
                        cwd=cwd,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                self._procs[job_id] = proc
                async with self._lock:
                    cur = self.db.get_job(job_id)
                    if cur:
                        cur.pid = proc.pid
                        self.db.update_job(cur)

                rc = await proc.wait()
                if job_id in self._relocating:
                    return
                footer = f"\n{'-' * 60}\n[shed] exited with code {rc} at {now_local().isoformat()}\n".encode()
                lf.write(footer)
                lf.flush()

            if job_id in self._relocating:
                return

            colab_err: str | None = None
            if rc != 0 and assigned == "colab":
                tail_text = log_path.read_text(errors="replace")[-4000:]
                if is_colab_infra_error(tail_text):
                    colab_err = extract_colab_error(tail_text)

            async with self._lock:
                if job_id in self._relocating:
                    return
                cur = self.db.get_job(job_id)
                if cur and cur.status == JobStatus.RUNNING:
                    cur.exit_code = rc
                    cur.finished_at = now_local()
                    cur.status = JobStatus.COMPLETED if rc == 0 else JobStatus.FAILED
                    cur.relocate_requested_target = None
                    cur.relocate_reason = ""
                    if colab_err:
                        cur.status_reason = f"colab error: {colab_err}"
                    else:
                        cur.status_reason = "completed" if rc == 0 else f"exit code {rc}"
                    self.db.update_job(cur)
                    if self.config.notify_on_complete:
                        if colab_err:
                            _send_macos_notification("shed", f"{cur.name} Colab error: {colab_err[:80]}")
                        else:
                            state = "finished" if rc == 0 else f"failed (exit {rc})"
                            _send_macos_notification("shed", f"{cur.name} {state}")
        except asyncio.CancelledError:
            if proc and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            raise
        except Exception as exc:
            if job_id in self._relocating:
                return
            async with self._lock:
                if job_id in self._relocating:
                    return
                cur = self.db.get_job(job_id)
                if cur and cur.status == JobStatus.RUNNING:
                    cur.finished_at = now_local()
                    cur.status = JobStatus.FAILED
                    cur.relocate_requested_target = None
                    cur.relocate_reason = ""
                    if assigned == "colab":
                        cur.status_reason = f"colab error: {exc}"
                        if self.config.notify_on_complete:
                            _send_macos_notification("shed", f"{cur.name} Colab error: {str(exc)[:80]}")
                    else:
                        cur.status_reason = f"spawn error: {exc}"
                    self.db.update_job(cur)
        finally:
            if temp_wrapper is not None:
                with contextlib.suppress(OSError):
                    temp_wrapper.unlink()
            if proc is not None and self._procs.get(job_id) is proc:
                self._procs.pop(job_id, None)
            if self._job_tasks.get(job_id) is asyncio.current_task():
                self._job_tasks.pop(job_id, None)
            if job_id not in self._relocating:
                self._notify_waiters(job_id)
                await self._schedule_tick()

    # ------------------------------------------------------------------
    # Client RPC handling
    # ------------------------------------------------------------------

    async def _send_json(self, writer: asyncio.StreamWriter, payload: dict) -> None:
        data = (json.dumps(payload) + "\n").encode()
        writer.write(data)
        await writer.drain()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        held_job_id: str | None = None
        try:
            line = await reader.readline()
            if not line:
                return
            req = json.loads(line.decode())
            op = req.get("op", "")

            if op == "ping":
                await self._send_json(writer, {"ok": True, "pid": os.getpid()})
            elif op == "shutdown":
                await self._send_json(writer, {"ok": True})
                self.request_stop()
            elif op == "status":
                resp = await self._op_status()
                await self._send_json(writer, resp)
            elif op == "acquire":
                held_job_id = await self._op_acquire(req, reader, writer)
            elif op == "wait":
                held_job_id = await self._op_wait(req, reader, writer)
            elif op == "release":
                resp = await self._op_release(req)
                await self._send_json(writer, resp)
            elif op == "submit":
                resp = await self._op_submit(req)
                await self._send_json(writer, resp)
            elif op == "cancel":
                resp = await self._op_cancel(req)
                await self._send_json(writer, resp)
            elif op == "update":
                resp = await self._op_update(req)
                await self._send_json(writer, resp)
            elif op == "move":
                resp = await self._op_move(req)
                await self._send_json(writer, resp)
            elif op == "defer":
                resp = await self._op_defer(req)
                await self._send_json(writer, resp)
            elif op == "undefer":
                resp = await self._op_undefer(req)
                await self._send_json(writer, resp)
            elif op == "pause":
                self.db.set_paused(True)
                await self._schedule_tick()
                await self._send_json(writer, {"ok": True, "paused": True})
            elif op == "resume":
                self.db.set_paused(False)
                await self._schedule_tick()
                await self._send_json(writer, {"ok": True, "paused": False})
            elif op == "heartbeat":
                resp = await self._op_heartbeat(req)
                await self._send_json(writer, resp)
            elif op == "logs":
                resp = self._op_logs(req)
                await self._send_json(writer, resp)
            elif op == "config":
                resp = await self._op_config(req)
                await self._send_json(writer, resp)
            else:
                await self._send_json(writer, {"ok": False, "error": f"unknown op: {op}"})
        except (ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:
            with contextlib.suppress(Exception):
                await self._send_json(writer, {"ok": False, "error": str(exc)})
        finally:
            if held_job_id:
                await self._cleanup_socket_held(held_job_id)
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def _cleanup_socket_held(self, job_id: str) -> None:
        self._socket_held.discard(job_id)
        async with self._lock:
            job = self.db.get_job(job_id)
            if job and job.status == JobStatus.RUNNING:
                job.status = JobStatus.COMPLETED
                job.finished_at = now_local()
                job.status_reason = job.status_reason or "released (client disconnected)"
                self.db.update_job(job)
            elif job and job.status in {JobStatus.QUEUED, JobStatus.DEFERRED}:
                job.status = JobStatus.CANCELLED
                job.finished_at = now_local()
                job.status_reason = "cancelled (waiter disconnected)"
                self.db.update_job(job)
        self._notify_waiters(job_id)
        await self._schedule_tick()

    def _entry_for_job(self, job_id: str) -> dict | None:
        for entry in self._last_plan.ordered_entries:
            if entry.job.id == job_id:
                return entry.to_dict()
        return None

    async def _op_status(self) -> dict[str, Any]:
        plan = await self._schedule_tick()
        running = self.db.list_jobs(statuses={JobStatus.RUNNING})
        history = self.db.list_history(limit=30)
        snap = get_system_snapshot(
            self.config,
            running,
            paused=self.db.is_paused(),
            daemon_pid=os.getpid(),
            use_macos_pressure=self.use_macos_pressure,
        )
        return {
            "ok": True,
            "snapshot": snap.to_dict(),
            "running": [j.to_dict() for j in running],
            "queue": [e.to_dict() for e in plan.ordered_entries],
            "history": [j.to_dict() for j in history],
            "config": self.config.to_dict(),
            "os_memory_blocked": plan.os_memory_blocked,
        }

    def _parse_job_fields(self, req: dict, mode: JobMode) -> Job:
        now = now_local()
        prio = Priority(str(req.get("priority", "normal")).lower())
        target = ComputeTarget(str(req.get("target") or "local").lower())
        colab_gpu = validate_colab_gpu(req.get("colab_gpu"))
        est_raw = req.get("est_minutes", 15.0)
        est_min = parse_duration_minutes(est_raw) if isinstance(est_raw, str) else float(est_raw)
        mem_gb = float(req.get("memory_gb", 4.0))
        if mem_gb <= 0:
            raise ValueError("memory_gb must be positive")
        gpu_flag = bool(req.get("gpu", False))
        if colab_gpu is not None and target == ComputeTarget.COLAB:
            gpu_flag = True
        deadline_raw = req.get("deadline")
        deadline = parse_deadline(
            deadline_raw,
            now=now,
            night_start=self.config.night_window_start,
            night_end=self.config.night_window_end,
        )
        not_before_raw = req.get("not_before")
        not_before = parse_deadline(
            not_before_raw,
            now=now,
            night_start=self.config.night_window_start,
            night_end=self.config.night_window_end,
        )
        deferrable = req.get("deferrable")
        if deferrable is None:
            deferrable = prio == Priority.LOW

        status = JobStatus.DEFERRED if (not_before and not_before > now) else JobStatus.QUEUED
        return Job(
            id=generate_job_id(),
            name=str(req.get("name") or "unnamed-run"),
            source=str(req.get("source") or "cli"),
            mode=mode,
            priority=prio,
            memory_gb=round(mem_gb, 2),
            gpu=gpu_flag,
            target=target,
            colab_gpu=colab_gpu,
            est_minutes=round(est_min, 2),
            deadline=deadline,
            not_before=not_before,
            deferrable=bool(deferrable),
            migratable=bool(req.get("migratable", False)),
            status=status,
            command=req.get("command"),
            cwd=req.get("cwd"),
            notes=str(req.get("notes") or ""),
            created_at=now,
            last_heartbeat=now,
            ttl_minutes=float(req.get("ttl_minutes") or self.config.default_lease_ttl_minutes),
            pid=req.get("pid"),
        )

    async def _verify_colab_if_needed(self, job: Job) -> str | None:
        """Check Colab availability before accepting Colab or Colab-prioritized GPU requests."""
        if job.target == ComputeTarget.COLAB:
            ok, err = await async_check_colab_health(self.config)
            return None if ok else err
        if (
            job.target == ComputeTarget.AUTO
            and self.config.colab_enabled
            and self.config.colab_slots > 0
            and self.config.colab_prefer_for_gpu
            and (job.gpu or job.colab_gpu is not None)
        ):
            ok, err = await async_check_colab_health(self.config)
            return None if ok else err
        return None

    async def _op_acquire(
        self,
        req: dict,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> str | None:
        hold_socket = bool(req.get("hold_socket", False))
        wait_seconds = req.get("wait_seconds")  # None = wait forever, 0 = don't wait

        job = self._parse_job_fields(req, mode=JobMode.LEASE)
        colab_err = await self._verify_colab_if_needed(job)
        if colab_err:
            await self._send_json(
                writer,
                {
                    "ok": False,
                    "event": "colab_error",
                    "colab_error": colab_err,
                    "error": f"Google Colab GPU is unavailable: {colab_err}",
                },
            )
            return None

        if hold_socket:
            self._socket_held.add(job.id)
        self.db.create_job(job)
        await self._schedule_tick()

        return await self._await_grant_and_hold(
            job.id,
            reader=reader,
            writer=writer,
            hold_socket=hold_socket,
            wait_seconds=wait_seconds,
        )

    async def _op_wait(
        self,
        req: dict,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> str | None:
        job_id = str(req.get("job_id") or "")
        job = self.db.get_job(job_id)
        if not job:
            await self._send_json(writer, {"ok": False, "error": f"job not found: {job_id}"})
            return None
        hold_socket = bool(req.get("hold_socket", False))
        if hold_socket:
            self._socket_held.add(job.id)
        return await self._await_grant_and_hold(
            job.id,
            reader=reader,
            writer=writer,
            hold_socket=hold_socket,
            wait_seconds=req.get("wait_seconds"),
        )

    async def _await_grant_and_hold(
        self,
        job_id: str,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        hold_socket: bool,
        wait_seconds: float | None,
    ) -> str | None:
        ev = asyncio.Event()
        self._waiters.setdefault(job_id, []).append(ev)

        try:
            job = self.db.get_job(job_id)
            if not job:
                await self._send_json(writer, {"ok": False, "error": "job disappeared"})
                return None

            # If not yet granted, inform client of initial queue position
            if job.status in {JobStatus.QUEUED, JobStatus.DEFERRED}:
                entry = self._entry_for_job(job.id)
                movable = self._find_movable_for_job(job)
                payload: dict[str, Any] = {
                    "ok": True,
                    "event": "queued",
                    "job": job.to_dict(),
                    "entry": entry,
                    "message": self._queued_message(job, entry, movable),
                }
                if movable:
                    payload["movable_jobs"] = movable
                await self._send_json(writer, payload)

                if wait_seconds is not None and float(wait_seconds) <= 0:
                    return job.id if hold_socket else None

                deadline_mono = (
                    asyncio.get_running_loop().time() + float(wait_seconds)
                    if wait_seconds is not None
                    else None
                )

                # Wait until granted, cancelled, timed out, or client disconnects
                eof_task = asyncio.create_task(reader.readline()) if hold_socket else None
                try:
                    while True:
                        job = self.db.get_job(job_id)
                        if not job or job.status not in {JobStatus.QUEUED, JobStatus.DEFERRED}:
                            break

                        ev.clear()
                        wait_task = asyncio.create_task(ev.wait())
                        tasks = [wait_task] + ([eof_task] if eof_task else [])
                        timeout = None
                        if deadline_mono is not None:
                            timeout = max(0.0, deadline_mono - asyncio.get_running_loop().time())
                            if timeout == 0:
                                wait_task.cancel()
                                break

                        done, _pending = await asyncio.wait(
                            tasks,
                            timeout=timeout,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not done:
                            wait_task.cancel()
                            break
                        if eof_task and eof_task in done:
                            # Client disconnected or sent message while queued
                            wait_task.cancel()
                            raw = eof_task.result()
                            if not raw:
                                return job_id
                            eof_task = asyncio.create_task(reader.readline())
                finally:
                    if eof_task and not eof_task.done():
                        eof_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await eof_task

            job = self.db.get_job(job_id)
            if not job:
                await self._send_json(writer, {"ok": False, "error": "job not found"})
                return None

            if job.status == JobStatus.RUNNING:
                assigned = job.assigned_target or "local"
                if assigned == "colab":
                    gpu_tier = effective_colab_gpu(job, self.config)
                    accel = f"GPU {gpu_tier}" if gpu_tier else "CPU"
                    grant_msg = (
                        f"GRANTED ({job.id}) on COLAB ({accel}): "
                        "You have a Colab cloud slot (0 local RAM/GPU used). Go ahead."
                    )
                else:
                    grant_msg = (
                        f"GRANTED ({job.id}): You have system resources "
                        f"({job.memory_gb:g} GB"
                        f"{' + GPU' if job.gpu else ''}). Go ahead."
                    )
                await self._send_json(
                    writer,
                    {
                        "ok": True,
                        "event": "granted",
                        "job": job.to_dict(),
                        "assigned_target": assigned,
                        "message": grant_msg,
                    },
                )
                if not hold_socket:
                    return None

                # Keep socket open until explicit release or EOF (crash-safe!)
                while True:
                    raw = await reader.readline()
                    if not raw:
                        return job_id
                    msg = json.loads(raw.decode())
                    mop = msg.get("op")
                    if mop == "update_pid":
                        cur = self.db.get_job(job_id)
                        if cur:
                            cur.pid = msg.get("pid")
                            cur.last_heartbeat = now_local()
                            self.db.update_job(cur)
                        await self._send_json(writer, {"ok": True})
                    elif mop == "heartbeat":
                        cur = self.db.get_job(job_id)
                        if cur:
                            cur.last_heartbeat = now_local()
                            self.db.update_job(cur)
                        await self._send_json(writer, {"ok": True})
                    elif mop == "release":
                        await self._finish_lease(
                            job_id,
                            status=JobStatus(msg.get("status", "completed")),
                            exit_code=msg.get("exit_code"),
                            reason=str(msg.get("reason") or "released"),
                        )
                        self._socket_held.discard(job_id)
                        await self._send_json(writer, {"ok": True, "event": "released"})
                        return None

            if job.status in {JobStatus.QUEUED, JobStatus.DEFERRED}:
                entry = self._entry_for_job(job.id)
                movable = self._find_movable_for_job(job)
                payload = {
                    "ok": True,
                    "event": "waiting",
                    "job": job.to_dict(),
                    "entry": entry,
                    "message": self._queued_message(job, entry, movable),
                }
                if movable:
                    payload["movable_jobs"] = movable
                await self._send_json(writer, payload)
                return None

            # Cancelled / failed / expired while waiting
            err_payload: dict[str, Any] = {
                "ok": False,
                "event": str(job.status),
                "job": job.to_dict(),
                "error": f"slot ended with status={job.status}: {job.status_reason}",
            }
            if job.status_reason.startswith("colab error:"):
                err_payload["colab_error"] = job.status_reason.removeprefix("colab error:").strip()
            await self._send_json(writer, err_payload)
            return None
        finally:
            lst = self._waiters.get(job_id)
            if lst and ev in lst:
                lst.remove(ev)
                if not lst:
                    self._waiters.pop(job_id, None)

    def _find_movable_for_job(self, waiting_job: Job) -> list[dict[str, Any]]:
        """List running `target=auto` jobs currently occupying the device `waiting_job` needs."""
        if waiting_job.target == ComputeTarget.COLAB:
            wanted_dev, alt_dev = "colab", "local"
        elif waiting_job.target == ComputeTarget.LOCAL:
            wanted_dev, alt_dev = "local", "colab"
        else:
            return []

        movable: list[dict[str, Any]] = []
        for r in self.db.list_jobs(statuses={JobStatus.RUNNING}):
            if r.id == waiting_job.id:
                continue
            r_dev = r.assigned_target or ("colab" if r.target == ComputeTarget.COLAB else "local")
            if r_dev == wanted_dev and r.target == ComputeTarget.AUTO:
                movable.append(
                    {
                        "id": r.id,
                        "name": r.name,
                        "mode": str(r.mode),
                        "assigned_target": r_dev,
                        "suggested_target": alt_dev,
                        "migratable": r.migratable,
                        "priority": str(r.priority),
                    }
                )
        return movable

    @staticmethod
    def _queued_message(
        job: Job,
        entry: dict | None,
        movable: list[dict[str, Any]] | None = None,
    ) -> str:
        if not entry:
            msg = f"Queued ({job.id}). Waiting for resources."
        else:
            rank = entry.get("rank", "?")
            reason = entry.get("score_reason", "")
            eta = entry.get("eta_start") or "soon"
            if isinstance(eta, str) and "T" in eta:
                eta = eta.split("T", 1)[1][:5]
            msg = f"Queued ({job.id}) at #{rank} · ETA start {eta} · {reason}"
            if entry.get("should_defer"):
                msg += " · Tonight is full for low-priority work (consider `shed submit --deferrable` for tomorrow night)"
        if movable:
            first = movable[0]
            msg += (
                f" · Flexible job {first['id']} ({first['name']}) is on {first['assigned_target']} "
                f"(can move via `shed move {first['id']} {first['suggested_target']}`)"
            )
        return msg

    async def _finish_lease(
        self,
        job_id: str,
        status: JobStatus = JobStatus.COMPLETED,
        exit_code: int | None = None,
        reason: str = "released",
    ) -> Job | None:
        async with self._lock:
            job = self.db.get_job(job_id)
            if not job:
                return None
            job.status = status
            job.finished_at = now_local()
            job.relocate_requested_target = None
            job.relocate_reason = ""
            if exit_code is not None:
                job.exit_code = exit_code
            job.status_reason = reason
            self.db.update_job(job)
        self._notify_waiters(job.id)
        await self._schedule_tick()
        return job

    async def _op_release(self, req: dict) -> dict:
        if req.get("all"):
            released = []
            for job in self.db.list_jobs(statuses={JobStatus.RUNNING}):
                if job.mode == JobMode.LEASE:
                    await self._finish_lease(job.id, JobStatus.COMPLETED, reason="released (--all)")
                    released.append(job.id)
            return {"ok": True, "released": released}

        job_id = str(req.get("job_id") or "")
        job = self.db.get_job(job_id)
        if not job:
            return {"ok": False, "error": f"job not found: {job_id}"}
        status = JobStatus(str(req.get("status") or "completed"))
        updated = await self._finish_lease(
            job.id,
            status=status,
            exit_code=req.get("exit_code"),
            reason=str(req.get("reason") or "released"),
        )
        return {"ok": True, "job": updated.to_dict() if updated else None}

    async def _op_submit(self, req: dict) -> dict:
        if not req.get("command"):
            return {"ok": False, "error": "command is required for submit"}
        job = self._parse_job_fields(req, mode=JobMode.JOB)
        colab_err = await self._verify_colab_if_needed(job)
        if colab_err:
            return {
                "ok": False,
                "event": "colab_error",
                "colab_error": colab_err,
                "error": f"Google Colab GPU is unavailable: {colab_err}",
            }
        self.db.create_job(job)
        await self._schedule_tick()
        fresh = self.db.get_job(job.id) or job
        entry = self._entry_for_job(fresh.id)
        resp: dict[str, Any] = {
            "ok": True,
            "job": fresh.to_dict(),
            "entry": entry,
        }
        if fresh.status in {JobStatus.QUEUED, JobStatus.DEFERRED}:
            movable = self._find_movable_for_job(fresh)
            if movable:
                resp["movable_jobs"] = movable
        return resp

    async def _op_cancel(self, req: dict) -> dict:
        job_id = str(req.get("job_id") or "")
        job = self.db.get_job(job_id)
        if not job:
            return {"ok": False, "error": f"job not found: {job_id}"}

        # If daemon-managed (or adopted) subprocess is running, terminate its process group
        proc = self._procs.get(job.id)
        if proc and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        elif job.mode == JobMode.JOB and job.pid and is_pid_alive(job.pid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(os.getpgid(job.pid), signal.SIGTERM)

        async with self._lock:
            cur = self.db.get_job(job.id)
            if cur:
                cur.status = JobStatus.CANCELLED
                cur.finished_at = now_local()
                cur.relocate_requested_target = None
                cur.relocate_reason = ""
                cur.status_reason = str(req.get("reason") or "cancelled by user")
                self.db.update_job(cur)
                job = cur
        self._notify_waiters(job.id)
        await self._schedule_tick()
        return {"ok": True, "job": job.to_dict()}

    async def _op_update(self, req: dict) -> dict:
        job_id = str(req.get("job_id") or "")
        job = self.db.get_job(job_id)
        if not job:
            return {"ok": False, "error": f"job not found: {job_id}"}

        now = now_local()
        if "priority" in req and req["priority"] is not None:
            val = str(req["priority"]).lower()
            if val == "up":
                job.priority = job.priority.bump_up()
            elif val == "down":
                job.priority = job.priority.bump_down()
            else:
                job.priority = Priority(val)
        if "deadline" in req:
            job.deadline = parse_deadline(
                req["deadline"],
                now=now,
                night_start=self.config.night_window_start,
                night_end=self.config.night_window_end,
            )
        if "memory_gb" in req and req["memory_gb"] is not None:
            job.memory_gb = round(float(req["memory_gb"]), 2)
        if "est_minutes" in req and req["est_minutes"] is not None:
            est_raw = req["est_minutes"]
            job.est_minutes = (
                parse_duration_minutes(est_raw) if isinstance(est_raw, str) else float(est_raw)
            )
        if "gpu" in req and req["gpu"] is not None:
            job.gpu = bool(req["gpu"])
        if "target" in req and req["target"] is not None:
            job.target = ComputeTarget(str(req["target"]).lower())
        if "colab_gpu" in req:
            job.colab_gpu = validate_colab_gpu(req["colab_gpu"])
        if "deferrable" in req and req["deferrable"] is not None:
            job.deferrable = bool(req["deferrable"])
        if "migratable" in req and req["migratable"] is not None:
            job.migratable = bool(req["migratable"])
        if "notes" in req and req["notes"] is not None:
            job.notes = str(req["notes"])

        self.db.update_job(job)
        await self._schedule_tick()
        return {"ok": True, "job": job.to_dict(), "entry": self._entry_for_job(job.id)}

    def _pick_auto_move_candidate(self, dest: str) -> Job | None:
        """Pick the best flexible (`target=auto`) job currently occupying the opposite device."""
        from_dev = "colab" if dest == "local" else "local"
        now = now_local()

        def _elapsed(j: Job) -> float:
            if j.started_at is None:
                return 0.0
            return max(0.0, (now - j.started_at).total_seconds() / 60.0)

        running_on_src = [
            j
            for j in self.db.list_jobs(statuses={JobStatus.RUNNING})
            if (j.assigned_target or "local") == from_dev
            and j.target == ComputeTarget.AUTO
        ]
        if running_on_src:
            def _rank_key(j: Job) -> tuple[int, int, float]:
                if j.mode == JobMode.JOB and j.migratable:
                    grp = 0
                elif j.mode == JobMode.LEASE and j.id not in self._socket_held:
                    grp = 1
                elif j.mode == JobMode.LEASE:
                    grp = 2
                else:
                    grp = 3
                return (grp, j.priority.rank, _elapsed(j))

            running_on_src.sort(key=_rank_key)
            return running_on_src[0]

        # Otherwise check queued `target=auto` jobs currently planned for `from_dev`
        for entry in self._last_plan.ordered_entries:
            if entry.planned_target == from_dev and entry.job.target == ComputeTarget.AUTO:
                fresh = self.db.get_job(entry.job.id)
                if fresh and fresh.status in {JobStatus.QUEUED, JobStatus.DEFERRED}:
                    return fresh
        return None

    async def _op_move(self, req: dict) -> dict[str, Any]:
        """Move a job/lease between `local` and `colab` (queued, migratable, or yield request)."""
        dest = str(req.get("target") or "").strip().lower()
        if dest not in {"local", "colab"}:
            return {"ok": False, "error": "target must be 'local' or 'colab'"}

        force = bool(req.get("force", False))
        reason = str(req.get("reason") or "").strip()
        job_id = str(req.get("job_id") or "").strip()

        if job_id:
            job = self.db.get_job(job_id)
            if not job:
                return {"ok": False, "error": f"job not found: {job_id}"}
        else:
            job = self._pick_auto_move_candidate(dest)
            if not job:
                from_dev = "colab" if dest == "local" else "local"
                return {
                    "ok": False,
                    "error": f"no movable (target='auto') job found on {from_dev}",
                }

        if job.status not in {JobStatus.QUEUED, JobStatus.DEFERRED, JobStatus.RUNNING}:
            return {
                "ok": False,
                "error": f"cannot move job {job.id} in terminal status '{job.status}'",
            }

        # Portability guard: do not move a device-pinned job unless forced
        if job.target != ComputeTarget.AUTO and str(job.target) != dest and not force:
            return {
                "ok": False,
                "error": (
                    f"job {job.id} ({job.name}) has target='{job.target}' (not 'auto'). "
                    f"Pass force=True / --force to override."
                ),
            }

        # Already running on the requested destination
        if job.status == JobStatus.RUNNING and (job.assigned_target or "local") == dest:
            if job.relocate_requested_target == dest:
                job.relocate_requested_target = None
                job.relocate_reason = ""
                self.db.update_job(job)
            return {
                "ok": True,
                "action": "already_on_target",
                "job": job.to_dict(),
                "message": f"{job.id} ({job.name}) is already running on {dest}.",
            }

        # Validate destination feasibility before touching the job
        if dest == "colab":
            ok, colab_err = await async_check_colab_health(self.config)
            if not ok:
                return {
                    "ok": False,
                    "event": "colab_error",
                    "colab_error": colab_err,
                    "error": f"Cannot move {job.id} to colab: {colab_err}",
                }
        else:
            if job.memory_gb > self.config.total_memory_gb + 1e-6:
                return {
                    "ok": False,
                    "error": (
                        f"Cannot move {job.id} to local: requires {job.memory_gb:g} GB RAM, "
                        f"exceeding local total ({self.config.total_memory_gb:g} GB)."
                    ),
                }

        # Case 1: Queued or deferred — instant retarget
        if job.status in {JobStatus.QUEUED, JobStatus.DEFERRED}:
            job.target = ComputeTarget(dest)
            job.relocate_requested_target = None
            job.relocate_reason = ""
            job.status_reason = f"target moved → {dest}" + (f" ({reason})" if reason else "")
            self.db.update_job(job)
            await self._schedule_tick()
            fresh = self.db.get_job(job.id) or job
            return {
                "ok": True,
                "action": "retargeted",
                "job": fresh.to_dict(),
                "entry": self._entry_for_job(fresh.id),
                "message": f"Moved queued job {fresh.id} ({fresh.name}) → {dest} (now {fresh.status}).",
            }

        old_dev = job.assigned_target or "local"

        # Case 2: Running daemon-managed JOB
        if job.mode == JobMode.JOB:
            if job.migratable or force:
                fresh = await self._execute_managed_job_relocation(
                    job.id,
                    dest,
                    reason or f"moved from {old_dev} to {dest}",
                )
                fresh = fresh or job
                return {
                    "ok": True,
                    "action": "migrated",
                    "job": fresh.to_dict(),
                    "entry": self._entry_for_job(fresh.id),
                    "message": (
                        f"Migrated running job {fresh.id} ({fresh.name}) from {old_dev} → {dest} "
                        f"(now {fresh.status} on {fresh.assigned_target or 'queue'})."
                    ),
                }

            job.relocate_requested_target = dest
            job.relocate_reason = reason or f"requested move {old_dev} → {dest}"
            self.db.update_job(job)
            return {
                "ok": True,
                "action": "relocate_requested",
                "job": job.to_dict(),
                "message": (
                    f"Recorded relocate request for running job {job.id} ({job.name}) → {dest}. "
                    f"Job is not marked --migratable; pass --force to gracefully stop and restart it on {dest}."
                ),
            }

        # Case 3: Running active session LEASE
        if force and job.id not in self._socket_held:
            async with self._lock:
                cur = self.db.get_job(job.id)
                if cur and cur.status == JobStatus.RUNNING:
                    cur.target = ComputeTarget(dest)
                    cur.assigned_target = None
                    cur.status = JobStatus.QUEUED
                    cur.started_at = None
                    cur.relocate_requested_target = None
                    cur.relocate_reason = ""
                    cur.migration_count += 1
                    cur.status_reason = (
                        f"relocated {old_dev}→{dest}" + (f" ({reason})" if reason else "")
                    )
                    self.db.update_job(cur)
            await self._schedule_tick()
            self._notify_waiters(job.id)
            fresh = self.db.get_job(job.id) or job
            return {
                "ok": True,
                "action": "relocated_lease",
                "job": fresh.to_dict(),
                "entry": self._entry_for_job(fresh.id),
                "message": (
                    f"Relocated lease {fresh.id} ({fresh.name}) from {old_dev} → {dest} "
                    f"(now {fresh.status} on {fresh.assigned_target or 'queue'})."
                ),
            }

        job.relocate_requested_target = dest
        job.relocate_reason = reason or f"another session requested {old_dev}"
        self.db.update_job(job)
        extra = (
            " (cannot force-move an active foreground `shed run` command mid-process)"
            if force and job.id in self._socket_held
            else f" (owning session can accept with `shed move {job.id} {dest} --force` or release its lease)"
        )
        return {
            "ok": True,
            "action": "relocate_requested",
            "job": job.to_dict(),
            "message": f"Requested lease {job.id} ({job.name}) to relocate from {old_dev} → {dest}{extra}.",
        }

    async def _op_defer(self, req: dict) -> dict:
        job_id = str(req.get("job_id") or "")
        job = self.db.get_job(job_id)
        if not job:
            return {"ok": False, "error": f"job not found: {job_id}"}
        if job.status == JobStatus.RUNNING:
            return {"ok": False, "error": "cannot defer a running job; cancel it first"}

        now = now_local()
        next_start, next_end = next_night_window(
            now, self.config.night_window_start, self.config.night_window_end
        )
        job.status = JobStatus.DEFERRED
        job.not_before = next_start
        job.deadline = next_end
        job.deferred_count += 1
        job.status_reason = f"deferred to {next_start.strftime('%m/%d %H:%M')}"
        self.db.update_job(job)
        await self._schedule_tick()
        return {"ok": True, "job": job.to_dict(), "entry": self._entry_for_job(job.id)}

    async def _op_undefer(self, req: dict) -> dict:
        job_id = str(req.get("job_id") or "")
        job = self.db.get_job(job_id)
        if not job:
            return {"ok": False, "error": f"job not found: {job_id}"}
        if job.status == JobStatus.DEFERRED:
            job.status = JobStatus.QUEUED
            job.not_before = None
            job.status_reason = "manually un-deferred"
            self.db.update_job(job)
            await self._schedule_tick()
        return {"ok": True, "job": job.to_dict(), "entry": self._entry_for_job(job.id)}

    async def _op_heartbeat(self, req: dict) -> dict:
        job_id = str(req.get("job_id") or "")
        job = self.db.get_job(job_id)
        if not job:
            return {"ok": False, "error": f"job not found: {job_id}"}
        job.last_heartbeat = now_local()
        if req.get("pid") is not None:
            job.pid = int(req["pid"])
        self.db.update_job(job)
        return {
            "ok": True,
            "job": job.to_dict(),
            "relocate_requested": bool(job.relocate_requested_target),
            "relocate_requested_target": job.relocate_requested_target,
            "relocate_reason": job.relocate_reason,
        }

    def _op_logs(self, req: dict) -> dict:
        job_id = str(req.get("job_id") or "")
        tail = int(req.get("tail", 100))
        job = self.db.get_job(job_id)
        if not job:
            return {"ok": False, "error": f"job not found: {job_id}"}
        if not job.log_path or not Path(job.log_path).exists():
            return {"ok": True, "job": job.to_dict(), "logs": ""}
        lines = Path(job.log_path).read_text(errors="replace").splitlines()
        return {"ok": True, "job": job.to_dict(), "logs": "\n".join(lines[-tail:])}

    async def _op_config(self, req: dict) -> dict:
        updates = req.get("updates") or {}
        if updates:
            data = self.config.to_dict()
            for k, v in updates.items():
                if k == "colab_default_gpu" and v is not None:
                    v = validate_colab_gpu(str(v)) or "T4"
                if k in ShedConfig.__dataclass_fields__:
                    data[k] = v
            self.config = ShedConfig.from_dict(data)
            save_config(self.config, self.home)
            clear_colab_health_cache()
            await self._schedule_tick()
        return {"ok": True, "config": self.config.to_dict()}


def run_daemon_foreground(home: Path | None = None) -> None:
    daemon = ShedDaemon(home=home)
    asyncio.run(daemon.serve_forever())
