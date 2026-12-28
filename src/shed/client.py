"""Synchronous & streaming Unix-socket client for shed + daemon auto-start."""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from shed.colab_runner import build_colab_exec_argv, extract_colab_error, is_colab_infra_error
from shed.config import get_logs_dir, get_pid_path, get_shed_home, get_socket_path, load_config
from shed.models import Job


class ShedClientError(RuntimeError):
    """Raised when the shed daemon cannot be reached or returns an error."""


class ShedClient:
    def __init__(self, home: Path | None = None, auto_start: bool = True):
        self.home = home or get_shed_home()
        self.socket_path = get_socket_path(self.home)
        self.auto_start = auto_start

    def _connect(self, timeout: float | None = 10.0) -> socket.socket:
        if not self.socket_path.exists():
            if self.auto_start:
                ensure_daemon_running(self.home)
            else:
                raise ShedClientError("shed daemon is not running")

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(str(self.socket_path))
            return sock
        except OSError:
            sock.close()
            if self.auto_start:
                ensure_daemon_running(self.home)
                sock2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock2.settimeout(timeout)
                sock2.connect(str(self.socket_path))
                return sock2
            raise ShedClientError("shed daemon is not reachable")

    def request(self, payload: dict[str, Any], timeout: float | None = 10.0) -> dict[str, Any]:
        """Send a single JSON request and return the single JSON response."""
        sock = self._connect(timeout=timeout)
        try:
            sock.sendall((json.dumps(payload) + "\n").encode())
            f = sock.makefile("r", encoding="utf-8")
            line = f.readline()
            if not line:
                raise ShedClientError("empty response from shed daemon")
            return json.loads(line)
        finally:
            sock.close()

    def ping(self) -> bool:
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(1.5)
            sock.connect(str(self.socket_path))
            sock.sendall(b'{"op":"ping"}\n')
            line = sock.makefile("r").readline()
            sock.close()
            return bool(line and json.loads(line).get("ok"))
        except OSError:
            return False

    def status(self) -> dict[str, Any]:
        return self.request({"op": "status"})

    def acquire_nonblocking_or_wait(
        self,
        *,
        name: str,
        source: str = "cli",
        priority: str = "normal",
        memory_gb: float = 4.0,
        gpu: bool = False,
        target: str = "local",
        colab_gpu: str | None = None,
        est_minutes: float | str = 15.0,
        deadline: str | None = None,
        deferrable: bool | None = None,
        ttl_minutes: float | None = None,
        pid: int | None = None,
        notes: str = "",
        wait_seconds: float | None = None,
        on_queued: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Acquire a lease without holding the socket open after grant.

        Ideal for standalone `shed acquire` and MCP tools.
        """
        sock = self._connect(timeout=None)
        try:
            req: dict[str, Any] = {
                "op": "acquire",
                "name": name,
                "source": source,
                "priority": priority,
                "memory_gb": memory_gb,
                "gpu": gpu,
                "target": target,
                "colab_gpu": colab_gpu,
                "est_minutes": est_minutes,
                "deadline": deadline,
                "deferrable": deferrable,
                "ttl_minutes": ttl_minutes,
                "pid": pid,
                "notes": notes,
                "hold_socket": False,
                "wait_seconds": wait_seconds,
            }
            sock.sendall((json.dumps(req) + "\n").encode())
            f = sock.makefile("r", encoding="utf-8")
            last: dict[str, Any] = {}
            while True:
                line = f.readline()
                if not line:
                    break
                msg = json.loads(line)
                last = msg
                ev = msg.get("event")
                if ev == "queued":
                    if on_queued:
                        on_queued(msg)
                    if wait_seconds is not None and wait_seconds <= 0:
                        return msg
                    continue
                return msg
            return last
        finally:
            sock.close()

    def wait_for_lease(
        self,
        job_id: str,
        *,
        wait_seconds: float | None = 30.0,
        on_queued: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        sock = self._connect(timeout=None)
        try:
            req = {
                "op": "wait",
                "job_id": job_id,
                "hold_socket": False,
                "wait_seconds": wait_seconds,
            }
            sock.sendall((json.dumps(req) + "\n").encode())
            f = sock.makefile("r", encoding="utf-8")
            last: dict[str, Any] = {}
            while True:
                line = f.readline()
                if not line:
                    break
                msg = json.loads(line)
                last = msg
                if msg.get("event") == "queued":
                    if on_queued:
                        on_queued(msg)
                    continue
                return msg
            return last
        finally:
            sock.close()

    def run_with_lease(
        self,
        *,
        name: str,
        command: list[str],
        source: str = "cli",
        priority: str = "normal",
        memory_gb: float = 4.0,
        gpu: bool = False,
        target: str = "local",
        colab_gpu: str | None = None,
        est_minutes: float | str = 15.0,
        deadline: str | None = None,
        deferrable: bool | None = None,
        notes: str = "",
        on_queued: Callable[[dict[str, Any]], None] | None = None,
        on_granted: Callable[[dict[str, Any]], None] | None = None,
    ) -> int:
        """Hold a crash-safe streaming lease while executing `command` in the foreground."""
        sock = self._connect(timeout=None)
        f = sock.makefile("r", encoding="utf-8")
        temp_wrapper: Path | None = None
        try:
            req: dict[str, Any] = {
                "op": "acquire",
                "name": name,
                "source": source,
                "priority": priority,
                "memory_gb": memory_gb,
                "gpu": gpu,
                "target": target,
                "colab_gpu": colab_gpu,
                "est_minutes": est_minutes,
                "deadline": deadline,
                "deferrable": deferrable,
                "command": shlex.join(command),
                "cwd": os.getcwd(),
                "notes": notes,
                "hold_socket": True,
                "wait_seconds": None,
            }
            sock.sendall((json.dumps(req) + "\n").encode())

            granted_msg: dict[str, Any] | None = None
            while True:
                line = f.readline()
                if not line:
                    raise ShedClientError("daemon closed connection while waiting for slot")
                msg = json.loads(line)
                ev = msg.get("event")
                if ev == "queued":
                    if on_queued:
                        on_queued(msg)
                    continue
                if ev == "granted":
                    granted_msg = msg
                    if on_granted:
                        on_granted(msg)
                    break
                raise ShedClientError(msg.get("error") or f"lease rejected: {msg}")

            # Run locally or translate to Colab CLI if granted on the `colab` device
            exec_argv = command
            assigned = (granted_msg or {}).get("assigned_target") or (
                (granted_msg or {}).get("job", {}).get("assigned_target") or "local"
            )
            if assigned == "colab":
                granted_job = Job.from_dict(granted_msg["job"])
                cfg = load_config(self.home)
                try:
                    exec_argv, temp_wrapper = build_colab_exec_argv(
                        granted_job, cfg, self.home, command_override=shlex.join(command)
                    )
                except Exception as exc:
                    err_msg = f"colab error: {exc}"
                    try:
                        sock.sendall(
                            (
                                json.dumps(
                                    {
                                        "op": "release",
                                        "status": "failed",
                                        "exit_code": 1,
                                        "reason": err_msg,
                                    }
                                )
                                + "\n"
                            ).encode()
                        )
                        f.readline()
                    except OSError:
                        pass
                    raise ShedClientError(f"Google Colab GPU is unavailable: {exc}") from exc

            captured_stderr: list[str] = []
            if assigned == "colab":
                proc = subprocess.Popen(
                    exec_argv,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            else:
                proc = subprocess.Popen(exec_argv)
            try:
                sock.sendall((json.dumps({"op": "update_pid", "pid": proc.pid}) + "\n").encode())
                f.readline()  # ack
            except OSError:
                pass

            try:
                if assigned == "colab" and proc.stderr is not None:
                    for line in proc.stderr:
                        sys.stderr.write(line)
                        sys.stderr.flush()
                        captured_stderr.append(line)
                rc = proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    rc = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait()

            # Explicitly release with exit code (and exact Colab error if Colab failed)
            status = "completed" if rc == 0 else "failed"
            reason = f"exited with code {rc}"
            if rc != 0 and assigned == "colab" and captured_stderr:
                stderr_text = "".join(captured_stderr)
                if is_colab_infra_error(stderr_text):
                    reason = f"colab error: {extract_colab_error(stderr_text)}"
            try:
                sock.sendall(
                    (
                        json.dumps(
                            {
                                "op": "release",
                                "status": status,
                                "exit_code": rc,
                                "reason": reason,
                            }
                        )
                        + "\n"
                    ).encode()
                )
                f.readline()
            except OSError:
                pass
            return rc
        finally:
            if temp_wrapper is not None:
                try:
                    temp_wrapper.unlink()
                except OSError:
                    pass
            f.close()
            sock.close()

    def release(
        self,
        job_id: str | None = None,
        *,
        all_leases: bool = False,
        status: str = "completed",
        reason: str = "released",
    ) -> dict[str, Any]:
        return self.request(
            {
                "op": "release",
                "job_id": job_id,
                "all": all_leases,
                "status": status,
                "reason": reason,
            }
        )

    def submit(
        self,
        *,
        name: str,
        command: str,
        cwd: str | None = None,
        source: str = "cli",
        priority: str = "normal",
        memory_gb: float = 4.0,
        gpu: bool = False,
        target: str = "local",
        colab_gpu: str | None = None,
        est_minutes: float | str = 15.0,
        deadline: str | None = None,
        not_before: str | None = None,
        deferrable: bool | None = None,
        migratable: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        return self.request(
            {
                "op": "submit",
                "name": name,
                "command": command,
                "cwd": cwd or os.getcwd(),
                "source": source,
                "priority": priority,
                "memory_gb": memory_gb,
                "gpu": gpu,
                "target": target,
                "colab_gpu": colab_gpu,
                "est_minutes": est_minutes,
                "deadline": deadline,
                "not_before": not_before,
                "deferrable": deferrable,
                "migratable": migratable,
                "notes": notes,
            }
        )

    def move(
        self,
        job_id: str | None = None,
        *,
        target: str,
        force: bool = False,
        reason: str = "",
    ) -> dict[str, Any]:
        return self.request(
            {
                "op": "move",
                "job_id": job_id,
                "target": target,
                "force": force,
                "reason": reason,
            }
        )

    def heartbeat(self, job_id: str, pid: int | None = None) -> dict[str, Any]:
        return self.request({"op": "heartbeat", "job_id": job_id, "pid": pid})

    def cancel(self, job_id: str, reason: str = "cancelled by user") -> dict[str, Any]:
        return self.request({"op": "cancel", "job_id": job_id, "reason": reason})

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        return self.request({"op": "update", "job_id": job_id, **fields})

    def defer(self, job_id: str) -> dict[str, Any]:
        return self.request({"op": "defer", "job_id": job_id})

    def undefer(self, job_id: str) -> dict[str, Any]:
        return self.request({"op": "undefer", "job_id": job_id})

    def pause(self) -> dict[str, Any]:
        return self.request({"op": "pause"})

    def resume(self) -> dict[str, Any]:
        return self.request({"op": "resume"})

    def logs(self, job_id: str, tail: int = 100) -> dict[str, Any]:
        return self.request({"op": "logs", "job_id": job_id, "tail": tail})

    def config(self, updates: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request({"op": "config", "updates": updates or {}})

    def shutdown(self) -> dict[str, Any]:
        return self.request({"op": "shutdown"})


def ensure_daemon_running(home: Path | None = None, wait_timeout: float = 5.0) -> bool:
    """Ensure the shed daemon is running, spawning it detached if needed."""
    h = home or get_shed_home()
    probe = ShedClient(home=h, auto_start=False)
    if probe.ping():
        return True

    log_file = get_logs_dir(h) / "daemon.log"
    env = os.environ.copy()
    env["SHED_HOME"] = str(h)

    with log_file.open("ab") as lf:
        subprocess.Popen(
            [sys.executable, "-m", "shed.daemon_entry"],
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )

    deadline = time.monotonic() + wait_timeout
    while time.monotonic() < deadline:
        if probe.ping():
            return True
        time.sleep(0.1)
    raise ShedClientError(
        f"shed daemon failed to start within {wait_timeout:.0f}s (check {log_file})"
    )


def daemon_pid(home: Path | None = None) -> int | None:
    path = get_pid_path(home or get_shed_home())
    if not path.exists():
        return None
    try:
        return int(path.read_text().strip())
    except ValueError:
        return None
