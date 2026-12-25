"""macOS + psutil system resource monitoring for shed."""

from __future__ import annotations

import os
import re
import subprocess
import time

import psutil

from shed.config import ShedConfig
from shed.models import Job, SystemSnapshot
from shed.timeparse import now_local

_LAST_MP_TS: float = 0.0
_LAST_MP_PCT: int = 50


def read_macos_memory_free_pct(cache_seconds: float = 2.0) -> int:
    """Read macOS system-wide memory free percentage via `memory_pressure -Q`."""
    global _LAST_MP_TS, _LAST_MP_PCT
    now_mono = time.monotonic()
    if now_mono - _LAST_MP_TS < cache_seconds:
        return _LAST_MP_PCT

    try:
        out = subprocess.check_output(
            ["memory_pressure", "-Q"],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        )
        m = re.search(r"System-wide memory free percentage:\s*(\d+)%", out)
        if m:
            _LAST_MP_PCT = int(m.group(1))
            _LAST_MP_TS = now_mono
            return _LAST_MP_PCT
    except Exception:
        pass

    # Fallback to psutil available percentage
    vm = psutil.virtual_memory()
    _LAST_MP_PCT = max(0, min(100, int(round(100.0 - vm.percent))))
    _LAST_MP_TS = now_mono
    return _LAST_MP_PCT


def pressure_level_from_pct(free_pct: int, min_free_pct: int = 10) -> str:
    if free_pct <= max(5, min_free_pct):
        return "critical"
    if free_pct <= max(18, min_free_pct + 10):
        return "warn"
    return "normal"


def get_process_tree_rss_gb(pid: int | None) -> float:
    """Return total RSS in GB for a PID and its child processes."""
    if not pid:
        return 0.0
    try:
        proc = psutil.Process(pid)
        total_bytes = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total_bytes += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return round(total_bytes / (1024**3), 2)
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return 0.0


def is_pid_alive(pid: int | None) -> bool:
    """Return True if a PID exists and is not a zombie."""
    if not pid or pid <= 0:
        return False
    try:
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def get_system_snapshot(
    config: ShedConfig,
    running_jobs: list[Job],
    paused: bool = False,
    daemon_pid: int | None = None,
    use_macos_pressure: bool = True,
) -> SystemSnapshot:
    vm = psutil.virtual_memory()
    total_gb = round(vm.total / (1024**3), 1)
    avail_gb = round(vm.available / (1024**3), 2)
    used_gb = round(max(0.0, total_gb - avail_gb), 2)

    if use_macos_pressure:
        free_pct = read_macos_memory_free_pct()
    else:
        free_pct = max(0, min(100, int(round(100.0 - vm.percent))))

    pressure = pressure_level_from_pct(free_pct, config.min_free_memory_pct)
    cpu_pct = round(psutil.cpu_percent(interval=None), 1)

    local_running = [
        j for j in running_jobs if (j.assigned_target or "local") == "local"
    ]
    colab_running = [
        j for j in running_jobs if (j.assigned_target or "local") == "colab"
    ]
    reserved_gb = round(sum(j.memory_gb for j in local_running), 2)
    sched_gb = config.schedulable_memory_gb
    free_sched_gb = round(max(0.0, sched_gb - reserved_gb), 2)
    gpu_used = sum(1 for j in local_running if j.gpu)

    return SystemSnapshot(
        total_memory_gb=total_gb,
        used_memory_gb=used_gb,
        available_memory_gb=avail_gb,
        memory_free_pct=free_pct,
        memory_pressure_level=pressure,
        cpu_percent=cpu_pct,
        schedulable_memory_gb=sched_gb,
        reserved_memory_gb=reserved_gb,
        free_schedulable_gb=free_sched_gb,
        gpu_slots_total=config.gpu_slots,
        gpu_slots_used=gpu_used,
        paused=paused,
        timestamp=now_local().isoformat(),
        daemon_pid=daemon_pid or os.getpid(),
        colab_enabled=config.colab_enabled and config.colab_slots > 0,
        colab_slots_total=config.colab_slots if config.colab_enabled else 0,
        colab_slots_used=len(colab_running),
        colab_default_gpu=config.colab_default_gpu,
    )
