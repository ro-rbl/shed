"""Configuration management for shed."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil


def get_shed_home() -> Path:
    """Return the shed data directory (overridable via SHED_HOME)."""
    env = os.environ.get("SHED_HOME")
    if env:
        home = Path(env).expanduser()
    else:
        home = Path.home() / ".local" / "share" / "shed"
    home.mkdir(parents=True, exist_ok=True)
    return home


def get_socket_path(home: Path | None = None) -> Path:
    return (home or get_shed_home()) / "shed.sock"


def get_db_path(home: Path | None = None) -> Path:
    return (home or get_shed_home()) / "shed.db"


def get_pid_path(home: Path | None = None) -> Path:
    return (home or get_shed_home()) / "daemon.pid"


def get_logs_dir(home: Path | None = None) -> Path:
    d = (home or get_shed_home()) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_config_path(home: Path | None = None) -> Path:
    return (home or get_shed_home()) / "config.json"


def detect_total_memory_gb() -> float:
    """Detect total system memory in GB (macOS sysctl with psutil fallback)."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        ).strip()
        return round(int(out) / (1024**3), 1)
    except Exception:
        return round(psutil.virtual_memory().total / (1024**3), 1)


@dataclass
class ShedConfig:
    total_memory_gb: float = 24.0
    reserve_memory_gb: float = 6.0
    gpu_slots: int = 1
    min_free_memory_pct: int = 10
    night_window_start: str = "22:00"
    night_window_end: str = "07:00"
    default_lease_ttl_minutes: float = 180.0
    auto_defer_low_priority: bool = True
    max_short_cutin_minutes: float = 20.0
    colab_enabled: bool = False
    colab_slots: int = 1
    colab_default_gpu: str = "T4"
    colab_prefer_for_gpu: bool = True
    colab_health_check: bool = True
    colab_bin: str = ""
    tick_interval_seconds: float = 1.5
    notify_on_complete: bool = True

    @property
    def schedulable_memory_gb(self) -> float:
        return max(1.0, round(self.total_memory_gb - self.reserve_memory_gb, 2))

    @classmethod
    def default_for_machine(cls) -> ShedConfig:
        total = detect_total_memory_gb()
        reserve = round(max(4.0, total * 0.25), 1)
        if reserve >= total:
            reserve = round(total * 0.2, 1)
        return cls(total_memory_gb=total, reserve_memory_gb=reserve)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["schedulable_memory_gb"] = self.schedulable_memory_gb
        return d

    @classmethod
    def from_dict(cls, data: dict) -> ShedConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def load_config(home: Path | None = None) -> ShedConfig:
    path = get_config_path(home)
    if path.exists():
        try:
            data = json.loads(path.read_text())
            return ShedConfig.from_dict(data)
        except Exception:
            pass
    cfg = ShedConfig.default_for_machine()
    save_config(cfg, home)
    return cfg


def save_config(cfg: ShedConfig, home: Path | None = None) -> Path:
    path = get_config_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Persist only dataclass fields (not computed property)
    data = asdict(cfg)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path
