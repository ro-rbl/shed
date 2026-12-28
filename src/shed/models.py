"""Core data models for shed."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum


class Priority(StrEnum):
    URGENT = "urgent"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"

    @property
    def rank(self) -> int:
        return {
            Priority.URGENT: 4,
            Priority.HIGH: 3,
            Priority.NORMAL: 2,
            Priority.LOW: 1,
        }[self]

    def bump_up(self) -> Priority:
        order = [Priority.LOW, Priority.NORMAL, Priority.HIGH, Priority.URGENT]
        idx = order.index(self)
        return order[min(idx + 1, len(order) - 1)]

    def bump_down(self) -> Priority:
        order = [Priority.LOW, Priority.NORMAL, Priority.HIGH, Priority.URGENT]
        idx = order.index(self)
        return order[max(idx - 1, 0)]


class JobMode(StrEnum):
    LEASE = "lease"  # Active Antigravity / Claude Code / CLI session holds resources
    JOB = "job"      # Daemon launches and supervises a command (overnight / deferrable)


class ComputeTarget(StrEnum):
    LOCAL = "local"  # Local Mac resources (RAM + Apple Silicon GPU)
    COLAB = "colab"  # Remote Google Colab VM via google-colab-cli
    AUTO = "auto"    # Portable: run on whichever pool opens up first (prefers local on tie)


VALID_COLAB_GPUS: frozenset[str] = frozenset({"T4", "L4", "G4", "A100", "H100"})


class JobStatus(StrEnum):
    QUEUED = "queued"
    DEFERRED = "deferred"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


ACTIVE_STATUSES = {JobStatus.QUEUED, JobStatus.DEFERRED, JobStatus.RUNNING}
TERMINAL_STATUSES = {
    JobStatus.COMPLETED,
    JobStatus.FAILED,
    JobStatus.CANCELLED,
    JobStatus.EXPIRED,
}


class DeadlineStatus(StrEnum):
    ON_TIME = "on_time"
    TIGHT = "tight"
    AT_RISK = "at_risk"
    WILL_MISS = "will_miss"
    DEFERRED = "deferred"
    NO_DEADLINE = "no_deadline"


def dt_to_iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def iso_to_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s)


@dataclass
class Job:
    id: str
    name: str
    source: str = "cli"  # antigravity | claude-code | cli | manual
    mode: JobMode = JobMode.LEASE
    priority: Priority = Priority.NORMAL
    memory_gb: float = 4.0
    gpu: bool = False
    target: ComputeTarget = ComputeTarget.LOCAL
    assigned_target: str | None = None
    colab_gpu: str | None = None
    est_minutes: float = 15.0
    deadline: datetime | None = None
    not_before: datetime | None = None
    deferrable: bool = False
    deferred_count: int = 0
    migratable: bool = False
    migration_count: int = 0
    relocate_requested_target: str | None = None
    relocate_reason: str = ""
    bypassed_minutes: float = 0.0
    status: JobStatus = JobStatus.QUEUED

    # Command info (for mode=JOB or wrapped `shed run`)
    command: str | None = None
    cwd: str | None = None
    notes: str = ""

    # Runtime / telemetry
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    last_heartbeat: datetime | None = None
    ttl_minutes: float = 180.0
    pid: int | None = None
    actual_rss_gb: float = 0.0
    peak_rss_gb: float = 0.0
    exit_code: int | None = None
    log_path: str | None = None
    status_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "source": self.source,
            "mode": str(self.mode),
            "priority": str(self.priority),
            "memory_gb": self.memory_gb,
            "gpu": self.gpu,
            "target": str(self.target),
            "assigned_target": self.assigned_target,
            "colab_gpu": self.colab_gpu,
            "est_minutes": self.est_minutes,
            "deadline": dt_to_iso(self.deadline),
            "not_before": dt_to_iso(self.not_before),
            "deferrable": self.deferrable,
            "deferred_count": self.deferred_count,
            "migratable": self.migratable,
            "migration_count": self.migration_count,
            "relocate_requested_target": self.relocate_requested_target,
            "relocate_reason": self.relocate_reason,
            "bypassed_minutes": self.bypassed_minutes,
            "status": str(self.status),
            "command": self.command,
            "cwd": self.cwd,
            "notes": self.notes,
            "created_at": dt_to_iso(self.created_at),
            "started_at": dt_to_iso(self.started_at),
            "finished_at": dt_to_iso(self.finished_at),
            "last_heartbeat": dt_to_iso(self.last_heartbeat),
            "ttl_minutes": self.ttl_minutes,
            "pid": self.pid,
            "actual_rss_gb": self.actual_rss_gb,
            "peak_rss_gb": self.peak_rss_gb,
            "exit_code": self.exit_code,
            "log_path": self.log_path,
            "status_reason": self.status_reason,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Job:
        return cls(
            id=d["id"],
            name=d["name"],
            source=d.get("source", "cli"),
            mode=JobMode(d.get("mode", "lease")),
            priority=Priority(d.get("priority", "normal")),
            memory_gb=float(d.get("memory_gb", 4.0)),
            gpu=bool(d.get("gpu", False)),
            target=ComputeTarget(d.get("target", "local")),
            assigned_target=d.get("assigned_target"),
            colab_gpu=d.get("colab_gpu"),
            est_minutes=float(d.get("est_minutes", 15.0)),
            deadline=iso_to_dt(d.get("deadline")),
            not_before=iso_to_dt(d.get("not_before")),
            deferrable=bool(d.get("deferrable", False)),
            deferred_count=int(d.get("deferred_count", 0)),
            migratable=bool(d.get("migratable", False)),
            migration_count=int(d.get("migration_count", 0)),
            relocate_requested_target=d.get("relocate_requested_target"),
            relocate_reason=d.get("relocate_reason", ""),
            bypassed_minutes=float(d.get("bypassed_minutes", 0.0)),
            status=JobStatus(d.get("status", "queued")),
            command=d.get("command"),
            cwd=d.get("cwd"),
            notes=d.get("notes", ""),
            created_at=iso_to_dt(d.get("created_at")),
            started_at=iso_to_dt(d.get("started_at")),
            finished_at=iso_to_dt(d.get("finished_at")),
            last_heartbeat=iso_to_dt(d.get("last_heartbeat")),
            ttl_minutes=float(d.get("ttl_minutes", 180.0)),
            pid=d.get("pid"),
            actual_rss_gb=float(d.get("actual_rss_gb", 0.0)),
            peak_rss_gb=float(d.get("peak_rss_gb", 0.0)),
            exit_code=d.get("exit_code"),
            log_path=d.get("log_path"),
            status_reason=d.get("status_reason", ""),
        )


@dataclass
class ScheduledEntry:
    """Computed scheduling metadata for a queued or deferred job."""

    job: Job
    rank: int
    score: float
    score_reason: str
    eta_start: datetime | None = None
    eta_finish: datetime | None = None
    deadline_status: DeadlineStatus = DeadlineStatus.NO_DEADLINE
    planned_target: str = "local"
    will_backfill: bool = False
    should_defer: bool = False

    def to_dict(self) -> dict:
        return {
            "job": self.job.to_dict(),
            "rank": self.rank,
            "score": round(self.score, 1),
            "score_reason": self.score_reason,
            "eta_start": dt_to_iso(self.eta_start),
            "eta_finish": dt_to_iso(self.eta_finish),
            "deadline_status": str(self.deadline_status),
            "planned_target": self.planned_target,
            "will_backfill": self.will_backfill,
            "should_defer": self.should_defer,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ScheduledEntry:
        return cls(
            job=Job.from_dict(d["job"]),
            rank=int(d["rank"]),
            score=float(d["score"]),
            score_reason=d.get("score_reason", ""),
            eta_start=iso_to_dt(d.get("eta_start")),
            eta_finish=iso_to_dt(d.get("eta_finish")),
            deadline_status=DeadlineStatus(d.get("deadline_status", "no_deadline")),
            planned_target=str(d.get("planned_target", "local")),
            will_backfill=bool(d.get("will_backfill", False)),
            should_defer=bool(d.get("should_defer", False)),
        )


@dataclass
class SystemSnapshot:
    total_memory_gb: float
    used_memory_gb: float
    available_memory_gb: float
    memory_free_pct: int
    memory_pressure_level: str  # normal | warn | critical
    cpu_percent: float
    schedulable_memory_gb: float
    reserved_memory_gb: float
    free_schedulable_gb: float
    gpu_slots_total: int
    gpu_slots_used: int
    paused: bool
    timestamp: str
    daemon_pid: int | None = None
    colab_enabled: bool = False
    colab_slots_total: int = 0
    colab_slots_used: int = 0
    colab_default_gpu: str = "T4"
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> SystemSnapshot:
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in valid})
