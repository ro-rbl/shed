"""SQLite persistence layer for shed (WAL mode, crash-safe)."""

from __future__ import annotations

import contextlib
import secrets
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from shed.config import get_db_path
from shed.models import (
    ACTIVE_STATUSES,
    ComputeTarget,
    Job,
    JobMode,
    JobStatus,
    Priority,
    dt_to_iso,
    iso_to_dt,
)
from shed.timeparse import now_local

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'cli',
    mode TEXT NOT NULL DEFAULT 'lease',
    priority TEXT NOT NULL DEFAULT 'normal',
    memory_gb REAL NOT NULL DEFAULT 4.0,
    gpu INTEGER NOT NULL DEFAULT 0,
    target TEXT NOT NULL DEFAULT 'local',
    assigned_target TEXT,
    colab_gpu TEXT,
    est_minutes REAL NOT NULL DEFAULT 15.0,
    deadline TEXT,
    not_before TEXT,
    is_deferrable INTEGER NOT NULL DEFAULT 0,
    deferred_count INTEGER NOT NULL DEFAULT 0,
    is_migratable INTEGER NOT NULL DEFAULT 0,
    migration_count INTEGER NOT NULL DEFAULT 0,
    relocate_requested_target TEXT,
    relocate_reason TEXT NOT NULL DEFAULT '',
    bypassed_minutes REAL NOT NULL DEFAULT 0.0,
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

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def generate_job_id() -> str:
    return f"sh-{secrets.token_hex(3)}"


class ShedDB:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "bypassed_minutes" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN bypassed_minutes REAL NOT NULL DEFAULT 0.0")
            if "target" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN target TEXT NOT NULL DEFAULT 'local'")
            if "assigned_target" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN assigned_target TEXT")
            if "colab_gpu" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN colab_gpu TEXT")
            if "is_migratable" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN is_migratable INTEGER NOT NULL DEFAULT 0")
            if "migration_count" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN migration_count INTEGER NOT NULL DEFAULT 0")
            if "relocate_requested_target" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN relocate_requested_target TEXT")
            if "relocate_reason" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN relocate_reason TEXT NOT NULL DEFAULT ''")

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            name=row["name"],
            source=row["source"],
            mode=JobMode(row["mode"]),
            priority=Priority(row["priority"]),
            memory_gb=float(row["memory_gb"]),
            gpu=bool(row["gpu"]),
            target=ComputeTarget(row["target"]) if "target" in row.keys() and row["target"] else ComputeTarget.LOCAL,
            assigned_target=row["assigned_target"] if "assigned_target" in row.keys() else None,
            colab_gpu=row["colab_gpu"] if "colab_gpu" in row.keys() else None,
            est_minutes=float(row["est_minutes"]),
            deadline=iso_to_dt(row["deadline"]),
            not_before=iso_to_dt(row["not_before"]),
            deferrable=bool(row["is_deferrable"]),
            deferred_count=int(row["deferred_count"]),
            migratable=bool(row["is_migratable"]) if "is_migratable" in row.keys() else False,
            migration_count=int(row["migration_count"]) if "migration_count" in row.keys() else 0,
            relocate_requested_target=row["relocate_requested_target"] if "relocate_requested_target" in row.keys() else None,
            relocate_reason=(row["relocate_reason"] or "") if "relocate_reason" in row.keys() else "",
            bypassed_minutes=float(row["bypassed_minutes"]) if "bypassed_minutes" in row.keys() else 0.0,
            status=JobStatus(row["status"]),
            command=row["command"],
            cwd=row["cwd"],
            notes=row["notes"] or "",
            created_at=iso_to_dt(row["created_at"]),
            started_at=iso_to_dt(row["started_at"]),
            finished_at=iso_to_dt(row["finished_at"]),
            last_heartbeat=iso_to_dt(row["last_heartbeat"]),
            ttl_minutes=float(row["ttl_minutes"]),
            pid=row["pid"],
            actual_rss_gb=float(row["actual_rss_gb"]),
            peak_rss_gb=float(row["peak_rss_gb"]),
            exit_code=row["exit_code"],
            log_path=row["log_path"],
            status_reason=row["status_reason"] or "",
        )

    def create_job(self, job: Job) -> Job:
        if not job.id:
            job.id = generate_job_id()
        if job.created_at is None:
            job.created_at = now_local()
        if job.last_heartbeat is None:
            job.last_heartbeat = job.created_at

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, name, source, mode, priority, memory_gb, gpu, target, assigned_target, colab_gpu, est_minutes,
                    deadline, not_before, is_deferrable, deferred_count,
                    is_migratable, migration_count, relocate_requested_target, relocate_reason,
                    bypassed_minutes, status,
                    command, cwd, notes, created_at, started_at, finished_at,
                    last_heartbeat, ttl_minutes, pid, actual_rss_gb, peak_rss_gb,
                    exit_code, log_path, status_reason
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?
                )
                """,
                (
                    job.id,
                    job.name,
                    job.source,
                    str(job.mode),
                    str(job.priority),
                    job.memory_gb,
                    int(job.gpu),
                    str(job.target),
                    job.assigned_target,
                    job.colab_gpu,
                    job.est_minutes,
                    dt_to_iso(job.deadline),
                    dt_to_iso(job.not_before),
                    int(job.deferrable),
                    job.deferred_count,
                    int(job.migratable),
                    job.migration_count,
                    job.relocate_requested_target,
                    job.relocate_reason,
                    job.bypassed_minutes,
                    str(job.status),
                    job.command,
                    job.cwd,
                    job.notes,
                    dt_to_iso(job.created_at),
                    dt_to_iso(job.started_at),
                    dt_to_iso(job.finished_at),
                    dt_to_iso(job.last_heartbeat),
                    job.ttl_minutes,
                    job.pid,
                    job.actual_rss_gb,
                    job.peak_rss_gb,
                    job.exit_code,
                    job.log_path,
                    job.status_reason,
                ),
            )
        return job

    def get_job(self, job_id: str) -> Job | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                # Allow unique prefix lookup (e.g., last 4 chars or without 'sh-')
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE id LIKE ? LIMIT 2",
                    (f"%{job_id}%",),
                ).fetchall()
                if len(rows) == 1:
                    row = rows[0]
                else:
                    return None
            return self._row_to_job(row)

    def update_job(self, job: Job) -> Job:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs SET
                    name = ?, source = ?, mode = ?, priority = ?, memory_gb = ?,
                    gpu = ?, target = ?, assigned_target = ?, colab_gpu = ?, est_minutes = ?, deadline = ?, not_before = ?,
                    is_deferrable = ?, deferred_count = ?, is_migratable = ?, migration_count = ?,
                    relocate_requested_target = ?, relocate_reason = ?, bypassed_minutes = ?, status = ?, command = ?,
                    cwd = ?, notes = ?, started_at = ?, finished_at = ?,
                    last_heartbeat = ?, ttl_minutes = ?, pid = ?,
                    actual_rss_gb = ?, peak_rss_gb = ?, exit_code = ?,
                    log_path = ?, status_reason = ?
                WHERE id = ?
                """,
                (
                    job.name,
                    job.source,
                    str(job.mode),
                    str(job.priority),
                    job.memory_gb,
                    int(job.gpu),
                    str(job.target),
                    job.assigned_target,
                    job.colab_gpu,
                    job.est_minutes,
                    dt_to_iso(job.deadline),
                    dt_to_iso(job.not_before),
                    int(job.deferrable),
                    job.deferred_count,
                    int(job.migratable),
                    job.migration_count,
                    job.relocate_requested_target,
                    job.relocate_reason,
                    job.bypassed_minutes,
                    str(job.status),
                    job.command,
                    job.cwd,
                    job.notes,
                    dt_to_iso(job.started_at),
                    dt_to_iso(job.finished_at),
                    dt_to_iso(job.last_heartbeat),
                    job.ttl_minutes,
                    job.pid,
                    job.actual_rss_gb,
                    job.peak_rss_gb,
                    job.exit_code,
                    job.log_path,
                    job.status_reason,
                    job.id,
                ),
            )
        return job

    def list_jobs(
        self,
        statuses: set[JobStatus] | None = None,
        limit: int = 200,
    ) -> list[Job]:
        with self._connect() as conn:
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                rows = conn.execute(
                    f"SELECT * FROM jobs WHERE status IN ({placeholders}) ORDER BY created_at DESC LIMIT ?",
                    (*[str(s) for s in statuses], limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def list_active(self) -> list[Job]:
        return self.list_jobs(statuses=ACTIVE_STATUSES, limit=500)

    def list_history(self, limit: int = 30) -> list[Job]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('completed', 'failed', 'cancelled', 'expired')
                ORDER BY COALESCE(finished_at, created_at) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def is_paused(self) -> bool:
        return self.get_meta("paused", "0") == "1"

    def set_paused(self, paused: bool) -> None:
        self.set_meta("paused", "1" if paused else "0")
