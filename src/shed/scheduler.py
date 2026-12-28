"""Multi-device (local + Colab) Priority + Deadline-Safe SJF + Backfill scheduler for shed."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from shed.config import ShedConfig
from shed.models import (
    ComputeTarget,
    DeadlineStatus,
    Job,
    JobMode,
    JobStatus,
    Priority,
    ScheduledEntry,
)
from shed.timeparse import format_duration_short, next_night_window

PRIORITY_ORDER: tuple[Priority, ...] = (
    Priority.URGENT,
    Priority.HIGH,
    Priority.NORMAL,
    Priority.LOW,
)

PRIORITY_BASE: dict[Priority, float] = {
    Priority.URGENT: 1000.0,
    Priority.HIGH: 400.0,
    Priority.NORMAL: 150.0,
    Priority.LOW: 40.0,
}

DEADLINE_MULT: dict[Priority, float] = {
    Priority.URGENT: 1.5,
    Priority.HIGH: 1.2,
    Priority.NORMAL: 1.0,
    Priority.LOW: 0.45,
}

# (start, finish, memory_gb, gpu, device) where device is "local" | "colab"
TimelineInterval = tuple[datetime, datetime, float, bool, str]


@dataclass
class SchedulePlan:
    ordered_entries: list[ScheduledEntry] = field(default_factory=list)
    to_start: list[Job] = field(default_factory=list)
    assigned_targets: dict[str, str] = field(default_factory=dict)
    to_wake: list[Job] = field(default_factory=list)
    to_defer: list[tuple[Job, datetime, datetime]] = field(default_factory=list)
    to_migrate: list[tuple[Job, str, str]] = field(default_factory=list)
    bypass_increments: dict[str, float] = field(default_factory=dict)
    os_memory_blocked: bool = False


def score_job(
    job: Job,
    now: datetime,
    avail_mem_gb: float,
    avail_gpu_slots: int,
) -> tuple[float, str]:
    """Compute a human-readable priority score and explanation for display/tiebreaking.

    Actual queue ordering in `plan_schedule` enforces:
    1. Priority tier (urgent > high > normal > low)
    2. Deadline feasibility (Earliest Deadline First baseline)
    3. Deadline-safe Shortest-Job-First (shorter jobs cut in only when all deadlines stay met)
    4. Bounded cut-in budget (`max_short_cutin_minutes`) so long jobs never starve
    """
    base = PRIORITY_BASE[job.priority]
    mult = DEADLINE_MULT[job.priority]
    reasons: list[str] = [str(job.priority)]

    # 1. Deadline urgency via remaining slack
    deadline_score = 0.0
    if job.deadline is not None:
        slack_min = (job.deadline - now).total_seconds() / 60.0 - job.est_minutes
        if slack_min <= 0:
            deadline_score = 500.0 * mult
            reasons.append("deadline critical")
        else:
            deadline_score = (320.0 * mult) / (1.0 + slack_min / 60.0)
            if slack_min <= 60:
                reasons.append(f"tight ({format_duration_short(slack_min)} slack)")
            elif slack_min <= 240:
                reasons.append(f"{format_duration_short(slack_min)} slack")

    # 2. Shortest-job-first throughput boost (finish quick jobs sooner)
    est_score = 60.0 / (1.0 + max(1.0, job.est_minutes) / 30.0)
    if job.est_minutes <= 15.0:
        reasons.append(f"quick ({format_duration_short(job.est_minutes)})")

    # 3. Memory efficiency + immediate fit bonus
    mem_efficiency = 10.0 / (1.0 + max(0.5, job.memory_gb) / 8.0)
    fits_now = (
        job.target == ComputeTarget.COLAB
        or (job.memory_gb <= avail_mem_gb and (not job.gpu or avail_gpu_slots >= 1))
    )
    fit_bonus = 15.0 if fits_now else 0.0

    # 4. Anti-starvation indicator (based on cut-in delay rather than passive queue wait)
    aging_score = min(40.0, job.bypassed_minutes * 1.5)
    if job.bypassed_minutes >= 5.0:
        reasons.append(f"bypassed {format_duration_short(job.bypassed_minutes)}")

    total = base + deadline_score + est_score + mem_efficiency + fit_bonus + aging_score
    return round(total, 2), " · ".join(reasons[:3])


def _job_duration(job: Job) -> timedelta:
    return timedelta(minutes=max(1.0, job.est_minutes))


def _colab_available(config: ShedConfig) -> bool:
    return bool(config.colab_enabled and config.colab_slots > 0)


def _prefers_colab(job: Job, config: ShedConfig) -> bool:
    """Return True when an `auto` job should prioritize Google Colab over local Mac."""
    return bool(config.colab_prefer_for_gpu and (job.gpu or job.colab_gpu is not None))


def _running_device(job: Job) -> str:
    if job.assigned_target in {"local", "colab"}:
        return job.assigned_target
    if job.target == ComputeTarget.COLAB:
        return "colab"
    return "local"


def _fits_local(
    job: Job,
    avail_mem_gb: float,
    avail_gpu: int,
    running_count: int,
    config: ShedConfig,
) -> bool:
    """Check if job fits into available local Mac resources (with empty-machine solo override)."""
    gpu_ok = (not job.gpu) or (avail_gpu >= 1)
    if not gpu_ok:
        return False
    if job.memory_gb <= avail_mem_gb + 1e-6:
        return True
    # Allow a single job larger than schedulable budget (up to total RAM) to run solo
    if running_count == 0 and job.memory_gb <= config.total_memory_gb + 1e-6:
        return True
    return False


def _estimate_running_finish(job: Job, now: datetime) -> datetime:
    if job.started_at is None:
        return now + _job_duration(job)
    elapsed = max(0.0, (now - job.started_at).total_seconds() / 60.0)
    remaining = max(1.0, job.est_minutes - elapsed)
    return now + timedelta(minutes=remaining)


def _earliest_slot_on_device(
    job: Job,
    device: str,
    active_timeline: list[TimelineInterval],
    now: datetime,
    config: ShedConfig,
) -> datetime | None:
    """Find the earliest timestamp >= now when `job` fits on `device` across its full duration."""
    if device == "colab" and not _colab_available(config):
        return None

    dev_tl = [item for item in active_timeline if item[4] == device]
    dur = _job_duration(job)
    sched_mem = config.schedulable_memory_gb
    gpu_total = config.gpu_slots
    colab_total = config.colab_slots

    def can_run_at(t: datetime) -> bool:
        end = t + dur
        check_points = [t]
        for start_i, _fin_i, _mem_i, _gpu_i, _dev_i in dev_tl:
            if t < start_i < end:
                check_points.append(start_i)

        for p in check_points:
            overlapping = [item for item in dev_tl if item[0] <= p < item[1]]
            if device == "colab":
                if len(overlapping) >= colab_total:
                    return False
            else:
                used_mem = sum(item[2] for item in overlapping)
                used_gpu = sum(1 for item in overlapping if item[3])
                avail_mem = max(0.0, sched_mem - used_mem)
                avail_gpu = max(0, gpu_total - used_gpu)
                if not _fits_local(job, avail_mem, avail_gpu, len(overlapping), config):
                    return False
        return True

    if can_run_at(now):
        return now

    candidate_times = sorted({item[1] for item in dev_tl if item[1] > now})
    for t in candidate_times:
        if can_run_at(t):
            return t

    return max((item[1] for item in dev_tl), default=now)


def _choose_best_slot(
    job: Job,
    active_timeline: list[TimelineInterval],
    now: datetime,
    config: ShedConfig,
    local_blocked_now: bool = False,
) -> tuple[str, datetime | None]:
    """Choose the best `(device, earliest_start)` for `job` given its `target`."""
    if job.target == ComputeTarget.LOCAL:
        return "local", _earliest_slot_on_device(job, "local", active_timeline, now, config)

    if job.target == ComputeTarget.COLAB:
        return "colab", _earliest_slot_on_device(job, "colab", active_timeline, now, config)

    # ComputeTarget.AUTO: prioritize Colab for GPU work when available; otherwise prefer local on tie
    t_local = _earliest_slot_on_device(job, "local", active_timeline, now, config)
    if not _colab_available(config):
        return "local", t_local

    t_colab = _earliest_slot_on_device(job, "colab", active_timeline, now, config)
    if t_colab is None:
        return "local", t_local
    if t_local is None:
        return "colab", t_colab
    if local_blocked_now and t_colab == now:
        return "colab", t_colab
    if _prefers_colab(job, config):
        if t_colab <= t_local:
            return "colab", t_colab
        return "local", t_local
    if t_colab < t_local:
        return "colab", t_colab
    return "local", t_local


def _simulate_timeline(
    jobs: list[Job],
    base_timeline: list[TimelineInterval],
    now: datetime,
    config: ShedConfig,
    local_blocked_now: bool = False,
) -> dict[str, tuple[datetime | None, datetime | None, str]]:
    """Simulate `(start, finish, device)` ETAs for `jobs` placed in order onto `base_timeline`."""
    tl = list(base_timeline)
    etas: dict[str, tuple[datetime | None, datetime | None, str]] = {}
    for job in jobs:
        dev, st = _choose_best_slot(job, tl, now, config, local_blocked_now=local_blocked_now)
        if st is None:
            etas[job.id] = (None, None, dev)
            continue
        fin = st + _job_duration(job)
        tl.append((st, fin, job.memory_gb, job.gpu, dev))
        etas[job.id] = (st, fin, dev)
    return etas


def _is_deadline_safe(
    baseline_etas: dict[str, tuple[datetime | None, datetime | None, str]],
    trial_etas: dict[str, tuple[datetime | None, datetime | None, str]],
    jobs_by_id: dict[str, Job],
) -> bool:
    """Return True if `trial_etas` preserves every feasible deadline in `baseline_etas`."""
    for jid, (_new_st, new_fin, _dev) in trial_etas.items():
        job = jobs_by_id[jid]
        if job.deadline is None or new_fin is None:
            continue
        base_fin = baseline_etas[jid][1]
        if base_fin is None:
            continue
        if job.priority == Priority.LOW and job.deferrable and base_fin > job.deadline:
            continue
        if base_fin <= job.deadline:
            if new_fin > job.deadline:
                return False
        else:
            if new_fin > base_fin:
                return False
    return True


def _edf_key(job: Job, now: datetime) -> tuple[int, float, float, str]:
    """Earliest Deadline First (with FIFO fallback for no-deadline jobs)."""
    has_dl = 0 if job.deadline is not None else 1
    dl_ts = job.deadline.timestamp() if job.deadline is not None else 0.0
    created_ts = (job.created_at or now).timestamp()
    return (has_dl, dl_ts, created_ts, job.id)


def _order_eligible_jobs(
    eligible: list[Job],
    running_timeline: list[TimelineInterval],
    now: datetime,
    config: ShedConfig,
    local_blocked_now: bool = False,
) -> tuple[list[Job], dict[str, str]]:
    """Order eligible jobs by priority tier, EDF baseline, and deadline-safe SJF."""
    by_tier: dict[Priority, list[Job]] = {p: [] for p in PRIORITY_ORDER}
    for job in eligible:
        by_tier[job.priority].append(job)
    for p in PRIORITY_ORDER:
        by_tier[p].sort(key=lambda j: _edf_key(j, now))

    jobs_by_id = {j.id: j for j in eligible}
    sim_bypassed = {j.id: j.bypassed_minutes for j in eligible}
    cur_timeline = list(running_timeline)
    ordered: list[Job] = []
    tags: dict[str, str] = {}
    cap_min = max(0.0, config.max_short_cutin_minutes)

    for tier_idx, tier in enumerate(PRIORITY_ORDER):
        remaining = list(by_tier[tier])
        lower_jobs = [
            j for lt in PRIORITY_ORDER[tier_idx + 1 :] for j in by_tier[lt]
        ]

        while remaining:
            head = remaining[0]
            candidates = [
                c for c in remaining[1:] if c.est_minutes < head.est_minutes - 1e-6
            ]

            chosen: Job | None = None
            blocked_by_deadline = False
            blocked_by_cap = False

            if candidates:
                baseline_etas = _simulate_timeline(
                    remaining + lower_jobs,
                    cur_timeline,
                    now,
                    config,
                    local_blocked_now=local_blocked_now,
                )
                candidates.sort(
                    key=lambda c: (
                        c.est_minutes,
                        0 if c.deadline is not None else 1,
                        c.deadline.timestamp() if c.deadline is not None else 0.0,
                        (c.created_at or now).timestamp(),
                        c.id,
                    )
                )

                for cand in candidates:
                    cand_idx = remaining.index(cand)
                    jumped = remaining[:cand_idx]
                    trial_rem = [cand] + [j for j in remaining if j.id != cand.id]
                    trial_etas = _simulate_timeline(
                        trial_rem + lower_jobs,
                        cur_timeline,
                        now,
                        config,
                        local_blocked_now=local_blocked_now,
                    )

                    if not _is_deadline_safe(baseline_etas, trial_etas, jobs_by_id):
                        blocked_by_deadline = True
                        continue

                    cand_created = cand.created_at or now
                    jump_delays: list[tuple[str, float]] = []
                    cap_ok = True
                    for j in jumped:
                        t_new = trial_etas[j.id][0]
                        t_base = baseline_etas[j.id][0]
                        if t_new is None or t_base is None:
                            continue
                        delay_min = max(0.0, (t_new - t_base).total_seconds() / 60.0)
                        if delay_min > 1e-6:
                            j_created = j.created_at or now
                            if cand_created > j_created:
                                if sim_bypassed[j.id] + delay_min > cap_min + 1e-6:
                                    cap_ok = False
                                    break
                                jump_delays.append((j.id, delay_min))

                    if not cap_ok:
                        blocked_by_cap = True
                        continue

                    chosen = cand
                    for jid, dmin in jump_delays:
                        sim_bypassed[jid] += dmin
                    tags[cand.id] = "quick cut-in" if jump_delays else "shorter first"
                    break

            if chosen is None:
                chosen = head
                if blocked_by_deadline and not blocked_by_cap:
                    tags[head.id] = "deadline protected"
                elif blocked_by_cap:
                    tags[head.id] = "cut-in cap"

            dev, st = _choose_best_slot(
                chosen, cur_timeline, now, config, local_blocked_now=local_blocked_now
            )
            if st is not None:
                fin = st + _job_duration(chosen)
                cur_timeline.append((st, fin, chosen.memory_gb, chosen.gpu, dev))
            ordered.append(chosen)
            remaining.remove(chosen)

    return ordered, tags


def _deadline_status(
    job: Job,
    eta_finish: datetime | None,
    is_deferred: bool = False,
) -> DeadlineStatus:
    if is_deferred:
        return DeadlineStatus.DEFERRED
    if job.deadline is None or eta_finish is None:
        return DeadlineStatus.NO_DEADLINE
    margin_min = (job.deadline - eta_finish).total_seconds() / 60.0
    if margin_min < 0:
        return DeadlineStatus.WILL_MISS
    if margin_min <= 15.0:
        return DeadlineStatus.AT_RISK
    if margin_min <= 45.0:
        return DeadlineStatus.TIGHT
    return DeadlineStatus.ON_TIME


def _job_uses_device(job: Job, device: str) -> bool:
    if job.target == ComputeTarget.AUTO:
        return True
    return str(job.target) == device


def plan_schedule(
    running_jobs: list[Job],
    waiting_jobs: list[Job],
    config: ShedConfig,
    now: datetime,
    system_free_pct: int | None = None,
    paused: bool = False,
) -> SchedulePlan:
    """Compute queue order, multi-device dispatches (local + Colab), ETAs, and deferrals."""
    plan = SchedulePlan()

    # Separate eligible queued jobs from future-deferred jobs
    eligible: list[Job] = []
    still_deferred: list[Job] = []

    for job in waiting_jobs:
        if job.status == JobStatus.DEFERRED:
            if job.not_before is None or job.not_before <= now:
                plan.to_wake.append(job)
                eligible.append(job)
            else:
                still_deferred.append(job)
        elif job.status == JobStatus.QUEUED:
            if job.not_before is not None and job.not_before > now:
                still_deferred.append(job)
            else:
                eligible.append(job)

    local_running = [j for j in running_jobs if _running_device(j) == "local"]
    colab_running = [j for j in running_jobs if _running_device(j) == "colab"]

    used_local_mem = sum(j.memory_gb for j in local_running)
    used_local_gpu = sum(1 for j in local_running if j.gpu)
    avail_local_mem = max(0.0, config.schedulable_memory_gb - used_local_mem)
    avail_local_gpu = max(0, config.gpu_slots - used_local_gpu)

    # Check OS memory pressure guardrail (applies to LOCAL device only; Colab uses 0 local RAM)
    os_ok = True
    if system_free_pct is not None and config.min_free_memory_pct > 0:
        if len(local_running) == 0:
            os_ok = system_free_pct >= min(5, config.min_free_memory_pct)
        else:
            os_ok = system_free_pct >= config.min_free_memory_pct
    plan.os_memory_blocked = not os_ok
    local_blocked_now = not os_ok

    # Seed simulated active timeline with currently running jobs on their respective devices
    running_timeline: list[TimelineInterval] = [
        (now, _estimate_running_finish(j, now), j.memory_gb, j.gpu, _running_device(j))
        for j in running_jobs
    ]

    # Order eligible jobs (priority tiers -> EDF baseline -> deadline-safe SJF with cut-in cap)
    ordered_eligible, order_tags = _order_eligible_jobs(
        eligible, running_timeline, now, config, local_blocked_now=local_blocked_now
    )
    jobs_by_id = {j.id: j for j in ordered_eligible}

    # Phase 1: Decide immediate dispatches across local + Colab pools
    cur_local_mem = avail_local_mem
    cur_local_gpu = avail_local_gpu
    cur_local_count = len(local_running)
    cur_colab_count = len(colab_running)
    dispatch_timeline: list[TimelineInterval] = list(running_timeline)
    remaining_unstarted = list(ordered_eligible)
    blocked_jobs: list[Job] = []
    sim_bypassed_dispatch = {j.id: j.bypassed_minutes for j in ordered_eligible}
    started_ids: set[str] = set()
    backfilled_ids: set[str] = set()
    yielded_tags: dict[str, str] = {}
    cap_min = max(0.0, config.max_short_cutin_minutes)

    def _pick_immediate_device(job: Job) -> str | None:
        fits_local = os_ok and _fits_local(
            job, cur_local_mem, cur_local_gpu, cur_local_count, config
        )
        fits_colab = _colab_available(config) and (cur_colab_count < config.colab_slots)
        if job.target == ComputeTarget.LOCAL:
            return "local" if fits_local else None
        if job.target == ComputeTarget.COLAB:
            return "colab" if fits_colab else None

        # ComputeTarget.AUTO: if only one device fits now, take it.
        if fits_colab and not fits_local:
            return "colab"
        if fits_local and not fits_colab:
            return "local"
        if not fits_local and not fits_colab:
            return None

        # Both devices fit right now: smart device matching!
        # Yield the preferred device if a waiting pinned job strictly needs it
        # and switching to the alternate device does not block an equally-or-more-urgent pinned job.
        later_jobs = [j for j in remaining_unstarted if j.id != job.id]
        free_colab_slots = max(0, config.colab_slots - cur_colab_count)
        colab_needers = [j for j in later_jobs if j.target == ComputeTarget.COLAB]
        colab_contested = len(colab_needers) >= free_colab_slots and len(colab_needers) > 0

        local_needers = [
            j
            for j in later_jobs
            if j.target == ComputeTarget.LOCAL
            and _fits_local(j, cur_local_mem, cur_local_gpu, cur_local_count, config)
            and not _fits_local(
                j,
                max(0.0, cur_local_mem - job.memory_gb),
                max(0, cur_local_gpu - (1 if job.gpu else 0)),
                cur_local_count + 1,
                config,
            )
        ]

        if _prefers_colab(job, config):
            if colab_contested:
                max_colab_prio = max(c.priority.rank for c in colab_needers)
                max_local_prio = max((l.priority.rank for l in local_needers), default=0)
                if not local_needers or max_colab_prio > max_local_prio:
                    yielded_tags[job.id] = "auto→local (yielded colab)"
                    return "local"
            return "colab"

        if local_needers:
            max_local_prio = max(l.priority.rank for l in local_needers)
            max_colab_prio = max((c.priority.rank for c in colab_needers), default=0)
            if not colab_contested or max_local_prio > max_colab_prio:
                yielded_tags[job.id] = "auto→colab (yielded local)"
                return "colab"
        return "local"

    if not paused:
        for job in ordered_eligible:
            dev = _pick_immediate_device(job)
            if dev is None:
                blocked_jobs.append(job)
                continue

            # Only treat as a backfill if an earlier blocked job could use this device
            competing_blocked = [b for b in blocked_jobs if _job_uses_device(b, dev)]
            if not competing_blocked:
                dur = _job_duration(job)
                plan.to_start.append(job)
                plan.assigned_targets[job.id] = dev
                started_ids.add(job.id)
                remaining_unstarted.remove(job)
                if dev == "local":
                    cur_local_mem = max(0.0, cur_local_mem - job.memory_gb)
                    if job.gpu:
                        cur_local_gpu = max(0, cur_local_gpu - 1)
                    cur_local_count += 1
                else:
                    cur_colab_count += 1
                dispatch_timeline.append((now, now + dur, job.memory_gb, job.gpu, dev))
                continue

            # Backfill check on `dev`: simulate baseline vs starting `job` immediately on `dev`
            dur = _job_duration(job)
            baseline_etas = _simulate_timeline(
                remaining_unstarted,
                dispatch_timeline,
                now,
                config,
                local_blocked_now=local_blocked_now,
            )
            trial_tl = dispatch_timeline + [(now, now + dur, job.memory_gb, job.gpu, dev)]
            trial_others = [j for j in remaining_unstarted if j.id != job.id]
            trial_etas = _simulate_timeline(
                trial_others,
                trial_tl,
                now,
                config,
                local_blocked_now=local_blocked_now,
            )
            trial_etas[job.id] = (now, now + dur, dev)

            delays: dict[str, float] = {}
            for b in competing_blocked:
                t_new = trial_etas[b.id][0]
                t_base = baseline_etas[b.id][0]
                if t_new is not None and t_base is not None:
                    delays[b.id] = max(0.0, (t_new - t_base).total_seconds() / 60.0)
                else:
                    delays[b.id] = 0.0

            allow_backfill = False
            if all(d <= 1e-6 for d in delays.values()):
                allow_backfill = True
            elif _is_deadline_safe(baseline_etas, trial_etas, jobs_by_id):
                can_delay = True
                for b in competing_blocked:
                    d_min = delays[b.id]
                    if d_min <= 1e-6:
                        continue
                    if b.priority == Priority.URGENT:
                        can_delay = False
                        break
                    if b.priority == Priority.HIGH and job.priority.rank < b.priority.rank:
                        can_delay = False
                        break
                    if sim_bypassed_dispatch[b.id] + d_min > cap_min + 1e-6:
                        can_delay = False
                        break
                allow_backfill = can_delay

            if allow_backfill:
                plan.to_start.append(job)
                plan.assigned_targets[job.id] = dev
                started_ids.add(job.id)
                backfilled_ids.add(job.id)
                remaining_unstarted.remove(job)
                if dev == "local":
                    cur_local_mem = max(0.0, cur_local_mem - job.memory_gb)
                    if job.gpu:
                        cur_local_gpu = max(0, cur_local_gpu - 1)
                    cur_local_count += 1
                else:
                    cur_colab_count += 1
                dispatch_timeline.append((now, now + dur, job.memory_gb, job.gpu, dev))
                for b in competing_blocked:
                    if delays[b.id] > 1e-6:
                        sim_bypassed_dispatch[b.id] += delays[b.id]
            else:
                blocked_jobs.append(job)

        # Phase 1b: Identify safe automatic migrations for blocked pinned jobs
        # Only considers running managed JOBs with target=AUTO, migratable=True, migration_count < 2
        # when the opposite device currently has capacity and blocker priority >= running priority.
        migrating_ids: set[str] = set()
        sim_loc_mem = cur_local_mem
        sim_loc_gpu = cur_local_gpu
        sim_loc_cnt = cur_local_count
        sim_col_cnt = cur_colab_count

        def _elapsed_minutes(j: Job) -> float:
            if j.started_at is None:
                return 0.0
            return max(0.0, (now - j.started_at).total_seconds() / 60.0)

        for blocker in blocked_jobs:
            if blocker.target == ComputeTarget.COLAB and _colab_available(config):
                candidates = [
                    r
                    for r in colab_running
                    if r.id not in migrating_ids
                    and r.mode == JobMode.JOB
                    and r.target == ComputeTarget.AUTO
                    and r.migratable
                    and r.migration_count < 2
                    and blocker.priority.rank >= r.priority.rank
                    and os_ok
                    and _fits_local(r, sim_loc_mem, sim_loc_gpu, sim_loc_cnt, config)
                ]
                if candidates:
                    candidates.sort(key=lambda r: (r.priority.rank, _elapsed_minutes(r)))
                    victim = candidates[0]
                    plan.to_migrate.append(
                        (
                            victim,
                            "local",
                            f"auto-moved to free colab for {blocker.id} ({blocker.name})",
                        )
                    )
                    migrating_ids.add(victim.id)
                    sim_loc_mem = max(0.0, sim_loc_mem - victim.memory_gb)
                    if victim.gpu:
                        sim_loc_gpu = max(0, sim_loc_gpu - 1)
                    sim_loc_cnt += 1
            elif (
                blocker.target == ComputeTarget.LOCAL
                and os_ok
                and _colab_available(config)
                and sim_col_cnt < config.colab_slots
            ):
                candidates = [
                    r
                    for r in local_running
                    if r.id not in migrating_ids
                    and r.mode == JobMode.JOB
                    and r.target == ComputeTarget.AUTO
                    and r.migratable
                    and r.migration_count < 2
                    and blocker.priority.rank >= r.priority.rank
                    and _fits_local(
                        blocker,
                        sim_loc_mem + r.memory_gb,
                        sim_loc_gpu + (1 if r.gpu else 0),
                        max(0, sim_loc_cnt - 1),
                        config,
                    )
                ]
                if candidates:
                    candidates.sort(key=lambda r: (r.priority.rank, _elapsed_minutes(r)))
                    victim = candidates[0]
                    plan.to_migrate.append(
                        (
                            victim,
                            "colab",
                            f"auto-moved to free local for {blocker.id} ({blocker.name})",
                        )
                    )
                    migrating_ids.add(victim.id)
                    sim_col_cnt += 1
                    sim_loc_mem = max(0.0, sim_loc_mem + victim.memory_gb - blocker.memory_gb)
                    if victim.gpu:
                        sim_loc_gpu += 1
                    if blocker.gpu:
                        sim_loc_gpu = max(0, sim_loc_gpu - 1)

    # Record cut-in/backfill delay added to still-waiting jobs by this tick's dispatches
    if plan.to_start:
        full_dispatch_tl = running_timeline + [
            (now, now + _job_duration(s), s.memory_gb, s.gpu, plan.assigned_targets[s.id])
            for s in plan.to_start
        ]
        for waiting_job in ordered_eligible:
            if waiting_job.id in started_ids:
                continue
            w_created = waiting_job.created_at or now
            cutin_started = [
                s
                for s in plan.to_start
                if (s.priority.rank < waiting_job.priority.rank)
                or (
                    s.priority.rank == waiting_job.priority.rank
                    and (s.created_at or now) > w_created
                )
                or (s.id in backfilled_ids and s.priority.rank <= waiting_job.priority.rank)
            ]
            if not cutin_started:
                continue
            cutin_ids = {s.id for s in cutin_started}
            tl_without_cutins = running_timeline + [
                (now, now + _job_duration(s), s.memory_gb, s.gpu, plan.assigned_targets[s.id])
                for s in plan.to_start
                if s.id not in cutin_ids
            ]
            _, t_without = _choose_best_slot(
                waiting_job,
                tl_without_cutins,
                now,
                config,
                local_blocked_now=local_blocked_now,
            )
            _, t_with = _choose_best_slot(
                waiting_job,
                full_dispatch_tl,
                now,
                config,
                local_blocked_now=local_blocked_now,
            )
            if t_without is not None and t_with is not None:
                delay_min = max(0.0, (t_with - t_without).total_seconds() / 60.0)
                if delay_min > 1e-6:
                    plan.bypass_increments[waiting_job.id] = round(delay_min, 2)

    # Phase 2: Build ordered entries & simulate ETAs for all eligible jobs
    sim_timeline: list[TimelineInterval] = list(dispatch_timeline)
    rank = 1
    for job in ordered_eligible:
        sc, base_reason = score_job(job, now, avail_local_mem, avail_local_gpu)
        tag = order_tags.get(job.id)
        reason = f"{tag} · {base_reason}" if tag else base_reason

        if job.id in started_ids:
            dev = plan.assigned_targets[job.id]
            eta_start = now
            eta_finish = now + _job_duration(job)
            d_status = _deadline_status(job, eta_finish)
            is_bf = job.id in backfilled_ids
            entry_reason = f"backfill · {reason}" if is_bf else reason
            if job.id in yielded_tags:
                entry_reason = f"{yielded_tags[job.id]} · {entry_reason}"
            elif job.target == ComputeTarget.AUTO and dev == "colab":
                entry_reason = f"auto→colab · {entry_reason}"
            plan.ordered_entries.append(
                ScheduledEntry(
                    job=job,
                    rank=rank,
                    score=sc,
                    score_reason=entry_reason,
                    eta_start=eta_start,
                    eta_finish=eta_finish,
                    deadline_status=d_status,
                    planned_target=dev,
                    will_backfill=is_bf,
                    should_defer=False,
                )
            )
            rank += 1
            continue

        planned_dev, eta_start = _choose_best_slot(
            job, sim_timeline, now, config, local_blocked_now=local_blocked_now
        )
        eta_finish = (eta_start + _job_duration(job)) if eta_start is not None else None
        d_status = _deadline_status(job, eta_finish)

        if eta_start is None and planned_dev == "colab":
            reason = f"colab disabled · {reason}"
        elif job.target == ComputeTarget.AUTO and planned_dev == "colab":
            reason = f"auto→colab · {reason}"

        # Auto-defer low-priority / deferrable jobs that will miss tonight's deadline
        should_defer = False
        if (
            config.auto_defer_low_priority
            and job.deferrable
            and d_status == DeadlineStatus.WILL_MISS
        ):
            should_defer = True
            if job.mode == JobMode.JOB:
                next_start, next_end = next_night_window(
                    now, config.night_window_start, config.night_window_end
                )
                plan.to_defer.append((job, next_start, next_end))
                d_status = DeadlineStatus.DEFERRED
                reason = f"tonight full → next night ({reason})"
            else:
                reason = f"tonight full · deferrable ({reason})"

        if eta_start is not None and eta_finish is not None and not (
            should_defer and job.mode == JobMode.JOB
        ):
            sim_timeline.append(
                (eta_start, eta_finish, job.memory_gb, job.gpu, planned_dev)
            )

        plan.ordered_entries.append(
            ScheduledEntry(
                job=job,
                rank=rank,
                score=sc,
                score_reason=reason,
                eta_start=eta_start,
                eta_finish=eta_finish,
                deadline_status=d_status,
                planned_target=planned_dev,
                will_backfill=False,
                should_defer=should_defer,
            )
        )
        rank += 1

    # Phase 3: Append already-deferred jobs (sorted by not_before, then priority, then FIFO)
    still_deferred.sort(
        key=lambda j: (
            j.not_before or now,
            -PRIORITY_BASE[j.priority],
            j.created_at or now,
        )
    )
    for job in still_deferred:
        sc, reason = score_job(job, now, avail_local_mem, avail_local_gpu)
        eta_start = job.not_before
        eta_finish = (
            eta_start + _job_duration(job)
            if eta_start is not None
            else None
        )
        plan.ordered_entries.append(
            ScheduledEntry(
                job=job,
                rank=rank,
                score=sc,
                score_reason=job.status_reason or f"deferred · {reason}",
                eta_start=eta_start,
                eta_finish=eta_finish,
                deadline_status=DeadlineStatus.DEFERRED,
                planned_target="colab" if job.target == ComputeTarget.COLAB else "local",
                will_backfill=False,
                should_defer=False,
            )
        )
        rank += 1

    return plan
