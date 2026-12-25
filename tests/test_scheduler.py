"""Unit tests for the shed scheduling algorithm."""

from datetime import datetime, timedelta, timezone

from shed.config import ShedConfig
from shed.models import DeadlineStatus, Job, JobMode, JobStatus, Priority
from shed.scheduler import plan_schedule, score_job


def _now() -> datetime:
    return datetime(2026, 12, 19, 1, 0, tzinfo=timezone.utc)


def _cfg(**kwargs) -> ShedConfig:
    defaults = dict(
        total_memory_gb=24.0,
        reserve_memory_gb=6.0,  # 18 GB schedulable
        gpu_slots=1,
        min_free_memory_pct=0,
        night_window_start="22:00",
        night_window_end="07:00",
        auto_defer_low_priority=True,
    )
    defaults.update(kwargs)
    return ShedConfig(**defaults)


def _job(
    jid: str,
    priority: Priority = Priority.NORMAL,
    mem: float = 6.0,
    est: float = 30.0,
    gpu: bool = False,
    deadline_hours: float | None = None,
    deadline_minutes: float | None = None,
    mode: JobMode = JobMode.LEASE,
    deferrable: bool | None = None,
    status: JobStatus = JobStatus.QUEUED,
    started_ago_min: float | None = None,
    created_ago_min: float = 0.0,
    bypassed_minutes: float = 0.0,
    not_before_hours: float | None = None,
) -> Job:
    now = _now()
    if deadline_minutes is not None:
        dl = now + timedelta(minutes=deadline_minutes)
    elif deadline_hours is not None:
        dl = now + timedelta(hours=deadline_hours)
    else:
        dl = None
    nb = now + timedelta(hours=not_before_hours) if not_before_hours is not None else None
    sa = now - timedelta(minutes=started_ago_min) if started_ago_min is not None else None
    ca = now - timedelta(minutes=created_ago_min)
    return Job(
        id=jid,
        name=f"job-{jid}",
        mode=mode,
        priority=priority,
        memory_gb=mem,
        gpu=gpu,
        est_minutes=est,
        deadline=dl,
        not_before=nb,
        deferrable=(priority == Priority.LOW) if deferrable is None else deferrable,
        bypassed_minutes=bypassed_minutes,
        status=status,
        created_at=ca,
        started_at=sa,
    )


def test_priority_and_deadline_ordering():
    now = _now()
    low = _job("low", priority=Priority.LOW, deadline_hours=2)
    normal_tight = _job("nt", priority=Priority.NORMAL, est=60, deadline_hours=1.5)
    normal_loose = _job("nl", priority=Priority.NORMAL, est=60, deadline_hours=8)
    high = _job("hi", priority=Priority.HIGH, deadline_hours=6)

    plan = plan_schedule([], [low, normal_loose, normal_tight, high], _cfg(), now)
    order = [e.job.id for e in plan.ordered_entries]
    assert order[0] == "hi"
    assert order.index("nt") < order.index("nl")
    assert order[-1] == "low"


def test_shortest_job_first_tiebreaker():
    now = _now()
    long_job = _job("long", priority=Priority.NORMAL, est=120, mem=8)
    short_job = _job("short", priority=Priority.NORMAL, est=10, mem=8)
    s_long, _ = score_job(long_job, now, 18.0, 1)
    s_short, _ = score_job(short_job, now, 18.0, 1)
    assert s_short > s_long


def test_memory_bin_packing_runs_concurrently_when_safe():
    now = _now()
    # 18 GB schedulable -> two 8 GB CPU jobs fit concurrently, third waits
    j1 = _job("j1", mem=8, gpu=False)
    j2 = _job("j2", mem=8, gpu=False)
    j3 = _job("j3", mem=8, gpu=False)
    plan = plan_schedule([], [j1, j2, j3], _cfg(), now)
    started = [j.id for j in plan.to_start]
    assert len(started) == 2
    assert set(started) == {"j1", "j2"}


def test_gpu_exclusivity():
    now = _now()
    # Both fit in RAM (6+6 <= 18), but only 1 GPU slot!
    g1 = _job("g1", priority=Priority.HIGH, mem=6, gpu=True)
    g2 = _job("g2", priority=Priority.NORMAL, mem=6, gpu=True)
    plan = plan_schedule([], [g1, g2], _cfg(gpu_slots=1), now)
    assert [j.id for j in plan.to_start] == ["g1"]


def test_smart_backfilling_does_not_delay_high_priority_head_of_line():
    now = _now()
    # Running: 10 GB job with 40 min left -> 8 GB free right now
    running = [_job("run1", mem=10, est=50, status=JobStatus.RUNNING, started_ago_min=10)]
    # #1 Head of line: High priority 15 GB job (cannot fit in 8 GB, waits 40 min)
    big_high = _job("big", priority=Priority.HIGH, mem=15, est=60)
    # #2 Small quick job: 4 GB, 20 min -> fits in 8 GB AND finishes in 20m <= 40m!
    quick_small = _job("quick", priority=Priority.NORMAL, mem=4, est=20)
    # #3 Small slow job: 4 GB, 60 min -> fits in 8 GB now, but 15+4=19>18 would delay big_high!
    slow_small = _job("slow", priority=Priority.NORMAL, mem=4, est=60)

    plan = plan_schedule(running, [big_high, quick_small, slow_small], _cfg(), now)
    assert [j.id for j in plan.to_start] == ["quick"]
    bf_entry = next(e for e in plan.ordered_entries if e.job.id == "quick")
    assert bf_entry.will_backfill is True


def test_backfill_overlaps_when_remaining_ram_fits_head_of_line():
    now = _now()
    # Running: 10 GB with 40 min left -> 8 GB free now
    running = [_job("run1", mem=10, est=50, status=JobStatus.RUNNING, started_ago_min=10)]
    # Head of line: HIGH 14 GB (waits 40 min for run1)
    big_high = _job("big", priority=Priority.HIGH, mem=14, est=60)
    # Slow 4 GB job runs 60m, but at t+40 when run1 ends, 4+14=18 GB fits together -> ZERO delay!
    slow_small = _job("slow", priority=Priority.NORMAL, mem=4, est=60)

    plan = plan_schedule(running, [big_high, slow_small], _cfg(), now)
    assert [j.id for j in plan.to_start] == ["slow"]
    assert plan.bypass_increments == {}


def test_user_scenario_parallel_fit_and_short_drain_before_long2():
    now = _now()
    # Long 1 (low, 6 GB) has been running 110m of 120m (10m left, 12 GB free)
    long1 = _job(
        "long1",
        priority=Priority.LOW,
        mem=6,
        est=120,
        status=JobStatus.RUNNING,
        started_ago_min=110,
        created_ago_min=110,
    )
    # Long 2 (normal, 14 GB, 120m) queued 110m ago — does NOT fit alongside Long 1
    long2 = _job("long2", priority=Priority.NORMAL, mem=14, est=120, created_ago_min=110)
    # Parallel job (normal, 8 GB, 5m) fits right now alongside Long 1 (6+8=14 <= 18)
    par = _job("par", priority=Priority.NORMAL, mem=8, est=5, created_ago_min=5)
    # Three short jobs (normal, 14 GB, 4m each) queued recently — wait for Long 1, then run before Long 2
    s1 = _job("s1", priority=Priority.NORMAL, mem=14, est=4, created_ago_min=3)
    s2 = _job("s2", priority=Priority.NORMAL, mem=14, est=4, created_ago_min=2)
    s3 = _job("s3", priority=Priority.NORMAL, mem=14, est=4, created_ago_min=1)

    plan = plan_schedule([long1], [long2, par, s1, s2, s3], _cfg(), now)
    assert [j.id for j in plan.to_start] == ["par"]
    remaining_order = [e.job.id for e in plan.ordered_entries if e.job.id != "par"]
    assert remaining_order == ["s1", "s2", "s3", "long2"]

    # Once Long 1 finishes, s1 starts immediately and records 4m cut-in delay on long2
    plan_after = plan_schedule([], [long2, s1, s2, s3], _cfg(), now)
    assert [j.id for j in plan_after.to_start] == ["s1"]
    assert plan_after.bypass_increments["long2"] == 4.0


def test_rule1_shorter_beats_longer_only_when_both_meet_deadlines():
    now = _now()
    # Loose deadlines: Short (10m) before Long (60m) finishes at 10m and 70m <= 120m -> short first
    long_ok = _job("long", mem=12, est=60, deadline_minutes=120, created_ago_min=10)
    short_ok = _job("short", mem=12, est=10, deadline_minutes=120, created_ago_min=1)
    plan_ok = plan_schedule([], [long_ok, short_ok], _cfg(), now)
    assert [e.job.id for e in plan_ok.ordered_entries] == ["short", "long"]

    # Tight deadline on Long (65m): running Short (10m) first would push Long to 70m > 65m -> Long first!
    long_tight = _job("long", mem=12, est=60, deadline_minutes=65, created_ago_min=10)
    short_loose = _job("short", mem=12, est=10, deadline_minutes=120, created_ago_min=1)
    plan_tight = plan_schedule([], [long_tight, short_loose], _cfg(), now)
    assert [e.job.id for e in plan_tight.ordered_entries] == ["long", "short"]
    assert "deadline protected" in plan_tight.ordered_entries[0].score_reason

    # Partial drain: Long (60m, dl=70m -> 10m slack) lets two 5m shorts run, then protects its deadline before s3
    long_slack = _job("long", mem=12, est=60, deadline_minutes=70, created_ago_min=20)
    s1 = _job("s1", mem=12, est=5, deadline_minutes=120, created_ago_min=3)
    s2 = _job("s2", mem=12, est=5, deadline_minutes=120, created_ago_min=2)
    s3 = _job("s3", mem=12, est=5, deadline_minutes=120, created_ago_min=1)
    plan_partial = plan_schedule([], [long_slack, s1, s2, s3], _cfg(), now)
    assert [e.job.id for e in plan_partial.ordered_entries] == ["s1", "s2", "long", "s3"]


def test_rule2_parallel_backfill_allowed_when_all_deadlines_met():
    now = _now()
    # Running: 10 GB with 40m left -> 8 GB free
    running = [_job("run1", mem=10, est=50, status=JobStatus.RUNNING, started_ago_min=10)]
    # Blocked normal job: 14 GB, 60m, deadline at +125m (25m slack after t+40)
    big_normal = _job("big", priority=Priority.NORMAL, mem=14, est=60, deadline_minutes=125, created_ago_min=10)
    # Fitting job: 6 GB, 55m (delays big by 15m -> big finishes at 115m <= 125m; 15m <= 20m cap!)
    med_fit = _job("med", priority=Priority.NORMAL, mem=6, est=55, deadline_minutes=180, created_ago_min=1)

    plan = plan_schedule(running, [big_normal, med_fit], _cfg(max_short_cutin_minutes=20.0), now)
    assert [j.id for j in plan.to_start] == ["med"]
    assert plan.bypass_increments["big"] == 15.0


def test_rule2_parallel_backfill_blocked_if_deadline_would_be_missed():
    now = _now()
    running = [_job("run1", mem=10, est=50, status=JobStatus.RUNNING, started_ago_min=10)]
    # Tight deadline: +105m (only 5m slack after t+40; 15m delay would finish at 115m > 105m!)
    big_tight = _job("big", priority=Priority.NORMAL, mem=14, est=60, deadline_minutes=105, created_ago_min=10)
    med_fit = _job("med", priority=Priority.NORMAL, mem=6, est=55, deadline_minutes=180, created_ago_min=1)

    plan = plan_schedule(running, [big_tight, med_fit], _cfg(max_short_cutin_minutes=20.0), now)
    assert plan.to_start == []


def test_rule3_cutin_cap_protects_long_job_from_starvation():
    now = _now()
    long2 = _job("long2", mem=12, est=120, created_ago_min=60)
    shorts = [
        _job(f"s{i}", mem=12, est=6, created_ago_min=10 - i) for i in range(1, 6)
    ]

    # With 20m cap: 3 shorts (18m <= 20m) cut in, 4th (24m > 20m) waits behind long2
    plan20 = plan_schedule([], [long2, *shorts], _cfg(max_short_cutin_minutes=20.0), now)
    assert [e.job.id for e in plan20.ordered_entries] == ["s1", "s2", "s3", "long2", "s4", "s5"]

    # With 30m cap: all 5 shorts (30m <= 30m) cut in before long2
    plan30 = plan_schedule([], [long2, *shorts], _cfg(max_short_cutin_minutes=30.0), now)
    assert [e.job.id for e in plan30.ordered_entries] == ["s1", "s2", "s3", "s4", "s5", "long2"]

    # If long2 already accumulated 15m of bypass delay earlier, only 1 more 5m job fits under 20m cap
    long2_aged = _job("long2", mem=12, est=120, created_ago_min=60, bypassed_minutes=15.0)
    plan_aged = plan_schedule([], [long2_aged, *shorts], _cfg(max_short_cutin_minutes=20.0), now)
    assert [e.job.id for e in plan_aged.ordered_entries][0] == "long2"


def test_auto_defer_low_priority_job_when_tonight_is_full():
    now = _now()  # 01:00, tonight ends at 07:00 (6 hours left)
    running = [_job("r1", mem=16, est=180, status=JobStatus.RUNNING, started_ago_min=0)]  # 3h
    high = _job("h1", priority=Priority.HIGH, mem=16, est=210, deadline_hours=6)  # +3.5h -> 07:30
    low_overnight = _job(
        "low1",
        priority=Priority.LOW,
        mem=16,
        est=120,
        deadline_hours=6,
        mode=JobMode.JOB,
        deferrable=True,
    )

    plan = plan_schedule(running, [high, low_overnight], _cfg(), now)
    assert len(plan.to_defer) == 1
    deferred_job, next_start, next_end = plan.to_defer[0]
    assert deferred_job.id == "low1"
    assert next_start == datetime(2026, 12, 19, 22, 0, tzinfo=timezone.utc)
    assert next_end == datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    entry = next(e for e in plan.ordered_entries if e.job.id == "low1")
    assert entry.deadline_status == DeadlineStatus.DEFERRED


def test_deferred_job_wakes_up_when_window_arrives():
    now = _now()
    waking = _job(
        "wake1",
        priority=Priority.LOW,
        mem=6,
        mode=JobMode.JOB,
        status=JobStatus.DEFERRED,
        not_before_hours=-0.1,  # 6 minutes ago
    )
    sleeping = _job(
        "sleep1",
        priority=Priority.LOW,
        mem=6,
        mode=JobMode.JOB,
        status=JobStatus.DEFERRED,
        not_before_hours=10.0,
    )
    plan = plan_schedule([], [waking, sleeping], _cfg(), now)
    assert [j.id for j in plan.to_wake] == ["wake1"]
    assert [j.id for j in plan.to_start] == ["wake1"]


def test_os_memory_pressure_guardrail_blocks_dispatch():
    now = _now()
    running = [_job("r1", mem=6, status=JobStatus.RUNNING, started_ago_min=5)]
    queued = [_job("q1", mem=6)]
    plan = plan_schedule(
        running,
        queued,
        _cfg(min_free_memory_pct=15),
        now,
        system_free_pct=8,
    )
    assert plan.os_memory_blocked is True
    assert plan.to_start == []
