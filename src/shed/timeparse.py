"""Human-friendly duration, deadline, and night-window time parsing."""

from __future__ import annotations

import re
from datetime import datetime, time, timedelta


def now_local() -> datetime:
    """Current local time with timezone info."""
    return datetime.now().astimezone()


def parse_hhmm(hhmm: str) -> time:
    """Parse 'HH:MM' (24-hour) into a time object."""
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM, got {hhmm!r}")
    return time(hour=int(parts[0]), minute=int(parts[1]))


def parse_duration_minutes(spec: str | int | float) -> float:
    """Parse durations like '30m', '1.5h', '2h30m', '45s', '90' into minutes."""
    if isinstance(spec, (int, float)):
        val = float(spec)
        if val <= 0:
            raise ValueError("Duration must be positive")
        return val

    s = spec.strip().lower()
    if not s:
        raise ValueError("Empty duration")

    # Plain number -> minutes
    try:
        val = float(s)
        if val <= 0:
            raise ValueError("Duration must be positive")
        return val
    except ValueError:
        pass

    pattern = re.compile(
        r"^(?:(?P<d>\d+(?:\.\d+)?)d)?"
        r"(?:(?P<h>\d+(?:\.\d+)?)h(?:rs?|ours?)?)?"
        r"(?:(?P<m>\d+(?:\.\d+)?)m(?:in(?:s|utes?)?)?)?"
        r"(?:(?P<s>\d+(?:\.\d+)?)s(?:ec(?:s|onds?)?)?)?$"
    )
    compact = re.sub(r"\s+", "", s)
    match = pattern.match(compact)
    if not match or not any(match.groupdict().values()):
        raise ValueError(f"Cannot parse duration: {spec!r}")

    total = 0.0
    if match.group("d"):
        total += float(match.group("d")) * 1440.0
    if match.group("h"):
        total += float(match.group("h")) * 60.0
    if match.group("m"):
        total += float(match.group("m"))
    if match.group("s"):
        total += float(match.group("s")) / 60.0

    if total <= 0:
        raise ValueError("Duration must be positive")
    return round(total, 2)


def tonight_deadline(
    now: datetime,
    night_start: str = "22:00",
    night_end: str = "07:00",
) -> datetime:
    """Return the end of the current/upcoming overnight window (e.g., 07:00 AM).

    - If now is 00:30 (before 07:00), tonight ends at 07:00 today.
    - If now is 14:00 or 23:00 (at or after 07:00), tonight ends at 07:00 tomorrow.
    """
    end_t = parse_hhmm(night_end)
    candidate = now.replace(
        hour=end_t.hour, minute=end_t.minute, second=0, microsecond=0
    )
    if candidate <= now:
        candidate += timedelta(days=1)
    return candidate


def next_night_window(
    now: datetime,
    night_start: str = "22:00",
    night_end: str = "07:00",
) -> tuple[datetime, datetime]:
    """Return (start, end) for the *next* night after tonight.

    Used when a low-priority job won't fit tonight and gets pushed to another night.
    - Tonight ends at `t_end` (e.g., 07:00 Sat).
    - Next night starts at `night_start` on `t_end`'s date (e.g., 22:00 Sat)
      and ends at `night_end` the following morning (07:00 Sun).
    """
    t_end = tonight_deadline(now, night_start, night_end)
    start_t = parse_hhmm(night_start)
    end_t = parse_hhmm(night_end)

    next_start = t_end.replace(
        hour=start_t.hour, minute=start_t.minute, second=0, microsecond=0
    )
    if next_start <= t_end:
        next_start += timedelta(days=1)

    next_end = next_start.replace(
        hour=end_t.hour, minute=end_t.minute, second=0, microsecond=0
    )
    if next_end <= next_start:
        next_end += timedelta(days=1)

    return next_start, next_end


def parse_deadline(
    spec: str | None,
    now: datetime | None = None,
    night_start: str = "22:00",
    night_end: str = "07:00",
) -> datetime | None:
    """Parse flexible deadline strings into a timezone-aware local datetime.

    Supported formats:
    - None / "" / "none" -> None
    - "tonight" / "overnight" -> next night_end (default 07:00)
    - "tomorrow" / "tomorrow-night" / "next-night" -> +24h after tonight
    - Relative: "+2h", "in 2h", "90m", "1h30m"
    - Clock time: "07:00", "23:30", "7am", "11:30pm"
    - ISO-8601: "2026-12-19T07:00:00"
    """
    if spec is None:
        return None
    s = spec.strip()
    if not s or s.lower() in {"none", "null", "no", "whenever"}:
        return None

    ref = now or now_local()
    low = s.lower()

    if low in {"tonight", "overnight", "by morning", "morning"}:
        return tonight_deadline(ref, night_start, night_end)

    if low in {"tomorrow", "tomorrow-night", "tomorrow night", "next-night", "next night"}:
        _, next_end = next_night_window(ref, night_start, night_end)
        return next_end

    # Relative prefix: "in 2h", "+2h"
    rel = re.sub(r"^(?:in\s+|\+)", "", low)
    if re.match(r"^\d+(?:\.\d+)?[dhms]", rel):
        mins = parse_duration_minutes(rel)
        return ref + timedelta(minutes=mins)

    # 12-hour clock: "7am", "11:30pm", "7:30 am"
    ampm = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)$", low)
    if ampm:
        hour = int(ampm.group(1))
        minute = int(ampm.group(2) or 0)
        meridiem = ampm.group(3)
        if not (1 <= hour <= 12 and 0 <= minute <= 59):
            raise ValueError(f"Invalid clock time: {spec!r}")
        if meridiem == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
        dt = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if dt <= ref:
            dt += timedelta(days=1)
        return dt

    # 24-hour clock: "07:00", "23:30"
    hhmm = re.match(r"^(\d{1,2}):(\d{2})$", low)
    if hhmm:
        hour = int(hhmm.group(1))
        minute = int(hhmm.group(2))
        dt = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if dt <= ref:
            dt += timedelta(days=1)
        return dt

    # ISO-8601
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ref.tzinfo)
        return dt
    except ValueError as exc:
        raise ValueError(f"Cannot parse deadline: {spec!r}") from exc


def format_duration_short(minutes: float | None) -> str:
    """Format minutes concisely, e.g. '45s', '12m', '1h30m'."""
    if minutes is None:
        return "-"
    if minutes < 0:
        return f"-{format_duration_short(-minutes)}"
    if minutes < 1.0:
        return f"{int(round(minutes * 60))}s"
    total_min = int(round(minutes))
    hours, rem = divmod(total_min, 60)
    if hours == 0:
        return f"{rem}m"
    if rem == 0:
        return f"{hours}h"
    return f"{hours}h{rem:02d}m"


def format_clock(dt: datetime | None, ref: datetime | None = None) -> str:
    """Format a datetime concisely for dashboard columns."""
    if dt is None:
        return "-"
    now = ref or now_local()
    local_dt = dt.astimezone(now.tzinfo) if dt.tzinfo else dt
    if local_dt.date() == now.date():
        return local_dt.strftime("%H:%M")
    if local_dt.date() == (now + timedelta(days=1)).date():
        return f"tmr {local_dt.strftime('%H:%M')}"
    return local_dt.strftime("%m/%d %H:%M")
