"""Unit tests for duration, deadline, and night-window time parsing."""

from datetime import datetime, timezone

import pytest

from shed.timeparse import (
    format_duration_short,
    next_night_window,
    parse_deadline,
    parse_duration_minutes,
    tonight_deadline,
)


def _dt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def test_parse_duration_minutes():
    assert parse_duration_minutes("30m") == 30.0
    assert parse_duration_minutes("1.5h") == 90.0
    assert parse_duration_minutes("2h30m") == 150.0
    assert parse_duration_minutes("45") == 45.0
    assert parse_duration_minutes("30s") == 0.5
    assert parse_duration_minutes(20) == 20.0
    with pytest.raises(ValueError):
        parse_duration_minutes("0m")
    with pytest.raises(ValueError):
        parse_duration_minutes("bogus")


def test_tonight_and_next_night_after_midnight():
    # 00:30 Saturday -> tonight ends 07:00 Saturday; next night is 22:00 Sat -> 07:00 Sun
    now = _dt(2026, 12, 19, 0, 30)
    assert tonight_deadline(now, "22:00", "07:00") == _dt(2026, 12, 19, 7, 0)
    start, end = next_night_window(now, "22:00", "07:00")
    assert start == _dt(2026, 12, 19, 22, 0)
    assert end == _dt(2026, 12, 20, 7, 0)


def test_tonight_and_next_night_evening():
    # 23:00 Friday -> tonight ends 07:00 Saturday; next night is 22:00 Sat -> 07:00 Sun
    now = _dt(2026, 12, 18, 23, 0)
    assert tonight_deadline(now, "22:00", "07:00") == _dt(2026, 12, 19, 7, 0)
    start, end = next_night_window(now, "22:00", "07:00")
    assert start == _dt(2026, 12, 19, 22, 0)
    assert end == _dt(2026, 12, 20, 7, 0)


def test_parse_deadline_variants():
    now = _dt(2026, 12, 19, 0, 30)
    assert parse_deadline("tonight", now=now) == _dt(2026, 12, 19, 7, 0)
    assert parse_deadline("tomorrow", now=now) == _dt(2026, 12, 20, 7, 0)
    assert parse_deadline("+2h", now=now) == _dt(2026, 12, 19, 2, 30)
    assert parse_deadline("in 45m", now=now) == _dt(2026, 12, 19, 1, 15)
    assert parse_deadline("7am", now=now) == _dt(2026, 12, 19, 7, 0)
    assert parse_deadline("23:30", now=now) == _dt(2026, 12, 19, 23, 30)
    assert parse_deadline("none", now=now) is None


def test_format_duration_short():
    assert format_duration_short(0.5) == "30s"
    assert format_duration_short(12) == "12m"
    assert format_duration_short(90) == "1h30m"
    assert format_duration_short(120) == "2h"
