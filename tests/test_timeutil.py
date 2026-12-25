import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from timeutil import local_datetimes  # noqa: E402


def test_converts_to_the_given_time_zone():
    morning_rush_utc = datetime(2026, 12, 25, 5, 30, tzinfo=timezone.utc).timestamp()
    turkey = timezone(timedelta(hours=3))
    assert local_datetimes([morning_rush_utc], turkey) == [datetime(2026, 12, 25, 8, 30)]


def test_defaults_to_the_computer_time_zone():
    local = datetime(2026, 7, 1, 17, 45)
    assert local_datetimes([local.timestamp()]) == [local]
