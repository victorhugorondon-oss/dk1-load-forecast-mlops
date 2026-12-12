import numpy as np
import pandas as pd

from dk1forecast.timeutils import delivery_hours_utc, issue_time_utc, temp_run_for_lead

TZ = "Europe/Copenhagen"


def test_delivery_day_lengths_follow_daylight_saving():
    assert len(delivery_hours_utc("2024-06-12", TZ)) == 24
    assert len(delivery_hours_utc("2024-03-31", TZ)) == 23  # clocks forward
    assert len(delivery_hours_utc("2024-10-27", TZ)) == 25  # clocks back


def test_delivery_day_starts_at_local_midnight():
    assert delivery_hours_utc("2024-01-15", TZ)[0] == pd.Timestamp("2024-01-14 23:00")  # CET = UTC+1
    assert delivery_hours_utc("2024-07-15", TZ)[0] == pd.Timestamp("2024-07-14 22:00")  # CEST = UTC+2


def test_issue_time_is_13h_local_on_the_previous_day():
    idx = delivery_hours_utc("2024-07-15", TZ)
    issue = issue_time_utc(idx, 13, 0, TZ)
    assert (issue == pd.Timestamp("2024-07-14 11:00")).all()


def test_temperature_run_keeps_the_safety_margin():
    lead = np.arange(11, 35)
    n = temp_run_for_lead(lead, margin=6)
    assert (24 * n - lead >= 6).all()
    assert set(n) <= {1, 2}
