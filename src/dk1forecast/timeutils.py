"""Time helpers. All data are indexed in naive UTC; issue times are defined in Danish local time."""

import numpy as np
import pandas as pd


def to_local(idx_utc: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """Convert a naive UTC index to local time."""
    return pd.DatetimeIndex(idx_utc).tz_localize("UTC").tz_convert(tz)


def local_time_to_utc(local_dates, hour: int, minute: int, tz: str, day_offset: int = 0) -> pd.DatetimeIndex:
    """Naive UTC timestamps for <local date + day_offset> at hour:minute local time."""
    naive = pd.to_datetime(pd.Series(local_dates)) + pd.Timedelta(days=day_offset, hours=hour, minutes=minute)
    return pd.DatetimeIndex(naive).tz_localize(tz).tz_convert("UTC").tz_localize(None)


def issue_time_utc(idx_utc: pd.DatetimeIndex, hour: int, minute: int, tz: str) -> pd.DatetimeIndex:
    """Issue time (local hour:minute on the day before delivery) of the forecast for each target hour."""
    loc = to_local(idx_utc, tz)
    return local_time_to_utc(loc.date, hour, minute, tz, day_offset=-1)


def temp_run_for_lead(lead_hours, margin: int = 6) -> np.ndarray:
    """N such that the GFS forecast made 24*N hours before the target was published
    at least `margin` hours before the forecast is issued."""
    return np.ceil((np.asarray(lead_hours, float) + margin) / 24).astype(int)


def delivery_hours_utc(delivery_date, tz: str) -> pd.DatetimeIndex:
    """Naive UTC timestamps of every hour of a local delivery day (23, 24 or 25 hours)."""
    day = pd.Timestamp(delivery_date).normalize()
    start = day.tz_localize(tz).tz_convert("UTC").tz_localize(None)
    end = (day + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC").tz_localize(None)
    return pd.date_range(start, end - pd.Timedelta(hours=1), freq="h")
