"""Day-ahead features under real information constraints (Block 2 of the article's notebook).

The base forecast is issued at 13:00 local time on day D for every hour of D+1
(lead times of 11 to 34 hours). Every input must be known at that moment:
lagged consumption is at least 48 hours old, the day-ahead price is published at 12:45,
and the temperature comes from an archived GFS run published before the issue time.
"""

import holidays
import numpy as np
import pandas as pd

from .timeutils import issue_time_utc, local_time_to_utc, temp_run_for_lead, to_local

LAG_SET = [48, 72, 168, 336]


def calendar_features(idx_utc: pd.DatetimeIndex, tz: str) -> pd.DataFrame:
    loc = to_local(idx_utc, tz)
    X = pd.DataFrame(index=idx_utc)
    for h in range(1, 24):
        X[f"hour_{h:02d}"] = (loc.hour == h).astype(int)
    for d in range(1, 7):
        X[f"dow_{d}"] = (loc.dayofweek == d).astype(int)
    for m in range(2, 13):
        X[f"month_{m:02d}"] = (loc.month == m).astype(int)
    dk_hol = holidays.country_holidays("DK", years=sorted(set(loc.year)))
    X["holiday"] = np.array([int(d in dk_hol) for d in loc.date])
    return X


def _temperature(df: pd.DataFrame, lead: np.ndarray, margin: int) -> np.ndarray:
    n = temp_run_for_lead(lead, margin)
    return np.select([n == 1, n == 2, n == 3], [df["temp_d1"], df["temp_d2"], df["temp_d3"]], default=np.nan)


def build_features(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Return the feature matrix and the feature list of each served scenario."""
    tz = cfg["timezone"]
    idx = df.index
    loc = to_local(idx, tz)
    margin = cfg["temperature_margin_hours"]

    X = calendar_features(idx, tz)
    calendar = list(X.columns)

    y_rt = df["load_rt"]
    lags = []
    for L in LAG_SET:
        X[f"cons_lag{L}"] = y_rt.shift(L)
        lags.append(f"cons_lag{L}")
    X["cons_roll24_lag48"] = y_rt.shift(48).rolling(24, min_periods=12).mean()
    X["cons_roll168_lag48"] = y_rt.shift(48).rolling(168, min_periods=84).mean()
    X["cons_samehour_7d"] = (y_rt.shift(48).groupby(np.asarray(loc.hour))
                             .transform(lambda s: s.rolling(7, min_periods=3).mean()))
    lags += ["cons_roll24_lag48", "cons_roll168_lag48", "cons_samehour_7d"]

    # known at 13:00 on D
    issue = issue_time_utc(idx, cfg["issue_hour_local"], 0, tz)
    lead = np.asarray((idx - issue) / pd.Timedelta(hours=1))
    X["price"] = df["price"]
    X["temp"] = _temperature(df, lead, margin)

    # known at 18:30 on D (after Energinet publishes its wind and solar forecasts at 18:00)
    lh, lm = cfg["late_issue_local"]
    issue_late = local_time_to_utc(loc.date, lh, lm, tz, day_offset=-1)
    lead_late = np.asarray((idx - issue_late) / pd.Timedelta(hours=1))
    X["temp_late"] = _temperature(df, lead_late, margin)
    ren_fc = []
    for col in ["solar_fc", "windon_fc", "windoff_fc"]:
        name = col.replace("_fc", "_fc_da")
        X[name] = df[col]
        ren_fc.append(name)

    scenarios = {
        "base": calendar + lags + ["price", "temp"],
        "renewables": calendar + lags + ["price", "temp_late"] + ren_fc,
    }
    return X, scenarios


def audit_information_constraints(idx: pd.DatetimeIndex, cfg: dict) -> dict:
    """Check, for every hour, that each input group is available at the issue time.

    Returns a dictionary of {check: passed}. Used by the tests and printed by the training script.
    """
    tz = cfg["timezone"]
    loc = to_local(idx, tz)
    issue = issue_time_utc(idx, cfg["issue_hour_local"], 0, tz)
    lead = np.asarray((idx - issue) / pd.Timedelta(hours=1))
    min_lag = cfg["min_lag_hours"]

    # latest observed hour used by a lag of min_lag hours ends at t - min_lag + 1
    lag_margin = (issue - (idx - pd.Timedelta(hours=min_lag - 1))) / pd.Timedelta(hours=1)

    ph, pm = cfg["price_publication_local"]
    price_pub = local_time_to_utc(loc.date, ph, pm, tz, day_offset=-1)

    n = temp_run_for_lead(lead, cfg["temperature_margin_hours"])
    temp_made = idx - pd.to_timedelta(24 * n, unit="h")
    temp_margin = (issue - temp_made) / pd.Timedelta(hours=1)

    rh, rm = cfg["renewable_forecast_publication_local"]
    lh, lm = cfg["late_issue_local"]
    ren_pub = local_time_to_utc(loc.date, rh, rm, tz, day_offset=-1)
    issue_late = local_time_to_utc(loc.date, lh, lm, tz, day_offset=-1)

    return {
        "lead_time_between_10_and_35_h": bool(lead.min() >= 10 and lead.max() <= 35),
        "lags_observed_before_issue": bool(np.min(lag_margin) >= 0),
        "price_published_before_issue": bool(np.all(np.asarray(price_pub) <= np.asarray(issue))),
        "temperature_run_published_before_issue": bool(np.min(temp_margin) >= cfg["temperature_margin_hours"]),
        "renewable_forecasts_published_before_late_issue": bool(
            np.all(np.asarray(ren_pub) <= np.asarray(issue_late))),
    }
