"""Load and clean the hourly master data set (same definitions as Block 1 of the article's notebook)."""

from pathlib import Path

import pandas as pd

# short name -> column in the master file
COLUMNS = {
    "target": "set_GrossConsumptionMWh",
    "load_rt": "rt_TotalLoad",
    "solar_rt": "rt_SolarPower",
    "windon_rt": "rt_OnshoreWindPower",
    "windoff_rt": "rt_OffshoreWindPower",
    "exch_rt": "rt_NetExchange",
    "exch_set": "set_NetExchange",
    "solar_fc": "fc_ForecastDayAhead_Solar",
    "windon_fc": "fc_ForecastDayAhead_OnshoreWind",
    "windoff_fc": "fc_ForecastDayAhead_OffshoreWind",
    "price": "price_DA_EUR",
    "temp_d1": "temp_fc_d1",
    "temp_d2": "temp_fc_d2",
    "temp_d3": "temp_fc_d3",
}
SELF_CONSUMPTION = ["set_SolarPowerSelfConMWh", "set_LocalPowerSelfConMWh"]


def fill_short_gaps(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Interpolate only gaps of at most `max_gap` consecutive hours."""
    filled = df.interpolate(method="time", limit_area="inside")
    res = df.copy()
    for c in df.columns:
        isna = df[c].isna()
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("sum")
        ok = isna & (run_len <= max_gap)
        res.loc[ok, c] = filled.loc[ok, c]
    return res


def load_master(path: str | Path) -> pd.DataFrame:
    """Read 00_MAESTRO_<ZONE>.csv and return a clean hourly frame indexed in naive UTC.

    Target: gross consumption minus behind-the-meter self-consumption (solar and local CHP).
    """
    raw = pd.read_csv(path, index_col=0, parse_dates=True)
    raw.index = pd.DatetimeIndex(raw.index)
    missing = [v for v in list(COLUMNS.values()) + SELF_CONSUMPTION if v not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns in the master file: {missing}")

    df = raw[list(COLUMNS.values())].apply(pd.to_numeric, errors="coerce")
    df.columns = list(COLUMNS.keys())
    selfcon = raw[SELF_CONSUMPTION].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=2)
    df["target"] = df["target"] - selfcon

    # missing GFS runs: fall back to an older run (also available at issue time)
    df["temp_d1"] = df["temp_d1"].fillna(df["temp_d2"]).fillna(df["temp_d3"])
    df["temp_d2"] = df["temp_d2"].fillna(df["temp_d3"])

    # regular hourly UTC grid without duplicates
    df = df[~df.index.duplicated()].sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    df.index.name = "HourUTC"
    df = fill_short_gaps(df, max_gap=3)

    # align the sign of real-time net exchange with settlement
    if df[["exch_rt", "exch_set"]].corr().iloc[0, 1] < 0:
        df["exch_rt"] = -df["exch_rt"]
    return df


def load_clean(path: str | Path) -> pd.DataFrame:
    """Read a cleaned frame saved as parquet (used by the API, the dashboard and the tests)."""
    df = pd.read_parquet(path)
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "HourUTC"
    return df
