"""Load the trained models and produce day-ahead forecasts."""

import json
from pathlib import Path

import pandas as pd
import xgboost as xgb

from .config import PROJECT_ROOT, load_config
from .features import build_features
from .timeutils import delivery_hours_utc, to_local

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


class Forecaster:
    """Day-ahead forecaster for one zone, serving one model per scenario."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, cfg: dict | None = None):
        self.model_dir = Path(model_dir)
        self.cfg = cfg or load_config()
        with open(self.model_dir / "metadata.json", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.models = {}
        for name, info in self.metadata["scenarios"].items():
            booster = xgb.Booster()
            booster.load_model(self.model_dir / info["model_file"])
            self.models[name] = booster
        self._data = None
        self._features = None

    @property
    def scenarios(self) -> list[str]:
        return list(self.models)

    def set_data(self, df: pd.DataFrame) -> None:
        """Attach the hourly input data and pre-compute every feature."""
        self._data = df
        self._features, _ = build_features(df, self.cfg)

    def available_dates(self) -> list[pd.Timestamp]:
        """Delivery dates (local) for which every input of every scenario is available."""
        if self._features is None:
            raise RuntimeError("Call set_data() first.")
        cols = sorted({c for info in self.metadata["scenarios"].values() for c in info["features"]})
        ok = self._features[cols].notna().all(axis=1)
        loc_dates = pd.Series(to_local(self._features.index, self.cfg["timezone"]).date, index=self._features.index)
        full = ok.groupby(loc_dates.values).all()
        return [pd.Timestamp(d) for d, good in full.items() if good]

    def test_dates(self) -> list[pd.Timestamp]:
        """Available delivery dates that lie entirely in the out-of-sample test period."""
        first_test = pd.Timestamp(self.metadata["test_period"][0])
        return [d for d in self.available_dates()
                if delivery_hours_utc(d, self.cfg["timezone"])[0] >= first_test]

    def forecast(self, delivery_date, scenario: str = "base") -> pd.DataFrame:
        """Hourly forecast for every hour of a local delivery day.

        Returns a frame with the local time, the forecast and, when known, the actual value.
        """
        if self._features is None:
            raise RuntimeError("Call set_data() first.")
        if scenario not in self.models:
            raise KeyError(f"Unknown scenario '{scenario}'. Available: {self.scenarios}")
        hours = delivery_hours_utc(delivery_date, self.cfg["timezone"])
        missing = hours.difference(self._features.index)
        if len(missing):
            raise ValueError(f"No input data for delivery date {pd.Timestamp(delivery_date).date()}.")
        cols = self.metadata["scenarios"][scenario]["features"]
        X = self._features.loc[hours, cols]
        if X.isna().any().any():
            raise ValueError(f"Incomplete inputs for delivery date {pd.Timestamp(delivery_date).date()}.")
        pred = self.models[scenario].predict(xgb.DMatrix(X, feature_names=cols))
        out = pd.DataFrame({
            "time_utc": hours,
            "time_local": to_local(hours, self.cfg["timezone"]).tz_localize(None),
            "forecast_mwh": pred.astype(float),
        })
        actual = self._data["target"].reindex(hours)
        out["actual_mwh"] = actual.values
        return out.reset_index(drop=True)
